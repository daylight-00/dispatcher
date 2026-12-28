"""Immutable task definitions, owner-managed policy and shared claim state."""

import copy
import hashlib
import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .cache import cache_ready
from .storage import Session, publish


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def identifier(name):
    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", name
    ):
        raise ValueError(f"Invalid identifier {name!r}")
    return name


@dataclass(frozen=True)
class Shard:
    seconds: int
    exclusive: str = ""
    cache_key: str = ""
    ready_key: str = ""

    def describe(self):
        if type(self.seconds) is not int or self.seconds <= 0:
            raise ValueError("Invalid minimum remaining seconds")
        if not isinstance(self.exclusive, str) or not isinstance(self.cache_key, str):
            raise TypeError("Invalid shard resource")
        # Preserve the original catalog and version for unkeyed tasks.
        fields = [self.seconds, self.exclusive]
        if not isinstance(self.ready_key, str):
            raise TypeError("Invalid readiness group")
        if self.cache_key or self.ready_key:
            fields.append(identifier(self.cache_key) if self.cache_key else "")
        if self.ready_key:
            fields.append(identifier(self.ready_key))
        return fields


@dataclass(frozen=True)
class Runner:
    shards: Mapping[str, Shard]
    command: Callable[[str, str], Sequence[str]]
    gated: bool = False
    ready: Callable[[str], bool] = lambda key: True
    resolve: Callable[[str], Shard] | None = None

    def describe(self, key):
        identifier(key)
        task = self.shards.get(key)
        if task is None and self.resolve:
            task = self.resolve(key)
        if task is None:
            raise ValueError(f"Invalid or unknown shard {key}")
        if not isinstance(task, Shard):
            raise TypeError(f"Invalid shard {key}")
        return task.describe()


@dataclass(frozen=True)
class ParameterizedRunner:
    """Bind new JSON input records to code already installed on the workers."""

    resolve: Callable[[str, dict], Shard]
    command: Callable[[str, dict, str], Sequence[str]]
    gated: bool = False
    ready: Callable[[str, dict], bool] = lambda key, params: True

    def describe(self, key, params):
        identifier(key)
        if not isinstance(params, dict):
            raise TypeError("Each shard requires a JSON object")
        task = self.resolve(key, copy.deepcopy(params))
        if not isinstance(task, Shard):
            raise TypeError(f"Invalid shard description for {key}")
        return task.describe()


def _tasks(reg, keys, records):
    if isinstance(reg, ParameterizedRunner):
        if not isinstance(records, dict) or set(records) != set(keys):
            raise ValueError("Expected a manifest with exactly one record per shard")
        return {k: reg.describe(k, records[k]) for k in keys}
    if records is not None:
        raise ValueError("This runner does not accept parameter records")
    return {k: reg.describe(k) for k in keys}


@dataclass(frozen=True)
class Claim:
    campaign: str
    runner: str
    shard: str
    device: str
    release: str
    attempt: str
    cache_key: str = ""
    params: dict | None = field(default=None, repr=False, compare=False)

    @property
    def key(self):
        return self.runner + "/" + self.shard


class Queue:
    def __init__(self, root, runners, version, job=""):
        self.root = Path(root)
        self.runtime = self.root / "runtime"
        self.control = self.root / "catalog.json"
        self.state = self.runtime / "state.json"
        self.runners = dict(runners)
        self.job = job
        self.session = None
        self.waiting_for_cache = False
        self.drain_requested = False
        definitions = {}
        for name, runner in runners.items():
            identifier(name)
            if isinstance(runner, ParameterizedRunner):
                definitions[name] = ("parameters-v1", runner.gated)
                continue
            rows = []
            for key, shard in runner.shards.items():
                rows.append((identifier(key), *shard.describe()))
            definitions[name] = (runner.gated, runner.resolve is not None, rows)
        self.version = digest([version, definitions])
        self.cached = None

    def init(self):
        self.root.mkdir(parents=True, exist_ok=False)
        for name in ("leases", "logs"):
            (self.runtime / name).mkdir(parents=True)
        publish(self.state, {"busy": {}, "done": {}, "failed": {}})
        publish(
            self.control,
            {"version": self.version, "campaigns": {}, "history": [], "drain": False},
        )

    def __enter__(self):
        self.session = Session(self.runtime, self.job)
        return self

    def __exit__(self, *args):
        self.session.close()

    def catalog(self):
        raw = self.control.read_bytes()
        if self.cached and self.cached[0] == raw:
            return self.cached[1]
        data = json.loads(raw)
        if data["version"] != self.version:
            raise ValueError("Pool version mismatch")
        keys = {}
        for name, c in data["campaigns"].items():
            identifier(name)
            spec = c["spec"]
            runner = spec["runner"]
            if digest(spec) != c["sha256"] or spec["version"] != self.version:
                raise ValueError("Manifest changed")
            if (
                runner not in self.runners
                or _tasks(self.runners[runner], spec["keys"], spec.get("records"))
                != spec["tasks"]
            ):
                raise ValueError("Unknown runner or changed shard")
            removed = c.get("removed", [])
            if (
                not isinstance(removed, list)
                or len(removed) != len(set(removed))
                or not set(removed) <= spec["tasks"].keys()
            ):
                raise ValueError("Invalid removed shard list")
            if removed and (
                c["pause"] is not True or type(c.get("user_pause")) is not bool
            ):
                raise ValueError("Invalid withdrawal policy")
            for key in spec["keys"]:
                uid = runner + "/" + key
                if uid in keys:
                    raise ValueError("Unknown or duplicate shard")
                keys[uid] = name
        self._check_capacities(data, data.get("capacities", {}))
        self.cached = raw, data, keys
        return data

    @staticmethod
    def _check_capacities(catalog, values):
        if not isinstance(values, dict):
            raise TypeError("Expected a resource capacity map")
        if not values:
            return
        resources = {
            task[1]
            for c in catalog["campaigns"].values()
            for task in c["spec"]["tasks"].values()
            if task[1]
        }
        for name, count in values.items():
            if name not in resources or type(count) is not int or count < 1:
                raise ValueError(f"Invalid resource or capacity: {name!r}")

    def set_capacities(self, capacities):
        """Set owner-controlled limits for named resources across all campaigns."""
        if os.geteuid() != self.root.stat().st_uid:
            raise PermissionError("Only the owner may manage resource capacities")
        with self.session.mutex():
            self.catalog()
            data = json.loads(self.cached[0])
            self._check_capacities(data, capacities)
            limits = data.setdefault("capacities", {})
            changes = {}
            for name, value in capacities.items():
                before = limits.get(name, 1)
                if value == before:
                    continue
                changes[name] = [before, value]
                if value == 1:
                    limits.pop(name)
                else:
                    limits[name] = value
            if not changes:
                return
            if not limits:
                data.pop("capacities")
            data["history"].append(
                {
                    "action": "capacity",
                    "time": time.time(),
                    "user": self.session.worker["user"],
                    "changes": changes,
                }
            )
            publish(self.control, data)

    def read(self):
        return self._snapshot()[1]

    def _wait_path(self, job):
        if not isinstance(job, str) or not re.fullmatch(r"[1-9][0-9]*", job):
            raise ValueError("Expected a positive Slurm job ID")
        return self.root / "wait" / f"{job}.json"

    def wait_mode(self, job):
        """Read one allocation's override without changing the campaign catalog."""
        path = self._wait_path(job)
        try:
            mode = json.loads(path.read_bytes())
        except FileNotFoundError:
            return "default"
        if mode not in ("on", "off"):
            raise ValueError(f"Invalid wait policy for job {job}")
        return mode

    def set_wait_mode(self, job, mode):
        """Only the pool owner may publish or clear an allocation override."""
        if os.geteuid() != self.root.stat().st_uid:
            raise PermissionError("Only the owner may set wait policy")
        path = self._wait_path(job)
        if mode not in ("on", "off", "default"):
            raise ValueError("Expected on, off or default")
        with self.session.mutex():
            self.catalog()
            if mode == "default":
                path.unlink(missing_ok=True)
            else:
                path.parent.mkdir(exist_ok=True)
                publish(path, mode)

    def _snapshot(self):
        catalog = self.catalog()
        keys = self.cached[2]
        data = json.loads(self.state.read_bytes())
        seen = set()
        for category in ("busy", "done", "failed"):
            for uid, actor in data[category].items():
                if (
                    uid in seen
                    or keys.get(uid) != actor["campaign"]
                    or actor["manifest"]
                    != catalog["campaigns"][actor["campaign"]]["sha256"]
                ):
                    raise ValueError("Unknown or duplicate state entry")
                seen.add(uid)
        return catalog, data

    def event(self, kind, key, actor):
        with (self.runtime / "events.jsonl").open("a") as f:
            print(
                json.dumps({"time": time.time(), "action": kind, "key": key, **actor}),
                file=f,
            )

    def manage(
        self,
        action,
        name="",
        *,
        runner="",
        keys=None,
        priority=None,
        hold=False,
        release="",
        records=None,
    ):
        if os.geteuid() != self.root.stat().st_uid:
            raise PermissionError("Only the owner may manage campaigns")
        if priority is not None and (type(priority) is not int or priority < 0):
            raise ValueError("Expected a non-negative priority")
        if records is not None and action != "add":
            raise ValueError("Records can only be supplied to add")
        with self.session.mutex():
            # Edit a private copy so a rejected change cannot affect the live view.
            self.catalog()
            data = json.loads(self.cached[0])
            campaigns = data["campaigns"]
            changes = {}
            if action == "add":
                identifier(name)
                if name in campaigns:
                    raise ValueError("Campaign already exists")
                if runner not in self.runners:
                    raise ValueError(f"Unknown runner {runner}")
                reg = self.runners[runner]
                if isinstance(reg, ParameterizedRunner):
                    if keys is not None or not isinstance(records, dict):
                        raise ValueError("Use --manifest for a parameterized runner")
                    if any(not isinstance(k, str) for k in records):
                        raise ValueError("Expected string shard IDs")
                    snapshot = json.loads(json.dumps(records, allow_nan=False))
                    if snapshot != records:
                        raise ValueError("Use JSON values with string object keys")
                    records = snapshot
                    keys = list(records)
                else:
                    keys = list(reg.shards if keys is None else keys)
                if (
                    not keys
                    or len(set(keys)) != len(keys)
                    or any(runner + "/" + k in self.cached[2] for k in keys)
                ):
                    raise ValueError("Empty, unknown or repeated shard")
                spec = {
                    "version": self.version,
                    "runner": runner,
                    "keys": keys,
                    "tasks": _tasks(reg, keys, records),
                }
                if records is not None:
                    spec["records"] = records
                campaigns[name] = {
                    "spec": spec,
                    "sha256": digest(spec),
                    "order": len(campaigns),
                    "priority": priority if priority is not None else 1,
                    "pause": hold,
                    "release": "",
                }
            elif action in ("drain", "undrain"):
                data["drain"] = action == "drain"
            else:
                if name not in campaigns:
                    raise ValueError(f"Unknown campaign {name}")
                c = campaigns[name]
                if action in ("remove", "restore"):
                    # Policy edit only. Preserve manifests, leases, failures and outputs.
                    group = c["spec"]["keys"]
                    chosen = group if keys is None else list(keys)
                    if (
                        not chosen
                        or len(chosen) != len(set(chosen))
                        or not set(chosen) <= c["spec"]["tasks"].keys()
                    ):
                        raise ValueError("Empty, unknown or duplicate campaign key")
                    removed = set(c.get("removed", []))
                    updated = (
                        removed.union(chosen)
                        if action == "remove"
                        else removed.difference(chosen)
                    )
                    changes["keys"] = sorted(updated ^ removed)
                    if not changes["keys"]:
                        return
                    # A legacy reader only understands pause. It must never claim
                    # a removed key, even when only part of the campaign is removed.
                    if updated:
                        c.setdefault("user_pause", c["pause"])
                        c["pause"] = True
                        c["removed"] = sorted(updated)
                    else:
                        c["pause"] = c.pop("user_pause")
                        c.pop("removed", None)
                elif action in ("pause", "resume"):
                    c["user_pause" if c.get("removed") else "pause"] = action == "pause"
                elif action == "priority" and priority is not None:
                    c["priority"] = priority
                elif action == "authorize":
                    if (
                        not self.runners[c["spec"]["runner"]].gated
                        or c["release"]
                        or not re.fullmatch("[0-9a-f]{64}", release)
                    ):
                        raise ValueError(
                            "Expected an unreleased gated campaign and SHA-256"
                        )
                    c["release"] = release
                elif action == "retry":
                    state = self.read()
                    for uid, actor in list(state["failed"].items()):
                        if actor["campaign"] == name:
                            del state["failed"][uid]
                    publish(self.state, state)
                else:
                    raise ValueError("Invalid operation")
            data["history"].append(
                {
                    "time": time.time(),
                    "user": self.session.worker["user"],
                    "action": action,
                    "campaign": name,
                    "priority": priority,
                    "release": release,
                    "sha256": campaigns[name]["sha256"] if name else "",
                    **changes,
                }
            )
            publish(self.control, data)

    def blocked(self, c):
        return c.get("user_pause", c["pause"]) or (
            self.runners[c["spec"]["runner"]].gated and not c["release"]
        )

    def status(self):
        with self.session.mutex():
            catalog, state = self._snapshot()
            counts = {
                k: Counter(v["campaign"] for v in entries.values())
                for k, entries in state.items()
            }
            result = {}
            for name, c in catalog["campaigns"].items():
                n = len(c["spec"]["keys"])
                nums = {k: counter[name] for k, counter in counts.items()}
                removed = c.get("removed", [])
                skipped = sum(
                    all(
                        c["spec"]["runner"] + "/" + k not in entries
                        for entries in state.values()
                    )
                    for k in removed
                )
                result[name] = {
                    "runner": c["spec"]["runner"],
                    "priority": c["priority"],
                    "held": self.blocked(c),
                    "total": n,
                    "pending": n - sum(nums.values()) - skipped,
                    "removed": skipped,
                    **({"removed_keys": list(removed)} if removed else {}),
                    **nums,
                }
            return {
                "drain": catalog["drain"],
                **(
                    {"capacities": dict(catalog["capacities"])}
                    if catalog.get("capacities")
                    else {}
                ),
                "campaigns": result,
                "active": {
                    key: [v["job"], v["device"]] for key, v in state["busy"].items()
                },
            }

    def command(self, claim):
        """Resolve only a claimed ID against its pinned runner and input record."""
        reg = self.runners[claim.runner]
        if isinstance(reg, ParameterizedRunner):
            return reg.command(claim.shard, claim.params, claim.release)
        return reg.command(claim.shard, claim.release)

    def reserve(self, devices, seconds):
        self.waiting_for_cache = False
        if not devices:
            return []
        if len(set(devices)) != len(devices) or not all(devices):
            raise ValueError("Invalid GPU mask")
        with self.session.mutex():
            catalog, state = self._snapshot()
            self.drain_requested = catalog["drain"]
            lost = self.session.reconcile(state)
            for uid, actor in lost.items():
                self.event("interrupted", uid, actor)
            busy = state["busy"]
            capacities = catalog.get("capacities", {})
            occupied = Counter(v["exclusive"] for v in busy.values() if v["exclusive"])
            active_caches = set()
            for uid, actor in busy.items():
                spec = catalog["campaigns"][actor["campaign"]]["spec"]
                task = Shard(*spec["tasks"][uid.split("/", 1)[1]])
                if task.cache_key:
                    active_caches.add(task.cache_key)
            # Only memoize for this transaction. A publisher can finish building
            # and continue training long before the owning claim is completed.
            warm = {}
            readiness = {}
            excluded = {
                name: set(c.get("removed", []))
                for name, c in catalog["campaigns"].items()
            }
            blocked = {
                v["campaign"]
                for uid, v in state["failed"].items()
                if uid.split("/", 1)[1] not in excluded[v["campaign"]]
            }
            used = set(busy) | set(state["done"]) | set(state["failed"])
            claims = []
            order = sorted(
                catalog["campaigns"].items(),
                key=lambda item: (item[1]["priority"], item[1]["order"]),
            )
            for name, c in order:
                if self.drain_requested or len(claims) == len(devices):
                    break
                if name in blocked or self.blocked(c):
                    continue
                runner = c["spec"]["runner"]
                reg = self.runners[runner]
                records = c["spec"].get("records")
                for key in c["spec"]["keys"]:
                    if len(claims) == len(devices):
                        break
                    uid = runner + "/" + key
                    task = Shard(*c["spec"]["tasks"][key])
                    if (
                        key in excluded[name]
                        or uid in used
                        or task.seconds > seconds
                        or (
                            task.exclusive
                            and occupied[task.exclusive]
                            >= capacities.get(task.exclusive, 1)
                        )
                    ):
                        continue
                    # Same prerequisite, one probe per runner and transaction.
                    group = (runner, task.ready_key or key, bool(task.ready_key))
                    if group not in readiness:
                        readiness[group] = (
                            reg.ready(key, copy.deepcopy(records[key]))
                            if records is not None
                            else reg.ready(key)
                        )
                    if not readiness[group]:
                        continue
                    if task.cache_key:
                        cache = task.cache_key
                        if cache not in warm:
                            warm[cache] = cache_ready(self.runtime / "cache" / cache)
                        if not warm[cache] and cache in active_caches:
                            self.waiting_for_cache = True
                            continue
                        active_caches.add(cache)
                    if task.exclusive:
                        occupied[task.exclusive] += 1
                    device = devices[len(claims)]
                    attempt = f"{self.session.worker['token']}-{time.time_ns()}"
                    claim = Claim(
                        name,
                        runner,
                        key,
                        device,
                        c["release"],
                        attempt,
                        task.cache_key,
                        copy.deepcopy(records[key]) if records is not None else None,
                    )
                    busy[uid] = {
                        **self.session.worker,
                        "campaign": name,
                        "device": device,
                        "exclusive": task.exclusive,
                        "cache_key": task.cache_key,
                        "started": time.time(),
                        "attempt": attempt,
                        "manifest": c["sha256"],
                    }
                    claims.append(claim)
            if claims or lost:
                publish(self.state, state)
                for claim in claims:
                    self.event("claim", claim.key, busy[claim.key])
            return claims

    def complete(self, claim, rc):
        with self.session.mutex():
            state = self.read()
            actor = state["busy"].pop(claim.key, None)
            if (
                not actor
                or actor["token"] != self.session.worker["token"]
                or actor["attempt"] != claim.attempt
                or actor.get("cache_key", "") != claim.cache_key
            ):
                raise RuntimeError("Lost task ownership")
            if (
                rc == 0
                and claim.cache_key
                and not cache_ready(self.runtime / "cache" / claim.cache_key)
            ):
                print("missing cache publication", claim.key, flush=True)
                rc = 1
            field = "failed" if rc else "done"
            state[field][claim.key] = {
                "campaign": actor["campaign"],
                "manifest": actor["manifest"],
                "attempt": actor["attempt"],
                "rc": rc,
            }
            publish(self.state, state)
            self.event(field, claim.key, dict(actor, rc=rc))
            return rc
