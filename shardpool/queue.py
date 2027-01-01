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
from graphlib import TopologicalSorter
from pathlib import Path

from .accounting import report
from .cache import cache_ready
from .journal import Journal
from .resident import Resident
from .resources import DEFAULT_GPU, Resources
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
    resources: Resources = DEFAULT_GPU
    after: tuple[str, ...] = ()

    @classmethod
    def decode(cls, row):
        if len(row) < 5:
            return cls(*row)
        kind, cpus, memory, gpu, labels = row[4]
        return cls(
            *row[:4],
            Resources(kind, cpus, memory, gpu, tuple(labels)),
            tuple(row[5]) if len(row) > 5 else (),
        )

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
        if not isinstance(self.resources, Resources):
            raise TypeError("Expected Resources")
        if not isinstance(self.after, tuple) or len(set(self.after)) != len(self.after):
            raise ValueError("Expected distinct prerequisites")
        if self.resources != DEFAULT_GPU or self.after:
            r = self.resources
            fields += [""] * (4 - len(fields))
            fields.append(
                [r.kind, r.cpus, r.memory_mb, r.gpu_memory_mb, list(r.labels)]
            )
        if self.after:
            fields.append([identifier(key) for key in self.after])
        return fields


@dataclass(frozen=True)
class Runner:
    shards: Mapping[str, Shard]
    command: Callable[[str, str], Sequence[str]]
    gated: bool = False
    ready: Callable[[str], bool] = lambda key: True
    resolve: Callable[[str], Shard] | None = None

    validate: Callable[["Claim"], bool] | None = None
    retry_codes: tuple[int, ...] = ()
    max_retries: int = 0
    resident: Resident | None = None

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

    validate: Callable[["Claim"], bool] | None = None
    retry_codes: tuple[int, ...] = ()
    max_retries: int = 0
    resident: Resident | None = None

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
        tasks = {k: reg.describe(k, records[k]) for k in keys}
    else:
        if records is not None:
            raise ValueError("This runner does not accept parameter records")
        tasks = {k: reg.describe(k) for k in keys}
    edges = {key: row[5] for key, row in tasks.items() if len(row) > 5}
    if edges:
        if any(parent not in tasks for parents in edges.values() for parent in parents):
            raise ValueError("Unknown prerequisite in campaign")
        TopologicalSorter(edges).prepare()
    return tasks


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

    wave: int = 0

    @property
    def key(self):
        return self.runner + "/" + self.shard


class Queue:
    def __init__(self, root, runners, version, job="", *, journal=False):
        self.root = Path(root)
        self.runtime = self.root / "runtime"
        self.control = self.root / "catalog.json"
        self.wait_table = self.root / "wait.json"
        self.state = self.runtime / "state.json"
        self.runners = dict(runners)
        self.job = job
        self.session = None
        self.waiting_for_cache = False
        self.drain_requested = False
        self.journal = Journal(self.state) if journal else None
        definitions = {"storage/receipts": 1} if journal else {}
        for name, runner in runners.items():
            identifier(name)
            if (
                type(runner.max_retries) is not int
                or runner.max_retries < 0
                or not isinstance(runner.retry_codes, tuple)
                or any(type(code) is not int or not code for code in runner.retry_codes)
                or bool(runner.max_retries) != bool(runner.retry_codes)
            ):
                raise ValueError(
                    "Specify failure codes and a positive retry limit together"
                )
            if runner.resident is not None:
                if not isinstance(runner.resident, Resident):
                    raise TypeError("Expected Resident")
                definitions["resident/" + name] = (
                    runner.resident.command,
                    runner.resident.timeout,
                    runner.resident.batch_size,
                )
            if runner.validate is not None or runner.retry_codes:
                definitions["policy/" + name] = (
                    runner.validate is not None,
                    runner.retry_codes,
                    runner.max_retries,
                )
            if isinstance(runner, ParameterizedRunner):
                definitions[name] = ("parameters-v1", runner.gated)
                continue
            rows = []
            for key, shard in runner.shards.items():
                rows.append((identifier(key), *shard.describe()))
            definitions[name] = (runner.gated, runner.resolve is not None, rows)
        self.version = digest([version, definitions])
        self.cached = None
        self._validated = None
        self._prefix = {}

    def init(self):
        self.root.mkdir(parents=True, exist_ok=False)
        for name in ("leases", "logs"):
            (self.runtime / name).mkdir(parents=True)
        if self.journal:
            self.journal.path.touch(exist_ok=False)
        self._save({"busy": {}, "done": {}, "failed": {}})
        # Replacing an existing file avoids negative path caching on NFS.
        publish(self.wait_table, {})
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
        state = self._snapshot()[1]
        return copy.deepcopy(state) if self.journal else state

    def _wait_path(self, job):
        if not isinstance(job, str) or not re.fullmatch(r"[1-9][0-9]*", job):
            raise ValueError("Expected a positive Slurm job ID")
        return self.root / "wait" / f"{job}.json"

    def _wait_modes(self):
        try:
            raw = self.wait_table.read_bytes()
        except FileNotFoundError:
            return None  # Pre-0.5 pool with individual wait/<job>.json files.
        modes = json.loads(raw)
        if not isinstance(modes, dict):
            raise TypeError("Invalid wait table")
        for key, value in modes.items():
            self._wait_path(key)
            if value not in ("on", "off"):
                raise ValueError(f"Invalid wait policy for job {key}")
        return modes

    def wait_mode(self, job):
        """Read one allocation's override without changing the campaign catalog."""
        path = self._wait_path(job)
        modes = self._wait_modes()
        if modes is not None:
            return modes.get(job, "default")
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
            modes = self._wait_modes()
            if modes is not None:
                if mode == "default":
                    modes.pop(job, None)
                else:
                    modes[job] = mode
                publish(self.wait_table, modes)
            elif mode == "default":
                path.unlink(missing_ok=True)
            else:
                path.parent.mkdir(exist_ok=True)
                publish(path, mode)

    def _save(self, state, changed=()):
        if self.journal:
            self.journal.commit(state, changed)
        else:
            publish(self.state, state)

    def _snapshot(self):
        catalog = self.catalog()
        keys = self.cached[2]
        data = json.loads(self.state.read_bytes())
        # A cached prefix is valid only for the same checked catalog and
        # committed journal. Recheck every active claim and every new receipt.
        done = data["done"] if not self.journal else None
        if self.journal:
            previous = self._validated
            self._validated = None
            updates = self.journal.load(data)
            if catalog is previous:
                done = {uid: r for uid, r in updates.items() if r is not None}
                if len(done) != len(updates):
                    self._prefix.clear()
            else:
                self._prefix.clear()
                done = data["done"]
        for entries in (data["busy"], data["failed"], done):
            for uid, actor in entries.items():
                if (
                    not isinstance(actor, dict)
                    or uid not in keys
                    or keys[uid] != actor["campaign"]
                    or actor["manifest"]
                    != catalog["campaigns"][actor["campaign"]]["sha256"]
                    or (entries is not done and uid in data["done"])
                    or (entries is data["busy"] and uid in data["failed"])
                ):
                    raise ValueError("Unknown or duplicate state entry")
        if self.journal:
            self._validated = catalog
        return catalog, data

    def events(self, records):
        """Append the entire transaction with one log open under the gate."""
        rows = [
            json.dumps({"time": time.time(), "action": kind, "key": key, **actor})
            + "\n"
            for kind, key, actor in records
        ]
        if rows:
            with (self.runtime / "events.jsonl").open("a") as f:
                f.writelines(rows)

    def event(self, kind, key, actor):
        self.events([(kind, key, actor)])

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
        job=None,
    ):
        if os.geteuid() != self.root.stat().st_uid:
            raise PermissionError("Only the owner may manage campaigns")
        if priority is not None and (type(priority) is not int or priority < 0):
            raise ValueError("Expected a non-negative priority")
        if records is not None and action != "add":
            raise ValueError("Records can only be supplied to add")
        if job is not None:
            if action not in ("drain", "undrain"):
                raise ValueError("Only drain and undrain take a job")
            self._wait_path(job)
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
                if job is None:
                    data["drain"] = action == "drain"
                else:
                    draining = set(data.get("draining_jobs", []))
                    if action == "drain":
                        draining.add(job)
                    else:
                        draining.discard(job)
                    data["draining_jobs"] = sorted(draining)
                    changes["job"] = job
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
                    state = self._snapshot()[1]
                    for uid, actor in list(state["failed"].items()):
                        if actor["campaign"] == name and not actor.get("retry"):
                            del state["failed"][uid]
                    self._save(state)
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
                retries = sum(
                    v["campaign"] == name and v.get("retry", False)
                    for v in state["failed"].values()
                )
                nums["failed"] -= retries
                result[name] = {
                    "retrying": retries,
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
                "draining_jobs": catalog.get("draining_jobs", []),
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
            return reg.command(claim.shard, copy.deepcopy(claim.params), claim.release)
        return reg.command(claim.shard, claim.release)

    def recover(self):
        """Reconcile interrupted attempts without assigning any work."""
        if os.geteuid() != self.root.stat().st_uid:
            raise PermissionError("Only the owner may run recovery")
        with self.session.mutex():
            state = self._snapshot()[1]
            lost = self._interrupted(state)
            if lost:
                self._save(state)
                self.events(("interrupted", uid, actor) for uid, actor in lost.items())
            return {"interrupted": sorted(lost), "busy": len(state["busy"])}

    def _interrupted(self, state):
        lost = self.session.reconcile(state)
        for uid, actor in lost.items():
            if actor.get("retries"):
                state["failed"][uid] = dict(actor, retry=True)
        return lost

    def reserve(self, devices, seconds, *, resources=DEFAULT_GPU, batch=False, depth=1):
        if type(depth) is not int or not 1 <= depth <= 256:
            raise ValueError("Expected local batch depth in 1..256")
        group_limit = len(devices) * depth
        self.waiting_for_cache = False
        if not devices:
            return []
        if len(set(devices)) != len(devices) or not all(devices):
            raise ValueError("Invalid GPU mask")
        with self.session.mutex():
            catalog, state = self._snapshot()
            self.drain_requested = catalog["drain"] or self.job in catalog.get(
                "draining_jobs", ()
            )
            lost = self._interrupted(state)

            busy = state["busy"]
            capacities = catalog.get("capacities", {})
            occupied = Counter(v["exclusive"] for v in busy.values() if v["exclusive"])
            active_caches = set()
            for uid, actor in busy.items():
                spec = catalog["campaigns"][actor["campaign"]]["spec"]
                task = Shard.decode(spec["tasks"][uid.split("/", 1)[1]])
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
                if not v.get("retry")
                and uid.split("/", 1)[1] not in excluded[v["campaign"]]
            }

            claims = []
            groups = {}
            order = sorted(
                catalog["campaigns"].items(),
                key=lambda item: (item[1]["priority"], item[1]["order"]),
            )
            for name, c in order:
                if self.drain_requested or len(groups) == group_limit:
                    break
                if name in blocked or self.blocked(c):
                    continue
                runner = c["spec"]["runner"]
                reg = self.runners[runner]
                records = c["spec"].get("records")
                limit = reg.resident.batch_size if batch and reg.resident else 1
                space = 0
                keys = c["spec"]["keys"]
                start = self._prefix.get(name, 0)
                if self.journal:
                    while (
                        start < len(keys)
                        and runner + "/" + keys[start] in state["done"]
                    ):
                        start += 1
                    self._prefix[name] = start
                for index in range(start, len(keys)):
                    key = keys[index]
                    if len(groups) == group_limit and not space:
                        break
                    uid = runner + "/" + key
                    if uid in state["done"] or key in excluded[name] or uid in busy:
                        continue
                    task = Shard.decode(c["spec"]["tasks"][key])
                    if (
                        (
                            uid in state["failed"]
                            and not state["failed"][uid].get("retry")
                        )
                        or any(
                            runner + "/" + k not in state["done"] for k in task.after
                        )
                        or task.seconds > seconds
                        or not resources.accepts(task.resources)
                        or (
                            task.exclusive
                            and occupied[task.exclusive]
                            >= capacities.get(task.exclusive, 1)
                        )
                    ):
                        continue
                    slot = len(groups)
                    if slot >= len(devices) and space:
                        slot = next(
                            (
                                i
                                for i, g in groups.items()
                                if g[0].campaign == name
                                and g[0].cache_key == task.cache_key
                                and len(g) < limit
                            ),
                            slot,
                        )
                    if slot == group_limit:
                        continue
                    wave, device_index = divmod(slot, len(devices))
                    device = devices[device_index]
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
                        wave=wave,
                    )
                    retry = state["failed"].pop(uid, {})
                    busy[uid] = {
                        "kind": resources.kind,
                        "cpus": resources.cpus,
                        "retries": retry.get("retries", 0),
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
                    if slot not in groups:
                        groups[slot] = []
                        space += limit
                    groups[slot].append(claim)
                    space -= 1
            for group in groups.values():
                for claim in group:
                    busy[claim.key]["batch_size"] = len(group)
            if claims or lost:
                self._save(state)
                events = [("interrupted", key, actor) for key, actor in lost.items()]
                events.extend(("claim", c.key, busy[c.key]) for c in claims)
                self.events(events)
            return claims

    def accounting(self, allocations=None):
        path = self.runtime / "events.jsonl"
        with self.session.mutex():
            self.catalog()
            size = path.stat().st_size if path.exists() else 0
        return report(path, size, {} if allocations is None else allocations)

    def _valid(self, claim):
        if claim.cache_key and not cache_ready(
            self.runtime / "cache" / claim.cache_key
        ):
            return False
        validate = self.runners[claim.runner].validate
        if validate is None:
            return True
        try:
            return validate(claim) is True
        except Exception as exc:  # noqa: BLE001 - validator plugins fail closed
            print("validation failed", claim.key, repr(exc), flush=True)
            return False

    def audit(self, name, *, quarantine=False):
        """Revalidate committed receipts outside the gate. Never launch a retry."""
        if quarantine and os.geteuid() != self.root.stat().st_uid:
            raise PermissionError("Only the owner may quarantine outputs")
        with self.session.mutex():
            catalog, state = self._snapshot()
            if name not in catalog["campaigns"]:
                raise ValueError("Unknown campaign")
            campaign = catalog["campaigns"][name]
            spec = campaign["spec"]
            runner = spec["runner"]
            if self.runners[runner].validate is None:
                raise ValueError("Audit requires an output validator")
            claims = []
            for uid, record in state["done"].items():
                if record["campaign"] != name:
                    continue
                key = uid.split("/", 1)[1]
                claims.append(
                    Claim(
                        name,
                        runner,
                        key,
                        record.get("device", ""),
                        campaign["release"],
                        record["attempt"],
                        Shard.decode(spec["tasks"][key]).cache_key,
                        copy.deepcopy(spec.get("records", {}).get(key)),
                    )
                )
        invalid = [c for c in claims if not self._valid(c)]
        moved = []
        if quarantine and invalid:
            with self.session.mutex():
                state = self._snapshot()[1]
                for c in invalid:
                    old = state["done"].get(c.key)
                    if old and old["attempt"] == c.attempt:
                        state["failed"][c.key] = dict(
                            state["done"].pop(c.key), rc=1, reason="audit"
                        )
                        moved.append(c.key)
                self._save(state, moved)
                self.events(("quarantine", uid, state["failed"][uid]) for uid in moved)
        return {
            "checked": len(claims),
            "invalid": [c.key for c in invalid],
            "quarantined": moved,
        }

    def complete(self, claim, rc):
        return self.complete_many([(claim, rc)])[0]

    def complete_many(self, results, *, release=(), durations=None):
        """Commit a batch atomically. None marks a scheduled retry."""
        checked = []
        for claim, rc in results:
            if type(rc) is not int:
                raise TypeError("Expected integer exit status")
            checked.append((claim, rc, rc != 0 or self._valid(claim)))
        return self._settle(checked, release, durations)

    def _settle(self, checked, release=(), durations=None, *, archive=None):
        if not checked and not release:
            return []
        with self.session.mutex():
            state = self._snapshot()[1]
            events = []
            outcomes = []
            for claim in release:
                actor = self._take(state, claim)
                if actor.get("retries"):
                    state["failed"][claim.key] = dict(actor, retry=True)
                events.append(("returned", claim.key, actor))
            for claim, rc, valid in checked:
                actor = self._take(state, claim)
                if archive is not None:
                    actor["log_archive"] = archive
                if durations is not None:
                    actor["execution_seconds"] = durations[claim.attempt]
                runner = self.runners[claim.runner]
                retries = actor.get("retries", 0)
                retry = rc in runner.retry_codes and retries < runner.max_retries
                if not valid:
                    rc = 1
                field = "failed" if rc else "done"
                receipt = {
                    k: actor[k] for k in ("campaign", "manifest", "attempt", "device")
                }
                receipt["rc"] = rc
                if not valid:
                    receipt["reason"] = "validation"
                if retry:
                    receipt.update(retry=True, retries=retries + 1)
                state[field][claim.key] = receipt
                events.append(
                    ("retried" if retry else field, claim.key, dict(actor, rc=rc))
                )
                outcomes.append(None if retry else rc)
            self._save(state, [key for kind, key, _ in events if kind == "done"])
            self.events(events)
            return outcomes

    def _take(self, state, claim):
        actor = state["busy"].pop(claim.key, None)
        if (
            not actor
            or actor["token"] != self.session.worker["token"]
            or actor["attempt"] != claim.attempt
            or actor.get("cache_key", "") != claim.cache_key
        ):
            raise RuntimeError("Lost task ownership")
        return actor
