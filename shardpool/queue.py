"""Immutable task definitions, owner-managed policy and shared claim state."""

import hashlib
import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .cache import cache_ready
from .storage import Session, publish


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def identifier(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", name):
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
class Claim:
    campaign: str
    runner: str
    shard: str
    device: str
    release: str
    attempt: str
    cache_key: str = ""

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
        definitions = {}
        for name, runner in runners.items():
            identifier(name)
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
            for key in spec["keys"]:
                uid = runner + "/" + key
                if (
                    uid in keys
                    or self.runners[runner].describe(key) != spec["tasks"][key]
                ):
                    raise ValueError("Unknown or duplicate shard")
                keys[uid] = name
        self.cached = raw, data, keys
        return data

    def read(self):
        self.catalog()
        data = json.loads(self.state.read_bytes())
        seen = set()
        for field in ("busy", "done", "failed"):
            for uid, actor in data[field].items():
                if (
                    uid in seen
                    or self.cached[2].get(uid) != actor["campaign"]
                    or actor["manifest"]
                    != self.cached[1]["campaigns"][actor["campaign"]]["sha256"]
                ):
                    raise ValueError("Unknown or duplicate state entry")
                seen.add(uid)
        return data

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
    ):
        if os.geteuid() != self.root.stat().st_uid:
            raise PermissionError("Only the owner may manage campaigns")
        if priority is not None and (type(priority) is not int or priority < 0):
            raise ValueError("Expected a non-negative priority")
        with self.session.mutex():
            # Edit a private copy so a rejected change cannot affect the live view.
            self.catalog()
            data = json.loads(self.cached[0])
            campaigns = data["campaigns"]
            if action == "add":
                identifier(name)
                if name in campaigns:
                    raise ValueError("Campaign already exists")
                reg = self.runners[runner]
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
                    "tasks": {k: reg.describe(k) for k in keys},
                }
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
                c = campaigns[name]
                if action in ("pause", "resume"):
                    c["pause"] = action == "pause"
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
                }
            )
            publish(self.control, data)

    def blocked(self, c):
        return c["pause"] or (
            self.runners[c["spec"]["runner"]].gated and not c["release"]
        )

    def status(self):
        with self.session.mutex():
            catalog = self.catalog()
            state = self.read()
            counts = {
                k: Counter(v["campaign"] for v in entries.values())
                for k, entries in state.items()
            }
            result = {}
            for name, c in catalog["campaigns"].items():
                n = len(c["spec"]["keys"])
                nums = {k: counter[name] for k, counter in counts.items()}
                result[name] = {
                    "runner": c["spec"]["runner"],
                    "priority": c["priority"],
                    "held": self.blocked(c),
                    "total": n,
                    "pending": n - sum(nums.values()),
                    **nums,
                }
            return {
                "drain": catalog["drain"],
                "campaigns": result,
                "active": {
                    key: [v["job"], v["device"]] for key, v in state["busy"].items()
                },
            }

    def reserve(self, devices, seconds):
        self.waiting_for_cache = False
        if not devices:
            return []
        if len(set(devices)) != len(devices) or not all(devices):
            raise ValueError("Invalid GPU mask")
        with self.session.mutex():
            catalog = self.catalog()
            state = self.read()
            lost = self.session.reconcile(state)
            for uid, actor in lost.items():
                self.event("interrupted", uid, actor)
            busy = state["busy"]
            occupied = {v["exclusive"] for v in busy.values() if v["exclusive"]}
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
            blocked = {v["campaign"] for v in state["failed"].values()}
            used = set(busy) | set(state["done"])
            claims = []
            order = sorted(
                catalog["campaigns"].items(),
                key=lambda item: (item[1]["priority"], item[1]["order"]),
            )
            for name, c in order:
                if catalog["drain"] or len(claims) == len(devices):
                    break
                if name in blocked or self.blocked(c):
                    continue
                runner = c["spec"]["runner"]
                reg = self.runners[runner]
                for key in c["spec"]["keys"]:
                    if len(claims) == len(devices):
                        break
                    uid = runner + "/" + key
                    task = Shard(*c["spec"]["tasks"][key])
                    if (
                        uid in used
                        or task.seconds > seconds
                        or task.exclusive in occupied
                    ):
                        continue
                    # Same prerequisite, one probe per runner and transaction.
                    if task.ready_key:
                        group = (runner, task.ready_key)
                        if group not in readiness:
                            readiness[group] = reg.ready(key)
                        if not readiness[group]:
                            continue
                    elif not reg.ready(key):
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
                        occupied.add(task.exclusive)
                    device = devices[len(claims)]
                    attempt = f"{self.session.worker['token']}-{time.time_ns()}"
                    claim = Claim(
                        name, runner, key, device, c["release"], attempt, task.cache_key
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
