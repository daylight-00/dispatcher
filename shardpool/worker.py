"""Dispatch registered tasks within a finite Slurm allocation."""

import argparse
import json
import os
import select
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from .local import run_window
from .queue import Queue
from .resident import Client
from .resources import DEFAULT_GPU, Resources, bind, bindings


def _launch(queue, group, resources, cpus, clients, *, scratch=None, logs=None):
    claim = group[0]
    device = claim.device
    config = queue.runners[claim.runner].resident
    scope = (claim.runner, claim.campaign, claim.release, claim.cache_key)
    client = clients.get(device)
    if client and (
        config is None or client.scope != scope or client.proc.poll() is not None
    ):
        clients.pop(device).close()
        client = None
    commands = [list(queue.command(c)) for c in group]
    if config is None and not commands[0]:
        raise ValueError("Empty command")
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES=device if resources.kind == "gpu" else ""
    )
    env.pop("SHARDPOOL_SCRATCH", None)
    if scratch:
        env["SHARDPOOL_SCRATCH"] = str(scratch)
    env.pop("SHARDPOOL_CACHE_DIR", None)
    if claim.cache_key:
        env["SHARDPOOL_CACHE_DIR"] = str(
            queue.runtime.absolute() / "cache" / claim.cache_key
        )
    lease = queue.session.session.fileno()
    log = (logs or queue.runtime / "logs") / (claim.attempt + ".log")
    if config is None:
        with log.open("xb") as stream:
            return subprocess.Popen(
                bind(commands[0], cpus, env),
                stdout=stream,
                stderr=subprocess.STDOUT,
                pass_fds=(lease,),
                start_new_session=True,
                env=env,
            )
    if client is None:
        client = clients[device] = Client(
            config,
            scope,
            cpus,
            env,
            lease,
            queue.runtime / "logs" / log.with_suffix(".resident.log").name,
        )
    for c in group:
        (log.parent / (c.attempt + ".log")).write_text(
            "Resident stderr: " + client.log.name + "\n"
        )
    try:
        client.submit(group, commands)
    except (OSError, ValueError, TypeError, RuntimeError):
        clients.pop(device).close()
        raise
    return client


def _wait(live, poll):
    clients = [proc for _, proc in live.values() if isinstance(proc, Client)]
    if not clients:
        time.sleep(poll)
        return
    timeout = min(poll, max(0, min(c.deadline for c in clients) - time.monotonic()))
    select.select(
        [c.proc.stdout for c in clients],
        [c.proc.stdin for c in clients if c.pending],
        [],
        timeout,
    )


def work(
    queue,
    devices,
    end,
    *,
    poll=1,
    wait_for_work=False,
    resources=DEFAULT_GPU,
    local_batch=0,
    scratch_dir=None,
):
    if type(local_batch) is not int or not 0 <= local_batch <= 256:
        raise ValueError("Expected local batch depth in 0..256")
    options = {"poll": poll, "wait_for_work": wait_for_work, "resources": resources}
    if not local_batch:
        if scratch_dir is not None:
            raise ValueError("Scratch directory requires local batching")
        return _work(queue, devices, end, **options)
    base = scratch_dir or os.environ.get("SLURM_TMPDIR") or "/tmp"
    with tempfile.TemporaryDirectory(prefix="shardpool-", dir=base) as scratch:
        return _work(
            queue,
            devices,
            end,
            local_batch=local_batch,
            scratch=Path(scratch).resolve(),
            **options,
        )


def _work(
    queue, devices, end, *, poll, wait_for_work, resources, local_batch=0, scratch=None
):
    affinity = bindings(devices, resources)
    clients = {}
    live = {}
    failed = False
    draining = False
    idle_polls = 1

    def stop(*args):
        nonlocal draining
        draining = True

    previous = {s: signal.signal(s, stop) for s in (signal.SIGUSR1, signal.SIGTERM)}
    try:
        while True:
            finished = []
            for gpu, (group, proc) in list(live.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                codes = rc if isinstance(proc, Client) else [rc]
                finished.extend(zip(group, codes, strict=True))
                del live[gpu]
            for (claim, _), rc in zip(
                finished, queue.complete_many(finished), strict=True
            ):
                print(
                    "finish", claim.key, rc if rc is not None else "retry", flush=True
                )
                failed |= bool(rc)
            if not live and (draining or time.time() >= end):
                return int(failed)
            launched_error = False
            free = [d for d in devices if d not in live]
            if free and not draining:
                claims = queue.reserve(
                    free,
                    end - time.time(),
                    resources=resources,
                    batch=True,
                    depth=local_batch or 1,
                )
                if local_batch and claims:
                    failed |= run_window(
                        queue,
                        claims,
                        scratch,
                        lambda group, logs: _launch(
                            queue,
                            group,
                            resources,
                            affinity.get(group[0].device),
                            clients,
                            scratch=scratch,
                            logs=logs,
                        ),
                        lambda active: _wait(active, poll),
                        lambda: draining,
                        end,
                    )
                    idle_polls = 1
                    continue
                groups = {}
                for claim in claims:
                    groups.setdefault(claim.device, []).append(claim)
                for device, group in groups.items():
                    try:
                        proc = _launch(
                            queue, group, resources, affinity.get(device), clients
                        )
                    except (
                        OSError,
                        ValueError,
                        TypeError,
                        KeyError,
                        RuntimeError,
                    ) as exc:
                        if device in clients:
                            clients.pop(device).close()
                        print("launch failed", device, repr(exc), flush=True)
                        failed |= any(queue.complete_many([(c, 127) for c in group]))
                        launched_error = True
                        continue
                    live[device] = (group, proc)
                    for claim in group:
                        print(
                            "start",
                            claim.key,
                            device,
                            queue.runtime / "logs" / (claim.attempt + ".log"),
                            flush=True,
                        )
            if launched_error and not live:
                # Check other campaigns now. Failed claims require explicit retry.
                idle_polls = 1
                continue
            if live or queue.waiting_for_cache:
                idle_polls = 1
                _wait(live, poll)
                continue
            if queue.drain_requested:
                return int(failed)
            mode = queue.wait_mode(queue.job) if queue.job else "default"
            if mode == "off" or (mode == "default" and not wait_for_work):
                return int(failed)
            # Back off shared filesystem access, but check signals every poll.
            for _ in range(idle_polls):
                remaining = end - time.time()
                if draining or remaining <= 0:
                    return int(failed)
                time.sleep(min(poll, remaining))
            idle_polls = min(2 * idle_polls, 4)
    finally:
        for _, proc in live.values():
            if not isinstance(proc, Client):
                if proc.poll() is None:
                    proc.terminate()
                proc.wait()
        for client in clients.values():
            client.close()
        for s, handler in previous.items():
            signal.signal(s, handler)


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate manifest field: {key}")
        result[key] = value
    return result


def cli(root, runners, version, *, journal=False):
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    for action in ("drain", "undrain"):
        cmd.add_parser(action).add_argument("--job")
    audit = cmd.add_parser("audit")
    audit.add_argument("name")
    audit.add_argument("--quarantine", action="store_true")
    cmd.add_parser("accounting").add_argument(
        "--allocations",
        type=Path,
        help="JSON object of job ID to allocated GPU-seconds",
    )
    for action in ("init", "status", "history", "recover"):
        cmd.add_parser(action)
    wait = cmd.add_parser("wait", help="Show or change idle waiting for one allocation")
    wait.add_argument("job", help="Slurm job ID")
    wait.add_argument("mode", nargs="?", choices=("on", "off", "default"))
    worker = cmd.add_parser("worker")
    worker.add_argument("--poll", type=float, default=1.0)
    worker.add_argument(
        "--local-batch",
        type=int,
        default=0,
        help="Lease up to N groups per slot and settle them together",
    )
    worker.add_argument("--scratch-dir", type=Path)
    worker.add_argument("--cpu-slots", type=int)
    worker.add_argument("--cpus-per-slot", type=int)
    worker.add_argument("--memory-mb", type=int, default=0)
    worker.add_argument("--gpu-memory-mb", type=int, default=0)
    worker.add_argument("--label", action="append", default=[])
    worker.add_argument(
        "--wait-for-work",
        action="store_true",
        help="Keep polling an empty pool until drain or the Slurm allocation ends.",
    )
    capacity = cmd.add_parser("capacity")
    capacity.add_argument("count", type=int)
    capacity.add_argument("resources", nargs="+")
    for action in (
        "pause",
        "resume",
        "retry",
        "priority",
        "authorize",
        "add",
        "remove",
        "restore",
    ):
        sub = cmd.add_parser(action)
        sub.add_argument("name")
        if action == "priority":
            sub.add_argument("priority", type=int)
        elif action == "authorize":
            sub.add_argument("release")
        elif action in ("add", "remove", "restore"):
            source = sub.add_mutually_exclusive_group(required=action == "add")
            if action == "add":
                sub.add_argument("runner", choices=sorted(runners))
                sub.add_argument("--priority", type=int, default=1)
                sub.add_argument("--hold", action="store_true")
                source.add_argument(
                    "--manifest",
                    type=Path,
                    help="JSON map of shard IDs to parameter objects",
                )
            source.add_argument("--all", action="store_true")
            source.add_argument(
                "--file", type=Path, help="One registered shard ID per line"
            )
            source.add_argument("--keys", nargs="+")
    args = parser.parse_args()
    job = os.getenv("SLURM_JOB_ID", "")
    queue = Queue(root, runners, version, job, journal=journal)
    if args.action == "init":
        queue.init()
        return 0
    with queue:
        if args.action == "wait":
            try:
                if args.mode is not None:
                    queue.set_wait_mode(args.job, args.mode)
                mode = queue.wait_mode(args.job)
            except (OSError, ValueError) as error:
                parser.error(str(error))
            print(json.dumps({"job": args.job, "mode": mode}))
            return 0
        if args.action == "worker":
            kind = "gpu" if args.cpu_slots is None else "cpu"
            if kind == "cpu":
                if not 1 <= args.cpu_slots <= len(os.sched_getaffinity(0)):
                    parser.error("Invalid CPU slot count")
                devices = [f"cpu{i}" for i in range(args.cpu_slots)]
            else:
                devices = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
            cpus = (
                args.cpus_per_slot
                if args.cpus_per_slot is not None
                else int(kind == "cpu")
            )
            try:
                resources = Resources(
                    kind, cpus, args.memory_mb, args.gpu_memory_mb, tuple(args.label)
                )
                bindings(devices, resources)
            except ValueError as error:
                parser.error(str(error))
            if not 0 <= args.local_batch <= 256 or (
                args.scratch_dir and not args.local_batch
            ):
                parser.error("Expected --local-batch 1..256 when using scratch")
            if not 0 < args.poll <= 60:
                parser.error("Expected poll interval in (0, 60]")
            if (
                not os.environ.get("SLURM_JOB_END_TIME", "").isdecimal()
                or not job.isdecimal()
                or not all(devices)
                or len(set(devices)) != len(devices)
            ):
                parser.error("Expected Slurm allocation with valid slots")
            return work(
                queue,
                devices,
                int(os.environ["SLURM_JOB_END_TIME"]),
                poll=args.poll,
                local_batch=args.local_batch,
                scratch_dir=args.scratch_dir,
                wait_for_work=args.wait_for_work,
                resources=resources,
            )
        if args.action == "recover":
            print(json.dumps(queue.recover(), indent=2))
            return 0
        if args.action == "accounting":
            try:
                allocations = (
                    json.loads(
                        args.allocations.read_text(), object_pairs_hook=_unique_object
                    )
                    if args.allocations
                    else {}
                )
                print(json.dumps(queue.accounting(allocations), indent=2))
            except (ValueError, TypeError, OSError) as error:
                parser.error(str(error))
            return 0
        if args.action == "audit":
            try:
                result = queue.audit(args.name, quarantine=args.quarantine)
            except (OSError, ValueError) as error:
                parser.error(str(error))
            print(json.dumps(result, indent=2))
            return int(bool(result["invalid"]))
        if args.action == "history":
            print(json.dumps(queue.catalog()["history"], indent=2))
            return 0
        if args.action == "capacity":
            try:
                queue.set_capacities(dict.fromkeys(args.resources, args.count))
            except (OSError, TypeError, ValueError, RuntimeError) as error:
                parser.error(str(error))
        elif args.action != "status":
            options = vars(args).copy()
            file = options.pop("file", None)
            manifest = options.pop("manifest", None)
            options.pop("all", None)
            try:
                if file:
                    options["keys"] = file.read_text().splitlines()
                if manifest:
                    records = json.loads(
                        manifest.read_text(), object_pairs_hook=_unique_object
                    )
                    if not isinstance(records, dict):
                        raise ValueError(
                            "Expected a JSON map of shard IDs to parameter objects"
                        )
                    options["records"] = records
                queue.manage(**options)
            except (OSError, ValueError, TypeError) as error:
                parser.error(str(error))
        print(json.dumps(queue.status(), indent=2))
    return 0
