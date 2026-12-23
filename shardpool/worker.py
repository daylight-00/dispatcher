"""Run a finite allocation. No submission, idle daemon or shell command input."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from .queue import Queue


def work(queue, devices, end, *, poll=1):
    live = {}
    failed = False
    draining = False

    def stop(*args):
        nonlocal draining
        draining = True

    previous = {s: signal.signal(s, stop) for s in (signal.SIGUSR1, signal.SIGTERM)}
    try:
        while True:
            for gpu, (claim, proc) in list(live.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                rc = queue.complete(claim, rc)
                print("finish", claim.key, rc, flush=True)
                failed |= bool(rc)
                del live[gpu]
            launched_error = False
            free = [d for d in devices if d not in live]
            if free and not draining:
                for claim in queue.reserve(free, end - time.time()):
                    log = queue.runtime / "logs" / (claim.attempt + ".log")
                    try:
                        command = list(queue.command(claim))
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=claim.device)
                        env.pop("SHARDPOOL_CACHE_DIR", None)
                        if claim.cache_key:
                            env["SHARDPOOL_CACHE_DIR"] = str(
                                queue.runtime.absolute() / "cache" / claim.cache_key
                            )
                        with log.open("xb") as stream:
                            proc = subprocess.Popen(
                                command,
                                stdout=stream,
                                stderr=subprocess.STDOUT,
                                pass_fds=(queue.session.session.fileno(),),
                                start_new_session=True,
                                env=env,
                            )
                    except (
                        OSError,
                        ValueError,
                        TypeError,
                        KeyError,
                        RuntimeError,
                    ) as exc:
                        print("launch failed", claim.key, repr(exc), flush=True)
                        queue.complete(claim, 127)
                        launched_error = True
                        failed = True
                        continue
                    live[claim.device] = (claim, proc)
                    print("start", claim.key, claim.device, log, flush=True)
            if not live:
                if launched_error:
                    # A launch error may leave other campaigns ready. Retry
                    # scheduling once after failed starts, never wait for new work.
                    continue
                if draining or not queue.waiting_for_cache:
                    return int(failed)
            time.sleep(poll)
    finally:
        for _, proc in live.values():
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
        for s, handler in previous.items():
            signal.signal(s, handler)


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate manifest field: {key}")
        result[key] = value
    return result


def cli(root, runners, version):
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    for action in ("init", "status", "drain", "undrain", "worker", "history"):
        cmd.add_parser(action)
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
    queue = Queue(root, runners, version, job)
    if args.action == "init":
        queue.init()
        return 0
    with queue:
        if args.action == "worker":
            devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
            if (
                not job.isdecimal()
                or not all(devices)
                or len(set(devices)) != len(devices)
            ):
                parser.error("Expected Slurm GPU allocation")
            return work(queue, devices, int(os.environ["SLURM_JOB_END_TIME"]))
        if args.action == "history":
            print(json.dumps(queue.catalog()["history"], indent=2))
            return 0
        if args.action != "status":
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
