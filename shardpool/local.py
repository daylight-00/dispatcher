"""Bounded local work under shared leases, with one settlement per reservation."""

import json
import os
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from .queue import Shard
from .resident import Client


def _publish_logs(directory, dest):
    # Only include explicit attempt logs. Project scratch may contain inputs.
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with ZipFile(tmp, "w", compression=ZIP_STORED) as archive:
            for path in directory.glob("*.log"):
                archive.write(path, path.name)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _permitted(queue, catalog, group, remaining):
    # Claims hold their original capacity and priority. A drain for a different
    # allocation must not cause work to be returned by this worker.
    if catalog["drain"] or queue.job in catalog.get("draining_jobs", ()):
        return False
    campaign = catalog["campaigns"][group[0].campaign]
    if queue.blocked(campaign):
        return False
    removed = campaign.get("removed", ())
    tasks = campaign["spec"]["tasks"]
    return all(
        c.shard not in removed and Shard.decode(tasks[c.shard]).seconds <= remaining
        for c in group
    )


def run_window(queue, claims, scratch, launch, wait, stop, end):
    """Run already leased requests. Only the shared pool commits completion."""
    waiting = defaultdict(deque)
    grouped = defaultdict(list)
    for c in claims:
        grouped[c.device, c.wave].append(c)
    for (device, _), group in grouped.items():
        waiting[device].append(group)

    active = {}
    durations = {}
    finished = []
    stopped = False
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        directory = Path(tmp)
        logs = directory / "logs"
        logs.mkdir()
        (directory / "claims.json").write_text(
            json.dumps([[c.key, c.device, c.wave, c.attempt] for c in claims])
        )

        def finish(group, codes, started):
            nonlocal stopped
            elapsed = time.monotonic() - started
            for c, rc in zip(group, codes, strict=True):
                valid = rc != 0 or queue._valid(c)
                finished.append((c, rc, valid))
                durations[c.attempt] = elapsed
                if rc or not valid:
                    stopped = True

        try:
            while True:
                for device, (group, proc, started) in list(active.items()):
                    rc = proc.poll()
                    if rc is not None:
                        del active[device]
                        finish(group, rc if isinstance(proc, Client) else [rc], started)
                ready = [
                    d for d, groups in waiting.items() if groups and d not in active
                ]
                if ready and not stopped:
                    catalog = queue.catalog()
                    for d in ready:
                        group = waiting[d][0]
                        if stop() or not _permitted(
                            queue, catalog, group, end - time.time()
                        ):
                            stopped = True
                            break
                        waiting[d].popleft()
                        started = time.monotonic()
                        try:
                            proc = launch(group, logs)
                        except (
                            OSError,
                            ValueError,
                            TypeError,
                            KeyError,
                            RuntimeError,
                        ) as exc:
                            print("launch failed", d, repr(exc), flush=True)
                            finish(group, [127] * len(group), started)
                            break
                        else:
                            active[d] = (group, proc, started)
                if not active:
                    break
                wait({d: (g, p) for d, (g, p, _) in active.items()})
        finally:
            for _, proc, _ in active.values():
                if isinstance(proc, Client):
                    proc.close()
                else:
                    if proc.poll() is None:
                        proc.terminate()
                    proc.wait()
        returned = [c for groups in waiting.values() for group in groups for c in group]
        archive = None
        if finished:
            archive = queue.runtime / "logs" / (claims[0].attempt + ".zip")
            _publish_logs(logs, archive)
            print(
                "local batch",
                len(finished),
                "returned",
                len(returned),
                archive,
                flush=True,
            )
        outcomes = queue._settle(
            finished, returned, durations, archive=archive.name if archive else None
        )
        return any(outcomes)
