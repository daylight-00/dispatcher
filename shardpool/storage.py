"""Cross-allocation queue for shared filesystems with atomic directory rename."""

import errno
import fcntl
import json
import os
import pwd
import random
import re
import subprocess
import time
import uuid
from contextlib import contextmanager


def acquire(handle):
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def publish(path, data):
    tmp = path.with_name("." + uuid.uuid4().hex)
    with tmp.open("x") as out:
        json.dump(data, out, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


FINAL = {
    "COMPLETED",
    "CANCELLED",
    "TIMEOUT",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "BOOT_FAIL",
    "DEADLINE",
}


def _controller_terminal(ids):
    """Check exact job records when the accounting service is unreachable."""
    confirmed = set()
    deadline = time.monotonic() + 5
    for job in sorted(ids):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            row = subprocess.run(
                ["scontrol", "-o", "show", "job", job],
                check=True,
                text=True,
                capture_output=True,
                timeout=remaining,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        if "\n" in row or not row.startswith(f"JobId={job} "):
            continue
        states = re.findall(r"(?:^|\s)JobState=(\S+)", row)
        if len(states) == 1 and states[0] in FINAL:
            confirmed.add(job)
    return confirmed


def terminal_jobs(jobs):
    """Missing, hidden or ambiguous accounting records never release ownership."""
    ids = {j for j in jobs if j.isdecimal()}
    if not ids:
        return set()
    try:
        result = subprocess.run(
            ["sacct", "-X", "-nP", "-j", ",".join(sorted(ids)), "-o", "JobIDRaw,State"],
            check=True,
            text=True,
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return _controller_terminal(ids)
    states = {}
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) >= 2 and fields[0] in ids and fields[1].strip():
            states.setdefault(fields[0], set()).add(fields[1].split()[0])
    return {job for job, seen in states.items() if seen <= FINAL}


class Session:
    """Local file locks cover parent/child lifetime. Cross-node claims use rename."""

    def __init__(self, root, job):
        self.root = root
        self.locks = root / "leases"
        self.worker = {
            "user": pwd.getpwuid(os.geteuid()).pw_name,
            "job": job,
            "node": os.uname().nodename,
            "pid": os.getpid(),
            "restart": int(os.getenv("SLURM_RESTART_COUNT", "0")),
            "token": uuid.uuid4().hex,
        }
        self.path = self.locks / ("worker-" + self.worker["token"])
        self.session = self.path.open("x+")
        if not acquire(self.session):
            raise RuntimeError("Session lease unavailable")
        self.next_probe = 0

    def close(self):
        self.session.close()

    def gone(self, worker, terminal):
        if (
            worker["job"]
            and worker["job"] == self.worker["job"]
            and worker["restart"] < self.worker["restart"]
        ):
            return True
        if worker["node"] != self.worker["node"]:
            return worker["job"] in terminal
        if worker["token"] == self.worker["token"]:
            return False
        with (self.locks / ("worker-" + worker["token"])).open("r+") as lease:
            return acquire(lease)

    def reconcile(self, state):
        remote = {
            w["job"] for w in state["busy"].values() if w["node"] != self.worker["node"]
        }
        terminal = set()
        if remote and time.monotonic() >= self.next_probe:
            terminal = terminal_jobs(remote)
            self.next_probe = time.monotonic() + 300
        lost = {}
        for key, actor in list(state["busy"].items()):
            if self.gone(actor, terminal):
                lost[key] = state["busy"].pop(key)
        return lost

    @contextmanager
    def mutex(self):
        # A populated directory cannot replace another populated directory.
        # A unique filename fences stale cleanup even if the gate changed hands.
        name = uuid.uuid4().hex
        stage = self.root / (".enter-" + name)
        gate = self.root / ".gate"
        stage.mkdir()
        (stage / name).write_text(json.dumps(self.worker))
        start = time.monotonic()
        probe = start + 2
        delay = 0.02
        jitter = random.SystemRandom()
        try:
            while True:
                try:
                    stage.rename(gate)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                        raise
                now = time.monotonic()
                if now - start > 180:
                    raise TimeoutError("Pool gate still owned, refusing to override")
                if now >= probe:
                    try:
                        owner = next(gate.iterdir())
                        worker = json.loads(owner.read_text())
                        remote = worker["node"] != self.worker["node"]
                        terminal = terminal_jobs([worker["job"]]) if remote else set()
                        if self.gone(worker, terminal):
                            owner.unlink()
                        probe = now + (60 if remote else 2)
                    except (FileNotFoundError, StopIteration):
                        probe = now + 2
                    except OSError as exc:
                        # NFS can return ESTALE while a concurrent rename replaces
                        # the gate being inspected. Never infer owner death from it.
                        if exc.errno != errno.ESTALE:
                            raise
                        probe = now + 2
                # Spread out competing metadata operations on shared storage.
                time.sleep(jitter.uniform(delay / 2, delay))
                delay = min(0.25, delay * 2)
            try:
                yield
            finally:
                (gate / name).unlink()
                # Leave the empty directory in place for the next atomic rename.
        finally:
            if stage.exists():
                (stage / name).unlink()
                stage.rmdir()
