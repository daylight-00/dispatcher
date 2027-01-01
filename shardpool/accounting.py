"""Read-only measurements from attempt events, independent of experiment data."""

import json
import math
from collections import defaultdict


def report(path, size, allocations):
    def counters():
        return {
            "attempts": 0,
            "done": 0,
            "failed": 0,
            "retried": 0,
            "interrupted": 0,
            "gpu_seconds": 0.0,
            "cpu_seconds": 0.0,
            "retry_slot_seconds": 0.0,
        }

    jobs, campaigns = defaultdict(counters), defaultdict(counters)
    pending, finished = set(), set()
    if size:
        with path.open("rb") as stream:
            while stream.tell() < size:
                line = stream.readline()
                if stream.tell() > size or not line.endswith(b"\n"):
                    raise ValueError("Incomplete event, retry when the writer finishes")
                e = json.loads(line)
                action = e["action"]
                if action == "claim":
                    pending.add(e["attempt"])
                    continue
                if action == "returned":
                    pending.discard(e["attempt"])
                    continue
                if action not in ("done", "failed", "retried", "interrupted"):
                    continue
                attempt = e["attempt"]
                if attempt in finished:
                    raise ValueError("Duplicate terminal attempt")
                finished.add(attempt)
                pending.discard(attempt)
                for row in jobs[e["job"]], campaigns[e["campaign"]]:
                    row["attempts"] += 1
                    row[action] += 1
                    # Detection time can be much later than actual interruption.
                    if action == "interrupted":
                        continue
                    seconds = max(
                        0.0, e.get("execution_seconds", e["time"] - e["started"])
                    ) / e.get("batch_size", 1)
                    if e.get("kind", "gpu") == "gpu":
                        row["gpu_seconds"] += seconds
                    row["cpu_seconds"] += seconds * e.get("cpus", 0)
                    if e.get("retries", 0):
                        row["retry_slot_seconds"] += seconds
    if not isinstance(allocations, dict):
        raise TypeError("Expected allocated GPU-seconds by job")
    for job, seconds in allocations.items():
        if (
            not isinstance(job, str)
            or not job.isdecimal()
            or type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            raise ValueError("Invalid job ID or allocated GPU-seconds")
        row = jobs[job]
        row["allocated_gpu_seconds"] = seconds
        row["unattributed_gpu_seconds"] = seconds - row["gpu_seconds"]
    return {
        "jobs": dict(jobs),
        "campaigns": dict(campaigns),
        "open_attempts": len(pending - finished),
    }
