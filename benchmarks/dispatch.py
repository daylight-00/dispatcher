"""Synthetic warm-queue service times. Run with python -m benchmarks.dispatch."""

import argparse
import statistics
import tempfile
import time
from pathlib import Path

from shardpool import Queue, Runner, Shard


def measure(parent, n, slots, journal, grouped, repeats):
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        keys = [f"k{i:07d}" for i in range(n)]
        runners = {"x": Runner(dict.fromkeys(keys, Shard(10)), lambda key, release: ())}
        q = Queue(Path(directory) / "pool", runners, "bench", journal=journal)
        q.init()
        with q:
            q.manage("add", "demo", runner="x")
            manifest = q.catalog()["campaigns"]["demo"]["sha256"]
            done = {
                "x/" + key: {
                    "campaign": "demo",
                    "manifest": manifest,
                    "attempt": f"{i:052}",
                    "rc": 0,
                }
                for i, key in enumerate(keys[: int(n * 0.9)])
            }
            # Seed an isolated fixture in one transaction, then warm the reader.
            with q.session.mutex():
                q._save({"busy": {}, "done": done, "failed": {}}, done)
                q._snapshot()
            devices = list(map(str, range(slots)))
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                claims = q.reserve(devices, 3600)
                if len(claims) != slots:
                    raise RuntimeError("Not enough pending work")
                if grouped:
                    q.complete_many([(c, 0) for c in claims])
                else:
                    for c in claims:
                        q.complete(c, 0)
                times.append(1000 * (time.perf_counter() - start) / slots)
            return statistics.median(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=None)
    parser.add_argument("--size", type=int, nargs="+", default=[1000, 21736])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    print("keys slots journal grouped median_ms_per_shard")
    for size in args.size:
        if args.repeats < 1 or size < 40 * args.repeats:
            parser.error("Provide at least 40 keys per repeat")
        for slots, journal, grouped in [
            (1, False, False),
            (1, True, False),
            (4, False, False),
            (4, True, False),
            (4, True, True),
        ]:
            median = measure(
                args.directory, size, slots, journal, grouped, args.repeats
            )
            print(size, slots, journal, grouped, round(median, 2), flush=True)
