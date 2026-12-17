"""Contention, publication and recovery on a shared cache namespace."""

import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from shardpool import Queue, Runner, Shard, shared_cache, work

CHILD = """
import sys, time
from pathlib import Path
from shardpool import shared_cache

root = Path(sys.argv[1])
key = sys.argv[2]
def build(stage):
    with (root/'builds').open('a') as out:
        print(key,file=out)
    (stage/'tensor.tmp').write_bytes(b'incomplete')
    time.sleep(.12)
    (stage/'tensor.tmp').rename(stage/'tensor')
    (stage/'tensor').write_bytes(b'complete')

folder = shared_cache(build)
assert (folder/'tensor').read_bytes() == b'complete'
with (root/'readers').open('a') as out:
    print(key, file=out)
# Readers must start even while the first fit is running.
for _ in range(500):
    if len((root/'readers').read_text().splitlines()) >= 4:
        break
    time.sleep(.01)
else:
    sys.exit(5)
"""


def queue(root, job="", cache="fold0"):
    tasks = {str(i): Shard(1, cache_key=cache) for i in range(8)}
    tasks["other"] = Shard(1, cache_key="fold1")
    run = Runner(
        tasks, lambda key, release: [sys.executable, "-c", CHILD, str(root), key]
    )
    return Queue(root, {"fit": run}, "v1", job)


def race(root, job):
    with queue(root, job) as q:
        raise SystemExit(work(q, ["0", "1"], time.time() + 20, poll=0.02))


class CacheTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name) / "q"
        self.q = queue(self.root)
        self.q.init()
        self.enterContext(self.q)
        self.cache = self.root / "runtime/cache/fold0"
        self.enterContext(patch.dict(os.environ, SHARDPOOL_CACHE_DIR=str(self.cache)))

    def test_simultaneous_jobs(self):
        self.q.manage("add", "first", runner="fit", keys=["0", "1", "2", "3"])
        self.q.manage("add", "second", runner="fit", keys=["4", "5", "6", "7"])
        ctx = multiprocessing.get_context("spawn")
        workers = [ctx.Process(target=race, args=(self.root, str(n))) for n in (11, 22)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(25)
            if w.is_alive():
                w.kill()
                w.join()
            self.assertEqual(w.exitcode, 0)
        self.assertEqual(len((self.root / "builds").read_text().splitlines()), 1)
        self.assertEqual(
            sorted((self.root / "readers").read_text().splitlines()), list("01234567")
        )
        self.assertEqual(len(self.q.read()["done"]), 8)

    def test_cross_campaign_and_other_keys(self):
        self.q.manage("add", "first", runner="fit", keys=["0"])
        self.q.manage("add", "second", runner="fit", keys=["1", "other", "2"])
        claims = self.q.reserve(["0", "1", "2"], 10)
        self.assertEqual([x.shard for x in claims], ["0", "other"])
        with queue(self.root, "22") as remote:

            def build(stage):
                (stage / "tmp").touch()
                self.assertFalse(self.cache.exists())
                self.assertFalse(remote.reserve(["0"], 10))
                self.assertTrue(remote.waiting_for_cache)

            shared_cache(build)
            self.assertEqual(len(remote.reserve(["0", "1"], 10)), 2)
            shared_cache(lambda stage: self.fail("second build"))
            self.assertEqual(len(self.q.read()["busy"]), 4)

    def test_builder_failure_retry_and_cache_pin(self):
        self.q.manage("add", "a", runner="fit", keys=["0", "1"])
        (first,) = self.q.reserve(["0", "1"], 10)

        def broken(stage):
            (stage / "tensor.tmp").touch()
            raise RuntimeError("crashed")

        with self.assertRaisesRegex(RuntimeError, "crashed"):
            shared_cache(broken)
        self.assertFalse(self.cache.exists())
        self.q.complete(first, 1)
        self.assertFalse(self.q.reserve(["0"], 10))
        self.q.manage("retry", "a")
        (retry,) = self.q.reserve(["0", "1"], 10)
        self.assertNotEqual(first.attempt, retry.attempt)
        shared_cache(lambda d: (d / "data").touch())
        self.assertEqual(self.q.reserve(["1"], 10)[0].shard, "1")
        with self.assertRaisesRegex(ValueError, "version"):
            queue(self.root, cache="changed").catalog()
        for invalid in ("..", "a/b", "/tmp", None):
            with self.assertRaises((TypeError, ValueError)):
                queue(self.root, cache=invalid)

    def test_remote_writer_lost(self):
        self.q.manage("add", "a", runner="fit", keys=["0", "1"])
        with queue(self.root, "12") as remote:
            remote.session.worker["node"] = "other"
            (initial,) = remote.reserve(["0", "1"], 10)
        with patch("shardpool.storage.terminal_jobs", return_value=set()):
            self.assertFalse(self.q.reserve(["0"], 10))
        self.q.session.next_probe = 0
        with patch("shardpool.storage.terminal_jobs", return_value={"12"}):
            (current,) = self.q.reserve(["0", "1"], 10)
        self.assertNotEqual(initial.attempt, current.attempt)
        self.assertEqual(current.shard, initial.shard)

    def test_missing_publication(self):
        q = Queue(
            self.root.parent / "other",
            {
                "fit": Runner(
                    {"one": Shard(1, cache_key="a")},
                    lambda *_: [sys.executable, "-c", "pass"],
                )
            },
            "v1",
        )
        q.init()
        with q:
            q.manage("add", "a", runner="fit")
            self.assertEqual(work(q, ["0"], time.time() + 5, poll=0.01), 1)
            self.assertEqual(len(q.read()["failed"]), 1)
