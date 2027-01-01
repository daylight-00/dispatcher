import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from shardpool import Queue, Resident, Runner, Shard, work

SERVER = """
import os, sys,json
from shardpool import serve
count=0
def run(batch):
    global count
    count+=1
    with open(sys.argv[1], "a") as log:
        print(json.dumps([os.getpid(),os.getenv("CUDA_VISIBLE_DEVICES"),batch]),file=log)
    return [75 if key=="retry" and count==1 else 0 for key, in batch]
serve(run)
"""


class ResidentTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = root / "pool"
        self.log = root / "observed"

    def pool(self, shards, server=SERVER, batch=3, timeout=5, valid=None):
        resident = Resident(
            (sys.executable, "-c", server, str(self.log)), timeout, batch
        )
        r = Runner(
            shards,
            lambda k, r: [k],
            resident=resident,
            retry_codes=(75,),
            max_retries=1,
            validate=valid,
        )
        q = Queue(self.root, {"batch": r}, "1", "123", journal=True)
        q.init()
        self.enterContext(q)
        return q

    def observed(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_reuse_batch_and_dependency(self):
        q = self.pool(
            {
                "last": Shard(1, after=("retry", "b", "c")),
                "retry": Shard(1),
                "b": Shard(1),
                "c": Shard(1),
            }
        )
        q.manage("add", "one", runner="batch")
        self.assertEqual(work(q, ["gpu7"], time.time() + 15, poll=0.005), 0)
        rows = self.observed()
        self.assertEqual(len({pid for pid, _, _ in rows}), 1)
        self.assertEqual([mask for _, mask, _ in rows], ["gpu7"] * 3)
        self.assertEqual(
            [commands for _, _, commands in rows],
            [[["retry"], ["b"], ["c"]], [["retry"]], [["last"]]],
        )
        stats = q.accounting()["campaigns"]["one"]
        self.assertEqual(stats["attempts"], 5)
        self.assertEqual(stats["done"], 4)
        self.assertEqual(stats["retried"], 1)

    def test_distinct_campaigns_restart(self):
        q = self.pool({"a": Shard(1), "b": Shard(1)})
        for key in ("a", "b"):
            q.manage("add", key, runner="batch", keys=[key])
        self.assertEqual(work(q, ["0"], time.time() + 10, poll=0.01), 0)
        self.assertEqual(len({p for p, _, _ in self.observed()}), 2)

    def test_batch_limit_and_exclusive(self):
        q = self.pool({str(k): Shard(1, "resource") for k in range(8)}, batch=2)
        q.manage("add", "group", runner="batch")
        q.set_capacities({"resource": 3})
        claims = q.reserve(["0", "1"], 5, batch=True)
        self.assertEqual([c.device for c in claims], ["0", "1", "0"])
        self.assertFalse(q.reserve(["2"], 5, batch=True))
        q.complete_many([(c, 0) for c in claims])
        self.assertEqual(len(q.reserve(["0"], 5)), 1)

    def test_invalid_graph(self):
        q = self.pool({"a": Shard(1, after=("b",)), "b": Shard(1, after=("a",))})
        for keys in (["a"], ["a", "b"]):
            with self.assertRaises(ValueError):
                q.manage("add", "group", runner="batch", keys=keys)
        self.assertFalse(q.status()["campaigns"])

    def test_reject_bad_reply(self):
        q = self.pool(
            {"a": Shard(1)}, 'input();print(\'{"attempts":[],"codes":[0]}\',flush=True)'
        )
        q.manage("add", "x", runner="batch")
        self.assertEqual(work(q, ["0"], time.time() + 10, poll=0.01), 1)
        self.assertEqual(q.read()["failed"]["batch/a"]["rc"], 125)

    def test_kill_silent_worker(self):
        q = self.pool({"a": Shard(1)}, "import time;time.sleep(40)", timeout=1)
        q.manage("add", "x", runner="batch")
        self.assertEqual(work(q, ["0"], time.time() + 8, poll=0.01), 1)
        self.assertEqual(q.read()["failed"]["batch/a"]["rc"], 125)
        self.assertFalse(q.read()["busy"])

    def test_quarantine_is_visible_across_readers(self):
        valid = {"a", "b"}
        q = self.pool(
            {"a": Shard(1), "b": Shard(1, after=("a",))},
            valid=lambda c: c.shard in valid,
        )
        q.manage("add", "x", runner="batch")
        (c,) = q.reserve(["0"], 10)
        q.complete(c, 0)
        with Queue(self.root, q.runners, "1", journal=True) as other:
            self.assertEqual(other.status()["campaigns"]["x"]["done"], 1)
            valid.remove("a")
            q.audit("x", quarantine=True)
            self.assertFalse(other.reserve(["0"], 10))
            self.assertFalse(other.read()["done"])
            q.manage("retry", "x")
            (new,) = other.reserve(["0"], 10)
            self.assertEqual(new.shard, "a")
