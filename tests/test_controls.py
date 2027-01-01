import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from shardpool import Queue, Runner, Shard, work


class Controls(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "pool"

    def pool(self, **options):
        runner = Runner(
            {"a": Shard(1), "b": Shard(1)},
            lambda key, release: [sys.executable, "-c", "pass"],
            **options,
        )
        q = Queue(self.root, {"run": runner}, "v", "123")
        q.init()
        self.enterContext(q)
        q.manage("add", "test", runner="run")
        return q

    def test_drain_one_job_global_precedence(self):
        q = self.pool()
        (a,) = q.reserve(["0"], 100)
        q.set_wait_mode("123", "on")
        q.manage("drain", job="123")
        self.assertFalse(q.reserve(["1"], 100))
        self.assertTrue(q.drain_requested)
        q.complete(a, 0)
        self.assertEqual(work(q, ["0"], time.time() + 10), 0)
        with Queue(q.root, q.runners, "v", "456") as another:
            (b,) = another.reserve(["0"], 100)
            self.assertEqual(b.shard, "b")
        q.manage("drain")
        q.manage("undrain", job="123")
        self.assertFalse(q.reserve(["1"], 100))
        q.manage("undrain")
        self.assertEqual(q.reserve(["1"], 100)[0].shard, "b")
        with self.assertRaises(ValueError):
            q.manage("drain", job="../x")

    def test_bounded_retry_and_cost(self):
        q = self.pool(retry_codes=(75,), max_retries=1)
        (a,) = q.reserve(["0"], 100)
        self.assertIsNone(q.complete(a, 75))
        self.assertEqual(q.status()["campaigns"]["test"]["retrying"], 1)
        (again,) = q.reserve(["0"], 100)
        self.assertNotEqual(a.attempt, again.attempt)
        self.assertEqual(q.complete(again, 75), 75)
        self.assertFalse(q.reserve(["0"], 100))
        cost = q.accounting()
        row = cost["jobs"]["123"]
        self.assertEqual(row, cost["campaigns"]["test"])
        self.assertEqual((row["attempts"], row["retried"], row["failed"]), (2, 1, 1))
        self.assertEqual(cost["open_attempts"], 0)
        self.assertGreater(row["retry_slot_seconds"], 0)
        self.assertGreaterEqual(row["gpu_seconds"], row["retry_slot_seconds"])
        job = q.accounting({"123": 100})["jobs"]["123"]
        self.assertAlmostEqual(
            job["unattributed_gpu_seconds"] + row["gpu_seconds"], 100
        )
        with self.assertRaises(ValueError):
            q.accounting({"123": -1})

    def test_validator_and_quarantine(self):
        outputs = {"a", "b"}
        q = self.pool(validate=lambda c: c.shard in outputs)
        claims = q.reserve(["0", "1"], 10)
        q.complete_many([(c, 0) for c in claims])
        outputs.remove("a")
        self.assertEqual(q.audit("test")["invalid"], ["run/a"])
        self.assertEqual(len(q.read()["done"]), 2)
        with (
            patch("os.geteuid", return_value=os.geteuid() + 1),
            self.assertRaises(PermissionError),
        ):
            q.audit("test", quarantine=True)
        self.assertEqual(q.audit("test", quarantine=True)["quarantined"], ["run/a"])
        self.assertEqual(len(q.read()["done"]), 1)
        q.manage("retry", "test")
        (a,) = q.reserve(["0"], 10)
        self.assertEqual(q.complete(a, 0), 1)
        self.assertEqual(q.read()["failed"]["run/a"]["reason"], "validation")

    def test_batch_rejects_duplicate_without_partial_commit(self):
        q = self.pool()
        (c,) = q.reserve(["0"], 10)
        with self.assertRaises(TypeError):
            q.complete(c, None)
        with self.assertRaises(RuntimeError):
            q.complete_many([(c, 0), (c, 0)])
        self.assertEqual(len(q.read()["busy"]), 1)
        q.complete(c, 0)

    def test_validator_error_never_auto_retries(self):
        q = self.pool(validate=lambda c: 1 / 0, retry_codes=(1,), max_retries=1)
        (c,) = q.reserve(["0"], 100)
        self.assertEqual(q.complete(c, 0), 1)
        self.assertFalse(q.reserve(["0"], 100))
