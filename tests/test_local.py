import os
import signal
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from shardpool import Queue, Resident, Runner, Shard, work

RUN = """
import os,sys
from pathlib import Path
p=Path(os.environ['SHARDPOOL_SCRATCH'])
assert p.is_dir()
print(sys.argv[1])
with open(sys.argv[2],"a") as f: print(sys.argv[1],file=f)
"""
SERVICE = """
import os,sys
from pathlib import Path
from shardpool import serve
assert Path(os.environ["SHARDPOOL_SCRATCH"]).is_dir()
def run(commands):
    with open(sys.argv[1],"a") as f: print(os.getpid(),*commands,file=f)
    return [0]*len(commands)
serve(run)
"""


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.base / "out"
        self.scratch = self.base / "tmp"
        self.scratch.mkdir()

    def setup_pool(self, n=6, validate=None, program=RUN, **kwargs):
        q = Queue(
            self.base / "pool",
            {
                "r": Runner(
                    {str(i): Shard(1) for i in range(n)},
                    lambda key, _: [sys.executable, "-c", program, key, str(self.out)],
                    validate=validate,
                    **kwargs,
                )
            },
            "v",
            "1",
            journal=True,
        )
        q.init()
        self.enterContext(q)
        q.manage("add", "a", runner="r")
        return q

    def run_worker(self, q, devices=("0",), depth=3):
        return work(
            q,
            devices,
            time.time() + 20,
            poll=0.005,
            local_batch=depth,
            scratch_dir=self.scratch,
        )

    def test_dynamic_windows(self):
        q = self.setup_pool(11)
        with patch.object(q, "_save", wraps=q._save) as save:
            self.assertEqual(self.run_worker(q, ("0", "1")), 0)
            self.assertEqual(save.call_count, 4)
        self.assertCountEqual(self.out.read_text().splitlines(), map(str, range(11)))
        self.assertFalse(list(self.scratch.iterdir()))
        self.assertEqual(q.accounting()["jobs"]["1"]["done"], 11)
        archives = list((q.runtime / "logs").glob("*.zip"))
        self.assertEqual(len(archives), 2)
        names = []
        for path in archives:
            with zipfile.ZipFile(path) as f:
                names.extend(f.read(n).decode().strip() for n in f.namelist())
        self.assertCountEqual(names, map(str, range(11)))

    def test_drain_returns_unstarted_and_peer_takes_over(self):
        def validate(c):
            if c.shard == "0":
                q.manage("drain", job="1")
            return True

        q = self.setup_pool(validate=validate)
        self.assertEqual(self.run_worker(q), 0)
        self.assertEqual(self.out.read_text().splitlines(), ["0"])
        self.assertEqual(q.status()["campaigns"]["a"]["pending"], 5)
        with Queue(q.root, q.runners, "v", "2", journal=True) as other:
            self.assertEqual(self.run_worker(other), 0)
        self.assertEqual(q.accounting()["open_attempts"], 0)
        self.assertEqual(q.accounting()["jobs"]["1"]["attempts"], 1)
        self.assertEqual(q.accounting()["jobs"]["2"]["attempts"], 5)
        self.assertEqual(self.out.read_text().splitlines(), list(map(str, range(6))))

    def test_drain_other_job_keeps_lease(self):
        def validate(c):
            if c.shard == "0":
                q.manage("drain", job="99")
            return True

        q = self.setup_pool(validate=validate)
        self.assertEqual(self.run_worker(q), 0)
        self.assertNotIn('"returned"', (q.runtime / "events.jsonl").read_text())
        self.assertEqual(len(q.read()["done"]), 6)

    def test_pause_releases_pending(self):
        def validate(c):
            q.manage("pause", "a")
            return True

        q = self.setup_pool(validate=validate)
        self.assertEqual(self.run_worker(q), 0)
        self.assertEqual(q.status()["campaigns"]["a"]["pending"], 5)
        self.assertEqual(q.accounting()["open_attempts"], 0)

    def test_signal_releases_tail(self):
        def validate(_):
            os.kill(os.getpid(), signal.SIGUSR1)
            return True

        q = self.setup_pool(validate=validate)
        self.assertEqual(self.run_worker(q), 0)
        self.assertEqual(len(q.read()["done"]), 1)
        self.assertFalse(q.read()["busy"])

    def test_launch_failure_returns_other_ready_slots(self):
        q = self.setup_pool()
        with patch(
            "shardpool.worker._launch", side_effect=OSError("unavailable")
        ) as launch:
            self.assertEqual(self.run_worker(q, ("0", "1")), 1)
        self.assertEqual(launch.call_count, 1)
        self.assertEqual(list(q.read()["failed"]), ["r/0"])
        self.assertEqual(q.status()["campaigns"]["a"]["pending"], 5)
        self.assertEqual(q.accounting()["open_attempts"], 0)

    def test_validation_failure_blocks_remaining(self):
        q = self.setup_pool(validate=lambda c: c.shard != "1")
        self.assertEqual(self.run_worker(q), 1)
        self.assertEqual(self.out.read_text().splitlines(), ["0", "1"])
        state = q.read()
        self.assertEqual(list(state["failed"]), ["r/1"])
        self.assertFalse(state["busy"])
        self.assertEqual(q.accounting()["open_attempts"], 0)

    def test_resident_groups_packed_across_windows(self):
        q = self.setup_pool(
            9, resident=Resident((sys.executable, "-c", SERVICE, str(self.out)), 5, 2)
        )
        self.assertEqual(self.run_worker(q, depth=2), 0)
        rows = self.out.read_text().splitlines()
        self.assertEqual(len(rows), 5)
        self.assertEqual(len({r.split()[0] for r in rows}), 1)
        self.assertEqual(len(q.read()["done"]), 9)

    def test_retry_credit_survives_return(self):
        q = self.setup_pool(retry_codes=(75,), max_retries=1)
        (c,) = q.reserve(["0"], 10)
        self.assertIsNone(q.complete(c, 75))
        group = q.reserve(["0"], 10, depth=3)
        q.complete_many([], release=group)
        (c,) = q.reserve(["0"], 10)
        self.assertEqual(q.complete(c, 75), 75)
        self.assertFalse(q.reserve(["0"], 10))

    def test_lease_loss_and_fencing(self):
        q = self.setup_pool()
        with Queue(q.root, q.runners, "v", "2", journal=True) as peer:
            part = peer.reserve(["0"], 10, depth=4)
            other = q.reserve(["1"], 10, depth=4)
            self.assertEqual([c.shard for c in other], ["4", "5"])
            with self.assertRaises(RuntimeError):
                q.complete_many([(other[0], 0)], release=part)
            self.assertEqual(len(q.read()["busy"]), 6)
        again = q.reserve(["2"], 10, depth=4)
        self.assertEqual([c.key for c in part], [c.key for c in again])
        with self.assertRaises(RuntimeError):
            q.complete_many([], release=part)
        self.assertEqual(q.accounting()["jobs"]["2"]["interrupted"], 4)

    def test_quarantine_rewinds_cursor(self):
        allowed = True
        q = self.setup_pool(2, validate=lambda c: allowed or c.shard != "0")
        for c in q.reserve(["0", "1"], 10):
            q.complete(c, 0)
        self.assertFalse(q.reserve(["0"], 10))
        allowed = False
        with Queue(q.root, q.runners, "v", "2", journal=True) as peer:
            peer.audit("a", quarantine=True)
            peer.manage("retry", "a")
        self.assertEqual(q.reserve(["0"], 10)[0].shard, "0")

    def test_invalid_receipt_never_becomes_valid_via_cache(self):
        q = self.setup_pool()
        state = q.read()
        state["done"]["r/1"] = {"campaign": "a", "manifest": "wrong"}
        q._save(state, ["r/1"])
        for _ in range(2):
            with self.assertRaises(ValueError):
                q.reserve(["0"], 10)
