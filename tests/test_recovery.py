import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shardpool import Queue, Runner, Shard
from shardpool.storage import terminal_jobs


class RecoveryTests(unittest.TestCase):
    def test_explicit_controller_state(self):
        for row, expected in [
            ("JobId=17 JobState=COMPLETED", {"17"}),
            ("JobId=17 JobState=FAILED", {"17"}),
            ("JobId=17 JobState=COMPLETING", set()),
            ("JobId=17 JobState=RUNNING", set()),
            ("JobId=17 JobState=COMPLETED JobState=PENDING", set()),
            ("JobId=17 JobState=COMPLETED\nJobId=17 JobState=PENDING", set()),
            ("JobId=171 JobState=COMPLETED", set()),
            ("JobId=17_2 JobState=COMPLETED", set()),
            ("", set()),
        ]:
            with (
                self.subTest(row=row),
                patch(
                    "shardpool.storage.subprocess.run",
                    side_effect=[
                        subprocess.CalledProcessError(1, "sacct"),
                        subprocess.CompletedProcess([], 0, row),
                    ],
                ) as run,
            ):
                self.assertEqual(terminal_jobs(["17"]), expected)
                self.assertEqual(
                    run.call_args.args[0], ["scontrol", "-o", "show", "job", "17"]
                )

    def test_missing_accounting_is_not_confirmation(self):
        with patch(
            "shardpool.storage.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, ""),
        ) as run:
            self.assertFalse(terminal_jobs(["17"]))
            self.assertEqual(run.call_count, 1)
        with patch("shardpool.storage.subprocess.run", side_effect=FileNotFoundError):
            self.assertFalse(terminal_jobs(["17"]))

    def test_owner_recovery_never_claims_work(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())) / "pool"
        runners = {"r": Runner({"a": Shard(1), "b": Shard(1)}, lambda k, r: [])}
        q = Queue(base, runners, "v", journal=True)
        q.init()
        self.enterContext(q)
        with Queue(base, runners, "v", "111", journal=True) as peer:
            q.manage("add", "x", runner="r")
            peer.reserve(["0"], 100, depth=2)
            self.assertEqual(q.recover(), {"busy": 2, "interrupted": []})
        self.assertEqual(q.recover(), {"busy": 0, "interrupted": ["r/a", "r/b"]})
        self.assertEqual(q.status()["campaigns"]["x"]["pending"], 2)
        self.assertEqual(q.recover()["interrupted"], [])
