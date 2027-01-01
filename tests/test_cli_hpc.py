import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ADAPTER = """
import sys
from pathlib import Path
from shardpool import Resources,Runner,Shard,cli
pool=Path(sys.argv.pop(1))
def command(key,release):
    return [sys.executable,"-c","import pathlib,sys;pathlib.Path(sys.argv[1]).touch()",str(pool/key)]
r=Runner({"task":Shard(1,resources=Resources("cpu",labels=("test",)))},command,
         validate=lambda c:(pool/c.shard).exists())
raise SystemExit(cli(pool,{"x":r},"v1",journal=True))
"""


class HpcCliTests(unittest.TestCase):
    def setUp(self):
        self.pool = Path(self.enterContext(tempfile.TemporaryDirectory())) / "pool"
        self.cmd("init")
        self.cmd("add", "one", "x", "--all")

    def cmd(self, *args, rc=0):
        env = dict(
            os.environ, SLURM_JOB_ID="12", SLURM_JOB_END_TIME=str(int(time.time()) + 60)
        )
        env.pop("CUDA_VISIBLE_DEVICES", None)
        result = subprocess.run(
            [sys.executable, "-c", ADAPTER, str(self.pool), *args],
            text=True,
            env=env,
            capture_output=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, rc, (result.stdout, result.stderr))
        return result.stdout

    def test_control_and_reports(self):
        worker = ["worker", "--cpu-slots", "1", "--poll", "0.01", "--label", "test"]
        self.cmd("drain", "--job", "12")
        self.cmd(*worker, "--wait-for-work")
        self.assertFalse((self.pool / "task").exists())
        self.cmd("undrain", "--job", "12")
        self.cmd(*worker)
        self.assertEqual(json.loads(self.cmd("audit", "one"))["checked"], 1)
        (self.pool / "task").unlink()
        self.assertEqual(
            json.loads(self.cmd("audit", "one", "--quarantine", rc=1))["quarantined"],
            ["x/task"],
        )
        self.cmd("retry", "one")
        self.cmd(*worker)
        a = self.pool / "allocation.json"
        a.write_text('{"12":0}')
        report = json.loads(self.cmd("accounting", "--allocations", str(a)))
        row = report["jobs"]["12"]
        self.assertGreater(row["cpu_seconds"], 0)
        self.assertEqual(row["unattributed_gpu_seconds"], 0)
        self.assertEqual(row["attempts"], 2)
        self.assertEqual(json.loads(self.cmd("status"))["campaigns"]["one"]["done"], 1)

    def test_local_batch_and_recover(self):
        scratch = self.pool / "scratch"
        scratch.mkdir()
        self.cmd(
            "worker",
            "--cpu-slots",
            "1",
            "--poll",
            "0.01",
            "--label",
            "test",
            "--local-batch",
            "4",
            "--scratch-dir",
            str(scratch),
        )
        self.assertEqual(
            json.loads(self.cmd("recover")), {"interrupted": [], "busy": 0}
        )
        self.assertEqual(json.loads(self.cmd("status"))["campaigns"]["one"]["done"], 1)
        self.assertEqual(list(scratch.iterdir()), [])
        self.cmd("worker", "--cpu-slots", "1", "--local-batch", "257", rc=2)

    def test_reject_no_gpu_or_zero_slots(self):
        self.cmd("worker", rc=2)
        self.cmd("worker", "--cpu-slots", "0", rc=2)
