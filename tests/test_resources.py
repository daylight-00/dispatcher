import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from shardpool import Queue, Resources, Runner, Shard, work
from shardpool.resources import bindings


class ResourcesTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "queue"
        self.path = root
        self.cpu = Resources("cpu", 1, 100, labels=("large",))
        self.gpu = Resources(gpu_memory_mb=4096, labels=("fast",))

        def command(key, release):
            return [
                sys.executable,
                "-c",
                "import os,json,sys; print(json.dumps([list(os.sched_getaffinity(0)),os.environ['CUDA_VISIBLE_DEVICES'],os.environ['OMP_NUM_THREADS']]),file=open(sys.argv[1],'w'))",
                str(root / key),
            ]

        self.runners = {
            "run": Runner(
                {
                    "a": Shard(1, resources=self.cpu),
                    "b": Shard(1, resources=self.gpu),
                    "c": Shard(1),
                },
                command,
            )
        }
        self.q = self.open()
        self.q.init()
        self.enterContext(self.q)
        self.q.manage("add", "demo", runner="run")

    def open(self):
        return Queue(self.path, self.runners, "v", "42", journal=True)

    def test_heterogeneous(self):
        q = self.q
        (c,) = q.reserve(["0", "1"], 100)
        self.assertEqual(c.shard, "c")
        q.complete(c, 0)
        self.assertFalse(q.reserve(["0"], 100, resources=Resources(gpu_memory_mb=8192)))
        self.assertFalse(
            q.reserve(["0"], 100, resources=Resources("cpu", 1, 99, labels=("large",)))
        )
        with self.open() as other:
            (b,) = other.reserve(["0"], 100, resources=self.gpu)
            other.complete(b, 0)
        self.assertEqual(
            work(q, ["cpu0"], time.time() + 10, resources=self.cpu, poll=0.01), 0
        )
        affinity, mask, threads = json.loads((q.root / "a").read_text())
        self.assertEqual(len(affinity), 1)
        self.assertEqual((mask, threads), ("", "1"))
        self.assertEqual(q.status()["campaigns"]["demo"]["done"], 3)
        self.assertGreater(q.accounting()["jobs"]["42"]["cpu_seconds"], 0)

    def test_cpu_caps(self):
        with (
            patch.dict(os.environ, SLURM_CPUS_PER_TASK="1"),
            self.assertRaises(ValueError),
        ):
            bindings(["a", "b"], self.cpu)
        with self.assertRaises(ValueError):
            Resources("cpu", 1, 0, 32)
        with self.assertRaises(ValueError):
            Resources(labels=("a", "a"))

    def test_uncommitted_tail(self):
        q = self.q
        (c,) = q.reserve(["0"], 100)
        with (
            patch("shardpool.journal.publish", side_effect=OSError("crash")),
            self.assertRaises(OSError),
        ):
            q.complete(c, 0)
        self.assertIn(c.key, q.read()["busy"])
        with self.open() as other:
            self.assertFalse(other.reserve(["0"], 100))
        q.complete(c, 0)
        with self.open() as other:
            self.assertEqual(other.read()["done"][c.key]["attempt"], c.attempt)
        with (
            self.assertRaises(ValueError),
            Queue(q.root, q.runners, "v") as incompatible,
        ):
            incompatible.status()

    def test_corrupt_committed_prefix(self):
        q = self.q
        (c,) = q.reserve(["0"], 100)
        q.complete(c, 0)
        log = q.journal.path
        log.write_bytes(log.read_bytes().replace(b"demo", b"dead"))
        with self.open() as other, self.assertRaisesRegex(ValueError, "checksum"):
            other.reserve(["0"], 100)
        log.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "truncated"):
            q.status()

    def test_concurrent_journal(self):
        script = """
import sys,time
from shardpool import Queue,Runner,Shard
r=Runner({str(i):Shard(1) for i in range(80)},lambda k,r: [])
q=Queue(sys.argv[1],{"x":r},"1",journal=True)
if len(sys.argv)>2:
    q.init()
    with q:q.manage("add","campaign",runner="x")
else:
    with q:
        while claims:=q.reserve(["0","1"],100):
            time.sleep(.003)
            q.complete_many([(claim,0) for claim in claims])
"""
        cmd = [sys.executable, "-c", script, str(self.path / "parallel")]
        subprocess.run([*cmd, "init"], check=True)
        workers = [subprocess.Popen(cmd) for _ in range(3)]
        self.assertEqual([child.wait(timeout=15) for child in workers], [0] * 3)
        events = [
            json.loads(line)
            for line in (self.path / "parallel/runtime/events.jsonl")
            .read_text()
            .splitlines()
        ]
        completed = [e["key"] for e in events if e["action"] == "done"]
        self.assertEqual(len(completed), 80)
        self.assertEqual(len(set(completed)), 80)
