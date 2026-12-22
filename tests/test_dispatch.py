import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from shardpool import Queue, Runner, Shard, work


def spec(root):
    def command(key, release):
        return [
            sys.executable,
            "-c",
            """
import os,time,sys
from pathlib import Path
home=Path(sys.argv[1])
key=sys.argv[2]
with (home/'seen').open("a") as f:
    print(key,os.getenv('CUDA_VISIBLE_DEVICES'),file=f)
if key=="slow":
    for i in range(500):
        if (home/'go').exists(): break
        time.sleep(.01)
    else: sys.exit(9)
sys.exit(5 if key=='broken' else 0)
""",
            str(root),
            key,
        ]

    return {
        "fit": Runner(
            {k: Shard(10) for k in ["slow", "next", "broken", "last"]}, command
        ),
        "check": Runner(
            {},
            command,
            resolve=lambda k: Shard(1, "common") if k.startswith("fresh") else None,
        ),
        "test": Runner({"one": Shard(1)}, command, gated=True),
        "batch": Runner({str(i): Shard(1, str(i % 5)) for i in range(60)}, command),
    }


def open_queue(root, job=""):
    return Queue(root, spec(root), "v1", job)


def worker(root):
    with open_queue(root, "22") as w:
        raise SystemExit(work(w, ["GPU-7"], time.time() + 60, poll=0.01))


def racer(root, i):
    with open_queue(root, str(i)) as w:
        while claims := w.reserve(["0", "1"], 999):
            for claim in claims:
                time.sleep(0.003)
                w.complete(claim, 0)


class Tests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name) / "queue"
        self.q = open_queue(self.root)
        self.q.init()
        self.enterContext(self.q)

    def test_shared_readiness_is_scoped_and_refreshed(self):
        probes = []
        ready = False
        group = {str(i): Shard(1, ready_key="input") for i in range(9)}
        runners = {
            "a": Runner(group, None, ready=lambda key: probes.append(key) or ready),
            "b": Runner(group, None),
        }
        q = Queue(self.root.parent / "group", runners, "v1")
        q.init()
        with q:
            q.manage("add", "first", runner="a")
            q.manage("add", "other", runner="b", keys=["0"])
            (only,) = q.reserve(["0", "1"], 2)
            self.assertEqual(only.runner, "b")
            q.complete(only, 0)
            self.assertEqual(probes, ["0"])
            ready = True
            claims = q.reserve(["0", "1"], 2)
            self.assertEqual(len(claims), 2)
            self.assertEqual(probes, ["0", "0"])
            for c in claims:
                q.complete(c, 0)
        self.assertEqual(Shard(1).describe(), [1, ""])
        self.assertEqual(Shard(1, "", "data").describe(), [1, "", "data"])
        with self.assertRaises(ValueError):
            Shard(1, ready_key="../escape").describe()

    def test_hot_add(self):
        q = self.q
        q.manage("add", "old", runner="fit", keys=["slow", "next"], priority=3)
        proc = multiprocessing.get_context("spawn").Process(
            target=worker, args=(self.root,)
        )
        proc.start()
        for _ in range(300):
            if (self.root / "seen").exists():
                break
            time.sleep(0.01)
        self.assertTrue(proc.is_alive())
        q.manage("add", "new", runner="check", keys=["fresh.41"], priority=0)
        (self.root / "go").touch()
        proc.join(10)
        self.assertEqual(proc.exitcode, 0)
        self.assertEqual(
            (self.root / "seen").read_text().splitlines(),
            ["slow GPU-7", "fresh.41 GPU-7", "next GPU-7"],
        )

    def test_race(self):
        self.q.manage("add", "many", runner="batch")
        with multiprocessing.get_context("spawn").Pool(3) as p:
            p.starmap(racer, [(self.root, i) for i in range(3)])
        self.assertEqual(self.q.status()["campaigns"]["many"]["done"], 60)
        held = set()
        seen = set()
        for line in (self.root / "runtime/events.jsonl").read_text().splitlines():
            entry = json.loads(line)
            key = entry["key"]
            ex = entry["exclusive"]
            if entry["action"] == "claim":
                self.assertNotIn(ex, held)
                self.assertNotIn(key, seen)
                held.add(ex)
                seen.add(key)
            else:
                held.remove(ex)
        self.assertFalse(held)

    def test_policy(self):
        q = self.q
        q.manage("add", "hi", runner="check", keys=["fresh1"], priority=0)
        q.manage("add", "lo", runner="fit", keys=["next", "last"], priority=1)
        pin = q.catalog()["campaigns"]["hi"]["sha256"]
        q.manage("priority", "lo", priority=0)
        q.manage("pause", "hi")
        self.assertFalse(q.reserve(["0"], 9))
        (c,) = q.reserve(["0"], 10)
        q.manage("pause", "lo")
        q.manage("drain")
        q.manage("resume", "hi")
        self.assertEqual(q.reserve(["1"], 900), [])
        q.complete(c, 0)
        q.manage("undrain")
        self.assertEqual(q.reserve(["1"], 1)[0].campaign, "hi")
        self.assertEqual(pin, q.catalog()["campaigns"]["hi"]["sha256"])

    def test_release(self):
        q = self.q
        q.manage("add", "test", runner="test")
        q.manage("resume", "test")
        self.assertFalse(q.reserve(["1"], 900))
        with self.assertRaises(ValueError):
            q.manage("authorize", "test", release="yes")
        q.manage("authorize", "test", release="a" * 64)
        self.assertEqual(q.reserve(["1"], 900)[0].release, "a" * 64)

    def test_failure(self):
        q = self.q
        q.manage("add", "bad", runner="fit", keys=["broken", "next"])
        q.manage("add", "good", runner="fit", keys=["last"])
        self.assertEqual(work(q, ["1"], time.time() + 60, poll=0.01), 1)
        self.assertEqual(q.status()["campaigns"]["good"]["done"], 1)
        self.assertEqual(q.status()["campaigns"]["bad"]["failed"], 1)
        q.manage("retry", "bad")
        self.assertEqual(q.reserve(["2"], 900)[0].shard, "broken")

    def test_owner_and_pins(self):
        q = self.q
        with (
            patch("os.geteuid", return_value=os.geteuid() + 1),
            self.assertRaises(PermissionError),
        ):
            q.manage("drain")
        q.manage("add", "a", runner="fit", keys=["slow"])
        for keys in (["slow"], ["next", "next"], ["no"], ["../x"], [";date"]):
            with self.assertRaises(ValueError):
                q.manage("add", "b", runner="fit", keys=keys)
        with (
            Queue(self.root, spec(self.root), "other") as wrong,
            self.assertRaises(ValueError),
        ):
            wrong.status()
        data = json.loads(q.control.read_bytes())
        data["campaigns"]["a"]["spec"]["keys"] = ["next"]
        q.control.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            q.reserve(["0"], 999)

    def test_lease_inherited(self):
        q = self.q
        q.manage("add", "a", runner="fit", keys=["next"])
        with open_queue(self.root, "111") as w:
            (c,) = w.reserve(["1"], 11)
            proc = subprocess.Popen(
                [sys.executable, "-c", "import sys;sys.stdin.read()"],
                stdin=subprocess.PIPE,
                pass_fds=(w.session.session.fileno(),),
            )
            with self.assertRaises(RuntimeError):
                q.complete(c, 0)
        try:
            self.assertFalse(q.reserve(["0"], 11))
        finally:
            proc.communicate(timeout=5)
        (new,) = q.reserve(["0"], 11)
        self.assertNotEqual(new.attempt, c.attempt)
        q.complete(new, 0)
        with open_queue(self.root, "333") as w:
            self.assertFalse(w.reserve(["0"], 11))

    def test_remote(self):
        q = self.q
        q.manage("add", "a", runner="fit", keys=["next"])
        with open_queue(self.root, "111") as w:
            w.session.worker["node"] = "remote"
            w.reserve(["1"], 11)
        with patch("shardpool.storage.terminal_jobs", return_value=set()):
            self.assertFalse(q.reserve(["0"], 11))
        q.session.next_probe = 0
        with patch("shardpool.storage.terminal_jobs", return_value={"111"}):
            self.assertEqual(q.reserve(["0"], 11)[0].shard, "next")
