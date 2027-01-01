"""Live catalog operations against local subprocesses, with no scheduler dependency."""

import contextlib
import io
import json
import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from shardpool import ParameterizedRunner, Queue, Runner, Shard, cli, work

PROGRAM = """
import sys, time
from pathlib import Path
d = Path(sys.argv[1])
with (d / 'observed').open('a') as f:
    print(*sys.argv[2:],file=f)
if sys.argv[2]=='first':
    for _ in range(500):
        if (d/'continue').is_file(): break
        time.sleep(.01)
    else:
        sys.exit(5)
"""


def runners(base):
    def resolve(key, params):
        if set(params) != {"size"} or type(params["size"]) is not int:
            raise ValueError("Expected size")
        return Shard(params["size"], exclusive="unit", ready_key="shared")

    def command(key, params, release):
        return [sys.executable, "-c", PROGRAM, str(base), key, str(params["size"])]

    def broken(key, release):
        if key == "missing":
            return [str(base / "missing")]
        return [sys.executable, "-c", "raise SystemExit(5)"]

    return {
        "new": ParameterizedRunner(
            resolve, command, ready=lambda k, p: (base / "ready").exists()
        ),
        "fixed": Runner(
            {k: Shard(1) for k in ("first", "extra", "keep", "end")},
            lambda k, r: command(k, {"size": 1}, r),
        ),
        "broken": Runner({"missing": Shard(1), "error": Shard(1)}, broken),
        "gated": ParameterizedRunner(resolve, command, gated=True),
    }


def live_worker(root, wait_for_work=False):
    with Queue(root, runners(root), "v1", "777") as q:
        raise SystemExit(
            work(q, ["0"], time.time() + 30, poll=0.01, wait_for_work=wait_for_work)
        )


class LiveTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name) / "pool"
        self.runners = runners(self.root)
        self.q = Queue(self.root, self.runners, "v1")
        self.q.init()
        self.enterContext(self.q)

    def call(self, *args):
        stream = io.StringIO()
        with (
            patch.object(sys, "argv", ["pilot.py", *args]),
            contextlib.redirect_stdout(stream),
        ):
            self.assertEqual(cli(self.root, self.runners, "v1"), 0)
        return json.loads(stream.getvalue())

    def start_worker(self, wait_for_work=True):
        worker = multiprocessing.get_context("spawn").Process(
            target=live_worker, args=(self.root, wait_for_work)
        )
        worker.start()

        def cleanup():
            if worker.is_alive():
                worker.kill()
            worker.join()

        self.addCleanup(cleanup)
        return worker

    def wait_for_campaign(self, name, state):
        for _ in range(500):
            if self.q.status()["campaigns"][name][state]:
                return
            time.sleep(0.01)
        self.fail(f"Campaign {name} did not reach {state}")

    def test_wait_for_work_across_idle_gaps_and_drain(self):
        worker = self.start_worker()
        for name in ("extra", "end"):
            self.call("add", name, "fixed", "--keys", name, "--hold")
            time.sleep(0.1)
            self.assertTrue(worker.is_alive())
            self.call("resume", name)
            self.wait_for_campaign(name, "done")
        self.call("drain")
        worker.join(5)
        self.assertEqual(worker.exitcode, 0)

    def test_wait_after_failure_preserves_status_and_accepts_other_work(self):
        worker = self.start_worker()
        for key in ("missing", "error"):
            self.call("add", key, "broken", "--keys", key)
            self.wait_for_campaign(key, "failed")
        self.call("add", "later", "fixed", "--keys", "extra")
        self.wait_for_campaign("later", "done")
        self.call("drain")
        worker.join(5)
        self.assertEqual(worker.exitcode, 1)
        failed = self.q.read()["failed"]
        self.assertEqual(failed["broken/missing"]["rc"], 127)
        self.assertEqual(failed["broken/error"]["rc"], 5)
        self.assertEqual(len(list((self.q.runtime / "logs").iterdir())), 3)

    def test_turn_waiting_on_while_busy_and_restore_default(self):
        self.call("add", "base", "fixed", "--keys", "first")
        worker = self.start_worker(wait_for_work=False)
        self.wait_for_campaign("base", "busy")
        self.call("wait", "777", "on")
        (self.root / "continue").touch()
        self.wait_for_campaign("base", "done")
        worker.join(0.15)
        self.assertTrue(worker.is_alive())
        self.call("add", "later", "fixed", "--keys", "extra")
        self.wait_for_campaign("later", "done")
        self.call("wait", "777", "default")
        worker.join(5)
        self.assertEqual(worker.exitcode, 0)

    def test_off_finishes_active_and_eligible_work(self):
        self.call("add", "base", "fixed", "--keys", "first", "extra")
        worker = self.start_worker()
        self.wait_for_campaign("base", "busy")
        self.call("wait", "777", "off")
        (self.root / "continue").touch()
        worker.join(5)
        self.assertEqual(worker.exitcode, 0)
        self.assertEqual(self.q.status()["campaigns"]["base"]["done"], 2)

    def test_wait_policy_is_scoped_and_does_not_edit_catalog(self):
        before = self.q.control.read_bytes()
        self.assertEqual(self.call("wait", "777"), {"job": "777", "mode": "default"})
        self.call("wait", "778", "off")
        self.call("wait", "777", "on")
        self.assertEqual(self.call("wait", "777")["mode"], "on")
        self.assertEqual(self.call("wait", "778")["mode"], "off")
        self.call("wait", "777", "default")
        self.assertEqual(self.call("wait", "777")["mode"], "default")
        self.assertEqual(self.q.control.read_bytes(), before)
        worker = self.start_worker()
        worker.join(0.3)
        self.assertTrue(worker.is_alive())
        self.call("wait", "777", "off")
        worker.join(5)
        self.assertEqual(worker.exitcode, 0)

    def test_wait_override_never_overrides_drain_or_deadline(self):
        self.call("wait", "777", "on")
        with (
            Queue(self.root, self.runners, "v1", "777") as q,
            patch("shardpool.worker.time.sleep") as sleep,
        ):
            self.assertEqual(work(q, ["0"], time.time() - 1), 0)
            self.q.manage("drain")
            self.assertEqual(work(q, ["0"], time.time() + 5), 0)
            sleep.assert_not_called()

    def test_wait_policy_validation_and_ownership(self):
        for job in ("", "0", "-1", "1/2", "../catalog", "001", "1.2"):
            with self.assertRaises(ValueError):
                self.q.set_wait_mode(job, "on")
        with self.assertRaises(ValueError):
            self.q.set_wait_mode("777", "invalid")
        with (
            patch("os.geteuid", return_value=os.geteuid() + 1),
            self.assertRaises(PermissionError),
        ):
            self.q.set_wait_mode("777", "on")
        self.assertEqual(self.q.wait_mode("777"), "default")

    def test_idle_backoff_reads_catalog_once_per_reservation(self):
        now = 0
        reads = []

        def sleep(seconds):
            nonlocal now
            now += seconds

        def catalog():
            reads.append(now)
            return Queue.catalog(self.q)

        with (
            patch("shardpool.worker.time") as clock,
            patch.object(self.q, "catalog", catalog),
        ):
            clock.time.side_effect = lambda: now
            clock.sleep.side_effect = sleep
            self.assertEqual(work(self.q, ["0"], 12.5, wait_for_work=True), 0)
        self.assertEqual(reads, [0, 1, 3, 7, 11])
        self.assertEqual(now, 12.5)

    def test_wait_for_work_respects_deadline_and_is_opt_in(self):
        with patch("shardpool.worker.time.sleep") as sleep:
            self.assertEqual(work(self.q, ["0"], time.time() + 30), 0)
            self.assertEqual(
                work(self.q, ["0"], time.time() - 1, wait_for_work=True), 0
            )
            sleep.assert_not_called()

    def test_live_manifest_and_removal(self):
        q = self.q
        q.manage(
            "add", "base", runner="fixed", keys=["first", "extra", "keep"], priority=2
        )
        worker = multiprocessing.get_context("spawn").Process(
            target=live_worker, args=(self.root,)
        )
        worker.start()
        try:
            for _ in range(500):
                if (self.root / "observed").exists():
                    break
                time.sleep(0.01)
            self.assertTrue((self.root / "observed").exists())
            records = self.root / "late.json"
            records.write_text('{"late":{"size":3},"other":{"size":5}}')
            self.call(
                "add", "urgent", "new", "--priority", "0", "--manifest", str(records)
            )
            records.unlink()
            # Withdraw an in-flight reservation and an unclaimed key together.
            status = self.call("remove", "base", "--keys", "extra", "first")[
                "campaigns"
            ]["base"]
            self.assertEqual(
                (status["busy"], status["removed"], status["pending"]), (1, 1, 1)
            )
            (self.root / "keys").write_text("other\n")
            self.call("remove", "urgent", "--file", str(self.root / "keys"))
            (self.root / "ready").touch()
            (self.root / "continue").touch()
            worker.join(12)
            self.assertEqual(worker.exitcode, 0)
        finally:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        self.assertEqual(
            (self.root / "observed").read_text().splitlines(),
            ["first 1", "late 3", "keep 1"],
        )
        status = self.call("restore", "base")["campaigns"]["base"]
        self.assertEqual((status["pending"], status["done"]), (1, 2))
        self.call("restore", "urgent", "--keys", "other")
        self.assertEqual(work(q, ["0"], time.time() + 10, poll=0.01), 0)
        self.assertEqual(
            (self.root / "observed").read_text().splitlines(),
            ["first 1", "late 3", "keep 1", "other 5", "extra 1"],
        )

    def test_policy_gates_and_retry(self):
        q = self.q
        q.manage(
            "add",
            "c",
            runner="gated",
            records={"k": {"size": 5}, "b": {"size": 1}},
            hold=True,
        )
        pin = q.catalog()["campaigns"]["c"]["sha256"]
        q.manage("remove", "c")
        self.assertEqual(q.status()["campaigns"]["c"]["removed"], 2)
        q.manage("resume", "c")
        q.manage("restore", "c", keys=["k"])
        self.assertFalse(q.reserve(["0"], 10))
        q.manage("authorize", "c", release="a" * 64)
        self.assertFalse(q.reserve(["0"], 4))
        (claim,) = q.reserve(["0"], 10)
        self.assertEqual(claim.params, {"size": 5})
        q.complete(claim, 1)
        q.manage("restore", "c")
        self.assertFalse(q.reserve(["0"], 10))
        q.manage("remove", "c", keys=["k"])
        (claim,) = q.reserve(["0"], 10)
        self.assertEqual(claim.shard, "b")
        q.complete(claim, 0)
        self.assertEqual(q.status()["campaigns"]["c"]["failed"], 1)
        q.manage("retry", "c")
        self.assertFalse(q.reserve(["0"], 10))
        q.manage("restore", "c")
        (last,) = q.reserve(["0"], 10)
        self.assertEqual(last.shard, "k")
        self.assertEqual(last.release, "a" * 64)
        q.complete(last, 0)
        self.assertEqual(q.catalog()["campaigns"]["c"]["sha256"], pin)

    def test_remove_while_busy_then_interrupted(self):
        q = self.q
        q.manage("add", "a", runner="fixed", keys=["first"])
        with Queue(self.root, self.runners, "v1", "9") as other:
            (claim,) = other.reserve(["0"], 10)
            q.manage("remove", "a")
            self.assertTrue(q.catalog()["campaigns"]["a"]["pause"])
        self.assertFalse(q.reserve(["0"], 10))
        self.assertEqual(q.status()["campaigns"]["a"]["removed"], 1)
        q.manage("pause", "a")
        q.manage("restore", "a")
        self.assertFalse(q.reserve(["0"], 10))
        q.manage("resume", "a")
        (new,) = q.reserve(["0"], 10)
        self.assertNotEqual(new.attempt, claim.attempt)
        q.complete(new, 0)

    def test_record_integrity_and_cache(self):
        q = self.q
        records = {"a": {"size": 5}, "b": {"size": 2}}
        q.manage("add", "c", runner="new", records=records)
        records["a"]["size"] = 1
        self.assertFalse(q.reserve(["0"], 10))
        (self.root / "ready").touch()
        (claim,) = q.reserve(["0", "1"], 10)
        claim.params["size"] = 1
        self.assertEqual(
            q.catalog()["campaigns"]["c"]["spec"]["records"]["a"]["size"], 5
        )
        q.complete(claim, 0)
        data = json.loads(q.control.read_text())
        data["campaigns"]["c"]["spec"]["records"]["a"]["size"] = 1
        q.control.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Manifest changed"):
            q.reserve(["0"], 10)

    def test_rejections_are_atomic(self):
        q = self.q
        q.manage("add", "protected", runner="fixed")
        original = q.control.read_bytes()
        for bad in (
            {},
            {"k": {}},
            {"k": {"size": 1, 1: 1, "1": 2}},
            {"../x": {"size": 1}},
            {"bad": {"size": float("nan")}},
            {"k": {"size": 2}, "bad": {"cmd": "no"}},
            {"bad": 3},
        ):
            with self.assertRaises((TypeError, ValueError)):
                q.manage("add", "no", runner="new", records=bad)
        for keys in (["first", "not-a-key"], [], ["first", "first"]):
            with self.assertRaises(ValueError):
                q.manage("remove", "protected", keys=keys)
        with (
            patch("os.geteuid", return_value=os.geteuid() + 1),
            self.assertRaises(PermissionError),
        ):
            q.manage("remove", "protected")
        for raw in [
            '{"k":{"size":2},"k":{"size":1}}',
            '{"k":{"size":2,"size":3}}',
            "null",
        ]:
            file = self.root / "bad.json"
            file.write_text(raw)
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.call("add", "bad", "new", "--manifest", str(file))
        self.assertEqual(q.control.read_bytes(), original)

    def test_multiple_workers_observe_whole_campaign_policy(self):
        q = self.q
        q.manage("add", "base", runner="fixed")
        with Queue(self.root, self.runners, "v1", "8") as peer:
            (a,) = peer.reserve(["0"], 30)
            self.call("remove", "base", "--all")
            self.assertFalse(q.reserve(["1"], 30))
            self.call("restore", "base", "--keys", "keep")
            (b,) = q.reserve(["1"], 30)
            self.assertEqual(b.shard, "keep")
            self.assertFalse(peer.reserve(["2"], 30))
            q.complete(b, 0)
            peer.complete(a, 0)
            self.call("restore", "base", "--all")
            more = peer.reserve(["0", "1", "2"], 30)
            self.assertEqual([x.shard for x in more], ["extra", "end"])
            for claim in more:
                peer.complete(claim, 0)
            self.assertEqual(q.status()["campaigns"]["base"]["done"], 4)
