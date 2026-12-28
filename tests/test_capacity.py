"""Reservation limits on a live pool of trusted workers."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shardpool import Queue, Runner, Shard, cli


class Capacity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "pool"
        self.runners = {
            "r": Runner(
                {
                    **{f"task{i}": Shard(10, "compute") for i in range(9)},
                    "a": Shard(10, "single"),
                    "b": Shard(10, "single"),
                    "open": Shard(10),
                },
                lambda *_: [],
            )
        }
        self.args = self.root, self.runners, "test"
        self.a = Queue(*self.args, "1")
        self.a.init()
        self.enterContext(self.a)
        self.a.manage("add", "first", runner="r", keys=["task0", "task1"])
        self.a.manage(
            "add", "second", runner="r", keys=[f"task{i}" for i in range(2, 9)]
        )
        self.b = self.enterContext(Queue(*self.args, "2"))

    def test_shared_live_cap_and_reset(self):
        a, b = self.a, self.b
        pin = a.catalog()["campaigns"]
        devices = list("01234567")
        (first,) = a.reserve(devices, 20)
        self.assertFalse(b.reserve(devices, 20))
        a.set_capacities({"compute": 4})
        self.assertEqual(b.status()["capacities"], {"compute": 4})
        self.assertFalse(b.reserve(devices, 9))
        others = b.reserve(devices, 20)
        self.assertEqual([c.shard for c in others], ["task1", "task2", "task3"])
        self.assertFalse(a.reserve(devices, 20))
        a.set_capacities({"compute": 1})
        self.assertEqual(a.catalog()["campaigns"], pin)
        self.assertEqual(len(b.status()["active"]), 4)
        for claim in others:
            b.complete(claim, 0)
            self.assertFalse(b.reserve(devices, 20))
        a.complete(first, 0)
        (last,) = b.reserve(devices, 20)
        self.assertEqual(last.shard, "task4")
        b.complete(last, 0)

    def test_owner_atomic_and_idempotent(self):
        a = self.a
        snap = a.control.read_bytes()
        for x in (0, -1, False, 2.0, "3"):
            with self.assertRaises(ValueError):
                a.set_capacities({"compute": x})
        for key in ("", "missing", "single"):
            with self.assertRaises(ValueError):
                a.set_capacities({"compute": 2, key: 4})
        with (
            patch("shardpool.queue.os.geteuid", return_value=os.geteuid() + 1),
            self.assertRaises(PermissionError),
        ):
            a.set_capacities({"compute": 2})
        self.assertEqual(a.control.read_bytes(), snap)
        a.set_capacities({"compute": 2})
        snap = a.control.read_bytes()
        a.set_capacities({"compute": 2})
        self.assertEqual(a.control.read_bytes(), snap)
        self.assertEqual(a.catalog()["history"][-1]["changes"], {"compute": [1, 2]})

    def test_limit_does_not_spread_to_unrelated_tasks(self):
        self.a.manage("add", "more", runner="r", keys=["a", "b", "open"])
        with (
            patch.object(sys, "argv", ["q", "capacity", "2", "compute"]),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(cli(*self.args), 0)
        self.assertEqual(json.loads(output.getvalue())["capacities"], {"compute": 2})
        claimed = self.b.reserve(list("01234567"), 11)
        self.assertEqual([c.shard for c in claimed], ["task0", "task1", "a", "open"])
        for claim in claimed:
            self.b.complete(claim, 0)
