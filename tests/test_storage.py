"""Shared filesystem lock contention and recovery."""

import errno
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shardpool import Queue


class StorageTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.q = Queue(Path(root) / "pool", {}, "v1")
        self.q.init()
        self.enterContext(self.q)

    def test_stale_gate_during_owner_probe(self):
        gate = self.q.runtime / ".gate"
        gate.mkdir(exist_ok=True)
        token = gate / "other"
        token.write_text("still active")

        def changed():
            # The other worker released and replaced the gate while we read it.
            token.unlink()
            raise OSError(errno.ESTALE, "Stale file handle")

        with (
            patch.object(Path, "iterdir", side_effect=changed),
            patch("shardpool.storage.time.monotonic", side_effect=[0, 3]),
            self.q.session.mutex(),
        ):
            self.assertTrue(gate.exists())
        self.assertFalse(list(gate.iterdir()))

    def test_busy_gate_never_assumes_death(self):
        gate = self.q.runtime / ".gate"
        gate.mkdir(exist_ok=True)
        owner = gate / "other"
        owner.write_text("active")
        with (
            patch.object(Path, "iterdir", side_effect=OSError(errno.ESTALE, "gone")),
            patch("shardpool.storage.time.monotonic", side_effect=[0, 3, 6, 9, 181]),
            patch("shardpool.storage.time.sleep") as sleep,
            self.assertRaises(TimeoutError),
            self.q.session.mutex(),
        ):
            self.fail("Unexpected lock acquisition")
        self.assertEqual(sleep.call_count, 3)
        for call, limit in zip(sleep.call_args_list, (0.02, 0.04, 0.08), strict=True):
            self.assertTrue(limit / 2 <= call.args[0] <= limit)
        self.assertEqual(owner.read_text(), "active")
