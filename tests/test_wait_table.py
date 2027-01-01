import json
import tempfile
import unittest
from pathlib import Path

from shardpool import Queue


class WaitTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "pool"
        self.q = Queue(root, {}, "version")
        self.q.init()
        self.enterContext(self.q)

    def test_existing_path_and_scoped_reset(self):
        q = self.q
        self.assertEqual(json.loads(q.wait_table.read_bytes()), {})
        with Queue(q.root, {}, "version") as other:
            for _ in range(2):
                self.assertEqual(other.wait_mode("1"), "default")
                q.set_wait_mode("1", "off")
                other.set_wait_mode("2", "on")
                self.assertEqual(other.wait_mode("1"), "off")
                q.set_wait_mode("1", "default")
                self.assertTrue(q.wait_table.is_file())
                self.assertEqual(other.wait_mode("1"), "default")
                self.assertEqual(q.wait_mode("2"), "on")

    def test_legacy_pool(self):
        q = self.q
        q.wait_table.unlink()
        q.set_wait_mode("12", "on")
        self.assertEqual(q.wait_mode("12"), "on")
        self.assertFalse(q.wait_table.exists())
        q.set_wait_mode("12", "default")
        self.assertEqual(q.wait_mode("12"), "default")

    def test_broken_table(self):
        self.q.wait_table.write_text('{"12":"bad"}')
        with self.assertRaises(ValueError):
            self.q.set_wait_mode("13", "on")
