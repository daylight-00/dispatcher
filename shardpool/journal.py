"""Append completion deltas under the pool gate. The state file is the commit point."""

import hashlib
import json
import os

from .storage import publish


class Journal:
    def __init__(self, state):
        self.state = state
        self.path = state.with_name("receipts.jsonl")
        self.done = {}
        self.offset = 0
        self.sha = hashlib.sha256()

    def load(self, state):
        offset, checksum = state.pop("receipts")
        if (
            type(offset) is not int
            or offset < self.offset
            or self.path.stat().st_size < offset
        ):
            raise ValueError("Invalid or truncated receipt journal")
        digest = self.sha.copy()
        updates = {}
        if offset > self.offset:
            with self.path.open("rb") as src:
                src.seek(self.offset)
                raw = src.read(offset - self.offset)
            if len(raw) != offset - self.offset or not raw.endswith(b"\n"):
                raise ValueError("Incomplete receipt journal")
            digest.update(raw)
            for row in raw.splitlines():
                updates.update(json.loads(row))
        if digest.hexdigest() != checksum:
            raise ValueError("Receipt journal checksum mismatch")
        for key, receipt in updates.items():
            if receipt is None:
                self.done.pop(key, None)
            else:
                self.done[key] = receipt
        self.offset, self.sha = offset, digest
        state["done"] = self.done.copy()
        return updates

    def commit(self, state, changed):
        digest = self.sha.copy()
        end = self.offset
        if changed:
            updates = {key: state["done"].get(key) for key in changed}
            raw = (json.dumps(updates, separators=(",", ":")) + "\n").encode()
            with self.path.open("r+b") as dest:
                # A killed publisher may have written beyond the committed prefix.
                dest.seek(end)
                dest.write(raw)
                dest.truncate()
                dest.flush()
                os.fsync(dest.fileno())
            end += len(raw)
            digest.update(raw)
        publish(
            self.state,
            {
                "busy": state["busy"],
                "failed": state["failed"],
                "receipts": [end, digest.hexdigest()],
            },
        )
        # Apply the committed tail on the next read, including other workers' changes.
