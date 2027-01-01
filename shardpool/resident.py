"""One long-lived subprocess per slot with bounded, attempt-tagged JSON lines."""

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

from .resources import bind


@dataclass(frozen=True)
class Resident:
    command: tuple[str, ...]
    timeout: int
    batch_size: int = 1

    def __post_init__(self):
        if (
            not isinstance(self.command, tuple)
            or not self.command
            or not all(isinstance(s, str) for s in self.command)
            or not self.command[0]
        ):
            raise ValueError("Expected resident startup argv")
        if (
            type(self.timeout) is not int
            or self.timeout <= 0
            or type(self.batch_size) is not int
            or not 1 <= self.batch_size <= 256
        ):
            raise ValueError("Expected positive timeout and batch size 1..256")


def serve(handler):
    """Call handler(list of argv) once per batch. Reserve stdout for replies."""
    for line in sys.stdin:
        request = json.loads(line)
        codes = list(handler(request["commands"]))
        print(json.dumps({"attempts": request["attempts"], "codes": codes}), flush=True)


class Client:
    def __init__(self, config, scope, cpus, env, lease, log):
        self.config = config
        self.scope = scope
        self.log = log
        with log.open("xb") as stream:
            self.proc = subprocess.Popen(
                bind(config.command, cpus, env),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stream,
                bufsize=0,
                start_new_session=True,
                pass_fds=(lease,),
                env=env,
            )
        os.set_blocking(self.proc.stdin.fileno(), False)
        os.set_blocking(self.proc.stdout.fileno(), False)

    def submit(self, claims, commands):
        self.attempts = [c.attempt for c in claims]
        self.pending = memoryview(
            (
                json.dumps({"attempts": self.attempts, "commands": commands}) + "\n"
            ).encode()
        )
        self.reply = bytearray()
        self.deadline = time.monotonic() + self.config.timeout
        self._write()

    def _write(self):
        if self.pending:
            n = self.proc.stdin.write(self.pending)
            if n:
                self.pending = self.pending[n:]

    def poll(self):
        try:
            if time.monotonic() >= self.deadline:
                raise TimeoutError("Resident timeout")
            self._write()
            chunk = self.proc.stdout.read(65537)
            if chunk is None:
                return None
            if not chunk:
                raise EOFError("Resident closed stdout")
            self.reply.extend(chunk)
            if len(self.reply) > 65536:
                raise ValueError("Oversized reply")
            if b"\n" not in self.reply:
                return None
            row = json.loads(self.reply)
            if (
                self.pending
                or not isinstance(row, dict)
                or row.get("attempts") != self.attempts
            ):
                raise ValueError("Unexpected resident reply")
            codes = row.get("codes")
            if (
                not isinstance(codes, list)
                or len(codes) != len(self.attempts)
                or any(type(code) is not int or not 0 <= code <= 255 for code in codes)
            ):
                raise ValueError("Expected one exit code per attempt")
            return codes
        except (OSError, EOFError, ValueError) as exc:
            print("resident failure", self.log, repr(exc), flush=True)
            self.close()
            return [125] * len(self.attempts)

    def close(self):
        if self.proc.stdin.closed:
            return
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait()
        self.proc.stdout.close()
