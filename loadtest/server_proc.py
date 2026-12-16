"""Start the voice agent server as a subprocess for benchmarks and load tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ServerProcess:
    def __init__(self, port: int = 8765, env: dict[str, str] | None = None, log_path: Path | None = None):
        self.port = port
        self.env = {**os.environ, "PORT": str(port), "LOG_LEVEL": "WARNING", **(env or {})}
        self.log_path = log_path or ROOT / "results" / "tmp" / f"server-{port}.log"
        self.proc: subprocess.Popen | None = None

    @property
    def http(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def ws(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws"

    def start(self, timeout: float = 240) -> dict:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "voiceagent.server"],
            cwd=ROOT,
            env=self.env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with {self.proc.returncode}; see {self.log_path}")
            try:
                return self.health()
            except OSError:
                time.sleep(0.5)
        raise TimeoutError(f"server not healthy after {timeout}s; see {self.log_path}")

    def health(self) -> dict:
        with urllib.request.urlopen(self.http + "/health", timeout=5) as r:  # noqa: S310 - local URL
            return json.loads(r.read())

    def metrics(self) -> str:
        with urllib.request.urlopen(self.http + "/metrics", timeout=5) as r:  # noqa: S310 - local URL
            return r.read().decode()

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "_log", None):
            self._log.close()

    def __enter__(self) -> ServerProcess:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def metric_value(text: str, name: str, labels: str = "") -> float | None:
    """Read one sample from Prometheus text format, e.g. metric_value(t, 'va_turns_total', 'route="answer"')."""
    for line in text.splitlines():
        if line.startswith(name) and (not labels or labels in line):
            head = line.split(" ")[0]
            if head == name or head.startswith(name + "{"):
                return float(line.rsplit(" ", 1)[1])
    return None
