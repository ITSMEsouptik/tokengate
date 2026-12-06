"""Start a real gateway (and a fake backend) as separate processes for the gate checks.

Separate processes, not in-process test clients: the gate measures what a caller sees
over real HTTP, with uvicorn's own event loop and sockets in the path.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def _wait(url: str, proc: subprocess.Popen, timeout_s: float = 20) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"process exited early with {proc.returncode}")
        try:
            if httpx.get(url, timeout=1).status_code < 500:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"{url} not up after {timeout_s} s")


# Every setting the gateway reads (app/config.py; a test keeps this list in step). A shell or
# .env that sets one would change what a gate script measures, and DATABASE_URL would point a
# throwaway gateway at a real database. Not inherited: a script that wants one passes it.
NOT_INHERITED = (
    "BACKENDS", "GATEWAY_KEYS", "DEMO_KEY_NAME", "DEMO_IP_RPM", "MAX_PROMPT_CHARS", "TRUSTED_PROXY_HOPS",
    "DEFAULT_MAX_TOKENS", "ROUTES", "DEFAULT_ROUTE", "TG_MODE", "DATABASE_URL", "CALL_LOG_QUEUE",
    "METRICS_ENABLED", "DOCS_ENABLED",
)


def child_env(env: dict) -> dict:
    inherited = {k: v for k, v in os.environ.items() if k not in NOT_INHERITED}
    return {**inherited, **env}


@contextmanager
def process(args: list[str], env: dict, ready_url: str, log_path: Path):
    with open(log_path, "w") as log:
        proc = subprocess.Popen(args, cwd=ROOT, env=child_env(env), stdout=log, stderr=subprocess.STDOUT)
        try:
            _wait(ready_url, proc)
            yield proc
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


@contextmanager
def fake_backend(port: int, latency_ms: float, log_dir: Path):
    env = {"FAKE_LATENCY_MS": str(latency_ms)}
    args = [PY, "-m", "uvicorn", "scripts.gate.fake_backend:app", "--port", str(port), "--log-level", "warning"]
    with process(args, env, f"http://127.0.0.1:{port}/calls", log_dir / f"fake-{port}.log") as p:
        yield p


@contextmanager
def gateway(port: int, backends: list[dict], keys: dict, log_dir: Path, **extra_env):
    env = {"BACKENDS": json.dumps(backends), "GATEWAY_KEYS": json.dumps(keys), **extra_env}
    args = [PY, "-m", "uvicorn", "app.main:app_factory", "--factory", "--port", str(port), "--log-level", "warning"]
    with process(args, env, f"http://127.0.0.1:{port}/healthz", log_dir / f"gateway-{port}.log") as p:
        yield p


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: the smallest value with at least p% of values at or below it."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * p // 100))  # ceil(n * p / 100), at least 1
    return ordered[int(rank) - 1]
