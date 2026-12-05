"""Gate check: gateway overhead p95 < 20 ms, against a fake backend with fixed latency.

Starts a fake backend (fixed delay) and a real gateway in front of it, then times the
same request sent straight to the backend and through the gateway. Overhead of a call =
its time through the gateway minus the median time straight to the backend, so it
includes everything the gateway adds: auth, limits, budget, logging and its own HTTP
hop to the backend.

    python -m scripts.gate.overhead [--n 500] [--latency-ms 50] [--concurrency 10]
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import tempfile
import time
from pathlib import Path

import httpx

from scripts.gate.servers import fake_backend, gateway, percentile

TARGET_MS = 20.0
KEY = "gate-overhead-key"
BODY = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}


async def timed(client: httpx.AsyncClient, url: str, headers: dict, stream: bool) -> float:
    start = time.perf_counter()
    if stream:
        async with client.stream("POST", url, json={**BODY, "stream": True}, headers=headers) as r:
            async for _ in r.aiter_bytes():
                pass  # to the end of the stream: the whole call, like the plain case
    else:
        r = await client.post(url, json=BODY, headers=headers)
    assert r.status_code == 200, r.status_code
    return (time.perf_counter() - start) * 1000


async def run(url: str, headers: dict, n: int, concurrency: int, stream: bool) -> list[float]:
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=30, limits=limits) as client:
        for _ in range(20):  # warm-up: connections, imports, first-call costs
            await timed(client, url, headers, stream)
        times: list[float] = []

        async def worker(count: int):
            for _ in range(count):
                times.append(await timed(client, url, headers, stream))

        await asyncio.gather(*(worker(n // concurrency) for _ in range(concurrency)))
        return times


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--latency-ms", type=float, default=50)
    ap.add_argument("--concurrency", type=int, default=10)
    args = ap.parse_args()
    backend = {"name": "fake", "kind": "hosted", "base_url": "http://127.0.0.1:18301/v1", "model": "fake",
               "price_in_inr_per_mtok": 0, "price_out_inr_per_mtok": 0}
    keys = {KEY: {"name": "gate", "rpm": 1_000_000, "daily_inr": 1_000_000}}
    ok = True
    with tempfile.TemporaryDirectory() as tmp, fake_backend(18301, args.latency_ms, Path(tmp)), \
            gateway(18300, [backend], keys, Path(tmp)):
        print(f"fake backend latency {args.latency_ms} ms, n={args.n}, concurrency={args.concurrency}")
        for stream in (False, True):
            for conc in (1, args.concurrency):
                direct = asyncio.run(run("http://127.0.0.1:18301/v1/chat/completions", {}, args.n, conc, stream))
                via = asyncio.run(run("http://127.0.0.1:18300/v1/chat/completions",
                                      {"Authorization": f"Bearer {KEY}"}, args.n, conc, stream))
                base = statistics.median(direct)
                overhead = [t - base for t in via]
                p50, p95, p99 = (percentile(overhead, p) for p in (50, 95, 99))
                passed = p95 < TARGET_MS
                ok = ok and passed
                kind = "stream" if stream else "plain "
                print(f"{kind} concurrency {conc:>2}: direct median {base:6.1f} ms | overhead p50 {p50:5.1f} "
                      f"p95 {p95:5.1f} p99 {p99:5.1f} ms | {'PASS' if passed else 'FAIL'} (p95 < {TARGET_MS:.0f} ms)")
    print("GATE overhead:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
