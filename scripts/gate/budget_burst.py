"""Gate check: budget burst past the daily cap gives 0 hosted calls after the cap, and a
correct 429.

A real gateway in front of a fake hosted backend priced at 1 INR per token. Waves of
concurrent calls hit one key until its daily budget is gone, then more calls follow.
Passes when:
  - every call the backend served was charged, and the total is within the cap;
  - every refusal is 429 budget_exhausted;
  - once the budget refuses, the backend gets no further call.

    python -m scripts.gate.budget_burst [--cap 150] [--waves 3] [--wave-size 50]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

import httpx

from scripts.gate.servers import fake_backend, gateway

KEY = "gate-burst-key"
GW, FAKE = 18310, 18311
# 40 characters: the gateway estimates 10 prompt tokens; with max_tokens 20 it holds
# 30 INR per call. The fake backend reports 10 + 5 = 15 tokens: 15 INR charged.
BODY = {"messages": [{"role": "user", "content": "x" * 40}], "max_tokens": 20}
PER_CALL_INR = 15


async def call(client: httpx.AsyncClient) -> tuple[int, str | None]:
    r = await client.post(f"http://127.0.0.1:{GW}/v1/chat/completions", json=BODY,
                          headers={"Authorization": f"Bearer {KEY}"})
    kind = r.json().get("error", {}).get("type") if r.status_code != 200 else None
    return r.status_code, kind


async def backend_calls(client: httpx.AsyncClient) -> int:
    return (await client.get(f"http://127.0.0.1:{FAKE}/calls")).json()["n"]


async def burst(cap: float, waves: int, wave_size: int) -> bool:
    async with httpx.AsyncClient(timeout=30, limits=httpx.Limits(max_connections=wave_size)) as client:
        results = []
        for w in range(waves):
            wave = await asyncio.gather(*(call(client) for _ in range(wave_size)))
            results += wave
            ok = sum(1 for s, _ in wave if s == 200)
            print(f"wave {w + 1}: {ok} served, {wave_size - ok} refused")
        served_before = await backend_calls(client)
        after = [await call(client) for _ in range(10)]
        served_after = await backend_calls(client)

    statuses = {(s, k) for s, k in results + after if s != 200}
    ok_count = sum(1 for s, _ in results + after if s == 200)
    spent = ok_count * PER_CALL_INR
    checks = {
        "every backend call was a served (charged) call": served_after == ok_count,
        f"spent INR {spent} within the cap INR {cap:g}": spent <= cap,
        "every refusal is 429 budget_exhausted": statuses <= {(429, "budget_exhausted")},
        "0 backend calls after the budget refused": served_after == served_before
        and all(s == 429 for s, _ in after),
    }
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    print(f"{len(results) + len(after)} calls: {ok_count} served, {len(results) + len(after) - ok_count} refused")
    return all(checks.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=150)
    ap.add_argument("--waves", type=int, default=3)
    ap.add_argument("--wave-size", type=int, default=50)
    args = ap.parse_args()
    backend = {"name": "fake", "kind": "hosted", "base_url": f"http://127.0.0.1:{FAKE}/v1", "model": "fake",
               "price_in_inr_per_mtok": 1_000_000, "price_out_inr_per_mtok": 1_000_000}
    keys = {KEY: {"name": "gate", "rpm": 1_000_000, "daily_inr": args.cap}}
    with tempfile.TemporaryDirectory() as tmp, fake_backend(FAKE, 50, Path(tmp)), \
            gateway(GW, [backend], keys, Path(tmp)):
        ok = asyncio.run(burst(args.cap, args.waves, args.wave_size))
    print("GATE budget burst:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
