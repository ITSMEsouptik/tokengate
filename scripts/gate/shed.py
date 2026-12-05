"""Live check: a busy local model is skipped (load shedding), and the reply says why.

Measured 2026-12-05: Ollama here generates one reply at a time (OLLAMA_NUM_PARALLEL
unset), so a second call waits for the first to finish. With max_in_flight 1 on the
local backend, the gateway sends calls that would queue there to the hosted fallback.

Sends --n simultaneous plain calls through a real gateway (Ollama with max_in_flight 1,
then Claude Haiku). Passes when exactly one is answered locally and the rest by Claude,
each of those with X-TokenGate-Fallback: true, X-TG-Route-Used: hosted and
X-TG-Fallback-Reason: queue_full.

Needs Ollama running and ANTHROPIC_API_KEY (n-1 Haiku calls):
    python -m scripts.gate.shed [--n 3]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

import httpx

from scripts.gate.servers import gateway

KEY = "gate-shed-key"
GW = 18350
BODY = {"messages": [{"role": "user", "content": "Say hello in one word."}], "max_tokens": 800}


async def main_async(n: int) -> bool:
    async with httpx.AsyncClient(timeout=180) as client:
        await client.post(f"http://127.0.0.1:{GW}/v1/chat/completions", json=BODY,  # load the model
                          headers={"Authorization": f"Bearer {KEY}", "X-TG-Route": "local"})
        rs = await asyncio.gather(*(client.post(f"http://127.0.0.1:{GW}/v1/chat/completions", json=BODY,
                                                headers={"Authorization": f"Bearer {KEY}"}) for _ in range(n)))
    rows = [(r.status_code, r.headers.get("x-tokengate-backend"), r.headers.get("x-tokengate-fallback"),
             r.headers.get("x-tg-route-used"), r.headers.get("x-tg-fallback-reason")) for r in rs]
    for row in rows:
        print("  status {} backend {} fallback {} route-used {} fallback-reason {}".format(*row))
    local = [r for r in rows if r[1] == "ollama"]
    hosted = [r for r in rows if r[1] == "claude"]
    checks = {
        "every call answered": all(r[0] == 200 for r in rows),
        "exactly one answered by the local model": (
            len(local) == 1 and local[0][2] == "false" and local[0][3] == "local"),
        "the rest skipped the busy local model for Claude, and the headers say so": len(hosted) == n - 1 and all(
            r[2] == "true" and r[3] == "hosted" and r[4] == "queue_full" for r in hosted),
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return all(checks.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    backends = [
        {"name": "ollama", "kind": "local", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen3-vl:8b",
         "timeout_s": 120, "max_in_flight": 1},
        {"name": "claude", "kind": "hosted", "base_url": "https://api.anthropic.com/v1", "model": "claude-haiku-5-5",
         "api_key_env": "ANTHROPIC_API_KEY", "timeout_s": 60, "max_in_flight": 15, "queue_wait_s": 60,
         "price_in_inr_per_mtok": 90, "price_out_inr_per_mtok": 450},  # placeholder prices: routing check only
    ]
    keys = {KEY: {"name": "gate", "rpm": 1000, "daily_inr": 5}}
    with tempfile.TemporaryDirectory() as tmp, gateway(GW, backends, keys, Path(tmp)):
        ok = asyncio.run(main_async(args.n))
    print("CHECK local load shedding:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
