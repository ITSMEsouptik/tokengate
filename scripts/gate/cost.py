"""Gate check (needs the owner for the last step): the cost log matches the provider's
usage within 1%, over 20 hosted calls.

Sends --n calls (half streamed) through a real gateway to Claude only, then sums what the
gateway logged: input and output tokens and INR. Prints the UTC window the calls ran in.
The provider side has to come from Anthropic: its Console usage page for that window and
key (or the Admin API), compared with the token totals printed here. Within 1% passes.

Needs ANTHROPIC_API_KEY (n short Haiku calls):
    python -m scripts.gate.cost [--n 20]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import httpx

from scripts.gate.servers import gateway

KEY = "gate-cost-key"
GW = 18360
MODEL = "claude-haiku-5-5"
# INR per million tokens: Haiku 5.5 list $0.10 / $0.50 at 96 INR per USD. The gate compares tokens.
PRICE_IN, PRICE_OUT = 9.6, 48.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    backends = [{"name": "claude", "kind": "hosted", "base_url": "https://api.anthropic.com/v1", "model": MODEL,
                 "api_key_env": "ANTHROPIC_API_KEY", "timeout_s": 60, "price_in_inr_per_mtok": PRICE_IN,
                 "price_out_inr_per_mtok": PRICE_OUT}]
    keys = {KEY: {"name": "gate", "rpm": 1000, "daily_inr": 5}}
    questions = ["Name a prime number between {} and {}.".format(10 * i, 10 * i + 20) for i in range(args.n)]
    with tempfile.TemporaryDirectory() as tmp:
        started = datetime.now(UTC)
        with gateway(GW, backends, keys, Path(tmp)), httpx.Client(timeout=120) as client:
            for i, q in enumerate(questions):
                body = {"messages": [{"role": "user", "content": q}], "max_tokens": 100, "stream": i % 2 == 1}
                r = client.post(f"http://127.0.0.1:{GW}/v1/chat/completions", json=body,
                                headers={"Authorization": f"Bearer {KEY}", "X-TG-Tag": "gate.cost"})
                if r.status_code != 200:
                    print(f"call {i} failed: {r.status_code} {r.text[:200]}")
                    return 1
        ended = datetime.now(UTC)
        lines = [json.loads(line) for line in (Path(tmp) / f"gateway-{GW}.log").read_text().splitlines()
                 if line.startswith("{")]
    calls = [e for e in lines if e.get("tag") == "gate.cost"]
    tin = sum(e["prompt_tokens"] for e in calls)
    tout = sum(e["completion_tokens"] for e in calls)
    inr = sum(e["cost_inr"] for e in calls)
    estimated = sum(1 for e in calls if e["usage_estimated"])
    print(f"window (UTC): {started:%Y-%m-%d %H:%M:%S} to {ended:%H:%M:%S}, model {MODEL}")
    print(f"gateway logged {len(calls)} calls: input tokens {tin}, output tokens {tout}, "
          f"INR {inr:.6f} at placeholder prices; usage estimated on {estimated} calls")
    print("Compare with Anthropic's usage for this window (Console > Usage, this key and model):")
    print(f"  pass if input and output tokens are each within 1% of {tin} and {tout}")
    ok = len(calls) == args.n and estimated == 0
    print("GATE cost log: gateway side", "COMPLETE" if ok else "INCOMPLETE", "- provider side needs the owner")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
