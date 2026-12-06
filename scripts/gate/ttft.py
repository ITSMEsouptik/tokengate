"""Gate check: time to first token from the local model, p95, reported (Brain's
baseline for its < 2 s target).

A real gateway in front of Ollama. Sequential streamed calls; for each, the time from
sending the request to the first event that carries a token of any kind (qwen3-vl
streams its reasoning first; the gateway counts that as the first token) and to the
first token of the answer itself. The first call loads the model and is reported
separately as the cold start. Each stream is closed as soon as the answer starts.

Needs Ollama running with the model pulled:
    python -m scripts.gate.ttft [--n 20] [--model qwen3-vl:8b-instruct]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import httpx

from scripts.gate.servers import gateway, percentile

KEY = "gate-ttft-key"
GW = 18320
OLLAMA = "http://127.0.0.1:11434/v1"
BODY = {"messages": [{"role": "user", "content": "Say hello in one word."}], "max_tokens": 800, "stream": True}


def one_call(client: httpx.Client) -> tuple[float | None, float | None]:
    """(first token of any kind, first answer token), in ms from sending the request."""
    start = time.perf_counter()
    first_any = first_answer = None
    with client.stream("POST", f"http://127.0.0.1:{GW}/v1/chat/completions", json=BODY,
                       headers={"Authorization": f"Bearer {KEY}"}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            delta = (json.loads(line[5:]).get("choices") or [{}])[0].get("delta") or {}
            now = (time.perf_counter() - start) * 1000
            if first_any is None and any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                first_any = now
            if delta.get("content"):
                first_answer = now
                break  # the answer has started: that is all this check needs
    return first_any, first_answer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--model", default="qwen3-vl:8b-instruct")
    args = ap.parse_args()
    backend = {"name": "ollama", "kind": "local", "base_url": OLLAMA, "model": args.model, "timeout_s": 120,
               "first_token_timeout_s": 120}
    keys = {KEY: {"name": "gate", "rpm": 1_000_000, "daily_inr": 0}}
    with tempfile.TemporaryDirectory() as tmp, gateway(GW, [backend], keys, Path(tmp)), \
            httpx.Client(timeout=180) as client:
        cold = one_call(client)
        print(f"cold start (loads the model): first token {cold[0]:.0f} ms, first answer token "
              f"{cold[1]:.0f} ms" if cold[1] else f"cold start: first token {cold[0]} ms, no answer")
        runs = [one_call(client) for _ in range(args.n)]
    anys = [a for a, _ in runs if a is not None]
    answers = [b for _, b in runs if b is not None]
    print(f"model {args.model}, {args.n} warm calls, sequential")
    for name, values in (("first token (any, reasoning included)", anys), ("first answer token", answers)):
        if values:
            print(f"  {name}: p50 {statistics.median(values):.0f} ms, p95 {percentile(values, 95):.0f} ms, "
                  f"max {max(values):.0f} ms  ({len(values)} of {args.n} calls)")
        else:
            print(f"  {name}: none in {args.n} calls")
    ok = len(anys) == args.n
    verdict = "PASS - every call streamed a token" if ok else "FAIL"
    print("GATE time to first token (reported):", verdict)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
