"""Gate check: chaos. Stop Ollama mid-run during 50 mixed requests (half streaming).

A real gateway with one route: Ollama first, Claude as the fallback. Requests start a
little apart and overlap; after --stop-after seconds the local model is stopped.
Passes when:
  - every request with no first token at the stop (all plain ones, and streams that
    hadn't started) succeeded, and each one that fell back has its reason logged;
  - every stream already past its first token at the stop either finished or ended with
    an error event (no [DONE]) and was logged;
  - nothing else failed.
Both groups must be non-empty, or the run proves nothing and the script says so.

Needs Ollama running with the model pulled and ANTHROPIC_API_KEY set (a few Haiku calls):
    python -m scripts.gate.chaos [--n 50] [--stop-after 8] [--stop-cmd "pkill -x ollama"]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from scripts.gate.servers import gateway

KEY = "gate-chaos-key"
GW = 18330
ASK = [{"role": "user", "content": "Name three primary colours, one per line."}]


@dataclass
class Call:
    i: int
    stream: bool
    status: int = 0
    first_token_at: float | None = None  # monotonic time
    done: bool = False  # [DONE] seen, or a 200 plain reply
    error_event: bool = False
    end_at: float = 0.0
    body: str = ""  # a failed reply's body, to show why


async def run_one(client: httpx.AsyncClient, call: Call) -> None:
    headers = {"Authorization": f"Bearer {KEY}", "X-Request-ID": f"chaos-{call.i}", "X-TG-Tag": "gate.chaos"}
    body = {"messages": ASK, "max_tokens": 800, "stream": call.stream}
    try:
        if not call.stream:
            r = await client.post(f"http://127.0.0.1:{GW}/v1/chat/completions", json=body, headers=headers)
            call.status, call.done = r.status_code, r.status_code == 200
            if not call.done:
                call.body = r.text[:300]
            return
        async with client.stream("POST", f"http://127.0.0.1:{GW}/v1/chat/completions", json=body,
                                 headers=headers) as r:
            call.status = r.status_code
            if r.status_code != 200:
                call.body = (await r.aread()).decode(errors="replace")[:300]
                return
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    call.done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    call.error_event = True
                    break
                delta = (event.get("choices") or [{}])[0].get("delta") or {}
                if call.first_token_at is None and any(delta.get(k) for k in ("content", "reasoning",
                                                                                "reasoning_content")):
                    call.first_token_at = time.monotonic()
    finally:
        call.end_at = time.monotonic()


async def drive(n: int, stop_after: float, stop_cmd: str, gap_s: float) -> tuple[list[Call], float]:
    calls = [Call(i, stream=i % 2 == 0) for i in range(n)]
    for c in calls:
        c.end_at = 0.0
    async with httpx.AsyncClient(timeout=300) as client:
        start = time.monotonic()

        async def launch(call: Call):
            await asyncio.sleep(call.i * gap_s)
            await run_one(client, call)

        tasks = [asyncio.create_task(launch(c)) for c in calls]
        await asyncio.sleep(stop_after)
        # Ollama generates one reply at a time here, so wait until a stream is mid-answer:
        # otherwise the stop may land between replies and cut nothing.
        while not any(c.stream and c.first_token_at and not c.end_at for c in calls):
            if all(t.done() for t in tasks):
                break
            await asyncio.sleep(0.05)
        stopped_at = time.monotonic()
        subprocess.run(shlex.split(stop_cmd), check=False)
        print(f"stopped the local model at {stopped_at - start:.1f} s: {stop_cmd}")
        await asyncio.gather(*tasks)
    return calls, stopped_at


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--stop-after", type=float, default=8.0)
    ap.add_argument("--gap", type=float, default=0.3, help="seconds between request starts")
    ap.add_argument("--stop-cmd", default="pkill -x ollama")
    ap.add_argument("--hosted-model", default="claude-haiku-5-5")
    args = ap.parse_args()
    backends = [
        {"name": "ollama", "kind": "local", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen3-vl:8b",
         "timeout_s": 120, "breaker_failures": 2, "breaker_cooldown_s": 300},
        # Placeholder prices: this check is about routing, not cost.
        {"name": "claude", "kind": "hosted", "base_url": "https://api.anthropic.com/v1", "model": args.hosted_model,
         "api_key_env": "ANTHROPIC_API_KEY", "timeout_s": 60, "drop_params": ["temperature"],
         # Anthropic refuses past about 20 calls at once on this account: queue below that.
         "max_in_flight": 15, "queue_wait_s": 60,
         "price_in_inr_per_mtok": 90, "price_out_inr_per_mtok": 450},
    ]
    keys = {KEY: {"name": "gate", "rpm": 1_000_000, "daily_inr": 50}}
    with tempfile.TemporaryDirectory() as tmp:
        with gateway(GW, backends, keys, Path(tmp)):
            # Load the model first, so the run starts with local actually serving.
            httpx.post(f"http://127.0.0.1:{GW}/v1/chat/completions", json={"messages": ASK, "max_tokens": 800},
                       headers={"Authorization": f"Bearer {KEY}"}, timeout=180)
            calls, stopped_at = asyncio.run(drive(args.n, args.stop_after, args.stop_cmd, args.gap))
        logs = {}
        for line in (Path(tmp) / f"gateway-{GW}.log").read_text().splitlines():
            if line.startswith("{"):
                entry = json.loads(line)
                logs[entry["request_id"]] = entry

    # In flight at the stop with a token already sent: these can no longer fall back.
    started = [c for c in calls if c.stream and c.first_token_at is not None and c.first_token_at < stopped_at
               and c.end_at > stopped_at]
    before = [c for c in calls if c.end_at <= stopped_at]  # finished before the stop
    not_started = [c for c in calls if c not in started and c not in before]
    failures = []
    for c in not_started:
        log = logs.get(f"chaos-{c.i}", {})
        if not c.done:
            attempts = [(a["backend"], a["outcome"]) for a in log.get("attempts", [])]
            kind = "stream" if c.stream else "plain"
            failures.append(f"request {c.i} ({kind}) had no token at the stop but failed: status {c.status}, "
                            f"error {log.get('error')}, attempts {attempts}, body {c.body}")
        elif log.get("fell_back") and not log.get("fallback_reason"):
            failures.append(f"request {c.i} fell back with no reason logged")
    for c in started:
        log = logs.get(f"chaos-{c.i}")
        if not (c.done or c.error_event):
            failures.append(f"stream {c.i} was past its first token and ended with neither [DONE] nor an error")
        if log is None:
            failures.append(f"stream {c.i} has no log line")
    via = {}
    for c in not_started:
        log = logs.get(f"chaos-{c.i}", {})
        key = (log.get("backend"), log.get("fallback_reason"))
        via[key] = via.get(key, 0) + 1
    print(f"{len(calls)} requests ({sum(c.stream for c in calls)} streaming); finished before the stop: "
          f"{len(before)}, all ok: {all(c.done for c in before)}")
    failures += [f"request {c.i} failed before the stop: status {c.status}" for c in before if not c.done]
    print(f"  no token at the stop: {len(not_started)}; answered by (backend, fallback reason):")
    for (backend, reason), count in sorted(via.items(), key=lambda kv: -kv[1]):
        print(f"    {backend}, {reason}: {count}")
    cut = sum(1 for c in started if c.error_event)
    print(f"  streams past their first token at the stop: {len(started)} "
          f"({cut} ended with an error event, {len(started) - cut} finished)")
    for f in failures:
        print("  FAIL ", f)
    inconclusive = not started or not any(logs.get(f"chaos-{c.i}", {}).get("fell_back") for c in not_started)
    if inconclusive:
        print("  INCONCLUSIVE: no stream was mid-way at the stop, or nothing fell back; change --stop-after")
    ok = not failures and not inconclusive
    print("GATE chaos:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
