"""Gate check (mechanics): chain-through. A PC gateway whose only hosted backend is a cloud
gateway, which holds the one hosted budget (LIMITS L-074).

Runs both gateways on this machine: "cloud" in TG_MODE=hosted-only in front of a fake
provider priced 1 INR per token; "pc" with a local backend that is down and the cloud
gateway as its hosted backend ("tokengate": true, priced 0, so only the cloud budget
counts). The gate's full check needs the cloud gateway really deployed; this one proves
the mechanics. Passes when:
  - a plain and a streamed call succeed through the chain;
  - tag, trace ID and request ID arrive in the cloud gateway's log;
  - the cloud budget is the only cap: past it, the caller gets the cloud's 429
    budget_exhausted, and the provider gets 0 further calls.

    python -m scripts.gate.chain

Against a really deployed cloud gateway (the gate's full check), give its URL, the env
var that holds the key the PC uses at the cloud, and a command that prints the cloud's
JSON log lines (the cloud's own log is the evidence, as above). The cloud key's daily
cap should allow 2 to 6 calls at the provider's real prices (INR 0.03 for Haiku at
90/450 per million tokens), so the budget runs out within the script's calls:

    CLOUD_GATEWAY_KEY=... python -m scripts.gate.chain --cloud-url https://cloud.example/v1 \
        --cloud-model hosted \
        --cloud-log-cmd "ssh vm 'cd tokengate && docker compose logs --no-log-prefix gateway'"
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

from scripts.gate.servers import fake_backend, gateway

PC, CLOUD, FAKE = 18340, 18341, 18342
PC_KEY, CLOUD_KEY = "gate-pc-key", "gate-cloud-key-for-pc"
TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"
# 40 characters and max_tokens 20: the cloud holds 30 INR and charges 15 per call.
BODY = {"messages": [{"role": "user", "content": "x" * 40}], "max_tokens": 20}


def call(client: httpx.Client, i: int, stream: bool = False) -> httpx.Response:
    headers = {"Authorization": f"Bearer {PC_KEY}", "X-TG-Tag": "brain.chain", "X-Request-ID": f"chain-{i}",
               "traceparent": f"00-{TRACE}-00f067aa0ba902b7-01"}
    r = client.post(f"http://127.0.0.1:{PC}/v1/chat/completions", json={**BODY, "stream": stream}, headers=headers)
    r.read()
    return r


def _json_lines(text: str) -> list[dict]:
    """The gateway's request log lines, from raw stdout lines (docker compose logs) or from
    `gcloud logging read --format=json`, a JSON array of entries with a `jsonPayload`."""
    out: list[dict] = []
    if text.lstrip().startswith("["):
        try:
            out = [e["jsonPayload"] for e in json.loads(text) if isinstance(e.get("jsonPayload"), dict)]
        except (json.JSONDecodeError, AttributeError):
            pass
    else:
        for line in text.splitlines():
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return [e for e in out if e.get("event") == "request"]


def run_deployed(url: str, key_env: str, log_cmd: str, max_calls: int, model: str) -> int:
    """The same checks, with the cloud gateway deployed elsewhere and a real provider behind it."""
    cloud_key = os.environ.get(key_env)
    if not cloud_key:
        print(f"set {key_env} to the key the PC uses at the cloud gateway")
        return 2
    pc_backends = [
        {"name": "ollama", "kind": "local", "base_url": "http://127.0.0.1:9/v1", "model": "m", "timeout_s": 2},
        {"name": "cloud", "kind": "hosted", "base_url": url.rstrip("/"), "model": model,
         "api_key_env": "CLOUD_GATEWAY_KEY", "tokengate": True, "timeout_s": 60,
         "price_in_inr_per_mtok": 0, "price_out_inr_per_mtok": 0},
    ]
    pc_keys = {PC_KEY: {"name": "brain", "rpm": 1000, "daily_inr": 1}}
    results: list[httpx.Response] = []
    with tempfile.TemporaryDirectory() as tmp, gateway(PC, pc_backends, pc_keys, Path(tmp),
                                                       CLOUD_GATEWAY_KEY=cloud_key), httpx.Client(timeout=90) as client:
        for i in range(1, max_calls + 1):
            results.append(call(client, i, stream=(i == 2)))
            if sum(r.status_code == 429 for r in results) >= 3:
                break
    log = _json_lines(subprocess.run(log_cmd, shell=True, capture_output=True, text=True, timeout=60).stdout)
    by_id = {e.get("request_id"): e for e in log}
    first = by_id.get("chain-1", {})
    refused = [i for i, r in enumerate(results, 1) if r.status_code != 200]
    after = [by_id.get(f"chain-{i}", {}) for i in range(refused[0] + 1, len(results) + 1)] if refused else []
    checks = {
        "a plain call succeeds through the chain": results[0].status_code == 200,
        "a streamed call succeeds through the chain": (
            len(results) > 1 and results[1].status_code == 200 and "data: [DONE]" in results[1].text),
        "tag, trace ID and request ID arrive in the cloud log": (
            first.get("tag") == "brain.chain" and first.get("trace_id") == TRACE),
        "past the cloud budget the caller gets its 429 budget_exhausted": bool(refused) and all(
            results[i - 1].status_code == 429 and results[i - 1].json()["error"]["type"] == "budget_exhausted"
            for i in refused),
        "0 provider attempts at the cloud once its budget refused": bool(after) and all(
            e.get("status") == 429 and e.get("attempts") == [] for e in after),
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"calls: {len(results)}; refused for budget: {len(refused)}; cloud log lines read: {len(log)}")
    ok = all(checks.values())
    print("GATE chain-through (deployed cloud gateway):", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-url", help="base URL of a deployed cloud gateway, ending in /v1")
    ap.add_argument("--cloud-key-env", default="CLOUD_GATEWAY_KEY")
    ap.add_argument("--cloud-log-cmd", help="command that prints the cloud gateway's JSON log lines")
    ap.add_argument("--cloud-model", default="default", help="the cloud gateway's route name for hosted calls")
    ap.add_argument("--max-calls", type=int, default=12)
    args = ap.parse_args(argv)
    if args.cloud_url:
        if not args.cloud_log_cmd:
            ap.error("--cloud-log-cmd is required with --cloud-url")
        return run_deployed(args.cloud_url, args.cloud_key_env, args.cloud_log_cmd, args.max_calls, args.cloud_model)
    provider = {"name": "provider", "kind": "hosted", "base_url": f"http://127.0.0.1:{FAKE}/v1", "model": "fake",
                "price_in_inr_per_mtok": 1_000_000, "price_out_inr_per_mtok": 1_000_000}
    cloud_keys = {CLOUD_KEY: {"name": "pc", "rpm": 1000, "daily_inr": 60}}
    pc_backends = [
        {"name": "ollama", "kind": "local", "base_url": "http://127.0.0.1:9/v1", "model": "m", "timeout_s": 2},
        {"name": "cloud", "kind": "hosted", "base_url": f"http://127.0.0.1:{CLOUD}/v1", "model": "default",
         "api_key_env": "CLOUD_GATEWAY_KEY", "tokengate": True, "timeout_s": 30,
         "price_in_inr_per_mtok": 0, "price_out_inr_per_mtok": 0},
    ]
    pc_keys = {PC_KEY: {"name": "brain", "rpm": 1000, "daily_inr": 1}}
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        with fake_backend(FAKE, 10, d), gateway(CLOUD, [provider], cloud_keys, d, TG_MODE="hosted-only"), \
                gateway(PC, pc_backends, pc_keys, d, CLOUD_GATEWAY_KEY=CLOUD_KEY), httpx.Client(timeout=30) as client:
            plain, streamed = call(client, 1), call(client, 2, stream=True)
            checks["a plain call succeeds through the chain"] = plain.status_code == 200
            checks["a streamed call succeeds through the chain"] = (
                streamed.status_code == 200 and "data: [DONE]" in streamed.text)
            results = [call(client, 3 + i) for i in range(4)]
            served = httpx.get(f"http://127.0.0.1:{FAKE}/calls").json()["n"]
            # Streamed: a refusal must reach a streaming caller too, which needs the 429 body read first.
            later = [call(client, 10 + i, stream=True) for i in range(3)]
            served_after = httpx.get(f"http://127.0.0.1:{FAKE}/calls").json()["n"]
        cloud_log = [json.loads(line) for line in (d / f"gateway-{CLOUD}.log").read_text().splitlines()
                     if line.startswith("{")]
    first = next((e for e in cloud_log if e["request_id"] == "chain-1"), {})
    checks["tag, trace ID and request ID arrive in the cloud log"] = (
        first.get("tag") == "brain.chain" and first.get("trace_id") == TRACE)
    refused = [r for r in results + later if r.status_code != 200]
    checks["past the cloud budget the caller gets its 429 budget_exhausted"] = bool(refused) and all(
        r.status_code == 429 and r.json()["error"]["type"] == "budget_exhausted" for r in refused)
    checks["0 provider calls once the cloud budget refused"] = served_after == served and all(
        r.status_code == 429 for r in later)
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"provider calls: {served_after}; calls refused for budget: {len(refused)}")
    ok = all(checks.values())
    print("GATE chain-through (mechanics, both gateways local):", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
