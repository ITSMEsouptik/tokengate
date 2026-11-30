"""Record what real backends send, so tests can replay it through the gateway.

Calls each backend directly (not through TokenGate) with a fixed set of requests and
saves status, a few safe headers, and the body or the raw SSE lines under
tests/fixtures/<target>/<scenario>.json. Request headers are never saved, and the
file is refused if it would contain the API key.

    python scripts/record_fixtures.py ollama
    python scripts/record_fixtures.py claude-haiku claude-sonnet claude-opus

Costs real money for Claude targets (a few short calls each). Needs ANTHROPIC_API_KEY
in the environment for them; Ollama must be running for the ollama target.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"

CLAUDE = "https://api.anthropic.com/v1"
TARGETS = {
    "ollama": {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen3-vl:8b", "key_env": None},
    "claude-haiku": {"base_url": CLAUDE, "model": "claude-haiku-5-5", "key_env": "ANTHROPIC_API_KEY"},
    "claude-sonnet": {"base_url": CLAUDE, "model": "claude-sonnet-5-5", "key_env": "ANTHROPIC_API_KEY"},
    "claude-opus": {"base_url": CLAUDE, "model": "claude-opus-5-5", "key_env": "ANTHROPIC_API_KEY"},
}

# Only these response headers are kept: what the gateway reads, nothing that identifies
# an account or organisation.
SAFE_HEADERS = {"content-type", "retry-after"}

ASK = [{"role": "user", "content": "In one short sentence: why is the sky blue?"}]
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
# Reasoning models (qwen3-vl) use up small budgets thinking; 800 left room for an answer
# in the 29 Nov runs.
ROOM = 800

# name -> (request body, which targets it applies to: "all" or "claude")
SCENARIOS = {
    "plain": ({"messages": ASK, "max_tokens": ROOM}, "all"),
    "stream": ({"messages": ASK, "max_tokens": ROOM, "stream": True,
                "stream_options": {"include_usage": True}}, "all"),
    "tool_call": ({"messages": [{"role": "user", "content": "What's the weather in Kolkata?"}],
                   "tools": [WEATHER_TOOL], "max_tokens": ROOM}, "all"),
    "tiny_stream": ({"messages": ASK, "max_tokens": 5, "stream": True,
                     "stream_options": {"include_usage": True}}, "all"),
    # Lattice sends temperature; Claude 4.7+ rejects values below 1 (LIMITS L-070).
    "temperature": ({"messages": ASK, "max_tokens": ROOM, "temperature": 0.2}, "claude"),
    "bad_key": ({"messages": ASK, "max_tokens": ROOM}, "claude"),
}


def record(client: httpx.Client, target: str, scenario: str) -> dict:
    spec = TARGETS[target]
    body, _ = SCENARIOS[scenario]
    body = {**body, "model": spec["model"]}
    key = os.environ.get(spec["key_env"]) if spec["key_env"] else None
    headers = {"Content-Type": "application/json"}
    if scenario == "bad_key":
        headers["Authorization"] = "Bearer sk-ant-invalid-for-recording"
    elif key:
        headers["Authorization"] = f"Bearer {key}"

    started = time.perf_counter()
    first_byte = None
    events: list[str] = []
    with client.stream("POST", f"{spec['base_url']}/chat/completions", json=body, headers=headers) as resp:
        if body.get("stream") and resp.status_code == 200:
            for line in resp.iter_lines():
                if first_byte is None:
                    first_byte = time.perf_counter() - started
                if line.startswith("data: "):
                    events.append(line[6:])
            text = None
        else:
            text = resp.read().decode()
            first_byte = time.perf_counter() - started
    try:
        parsed = json.loads(text) if text is not None else None
    except ValueError:
        parsed = None
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": target,
        "model": spec["model"],
        "request": body,  # the body only; request headers (the key) are never saved
        "status": resp.status_code,
        "headers": {k: v for k, v in resp.headers.items() if k.lower() in SAFE_HEADERS},
        "body": parsed,
        "raw_body": text if parsed is None and text is not None else None,
        "events": events if body.get("stream") and resp.status_code == 200 else None,
        "timing_s": {"first_byte": round(first_byte or 0, 3), "total": round(time.perf_counter() - started, 3)},
    }


def save(fixture: dict, keys: list[str]) -> Path:
    text = json.dumps(fixture, indent=2, ensure_ascii=False)
    for key in keys:
        if key and key in text:
            raise SystemExit(f"refusing to save {fixture['target']}/{fixture['scenario']}: it contains the API key")
    path = OUT / fixture["target"] / f"{fixture['scenario']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="+", choices=sorted(TARGETS))
    parser.add_argument("--only", nargs="*", choices=sorted(SCENARIOS), help="record only these scenarios")
    args = parser.parse_args()
    keys = [os.environ.get(t["key_env"], "") for t in TARGETS.values() if t["key_env"]]
    with httpx.Client(timeout=httpx.Timeout(180, connect=10)) as client:
        for target in args.targets:
            if TARGETS[target]["key_env"] and not os.environ.get(TARGETS[target]["key_env"]):
                sys.exit(f"{target}: set {TARGETS[target]['key_env']} first")
            for scenario, (_, applies) in SCENARIOS.items():
                if args.only and scenario not in args.only:
                    continue
                if applies == "claude" and not target.startswith("claude"):
                    continue
                fixture = {"scenario": scenario, **record(client, target, scenario)}
                path = save(fixture, keys)
                events = len(fixture["events"]) if fixture["events"] is not None else "-"
                print(f"{target:14} {scenario:12} {fixture['status']}  events={events}  "
                      f"first_byte={fixture['timing_s']['first_byte']}s  -> {path.relative_to(OUT.parent.parent)}")


if __name__ == "__main__":
    main()
