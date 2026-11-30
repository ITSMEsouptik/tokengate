"""Real backend replies (recorded by scripts/record_fixtures.py), replayed through the gateway.

These check the gateway against what real backends actually send, not what our fakes
assume they send (knowledge store, decision D2).
"""
import json

import pytest

from tests.conftest import KEY, load_fixture, recorded
from tests.test_streaming import events

AUTH = {"Authorization": f"Bearer {KEY}"}


async def post(client, scenario_body: dict, **extra):
    body = {k: v for k, v in scenario_body.items() if k != "model"}  # the gateway picks the model
    return await client.post("/v1/chat/completions", json={**body, **extra}, headers=AUTH)


def usage_of(fixture: dict) -> dict:
    if fixture["events"] is not None:
        chunks = [json.loads(e) for e in fixture["events"] if e != "[DONE]"]
        return next(c["usage"] for c in chunks if c.get("usage"))
    return fixture["body"]["usage"]


# ---- Ollama (qwen3-vl:8b) ----------------------------------------------------------

@pytest.mark.parametrize("scenario", ["plain", "stream", "tool_call", "tiny_stream"])
async def test_ollama_reply_is_relayed_and_charged_from_its_real_usage(make_client, scenario):
    f = load_fixture("ollama", scenario)
    lines = []
    client, fake = await make_client({"a": recorded("ollama", scenario)}, log_sink=lines.append)
    r = await post(client, f["request"])
    assert r.status_code == 200 and fake.calls == ["a.test"]
    usage = usage_of(f)
    line = json.loads(lines[-1])
    # Charged exactly what the real backend reported, not an estimate.
    assert (line["prompt_tokens"], line["completion_tokens"]) == (usage["prompt_tokens"], usage["completion_tokens"])
    assert line["usage_estimated"] is False
    if f["events"] is not None:
        assert events(r)[-1] == "[DONE]"
        assert line["stream_outcome"] == "completed"


async def test_ollama_reasoning_counts_as_the_first_token(make_client):
    # Real qwen3-vl sends delta.reasoning from the first chunk, and here never any content.
    # Replayed at 1 ms per event the stream lasts about 0.8 s, longer than the 0.3 s
    # first-token limit: only counting reasoning as a token keeps it from falling back.
    client, fake = await make_client({"a": recorded("ollama", "stream", pace_s=0.001), "b": 200},
                                     options={"a": {"first_token_timeout_s": 0.3}})
    r = await post(client, load_fixture("ollama", "stream")["request"])
    assert r.status_code == 200 and fake.calls == ["a.test"]
    assert r.headers["x-tokengate-fallback"] == "false"


async def test_ollama_tool_call_reaches_the_caller_unchanged(make_client):
    f = load_fixture("ollama", "tool_call")
    client, _ = await make_client({"a": recorded("ollama", "tool_call")})
    r = await post(client, f["request"])
    assert r.json()["choices"][0]["message"]["tool_calls"] == f["body"]["choices"][0]["message"]["tool_calls"]
    assert r.json()["choices"][0]["finish_reason"] == "tool_calls"


def test_ollama_spent_the_whole_budget_on_reasoning():
    # Recorded 2026-11-30: with max_tokens 800, qwen3-vl reasoned for all 800 tokens and
    # returned no answer (LIMITS L-073). This pins the observation the fix must address.
    f = load_fixture("ollama", "plain")
    choice = f["body"]["choices"][0]
    assert f["request"]["max_tokens"] == 800
    assert choice["finish_reason"] == "length" and choice["message"]["content"] == ""
    assert f["body"]["usage"]["completion_tokens"] == 800
