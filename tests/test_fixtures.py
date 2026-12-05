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

# plain, stream and tiny_stream hold no answer (only reasoning): tests/test_empty_reply.py.
@pytest.mark.parametrize("scenario", ["tool_call"])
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


# ---- Claude (Anthropic OpenAI-compatible layer) --------------------------------------
# Recorded 2026-12-02 from claude-haiku-5-5, claude-sonnet-5-5 and claude-opus-5-5.

CLAUDE = ["claude-haiku", "claude-sonnet", "claude-opus"]


@pytest.mark.parametrize("target", CLAUDE)
@pytest.mark.parametrize("scenario", ["plain", "stream", "tool_call"])
async def test_claude_reply_is_relayed_and_charged_from_its_real_usage(make_client, target, scenario):
    f = load_fixture(target, scenario)
    lines = []
    client, fake = await make_client({"a": recorded(target, scenario)}, log_sink=lines.append)
    r = await post(client, f["request"])
    assert r.status_code == 200 and fake.calls == ["a.test"]
    usage = usage_of(f)
    line = json.loads(lines[-1])
    assert (line["prompt_tokens"], line["completion_tokens"]) == (usage["prompt_tokens"], usage["completion_tokens"])
    assert line["usage_estimated"] is False
    if f["events"] is not None:
        assert events(r)[-1] == "[DONE]"
        assert line["stream_outcome"] == "completed"
        # Claude's finish event also carries usage; the caller must still get it.
        relayed = [json.loads(e) for e in events(r)[:-1]]
        assert any(c.get("choices") and c["choices"][0].get("finish_reason") for c in relayed)


@pytest.mark.parametrize("target", CLAUDE)
def test_claude_sends_stream_usage_on_the_finish_event(target):
    # Unlike our fakes, Claude has no separate usage-only event: usage rides on the event
    # that carries finish_reason. The relay must not hide that event from the client.
    chunks = [json.loads(e) for e in load_fixture(target, "stream")["events"] if e != "[DONE]"]
    with_usage = [c for c in chunks if c.get("usage")]
    assert len(with_usage) == 1 and with_usage[0]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("target", CLAUDE)
async def test_claude_tool_call_reaches_the_caller_unchanged(make_client, target):
    f = load_fixture(target, "tool_call")
    client, _ = await make_client({"a": recorded(target, "tool_call")})
    r = await post(client, f["request"])
    assert r.json()["choices"][0]["message"]["tool_calls"] == f["body"]["choices"][0]["message"]["tool_calls"]
    assert r.json()["choices"][0]["finish_reason"] == "tool_calls"


# The three problems step 3 found, as fixed: drop_params, auth_rejected, empty_reply.

@pytest.mark.parametrize("target", CLAUDE)
async def test_claude_temperature_400_is_relayed_when_drop_params_is_not_configured(make_client, target):
    # LIMITS L-070. Configure `drop_params: ["temperature", "top_p"]` on Claude backends
    # (tests/test_drop_params.py); without it, Claude's 400 reaches the caller, no fallback.
    f = load_fixture(target, "temperature")
    client, fake = await make_client({"a": recorded(target, "temperature"), "b": 200})
    r = await post(client, f["request"])
    assert r.status_code == 400 and fake.calls == ["a.test"]
    assert "temperature" in r.text


@pytest.mark.parametrize("target", CLAUDE)
async def test_rejected_gateway_key_falls_back(make_client, target):
    # LIMITS L-002, owner decision 2026-12-03 (tests/test_auth_rejected.py has the rest).
    client, fake = await make_client({"a": recorded(target, "bad_key"), "b": 200})
    r = await post(client, load_fixture(target, "bad_key")["request"])
    assert r.status_code == 200 and fake.calls == ["a.test", "b.test"]
    assert r.headers["x-tg-fallback-reason"] == "auth_rejected"


@pytest.mark.parametrize("target", CLAUDE)
async def test_claude_finish_event_reaches_a_caller_who_did_not_ask_for_usage(make_client, target):
    # The gateway always asks upstream for usage and hides usage-only events from callers
    # who didn't. Claude puts usage on the finish event itself, which must not be hidden.
    f = load_fixture(target, "stream")
    request = {k: v for k, v in f["request"].items() if k != "stream_options"}
    client, _ = await make_client({"a": recorded(target, "stream")})
    r = await post(client, request)
    relayed = [json.loads(e) for e in events(r)[:-1]]
    assert any(c.get("choices") and c["choices"][0].get("finish_reason") == "stop" for c in relayed)


# ---- Structured output and images, every backend ------------------------------------

ALL = ["ollama", *CLAUDE]


@pytest.mark.parametrize("target", ALL)
async def test_structured_output_passes_through_and_comes_back_as_matching_json(make_client, target):
    f = load_fixture(target, "json_schema")
    lines = []
    client, fake = await make_client({"a": recorded(target, "json_schema")}, log_sink=lines.append)
    r = await post(client, f["request"])
    assert r.status_code == 200
    assert fake.bodies[0]["response_format"] == f["request"]["response_format"]  # sent on unchanged
    answer = json.loads(r.json()["choices"][0]["message"]["content"])
    assert set(answer) == {"color", "reason"} and answer["color"].lower() == "blue"
    usage = usage_of(f)
    line = json.loads(lines[-1])
    assert (line["prompt_tokens"], line["completion_tokens"]) == (usage["prompt_tokens"], usage["completion_tokens"])


@pytest.mark.parametrize("target", ALL)
async def test_an_image_request_passes_the_length_limit_and_reaches_the_backend(make_client, target):
    # The prompt text is 46 characters, the image's data URL 130: with a limit of 60,
    # counting the image as text (the bug fixed in PR #29) would refuse it.
    f = load_fixture(target, "image")
    client, fake = await make_client({"a": recorded(target, "image")}, max_prompt_chars=60)
    r = await post(client, f["request"])
    assert r.status_code == 200
    assert fake.bodies[0]["messages"] == f["request"]["messages"]
    assert r.json()["choices"][0]["message"]["content"].strip().lower() == "red"


@pytest.mark.parametrize("target", ALL)
def test_the_budget_holds_at_least_what_each_backend_billed_for_the_image(target):
    # The hold adds IMAGE_TOKENS per image to the text estimate; real prompt usage for the
    # recorded 16x16 image must not exceed that (Ollama: 1051, Claude: 24).
    from app.main import IMAGE_TOKENS, _prompt_chars
    f = load_fixture(target, "image")
    held = (_prompt_chars(f["request"]["messages"]) + 3) // 4 + IMAGE_TOKENS
    assert usage_of(f)["prompt_tokens"] <= held
