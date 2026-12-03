"""A reply that finishes without an answer is a failure (LIMITS L-073, owner decision
2026-12-03): fall back if we still can, never count it toward the circuit breaker.

Real cases (tests/fixtures): Ollama qwen3-vl spent all 800 tokens reasoning and returned
`content: ""`; Claude Opus with max_tokens 5 finished on `length` with no content at all.
An empty reply often comes from the caller's own small max_tokens, so it says nothing about
the backend's health: one caller must not be able to open the breaker for everyone.
"""
import json

import httpx
import pytest

from tests.conftest import KEY, load_fixture, recorded
from tests.test_streaming import GOOD, ROLE, USAGE, delta, events, sse, text_of

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]


async def post(client, **body):
    return await client.post("/v1/chat/completions", json={"messages": MSG, **body}, headers=AUTH)


def empty_body(content="", finish="length", **message):
    return {"choices": [{"message": {"role": "assistant", "content": content, **message},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 5}}


# ---- Not streamed ---------------------------------------------------------------------

async def test_ollama_empty_answer_falls_back(make_client):
    lines = []
    client, fake = await make_client({"a": recorded("ollama", "plain"), "b": 200}, log_sink=lines.append)
    r = await post(client)
    assert r.status_code == 200 and fake.calls == ["a.test", "b.test"]
    assert r.headers["x-tg-fallback-reason"] == "empty_reply"
    assert json.loads(lines[-1])["attempts"][0]["outcome"] == "empty_reply"


async def test_empty_answer_from_the_last_backend_is_a_502_that_says_why(make_client):
    client, _ = await make_client({"a": recorded("ollama", "plain")})
    r = await post(client)
    assert r.status_code == 502
    error = r.json()["error"]
    assert error["type"] == "empty_reply" and "length" in error["message"]


@pytest.mark.parametrize("body", [
    empty_body(content=None),
    empty_body(content="  \n "),
    {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 0}},
    {"usage": {"prompt_tokens": 3, "completion_tokens": 0}},
], ids=["null", "whitespace", "no-choices", "choices-missing"])
async def test_these_count_as_empty(make_client, body):
    client, fake = await make_client({"a": lambda req: httpx.Response(200, json=body), "b": 200})
    r = await post(client)
    assert r.status_code == 200 and fake.calls == ["a.test", "b.test"]


@pytest.mark.parametrize("target", ["claude-haiku", "claude-sonnet", "claude-opus", "ollama"])
async def test_a_tool_call_with_no_text_is_an_answer(make_client, target):
    # Real tool-call replies have content "" (Claude) or null: the tool call is the answer.
    client, fake = await make_client({"a": recorded(target, "tool_call"), "b": 200})
    r = await post(client)
    assert r.status_code == 200 and fake.calls == ["a.test"]


async def test_a_refusal_is_an_answer(make_client):
    body = empty_body(content=None, finish="stop", refusal="I can't help with that.")
    client, fake = await make_client({"a": lambda req: httpx.Response(200, json=body), "b": 200})
    assert (await post(client)).status_code == 200 and fake.calls == ["a.test"]


async def test_empty_replies_never_open_the_breaker(make_client):
    # breaker_failures 1: a single counted failure would open it and skip "a" next time.
    client, fake = await make_client({"a": lambda req: httpx.Response(200, json=empty_body()), "b": 200},
                                     options={"a": {"breaker_failures": 1}})
    for _ in range(3):
        await post(client)
    assert fake.calls == ["a.test", "b.test"] * 3


# ---- Streamed, before any token: fall back --------------------------------------------

async def test_opus_stream_with_no_token_falls_back(make_client):
    client, fake = await make_client({"a": recorded("claude-opus", "tiny_stream"), "b": sse(*GOOD)})
    r = await post(client, stream=True, max_tokens=5)
    assert fake.calls == ["a.test", "b.test"]
    assert text_of(r) == "Hello" and events(r)[-1] == "[DONE]"
    assert r.headers["x-tg-fallback-reason"] == "empty_reply"


async def test_opus_stream_with_no_token_and_no_backend_left_is_a_502(make_client):
    client, _ = await make_client({"a": recorded("claude-opus", "tiny_stream")})
    r = await post(client, stream=True, max_tokens=5)
    assert r.status_code == 502 and r.json()["error"]["type"] == "empty_reply"


async def test_empty_streams_never_open_the_breaker(make_client):
    client, fake = await make_client({"a": sse(ROLE, delta(finish="length"), USAGE, "[DONE]"), "b": sse(*GOOD)},
                                     options={"a": {"breaker_failures": 1}})
    for _ in range(3):
        await post(client, stream=True)
    assert fake.calls == ["a.test", "b.test"] * 3


# ---- Streamed, reasoning already sent: too late to fall back, report it ----------------

@pytest.mark.parametrize("scenario", ["tiny_stream", "stream"])
async def test_reasoning_but_no_answer_ends_with_an_error_event(make_client, scenario):
    # Ollama's reasoning deltas count as the first token, so the client already has part of
    # this reply: switching backends now would splice two replies. Say so inside the stream.
    lines = []
    client, fake = await make_client({"a": recorded("ollama", scenario), "b": sse(*GOOD)},
                                     log_sink=lines.append)
    r = await post(client, stream=True)
    assert fake.calls == ["a.test"]
    last = events(r)[-1]
    assert last != "[DONE]" and json.loads(last)["error"]["type"] == "empty_reply"
    line = json.loads(lines[-1])
    assert line["stream_outcome"] == "empty_reply"
    # Still charged what the backend reported: the tokens were spent.
    usage = next(json.loads(e)["usage"] for e in load_fixture("ollama", scenario)["events"]
                 if e != "[DONE]" and json.loads(e).get("usage"))
    assert line["completion_tokens"] == usage["completion_tokens"] and line["usage_estimated"] is False


async def test_a_streamed_answer_is_still_completed(make_client):
    client, _ = await make_client({"a": sse(ROLE, delta(reasoning="hmm"), delta("ok", finish="stop"), USAGE, "[DONE]")})
    r = await post(client, stream=True)
    assert events(r)[-1] == "[DONE]"



async def test_a_legacy_function_call_is_an_answer(make_client):
    # LIMITS L-084: the old OpenAI shape, content null plus function_call.
    body = empty_body(content=None, finish="function_call", function_call={"name": "f", "arguments": "{}"})
    client, fake = await make_client({"a": lambda req: httpx.Response(200, json=body), "b": 200})
    assert (await post(client)).status_code == 200 and fake.calls == ["a.test"]


async def test_any_choice_with_an_answer_counts(make_client):
    # LIMITS L-084: with n > 1, an empty first choice doesn't make the reply empty.
    body = {"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "length"},
                        {"message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 5}}
    client, fake = await make_client({"a": lambda req: httpx.Response(200, json=body), "b": 200})
    assert (await post(client)).status_code == 200 and fake.calls == ["a.test"]
