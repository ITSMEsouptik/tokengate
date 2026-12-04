"""A backend that rejects the gateway's own provider key (401 or 403) is the gateway's
problem, not the caller's (LIMITS L-002, owner decision 2026-12-03).

Recorded: Claude answers 401 `authentication_error` "Invalid Anthropic API Key"
(tests/fixtures/claude-*/bad_key.json). Before this fix the caller got that 401, as if
*their* key were wrong, and no other backend was tried.
"""
import json

import httpx
import pytest

from tests.conftest import KEY, recorded
from tests.test_streaming import GOOD, events, sse, text_of

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]


async def post(client, **body):
    return await client.post("/v1/chat/completions", json={"messages": MSG, **body}, headers=AUTH)


@pytest.mark.parametrize("status", [401, 403])
async def test_falls_back_and_says_why(make_client, status):
    lines = []
    client, fake = await make_client({"a": status, "b": 200}, log_sink=lines.append)
    r = await post(client)
    assert r.status_code == 200 and fake.calls == ["a.test", "b.test"]
    assert r.headers["x-tg-fallback-reason"] == "auth_rejected"
    assert json.loads(lines[-1])["attempts"][0]["outcome"] == "auth_rejected"


@pytest.mark.parametrize("status", [401, 403])
async def test_streamed_request_falls_back_too(make_client, status):
    client, fake = await make_client({"a": status, "b": sse(*GOOD)})
    r = await post(client, stream=True)
    assert fake.calls == ["a.test", "b.test"]
    assert text_of(r) == "Hello" and events(r)[-1] == "[DONE]"


@pytest.mark.parametrize("stream", [False, True])
async def test_no_backend_left_is_502_gateway_misconfigured_never_401(make_client, stream):
    client, _ = await make_client({"a": recorded("claude-sonnet", "bad_key")})
    r = await post(client, stream=stream)
    assert r.status_code == 502
    error = r.json()["error"]
    assert error["type"] == "gateway_misconfigured"
    assert "'a'" in error["message"] and "not your API key" in error["message"]


async def test_upstream_error_text_is_not_passed_to_the_caller(make_client):
    # Provider auth errors can describe the gateway's account; the caller needs none of it.
    client, _ = await make_client({"a": recorded("claude-haiku", "bad_key")})
    r = await post(client)
    assert "Invalid Anthropic API Key" not in r.text


async def test_counts_toward_the_breaker(make_client):
    # A wrong key never fixes itself: after breaker_failures in a row, stop calling it.
    client, fake = await make_client({"a": 401, "b": 200}, options={"a": {"breaker_failures": 2}})
    for _ in range(3):
        assert (await post(client)).status_code == 200
    assert fake.calls == ["a.test", "b.test", "a.test", "b.test", "b.test"]


async def test_other_client_errors_still_do_not_fall_back(make_client):
    client, fake = await make_client({"a": lambda req: httpx.Response(400, json={"error": {"message": "bad"}}),
                                      "b": 200})
    r = await post(client)
    assert r.status_code == 400 and fake.calls == ["a.test"]


@pytest.mark.parametrize("stream", [False, True])
async def test_a_rejected_key_is_not_hidden_by_a_later_failure(make_client, stream):
    # Claude refuses our key, then Ollama is down: the operator must fix the key, so the
    # final error must still say so, and name the other failure too.
    client, fake = await make_client({"a": recorded("claude-sonnet", "bad_key"), "b": httpx.ConnectError("down")})
    r = await post(client, stream=stream)
    assert r.status_code == 502 and fake.calls == ["a.test", "b.test"]
    error = r.json()["error"]
    assert error["type"] == "gateway_misconfigured"
    assert "'a'" in error["message"] and "'b' (connect_error)" in error["message"]


async def test_every_refused_key_is_named_and_the_cause_is_not_repeated(make_client):
    # LIMITS L-085: with two refused keys the second one used to vanish from the message.
    bad = recorded("claude-sonnet", "bad_key")
    client, _ = await make_client({"a": bad, "b": bad})
    message = (await post(client)).json()["error"]["message"]
    assert "backend 'a'" in message and "'b' (auth_rejected)" in message
    assert "'a' (auth_rejected)" not in message
