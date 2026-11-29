import json

import httpx
import pytest

from app.requestlog import request_id
from tests.conftest import KEY
from tests.test_streaming import GOOD, delta, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
PROMPT = "a secret prompt"
BODY = {"messages": [{"role": "user", "content": PROMPT}], "model": "local"}


async def logged(make_client, behaviours, **kwargs):
    lines: list[str] = []
    client, fake = await make_client(behaviours, log_sink=lines.append, **kwargs)
    return client, lines


def only(lines):
    assert len(lines) == 1, lines
    return json.loads(lines[0])


async def test_success_is_logged_once_with_routing_and_tokens(make_client):
    client, lines = await logged(make_client, {"a": 500, "b": 200})
    r = await client.post("/v1/chat/completions", json=BODY, headers=AUTH)
    entry = only(lines)
    assert entry["event"] == "request" and entry["path"] == "/v1/chat/completions"
    assert (entry["status"], entry["key"], entry["model"], entry["stream"]) == (200, "demo", "local", False)
    assert (entry["backend"], entry["fell_back"]) == ("b", True)
    assert [a["outcome"] for a in entry["attempts"]] == ["http_500", "ok"]
    assert (entry["prompt_tokens"], entry["completion_tokens"]) == (3, 5)
    assert entry["latency_ms"] >= 0 and entry["error"] is None
    assert r.headers["x-request-id"] == entry["request_id"]


async def test_prompt_reply_and_key_are_never_logged(make_client):
    client, lines = await logged(make_client, {"a": 200})
    await client.post("/v1/chat/completions", json=BODY, headers=AUTH)
    await client.post("/v1/chat/completions", json={**BODY, "stream": True}, headers=AUTH)
    await client.post("/demo/chat", json={"prompt": PROMPT})
    assert len(lines) == 3
    for line in lines:
        assert PROMPT not in line and KEY not in line and "from a.test" not in line


@pytest.mark.parametrize(
    "headers, body, status, error",
    [
        ({}, BODY, 401, "unauthorized"),
        (AUTH, [1, 2], 400, "invalid_request"),
        (AUTH, {**BODY, "max_tokens": 5000}, 429, "budget_exhausted"),
    ],
    ids=["no-key", "bad-body", "budget"],
)
async def test_refusals_are_logged_with_error_type(make_client, headers, body, status, error):
    client, lines = await logged(make_client, {"a": 200}, daily_tokens=100)
    r = await client.post("/v1/chat/completions", json=body, headers=headers)
    entry = only(lines)
    assert (r.status_code, entry["status"], entry["error"]) == (status, status, error)
    assert entry["backend"] is None and entry["attempts"] == []


async def test_stream_is_logged_when_it_ends(make_client):
    client, lines = await logged(make_client, {"a": sse(*GOOD)})
    r = await client.post("/v1/chat/completions", json={**BODY, "stream": True}, headers=AUTH)
    entry = only(lines)
    assert (entry["stream"], entry["status"], entry["stream_outcome"]) == (True, 200, "completed")
    assert (entry["prompt_tokens"], entry["completion_tokens"], entry["usage_estimated"]) == (7, 2, False)
    assert 0 <= entry["ttft_ms"] <= entry["latency_ms"]
    assert r.headers["x-request-id"] == entry["request_id"]


async def test_failed_stream_is_logged_with_its_outcome(make_client):
    client, lines = await logged(make_client, {"a": sse(delta("partial"), httpx.ReadError("reset"))})
    await client.post("/v1/chat/completions", json={**BODY, "stream": True}, headers=AUTH)
    entry = only(lines)
    assert (entry["stream_outcome"], entry["usage_estimated"]) == ("upstream_error", True)


async def test_demo_requests_are_logged(make_client):
    client, lines = await logged(make_client, {"a": 200})
    r = await client.post("/demo/chat", json={"prompt": "hi"})
    entry = only(lines)
    assert (entry["path"], entry["key"], entry["status"], entry["backend"]) == ("/demo/chat", "demo", 200, "a")
    assert r.headers["x-request-id"] == entry["request_id"]


async def test_callers_request_id_is_reused(make_client):
    client, lines = await logged(make_client, {"a": 200})
    r = await client.post("/v1/chat/completions", json=BODY, headers={**AUTH, "X-Request-ID": "lattice-42.a_b"})
    assert only(lines)["request_id"] == r.headers["x-request-id"] == "lattice-42.a_b"


@pytest.mark.parametrize("incoming", [None, "", "has space", "x" * 65, "new\nline", "quote\"d"])
def test_unsafe_request_ids_are_replaced(incoming):
    rid = request_id(incoming)
    assert rid != incoming and len(rid) == 32 and rid.isalnum()
