"""Per-backend `drop_params`: fields a backend refuses are removed from the request sent to
that backend only, and the caller is told which (LIMITS L-070, owner decision 2026-12-03).

Real reason: Claude 5.5 models answer 400 "`temperature` is deprecated for this model"
(tests/fixtures/claude-*/temperature.json), and a 400 never falls back.
"""
import json

import pytest

from app.config import load_settings
from tests.conftest import KEY, NO_PRICE, load_fixture, recorded
from tests.test_streaming import GOOD, events, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]
CLAUDE = ["claude-haiku", "claude-sonnet", "claude-opus"]
DROP = {"drop_params": ("temperature", "top_p")}


async def post(client, **body):
    return await client.post("/v1/chat/completions", json={"messages": MSG, **body}, headers=AUTH)


@pytest.mark.parametrize("target", CLAUDE)
async def test_claude_gets_no_temperature_and_the_caller_is_told(make_client, target):
    lines = []
    client, fake = await make_client({"a": recorded(target, "plain")}, options={"a": DROP},
                                     log_sink=lines.append)
    r = await post(client, temperature=0.2, max_tokens=50)
    assert r.status_code == 200
    assert "temperature" not in fake.bodies[0] and fake.bodies[0]["max_tokens"] == 50
    assert r.headers["x-tg-dropped-params"] == "temperature"
    assert json.loads(lines[-1])["dropped_params"] == ["temperature"]


def test_recorded_fact_claude_refuses_temperature():
    # Why drop_params exists: without it, this 400 reaches the caller (and never falls back).
    for target in CLAUDE:
        f = load_fixture(target, "temperature")
        assert f["status"] == 400 and "temperature" in f["body"]["error"]["message"]


async def test_streamed_request_drops_too(make_client):
    client, fake = await make_client({"a": sse(*GOOD)}, options={"a": DROP})
    r = await post(client, stream=True, temperature=0.2, top_p=0.9)
    assert events(r)[-1] == "[DONE]"
    assert "temperature" not in fake.bodies[0] and "top_p" not in fake.bodies[0]
    assert r.headers["x-tg-dropped-params"] == "temperature, top_p"


async def test_only_the_configured_backend_loses_the_field(make_client):
    # Local first, Claude second: Ollama still gets temperature; after a fallback, Claude doesn't.
    client, fake = await make_client({"a": 500, "b": 200}, options={"b": DROP})
    r = await post(client, temperature=0.2)
    assert r.status_code == 200 and fake.calls == ["a.test", "b.test"]
    assert fake.bodies[0]["temperature"] == 0.2 and "temperature" not in fake.bodies[1]
    assert r.headers["x-tg-dropped-params"] == "temperature"


async def test_no_header_when_the_backend_that_answered_dropped_nothing(make_client):
    lines = []
    client, fake = await make_client({"a": 200, "b": 200}, options={"b": DROP}, log_sink=lines.append)
    r = await post(client, temperature=0.2)
    assert fake.calls == ["a.test"] and fake.bodies[0]["temperature"] == 0.2
    assert "x-tg-dropped-params" not in r.headers
    assert json.loads(lines[-1])["dropped_params"] is None


async def test_no_header_when_the_request_had_no_such_field(make_client):
    client, _ = await make_client({"a": 200}, options={"a": DROP})
    r = await post(client)
    assert "x-tg-dropped-params" not in r.headers


async def test_no_header_on_failure(make_client):
    client, _ = await make_client({"a": 500}, options={"a": DROP})
    r = await post(client, temperature=0.2)
    assert r.status_code == 502 and "x-tg-dropped-params" not in r.headers


def _load(monkeypatch, **extra):
    backend = {"name": "c", "kind": "hosted", "base_url": "http://c/v1", "model": "m", **NO_PRICE, **extra}
    monkeypatch.setenv("BACKENDS", json.dumps([backend]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    return load_settings().backends[0]


def test_drop_params_is_parsed_and_defaults_to_none(monkeypatch):
    assert _load(monkeypatch, drop_params=["temperature", "top_p"]).drop_params == ("temperature", "top_p")
    assert _load(monkeypatch).drop_params == ()


@pytest.mark.parametrize("value", ["temperature", [1], ["model"], ["messages"], ["stream"]])
def test_bad_drop_params_refuse_to_start(monkeypatch, value):
    # The gateway needs model, messages and stream itself; dropping them would break every call.
    with pytest.raises(ValueError, match="drop_params"):
        _load(monkeypatch, drop_params=value)


async def test_extra_body_still_applies_next_to_drop_params(make_client):
    # The operator's extra_body still reaches the backend and wins over the caller's value.
    # Whether the drop runs before or after the merge can't be observed any more: a field in
    # both lists refuses to start (next test), which is what settled LIMITS L-080.
    client, fake = await make_client({"a": 200}, options={"a": {**DROP, "extra_body": {"seed": 7}}})
    await post(client, temperature=0.2, seed=1)
    assert "temperature" not in fake.bodies[0] and fake.bodies[0]["seed"] == 7


def test_a_field_in_both_extra_body_and_drop_params_refuses_to_start(monkeypatch):
    # The backend would receive it while the header says it was dropped (LIMITS L-079).
    with pytest.raises(ValueError, match="drop_params.*extra_body|extra_body.*drop_params"):
        _load(monkeypatch, drop_params=["temperature"], extra_body={"temperature": 1.0})
