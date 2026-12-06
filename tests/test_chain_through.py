"""Chain-through (LIMITS L-074): a backend marked `"tokengate": true` is another TokenGate.

The PC gateway's only hosted backend is the cloud gateway, which holds the provider keys
and the one hosted budget. For such a backend the gateway forwards the caller's
X-TG-Tag, traceparent and X-Request-ID (so the cloud call log can be joined with the
PC's), and reads its `429 budget_exhausted` as a budget refusal: relayed to the caller
as is, and not a breaker failure. Other backends never see those headers.
"""
import json

import httpx
import pytest

from app.config import load_settings
from tests.conftest import KEY
from tests.test_streaming import GOOD, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]
TP = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
CONTEXT = {"X-TG-Tag": "brain.s0", "traceparent": TP, "X-Request-ID": "req-42"}
CLOUD = {"tokengate": True}
REFUSAL = {"error": {"type": "budget_exhausted", "message": "Daily budget too low: INR 0.0100 left, ..."}}


async def post(client, headers=None, **body):
    return await client.post("/v1/chat/completions", json={"messages": MSG, **body},
                             headers={**AUTH, **(headers or {})})


def recorder(seen, response):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({k.lower(): v for k, v in request.headers.items()})
        return response() if callable(response) else response
    return handler


def ok():
    return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}],
                                     "usage": {"prompt_tokens": 1, "completion_tokens": 1}})


@pytest.mark.parametrize("stream", [False, True])
async def test_the_caller_context_is_forwarded_to_a_tokengate_backend(make_client, stream):
    seen = []
    reply = (lambda: sse(*GOOD)(None)) if stream else ok
    client, _ = await make_client({"cloud": recorder(seen, reply)}, options={"cloud": CLOUD})
    r = await post(client, headers=CONTEXT, stream=stream)
    assert r.status_code == 200
    assert seen[0]["x-tg-tag"] == "brain.s0" and seen[0]["traceparent"] == TP and seen[0]["x-request-id"] == "req-42"


async def test_other_backends_never_get_the_context(make_client):
    seen = []
    client, _ = await make_client({"claude": recorder(seen, ok)})
    assert (await post(client, headers=CONTEXT)).status_code == 200
    assert not {"x-tg-tag", "traceparent", "x-request-id"} & set(seen[0])


async def test_without_a_tag_or_trace_only_the_request_id_is_forwarded(make_client):
    seen = []
    client, _ = await make_client({"cloud": recorder(seen, ok)}, options={"cloud": CLOUD})
    r = await post(client)
    assert r.status_code == 200
    assert "x-tg-tag" not in seen[0] and "traceparent" not in seen[0]
    assert seen[0]["x-request-id"] == r.headers["x-request-id"]


@pytest.mark.parametrize("stream", [False, True])
async def test_the_cloud_budget_refusal_reaches_the_caller(make_client, stream):
    lines = []
    client, _ = await make_client({"cloud": httpx.Response(429, json=REFUSAL)}, options={"cloud": CLOUD},
                                  log_sink=lines.append)
    r = await post(client, stream=stream)
    assert r.status_code == 429 and r.json() == REFUSAL
    assert json.loads(lines[-1])["attempts"][0]["outcome"] == "budget_exhausted"


async def test_budget_refusals_do_not_open_the_breaker(make_client):
    client, fake = await make_client({"cloud": httpx.Response(429, json=REFUSAL)},
                                     options={"cloud": {**CLOUD, "breaker_failures": 2}})
    for _ in range(5):
        assert (await post(client)).status_code == 429
    assert fake.calls == ["cloud.test"] * 5  # never skipped as broken


async def test_another_429_from_a_tokengate_backend_is_still_a_failure(make_client):
    # A rate limit (or anything that isn't a budget refusal) is not relayed as a budget answer.
    lines = []
    limited = httpx.Response(429, json={"error": {"type": "rate_limited", "message": "slow down"}})
    client, _ = await make_client({"cloud": limited}, options={"cloud": CLOUD}, log_sink=lines.append)
    r = await post(client)
    assert r.status_code == 429 and r.json()["error"]["type"] == "upstream_unavailable"
    assert json.loads(lines[-1])["attempts"][0]["outcome"] == "http_429"


async def test_a_budget_shaped_429_from_a_normal_backend_is_not_trusted(make_client):
    # Only a backend marked as a TokenGate speaks for a budget.
    lines = []
    client, _ = await make_client({"claude": httpx.Response(429, json=REFUSAL)}, log_sink=lines.append)
    r = await post(client)
    assert r.json()["error"]["type"] == "upstream_unavailable"
    assert json.loads(lines[-1])["attempts"][0]["outcome"] == "http_429"


def _load(monkeypatch, extra):
    b = {"name": "c", "kind": "hosted", "base_url": "http://c/v1", "model": "m",
         "price_in_inr_per_mtok": 0, "price_out_inr_per_mtok": 0, **extra}
    monkeypatch.setenv("BACKENDS", json.dumps([b]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    return load_settings()


def test_the_flag_is_read_from_config(monkeypatch):
    assert _load(monkeypatch, {"tokengate": True}).backends[0].tokengate is True
    assert _load(monkeypatch, {}).backends[0].tokengate is False


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_the_flag_must_be_a_boolean(monkeypatch, bad):
    with pytest.raises(ValueError, match="tokengate"):
        _load(monkeypatch, {"tokengate": bad})


def _backends_json(price_in, price_out):
    return json.dumps([{"name": "cloud", "kind": "hosted", "base_url": "http://cloud.test/v1", "model": "hosted",
                        "tokengate": True, "price_in_inr_per_mtok": price_in, "price_out_inr_per_mtok": price_out}])


@pytest.mark.parametrize("price_in, price_out", [(1, 0), (0, 1), (9.6, 48)])
def test_a_tokengate_backend_must_be_priced_zero(monkeypatch, price_in, price_out):
    # The upstream gateway charges. A price here would charge the same call to this gateway's
    # budget too, halving the effective cap (LIMITS L-112).
    monkeypatch.setenv("BACKENDS", _backends_json(price_in, price_out))
    monkeypatch.setenv("GATEWAY_KEYS", json.dumps({"k": {"name": "n", "rpm": 1, "daily_inr": 1}}))
    with pytest.raises(ValueError, match="cloud.*priced 0"):
        load_settings()


def test_a_tokengate_backend_priced_zero_loads(monkeypatch):
    monkeypatch.setenv("BACKENDS", _backends_json(0, 0))
    monkeypatch.setenv("GATEWAY_KEYS", json.dumps({"k": {"name": "n", "rpm": 1, "daily_inr": 1}}))
    assert load_settings().backends[0].tokengate is True
