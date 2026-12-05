"""Per-key max_tokens cap (milestone "also due"): a key may set `max_tokens`. A request
asking for more is lowered to the cap, not refused, and the reply says so in
X-TG-Max-Tokens-Capped (no silent changes, as with drop_params).
"""
import json

import pytest

from app.config import load_settings
from tests.conftest import KEY
from tests.test_streaming import GOOD, events, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]


async def post(client, **body):
    return await client.post("/v1/chat/completions", json={"messages": MSG, **body}, headers=AUTH)


async def test_a_request_above_the_cap_is_lowered_and_says_so(make_client):
    lines = []
    client, fake = await make_client({"a": 200}, key_max_tokens=500, log_sink=lines.append)
    r = await post(client, max_tokens=800)
    assert r.status_code == 200 and fake.bodies[0]["max_tokens"] == 500
    assert r.headers["x-tg-max-tokens-capped"] == "500"
    assert json.loads(lines[-1])["max_tokens_capped"] == 500


async def test_a_request_within_the_cap_is_untouched(make_client):
    lines = []
    client, fake = await make_client({"a": 200}, key_max_tokens=500, log_sink=lines.append)
    r = await post(client, max_tokens=500)
    assert fake.bodies[0]["max_tokens"] == 500 and "x-tg-max-tokens-capped" not in r.headers
    assert json.loads(lines[-1])["max_tokens_capped"] is None


async def test_no_max_tokens_gets_the_smaller_of_the_default_and_the_cap(make_client):
    client, fake = await make_client({"a": 200}, key_max_tokens=500)  # default_max_tokens 1024
    r = await post(client)
    assert fake.bodies[0]["max_tokens"] == 500 and "x-tg-max-tokens-capped" not in r.headers


async def test_max_completion_tokens_is_capped_too(make_client):
    client, fake = await make_client({"a": 200}, key_max_tokens=500)
    r = await post(client, max_completion_tokens=2000)
    assert fake.bodies[0]["max_completion_tokens"] == 500 and r.headers["x-tg-max-tokens-capped"] == "500"


async def test_a_stream_is_capped_and_its_headers_say_so(make_client):
    client, fake = await make_client({"a": sse(*GOOD)}, key_max_tokens=500)
    r = await post(client, max_tokens=800, stream=True)
    assert events(r)[-1] == "[DONE]" and fake.bodies[0]["max_tokens"] == 500
    assert r.headers["x-tg-max-tokens-capped"] == "500"


async def test_the_budget_holds_the_capped_amount(make_client):
    # 1 INR per token: 800 + 1 doesn't fit 600, the capped 500 + 1 does.
    client, _ = await make_client({"a": 200}, key_max_tokens=500, daily_inr=600)
    assert (await post(client, max_tokens=800)).status_code == 200


async def test_a_key_without_a_cap_is_unchanged(make_client):
    client, fake = await make_client({"a": 200})
    r = await post(client, max_tokens=5000)
    assert fake.bodies[0]["max_tokens"] == 5000 and "x-tg-max-tokens-capped" not in r.headers


def _load(monkeypatch, policy):
    monkeypatch.setenv("BACKENDS", '[{"name":"o","kind":"local","base_url":"http://o/v1","model":"m"}]')
    monkeypatch.setenv("GATEWAY_KEYS", json.dumps({"k": {"name": "demo", **policy}}))
    return load_settings()


def test_the_cap_is_read_from_config(monkeypatch):
    assert _load(monkeypatch, {"max_tokens": 700}).keys["k"].max_tokens == 700
    assert _load(monkeypatch, {}).keys["k"].max_tokens is None


@pytest.mark.parametrize("bad", [0, -1, 1.5, "800", True])
def test_a_cap_that_is_not_a_positive_integer_refuses_to_start(monkeypatch, bad):
    with pytest.raises(ValueError, match="max_tokens"):
        _load(monkeypatch, {"max_tokens": bad})
