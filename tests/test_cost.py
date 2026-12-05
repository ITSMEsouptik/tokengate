"""Cost in INR (milestone C5, build step 4): a price table per backend, the daily budget
in INR, local calls free, and the cost of each call in a header, the log and a metric.

Prices are INR per million tokens, set per backend in config. The test helper gives every
backend 1,000,000 INR per million tokens (1 INR per token) unless a test says otherwise.
"""
import asyncio
import json

import pytest
from prometheus_client import REGISTRY

from app.config import load_settings
from tests.conftest import KEY, recorded
from tests.test_streaming import GOOD, events, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]
# A hosted backend priced like a mid-size model: 250 INR in, 1250 INR out per million tokens.
PRICED = {"price_in_inr_per_mtok": 250.0, "price_out_inr_per_mtok": 1250.0}
FREE = {"price_in_inr_per_mtok": 0.0, "price_out_inr_per_mtok": 0.0}


async def post(client, **body):
    return await client.post("/v1/chat/completions", json={"messages": MSG, **body}, headers=AUTH)


def cost_metric(backend):
    return REGISTRY.get_sample_value("tokengate_cost_inr_total", {"key": "demo", "backend": backend}) or 0.0


async def test_cost_is_charged_from_real_usage_and_shown(make_client):
    # Recorded Claude Haiku reply: 23 prompt and 72 completion tokens.
    lines = []
    before = cost_metric("a")
    client, _ = await make_client({"a": recorded("claude-haiku", "plain")}, options={"a": PRICED},
                                  log_sink=lines.append, daily_inr=10)
    r = await post(client)
    expected = (23 * 250 + 72 * 1250) / 1_000_000  # 0.09575
    assert r.status_code == 200
    assert float(r.headers["x-tg-cost-inr"]) == pytest.approx(expected)
    assert json.loads(lines[-1])["cost_inr"] == pytest.approx(expected)
    assert cost_metric("a") - before == pytest.approx(expected)


async def test_a_local_call_costs_nothing_and_never_touches_the_budget(make_client):
    client, _ = await make_client({"a": 200}, kinds={"a": "local"}, options={"a": FREE}, daily_inr=0.5)
    for _ in range(3):
        r = await post(client, max_tokens=1000)
        assert r.status_code == 200 and r.headers["x-tg-cost-inr"] == "0.000000"


async def test_the_budget_counts_inr_not_tokens(make_client):
    # Worst case: 1 prompt token (2 chars) + 100 completion tokens at 1 INR each = 101 INR.
    client, _ = await make_client({"a": 200}, daily_inr=100)
    r = await post(client, max_tokens=100)
    assert r.status_code == 429
    error = r.json()["error"]
    assert error["type"] == "budget_exhausted" and "INR" in error["message"]


async def test_after_the_cap_no_hosted_call_is_made(make_client):
    # Gate check "budget burst": 0 hosted calls after the cap, correct 429.
    client, fake = await make_client({"a": 200}, daily_inr=20)  # ok_body: 3 + 5 = 8 INR per call
    statuses = [(await post(client, max_tokens=5)).status_code for _ in range(5)]
    assert statuses == [200, 200, 429, 429, 429] and len(fake.calls) == 2


async def test_local_first_still_answers_when_hosted_is_over_budget(make_client):
    # Local calls don't count against the hosted budget: an exhausted budget only takes
    # the hosted backends out of the chain.
    lines = []
    client, fake = await make_client({"local": 200, "claude": 200}, kinds={"local": "local"},
                                     options={"local": FREE}, daily_inr=1, log_sink=lines.append)
    r = await post(client, max_tokens=50)
    assert r.status_code == 200 and fake.calls == ["local.test"]
    assert json.loads(lines[-1])["budget_skipped"] == ["claude"]


async def test_local_failure_with_hosted_over_budget_is_a_429_that_says_so(make_client):
    client, fake = await make_client({"local": 500, "claude": 200}, kinds={"local": "local"},
                                     options={"local": FREE}, daily_inr=1)
    r = await post(client, max_tokens=50)
    assert r.status_code == 429 and fake.calls == ["local.test"]
    error = r.json()["error"]
    assert error["type"] == "budget_exhausted" and "claude" in error["message"]


async def test_streamed_local_failure_with_hosted_over_budget_is_a_429_that_says_so(make_client):
    # The streamed path has its own copy of this branch; without it the caller would get a
    # 502 and never learn a hosted fallback was held back for the budget.
    client, fake = await make_client({"local": 500, "claude": 200}, kinds={"local": "local"},
                                     options={"local": FREE}, daily_inr=1)
    r = await post(client, max_tokens=50, stream=True)
    assert r.status_code == 429 and fake.calls == ["local.test"]
    error = r.json()["error"]
    assert error["type"] == "budget_exhausted" and "claude" in error["message"]


async def test_after_a_fallback_the_answering_backends_price_is_charged(make_client):
    # Two hosted backends with different prices: a 503 from the cheap one, the dear one
    # answers (ok_body: 3 prompt, 5 completion tokens). Charging the first backend's
    # price would undercount by about 30 times here.
    cheap = {"price_in_inr_per_mtok": 10.0, "price_out_inr_per_mtok": 40.0}
    lines = []
    client, fake = await make_client({"cheap": 503, "dear": 200}, options={"cheap": cheap, "dear": PRICED},
                                     log_sink=lines.append, daily_inr=10)
    r = await post(client, max_tokens=50)
    expected = (3 * 250 + 5 * 1250) / 1_000_000  # 0.007
    assert r.status_code == 200 and fake.calls == ["cheap.test", "dear.test"]
    assert float(r.headers["x-tg-cost-inr"]) == pytest.approx(expected)
    assert json.loads(lines[-1])["cost_inr"] == pytest.approx(expected)


async def test_after_a_streamed_fallback_the_answering_backends_price_is_charged(make_client):
    cheap = {"price_in_inr_per_mtok": 10.0, "price_out_inr_per_mtok": 40.0}
    lines = []
    client, _ = await make_client({"cheap": 503, "dear": sse(*GOOD)}, options={"cheap": cheap, "dear": PRICED},
                                  log_sink=lines.append, daily_inr=10)
    r = await post(client, max_tokens=50, stream=True)
    assert events(r)[-1] == "[DONE]"
    expected = (7 * 250 + 2 * 1250) / 1_000_000  # GOOD's usage: 7 prompt, 2 completion
    assert json.loads(lines[-1])["cost_inr"] == pytest.approx(expected)


@pytest.mark.parametrize("stream", [False, True])
async def test_a_free_local_call_works_with_exactly_nothing_left(make_client, stream):
    # A local call costs INR 0 and 0 <= 0 left: an empty budget must not block free work.
    client, fake = await make_client({"local": sse(*GOOD) if stream else 200, "claude": 200},
                                     kinds={"local": "local"}, options={"local": FREE}, daily_inr=0)
    r = await post(client, max_tokens=50, stream=stream)
    assert r.status_code == 200 and fake.calls == ["local.test"]


async def test_a_refusal_with_no_affordable_backend_says_what_the_request_needs(make_client):
    # Nothing fits: the message quotes the cheapest worst case, so the caller can see
    # how far off the request is (here 50 output tokens at 1 INR each, plus the prompt).
    client, _ = await make_client({"a": 200}, daily_inr=1)
    r = await post(client, max_tokens=50)
    assert r.status_code == 429
    assert "may cost up to INR 51.0000" in r.json()["error"]["message"]


async def test_the_hold_is_the_most_expensive_affordable_backend(make_client):
    # Two hosted backends; any of them may answer, so the hold must cover the dearest.
    # a's worst case is 5 INR (0.1 per output token), b's is 51 (1 per token): the first
    # request holds 51 of 60, so a second one running alongside it can only afford a.
    cheap = {"price_in_inr_per_mtok": 0.0, "price_out_inr_per_mtok": 100_000.0}
    lines = []
    client, _ = await make_client({"a": 200, "b": 200}, delay_s=0.05, options={"a": cheap},
                                  daily_inr=60, log_sink=lines.append)
    first, second = await asyncio.gather(post(client, max_tokens=50), post(client, max_tokens=50))
    assert first.status_code == second.status_code == 200
    skipped = sorted(str(json.loads(line)["budget_skipped"]) for line in lines)
    assert skipped == ["None", "['b']"]


async def test_streamed_cost_goes_to_the_log_and_budget(make_client):
    # Headers leave before the usage arrives, so a stream has no cost header.
    lines = []
    client, _ = await make_client({"a": sse(*GOOD)}, options={"a": PRICED}, log_sink=lines.append, daily_inr=10)
    r = await post(client, stream=True)
    assert events(r)[-1] == "[DONE]" and "x-tg-cost-inr" not in r.headers
    expected = (7 * 250 + 2 * 1250) / 1_000_000  # GOOD's usage: 7 prompt, 2 completion
    assert json.loads(lines[-1])["cost_inr"] == pytest.approx(expected)


async def test_no_cost_header_on_failure(make_client):
    client, _ = await make_client({"a": 500})
    r = await post(client)
    assert r.status_code == 502 and "x-tg-cost-inr" not in r.headers


def _load(monkeypatch, backend: dict | None = None, policy: dict | None = None):
    b = {"name": "c", "kind": "hosted", "base_url": "http://c/v1", "model": "m", **PRICED, **(backend or {})}
    monkeypatch.setenv("BACKENDS", json.dumps([b]))
    monkeypatch.setenv("GATEWAY_KEYS", json.dumps({"k": {"name": "demo", "daily_inr": 50, **(policy or {})}}))
    return load_settings()


def test_prices_and_inr_budget_are_parsed(monkeypatch):
    s = _load(monkeypatch)
    (c,) = s.backends
    assert (c.price_in_inr_per_mtok, c.price_out_inr_per_mtok) == (250.0, 1250.0)
    assert s.keys["k"].daily_inr == 50.0


def test_a_local_backend_defaults_to_free(monkeypatch):
    local = {"name": "o", "kind": "local", "base_url": "http://o/v1", "model": "m"}
    monkeypatch.setenv("BACKENDS", json.dumps([local]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo","daily_inr":5}}')
    (o,) = load_settings().backends
    assert (o.price_in_inr_per_mtok, o.price_out_inr_per_mtok) == (0.0, 0.0)


@pytest.mark.parametrize("backend", [
    {"price_in_inr_per_mtok": None}, {"price_out_inr_per_mtok": None}, {"price_in_inr_per_mtok": -1},
    # json.loads accepts NaN and Infinity. A NaN price makes every cost NaN, and
    # `NaN <= left` is False, so the backend would be skipped on every request, silently.
    {"price_in_inr_per_mtok": float("nan")}, {"price_out_inr_per_mtok": float("inf")},
], ids=["no-input-price", "no-output-price", "negative", "nan", "infinite"])
def test_a_hosted_backend_without_valid_prices_refuses_to_start(monkeypatch, backend):
    # A hosted backend with no price would spend money the budget can't see.
    b = {"name": "c", "kind": "hosted", "base_url": "http://c/v1", "model": "m",
         **{k: v for k, v in {**PRICED, **backend}.items() if v is not None}}
    monkeypatch.setenv("BACKENDS", json.dumps([b]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo","daily_inr":5}}')
    with pytest.raises(ValueError, match="price"):
        load_settings()


def test_old_daily_tokens_setting_refuses_to_start(monkeypatch):
    # The budget unit changed; silently ignoring the old field would leave keys on a default.
    with pytest.raises(ValueError, match="daily_inr"):
        _load(monkeypatch, policy={"daily_tokens": 20000})


@pytest.mark.parametrize("daily_inr", [-5, float("nan"), float("inf")], ids=["negative", "nan", "infinite"])
def test_a_budget_that_is_not_a_finite_non_negative_number_refuses_to_start(monkeypatch, daily_inr):
    # -5 silently behaved like 0; NaN made every check fail; Infinity is no cap at all.
    with pytest.raises(ValueError, match="daily_inr"):
        _load(monkeypatch, policy={"daily_inr": daily_inr})
