"""One monthly INR ceiling on hosted spend, shared by every key (MONTHLY_INR).

A hosted call holds its worst case against both its key's daily budget and the shared
monthly total, or neither. The month is the UTC calendar month and starts at 0. Local
backends never count against it, whatever their price.
"""
import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime

import httpx
import pytest
from httpx import ASGITransport

from app.config import KeyPolicy, load_settings
from app.limits import DailyBudget, MonthlyBudget, Reservation, reserve_hosted
from app.main import create_app
from tests.conftest import KEY, FakeBackends, make_settings
from tests.test_budget_restore import Clock
from tests.test_streaming import GOOD, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]
# "hi" is 1 prompt token and max_tokens is 5: each call holds INR 6 (test prices are 1 INR
# per token) and, from ok_body's usage (3 + 5 tokens), costs INR 8.
BODY = {"messages": MSG, "max_tokens": 5}
HOSTED = {"X-TG-Route": "hosted"}
# Twice the test price: a worst case of INR 12 for the same request.
EXPENSIVE = {"price_in_inr_per_mtok": 2_000_000.0, "price_out_inr_per_mtok": 2_000_000.0}


def budgets(limit=10.0):
    day, month = ["2026-12-31"], [(2026, 12)]
    return DailyBudget(today=lambda: day[0]), MonthlyBudget(limit, month=lambda: month[0]), day, month


# ---- unit: the combined reservation ---------------------------------------------------

def test_a_monthly_refusal_takes_no_daily_hold():
    daily, monthly, _, _ = budgets(10)
    assert isinstance(reserve_hosted(daily, monthly, "k", 6, 100), Reservation)
    assert reserve_hosted(daily, monthly, "k", 6, 100) == "monthly"
    assert daily.used("k") == 6 and monthly.used() == 6


def test_a_daily_refusal_takes_no_monthly_hold():
    daily, monthly, _, _ = budgets(100)
    assert isinstance(reserve_hosted(daily, monthly, "k", 6, 10), Reservation)
    assert reserve_hosted(daily, monthly, "k", 6, 10) == "daily"
    assert monthly.used() == 6 and daily.used("k") == 6


def test_the_ceiling_is_shared_by_every_key():
    daily, monthly, _, _ = budgets(10)
    assert isinstance(reserve_hosted(daily, monthly, "one", 6, 100), Reservation)
    assert reserve_hosted(daily, monthly, "two", 6, 100) == "monthly"
    assert daily.used("two") == 0


def test_settle_and_release_apply_to_both_budgets_once():
    daily, monthly, _, _ = budgets(20)
    r = reserve_hosted(daily, monthly, "k", 6, 100)
    r.settle(8)
    r.settle(8)
    r.release()
    assert daily.used("k") == 8 and monthly.used() == 8
    r2 = reserve_hosted(daily, monthly, "k", 5, 100)
    r2.release()
    r2.release()
    assert daily.used("k") == 8 and monthly.used() == 8


def test_a_local_answer_settles_nothing_against_the_month():
    daily, monthly, _, _ = budgets(20)
    r = reserve_hosted(daily, monthly, "k", 6, 100)
    r.settle(8, 0.0)  # a priced local backend answered
    assert daily.used("k") == 8 and monthly.used() == 0


def test_a_local_only_hold_passes_an_exhausted_ceiling():
    daily, monthly, _, _ = budgets(10)
    monthly.add(10)
    r = reserve_hosted(daily, monthly, "k", 6, 100, month_amount=0.0)
    assert isinstance(r, Reservation) and monthly.used() == 10


def test_a_new_month_starts_at_zero():
    _, monthly, _, month = budgets(10)
    monthly.add(9)
    assert monthly.remaining() == 1
    month[0] = (2027, 1)
    assert monthly.used() == 0 and monthly.remaining() == 10


def test_a_hold_released_after_rollover_never_makes_the_new_month_negative():
    daily, monthly, _, month = budgets(10)
    r = reserve_hosted(daily, monthly, "k", 6, 100)
    month[0] = (2027, 1)
    monthly.add(2)
    r.release()
    assert monthly.used() == 2  # the old hold is not taken from the new month
    r.release()
    assert monthly.used() == 2


def test_a_hold_settled_after_rollover_adds_only_the_real_cost():
    daily, monthly, _, month = budgets(10)
    r = reserve_hosted(daily, monthly, "k", 6, 100)
    month[0] = (2027, 1)
    monthly.add(2)
    r.settle(3)
    assert monthly.used() == 5  # finished in January, as the call log records it


def test_zero_means_no_ceiling():
    daily = DailyBudget(today=lambda: "2026-12-31")
    monthly = MonthlyBudget(0)
    assert not monthly.enabled and monthly.remaining() == float("inf")
    assert isinstance(reserve_hosted(daily, monthly, "k", 1e9, 2e9), Reservation)


# ---- the setting ----------------------------------------------------------------------

@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("BACKENDS", json.dumps(
        [{"name": "l", "kind": "local", "base_url": "http://l/v1", "model": "m"}]))
    monkeypatch.setenv("GATEWAY_KEYS", json.dumps({"sk": {"name": "demo"}}))
    monkeypatch.delenv("MONTHLY_INR", raising=False)
    return monkeypatch


def test_monthly_inr_unset_means_no_ceiling(env):
    assert load_settings().monthly_inr == 0.0


def test_monthly_inr_is_read_as_a_float(env):
    env.setenv("MONTHLY_INR", "250.5")
    assert load_settings().monthly_inr == 250.5


@pytest.mark.parametrize("value", ["-1", "abc", "nan", "inf"])
def test_a_bad_monthly_inr_stops_the_start(env, value):
    env.setenv("MONTHLY_INR", value)
    with pytest.raises(ValueError, match="MONTHLY_INR"):
        load_settings()


def test_settings_refuse_a_negative_ceiling():
    with pytest.raises(ValueError, match="MONTHLY_INR"):
        make_settings(monthly_inr=-1)


# ---- the gateway ----------------------------------------------------------------------

@asynccontextmanager
async def gateway(settings, fake):
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    app = create_app(settings, upstream, log_sink=lambda line: None)
    ctx = app.router.lifespan_context(app)
    await ctx.__aenter__()
    client = httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://gw")
    try:
        yield client
    finally:
        await client.aclose()
        await ctx.__aexit__(None, None, None)
        await upstream.aclose()


def state(client):
    return client._transport.app.state


async def post(client, headers=None, **body):
    return await client.post("/v1/chat/completions", json={**BODY, **body}, headers={**AUTH, **(headers or {})})


def assert_monthly_refusal(r):
    assert r.status_code == 429
    error = r.json()["error"]
    assert error["type"] == "budget_exhausted" and error["scope"] == "monthly"
    assert "Monthly hosted spend ceiling" in error["message"]


async def test_concurrent_calls_cannot_both_pass_a_ceiling_only_one_fits(make_client):
    client, fake = await make_client({"a": 200}, delay_s=0.1, monthly_inr=10)
    rs = await asyncio.gather(*(post(client) for _ in range(2)))
    assert sorted(r.status_code for r in rs) == [200, 429]
    assert fake.calls == ["a.test"]
    assert_monthly_refusal(next(r for r in rs if r.status_code == 429))


async def test_two_keys_share_one_ceiling():
    settings = replace(make_settings(names=("a",), monthly_inr=10), keys={
        "sk-1": KeyPolicy("one", rpm=100, daily_inr=1000),
        "sk-2": KeyPolicy("two", rpm=100, daily_inr=1000),
    })
    fake = FakeBackends({"a": 200})
    async with gateway(settings, fake) as client:
        r = await client.post("/v1/chat/completions", json=BODY, headers={"Authorization": "Bearer sk-1"})
        assert r.status_code == 200
        r = await client.post("/v1/chat/completions", json=BODY, headers={"Authorization": "Bearer sk-2"})
        assert_monthly_refusal(r)
        assert fake.calls == ["a.test"]


async def test_the_monthly_ceiling_refuses_alone(make_client):
    client, fake = await make_client({"a": 200}, daily_inr=10_000, monthly_inr=10)
    assert (await post(client)).status_code == 200
    assert_monthly_refusal(await post(client))
    assert fake.calls == ["a.test"]
    assert state(client).daily_budget.used("demo") == 8  # the refusal held nothing on the day


async def test_the_daily_limit_refuses_alone(make_client):
    client, fake = await make_client({"a": 200}, daily_inr=10, monthly_inr=1000)
    assert (await post(client)).status_code == 200
    r = await post(client)
    assert r.status_code == 429
    error = r.json()["error"]
    assert error["type"] == "budget_exhausted" and error["scope"] == "daily"
    assert "Daily budget too low" in error["message"]
    assert fake.calls == ["a.test"]
    assert state(client).monthly_budget.used() == 8  # the refusal held nothing on the month


@pytest.mark.parametrize("stream", [False, True])
async def test_a_backend_blocked_only_by_the_month_makes_it_a_monthly_refusal(make_client, stream):
    # `a` (worst case 6) fits the day's 10 but not the month's 5; `b` (worst case 12) fits
    # neither. Only the ceiling kept `a` from answering, so the refusal must name it.
    client, fake = await make_client({"a": 200, "b": 200}, daily_inr=10, monthly_inr=5,
                                     options={"b": EXPENSIVE})
    r = await post(client, stream=stream)
    assert_monthly_refusal(r)
    assert fake.calls == []
    assert state(client).daily_budget.used("demo") == 0 and state(client).monthly_budget.used() == 0


async def test_local_calls_never_count_even_when_priced(make_client):
    # A local backend with prices (the test default, 1 INR per token) is neither charged
    # against the month nor refused by the ceiling.
    client, fake = await make_client({"l": 200, "a": 200}, monthly_inr=10, kinds={"l": "local"})
    for _ in range(3):
        r = await post(client)
        assert r.status_code == 200 and r.headers["X-TokenGate-Backend"] == "l"
    assert state(client).monthly_budget.used() == 0
    assert state(client).daily_budget.used("demo") == 24  # the key's own day still counts them
    r = await post(client, headers=HOSTED)
    assert r.status_code == 200 and r.headers["X-TokenGate-Backend"] == "a"  # the whole 10 was there
    assert_monthly_refusal(await post(client, headers=HOSTED))
    r = await post(client)  # over the ceiling, the local backend still answers
    assert r.status_code == 200 and r.headers["X-TokenGate-Backend"] == "l"
    assert state(client).monthly_budget.used() == 8


async def test_a_streamed_local_call_never_counts_even_when_priced(make_client):
    client, _ = await make_client({"l": sse(*GOOD)}, monthly_inr=10, kinds={"l": "local"})
    r = await post(client, stream=True)
    assert r.status_code == 200 and "[DONE]" in r.text
    assert state(client).monthly_budget.used() == 0
    assert state(client).daily_budget.used("demo") > 0


def _sse_reply():
    events = [
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 5}},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


async def test_streams_release_and_settle_the_monthly_hold(make_client):
    calls = []

    def flaky(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(500, json={"error": {"message": "down"}})
        return _sse_reply()

    client, _ = await make_client({"a": flaky}, daily_inr=10_000, monthly_inr=10)
    r = await post(client, stream=True)
    assert r.status_code >= 500
    assert state(client).monthly_budget.used() == 0  # released
    r = await post(client, stream=True)
    assert r.status_code == 200 and "[DONE]" in r.text
    assert state(client).monthly_budget.used() == 8  # settled to the real cost
    assert_monthly_refusal(await post(client, stream=True))  # 2 left, the hold is 6


async def test_the_gateway_starts_a_new_month_at_zero(monkeypatch):
    clock = Clock(monkeypatch, datetime(2026, 12, 31, 23, 59, 0, tzinfo=UTC))
    fake = FakeBackends({"a": 200})
    async with gateway(make_settings(names=("a",), monthly_inr=10), fake) as client:
        assert (await post(client)).status_code == 200
        assert_monthly_refusal(await post(client))
        clock.now = datetime(2027, 1, 1, 0, 0, 5, tzinfo=UTC)
        assert (await post(client)).status_code == 200
        assert fake.calls == ["a.test", "a.test"]


# ---- midnight rollover: holds keep their own day and month ---------------------------

def test_an_old_days_hold_released_after_midnight_leaves_todays_spend_alone():
    daily, monthly, day, _ = budgets(100)
    r = reserve_hosted(daily, monthly, "k", 6, 100)
    day[0] = "2027-01-01"
    daily.add("k", 3)  # another call's real cost, today
    r.release()
    assert daily.used("k") == 3


def test_an_old_days_hold_settled_after_midnight_takes_only_the_real_cost_from_today():
    daily, monthly, day, _ = budgets(100)
    r = reserve_hosted(daily, monthly, "k", 6, 100)
    day[0] = "2027-01-01"
    daily.add("k", 3)
    r.settle(2)
    assert daily.used("k") == 5  # finished today, as the call log records it; the old hold is not taken off


async def test_a_zero_priced_hosted_backend_waits_for_the_restore(monkeypatch):
    settings = make_settings(names=("a",), monthly_inr=10)
    settings = replace(settings, backends=tuple(replace(b, price_in_inr_per_mtok=0.0, price_out_inr_per_mtok=0.0)
                                                for b in settings.backends))
    fake = FakeBackends({"a": 200})
    async with gateway(settings, fake) as client:
        state(client).budget_restored.clear()
        r = await post(client, headers=HOSTED)
        assert r.status_code != 200
        assert fake.calls == []


def test_a_midnight_between_check_and_hold_files_the_hold_under_the_checked_day():
    readings = iter(["2026-12-31", "2026-12-31"] + ["2027-01-01"] * 10)  # creation, then the check
    daily = DailyBudget(today=lambda: next(readings))
    monthly = MonthlyBudget(10, month=lambda: (2026, 12))
    r = reserve_hosted(daily, monthly, "k", 6, 100)
    assert r.day == "2026-12-31"
    assert daily.used("k") == 0  # nothing stranded in the new day
    daily.add("k", 3)
    r.release()  # the old day's hold leaves the new day alone
    assert daily.used("k") == 3


def test_a_midnight_during_the_monthly_check_cannot_drop_the_hold():
    months = iter([(2026, 12)] * 2 + [(2027, 1)] * 20)   # creation and the check, then January
    daily = DailyBudget(today=lambda: "2026-12-31")
    monthly = MonthlyBudget(10, month=lambda: next(months))
    r = reserve_hosted(daily, monthly, "k", 6, 100)
    assert r.month == (2026, 12)
    assert monthly._used == 6  # held against the month that was checked


def test_a_midnight_during_a_release_does_not_copy_yesterday_into_today():
    days = iter(["2026-12-31"] * 3 + ["2027-01-01"] * 20)
    daily = DailyBudget(today=lambda: next(days))
    daily.add("k", 4)
    daily.release("k", 6)
    daily.add("k", 0)
    assert daily.used("k") == 0
