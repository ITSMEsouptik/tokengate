"""The budget survives a restart (gate check, LIMITS L-022): at startup the gateway rebuilds
each key's spend for the current UTC day from the call log. Until that has worked, hosted
backends are skipped (fail closed: a forgotten budget is a full budget), while local ones,
which cost nothing, still answer.
"""
import asyncio
import time
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from httpx import ASGITransport

import app.main as main_module
from app.calllog import COLUMNS
from app.main import create_app
from tests.conftest import KEY, FakeBackends, make_settings
from tests.test_call_log import MemoryWriter
from tests.test_streaming import GOOD, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]


class SpendWriter(MemoryWriter):
    """MemoryWriter whose restore query can fail, like a database that is down."""

    def __init__(self):
        super().__init__()
        self.down = False

    async def spent_today(self, since):
        if self.down:
            raise ConnectionError("database down")
        return await super().spent_today(since)


class Gateway:
    """One gateway process: start it, call it, stop it. Two in a row are a restart."""

    def __init__(self, writer, behaviours, **settings):
        self.fake = FakeBackends(behaviours)
        self.upstream = httpx.AsyncClient(transport=httpx.MockTransport(self.fake))
        self.app = create_app(make_settings(names=tuple(behaviours), **settings), self.upstream,
                              log_sink=lambda line: None, call_log_writer=writer)

    async def __aenter__(self):
        self.ctx = self.app.router.lifespan_context(self.app)
        await self.ctx.__aenter__()
        self.client = httpx.AsyncClient(transport=ASGITransport(app=self.app), base_url="http://gw")
        return self

    async def __aexit__(self, *exc):
        await self.client.aclose()
        await self.ctx.__aexit__(None, None, None)
        await self.upstream.aclose()

    async def post(self, **body):
        return await self.client.post("/v1/chat/completions", json={"messages": MSG, **body}, headers=AUTH)

    async def restored(self):
        await asyncio.wait_for(self.app.state.budget_restored.wait(), timeout=2)


async def test_after_a_restart_the_key_has_what_it_had_left(monkeypatch):
    # Each call costs 8 INR (3 + 5 tokens at 1 INR each). Budget 20: two calls fit.
    writer = SpendWriter()
    async with Gateway(writer, {"a": 200}, daily_inr=20) as gw:
        await gw.restored()
        assert [(await gw.post(max_tokens=5)).status_code for _ in range(2)] == [200, 200]
    async with Gateway(writer, {"a": 200}, daily_inr=20) as gw:
        await gw.restored()
        r = await gw.post(max_tokens=5)
        assert r.status_code == 429 and gw.fake.calls == []
        assert "INR 4.0000 left" in r.json()["error"]["message"]


async def test_spend_from_yesterday_is_not_counted():
    writer = SpendWriter()
    async with Gateway(writer, {"a": 200}, daily_inr=20) as gw:
        await gw.restored()
        assert (await gw.post(max_tokens=5)).status_code == 200
    for row in writer.rows:
        row["ts"] -= timedelta(days=1)
    async with Gateway(writer, {"a": 200}, daily_inr=20) as gw:
        await gw.restored()
        assert [(await gw.post(max_tokens=5)).status_code for _ in range(2)] == [200, 200]


async def test_until_the_budget_is_restored_hosted_is_skipped_and_local_still_answers(monkeypatch):
    monkeypatch.setattr(main_module, "RESTORE_RETRY_S", 0.01)
    writer = SpendWriter()
    writer.down = True
    async with Gateway(writer, {"local": 200, "claude": 200}, kinds={"local": "local"},
                       options={"local": {"price_in_inr_per_mtok": 0.0, "price_out_inr_per_mtok": 0.0}},
                       daily_inr=20) as gw:
        r = await gw.post(max_tokens=5)
        assert r.status_code == 200 and gw.fake.calls == ["local.test"]
        assert not gw.app.state.budget_restored.is_set()


async def test_a_hosted_only_call_during_restore_is_a_429_that_says_why(monkeypatch):
    monkeypatch.setattr(main_module, "RESTORE_RETRY_S", 0.01)
    writer = SpendWriter()
    writer.down = True
    async with Gateway(writer, {"a": 200}, daily_inr=20) as gw:
        r = await gw.post(max_tokens=5)
        assert r.status_code == 429 and gw.fake.calls == []
        error = r.json()["error"]
        assert error["type"] == "budget_exhausted" and "restored" in error["message"]
        r = await gw.post(max_tokens=5, stream=True)
        assert r.status_code == 429 and "restored" in r.json()["error"]["message"]


async def test_the_restore_is_retried_until_the_database_answers(monkeypatch):
    monkeypatch.setattr(main_module, "RESTORE_RETRY_S", 0.01)
    writer = SpendWriter()
    writer.rows.append({"ts": datetime.now(UTC), "key": "demo", "cost_inr": 12.0})
    writer.down = True
    async with Gateway(writer, {"a": 200}, daily_inr=20) as gw:
        await asyncio.sleep(0.05)
        assert not gw.app.state.budget_restored.is_set()
        writer.down = False
        await gw.restored()
        assert (await gw.post(max_tokens=5)).status_code == 200  # 8 of the 8 left
        assert (await gw.post(max_tokens=5)).status_code == 429


async def test_without_a_call_log_there_is_nothing_to_restore():
    # No DATABASE_URL: the budget starts empty at once (L-022 still applies there).
    async with Gateway(None, {"a": 200}, daily_inr=20) as gw:
        assert gw.app.state.budget_restored.is_set()
        assert (await gw.post(max_tokens=5)).status_code == 200


# ---- the UTC day boundary (found by 0027's learning layer) ---------------------------

class Clock:
    """A settable 'now' for app.main and app.limits, which read datetime.now(UTC)."""

    def __init__(self, monkeypatch, start):
        import app.calllog as calllog_module
        import app.limits as limits_module
        self.now = start
        clock = self

        class Fixed(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock.now

        monkeypatch.setattr(main_module, "datetime", Fixed)
        monkeypatch.setattr(limits_module, "datetime", Fixed)
        monkeypatch.setattr(calllog_module, "datetime", Fixed)  # the call log's row timestamps


async def test_a_restore_that_returns_after_midnight_does_not_charge_yesterday(monkeypatch):
    # Before: the query for 5 December returned at 00:00:01 on the 6th, and its 16 INR
    # were added to the 6th: 4 of 20 left on a fresh day.
    clock = Clock(monkeypatch, datetime(2026, 12, 5, 23, 59, 59, tzinfo=UTC))

    class SlowWriter(SpendWriter):
        async def spent_today(self, since):
            spent = await super().spent_today(since)
            if clock.now.day == 5:
                clock.now += timedelta(seconds=2)  # the query took 2 s, across midnight
            return spent

    writer = SlowWriter()
    writer.rows.append({"ts": datetime(2026, 12, 5, 12, 0, tzinfo=UTC), "key": "demo", "cost_inr": 16.0})
    async with Gateway(writer, {"a": 200}, daily_inr=20) as gw:
        await gw.restored()
        assert (await gw.post(max_tokens=5)).status_code == 200  # the 6th starts with all 20


async def test_a_restore_retried_across_midnight_reads_the_new_day(monkeypatch):
    monkeypatch.setattr(main_module, "RESTORE_RETRY_S", 0.01)
    clock = Clock(monkeypatch, datetime(2026, 12, 5, 23, 59, 59, tzinfo=UTC))
    writer = SpendWriter()
    writer.rows.append({"ts": datetime(2026, 12, 5, 12, 0, tzinfo=UTC), "key": "demo", "cost_inr": 16.0})
    writer.down = True
    async with Gateway(writer, {"a": 200}, daily_inr=20) as gw:
        await asyncio.sleep(0.05)
        clock.now = datetime(2026, 12, 6, 0, 0, 5, tzinfo=UTC)  # still down at midnight
        writer.down = False
        await gw.restored()
        assert (await gw.post(max_tokens=5)).status_code == 200


async def test_the_restore_waits_between_retries(monkeypatch):
    monkeypatch.setattr(main_module, "RESTORE_RETRY_S", 0.1)
    tries = []

    class Down(SpendWriter):
        async def spent_today(self, since):
            tries.append(since)
            raise ConnectionError("database down")

    async with Gateway(Down(), {"a": 200}, daily_inr=20):
        await asyncio.sleep(0.35)
    assert 2 <= len(tries) <= 6  # about one try per 0.1 s, not a busy loop


class SlowWriter(SpendWriter):
    """A restore that takes a while: a cold Cloud Run instance waking a suspended Neon database."""

    def __init__(self, delay_s):
        super().__init__()
        self.delay_s = delay_s

    async def spent_today(self, since):
        await asyncio.sleep(self.delay_s)
        return await super().spent_today(since)


async def test_a_hosted_call_that_arrives_during_the_restore_waits_for_it(monkeypatch):
    # The first call after a scale-to-zero cold start arrives while the budget is still being
    # read back from the database. It used to be refused at once (429 budget_exhausted).
    monkeypatch.setattr(main_module, "RESTORE_WAIT_S", 5.0)
    writer = SlowWriter(0.3)
    writer.rows.append({"ts": datetime.now(UTC), "key": "demo", "cost_inr": 12.0})
    async with Gateway(writer, {"a": 200}, daily_inr=20) as gw:
        assert not gw.app.state.budget_restored.is_set()
        r = await gw.post(max_tokens=5)  # 8 INR of the 8 left, once the restore has run
        assert r.status_code == 200 and gw.fake.calls == ["a.test"]
        assert gw.app.state.budget_restored.is_set()
        assert (await gw.post(max_tokens=5)).status_code == 429  # the restored spend counts


async def test_a_streamed_hosted_call_during_the_restore_waits_for_it_too(monkeypatch):
    monkeypatch.setattr(main_module, "RESTORE_WAIT_S", 5.0)
    async with Gateway(SlowWriter(0.2), {"a": sse(*GOOD)}, daily_inr=20) as gw:
        r = await gw.post(max_tokens=5, stream=True)
        assert r.status_code == 200 and "[DONE]" in r.text


async def test_a_call_waits_no_longer_than_the_limit_then_the_refusal_stands(monkeypatch):
    monkeypatch.setattr(main_module, "RESTORE_RETRY_S", 0.01)
    monkeypatch.setattr(main_module, "RESTORE_WAIT_S", 0.3)
    writer = SpendWriter()
    writer.down = True
    async with Gateway(writer, {"a": 200}, daily_inr=20) as gw:
        started = time.monotonic()
        r = await gw.post(max_tokens=5)
        waited = time.monotonic() - started
        assert r.status_code == 429 and "restored" in r.json()["error"]["message"]
        assert 0.25 <= waited < 2.0 and gw.fake.calls == []


async def test_a_local_only_call_does_not_wait_for_the_restore(monkeypatch):
    # A free local backend needs no budget: it must answer while the restore is still running.
    monkeypatch.setattr(main_module, "RESTORE_WAIT_S", 5.0)
    async with Gateway(SlowWriter(3.0), {"local": 200}, kinds={"local": "local"},
                       options={"local": {"price_in_inr_per_mtok": 0.0, "price_out_inr_per_mtok": 0.0}},
                       daily_inr=20) as gw:
        started = time.monotonic()
        r = await gw.post(max_tokens=5)
        assert r.status_code == 200 and time.monotonic() - started < 1.0
        assert not gw.app.state.budget_restored.is_set()


# ---- the shared monthly ceiling ------------------------------------------------------

class MonthWriter(SpendWriter):
    """SpendWriter with the month query, which can fail on its own. Same rule as Postgres:
    rows a hosted backend answered, since the start of the month. Stores every column."""

    def __init__(self):
        super().__init__()
        self.month_down = False

    async def write(self, rows):
        self.rows.extend(dict(zip(COLUMNS, row, strict=True)) for row in rows)

    async def hosted_spend_since(self, since):
        if self.down or self.month_down:
            raise ConnectionError("database down")
        return sum(row.get("cost_inr") or 0.0 for row in self.rows
                   if row.get("route_used") == "hosted" and row["ts"] >= since)


def _spend(ts, cost, route_used="hosted"):
    return {"ts": ts, "key": "other", "cost_inr": cost, "route_used": route_used}


async def test_the_month_spend_so_far_is_restored_from_the_call_log(monkeypatch):
    Clock(monkeypatch, datetime(2026, 12, 17, 10, 0, tzinfo=UTC))
    writer = MonthWriter()
    writer.rows += [
        _spend(datetime(2026, 12, 3, 12, 0, tzinfo=UTC), 12.0),
        _spend(datetime(2026, 11, 30, 23, 0, tzinfo=UTC), 100.0),  # last month
        _spend(datetime(2026, 12, 5, 12, 0, tzinfo=UTC), 50.0, route_used="local"),  # priced local
        _spend(datetime(2026, 12, 2, 9, 0, tzinfo=UTC), 2.0),
    ]
    async with Gateway(writer, {"a": 200}, daily_inr=1000, monthly_inr=20) as gw:
        await gw.restored()
        assert gw.app.state.monthly_budget.used() == 14.0
        assert (await gw.post(max_tokens=5)).status_code == 200  # holds 6 of the 6 left, costs 8
        r = await gw.post(max_tokens=5)
        assert r.status_code == 429 and r.json()["error"]["scope"] == "monthly"
        assert gw.fake.calls == ["a.test"]


async def test_hosted_calls_stay_refused_until_both_restores_have_worked(monkeypatch):
    monkeypatch.setattr(main_module, "RESTORE_RETRY_S", 0.01)
    writer = MonthWriter()
    writer.rows.append({"ts": datetime.now(UTC), "key": "demo", "cost_inr": 12.0, "route_used": "hosted"})
    writer.month_down = True  # today's spend reads fine, the month's doesn't
    async with Gateway(writer, {"a": 200}, daily_inr=20, monthly_inr=1000) as gw:
        r = await gw.post(max_tokens=5)
        assert r.status_code == 429 and "restored" in r.json()["error"]["message"]
        assert gw.fake.calls == [] and not gw.app.state.budget_restored.is_set()
        writer.month_down = False
        await gw.restored()
        assert gw.app.state.monthly_budget.used() == 12.0
        # Today's 12 counted once despite the retries: 8 left, the hold of 6 fits once.
        assert (await gw.post(max_tokens=5)).status_code == 200
        r = await gw.post(max_tokens=5)
        assert r.status_code == 429 and r.json()["error"]["scope"] == "daily"


async def test_without_a_call_log_the_month_starts_at_zero():
    async with Gateway(None, {"a": 200}, daily_inr=1000, monthly_inr=10) as gw:
        assert gw.app.state.budget_restored.is_set()
        assert gw.app.state.monthly_budget.used() == 0.0
        assert (await gw.post(max_tokens=5)).status_code == 200
        r = await gw.post(max_tokens=5)
        assert r.status_code == 429 and r.json()["error"]["scope"] == "monthly"


async def test_priced_local_calls_do_not_count_against_the_month_after_a_restart():
    writer = MonthWriter()
    behaviours = {"l": 200, "a": 200}
    async with Gateway(writer, behaviours, kinds={"l": "local"}, daily_inr=1000, monthly_inr=10) as gw:
        await gw.restored()
        for _ in range(3):
            r = await gw.post(max_tokens=5)
            assert r.status_code == 200 and r.headers["X-TokenGate-Backend"] == "l"
    async with Gateway(writer, behaviours, kinds={"l": "local"}, daily_inr=1000, monthly_inr=10) as gw:
        await gw.restored()
        assert gw.app.state.monthly_budget.used() == 0.0
        r = await gw.client.post("/v1/chat/completions", json={"messages": MSG, "max_tokens": 5},
                                 headers={**AUTH, "X-TG-Route": "hosted"})
        assert r.status_code == 200 and r.headers["X-TokenGate-Backend"] == "a"


def test_a_monthly_ceiling_needs_a_call_log_that_can_read_hosted_spend():
    # No silent fallback to a query that counts local spend: refuse to start instead.
    with pytest.raises(TypeError, match="hosted_spend_since"):
        create_app(make_settings(names=("a",), monthly_inr=10), call_log_writer=MemoryWriter())


async def test_a_call_that_waited_across_the_month_boundary_counts_after_a_restart(monkeypatch):
    # A call arrives on 30 November, waits for the restore and is held and finished on
    # 1 December: live and after a restart it counts in December.
    monkeypatch.setattr(main_module, "RESTORE_WAIT_S", 5.0)
    clock = Clock(monkeypatch, datetime(2026, 11, 30, 23, 59, 59, 900000, tzinfo=UTC))

    class Slow(MonthWriter):
        async def spent_today(self, since):
            await asyncio.sleep(0.3)
            clock.now = datetime(2026, 12, 1, 0, 0, 0, 100000, tzinfo=UTC)  # midnight passed meanwhile
            return await super().spent_today(since)

    writer = Slow()
    async with Gateway(writer, {"a": 200}, daily_inr=1000, monthly_inr=10) as gw:
        r = await gw.post(max_tokens=5)
        assert r.status_code == 200
        assert gw.app.state.monthly_budget.used() == 8.0
    async with Gateway(writer, {"a": 200}, daily_inr=1000, monthly_inr=10) as gw:
        await gw.restored()
        assert gw.app.state.monthly_budget.used() == 8.0
        r = await gw.post(max_tokens=5)
        assert r.status_code == 429 and r.json()["error"]["scope"] == "monthly"
        assert gw.fake.calls == []
