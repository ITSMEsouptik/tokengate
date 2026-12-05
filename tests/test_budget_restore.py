"""The budget survives a restart (gate check, LIMITS L-022): at startup the gateway rebuilds
each key's spend for the current UTC day from the call log. Until that has worked, hosted
backends are skipped (fail closed: a forgotten budget is a full budget), while local ones,
which cost nothing, still answer.
"""
import asyncio
from datetime import UTC, datetime, timedelta

import httpx
from httpx import ASGITransport

import app.main as main_module
from app.main import create_app
from tests.conftest import KEY, FakeBackends, make_settings
from tests.test_call_log import MemoryWriter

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
        import app.limits as limits_module
        self.now = start
        clock = self

        class Fixed(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock.now

        monkeypatch.setattr(main_module, "datetime", Fixed)
        monkeypatch.setattr(limits_module, "datetime", Fixed)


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
