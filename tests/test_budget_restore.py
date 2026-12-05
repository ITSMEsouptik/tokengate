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
