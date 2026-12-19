"""The call log against a real Postgres. Runs when TEST_DATABASE_URL is set: in CI, a
Postgres service container (see .github/workflows/ci.yml). Skipped otherwise.

The table is dropped first, so point TEST_DATABASE_URL only at a throwaway database.
"""
import json
import os

import pytest

from app.calllog import COLUMNS, PostgresWriter
from tests.conftest import KEY
from tests.test_streaming import GOOD, events, sse

URL = os.environ.get("TEST_DATABASE_URL")
# Skipped locally without a database, never on CI (GitHub sets CI=true): there a missing
# URL fails the tests instead of skipping them unnoticed.
pytestmark = pytest.mark.skipif(not URL and not os.environ.get("CI"), reason="TEST_DATABASE_URL not set (runs in CI)")
AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]


async def restored(client):
    import asyncio
    await asyncio.wait_for(client._transport.app.state.budget_restored.wait(), timeout=10)


@pytest.fixture
async def db():
    import asyncpg
    conn = await asyncpg.connect(URL)
    await conn.execute("DROP TABLE IF EXISTS call_log")
    yield conn
    await conn.close()


async def test_calls_land_in_the_table_with_the_milestone_columns(make_client, db):
    client, _ = await make_client({"a": 200, "s": sse(*GOOD)}, call_log=PostgresWriter(URL),
                                  routes={"default": ["a"], "streamed": ["s"]})
    await restored(client)
    tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    r = await client.post("/v1/chat/completions", json={"messages": MSG},
                          headers={**AUTH, "X-TG-Tag": "brain.s0.research", "traceparent": tp})
    assert r.status_code == 200
    r = await client.post("/v1/chat/completions", json={"messages": MSG, "model": "streamed", "stream": True},
                          headers=AUTH)
    assert events(r)[-1] == "[DONE]"
    await client._transport.app.state.call_log.drain()

    rows = await db.fetch("SELECT * FROM call_log ORDER BY id")
    assert len(rows) == 2
    plain, stream = rows
    assert plain["tag"] == "brain.s0.research" and plain["trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert (plain["key"], plain["backend"], plain["status"], plain["tokens_in"], plain["tokens_out"]) == (
        "demo", "a", 200, 3, 5)
    assert plain["cost_inr"] == 8.0 and plain["ts"].tzinfo is not None
    assert json.loads(plain["attempts"])[0]["outcome"] == "ok"
    assert stream["stream"] is True and stream["stream_outcome"] == "completed" and stream["ttft_ms"] > 0
    columns = [r["column_name"] for r in await db.fetch(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'call_log' ORDER BY ordinal_position")]
    assert columns == ["id", *COLUMNS]


async def test_the_schema_can_be_created_by_every_start(db):
    # Every gateway start runs CREATE ... IF NOT EXISTS; a second start must not fail.
    for _ in range(2):
        writer = PostgresWriter(URL)
        await writer.write([])
        await writer.close()
    assert await db.fetchval("SELECT count(*) FROM call_log") == 0


async def test_spend_per_tag_is_one_query(make_client, db):
    # What the table is for: the owner's "which stage spent today's budget".
    client, _ = await make_client({"a": 200}, call_log=PostgresWriter(URL))
    await restored(client)
    for tag in ["brain.s0", "brain.s0", "lattice.enrich"]:
        r = await client.post("/v1/chat/completions", json={"messages": MSG}, headers={**AUTH, "X-TG-Tag": tag})
        assert r.status_code == 200
    await client._transport.app.state.call_log.drain()
    spend = dict(await db.fetch(
        "SELECT tag, sum(cost_inr) FROM call_log WHERE ts >= date_trunc('day', now()) GROUP BY tag"))
    assert spend == {"brain.s0": 16.0, "lattice.enrich": 8.0}


async def test_the_budget_survives_a_restart(db):
    # Gate check "budget survives a restart" against real Postgres: spend 16 of 20 INR,
    # stop, start a new gateway on the same table, and only 4 are left.
    import asyncio

    from tests.test_budget_restore import Gateway

    async with Gateway(PostgresWriter(URL), {"a": 200}, daily_inr=20) as gw:
        # 10 s, not the helper's 2: a first connection to a remote database (TLS, a cold
        # serverless compute) took 3.3 s from a PC to Neon in Sydney.
        await asyncio.wait_for(gw.app.state.budget_restored.wait(), timeout=10)
        assert [(await gw.post(max_tokens=5)).status_code for _ in range(2)] == [200, 200]
    async with Gateway(PostgresWriter(URL), {"a": 200}, daily_inr=20) as gw:
        await asyncio.wait_for(gw.app.state.budget_restored.wait(), timeout=10)
        r = await gw.post(max_tokens=5)
        assert r.status_code == 429 and gw.fake.calls == []
        assert "INR 4.0000 left" in r.json()["error"]["message"]


def _row():
    from datetime import UTC, datetime

    from app.calllog import to_row
    line = json.dumps({"request_id": "r", "path": "/v1/chat/completions", "stream": False, "key": "k",
                       "prompt_tokens": 1, "completion_tokens": 1, "usage_estimated": False, "cost_inr": 2.0})
    return to_row(datetime.now(UTC), line)


async def _distinct_rows(conn):
    """Rows present, counting a row written twice once. A retry after the server committed but
    before the client heard (pg_terminate_backend is asynchronous) writes the batch again:
    spend is over-counted, never lost (LIMITS L-116). Each _row() has its own ts."""
    return await conn.fetchval("SELECT count(DISTINCT ts) FROM call_log")


async def _drop_every_other_connection(conn):
    # What a serverless Postgres does when it suspends an idle compute (Neon: after 5 minutes).
    await conn.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                       "WHERE pid <> pg_backend_pid() AND datname = current_database()")


async def test_a_write_after_the_server_dropped_the_connections_still_lands(db):
    writer = PostgresWriter(URL)
    await writer.write([_row()])
    await _drop_every_other_connection(db)
    await writer.write([_row()])
    assert await _distinct_rows(db) == 2
    await writer.close()


async def test_the_budget_restore_after_the_server_dropped_the_connections_still_reads(db):
    from datetime import UTC, datetime, timedelta
    writer = PostgresWriter(URL)
    await writer.write([_row()])
    await _drop_every_other_connection(db)
    spent = await writer.spent_today(datetime.now(UTC) - timedelta(hours=1))
    assert spent == {"k": 2.0}
    await writer.close()


async def test_a_bad_row_still_fails_after_the_retry(db):
    # The retry is for dead connections, not a way to hide a rejected row.
    writer = PostgresWriter(URL)
    good = list(_row())
    bad = list(_row())
    bad[COLUMNS.index("request_id")] = None  # NOT NULL in the table
    with pytest.raises(Exception, match="request_id"):
        await writer.write([tuple(good), tuple(bad)])
    assert await db.fetchval("SELECT count(*) FROM call_log") == 0  # one failing row loses the batch (L-103)
    await writer.close()


async def test_a_write_still_lands_when_both_pool_connections_were_dropped(db):
    # The pool holds up to two connections: a retry on the same pool could pick the second dead one.
    import asyncio
    writer = PostgresWriter(URL)
    await asyncio.gather(writer.write([_row()]), writer.write([_row()]))
    await _drop_every_other_connection(db)
    await writer.write([_row()])
    assert await _distinct_rows(db) == 3
    await writer.close()


class SilentableProxy:
    """A TCP proxy to Postgres whose existing connections can be made to go silent: bytes
    are swallowed, nothing is closed. This is how an idle NAT or a suspended serverless
    compute looks from the client: the socket is open and never answers."""

    def __init__(self, host, port):
        self.target, self.epoch, self.server = (host, port), 0, None

    async def start(self):
        import asyncio
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        return self.server.sockets[0].getsockname()[1]

    def go_silent(self):
        self.epoch += 1  # connections made so far are black-holed; new ones work

    async def _handle(self, reader, writer):
        import asyncio
        epoch = self.epoch
        up_reader, up_writer = await asyncio.open_connection(*self.target)

        async def pipe(src, dst):
            try:
                while data := await src.read(65536):
                    if epoch == self.epoch:
                        dst.write(data)
                        await dst.drain()
            except ConnectionError:
                pass
            finally:
                dst.close()

        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer))

    async def stop(self):
        self.server.close()


async def test_a_write_still_lands_when_the_connections_went_silent(db):
    import asyncio
    from urllib.parse import urlsplit
    target = urlsplit(URL)
    proxy = SilentableProxy(target.hostname, target.port)
    port = await proxy.start()
    writer = PostgresWriter(URL.replace(f":{target.port}/", f":{port}/"), command_timeout=1.0)
    await asyncio.gather(writer.write([_row()]), writer.write([_row()]))  # two live connections
    proxy.go_silent()
    await asyncio.wait_for(writer.write([_row()]), timeout=10)
    assert await _distinct_rows(db) == 3
    await writer.close()
    await proxy.stop()


def _spend_row(ts, route_used, cost):
    from app.calllog import to_row
    line = json.dumps({"request_id": "r", "path": "/v1/chat/completions", "stream": False, "key": "k",
                       "route_used": route_used, "prompt_tokens": 1, "completion_tokens": 1,
                       "usage_estimated": False, "cost_inr": cost})
    return to_row(ts, line)


async def test_month_spend_counts_only_hosted_calls_this_month(db):
    # The shared monthly total, rebuilt at startup.
    from datetime import UTC, datetime, timedelta
    writer = PostgresWriter(URL)
    now = datetime.now(UTC)
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    await writer.write([
        _spend_row(now, "hosted", 2.0),
        _spend_row(now, "local", 3.0),  # a priced local backend: not hosted spend
        _spend_row(now, "hosted", 4.0),
        _spend_row(month_start - timedelta(hours=1), "hosted", 7.0),  # last month
    ])
    assert await writer.hosted_spend_since(month_start) == 6.0
    await writer.close()
