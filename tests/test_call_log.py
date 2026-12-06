"""Call log (milestone C6, build step 5): one row per request in Postgres, written off
the request path through a bounded queue that drops and counts on overflow.

These tests use an in-memory writer. tests/test_call_log_postgres.py runs the real
Postgres writer when TEST_DATABASE_URL is set (in CI, a Postgres service container).
"""
import asyncio
import json
from datetime import datetime

import pytest
from prometheus_client import REGISTRY

from app.calllog import COLUMNS, CallLog, PostgresWriter, to_row
from tests.conftest import KEY
from tests.test_streaming import GOOD, events, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]


class MemoryWriter:
    def __init__(self):
        self.rows: list[dict] = []
        self.fail = False
        self.gate: asyncio.Event | None = None  # when set, writes wait for it
        self.closed = False

    async def write(self, rows):
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            raise ConnectionError("database down")
        self.rows.extend(dict(zip(COLUMNS, r, strict=True)) for r in rows)

    async def spent_today(self, since):
        spent: dict[str, float] = {}
        for r in self.rows:
            if r["ts"] >= since and r["key"] is not None:
                spent[r["key"]] = spent.get(r["key"], 0.0) + r["cost_inr"]
        return spent

    async def close(self):
        self.closed = True


def rows_metric(outcome):
    return REGISTRY.get_sample_value("tokengate_call_log_rows_total", {"outcome": outcome}) or 0.0


def call_log(client) -> CallLog:
    return client._transport.app.state.call_log


async def post(client, headers=None, **body):
    return await client.post("/v1/chat/completions", json={"messages": MSG, **body},
                             headers={**AUTH, **(headers or {})})


async def test_a_call_becomes_one_row_with_the_milestone_fields(make_client):
    writer = MemoryWriter()
    client, _ = await make_client({"a": 200}, call_log=writer)
    tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    r = await post(client, headers={"X-TG-Tag": "lattice.enrich", "traceparent": tp, "X-Request-ID": "req-1"},
                   model="default")
    assert r.status_code == 200
    await call_log(client).drain()
    (row,) = writer.rows
    assert isinstance(row["ts"], datetime) and row["ts"].tzinfo is not None
    assert row["request_id"] == "req-1" and row["path"] == "/v1/chat/completions"
    assert row["trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736" and row["tag"] == "lattice.enrich"
    assert (row["key"], row["model"], row["route"], row["backend"]) == ("demo", "default", "default", "a")
    assert (row["status"], row["error"], row["stream"]) == (200, None, False)
    assert (row["tokens_in"], row["tokens_out"], row["cost_inr"]) == (3, 5, 8.0)  # 1 INR per token
    assert row["latency_ms"] >= 0 and json.loads(row["attempts"])[0]["backend"] == "a"


async def test_a_stream_row_has_its_outcome_and_time_to_first_token(make_client):
    writer = MemoryWriter()
    client, _ = await make_client({"a": sse(*GOOD)}, call_log=writer)
    r = await post(client, stream=True)
    assert events(r)[-1] == "[DONE]"
    await call_log(client).drain()
    (row,) = writer.rows
    assert row["stream"] is True and row["stream_outcome"] == "completed"
    assert row["ttft_ms"] is not None and (row["tokens_in"], row["tokens_out"]) == (7, 2)


async def test_refused_and_failed_calls_get_rows_too(make_client):
    writer = MemoryWriter()
    client, _ = await make_client({"a": 500, "b": 500}, call_log=writer)
    assert (await client.post("/v1/chat/completions", json={"messages": MSG})).status_code == 401
    assert (await post(client)).status_code == 502
    await call_log(client).drain()
    assert [(r["status"], r["key"]) for r in writer.rows] == [(401, None), (502, "demo")]
    assert [a["backend"] for a in json.loads(writer.rows[1]["attempts"])] == ["a", "b"]


async def test_a_slow_database_never_slows_a_call_and_overflow_is_dropped_and_counted(make_client):
    # The writer hangs (database stuck). Calls still answer at once; once the queue is
    # full, further lines are dropped and counted instead of waiting.
    writer = MemoryWriter()
    writer.gate = asyncio.Event()
    client, _ = await make_client({"a": 200}, call_log=writer, call_log_queue=2)
    dropped = rows_metric("dropped")
    for _ in range(6):
        r = await asyncio.wait_for(post(client), timeout=1)
        assert r.status_code == 200
        # The fake backends never suspend, so let the writer task run between calls, as
        # it would while a real backend is being awaited.
        await asyncio.sleep(0.01)
    # One line is with the stuck writer, two wait in the queue, the other three were dropped.
    assert rows_metric("dropped") - dropped == 3
    writer.gate.set()
    await call_log(client).drain()
    assert len(writer.rows) == 3


async def test_a_database_error_loses_rows_not_calls_and_the_next_batch_is_written(make_client):
    writer = MemoryWriter()
    writer.fail = True
    client, _ = await make_client({"a": 200}, call_log=writer)
    failed = rows_metric("failed")
    assert (await post(client)).status_code == 200
    await call_log(client).drain()
    assert rows_metric("failed") - failed == 1 and writer.rows == []
    writer.fail = False  # the database is back
    assert (await post(client)).status_code == 200
    await call_log(client).drain()
    assert len(writer.rows) == 1


async def test_shutdown_writes_what_is_queued_then_closes_the_writer():
    writer = MemoryWriter()
    log = CallLog(writer, maxsize=10)
    log.start()
    line = json.dumps({"request_id": "x", "path": "/p", "stream": False, "prompt_tokens": 1,
                       "completion_tokens": 2, "usage_estimated": False, "cost_inr": 0.5, "attempts": []})
    for _ in range(3):
        log.offer(line)
    await log.close()
    assert len(writer.rows) == 3 and writer.closed and log.task.done()


async def test_rows_are_written_in_batches():
    writer = MemoryWriter()
    writer.gate = asyncio.Event()
    batches = []
    original = writer.write

    async def counting(rows):
        batches.append(len(rows))
        await original(rows)

    writer.write = counting
    log = CallLog(writer, maxsize=100, batch=4)
    log.start()
    line = json.dumps({"request_id": "x", "path": "/p", "stream": False, "prompt_tokens": 0,
                       "completion_tokens": 0, "usage_estimated": False, "cost_inr": 0, "attempts": []})
    log.offer(line)
    await asyncio.sleep(0)  # the first line goes to the writer alone, which waits
    for _ in range(9):
        log.offer(line)
    writer.gate.set()
    await log.close()
    assert batches == [1, 4, 4, 1]


def test_to_row_maps_every_column_in_order():
    ts = datetime(2026, 12, 5)
    line = json.dumps({"request_id": "r", "path": "/v1/chat/completions", "trace_id": None, "key": "k",
                       "tag": "t", "model": "m", "route": "rt", "backend": "b", "route_used": "hosted",
                       "fallback_reason": "timeout", "status": 200, "error": None, "stream": True,
                       "stream_outcome": "completed", "prompt_tokens": 11, "completion_tokens": 22,
                       "usage_estimated": True, "cost_inr": 1.5, "latency_ms": 3.0, "ttft_ms": 2.0,
                       "attempts": [{"backend": "b"}], "fell_back": True})
    row = dict(zip(COLUMNS, to_row(ts, line), strict=True))
    assert row == {"ts": ts, "request_id": "r", "path": "/v1/chat/completions", "trace_id": None, "key": "k",
                   "tag": "t", "model": "m", "route": "rt", "backend": "b", "route_used": "hosted",
                   "fallback_reason": "timeout", "status": 200, "error": None, "stream": True,
                   "stream_outcome": "completed", "tokens_in": 11, "tokens_out": 22, "usage_estimated": True,
                   "cost_inr": 1.5, "latency_ms": 3.0, "ttft_ms": 2.0, "attempts": '[{"backend": "b"}]'}


async def test_no_database_means_no_call_log(make_client):
    client, _ = await make_client({"a": 200})
    assert call_log(client) is None
    assert (await post(client)).status_code == 200


def test_the_database_url_is_never_printed(monkeypatch):
    from app.config import load_settings
    monkeypatch.setenv("BACKENDS", '[{"name":"o","kind":"local","base_url":"http://o/v1","model":"m"}]')
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    monkeypatch.setenv("DATABASE_URL", "postgresql://tg:s3cret@db/tg")
    s = load_settings()
    assert s.database_url == "postgresql://tg:s3cret@db/tg" and "s3cret" not in repr(s)


async def test_with_the_real_writer_and_no_database_local_calls_still_work(make_client):
    # Nothing listens on port 1: every connect fails at once. Rows are lost, calls are not.
    # (Hosted calls wait for the budget restore, which needs the database: test_budget_restore.)
    free = {"price_in_inr_per_mtok": 0.0, "price_out_inr_per_mtok": 0.0}
    client, _ = await make_client({"a": 200}, call_log=PostgresWriter("postgresql://tg@127.0.0.1:1/tg"),
                                  kinds={"a": "local"}, options={"a": free})
    failed = rows_metric("failed")
    for _ in range(2):
        assert (await post(client)).status_code == 200
        await call_log(client).drain()
    assert rows_metric("failed") - failed == 2


LINE = json.dumps({"request_id": "x", "path": "/p", "stream": False, "prompt_tokens": 1, "completion_tokens": 1,
                   "usage_estimated": False, "cost_inr": 0.5, "attempts": []})


@pytest.mark.parametrize("n", [50, 150])
async def test_lines_lost_at_a_stuck_shutdown_are_counted_and_reported(n, caplog):
    # Found by 0026's learning layer: the batch the writer held when shutdown gave up was
    # counted nowhere, and the warning left it out (it said 0 lines for 50 lost).
    writer = MemoryWriter()
    writer.gate = asyncio.Event()  # the database never answers
    log = CallLog(writer, maxsize=1000, batch=100)
    log.start()
    lost = rows_metric("lost")
    for _ in range(n):
        log.offer(LINE)
    await asyncio.sleep(0)  # the writer takes its first batch
    await log.close(timeout_s=0.1)
    assert writer.rows == [] and rows_metric("lost") - lost == n
    assert f"{n} lines not written at shutdown" in caplog.text


async def test_a_row_is_stamped_when_its_call_ended_not_when_it_was_written():
    # Near midnight, a late stamp would move spend to the next day's budget.
    from datetime import UTC
    writer = MemoryWriter()
    writer.gate = asyncio.Event()
    log = CallLog(writer)
    log.start()
    log.offer(LINE)
    await asyncio.sleep(0)  # the writer takes that line and is stuck on it
    offered = datetime.now(UTC)
    log.offer(LINE)  # this one waits in the queue
    await asyncio.sleep(0.3)
    writer.gate.set()
    await log.close()
    assert (writer.rows[1]["ts"] - offered).total_seconds() < 0.1


async def test_the_default_batch_is_up_to_100_rows():
    writer = MemoryWriter()
    writer.gate = asyncio.Event()
    sizes = []
    original = writer.write

    async def counting(rows):
        sizes.append(len(rows))
        await original(rows)

    writer.write = counting
    log = CallLog(writer)
    log.start()
    log.offer(LINE)
    await asyncio.sleep(0)
    for _ in range(249):
        log.offer(LINE)
    writer.gate.set()
    await log.close()
    assert sizes == [1, 100, 100, 49]


async def test_the_pool_does_not_keep_a_connection_a_serverless_database_will_suspend(monkeypatch):
    # asyncpg never closes the last `min_size` connections for being idle, and the one it keeps
    # is the one that goes stale after a suspend (Neon: 5 idle minutes). So min_size is 0 and
    # idle connections are closed sooner than the suspend. Measured: min_size=1 left one open.
    import asyncpg

    from app.calllog import PostgresWriter

    seen = {}

    class Conn:
        async def execute(self, *_):
            pass

    class Acquire:
        async def __aenter__(self):
            return Conn()

        async def __aexit__(self, *_):
            return False

    class FakePool:
        def acquire(self):
            return Acquire()

    async def create_pool(dsn, **kwargs):
        seen.update(kwargs)
        return FakePool()

    monkeypatch.setattr(asyncpg, "create_pool", create_pool)
    await PostgresWriter("postgresql://x/y")._connect()
    assert seen["min_size"] == 0
    assert seen["max_inactive_connection_lifetime"] < 300  # before Neon's 5-minute suspend
    assert seen["command_timeout"] > 0 and seen["timeout"] > 0


async def test_the_retry_runs_on_a_fresh_pool_not_on_the_failed_one(monkeypatch):
    # Two stale connections in one pool: a retry on the same pool can pick the second dead one
    # before the driver has noticed (it failed CI once). The retry must get a new pool, and the
    # old one must be thrown away. Deterministic: fake pools, no timing.
    import asyncpg

    from app.calllog import PostgresWriter

    pools = []

    class Conn:
        async def execute(self, *_):
            pass

    class Acquire:
        async def __aenter__(self):
            return Conn()

        async def __aexit__(self, *_):
            return False

    class FakePool:
        def __init__(self, fails):
            self.fails, self.terminated, self.written = fails, False, []

        def acquire(self):
            return Acquire()

        async def executemany(self, _sql, rows):
            if self.fails:
                raise asyncpg.exceptions.InternalClientError("stale connection")
            self.written.extend(rows)

        def terminate(self):
            self.terminated = True

    async def create_pool(dsn, **kwargs):
        pools.append(FakePool(fails=len(pools) == 0))  # the first pool is the stale one
        return pools[-1]

    monkeypatch.setattr(asyncpg, "create_pool", create_pool)
    writer = PostgresWriter("postgresql://x/y")
    await writer.write([("row",)])
    assert len(pools) == 2 and pools[0].terminated and not pools[1].terminated
    assert pools[1].written == [("row",)] and writer.pool is pools[1]
