"""Call log (milestone C6): one Postgres row per request, written off the request path.

The request path only puts the finished log line on a bounded queue: no await, no I/O.
A background task takes lines off in batches and writes them to Postgres. When the queue
is full the line is dropped and counted, so a slow or dead database never adds gateway
latency or fails a call. The JSON line on stdout stays the complete record; the table is
for queries: spend per tag, and the budget rebuilt after a restart.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Protocol

from . import metrics

logger = logging.getLogger("tokengate.calllog")

# Table columns, in insert order. Each comes from the request log line of the same name,
# except the three renamed to the milestone's names and `ts`, taken when the line is queued.
COLUMNS = (
    "ts", "request_id", "path", "trace_id", "key", "tag", "model", "route", "backend",
    "route_used", "fallback_reason", "status", "error", "stream", "stream_outcome",
    "tokens_in", "tokens_out", "usage_estimated", "cost_inr", "latency_ms", "ttft_ms", "attempts",
)
RENAMED = {"tokens_in": "prompt_tokens", "tokens_out": "completion_tokens"}

# Created at first connect. `IF NOT EXISTS` makes it safe on every start; a column change
# later needs a real migration (LIMITS).
SCHEMA = """
CREATE TABLE IF NOT EXISTS call_log (
    id              bigserial PRIMARY KEY,
    ts              timestamptz NOT NULL,
    request_id      text NOT NULL,
    path            text NOT NULL,
    trace_id        text,
    key             text,             -- the key's policy name, never the key
    tag             text,
    model           text,
    route           text,
    backend         text,
    route_used      text,
    fallback_reason text,
    status          integer,
    error           text,
    stream          boolean NOT NULL,
    stream_outcome  text,
    tokens_in       integer NOT NULL,
    tokens_out      integer NOT NULL,
    usage_estimated boolean NOT NULL,
    cost_inr        double precision NOT NULL,
    latency_ms      real,
    ttft_ms         real,
    attempts        jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS call_log_key_ts ON call_log (key, ts);
CREATE INDEX IF NOT EXISTS call_log_tag_ts ON call_log (tag, ts);
"""
INSERT = (
    f"INSERT INTO call_log ({', '.join(COLUMNS)}) "
    f"VALUES ({', '.join(f'${i}' for i in range(1, len(COLUMNS) + 1))})"
)


def to_row(ts: datetime, line: str) -> tuple:
    """A request log line (JSON) as a tuple in COLUMNS order."""
    fields = json.loads(line)
    fields["ts"] = ts
    fields["attempts"] = json.dumps(fields.get("attempts") or [])
    return tuple(fields.get(RENAMED.get(c, c)) for c in COLUMNS)


class Writer(Protocol):
    async def write(self, rows: list[tuple]) -> None: ...

    async def spent_today(self, since: datetime) -> dict[str, float]: ...

    async def hosted_spend_since(self, since: datetime) -> float: ...

    async def close(self) -> None: ...


class PostgresWriter:
    """Writes batches with asyncpg. Connects on the first batch, not at startup: the
    gateway serves calls with the database down, and a failed connect is retried with
    the next batch."""

    def __init__(self, dsn: str, command_timeout: float = 30.0):
        self.dsn = dsn
        # A connection a NAT or proxy dropped silently never answers: without a limit
        # one write would wait forever and the queue behind it would fill.
        self.command_timeout = command_timeout
        self.pool = None

    async def _connect(self):
        if self.pool is None:
            import asyncpg  # type: ignore[import-untyped]  # no stubs; only needed with a database

            # A serverless Postgres (Neon) suspends an idle compute after 5 minutes and
            # takes a moment to wake: close our idle connections well before that, and
            # give a cold connect time to finish. min_size 0: asyncpg never closes the
            # last `min_size` connections for being idle, and the one it keeps is the
            # one that goes stale (measured: min_size 1 left 1 open after the idle limit).
            pool = await asyncpg.create_pool(self.dsn, min_size=0, max_size=2, timeout=15,
                                             max_inactive_connection_lifetime=120,
                                             command_timeout=self.command_timeout)
            try:
                async with pool.acquire() as conn:
                    await conn.execute(SCHEMA)
            except BaseException:
                await pool.close()
                raise
            self.pool = pool
        return self.pool

    async def _run(self, operation):
        """Run `operation(pool)`. A connection the server or the network dropped (a
        suspended serverless compute, an idle NAT) shows up as different errors depending
        on timing, even asyncpg's InternalClientError, or as silence that `command_timeout`
        ends. Any failure gets one retry on a fresh pool; a real fault (a bad row) fails
        again and is reported as before.

        Retry cost: if the server committed a batch and the connection died before the
        answer, the retry writes it twice: spend is over-counted, never lost (LIMITS)."""
        try:
            return await operation(await self._connect())
        except Exception:
            # The retry gets a whole new pool: with two stale connections in the old one,
            # the retry could land on the second before the driver had noticed it was dead
            # (CI failed once on exactly that race).
            pool, self.pool = self.pool, None
            if pool is not None:
                pool.terminate()
            return await operation(await self._connect())

    async def write(self, rows: list[tuple]) -> None:
        await self._run(lambda pool: pool.executemany(INSERT, rows))

    async def spent_today(self, since: datetime) -> dict[str, float]:
        """INR spent per key (policy name) since `since`: rebuilds the budget at startup."""
        rows = await self._run(lambda pool: pool.fetch(
            "SELECT key, sum(cost_inr) AS spent FROM call_log "
            "WHERE ts >= $1 AND key IS NOT NULL GROUP BY key", since))
        return {r["key"]: r["spent"] for r in rows}

    async def hosted_spend_since(self, since: datetime) -> float:
        """INR spent on hosted backends by every key together since `since` (the 1st of
        the month, 00:00 UTC): rebuilds the shared monthly total at startup. Only rows a
        hosted backend answered: a local backend with a price never counts."""
        value = await self._run(lambda pool: pool.fetchval(
            "SELECT coalesce(sum(cost_inr), 0) FROM call_log "
            "WHERE ts >= $1 AND route_used = 'hosted'", since))
        return float(value or 0.0)

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()


class CallLog:
    def __init__(self, writer: Writer, maxsize: int = 1000, batch: int = 100):
        self.writer = writer
        self.batch = batch
        self.queue: asyncio.Queue[tuple[datetime, str]] = asyncio.Queue(maxsize)
        self.task: asyncio.Task | None = None
        self._writing = 0  # lines in the batch the writer holds right now

    def offer(self, line: str) -> None:
        """Called on the request path: never waits. Full queue: drop and count."""
        try:
            self.queue.put_nowait((datetime.now(UTC), line))
        except asyncio.QueueFull:
            metrics.CALL_LOG.labels("dropped").inc()

    async def _run(self) -> None:
        while True:
            items = [await self.queue.get()]
            while len(items) < self.batch and not self.queue.empty():
                items.append(self.queue.get_nowait())
            self._writing = len(items)
            try:
                await self.writer.write([to_row(ts, line) for ts, line in items])
            except Exception:
                # The rows are lost from the table, not from stdout. Counted, so an alert
                # can see the table falling behind; the next batch tries again.
                metrics.CALL_LOG.labels("failed").inc(len(items))
                logger.exception("call log: writing %d rows failed", len(items))
            else:
                metrics.CALL_LOG.labels("written").inc(len(items))
            finally:
                self._writing = 0
                for _ in items:
                    self.queue.task_done()

    def start(self) -> None:
        self.task = asyncio.create_task(self._run())

    async def drain(self) -> None:
        """Wait until every queued line has been handled (written or counted as failed)."""
        await self.queue.join()

    async def close(self, timeout_s: float = 5.0) -> None:
        """At shutdown: give queued lines a few seconds to reach the table, then stop."""
        try:
            await asyncio.wait_for(self.drain(), timeout_s)
        except TimeoutError:
            # Still queued, plus the batch the stuck writer holds: none of it will reach
            # the table, and the budget restore after the restart won't count it.
            lost = self.queue.qsize() + self._writing
            metrics.CALL_LOG.labels("lost").inc(lost)
            logger.warning("call log: %d lines not written at shutdown", lost)
        if self.task is not None:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        await self.writer.close()
