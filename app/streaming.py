"""Streaming replies (server-sent events).

UpstreamStream reads one backend's stream. RelaySession forwards it to the client and
charges the tokens exactly once, however the stream ends: completed, upstream failure,
timeout, or the client going away.
"""
from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Callable

import httpx

# A delta carrying any of these means the model has started answering.
TOKEN_FIELDS = ("content", "reasoning", "reasoning_content", "refusal", "tool_calls", "function_call")
# Of those, the ones that are an answer. Reasoning alone is not: a reply that thinks until
# max_tokens and stops has given the caller nothing to use (LIMITS L-073).
ANSWER_FIELDS = ("content", "refusal", "tool_calls", "function_call")
DONE = "[DONE]"
# After [DONE], how long to wait for the rest of the body (normally already here) so the
# connection can go back to httpx's pool. A backend that keeps the body open loses it.
DRAIN_S = 0.2


class StreamFailure(Exception):
    """The backend's stream is unusable: an error event, bad data, or an early end."""


def is_answer(name: str, value) -> bool:
    """Whether one field of a message or delta carries part of an answer."""
    if name not in ANSWER_FIELDS or not value:
        return False
    return bool(value.strip()) if isinstance(value, str) else True


def empty_reply_message(backend: str, finish_reason) -> str:
    return (f"Backend '{backend}' finished without an answer (finish_reason: {finish_reason}). "
            "A small max_tokens, or a model that spends it all on reasoning, causes this.")


# No real reply comes near this; it only stops an absurd count from using up a day's budget.
# A fixed ceiling, not the request's hold: backends count tokens slightly differently, so an
# honest count can go a little over what was held.
MAX_TOKEN_COUNT = 10_000_000


def token_count(value) -> int:
    """A usage number from the upstream. It is untrusted, so anything odd counts as 0:
    a string or dict would crash int(), a negative count would cancel out real usage, and
    an absurd one would use up the caller's whole daily budget."""
    # bool is a subclass of int in Python, so True would otherwise pass as 1.
    if not isinstance(value, int) or isinstance(value, bool):
        return 0
    return value if 0 < value <= MAX_TOKEN_COUNT else 0


def estimate_tokens(chars: int) -> int:
    """Rough rule of thumb (about 4 characters per token), used only when usage is missing."""
    return math.ceil(chars / 4)


class UpstreamStream:
    def __init__(self, backend: str, response: httpx.Response, deadline: float):
        self.backend = backend
        self.response = response
        self.deadline = deadline  # event-loop time by which the whole stream must finish
        self.usage: dict | None = None
        self.output_chars = 0
        self.token_chunks = 0
        self.done = False
        self._finish_seen = False
        self.finish_reason: str | None = None
        self.answered = False  # any content, refusal or tool call, not just reasoning
        self._lines = response.aiter_lines()
        self._buffer: list[tuple[str, dict]] = []
        # Set by the router once the stream is handed over: frees the backend's queue slot.
        self.on_close: Callable[[], None] | None = None
        self._closed = False
        self._saw_done = False

    async def _drain(self) -> None:
        """Read what is left after [DONE]: httpx only reuses a connection whose response was
        read to the end. Without this, every streamed call opened a new connection."""
        try:
            async with asyncio.timeout(DRAIN_S):
                async for _ in self._lines:
                    pass
        except (TimeoutError, httpx.HTTPError):
            pass  # the connection is simply not reused

    async def aclose(self) -> None:
        """Close the upstream response and free the queue slot. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._saw_done:
                await self._drain()
            await self.response.aclose()
        finally:
            if self.on_close is not None:
                self.on_close()

    async def _read(self) -> tuple[str, dict, bool] | None:
        """Next chunk as (raw data, parsed, carries a token); None when the stream is complete."""
        async for line in self._lines:
            if not line.startswith("data:"):
                continue  # blank separators, comments, keep-alives
            data = line[5:].strip()
            if data == DONE:
                self._saw_done = True
                break
            try:
                chunk = json.loads(data)
            except ValueError as e:
                raise StreamFailure("non-JSON event") from e
            if not isinstance(chunk, dict) or "error" in chunk:
                raise StreamFailure("error event")
            return data, chunk, self._count(chunk)
        # [DONE] or end of body. Either is only a success if the model said why it stopped.
        if not self._finish_seen:
            raise StreamFailure("stream ended early")
        self.done = True
        return None

    def _count(self, chunk: dict) -> bool:
        if isinstance(chunk.get("usage"), dict):
            self.usage = chunk["usage"]
        has_token = False
        choices = chunk.get("choices") or []
        # Backend output is untrusted: a wrong shape is a broken stream, not a gateway crash.
        if not isinstance(choices, list):
            raise StreamFailure("malformed event")
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason"):
                self._finish_seen = True
                self.finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                raise StreamFailure("malformed event")
            for name in TOKEN_FIELDS:
                value = delta.get(name)
                if value:
                    has_token = True
                    self.answered = self.answered or is_answer(name, value)
                    self.output_chars += len(value if isinstance(value, str) else json.dumps(value))
        self.token_chunks += has_token
        return has_token

    async def read_until_first_token(self) -> None:
        """Buffer events until the first token (or a complete, empty reply)."""
        while True:
            item = await self._read()
            if item is None:
                return
            self._buffer.append(item[:2])
            if item[2]:
                return

    async def chunks(self) -> AsyncIterator[tuple[str, dict]]:
        for buffered in self._buffer:
            yield buffered
        self._buffer = []
        while not self.done:
            # The deadline wraps each read, never a yield: a timeout scope must not span one.
            async with asyncio.timeout_at(self.deadline):
                item = await self._read()
            if item is not None:
                yield item[:2]


class RelaySession:
    def __init__(
        self,
        stream: UpstreamStream,
        prompt_chars: int,
        client_wants_usage: bool,
        on_end: Callable[[str, int, int, bool], None],
    ):
        self.stream = stream
        self.prompt_chars = prompt_chars
        self.client_wants_usage = client_wants_usage
        self.on_end = on_end  # (outcome, prompt_tokens, completion_tokens, estimated)
        self.outcome = "cancelled"  # stays so unless the stream reaches an end of its own
        self._settled = False

    async def events(self) -> AsyncIterator[str]:
        try:
            async for data, chunk in self.stream.chunks():
                # We always ask upstream for usage; hide the usage-only event if the client didn't.
                if not self.client_wants_usage and chunk.get("usage") and not chunk.get("choices"):
                    continue
                yield f"data: {data}\n\n"
            if not self.stream.answered:
                # Only reasoning arrived. Too late to fall back: the client has part of it.
                yield self._fail("empty_reply", empty_reply_message(self.stream.backend, self.stream.finish_reason))
                return
            self.outcome = "completed"
            self.settle()  # before [DONE], so the client's next request sees the new budget
            yield f"data: {DONE}\n\n"
        except (TimeoutError, httpx.TimeoutException):
            yield self._fail("timeout")
        except (StreamFailure, httpx.HTTPError):
            yield self._fail("upstream_error")

    def _fail(self, outcome: str, message: str | None = None) -> str:
        """Too late to fall back: tell the client inside the stream, and send no [DONE]."""
        self.outcome = outcome
        self.settle()
        error = {"type": outcome, "message": message or f"Backend '{self.stream.backend}' failed mid-stream"}
        return f"data: {json.dumps({'error': error})}\n\n"

    def settle(self) -> None:
        """Charge the tokens. Safe to call more than once."""
        if self._settled:
            return
        self._settled = True
        usage = self.stream.usage or {}
        prompt = token_count(usage.get("prompt_tokens"))
        completion = token_count(usage.get("completion_tokens"))
        # An empty reply still ran to its end, so its reported usage is the real cost.
        estimated = self.outcome not in ("completed", "empty_reply") or not usage
        if estimated:
            # Some backends report running totals, so never go below what was reported.
            prompt = max(prompt, estimate_tokens(self.prompt_chars))
            completion = max(completion, self.stream.token_chunks, estimate_tokens(self.stream.output_chars))
        self.on_end(self.outcome, prompt, completion, estimated)

    async def close(self) -> None:
        self.settle()
        await self.stream.aclose()
