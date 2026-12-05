"""One structured log line per request, written when the request is finished.

A line is JSON, so log tools can filter on any field. It never holds prompt text,
replies, API keys (only the key's policy name) or client IP addresses.
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

Sink = Callable[[str], None]

# Short and plain: the ID is echoed into our logs and response headers, so a caller
# must not be able to inject newlines, quotes or megabytes through it.
_SAFE_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
# A tag groups calls by what they were for (`brain.s0.research`). Same rule as the ID,
# plus `:` and `/` for namespaces; anything else is refused, never cleaned up.
_SAFE_TAG = re.compile(r"[A-Za-z0-9._:/-]{1,64}")


def request_id(incoming: str | None) -> str:
    """Reuse the caller's X-Request-ID so one call can be followed across services; else make one."""
    if incoming and _SAFE_ID.fullmatch(incoming):
        return incoming
    return uuid.uuid4().hex


# W3C Trace Context: version-traceid-parentid-flags, lowercase hex. A version we don't
# know (not 00, never ff) may append fields after the fourth.
_TRACEPARENT = re.compile(r"([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(-.*)?")


def trace_id(traceparent: str | None) -> str | None:
    """The trace ID from a caller's `traceparent`, or None.

    An invalid header is ignored, not refused: the spec says to carry on untraced,
    and tracing must never be the reason a call fails.
    """
    m = _TRACEPARENT.fullmatch(traceparent or "")
    if not m:
        return None
    version, trace, parent, _, rest = m.groups()
    if version == "ff" or (version == "00" and rest) or trace == "0" * 32 or parent == "0" * 16:
        return None
    return trace


def valid_tag(tag: str) -> bool:
    return _SAFE_TAG.fullmatch(tag) is not None


def stdout_sink() -> Sink:
    """Production sink: one line per request on stdout, where container platforms collect logs."""
    logger = logging.getLogger("tokengate.requests")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False  # don't print it a second time through the root logger
    return logger.info


@dataclass
class RequestLog:
    request_id: str
    path: str
    stream: bool = False
    key: str | None = None  # policy name, never the key itself
    tag: str | None = None  # the caller's X-TG-Tag, e.g. "brain.s0.research"
    trace_id: str | None = None  # from the caller's W3C traceparent, to join their trace
    model: str | None = None  # as requested by the client
    route: str | None = None  # the route the model name picked
    status: int | None = None
    error: str | None = None  # the error "type" we returned, e.g. "rate_limited"
    backend: str | None = None
    fell_back: bool = False
    route_used: str | None = None  # kind of backend that answered: local | hosted
    fallback_reason: str | None = None  # outcome of the first backend when it was skipped
    max_tokens_capped: int | None = None  # the key's cap, when it lowered the request's
    dropped_params: list[str] | None = None  # request fields removed for the backend that answered
    attempts: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usage_estimated: bool = False
    cost_inr: float = 0.0  # from the answering backend's prices and the usage above
    budget_skipped: list[str] | None = None  # left out: their worst case didn't fit the budget
    stream_outcome: str | None = None  # completed | upstream_error | timeout | cancelled
    ttft_ms: float | None = None  # streams: request start to first token, fallbacks included
    latency_ms: float | None = None
    _started: float = field(default_factory=time.perf_counter, repr=False)
    # Headers passed on to a backend that is another TokenGate (chain-through). Not logged.
    _forward: dict = field(default_factory=dict, repr=False)
    _written: bool = field(default=False, repr=False)

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._started) * 1000, 1)

    def write(self, sink: Sink) -> None:
        """Write the line. Safe to call more than once: only the first call writes."""
        if self._written:
            return
        self._written = True
        self.latency_ms = self.elapsed_ms()
        fields = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        sink(json.dumps({"event": "request", **fields}))
