"""Prometheus metrics, exposed at /metrics."""
from prometheus_client import Counter, Gauge, Histogram

ATTEMPTS = Counter(
    "tokengate_backend_attempts_total",
    "Calls to each backend by outcome",
    ["backend", "outcome"],
)
LATENCY = Histogram(
    "tokengate_backend_latency_seconds",
    "Latency of successful backend calls",
    ["backend"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
)
REQUESTS = Counter(
    "tokengate_requests_total",
    "Gateway requests by key and final status",
    ["key", "status"],
)
FALLBACKS = Counter(
    "tokengate_fallbacks_total",
    "Requests served by a backend other than the first one tried",
)
TOKENS = Counter(
    "tokengate_tokens_total",
    "Tokens used, from upstream usage fields",
    ["key", "backend", "kind"],
)
COST = Counter(
    "tokengate_cost_inr_total",
    "Spend in INR, from the answering backend's prices and its reported usage",
    ["key", "backend"],
)
CALL_LOG = Counter(
    "tokengate_call_log_rows_total",
    "Request log lines sent to the call log table: written, failed (database error), dropped (queue full) "
    "or lost (still unwritten when shutdown gave up)",
    ["outcome"],
)
FIRST_TOKEN = Histogram(
    "tokengate_first_token_seconds",
    "Streaming: time from calling a backend to its first token",
    ["backend"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64),
)
STREAMS = Counter(
    "tokengate_streams_total",
    "Streams that reached the client, by how they ended",
    ["backend", "outcome"],  # completed | upstream_error | timeout | cancelled
)
ESTIMATED_USAGE = Counter(
    "tokengate_estimated_usage_total",
    "Streams charged from an estimate because the backend sent no usage",
    ["backend"],
)

BREAKER_STATE = Gauge(
    "tokengate_breaker_state",
    "Circuit breaker per backend: 0 closed, 1 open, 2 half-open",
    ["backend"],
)
IN_FLIGHT = Gauge(
    "tokengate_in_flight",
    "Calls to each backend in progress (a stream counts until it closes)",
    ["backend"],
)


def observe_attempt(backend: str, outcome: str, latency_ms: float | None) -> None:
    ATTEMPTS.labels(backend=backend, outcome=outcome).inc()
    if outcome == "ok" and latency_ms is not None:
        LATENCY.labels(backend=backend).observe(latency_ms / 1000)
