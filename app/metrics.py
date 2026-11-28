"""Prometheus metrics, exposed at /metrics."""
from prometheus_client import Counter, Histogram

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


def observe_attempt(backend: str, outcome: str, latency_ms: float) -> None:
    ATTEMPTS.labels(backend=backend, outcome=outcome).inc()
    if outcome == "ok":
        LATENCY.labels(backend=backend).observe(latency_ms / 1000)
