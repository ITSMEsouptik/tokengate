"""Routes a chat request through the configured backends in priority order.

Fallback policy:
  - connection error, timeout, HTTP 429 or 5xx  -> try the next backend
  - 2xx whose body is not a JSON object        -> try the next backend ("bad_response")
  - any other 4xx (bad request, auth)          -> stop; the request itself is wrong
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import httpx

from .config import BackendConfig
from . import metrics


@dataclass
class Attempt:
    backend: str
    outcome: str  # "ok" | "timeout" | "connect_error" | "bad_response" | "http_<code>"
    latency_ms: float


@dataclass
class RouteResult:
    status_code: int
    body: dict
    backend: str | None
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def fell_back(self) -> bool:
        return len(self.attempts) > 1 and self.backend is not None


def _retryable(status: int) -> bool:
    return status == 429 or status >= 500


def _json_object(resp: httpx.Response) -> dict | None:
    """The response body if it is a JSON object, else None."""
    try:
        data = resp.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


class Router:
    def __init__(self, backends: list[BackendConfig], client: httpx.AsyncClient):
        self.backends = backends
        self.client = client

    async def chat(self, payload: dict) -> RouteResult:
        attempts: list[Attempt] = []
        last_error: dict = {"error": {"type": "no_backend", "message": "No backend available"}}
        last_status = 503

        for backend in self.backends:
            body = {**payload, "model": backend.model, "stream": False}
            headers = {"Content-Type": "application/json"}
            if backend.api_key:
                headers["Authorization"] = f"Bearer {backend.api_key}"
            started = time.perf_counter()
            try:
                resp = await self.client.post(
                    f"{backend.base_url}/chat/completions",
                    json=body,
                    headers=headers,
                    timeout=backend.timeout_s,
                )
            except httpx.TimeoutException:
                outcome, status = "timeout", 504
            except httpx.TransportError:
                outcome, status = "connect_error", 502
            else:
                status = resp.status_code
                outcome = "ok" if status < 400 else f"http_{status}"
                if outcome == "ok":
                    data = _json_object(resp)
                    if data is None:
                        # A success we cannot read is the backend's fault, not the
                        # caller's, so treat it like a 5xx and try the next backend.
                        outcome, status = "bad_response", 502
            latency_ms = (time.perf_counter() - started) * 1000
            attempts.append(Attempt(backend.name, outcome, round(latency_ms, 1)))
            metrics.observe_attempt(backend.name, outcome, latency_ms)

            if outcome == "ok":
                return RouteResult(200, data, backend.name, attempts)

            if outcome.startswith("http_") and not _retryable(status):
                # The caller's request is at fault; another backend won't help.
                try:
                    err = resp.json()
                except ValueError:
                    err = {"error": {"type": "upstream_error", "message": resp.text[:500]}}
                return RouteResult(status, err, None, attempts)

            last_status = 502 if status >= 500 else status
            last_error = {
                "error": {
                    "type": "upstream_unavailable",
                    "message": f"Backend '{backend.name}' failed ({outcome}); no backend left",
                }
            }

        return RouteResult(last_status, last_error, None, attempts)
