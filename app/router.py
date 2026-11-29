"""Routes a chat request through the configured backends in priority order.

Fallback policy:
  - connection error, timeout, HTTP 429 or 5xx  -> try the next backend
  - 2xx whose body is not a JSON object        -> try the next backend ("bad_response")
  - any other 4xx (bad request, auth)          -> stop; the request itself is wrong

Streaming follows the same policy, but only until the first token arrives. After that
the client has part of one model's answer, so switching backends would splice two
different replies together; a later failure is reported inside the stream instead.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import httpx

from . import metrics
from .config import BackendConfig
from .streaming import StreamFailure, UpstreamStream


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
    stream: UpstreamStream | None = None  # set when a stream started; the caller must close it

    @property
    def fell_back(self) -> bool:
        return len(self.attempts) > 1 and self.backend is not None


def _retryable(status: int) -> bool:
    return status == 429 or status >= 500


def _error_body(resp: httpx.Response) -> dict:
    try:
        return resp.json()
    except ValueError:
        return {"error": {"type": "upstream_error", "message": resp.text[:500]}}


def _unavailable(backend: str, outcome: str) -> dict:
    return {
        "error": {
            "type": "upstream_unavailable",
            "message": f"Backend '{backend}' failed ({outcome}); no backend left",
        }
    }


def _request_parts(backend: BackendConfig, payload: dict, stream: bool) -> dict:
    # extra_body first, so it can never override the model or the streaming mode.
    body = {**payload, **backend.extra_body, "model": backend.model, "stream": stream}
    headers = {"Content-Type": "application/json"}
    if backend.api_key:
        headers["Authorization"] = f"Bearer {backend.api_key}"
    return {
        "url": f"{backend.base_url}/chat/completions",
        "json": body,
        "headers": headers,
        # The total deadline is enforced with asyncio; httpx only needs its own connect limit.
        "timeout": httpx.Timeout(backend.timeout_s, connect=backend.connect_timeout_s),
    }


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
            started = time.perf_counter()
            data: dict | None = None
            try:
                async with asyncio.timeout(backend.timeout_s):
                    resp = await self.client.post(**_request_parts(backend, payload, stream=False))
            except (httpx.TimeoutException, TimeoutError):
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

            if data is not None:  # set only when the reply is a usable JSON object
                return RouteResult(200, data, backend.name, attempts)

            if outcome.startswith("http_") and not _retryable(status):
                # The caller's request is at fault; another backend won't help.
                return RouteResult(status, _error_body(resp), None, attempts)

            last_status = 502 if status >= 500 else status
            last_error = _unavailable(backend.name, outcome)

        return RouteResult(last_status, last_error, None, attempts)

    async def open_stream(self, payload: dict) -> RouteResult:
        """Try backends until one produces a first token. On success `result.stream` is set."""
        attempts: list[Attempt] = []
        last_error: dict = {"error": {"type": "no_backend", "message": "No backend available"}}
        last_status = 503

        for backend in self.backends:
            started = time.perf_counter()
            deadline = asyncio.get_running_loop().time() + backend.timeout_s
            first_limit = min(backend.first_token_timeout_s or backend.timeout_s, backend.timeout_s)
            resp = stream = None
            error_body = None
            try:
                async with asyncio.timeout(first_limit):
                    parts = _request_parts(backend, payload, stream=True)
                    resp = await self.client.send(self.client.build_request("POST", **parts), stream=True)
                    if resp.status_code >= 400:
                        outcome, status = f"http_{resp.status_code}", resp.status_code
                        if not _retryable(status):
                            await resp.aread()
                            error_body = _error_body(resp)
                    else:
                        stream = UpstreamStream(backend.name, resp, deadline)
                        await stream.read_until_first_token()
                        outcome, status = "ok", 200
            except (httpx.TimeoutException, TimeoutError):
                outcome, status = "timeout", 504
            except httpx.TransportError:
                outcome, status = "connect_error", 502
            except (StreamFailure, httpx.HTTPError):
                outcome, status = "bad_stream", 502
            except BaseException:  # cancelled: don't leave the upstream connection open
                if resp is not None:
                    await resp.aclose()
                raise

            elapsed = time.perf_counter() - started
            attempts.append(Attempt(backend.name, outcome, round(elapsed * 1000, 1)))
            # No latency for streams here: LATENCY means a whole reply, FIRST_TOKEN covers this.
            metrics.observe_attempt(backend.name, outcome, None)

            if outcome == "ok":
                metrics.FIRST_TOKEN.labels(backend.name).observe(elapsed)
                return RouteResult(200, {}, backend.name, attempts, stream)

            if resp is not None:
                await resp.aclose()
            if error_body is not None:
                return RouteResult(status, error_body, None, attempts)

            last_status = 502 if status >= 500 else status
            last_error = _unavailable(backend.name, outcome)

        return RouteResult(last_status, last_error, None, attempts)
