"""Sends a chat request through a route's backends in order (the chain comes from config).

Fallback policy:
  - connection error, timeout, HTTP 429 or 5xx  -> try the next backend
  - HTTP 401 or 403 (our provider key refused)  -> try the next backend ("auth_rejected")
  - 2xx whose body is not a JSON object        -> try the next backend ("bad_response")
  - any other 4xx (bad request)                -> stop; the request itself is wrong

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
from .breaker import BackendHealth
from .config import BackendConfig
from .streaming import StreamFailure, UpstreamStream, empty_reply_message, is_answer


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
    retry_after: int | None = None  # set when every backend was skipped
    dropped_params: list[str] = field(default_factory=list)  # removed for the backend that answered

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


# The backend refused the key *we* sent. Passing its 401 on would tell the caller their key
# is wrong; it's the gateway's configuration (LIMITS L-002).
AUTH_REJECTED = (401, 403)


def _misconfigured(backend: str, others: str = "") -> dict:
    # The provider's own message is not passed on: it describes the gateway's account.
    message = (f"TokenGate could not authenticate with backend '{backend}': its provider key is "
               "missing or wrong. This is a gateway configuration problem, not your API key.")
    if others:
        message += f" Other backends also failed: {others}."
    return {"error": {"type": "gateway_misconfigured", "message": message}}


def _failed(status: int, error: dict, attempts: list[Attempt]) -> RouteResult:
    """Every backend failed. A refused key is named even if a later backend failed some
    other way: it is the one fault only the operator can fix, and it won't heal."""
    rejected = [a.backend for a in attempts if a.outcome == "auth_rejected"]
    if rejected:
        others = ", ".join(f"'{a.backend}' ({a.outcome})" for a in attempts if a.backend != rejected[0])
        return RouteResult(502, _misconfigured(rejected[0], others), None, attempts)
    return RouteResult(status, error, None, attempts)


def _last_error(backend: str, outcome: str, finish_reason=None) -> dict:
    if outcome == "auth_rejected":
        return _misconfigured(backend)
    if outcome == "empty_reply":
        return _empty(backend, finish_reason)
    return _unavailable(backend, outcome)


def _unavailable(backend: str, outcome: str) -> dict:
    return {
        "error": {
            "type": "upstream_unavailable",
            "message": f"Backend '{backend}' failed ({outcome}); no backend left",
        }
    }


def _finish_reason(data: dict):
    choices = data.get("choices")
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    return first.get("finish_reason")


def _has_answer(data: dict) -> bool:
    """Whether any choice carries content, a refusal or a tool call (LIMITS L-073)."""
    choices = data.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if isinstance(message, dict) and any(is_answer(k, v) for k, v in message.items()):
            return True
    return False


def _empty(backend: str, finish_reason) -> dict:
    message = empty_reply_message(backend, finish_reason) + " No backend left."
    return {"error": {"type": "empty_reply", "message": message}}


def _dropped(backend: BackendConfig, payload: dict) -> list[str]:
    """The request fields this backend refuses, in config order."""
    return [p for p in backend.drop_params if p in payload]


def _request_parts(backend: BackendConfig, payload: dict, stream: bool, context: dict | None = None) -> dict:
    # Drop refused fields from the caller's request only: the operator's extra_body is
    # deliberate config and still applies. extra_body comes before model and stream, so
    # it can never override them.
    sent = {k: v for k, v in payload.items() if k not in backend.drop_params}
    body = {**sent, **backend.extra_body, "model": backend.model, "stream": stream}
    headers = {"Content-Type": "application/json"}
    if backend.api_key:
        headers["Authorization"] = f"Bearer {backend.api_key}"
    if backend.tokengate and context:
        # Only another TokenGate gets the caller's context: tag and trace reach its call log.
        headers.update(context)
    return {
        "url": f"{backend.base_url}/chat/completions",
        "json": body,
        "headers": headers,
        # The total deadline is enforced with asyncio; httpx only needs its own connect limit.
        "timeout": httpx.Timeout(backend.timeout_s, connect=backend.connect_timeout_s),
    }


def _budget_refusal(backend: BackendConfig, resp: httpx.Response) -> dict | None:
    """The body of an upstream TokenGate's budget 429, or None for any other reply.

    Only a backend marked as a TokenGate speaks for a budget: from a provider, a 429
    shaped like ours is still a rate limit.
    """
    if not backend.tokengate or resp.status_code != 429:
        return None
    body = _json_object(resp)
    error = body.get("error") if body else None
    return body if isinstance(error, dict) and error.get("type") == "budget_exhausted" else None


def _all_skipped(attempts: list[Attempt], skipped: list[BackendHealth]) -> RouteResult:
    # No backend was called, so 503 ("try later"), not 502; Retry-After says when the
    # first skipped backend may be tried again.
    message = "No backend available: every backend in the route is skipped (breaker open or queue full)"
    body = {"error": {"type": "upstream_unavailable", "message": message}}
    return RouteResult(503, body, None, attempts, retry_after=min(h.retry_after() for h in skipped))


def _json_object(resp: httpx.Response) -> dict | None:
    """The response body if it is a JSON object, else None."""
    try:
        data = resp.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


class Router:
    def __init__(self, client: httpx.AsyncClient, health: dict[str, BackendHealth]):
        self.client = client
        self.health = health  # backend name -> breaker and in-flight count

    async def _skip(
        self, backend: BackendConfig, attempts: list[Attempt]
    ) -> tuple[BackendHealth, str | None, bool]:
        """Ask the backend's health whether to call it; a skip is recorded as an attempt.

        A full backend with queue_wait_s makes the call wait for a free slot first.
        """
        health = self.health[backend.name]
        skip, trial = health.admit()
        if skip == "queue_full" and backend.queue_wait_s > 0:
            deadline = asyncio.get_running_loop().time() + backend.queue_wait_s
            while skip == "queue_full" and await health.wait_for_slot(deadline):
                skip, trial = health.admit()  # may be breaker_open now, or lost to another caller
        if skip:
            attempts.append(Attempt(backend.name, skip, 0.0))
            metrics.observe_attempt(backend.name, skip, None)
        return health, skip, trial

    async def chat(self, payload: dict, chain: list[BackendConfig], context: dict | None = None) -> RouteResult:
        attempts: list[Attempt] = []
        last_error: dict = {"error": {"type": "no_backend", "message": "No backend available"}}
        last_status = 503

        skipped: list[BackendHealth] = []
        for backend in chain:
            health, skip, trial = await self._skip(backend, attempts)
            if skip:
                skipped.append(health)
                continue
            started = time.perf_counter()
            data: dict | None = None
            finish = None  # finish_reason of an empty reply, for the error message
            refusal: dict | None = None  # an upstream TokenGate's budget 429
            try:
                async with asyncio.timeout(backend.timeout_s):
                    resp = await self.client.post(**_request_parts(backend, payload, False, context))
            except (httpx.TimeoutException, TimeoutError):
                outcome, status = "timeout", 504
            except httpx.TransportError:
                outcome, status = "connect_error", 502
            except BaseException:  # cancelled: says nothing about the backend, but frees its slot
                health.record("cancelled", trial)
                health.release()
                raise
            else:
                status = resp.status_code
                outcome = "ok" if status < 400 else f"http_{status}"
                refusal = _budget_refusal(backend, resp)
                if refusal is not None:
                    # The upstream gateway's budget said no: an answer, not a broken backend.
                    outcome = "budget_exhausted"
                if status in AUTH_REJECTED:
                    outcome, status = "auth_rejected", 502
                if outcome == "ok":
                    data = _json_object(resp)
                    if data is None:
                        # A success we cannot read is the backend's fault, not the
                        # caller's, so treat it like a 5xx and try the next backend.
                        outcome, status = "bad_response", 502
                    elif not _has_answer(data):
                        # Finished without an answer: try the next backend. Not a breaker
                        # failure (the backend is up; often the caller's max_tokens is small).
                        outcome, status, finish = "empty_reply", 502, _finish_reason(data)
                        data = None
            latency_ms = (time.perf_counter() - started) * 1000
            attempts.append(Attempt(backend.name, outcome, round(latency_ms, 1)))
            metrics.observe_attempt(backend.name, outcome, latency_ms)
            health.record(outcome, trial)
            health.release()

            if data is not None:  # set only when the reply is a usable JSON object
                return RouteResult(200, data, backend.name, attempts,
                                   dropped_params=_dropped(backend, payload))

            if outcome.startswith("http_") and not _retryable(status):
                # The caller's request is at fault; another backend won't help.
                return RouteResult(status, _error_body(resp), None, attempts)

            last_status = 502 if status >= 500 else status
            last_error = refusal if refusal is not None else _last_error(backend.name, outcome, finish)

        if skipped and len(skipped) == len(attempts):
            return _all_skipped(attempts, skipped)
        return _failed(last_status, last_error, attempts)

    async def open_stream(
        self, payload: dict, chain: list[BackendConfig], context: dict | None = None
    ) -> RouteResult:
        """Try backends until one produces a first token. On success `result.stream` is set."""
        attempts: list[Attempt] = []
        last_error: dict = {"error": {"type": "no_backend", "message": "No backend available"}}
        last_status = 503

        skipped: list[BackendHealth] = []
        for backend in chain:
            health, skip, trial = await self._skip(backend, attempts)
            if skip:
                skipped.append(health)
                continue
            started = time.perf_counter()
            deadline = asyncio.get_running_loop().time() + backend.timeout_s
            first_limit = min(backend.first_token_timeout_s or backend.timeout_s, backend.timeout_s)
            resp = stream = None
            error_body = None
            refusal: dict | None = None  # an upstream TokenGate's budget 429
            try:
                async with asyncio.timeout(first_limit):
                    parts = _request_parts(backend, payload, True, context)
                    resp = await self.client.send(self.client.build_request("POST", **parts), stream=True)
                    if resp.status_code in AUTH_REJECTED:
                        outcome, status = "auth_rejected", 502
                    elif resp.status_code >= 400:
                        outcome, status = f"http_{resp.status_code}", resp.status_code
                        if backend.tokengate and status == 429:
                            await resp.aread()
                            refusal = _budget_refusal(backend, resp)
                            if refusal is not None:
                                outcome = "budget_exhausted"
                        if not _retryable(status):
                            await resp.aread()
                            error_body = _error_body(resp)
                    else:
                        stream = UpstreamStream(backend.name, resp, deadline)
                        await stream.read_until_first_token()
                        if stream.done and not stream.answered:
                            # Ended before any token: nothing sent yet, so fall back.
                            outcome, status = "empty_reply", 502
                        else:
                            outcome, status = "ok", 200
            except (httpx.TimeoutException, TimeoutError):
                outcome, status = "timeout", 504
            except httpx.TransportError:
                outcome, status = "connect_error", 502
            except (StreamFailure, httpx.HTTPError):
                outcome, status = "bad_stream", 502
            except BaseException:  # cancelled: don't leave the upstream connection open
                health.record("cancelled", trial)
                try:
                    if resp is not None:
                        await resp.aclose()
                finally:
                    health.release()
                raise

            elapsed = time.perf_counter() - started
            attempts.append(Attempt(backend.name, outcome, round(elapsed * 1000, 1)))
            # No latency for streams here: LATENCY means a whole reply, FIRST_TOKEN covers this.
            metrics.observe_attempt(backend.name, outcome, None)

            health.record(outcome, trial)
            if outcome == "ok":
                metrics.FIRST_TOKEN.labels(backend.name).observe(elapsed)
                assert stream is not None
                stream.on_close = health.release  # the slot is held until the stream closes
                return RouteResult(200, {}, backend.name, attempts, stream,
                                   dropped_params=_dropped(backend, payload))

            try:
                if resp is not None:
                    await resp.aclose()
            finally:
                health.release()
            if error_body is not None:
                return RouteResult(status, error_body, None, attempts)

            last_status = 502 if status >= 500 else status
            finish = stream.finish_reason if stream else None
            last_error = refusal if refusal is not None else _last_error(backend.name, outcome, finish)

        if skipped and len(skipped) == len(attempts):
            return _all_skipped(attempts, skipped)
        return _failed(last_status, last_error, attempts)
