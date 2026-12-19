"""TokenGate: an OpenAI-compatible LLM gateway with fallback, keys, limits and metrics."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics
from .breaker import BackendHealth
from .calllog import CallLog, PostgresWriter, Writer
from .config import KINDS, BackendConfig, KeyPolicy, Settings, load_settings
from .limits import DailyBudget, MonthlyBudget, Reservation, SlidingWindowLimiter, reserve_hosted
from .requestlog import RequestLog, Sink, request_id, stdout_sink, trace_id, valid_tag
from .router import Router, RouteResult
from .streaming import RelaySession, token_count

STATIC = Path(__file__).parent / "static"
DEMO_MAX_TOKENS = 400
CAP_FIELDS = ("max_tokens", "max_completion_tokens")
# X-TG-Route values and the backend kinds each one keeps. It only narrows a route's chain.
ROUTE_CHOICES = {"auto": KINDS, "local": ("local",), "hosted": ("hosted",)}
# Seconds between attempts to rebuild the budget from the call log while the database is down.
RESTORE_RETRY_S = 5.0
# A call that needs a hosted backend, arriving while the budget is still being restored (the first
# call after a scale-to-zero cold start), waits this long for it before being refused.
RESTORE_WAIT_S = 20.0
# /readyz probes each local backend with GET <base_url>/models; it must answer within this.
PROBE_TIMEOUT_S = 2.0
logger = logging.getLogger("tokengate")


def _error(status: int, type_: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"type": type_, "message": message}}, status_code=status, headers=headers)


class _RelayResponse(StreamingResponse):
    """Closes the session however the response ends, even if the client left before the first byte."""

    def __init__(self, session: RelaySession, headers: dict):
        super().__init__(session.events(), media_type="text/event-stream", headers=headers)
        self.session = session

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.session.close()


# Prompt tokens held per attached image. Hosted models bill images by size; Anthropic
# scales large ones down to about 1,600 tokens. Held against the budget, not the length limit.
IMAGE_TOKENS = 1_600


def _prompt_chars(messages: list) -> int:
    """Characters of prompt text: string contents and the text parts of list contents.

    Other parts (images) count 0: their base64 data is not text, and counting it refused
    every request with an image as "Prompt too long".
    """
    total = 0
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            total += sum(len(p["text"]) for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
        elif content is not None:
            total += len(str(content))
    return total


def _images(messages: list) -> int:
    return sum(
        1
        for m in messages if isinstance(m, dict) and isinstance(m.get("content"), list)
        for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url"
    )


def _gateway_headers(info: dict) -> dict:
    headers = {}
    if info.get("backend"):
        headers["X-TokenGate-Backend"] = info["backend"]
        headers["X-TokenGate-Fallback"] = str(info["fell_back"]).lower()
        headers["X-TG-Route-Used"] = info["route_used"]
        if info.get("fallback_reason"):
            headers["X-TG-Fallback-Reason"] = info["fallback_reason"]
        if "cost_inr" in info:
            headers["X-TG-Cost-INR"] = f"{info['cost_inr']:.6f}"
        if info.get("max_tokens_capped"):
            headers["X-TG-Max-Tokens-Capped"] = str(info["max_tokens_capped"])
        if info.get("dropped_params"):
            # Silent changes to a request are surprises; say what the backend never saw.
            headers["X-TG-Dropped-Params"] = ", ".join(info["dropped_params"])
    if "retry_after" in info:
        headers["Retry-After"] = str(info["retry_after"])
    return headers


def _error_type(response: Response) -> str | None:
    """The error "type" in a JSON error body, for the request log."""
    try:
        return json.loads(bytes(response.body))["error"]["type"]  # body may be a memoryview
    except (ValueError, KeyError, TypeError):
        return None  # not JSON, or an upstream error body without a type


def _requested_model(payload: dict) -> str | None:
    model = payload.get("model")
    return model[:100] if isinstance(model, str) else None


def _positive_int(value) -> bool:
    # bool is a subclass of int in Python, so True would otherwise pass as 1.
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def client_ip(request: Request, hops: int) -> str:
    """The visitor's IP, believing X-Forwarded-For only as far as our own `hops` proxies."""
    peer = request.client.host if request.client else "?"
    if hops <= 0:
        # No proxy of ours in front: anyone can write X-Forwarded-For, so ignore it.
        return peer
    # Each proxy appends the address it received the request from, so only the last
    # `hops` entries were written by proxies we trust; anything left of them is
    # client-controlled. Repeated headers form one comma-separated list.
    raw = ",".join(request.headers.getlist("x-forwarded-for"))
    entries = [e.strip() for e in raw.split(",") if e.strip()]
    if len(entries) < hops:
        # Fewer entries than proxies: the request skipped part of the chain (or the
        # setting is wrong), so even the leftmost entry may be forged. The peer cannot
        # be forged; worst case these requests share one bucket and are limited too
        # much, which beats letting a client choose its own rate-limit key.
        return peer
    return entries[-hops]


def create_app(
    settings: Settings | None = None, client: httpx.AsyncClient | None = None, log_sink: Sink | None = None,
    call_log_writer: Writer | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    stdout = log_sink or stdout_sink()
    if call_log_writer is None and settings.database_url:
        call_log_writer = PostgresWriter(settings.database_url)
    call_log = CallLog(call_log_writer, settings.call_log_queue) if call_log_writer else None
    # Set once today's spend has been read back from the call log (L-022). With no call
    # log there is nothing to read, so it starts set.
    budget_restored = asyncio.Event()
    if call_log_writer is None:
        budget_restored.set()

    def sink(line: str) -> None:
        stdout(line)
        if call_log is not None:
            call_log.offer(line)  # never waits: the database is written off the request path
    key_limiter = SlidingWindowLimiter()
    ip_limiter = SlidingWindowLimiter()
    budget = DailyBudget()
    monthly = MonthlyBudget(settings.monthly_inr)  # shared by every key, hosted spend only
    if monthly.enabled and call_log_writer is not None and not hasattr(call_log_writer, "hosted_spend_since"):
        # No unfiltered fallback: summing every key's spend would count priced local calls.
        raise TypeError("MONTHLY_INR needs a call log writer with hosted_spend_since()")
    backend_of = {b.name: b for b in settings.backends}
    chains = settings.chains()  # route name -> backends, TG_MODE already applied
    configured = settings.chains(apply_mode=False)  # as written in ROUTES, for telling errors apart
    kind_of = {b.name: b.kind for b in settings.backends}
    health = {
        b.name: BackendHealth(b.name, b.breaker_failures, b.breaker_cooldown_s, b.max_in_flight)
        for b in settings.backends
    }
    state: dict = {"client": client}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        owns_client = state["client"] is None
        if owns_client:
            state["client"] = httpx.AsyncClient()
        state["router"] = Router(state["client"], health)
        restoring = None
        if call_log is not None:
            call_log.start()
            restoring = asyncio.create_task(restore_budget())
        yield
        if restoring is not None:
            restoring.cancel()
        if call_log is not None:
            await call_log.close()
        if owns_client:
            await state["client"].aclose()

    # With the docs off, FastAPI serves none of /docs, /redoc and /openapi.json.
    docs: dict[str, Any] = {} if settings.docs_enabled else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="TokenGate", version="0.2.0", lifespan=lifespan, **docs)
    app.state.call_log = call_log
    app.state.budget_restored = budget_restored
    app.state.daily_budget = budget
    app.state.monthly_budget = monthly

    async def restore_budget() -> None:
        """Add each key's spend so far today (UTC), read from the call log, to the budget.

        Retried until the database answers. Until then `afford` treats every budget as
        empty: hosted backends are skipped, free local ones still answer.
        """
        assert call_log_writer is not None
        while True:
            since = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
            try:
                spent = await call_log_writer.spent_today(since)
                month = 0.0
                if monthly.enabled:
                    # Same task, same retry: hosted calls wait until both are known.
                    month = float(await call_log_writer.hosted_spend_since(since.replace(day=1)))
            except Exception:
                logger.exception("budget restore from the call log failed; retrying")
                await asyncio.sleep(RESTORE_RETRY_S)
                continue
            if datetime.now(UTC).date() != since.date():
                # The answer is for a day that ended while the query ran: charging it to
                # the new day would take yesterday's spend from today's budget. Ask again.
                continue
            # Nothing hosted has run in this process yet, so nothing is counted twice.
            # Filed under the day and month that were asked about, not whatever the clock says now.
            for name, amount in spent.items():
                budget.add(name, amount, since.date().isoformat())
            monthly.add(month, (since.year, since.month))
            budget_restored.set()
            return

    def find_policy(auth_header: str | None) -> KeyPolicy | None:
        if not auth_header or not auth_header.startswith("Bearer "):
            return None
        presented = auth_header.removeprefix("Bearer ").strip()
        for key, policy in settings.keys.items():
            if hmac.compare_digest(presented.encode(), key.encode()):
                return policy
        return None

    def pick_chain(
        payload: dict, route_header: str | None, log: RequestLog
    ) -> tuple[tuple[int, dict, dict] | None, list[BackendConfig]]:
        """The backends to try for this request: (refusal or None, chain).

        Runs before the rate limit and the budget hold, so a refused route costs nothing.
        """
        def refuse(status: int, type_: str, message: str):
            return (status, {"error": {"type": type_, "message": message}}, {}), []

        model = payload.get("model")
        if model is not None and not isinstance(model, str):
            return refuse(400, "invalid_request", "'model' must be a string")
        # Without ROUTES, every model name uses the one chain (the behaviour before routes).
        route = model if settings.routes and model is not None else settings.default_route
        if route not in chains:
            return refuse(404, "model_not_found", f"Model '{route[:100]}' is not a configured route")
        log.route = route
        choice = (route_header or "auto").strip().lower()
        if choice not in ROUTE_CHOICES:
            return refuse(400, "invalid_request", "X-TG-Route must be auto, local or hosted")
        wanted = ROUTE_CHOICES[choice]
        # Two different "nothing to try" cases. Check against the route as written first:
        # asking for a kind the route never has is the caller's mistake on any deployment.
        if not any(b.kind in wanted for b in configured[route]):
            return refuse(400, "route_not_allowed", f"Route '{route}' has no {choice} backend")
        chain = [b for b in chains[route] if b.kind in wanted]
        if not chain:
            # The route has one, but TG_MODE removed it: a limit of this deployment (the same
            # request works on the PC), not the caller's mistake.
            kind = "" if choice == "auto" else f"{choice} "
            message = f"Route '{route}' has no {kind}backend when TG_MODE is {settings.mode}"
            return refuse(503, "no_backend_for_route", message)
        return None, chain

    def admit(
        policy: KeyPolicy, payload: dict, log: RequestLog
    ) -> tuple[tuple[int, dict, dict] | None, dict, tuple[int, int]]:
        """Validation, completion cap and RPM.

        Returns (refusal or None, the payload to send upstream, the request's worst case
        in tokens as (prompt, completion)). `afford` prices it per backend.
        """
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            message = "'messages' must be a non-empty list"
            return (400, {"error": {"type": "invalid_request", "message": message}}, {}), payload, (0, 0)
        prompt_chars = _prompt_chars(messages)
        if prompt_chars > settings.max_prompt_chars:
            return (400, {"error": {"type": "invalid_request", "message": "Prompt too long"}}, {}), payload, (0, 0)
        # Some OpenAI-style clients send null for "not set": drop it so the default applies.
        payload = {k: v for k, v in payload.items() if not (k in CAP_FIELDS and v is None)}
        for name in CAP_FIELDS:
            if name in payload and not _positive_int(payload[name]):
                message = f"'{name}' must be a positive integer"
                return (400, {"error": {"type": "invalid_request", "message": message}}, {}), payload, (0, 0)
        if policy.max_tokens is not None and any(payload.get(n, 0) > policy.max_tokens for n in CAP_FIELDS):
            # Lowered, not refused: a client with a fixed max_tokens keeps working. The
            # reply says so (X-TG-Max-Tokens-Capped), so the change is never silent.
            payload = {**payload, **{n: policy.max_tokens for n in CAP_FIELDS if payload.get(n, 0) > policy.max_tokens}}
            log.max_tokens_capped = policy.max_tokens
        caps = [payload[name] for name in CAP_FIELDS if name in payload]
        if not caps:
            # Always send a cap upstream: without one the worst case is unbounded
            # and the budget reservation would mean nothing.
            default = min(settings.default_max_tokens, policy.max_tokens or settings.default_max_tokens)
            payload = {**payload, "max_tokens": default}
            caps = [default]

        if not key_limiter.allow(policy.name, policy.rpm):
            refusal = 429, {"error": {"type": "rate_limited", "message": "Requests per minute exceeded"}}, {
                "retry_after": key_limiter.retry_after(policy.name)
            }
            return refusal, payload, (0, 0)
        # Worst case: ~4 chars per prompt token (rounded up), plus each image, plus the
        # largest completion cap.
        prompt_tokens = (prompt_chars + 3) // 4 + IMAGE_TOKENS * _images(messages)
        return None, payload, (prompt_tokens, max(caps))

    def budget_refusal(policy: KeyPolicy, needed: float, skipped: list[str] | None = None,
                       scope: str = "daily"):
        if not budget_restored.is_set():
            message = ("Hosted backends are unavailable until today's spend is restored from the call log "
                       "(database not reachable yet); local backends still answer")
            return 429, {"error": {"type": "budget_exhausted", "message": message}}, {}
        if scope == "monthly":
            left = monthly.remaining()
            message = (f"Monthly hosted spend ceiling reached (MONTHLY_INR, shared by all keys): INR {left:.4f} "
                       f"left this month, this request may cost up to INR {needed:.4f}")
            if skipped:
                message = ("Every affordable backend failed; skipped for the monthly hosted spend ceiling "
                           f"or the daily budget: {', '.join(skipped)}. INR {left:.4f} left this month")
        else:
            left = budget.remaining(policy.name, policy.daily_inr)
            message = f"Daily budget too low: INR {left:.4f} left, this request may cost up to INR {needed:.4f}"
            if skipped:
                message = (f"Every affordable backend failed; skipped for the daily budget: {', '.join(skipped)}. "
                           f"INR {left:.4f} left today")
        return 429, {"error": {"type": "budget_exhausted", "message": message, "scope": scope}}, {}

    async def await_restore(chain: list) -> None:
        """Give a call that needs a hosted backend time for the budget restore to finish.

        The first call after a scale-to-zero cold start arrives while the restore is still
        reading the call log (a woken database takes seconds). Refusing it at once made every
        first call after a quiet period a 429. A free local backend needs no budget, so a
        local-only chain doesn't wait. Past the limit the fail-closed refusal stands.
        """
        if budget_restored.is_set() or not any(b.kind == "hosted" for b in chain):
            return
        try:
            await asyncio.wait_for(budget_restored.wait(), RESTORE_WAIT_S)
        except TimeoutError:
            pass

    def afford(policy: KeyPolicy, chain: list, worst: tuple[int, int]):
        """Keep the backends whose worst case fits the budget left, and the hold to take.

        Local backends cost INR 0, so an exhausted budget only takes hosted ones out of
        the chain. The hold is the most expensive kept backend: any of them may answer.
        A hosted backend's worst case must also fit the shared month; local ones never count
        against it. Returns (kept, skipped, daily hold, monthly hold, scope to name if
        nothing is kept). The monthly hold is the most expensive kept hosted backend.
        """
        restored = budget_restored.is_set()
        # Not restored yet: we don't know today's or this month's spend, so assume none is
        # left (fail closed).
        left = budget.remaining(policy.name, policy.daily_inr) if restored else 0.0
        month_left = monthly.remaining() if restored else 0.0
        costs = {b.name: b.cost_inr(*worst) for b in chain}
        kept: list[BackendConfig] = []
        skipped: list[str] = []
        reasons: list[str] = []
        for b in chain:
            cost = costs[b.name]
            if b.kind == "hosted" and not restored:
                reasons.append("daily")  # even a free hosted backend waits: nothing is known yet
            elif cost > left:
                reasons.append("daily")
            elif b.kind == "hosted" and cost > month_left:
                reasons.append("monthly")
            else:
                kept.append(b)
                continue
            skipped.append(b.name)
        hold = max((costs[b.name] for b in kept), default=min(costs.values(), default=0.0))
        month_hold = max((costs[b.name] for b in kept if b.kind == "hosted"), default=0.0)
        # A backend the day could pay for but the month could not: the ceiling is what
        # stood in the way, so name it even if other backends were over the day too.
        scope = "monthly" if "monthly" in reasons else "daily"
        return kept, skipped, hold, month_hold, scope

    def month_cost(backend: str, cost: float) -> float:
        """What a call costs the shared month: local backends never count."""
        return cost if kind_of[backend] == "hosted" else 0.0

    def count_tokens(policy: KeyPolicy, backend: str, prompt_t: int, completion_t: int) -> None:
        metrics.TOKENS.labels(policy.name, backend, "prompt").inc(prompt_t)
        metrics.TOKENS.labels(policy.name, backend, "completion").inc(completion_t)

    def record(policy: KeyPolicy, result: RouteResult) -> None:
        metrics.REQUESTS.labels(policy.name, str(result.status_code)).inc()
        if result.status_code == 200 and result.fell_back:
            metrics.FALLBACKS.inc()

    def route_facts(result: RouteResult) -> dict:
        """Which kind of backend answered, and why the first one in the chain didn't."""
        return {
            "route_used": kind_of.get(result.backend) if result.backend else None,
            "fallback_reason": result.attempts[0].outcome if result.fell_back else None,
            "dropped_params": result.dropped_params or None,
        }

    def log_route(log: RequestLog, result: RouteResult) -> None:
        log.backend, log.fell_back = result.backend, result.fell_back
        log.attempts = [a.__dict__ for a in result.attempts]
        facts = route_facts(result)
        log.route_used, log.fallback_reason = facts["route_used"], facts["fallback_reason"]
        log.dropped_params = facts["dropped_params"]

    async def serve(
        policy: KeyPolicy, payload: dict, log: RequestLog, route_header: str | None = None
    ) -> tuple[int, dict, dict]:
        """Runs limits, routing and accounting. Returns (status, body, gateway_info)."""
        log.key, log.model = policy.name, _requested_model(payload)
        refusal, chain = pick_chain(payload, route_header, log)
        if refusal:
            return refusal
        refusal, payload, worst = admit(policy, payload, log)
        if refusal:
            return refusal
        await await_restore(chain)
        chain, skipped, reserved, month_hold, scope = afford(policy, chain, worst)
        log.budget_skipped = skipped or None
        # Hold the worst case against the key's day and the shared month before calling the
        # backend, with no await in between, so concurrent requests cannot all pass a check
        # only one of them fits.
        hold = reserve_hosted(budget, monthly, policy.name, reserved, policy.daily_inr, month_hold) if chain else scope
        if not isinstance(hold, Reservation):
            return budget_refusal(policy, reserved, scope=hold)

        started = time.perf_counter()
        try:
            result = await state["router"].chat(payload, chain, log._forward)
        except BaseException:
            # BaseException also covers CancelledError (client went away):
            # a hold that is never released would shrink the budgets.
            hold.release()
            raise
        total_ms = round((time.perf_counter() - started) * 1000, 1)

        if result.status_code == 200:
            usage = result.body.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            prompt_t = token_count(usage.get("prompt_tokens"))
            completion_t = token_count(usage.get("completion_tokens"))
            cost = backend_of[result.backend].cost_inr(prompt_t, completion_t)
            hold.settle(cost, month_cost(result.backend, cost))
            count_tokens(policy, result.backend, prompt_t, completion_t)
            metrics.COST.labels(policy.name, result.backend).inc(cost)
            log.prompt_tokens, log.completion_tokens, log.cost_inr = prompt_t, completion_t, cost
        else:
            # No completion was returned, so nothing is charged.
            hold.release()
            if skipped and result.status_code >= 500:
                # The affordable backends failed and the rest were over budget: say so,
                # or the caller would never learn a hosted fallback was held back.
                record(policy, result)
                log_route(log, result)
                return budget_refusal(policy, reserved, skipped, scope)

        record(policy, result)
        log_route(log, result)
        info = {
            "backend": result.backend,
            "fell_back": result.fell_back,
            **route_facts(result),
            "attempts": [a.__dict__ for a in result.attempts],
            "total_ms": total_ms,
            "max_tokens_capped": log.max_tokens_capped,
            "inr_remaining_today": round(budget.remaining(policy.name, policy.daily_inr), 6),
        }
        if result.status_code == 200:
            info["cost_inr"] = log.cost_inr
        if result.retry_after is not None:
            info["retry_after"] = result.retry_after
        return result.status_code, result.body, info

    async def serve_stream(
        policy: KeyPolicy, payload: dict, log: RequestLog, route_header: str | None = None
    ) -> Response:
        log.key, log.model, log.stream = policy.name, _requested_model(payload), True
        refusal, chain = pick_chain(payload, route_header, log)
        reserved, skipped, scope = 0.0, [], "daily"
        hold: Reservation | None = None
        if refusal is None:
            refusal, payload, worst = admit(policy, payload, log)
        if refusal is None:
            await await_restore(chain)
            chain, skipped, reserved, month_hold, scope = afford(policy, chain, worst)
            log.budget_skipped = skipped or None
            # No await between afford and the hold: both budgets or neither.
            taken = reserve_hosted(budget, monthly, policy.name, reserved, policy.daily_inr,
                                   month_hold) if chain else scope
            if isinstance(taken, Reservation):
                hold = taken
            else:
                refusal = budget_refusal(policy, reserved, scope=taken)
        if refusal:
            status, body, info = refusal
            return JSONResponse(body, status_code=status, headers=_gateway_headers(info))
        assert hold is not None
        reservation: Reservation = hold

        options = payload.get("stream_options")
        options = options if isinstance(options, dict) else {}
        # Ask for usage so streamed replies are charged from real counts.
        upstream_payload = {**payload, "stream_options": {**options, "include_usage": True}}
        try:
            result = await state["router"].open_stream(upstream_payload, chain, log._forward)
        except BaseException:
            reservation.release()  # cancelled or crashed before streaming
            raise
        record(policy, result)
        log_route(log, result)
        if result.stream is None:
            reservation.release()  # no backend started, nothing to charge
            if skipped and result.status_code >= 500:
                status, body, info = budget_refusal(policy, reserved, skipped, scope)
                return JSONResponse(body, status_code=status)
            retry = {"Retry-After": str(result.retry_after)} if result.retry_after is not None else None
            return JSONResponse(result.body, status_code=result.status_code, headers=retry)

        backend = result.backend
        log.ttft_ms = log.elapsed_ms()

        def on_end(outcome: str, prompt_t: int, completion_t: int, estimated: bool) -> None:
            # Runs exactly once however the stream ends: swap the hold for what was used.
            cost = backend_of[backend].cost_inr(prompt_t, completion_t)
            reservation.settle(cost, month_cost(backend, cost))  # the day and, if hosted, the month
            count_tokens(policy, backend, prompt_t, completion_t)
            metrics.COST.labels(policy.name, backend).inc(cost)
            log.cost_inr = cost
            metrics.STREAMS.labels(backend, outcome).inc()
            if estimated:
                metrics.ESTIMATED_USAGE.labels(backend).inc()
            log.prompt_tokens, log.completion_tokens = prompt_t, completion_t
            log.stream_outcome, log.usage_estimated = outcome, estimated
            log.write(sink)  # a stream's line is written here, when it ends

        session = RelaySession(
            result.stream, _prompt_chars(payload["messages"]), options.get("include_usage") is True, on_end
        )
        headers = _gateway_headers({"backend": backend, "fell_back": result.fell_back, **route_facts(result),
                                    "max_tokens_capped": log.max_tokens_capped})
        # Tell proxies not to buffer, or tokens arrive all at once.
        headers |= {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return _RelayResponse(session, headers)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "backends": [b.name for b in settings.backends]}

    @app.get("/v1/models")
    async def models(request: Request):
        """The routes, in OpenAI's list format: a route name is what callers send as `model`.

        Only routes this deployment can serve (TG_MODE applied). `kinds` says which
        X-TG-Route values make sense for each.
        """
        if find_policy(request.headers.get("authorization")) is None:
            return _error(401, "unauthorized", "Missing or invalid API key")
        data = [
            {"id": name, "object": "model", "created": 0, "owned_by": "tokengate",
             "kinds": [k for k in KINDS if any(b.kind == k for b in chain)]}
            for name, chain in chains.items() if chain
        ]
        return {"object": "list", "data": data}

    async def reachable(backend: BackendConfig) -> bool:
        """Does anything answer at the backend's address? Any reply below 500 counts: a 404
        still proves the server is up. Not a model check: a loaded model is not tested."""
        try:
            r = await state["client"].get(f"{backend.base_url.rstrip('/')}/models", timeout=PROBE_TIMEOUT_S)
        except httpx.HTTPError:
            return False
        return r.status_code < 500

    @app.get("/readyz")
    async def readyz():
        """Per-backend state, for Compose health checks and for Brain to pick a route.

        503 only when no backend can serve: then every call would fail. Local backends
        are probed live; hosted ones are not (the probe would need the provider key, and
        "the provider is up" says nothing about our key).
        """
        local = [b for b in settings.backends if b.kind == "local"]
        probed = dict(zip([b.name for b in local], await asyncio.gather(*(reachable(b) for b in local)), strict=True))
        backends = []
        for b in settings.backends:
            h = health[b.name]
            up = probed.get(b.name)  # None: not probed (hosted)
            usable = not h.skipping() and (up if b.kind == "local" else budget_restored.is_set())
            backends.append({"name": b.name, "kind": b.kind, "breaker": h.state, "in_flight": h.in_flight,
                             "max_in_flight": h.max_in_flight, "reachable": up, "usable": usable})
        ready = any(b["usable"] for b in backends)
        body = {"status": "ready" if ready else "not_ready", "mode": settings.mode,
                "budget_restored": budget_restored.is_set(), "backends": backends}
        return JSONResponse(body, status_code=200 if ready else 503)

    if settings.metrics_enabled:
        @app.get("/metrics")
        async def prom_metrics():
            return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    async def logged(
        request: Request, handler: Callable[[Request, RequestLog], Awaitable[Response]]
    ) -> Response:
        """Runs one request and makes sure it gets exactly one log line, however it ends."""
        log = RequestLog(request_id(request.headers.get("x-request-id")), request.url.path)
        log.trace_id = trace_id(request.headers.get("traceparent"))
        try:
            response = await handler(request, log)
        except asyncio.CancelledError:
            log.status, log.error = 499, "client_closed"  # 499: nginx's code for "client went away"
            log.write(sink)
            raise
        except Exception:
            log.status, log.error = 500, "internal_error"
            log.write(sink)
            raise
        response.headers["X-Request-ID"] = log.request_id
        log.status = response.status_code
        if response.status_code >= 400:
            log.error = _error_type(response)
        if not isinstance(response, _RelayResponse):
            log.write(sink)  # a live stream writes its line when it ends (see on_end)
        return response

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await logged(request, _chat_completions)

    async def _chat_completions(request: Request, log: RequestLog) -> Response:
        policy = find_policy(request.headers.get("authorization"))
        if policy is None:
            return _error(401, "unauthorized", "Missing or invalid API key")
        log.key = policy.name
        tag = request.headers.get("x-tg-tag")
        if tag is not None:
            # Refused, not dropped: a silently lost tag would put the call's spend under
            # no label. Checked before the limits, so a bad tag costs nothing.
            if not valid_tag(tag):
                return _error(400, "invalid_request",
                              "X-TG-Tag must be 1-64 letters, digits or . _ : / -")
            log.tag = tag
        # Passed on only to a backend that is another TokenGate (chain-through), so its call
        # log has the same request ID, tag and trace.
        log._forward = {"X-Request-ID": log.request_id}
        if log.tag:
            log._forward["X-TG-Tag"] = log.tag
        if log.trace_id:
            log._forward["traceparent"] = request.headers["traceparent"]
        try:
            payload = await request.json()
        except ValueError:
            return _error(400, "invalid_request", "Body must be JSON")
        if not isinstance(payload, dict):
            return _error(400, "invalid_request", "Body must be a JSON object")
        route_header = request.headers.get("x-tg-route")
        if payload.get("stream"):
            return await serve_stream(policy, payload, log, route_header)
        status, body, info = await serve(policy, payload, log, route_header)
        return JSONResponse(body, status_code=status, headers=_gateway_headers(info))

    @app.post("/demo/chat")
    async def demo_chat(request: Request):
        return await logged(request, _demo_chat)

    async def _demo_chat(request: Request, log: RequestLog) -> Response:
        demo_key = settings.key_for_policy(settings.demo_key_name)
        if demo_key is None:
            return _error(503, "demo_disabled", "Demo is not configured")
        ip = client_ip(request, settings.trusted_proxy_hops)
        if not ip_limiter.allow(ip, settings.demo_ip_rpm):
            retry = {"Retry-After": str(ip_limiter.retry_after(ip))}
            return _error(429, "rate_limited", "Slow down: demo is limited per visitor", retry)
        try:
            data = await request.json()
        except ValueError:
            return _error(400, "invalid_request", "Body must be JSON")
        if not isinstance(data, dict):
            return _error(400, "invalid_request", "Body must be a JSON object")
        prompt = str(data.get("prompt", "")).strip()
        if not prompt:
            return _error(400, "invalid_request", "Prompt is empty")
        payload = {"messages": [{"role": "user", "content": prompt}], "max_tokens": DEMO_MAX_TOKENS}
        status, body, info = await serve(settings.keys[demo_key], payload, log)
        if status != 200:
            return JSONResponse({**body, "gateway": info}, status_code=status)
        reply = (body.get("choices") or [{}])[0].get("message", {}).get("content", "")
        return JSONResponse({"reply": reply, "gateway": info})

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    return app


def app_factory() -> FastAPI:
    return create_app()
