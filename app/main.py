"""TokenGate: an OpenAI-compatible LLM gateway with fallback, keys, limits and metrics."""
from __future__ import annotations

import hmac
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics
from .config import KeyPolicy, Settings, load_settings
from .limits import DailyTokenBudget, SlidingWindowLimiter
from .router import RouteResult, Router
from .streaming import RelaySession

STATIC = Path(__file__).parent / "static"
DEMO_MAX_TOKENS = 400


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


def _prompt_chars(messages: list) -> int:
    return sum(len(str(m.get("content", ""))) for m in messages if isinstance(m, dict))


def _gateway_headers(info: dict) -> dict:
    headers = {}
    if info.get("backend"):
        headers["X-TokenGate-Backend"] = info["backend"]
        headers["X-TokenGate-Fallback"] = str(info["fell_back"]).lower()
    if "retry_after" in info:
        headers["Retry-After"] = str(info["retry_after"])
    return headers


def create_app(settings: Settings | None = None, client: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or load_settings()
    key_limiter = SlidingWindowLimiter()
    ip_limiter = SlidingWindowLimiter()
    budget = DailyTokenBudget()
    state: dict = {"client": client}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        owns_client = state["client"] is None
        if owns_client:
            state["client"] = httpx.AsyncClient()
        state["router"] = Router(settings.backends, state["client"])
        yield
        if owns_client:
            await state["client"].aclose()

    app = FastAPI(title="TokenGate", version="0.2.0", lifespan=lifespan)

    def find_policy(auth_header: str | None) -> KeyPolicy | None:
        if not auth_header or not auth_header.startswith("Bearer "):
            return None
        presented = auth_header.removeprefix("Bearer ").strip()
        for key, policy in settings.keys.items():
            if hmac.compare_digest(presented.encode(), key.encode()):
                return policy
        return None

    def admit(policy: KeyPolicy, payload: dict) -> tuple[int, dict, dict] | None:
        """Validation and limits. Returns a refusal, or None to let the request through."""
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return 400, {"error": {"type": "invalid_request", "message": "'messages' must be a non-empty list"}}, {}
        if _prompt_chars(messages) > settings.max_prompt_chars:
            return 400, {"error": {"type": "invalid_request", "message": "Prompt too long"}}, {}

        if not key_limiter.allow(policy.name, policy.rpm):
            return 429, {"error": {"type": "rate_limited", "message": "Requests per minute exceeded"}}, {
                "retry_after": key_limiter.retry_after(policy.name)
            }
        if budget.remaining(policy.name, policy.daily_tokens) <= 0:
            return 429, {"error": {"type": "budget_exhausted", "message": "Daily token budget used up"}}, {}
        return None

    def charge(policy: KeyPolicy, backend: str, prompt_t: int, completion_t: int) -> None:
        budget.add(policy.name, prompt_t + completion_t)
        metrics.TOKENS.labels(policy.name, backend, "prompt").inc(prompt_t)
        metrics.TOKENS.labels(policy.name, backend, "completion").inc(completion_t)

    def record(policy: KeyPolicy, result: RouteResult) -> None:
        metrics.REQUESTS.labels(policy.name, str(result.status_code)).inc()
        if result.status_code == 200 and result.fell_back:
            metrics.FALLBACKS.inc()

    async def serve(policy: KeyPolicy, payload: dict) -> tuple[int, dict, dict]:
        """Runs limits, routing and accounting. Returns (status, body, gateway_info)."""
        refusal = admit(policy, payload)
        if refusal:
            return refusal

        started = time.perf_counter()
        result = await state["router"].chat(payload)
        total_ms = round((time.perf_counter() - started) * 1000, 1)

        if result.status_code == 200:
            usage = result.body.get("usage") or {}
            prompt_t = int(usage.get("prompt_tokens", 0) or 0)
            completion_t = int(usage.get("completion_tokens", 0) or 0)
            charge(policy, result.backend, prompt_t, completion_t)

        record(policy, result)
        info = {
            "backend": result.backend,
            "fell_back": result.fell_back,
            "attempts": [a.__dict__ for a in result.attempts],
            "total_ms": total_ms,
            "tokens_remaining_today": budget.remaining(policy.name, policy.daily_tokens),
        }
        return result.status_code, result.body, info

    async def serve_stream(policy: KeyPolicy, payload: dict) -> Response:
        refusal = admit(policy, payload)
        if refusal:
            status, body, info = refusal
            return JSONResponse(body, status_code=status, headers=_gateway_headers(info))

        options = payload.get("stream_options")
        options = options if isinstance(options, dict) else {}
        # Ask for usage so streamed replies are charged from real counts.
        upstream_payload = {**payload, "stream_options": {**options, "include_usage": True}}
        result = await state["router"].open_stream(upstream_payload)
        record(policy, result)
        if result.stream is None:
            return JSONResponse(result.body, status_code=result.status_code)

        backend = result.backend

        def on_end(outcome: str, prompt_t: int, completion_t: int, estimated: bool) -> None:
            charge(policy, backend, prompt_t, completion_t)
            metrics.STREAMS.labels(backend, outcome).inc()
            if estimated:
                metrics.ESTIMATED_USAGE.labels(backend).inc()

        session = RelaySession(
            result.stream, _prompt_chars(payload["messages"]), options.get("include_usage") is True, on_end
        )
        headers = _gateway_headers({"backend": backend, "fell_back": result.fell_back})
        # Tell proxies not to buffer, or tokens arrive all at once.
        headers |= {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return _RelayResponse(session, headers)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "backends": [b.name for b in settings.backends]}

    @app.get("/metrics")
    async def prom_metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        policy = find_policy(request.headers.get("authorization"))
        if policy is None:
            return _error(401, "unauthorized", "Missing or invalid API key")
        try:
            payload = await request.json()
        except ValueError:
            return _error(400, "invalid_request", "Body must be JSON")
        if payload.get("stream"):
            return await serve_stream(policy, payload)
        status, body, info = await serve(policy, payload)
        return JSONResponse(body, status_code=status, headers=_gateway_headers(info))

    @app.post("/demo/chat")
    async def demo_chat(request: Request):
        demo_key = settings.key_for_policy(settings.demo_key_name)
        if demo_key is None:
            return _error(503, "demo_disabled", "Demo is not configured")
        # Cloud Run sets X-Forwarded-For; the first entry is the client.
        ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
        if not ip_limiter.allow(ip, settings.demo_ip_rpm):
            return _error(429, "rate_limited", "Slow down: demo is limited per visitor", {"Retry-After": str(ip_limiter.retry_after(ip))})
        try:
            data = await request.json()
        except ValueError:
            return _error(400, "invalid_request", "Body must be JSON")
        prompt = str(data.get("prompt", "")).strip()
        if not prompt:
            return _error(400, "invalid_request", "Prompt is empty")
        payload = {"messages": [{"role": "user", "content": prompt}], "max_tokens": DEMO_MAX_TOKENS}
        status, body, info = await serve(settings.keys[demo_key], payload)
        if status != 200:
            return JSONResponse({**body, "gateway": info}, status_code=status)
        reply = (body.get("choices") or [{}])[0].get("message", {}).get("content", "")
        return {"reply": reply, "gateway": info}

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    return app


def app_factory() -> FastAPI:
    return create_app()
