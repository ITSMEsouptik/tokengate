"""TokenGate: an OpenAI-compatible LLM gateway with fallback, keys, limits and metrics."""
from __future__ import annotations

import hmac
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics
from .config import KeyPolicy, Settings, load_settings
from .limits import DailyTokenBudget, SlidingWindowLimiter
from .router import Router

STATIC = Path(__file__).parent / "static"
DEMO_MAX_TOKENS = 400
CAP_FIELDS = ("max_tokens", "max_completion_tokens")


def _error(status: int, type_: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"type": type_, "message": message}}, status_code=status, headers=headers)


def _positive_int(value) -> bool:
    # bool is a subclass of int in Python, so True would otherwise pass as 1.
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _token_count(value) -> int:
    """A usage number from the upstream. It is untrusted, so anything odd counts as 0."""
    return value if _positive_int(value) else 0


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

    app = FastAPI(title="TokenGate", version="0.1.1", lifespan=lifespan)

    def find_policy(auth_header: str | None) -> KeyPolicy | None:
        if not auth_header or not auth_header.startswith("Bearer "):
            return None
        presented = auth_header.removeprefix("Bearer ").strip()
        for key, policy in settings.keys.items():
            if hmac.compare_digest(presented.encode(), key.encode()):
                return policy
        return None

    async def serve(policy: KeyPolicy, payload: dict) -> tuple[int, dict, dict]:
        """Runs limits, routing and accounting. Returns (status, body, gateway_info)."""
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return 400, {"error": {"type": "invalid_request", "message": "'messages' must be a non-empty list"}}, {}
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages if isinstance(m, dict))
        if prompt_chars > settings.max_prompt_chars:
            return 400, {"error": {"type": "invalid_request", "message": "Prompt too long"}}, {}
        # Some OpenAI-style clients send null for "not set": drop it so the default applies.
        payload = {k: v for k, v in payload.items() if not (k in CAP_FIELDS and v is None)}
        for name in CAP_FIELDS:
            if name in payload and not _positive_int(payload[name]):
                return 400, {"error": {"type": "invalid_request", "message": f"'{name}' must be a positive integer"}}, {}
        caps = [payload[name] for name in CAP_FIELDS if name in payload]
        if not caps:
            # Always send a cap upstream: without one the worst case is unbounded
            # and the budget reservation below would mean nothing.
            payload = {**payload, "max_tokens": settings.default_max_tokens}
            caps = [settings.default_max_tokens]

        if not key_limiter.allow(policy.name, policy.rpm):
            return 429, {"error": {"type": "rate_limited", "message": "Requests per minute exceeded"}}, {
                "retry_after": key_limiter.retry_after(policy.name)
            }
        # Hold the worst case before calling the backend: ~4 chars per prompt token
        # (rounded up) plus the largest completion cap. Settled to real usage after.
        reserved = (prompt_chars + 3) // 4 + max(caps)
        if not budget.try_reserve(policy.name, reserved, policy.daily_tokens):
            left = budget.remaining(policy.name, policy.daily_tokens)
            message = f"Daily token budget too low: {left} tokens left, this request may use up to {reserved}"
            return 429, {"error": {"type": "budget_exhausted", "message": message}}, {}

        started = time.perf_counter()
        try:
            result = await state["router"].chat(payload)
        except BaseException:
            # BaseException also covers CancelledError (client went away):
            # a hold that is never released would shrink the budget for the day.
            budget.release(policy.name, reserved)
            raise
        total_ms = round((time.perf_counter() - started) * 1000, 1)

        if result.status_code == 200:
            usage = result.body.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            prompt_t = _token_count(usage.get("prompt_tokens"))
            completion_t = _token_count(usage.get("completion_tokens"))
            budget.settle(policy.name, reserved, prompt_t + completion_t)
            metrics.TOKENS.labels(policy.name, result.backend, "prompt").inc(prompt_t)
            metrics.TOKENS.labels(policy.name, result.backend, "completion").inc(completion_t)
            if result.fell_back:
                metrics.FALLBACKS.inc()
        else:
            # No completion was returned, so nothing is charged.
            budget.release(policy.name, reserved)

        metrics.REQUESTS.labels(policy.name, str(result.status_code)).inc()
        info = {
            "backend": result.backend,
            "fell_back": result.fell_back,
            "attempts": [a.__dict__ for a in result.attempts],
            "total_ms": total_ms,
            "tokens_remaining_today": budget.remaining(policy.name, policy.daily_tokens),
        }
        return result.status_code, result.body, info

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
        if not isinstance(payload, dict):
            return _error(400, "invalid_request", "Body must be a JSON object")
        if payload.get("stream"):
            return _error(400, "unsupported", "Streaming is not supported yet in v0.1")
        status, body, info = await serve(policy, payload)
        headers = {}
        if info.get("backend"):
            headers["X-TokenGate-Backend"] = info["backend"]
            headers["X-TokenGate-Fallback"] = str(info["fell_back"]).lower()
        if "retry_after" in info:
            headers["Retry-After"] = str(info["retry_after"])
        return JSONResponse(body, status_code=status, headers=headers)

    @app.post("/demo/chat")
    async def demo_chat(request: Request):
        demo_key = settings.key_for_policy(settings.demo_key_name)
        if demo_key is None:
            return _error(503, "demo_disabled", "Demo is not configured")
        ip = client_ip(request, settings.trusted_proxy_hops)
        if not ip_limiter.allow(ip, settings.demo_ip_rpm):
            return _error(429, "rate_limited", "Slow down: demo is limited per visitor", {"Retry-After": str(ip_limiter.retry_after(ip))})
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
