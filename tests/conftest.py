"""Shared helpers: fake backends via httpx.MockTransport, and an app factory."""
import asyncio
import json
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport

from app.config import BackendConfig, KeyPolicy, Settings
from app.main import create_app

KEY = "sk-test"
# For hosted backends in config tests that aren't about prices (hosted ones must have one).
NO_PRICE = {"price_in_inr_per_mtok": 0, "price_out_inr_per_mtok": 0}
FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(target: str, scenario: str) -> dict:
    """A recorded real-backend reply (scripts/record_fixtures.py)."""
    return json.loads((FIXTURES / target / f"{scenario}.json").read_text())


def recorded(target: str, scenario: str, pace_s: float = 0.0):
    """A fake-backend handler that replays a recorded reply exactly: status, safe headers,
    and the body or the raw SSE lines as the real backend sent them. `pace_s` waits
    between SSE events, so timers that depend on when tokens arrive can fire."""
    f = load_fixture(target, scenario)

    async def paced():
        for e in f["events"]:
            await asyncio.sleep(pace_s)
            yield f"data: {e}\n\n".encode()

    def handler(request):
        if f["events"] is not None:
            return httpx.Response(f["status"], content=paced(), headers=f["headers"])
        if f["body"] is not None:
            return httpx.Response(f["status"], json=f["body"], headers=f["headers"])
        return httpx.Response(f["status"], content=(f["raw_body"] or "").encode(), headers=f["headers"])

    return handler


def ok_body(content="hi", prompt=3, completion=5):
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


class FakeBackends:
    """Maps a backend hostname to a behaviour: a status code, an exception to raise,
    a ready-made httpx.Response, or a handler function."""

    def __init__(self, behaviours: dict):
        self.behaviours = behaviours
        self.calls: list[str] = []
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        self.calls.append(host)
        self.bodies.append(json.loads(request.content) if request.content else None)  # GET: no body
        behaviour = self.behaviours[host.removesuffix('.test')]
        if isinstance(behaviour, Exception):
            raise behaviour
        if isinstance(behaviour, httpx.Response):
            return behaviour
        if callable(behaviour):
            return behaviour(request)
        if behaviour == 200:
            return httpx.Response(200, json=ok_body(f"from {host}"))
        return httpx.Response(behaviour, json={"error": {"message": f"upstream {behaviour}"}})


class SlowBackends(FakeBackends):
    """Like FakeBackends, but every call takes `delay_s`, so concurrent requests overlap."""

    def __init__(self, behaviours: dict, delay_s: float):
        super().__init__(behaviours)
        self.delay_s = delay_s

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(self.delay_s)
        return super().__call__(request)


def make_settings(names=("a", "b"), rpm=100, daily_inr=10_000, demo_ip_rpm=5,
                  trusted_proxy_hops=0, default_max_tokens=1024, options=None,
                  kinds=None, routes=None, default_route="default", mode="local-first", call_log_queue=1000,
                  max_prompt_chars=4_000, key_max_tokens=None, metrics_enabled=True,
                  docs_enabled=True, monthly_inr=0.0):
    options = options or {}  # per-backend overrides of BackendConfig fields
    # 1,000,000 INR per million tokens = 1 INR per token, so budget tests can count in
    # tokens and INR interchangeably. Tests about prices override these.
    prices = {"price_in_inr_per_mtok": 1_000_000.0, "price_out_inr_per_mtok": 1_000_000.0}
    kinds = kinds or {}  # backend name -> "local" | "hosted"; unlisted backends are hosted
    backends = [
        BackendConfig(n, f"http://{n}.test/v1", f"model-{n}", None,
                      **{"timeout_s": 5, "kind": kinds.get(n, "hosted"), **prices, **options.get(n, {})})
        for n in names
    ]
    keys = {KEY: KeyPolicy("demo", rpm=rpm, daily_inr=daily_inr, max_tokens=key_max_tokens)}
    return Settings(backends=backends, keys=keys, demo_ip_rpm=demo_ip_rpm,
                    trusted_proxy_hops=trusted_proxy_hops, default_max_tokens=default_max_tokens,
                    routes=routes or {}, default_route=default_route, mode=mode,
                    call_log_queue=call_log_queue, max_prompt_chars=max_prompt_chars,
                    metrics_enabled=metrics_enabled, docs_enabled=docs_enabled,
                    monthly_inr=monthly_inr)


@pytest_asyncio.fixture
async def make_client():
    """Returns an async factory: make_client(behaviours, delay_s=0, log_sink=None, **settings_kwargs)
    -> (client, fake). Pass log_sink=some_list.append to collect request log lines."""
    opened = []

    async def factory(behaviours, delay_s=0, log_sink=None, call_log=None, **kwargs):
        fake = SlowBackends(behaviours, delay_s) if delay_s else FakeBackends(behaviours)
        upstream = httpx.AsyncClient(transport=httpx.MockTransport(fake))
        app = create_app(make_settings(names=tuple(behaviours), **kwargs), upstream, log_sink=log_sink,
                         call_log_writer=call_log)
        # ASGITransport does not run lifespan, so enter it manually.
        ctx = app.router.lifespan_context(app)
        await ctx.__aenter__()
        if call_log is not None:
            # Let the budget restore (a background task at startup) finish first, so a
            # test's first hosted call isn't refused for it. A writer that can't answer
            # leaves it unset: that is test_budget_restore's subject.
            try:
                await asyncio.wait_for(app.state.budget_restored.wait(), timeout=0.2)
            except TimeoutError:
                pass
        client = httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://gw")
        opened.append((client, upstream, ctx))
        return client, fake

    yield factory

    for client, upstream, ctx in opened:
        await client.aclose()
        await ctx.__aexit__(None, None, None)
        await upstream.aclose()

@pytest.fixture(autouse=True)
def _short_restore_wait(monkeypatch):
    """A call that needs a hosted backend waits for the budget restore; tests with a
    database that never answers would wait the full production limit for nothing."""
    import app.main as main_module
    monkeypatch.setattr(main_module, "RESTORE_WAIT_S", 0.05)
