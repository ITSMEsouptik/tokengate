"""Shared helpers: fake backends via httpx.MockTransport, and an app factory."""
import json

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport

from app.config import BackendConfig, KeyPolicy, Settings
from app.main import create_app

KEY = "sk-test"


def ok_body(content="hi", prompt=3, completion=5):
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


class FakeBackends:
    """Maps a backend hostname to a behaviour: a status code, an exception, or a handler function."""

    def __init__(self, behaviours: dict):
        self.behaviours = behaviours
        self.calls: list[str] = []
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        self.calls.append(host)
        self.bodies.append(json.loads(request.content))
        behaviour = self.behaviours[host.removesuffix('.test')]
        if isinstance(behaviour, Exception):
            raise behaviour
        if callable(behaviour):
            return behaviour(request)
        if behaviour == 200:
            return httpx.Response(200, json=ok_body(f"from {host}"))
        return httpx.Response(behaviour, json={"error": {"message": f"upstream {behaviour}"}})


def make_settings(names=("a", "b"), rpm=100, daily_tokens=10_000, demo_ip_rpm=5, options=None):
    options = options or {}  # per-backend overrides of BackendConfig fields
    backends = [
        BackendConfig(n, f"http://{n}.test/v1", f"model-{n}", None, **{"timeout_s": 5, **options.get(n, {})})
        for n in names
    ]
    keys = {KEY: KeyPolicy("demo", rpm=rpm, daily_tokens=daily_tokens)}
    return Settings(backends=backends, keys=keys, demo_ip_rpm=demo_ip_rpm)


@pytest_asyncio.fixture
async def make_client():
    """Returns an async factory: make_client(behaviours, **settings_kwargs) -> (client, fake)."""
    opened = []

    async def factory(behaviours, **kwargs):
        fake = FakeBackends(behaviours)
        upstream = httpx.AsyncClient(transport=httpx.MockTransport(fake))
        app = create_app(make_settings(names=tuple(behaviours), **kwargs), upstream)
        # ASGITransport does not run lifespan, so enter it manually.
        ctx = app.router.lifespan_context(app)
        await ctx.__aenter__()
        client = httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://gw")
        opened.append((client, upstream, ctx))
        return client, fake

    yield factory

    for client, upstream, ctx in opened:
        await client.aclose()
        await ctx.__aexit__(None, None, None)
        await upstream.aclose()
