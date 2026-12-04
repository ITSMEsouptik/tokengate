"""Routes in config: the model name picks a fallback chain, X-TG-Route and TG_MODE narrow it."""
import json

import pytest

from app.config import load_settings
from tests.conftest import KEY, NO_PRICE, make_settings
from tests.test_streaming import GOOD, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MESSAGES = [{"role": "user", "content": "hello"}]

# "a" is the local model, "b" the hosted one.
KINDS = {"a": "local", "b": "hosted"}
ROUTES = {"local": ["a"], "cloud": ["b"], "article": ["a", "b"]}


async def post(client, model=None, route=None, stream=False):
    body = {"messages": MESSAGES, "stream": stream}
    if model is not None:
        body["model"] = model
    headers = {**AUTH, **({"X-TG-Route": route} if route is not None else {})}
    return await client.post("/v1/chat/completions", json=body, headers=headers)


def backends(stream):
    """Both backends answer, in the form the request expects."""
    ok = sse(*GOOD) if stream else 200
    return {"a": ok, "b": ok}


async def routed(make_client, behaviours=None, stream=False, **kwargs):
    settings = {"kinds": KINDS, "routes": ROUTES, "default_route": "article", **kwargs}
    return await make_client(behaviours or backends(stream), **settings)


# ---- choosing the route ---------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True])
async def test_model_name_picks_its_route(make_client, stream):
    client, fake = await routed(make_client, stream=stream)
    r = await post(client, model="cloud", stream=stream)
    assert r.status_code == 200
    assert fake.calls == ["b.test"]
    assert r.headers["x-tg-route-used"] == "hosted"


async def test_no_model_uses_the_default_route(make_client):
    client, fake = await routed(make_client)
    r = await post(client)
    assert r.status_code == 200 and fake.calls == ["a.test"]
    assert r.headers["x-tg-route-used"] == "local"


@pytest.mark.parametrize("stream", [False, True])
async def test_unknown_model_is_404_and_costs_nothing(make_client, stream):
    # A 404 must not use up the caller's rate limit: with rpm=1 the next request still passes.
    client, fake = await routed(make_client, rpm=1, stream=stream)
    r = await post(client, model="gpt-4o", stream=stream)
    assert r.status_code == 404 and r.json()["error"]["type"] == "model_not_found"
    assert fake.calls == []
    assert (await post(client, model="cloud", stream=stream)).status_code == 200


async def test_model_that_is_not_a_string_is_400(make_client):
    client, fake = await routed(make_client)
    r = await client.post("/v1/chat/completions", json={"messages": MESSAGES, "model": 5}, headers=AUTH)
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request"
    assert fake.calls == []


@pytest.mark.parametrize("model", ["tokengate", "anything", None])
async def test_without_routes_every_model_uses_all_backends_in_order(make_client, model):
    # No ROUTES configured: today's behaviour, so Lattice's "model": "tokengate" keeps working.
    client, fake = await make_client({"a": 500, "b": 200}, kinds=KINDS)
    r = await post(client, model=model)
    assert r.status_code == 200 and fake.calls == ["a.test", "b.test"]
    assert r.headers["x-tokengate-backend"] == "b"
    assert r.headers["x-tokengate-fallback"] == "true"


# ---- X-TG-Route ------------------------------------------------------------------

async def test_route_local_never_uses_hosted(make_client):
    client, fake = await routed(make_client, {"a": 500, "b": 200})
    r = await post(client, model="article", route="local")
    assert r.status_code == 502 and fake.calls == ["a.test"]


async def test_route_auto_falls_back_to_hosted(make_client):
    client, fake = await routed(make_client, {"a": 500, "b": 200})
    r = await post(client, model="article", route="auto")
    assert r.status_code == 200 and fake.calls == ["a.test", "b.test"]


async def test_route_hosted_skips_local(make_client):
    client, fake = await routed(make_client)
    r = await post(client, model="article", route="hosted")
    assert r.status_code == 200 and fake.calls == ["b.test"]


async def test_route_header_ignores_case_and_spaces(make_client):
    client, fake = await routed(make_client)
    r = await post(client, model="article", route=" Hosted ")
    assert r.status_code == 200 and fake.calls == ["b.test"]


async def test_unknown_route_value_is_400(make_client):
    client, fake = await routed(make_client)
    r = await post(client, model="article", route="cheapest")
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request"
    assert fake.calls == []


@pytest.mark.parametrize("stream", [False, True])
async def test_route_header_that_empties_the_chain_is_400(make_client, stream):
    client, fake = await routed(make_client, stream=stream)
    r = await post(client, model="local", route="hosted", stream=stream)
    assert r.status_code == 400 and r.json()["error"]["type"] == "route_not_allowed"
    assert fake.calls == []


# ---- TG_MODE ---------------------------------------------------------------------

async def test_hosted_only_mode_drops_local_backends(make_client):
    client, fake = await routed(make_client, mode="hosted-only")
    r = await post(client, model="article")
    assert r.status_code == 200 and fake.calls == ["b.test"]


async def test_hosted_only_mode_route_with_no_hosted_backend_is_503(make_client):
    client, fake = await routed(make_client, mode="hosted-only")
    r = await post(client, model="local")
    assert r.status_code == 503 and r.json()["error"]["type"] == "no_backend_for_route"
    assert r.json()["error"]["message"] == "Route 'local' has no backend when TG_MODE is hosted-only"
    assert fake.calls == []


async def test_hosted_only_mode_and_local_header_is_503_not_400(make_client):
    # The route lists a local backend; only this deployment's TG_MODE removed it. On the PC
    # the same request succeeds, so it is a limit of the deployment (503), not a bad request.
    client, fake = await routed(make_client, mode="hosted-only")
    r = await post(client, model="article", route="local")
    assert r.status_code == 503 and r.json()["error"]["type"] == "no_backend_for_route"
    assert "local backend" in r.json()["error"]["message"]
    assert fake.calls == []


async def test_header_asking_for_what_the_route_never_has_is_400_in_any_mode(make_client):
    # Route "local" has no hosted backend on any deployment: the caller's mistake.
    client, fake = await routed(make_client, mode="hosted-only")
    r = await post(client, model="local", route="hosted")
    assert r.status_code == 400 and r.json()["error"]["type"] == "route_not_allowed"
    assert fake.calls == []


# ---- response headers and log ------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True])
async def test_fallback_headers(make_client, stream):
    client, _ = await routed(make_client, {"a": 503, "b": sse(*GOOD) if stream else 200}, stream=stream)
    r = await post(client, model="article", stream=stream)
    assert r.status_code == 200
    assert r.headers["x-tg-route-used"] == "hosted"
    assert r.headers["x-tg-fallback-reason"] == "http_503"
    # Lattice's headers are unchanged.
    assert r.headers["x-tokengate-backend"] == "b"
    assert r.headers["x-tokengate-fallback"] == "true"


async def test_no_fallback_reason_header_without_a_fallback(make_client):
    client, _ = await routed(make_client)
    r = await post(client, model="article")
    assert "x-tg-fallback-reason" not in r.headers
    assert r.headers["x-tokengate-fallback"] == "false"


async def test_route_fields_in_the_request_log(make_client):
    lines = []
    client, _ = await routed(make_client, {"a": 503, "b": 200}, log_sink=lines.append)
    await post(client, model="article")
    line = json.loads(lines[-1])
    assert (line["route"], line["route_used"], line["fallback_reason"]) == ("article", "hosted", "http_503")


# ---- startup checks ----------------------------------------------------------------

@pytest.mark.parametrize("change, problem", [
    ({"routes": {"x": ["a", "nope"]}, "default_route": "x"}, "unknown backend"),
    ({"routes": {"x": []}, "default_route": "x"}, "empty"),
    ({"routes": {"x": ["a", "a"]}, "default_route": "x"}, "twice"),
    ({"routes": {"x": ["a"]}, "default_route": "y"}, "DEFAULT_ROUTE"),
    ({"kinds": {"a": "cloud"}}, "kind"),
    ({"mode": "cheap"}, "TG_MODE"),
    ({"mode": "hosted-only", "kinds": {"a": "local", "b": "local"}}, "no hosted backend"),
    ({"names": ("a", "a")}, "duplicate backend"),
])
def test_bad_route_config_refuses_to_start(change, problem):
    with pytest.raises(ValueError, match=problem):
        make_settings(**change)


def test_route_settings_are_parsed(monkeypatch):
    local = {"name": "ollama", "kind": "local", "base_url": "http://x/v1", "model": "m"}
    hosted = {"name": "claude", "kind": "hosted", "base_url": "http://y/v1", "model": "m", **NO_PRICE}
    monkeypatch.setenv("BACKENDS", json.dumps([local, hosted]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    monkeypatch.setenv("ROUTES", '{"local": ["ollama"], "article": ["ollama", "claude"]}')
    monkeypatch.setenv("DEFAULT_ROUTE", "article")
    monkeypatch.setenv("TG_MODE", "hosted-only")
    s = load_settings()
    assert [b.kind for b in s.backends] == ["local", "hosted"]
    assert s.routes == {"local": ["ollama"], "article": ["ollama", "claude"]}
    assert (s.default_route, s.mode) == ("article", "hosted-only")


@pytest.mark.parametrize("routes", ['{"x": "ab"}', '["a"]', '{"x": [1]}'])
def test_routes_with_the_wrong_shape_refuse_to_start(monkeypatch, routes):
    # Without the shape check, "ab" would quietly become the chain ["a", "b"].
    backends = [{"name": n, "kind": "hosted", "base_url": f"http://{n}/v1", "model": "m", **NO_PRICE} for n in "ab"]
    monkeypatch.setenv("BACKENDS", json.dumps(backends))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    monkeypatch.setenv("ROUTES", routes)
    monkeypatch.setenv("DEFAULT_ROUTE", "x")
    with pytest.raises(ValueError, match="ROUTES must be"):
        load_settings()


def test_keys_never_appear_in_printed_config():
    # A printed or logged config object must not leak a provider key or a caller's key.
    from app.config import BackendConfig, KeyPolicy, Settings
    backend = BackendConfig("x", "http://x/v1", "m", "sk-SECRET-123", kind="hosted")
    settings = Settings(backends=[backend], keys={"gw-key": KeyPolicy("demo")})
    assert "sk-SECRET-123" not in repr(backend)
    assert "sk-SECRET-123" not in repr(settings) and "sk-SECRET-123" not in str(settings)
    # The callers' gateway keys are the dict's keys: just as secret.
    assert "gw-key" not in repr(settings)


def test_backend_kind_is_required(monkeypatch):
    # Required, not defaulted: a forgotten kind would silently route local traffic as hosted.
    monkeypatch.setenv("BACKENDS", json.dumps([{"name": "x", "base_url": "http://x/v1", "model": "m"}]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    with pytest.raises(ValueError, match="kind"):
        load_settings()
