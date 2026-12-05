"""Build step 6: GET /v1/models lists the routes (milestone C1) and GET /readyz reports
each backend's state (C7): breaker, calls in flight and, for local backends, whether a
live probe reached them.
"""
import httpx
import pytest

from tests.conftest import KEY
from tests.test_call_log import MemoryWriter

AUTH = {"Authorization": f"Bearer {KEY}"}
KINDS = {"a": "local", "b": "hosted"}
ROUTES = {"local": ["a"], "cloud": ["b"], "article": ["a", "b"]}


# ---- /v1/models -------------------------------------------------------------------

async def test_models_lists_every_route_in_openai_form(make_client):
    client, _ = await make_client({"a": 200, "b": 200}, kinds=KINDS, routes=ROUTES, default_route="article")
    r = await client.get("/v1/models", headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == ["local", "cloud", "article"]
    assert all(m["object"] == "model" and m["owned_by"] == "tokengate" for m in body["data"])
    # Which X-TG-Route values make sense for each route.
    assert {m["id"]: m["kinds"] for m in body["data"]} == {
        "local": ["local"], "cloud": ["hosted"], "article": ["local", "hosted"]}


async def test_models_needs_a_key(make_client):
    client, _ = await make_client({"a": 200})
    r = await client.get("/v1/models")
    assert r.status_code == 401 and r.json()["error"]["type"] == "unauthorized"


async def test_hosted_only_mode_lists_only_routes_it_can_serve(make_client):
    client, _ = await make_client({"a": 200, "b": 200}, kinds=KINDS, routes=ROUTES, default_route="article",
                                  mode="hosted-only")
    body = (await client.get("/v1/models", headers=AUTH)).json()
    assert {m["id"]: m["kinds"] for m in body["data"]} == {"cloud": ["hosted"], "article": ["hosted"]}


async def test_without_routes_the_one_default_route_is_listed(make_client):
    client, _ = await make_client({"a": 200, "b": 200})
    body = (await client.get("/v1/models", headers=AUTH)).json()
    assert [m["id"] for m in body["data"]] == ["default"]


# ---- /readyz ----------------------------------------------------------------------

def probe(status=200, error=None):
    """A backend that answers the readiness probe (GET .../models) and chat calls."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            if error:
                raise error
            return httpx.Response(status, json={"data": []})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    return handler


async def test_ready_when_backends_are_fine(make_client):
    client, fake = await make_client({"a": probe(), "b": probe()}, kinds=KINDS)
    r = await client.get("/readyz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready" and body["budget_restored"] is True
    a, b = body["backends"]
    assert a == {"name": "a", "kind": "local", "breaker": "closed", "in_flight": 0, "max_in_flight": None,
                 "reachable": True, "usable": True}
    assert b["name"] == "b" and b["reachable"] is None and b["usable"] is True
    # Only local backends are probed: a hosted probe would need the provider key and
    # tells little (the provider is "up" while our key may be refused).
    assert fake.calls == ["a.test"]


@pytest.mark.parametrize("behaviour", [probe(error=httpx.ConnectError("refused")), probe(status=503)])
async def test_a_local_backend_that_does_not_answer_is_down_but_hosted_keeps_us_ready(make_client, behaviour):
    client, _ = await make_client({"a": behaviour, "b": probe()}, kinds=KINDS)
    r = await client.get("/readyz")
    assert r.status_code == 200
    a, b = r.json()["backends"]
    assert (a["reachable"], a["usable"]) == (False, False) and b["usable"] is True


async def test_a_404_from_the_probe_still_means_the_server_is_up(make_client):
    client, _ = await make_client({"a": probe(status=404)}, kinds={"a": "local"})
    r = await client.get("/readyz")
    assert r.status_code == 200 and r.json()["backends"][0]["reachable"] is True


async def test_not_ready_when_no_backend_can_serve(make_client):
    client, _ = await make_client({"a": probe(error=httpx.ConnectError("refused")), "b": 500},
                                  kinds=KINDS, options={"b": {"breaker_failures": 1}})
    # One failed call opens b's breaker.
    await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]},
                      headers={**AUTH, "X-TG-Route": "hosted"})
    r = await client.get("/readyz")
    assert r.status_code == 503 and r.json()["status"] == "not_ready"
    a, b = r.json()["backends"]
    assert b["breaker"] == "open" and b["usable"] is False and a["usable"] is False


async def test_hosted_is_unusable_until_the_budget_is_restored(make_client):
    class Down(MemoryWriter):
        async def spent_today(self, since):
            raise ConnectionError("database down")

    client, _ = await make_client({"a": probe(), "b": probe()}, kinds=KINDS, call_log=Down())
    r = await client.get("/readyz")
    body = r.json()
    assert r.status_code == 200 and body["budget_restored"] is False  # local still serves
    a, b = body["backends"]
    assert a["usable"] is True and b["usable"] is False


async def test_readyz_needs_no_key_and_hides_urls_and_keys(make_client):
    client, _ = await make_client({"a": probe()}, kinds={"a": "local"})
    r = await client.get("/readyz")
    assert r.status_code == 200 and "http://" not in r.text and "api_key" not in r.text
