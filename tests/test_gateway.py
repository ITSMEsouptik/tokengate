import httpx
import pytest

from app.config import load_settings
from tests.conftest import KEY

AUTH = {"Authorization": f"Bearer {KEY}"}
BODY = {"messages": [{"role": "user", "content": "hello"}]}


async def post(client, body=BODY, headers=AUTH):
    return await client.post("/v1/chat/completions", json=body, headers=headers)


# ---- fallback --------------------------------------------------------------

@pytest.mark.parametrize(
    "failure, outcome",
    [
        (500, "http_500"),
        (503, "http_503"),
        (429, "http_429"),
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.ConnectError("refused"), "connect_error"),
    ],
)
async def test_falls_back_on_retryable_failure(make_client, failure, outcome):
    client, fake = await make_client({"a": failure, "b": 200})
    r = await post(client)
    assert r.status_code == 200
    assert r.headers["x-tokengate-backend"] == "b"
    assert r.headers["x-tokengate-fallback"] == "true"
    assert fake.calls == ["a.test", "b.test"]
    # the request was rewritten for each backend's own model
    assert [b["model"] for b in fake.bodies] == ["model-a", "model-b"]


@pytest.mark.parametrize("status", [400, 401, 404])
async def test_does_not_fall_back_on_client_error(make_client, status):
    client, fake = await make_client({"a": status, "b": 200})
    r = await post(client)
    assert r.status_code == status
    assert fake.calls == ["a.test"]  # b was never tried


async def test_first_backend_ok_means_no_fallback(make_client):
    client, fake = await make_client({"a": 200, "b": 200})
    r = await post(client)
    assert r.headers["x-tokengate-fallback"] == "false"
    assert fake.calls == ["a.test"]


async def test_all_backends_down_returns_502_with_error_body(make_client):
    client, fake = await make_client({"a": 500, "b": httpx.ConnectError("x")})
    r = await post(client)
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "upstream_unavailable"
    assert fake.calls == ["a.test", "b.test"]


async def test_demo_records_every_attempt(make_client):
    client, _ = await make_client({"a": httpx.ReadTimeout("slow"), "b": 200})
    r = await client.post("/demo/chat", json={"prompt": "hi"})
    gw = r.json()["gateway"]
    assert [(a["backend"], a["outcome"]) for a in gw["attempts"]] == [("a", "timeout"), ("b", "ok")]
    assert gw["backend"] == "b" and gw["fell_back"] is True
    assert r.json()["reply"] == "from b.test"


# ---- auth ------------------------------------------------------------------

@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}])
async def test_missing_or_wrong_key_is_401(make_client, headers):
    client, fake = await make_client({"a": 200})
    r = await post(client, headers=headers)
    assert r.status_code == 401
    assert fake.calls == []


async def test_stream_true_is_rejected(make_client):
    client, _ = await make_client({"a": 200})
    r = await post(client, {**BODY, "stream": True})
    assert r.status_code == 400


async def test_empty_messages_is_400(make_client):
    client, _ = await make_client({"a": 200})
    assert (await post(client, {"messages": []})).status_code == 400


# ---- limits ----------------------------------------------------------------

async def test_rpm_limit_returns_429_with_retry_after(make_client):
    client, _ = await make_client({"a": 200}, rpm=2)
    assert (await post(client)).status_code == 200
    assert (await post(client)).status_code == 200
    r = await post(client)
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) >= 1
    assert r.json()["error"]["type"] == "rate_limited"


async def test_exhausted_daily_budget_returns_429(make_client):
    # each fake reply uses 8 tokens; budget of 8 is spent after one call.
    # max_tokens=2 so the up-front reservation (2 prompt + 2 cap = 4) fits in 8.
    client, fake = await make_client({"a": 200}, daily_tokens=8)
    body = {**BODY, "max_tokens": 2}
    assert (await post(client, body)).status_code == 200
    r = await post(client, body)
    assert r.status_code == 429
    assert r.json()["error"]["type"] == "budget_exhausted"
    assert fake.calls == ["a.test"]  # no upstream call once the budget is gone


# ---- demo endpoint ---------------------------------------------------------

async def test_demo_empty_prompt_is_400(make_client):
    client, _ = await make_client({"a": 200})
    for prompt in ("", "   "):
        assert (await client.post("/demo/chat", json={"prompt": prompt})).status_code == 400


async def test_demo_per_ip_limit(make_client):
    # one trusted proxy in front, so the X-Forwarded-For entry it adds is believed
    client, _ = await make_client({"a": 200}, demo_ip_rpm=2, trusted_proxy_hops=1)
    ip1 = {"X-Forwarded-For": "1.1.1.1"}
    for _ in range(2):
        assert (await client.post("/demo/chat", json={"prompt": "hi"}, headers=ip1)).status_code == 200
    r = await client.post("/demo/chat", json={"prompt": "hi"}, headers=ip1)
    assert r.status_code == 429 and "retry-after" in r.headers
    # a different visitor is unaffected
    other = await client.post("/demo/chat", json={"prompt": "hi"}, headers={"X-Forwarded-For": "2.2.2.2"})
    assert other.status_code == 200


async def test_demo_caps_max_tokens(make_client):
    client, fake = await make_client({"a": 200})
    await client.post("/demo/chat", json={"prompt": "hi", "max_tokens": 99999})
    assert fake.bodies[0]["max_tokens"] == 400


# ---- misc ------------------------------------------------------------------

async def test_healthz_metrics_and_index(make_client):
    client, _ = await make_client({"a": 200})
    assert (await client.get("/healthz")).json()["status"] == "ok"
    assert "tokengate_requests_total" in (await client.get("/metrics")).text
    page = await client.get("/")
    assert page.status_code == 200 and "TokenGate" in page.text


def test_startup_fails_without_env(monkeypatch):
    monkeypatch.delenv("BACKENDS", raising=False)
    monkeypatch.delenv("GATEWAY_KEYS", raising=False)
    with pytest.raises(RuntimeError):
        load_settings()


def test_startup_fails_with_empty_backends(monkeypatch):
    monkeypatch.setenv("BACKENDS", "[]")
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    with pytest.raises(ValueError):
        load_settings()
