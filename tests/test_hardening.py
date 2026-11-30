"""Regression tests for the v0.1.1 hardening fixes. Each one failed on v0.1 (e3dc7a2)."""
import asyncio

import httpx
import pytest

from app.limits import DailyTokenBudget
from tests.conftest import KEY, ok_body

AUTH = {"Authorization": f"Bearer {KEY}"}
BODY = {"messages": [{"role": "user", "content": "hello"}]}  # 5 chars -> prompt estimate 2


async def post(client, body=BODY):
    return await client.post("/v1/chat/completions", json=body, headers=AUTH)


async def demo(client, xff=None):
    headers = {"X-Forwarded-For": xff} if xff is not None else {}
    return await client.post("/demo/chat", json={"prompt": "hi"}, headers=headers)


# ---- 1. X-Forwarded-For spoofing -------------------------------------------

async def test_xff_ignored_without_trusted_proxy(make_client):
    # No proxy of ours in front: a client inventing a new X-Forwarded-For per
    # request must not get a fresh rate-limit bucket each time.
    client, _ = await make_client({"a": 200}, demo_ip_rpm=1)
    assert (await demo(client, "1.1.1.1")).status_code == 200
    assert (await demo(client, "2.2.2.2")).status_code == 429


async def test_xff_uses_entry_added_by_trusted_proxy(make_client):
    # One proxy appends the real client (9.9.9.9); everything left of it is forged.
    client, _ = await make_client({"a": 200}, demo_ip_rpm=1, trusted_proxy_hops=1)
    assert (await demo(client, "1.1.1.1, 9.9.9.9")).status_code == 200
    assert (await demo(client, "2.2.2.2, 9.9.9.9")).status_code == 429
    assert (await demo(client, "1.1.1.1, 8.8.8.8")).status_code == 200  # a real other visitor


async def test_xff_shorter_than_hop_count_falls_back_to_peer(make_client):
    # Two proxies expected but only one entry: the header cannot be trusted,
    # so both requests count against the socket peer.
    client, _ = await make_client({"a": 200}, demo_ip_rpm=1, trusted_proxy_hops=2)
    assert (await demo(client, "1.1.1.1")).status_code == 200
    assert (await demo(client, "2.2.2.2")).status_code == 429


# ---- 2. token budget race --------------------------------------------------

async def test_concurrent_requests_cannot_overspend_budget(make_client):
    # Worst case per request: 2 (prompt) + 10 (cap) = 12; a budget of 20 fits one.
    client, fake = await make_client({"a": 200}, delay_s=0.05, daily_tokens=20)
    body = {**BODY, "max_tokens": 10}
    responses = await asyncio.gather(*(post(client, body) for _ in range(20)))
    statuses = sorted(r.status_code for r in responses)
    assert statuses == [200] + [429] * 19
    assert len(fake.calls) == 1


async def test_budget_429_says_how_many_tokens_are_left(make_client):
    client, fake = await make_client({"a": 200}, daily_tokens=50)
    r = await post(client, {**BODY, "max_tokens": 100})
    assert r.status_code == 429
    assert r.json()["error"]["type"] == "budget_exhausted"
    assert "50" in r.json()["error"]["message"]
    assert fake.calls == []


async def test_default_completion_cap_is_sent_upstream(make_client):
    client, fake = await make_client({"a": 200}, default_max_tokens=64)
    await post(client)
    await post(client, {**BODY, "max_tokens": 7})
    assert fake.bodies[0]["max_tokens"] == 64
    assert fake.bodies[1]["max_tokens"] == 7


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("value", [0, -1, "10", 1.5, True])
async def test_completion_cap_must_be_positive_int(make_client, field, value):
    client, fake = await make_client({"a": 200})
    r = await post(client, {**BODY, field: value})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request"
    assert fake.calls == []


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
async def test_null_completion_cap_means_use_the_default(make_client, field):
    # Some OpenAI-style clients send null for "not set"; treat it as absent.
    client, fake = await make_client({"a": 200}, default_max_tokens=64)
    r = await post(client, {**BODY, field: None})
    assert r.status_code == 200
    assert fake.bodies[0]["max_tokens"] == 64
    assert field == "max_tokens" or field not in fake.bodies[0]


async def test_reservation_released_when_all_backends_fail(make_client):
    # Reserve 2 + 90 = 92 of 100. If the failed call kept its hold, the
    # second attempt would be refused with 429 instead of reaching the backend.
    client, fake = await make_client({"a": 500}, daily_tokens=100)
    body = {**BODY, "max_tokens": 90}
    assert (await post(client, body)).status_code == 502
    assert (await post(client, body)).status_code == 502
    assert len(fake.calls) == 2


@pytest.mark.parametrize("stream", [False, True])
async def test_reservation_released_when_the_client_cancels_before_a_reply(make_client, stream):
    # The client goes away while the first backend call is still waiting. The hold of
    # 2 + 90 = 92 must be released, or the next request (needing 92 of 100) gets 429.
    # Cancellation is a BaseException, not an Exception: an `except Exception` would miss it.
    started = asyncio.Event()

    async def first_call_hangs(request):
        if not started.is_set():
            started.set()
            await asyncio.Event().wait()  # never answers
        return httpx.Response(200, json=ok_body())

    client, fake = await make_client({"a": first_call_hangs}, daily_tokens=100)
    body = {**BODY, "max_tokens": 90}
    task = asyncio.create_task(post(client, {**body, "stream": stream}))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (await post(client, body)).status_code == 200
    assert len(fake.calls) == 2


async def test_stream_refused_for_budget_never_calls_a_backend(make_client):
    client, fake = await make_client({"a": 200}, daily_tokens=50)
    r = await post(client, {**BODY, "stream": True, "max_tokens": 90})
    assert r.status_code == 429 and r.json()["error"]["type"] == "budget_exhausted"
    assert fake.calls == []


@pytest.mark.parametrize("prompt", ["lots", True, 10**30])
async def test_untrusted_usage_numbers_count_as_zero(make_client, prompt):
    # The non-streamed path shares token_count with the streamed one, but each path needs
    # its own test: otherwise it could stop using the shared rule and no test would notice.
    weird = {**ok_body(), "usage": {"prompt_tokens": prompt, "completion_tokens": -5}}
    client, _ = await make_client({"a": httpx.Response(200, json=weird)})
    r = await demo(client)
    assert r.status_code == 200
    assert r.json()["gateway"]["tokens_remaining_today"] == 10_000


def test_budget_reserve_settle_release():
    b = DailyTokenBudget(today=lambda: "2026-11-29")
    assert b.try_reserve("k", 60, 100)
    assert not b.try_reserve("k", 50, 100)  # reserved tokens count as used
    b.settle("k", 60, 8)
    assert b.remaining("k", 100) == 92
    assert b.try_reserve("k", 50, 100)
    b.release("k", 50)
    assert b.remaining("k", 100) == 92


# ---- 3. upstream 200 with an unusable body ---------------------------------

@pytest.mark.parametrize(
    "bad",
    [httpx.Response(200, text="<html>oops</html>"), httpx.Response(200, json=["not", "an", "object"])],
)
async def test_unusable_200_body_falls_back(make_client, bad):
    client, fake = await make_client({"a": bad, "b": 200})
    r = await client.post("/demo/chat", json={"prompt": "hi"})
    assert r.status_code == 200
    attempts = [(a["backend"], a["outcome"]) for a in r.json()["gateway"]["attempts"]]
    assert attempts == [("a", "bad_response"), ("b", "ok")]
    assert r.json()["reply"] == "from b.test"


async def test_unusable_200_body_with_no_backend_left_is_502(make_client):
    client, _ = await make_client({"a": httpx.Response(200, text="not json")})
    r = await post(client)
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "upstream_unavailable"


# ---- 4. request body that is JSON but not an object ------------------------

@pytest.mark.parametrize("raw", [b"[1, 2]", b'"hello"', b"null", b"42"])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/demo/chat"])
async def test_non_object_json_body_is_400(make_client, path, raw):
    client, fake = await make_client({"a": 200})
    headers = {**AUTH, "Content-Type": "application/json"}
    r = await client.post(path, content=raw, headers=headers)
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request"
    assert fake.calls == []
