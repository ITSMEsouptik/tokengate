import asyncio
import json

import httpx
import pytest
from httpx import ASGITransport
from prometheus_client import REGISTRY

from app.config import load_settings
from app.main import create_app
from app.streaming import MAX_TOKEN_COUNT, token_count
from tests.conftest import KEY, NO_PRICE, FakeBackends, make_settings, ok_body

AUTH = {"Authorization": f"Bearer {KEY}"}
BODY = {"messages": [{"role": "user", "content": "hello"}], "stream": True}


def delta(text=None, finish=None, **extra):
    d = {} if text is None else {"content": text}
    return {"choices": [{"index": 0, "delta": {**d, **extra}, "finish_reason": finish}]}


ROLE = delta(role="assistant")
USAGE = {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
GOOD = [ROLE, delta("Hel"), delta("lo"), delta(finish="stop"), USAGE, "[DONE]"]


def sse(*events):
    """A backend handler. Events: dict/str are sent, a float sleeps, an exception is raised."""

    async def body():
        for event in events:
            if isinstance(event, float):
                await asyncio.sleep(event)
            elif isinstance(event, Exception):
                raise event
            else:
                data = event if isinstance(event, str) else json.dumps(event)
                yield f"data: {data}\n\n".encode()

    return lambda request: httpx.Response(200, content=body(), headers={"content-type": "text/event-stream"})


async def post(client, body=BODY):
    return await client.post("/v1/chat/completions", json=body, headers=AUTH)


def events(response):
    return [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]


def text_of(response):
    chunks = [json.loads(e) for e in events(response) if e != "[DONE]"]
    return "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0


def tokens(backend, kind):
    return sample("tokengate_tokens_total", key="demo", backend=backend, kind=kind)


def streams(backend, outcome):
    return sample("tokengate_streams_total", backend=backend, outcome=outcome)


# ---- the normal case ---------------------------------------------------------

async def test_relays_stream_and_charges_reported_usage(make_client):
    client, fake = await make_client({"a": sse(*GOOD)})
    before = tokens("a", "prompt"), tokens("a", "completion"), streams("a", "completed")
    r = await post(client)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-tokengate-backend"] == "a"
    assert r.headers["x-tokengate-fallback"] == "false"
    assert text_of(r) == "Hello"
    assert events(r)[-1] == "[DONE]"
    assert fake.bodies[0]["stream"] is True
    assert fake.bodies[0]["stream_options"]["include_usage"] is True
    after = tokens("a", "prompt"), tokens("a", "completion"), streams("a", "completed")
    assert [x - y for x, y in zip(after, before, strict=True)] == [7, 2, 1]


@pytest.mark.parametrize("wants, expected", [(False, False), (True, True)])
async def test_usage_event_only_reaches_clients_that_ask(make_client, wants, expected):
    client, _ = await make_client({"a": sse(*GOOD)})
    body = {**BODY, "stream_options": {"include_usage": True}} if wants else BODY
    r = await post(client, body)
    assert ('"usage"' in r.text) is expected


async def test_empty_but_finished_reply_falls_back(make_client):
    # Was "a success" until real Claude and Ollama showed what an empty reply costs the
    # caller (LIMITS L-073, owner decision 2026-12-03). Details: tests/test_empty_reply.py.
    client, fake = await make_client({"a": sse(ROLE, delta(finish="length"), "[DONE]"), "b": sse(*GOOD)})
    r = await post(client)
    assert r.status_code == 200 and events(r)[-1] == "[DONE]"
    assert fake.calls == ["a.test", "b.test"]


@pytest.mark.parametrize(
    "first", [delta(reasoning="hmm"), delta(tool_calls=[{"index": 0}])], ids=["reasoning", "tool-call"]
)
async def test_reasoning_and_tool_calls_count_as_tokens(make_client, first):
    # the stream breaks right after this event; no fallback proves it counted as a token
    client, fake = await make_client({"a": sse(ROLE, first), "b": sse(*GOOD)})
    r = await post(client)
    assert r.headers["x-tokengate-backend"] == "a" and fake.calls == ["a.test"]


# ---- fallback happens only before the first token ----------------------------

@pytest.mark.parametrize(
    "broken",
    [
        500,
        429,
        httpx.ConnectError("refused"),
        httpx.ConnectTimeout("slow"),
        sse(ROLE, httpx.ReadError("reset")),
        sse(ROLE),  # ends with no token and no finish reason
        sse("[DONE]"),
        sse({"error": {"message": "model crashed"}}),
        sse("not json"),
        lambda request: httpx.Response(200, json=ok_body()),  # ignored stream=true
        sse({"choices": 5}),
        sse({"choices": [{"delta": "x"}]}),
    ],
    ids=["500", "429", "refused", "connect-timeout", "reset", "early-end", "bare-done",
         "error-event", "bad-json", "not-sse", "choices-not-list", "delta-not-object"],
)
async def test_falls_back_before_first_token(make_client, broken):
    client, fake = await make_client({"a": broken, "b": sse(*GOOD)})
    r = await post(client)
    assert r.status_code == 200
    assert r.headers["x-tokengate-backend"] == "b"
    assert r.headers["x-tokengate-fallback"] == "true"
    assert text_of(r) == "Hello"
    assert fake.calls == ["a.test", "b.test"]


async def test_slow_first_token_falls_back(make_client):
    client, fake = await make_client(
        {"a": sse(ROLE, 1.0, delta("late")), "b": sse(*GOOD)},
        options={"a": {"first_token_timeout_s": 0.05}},
    )
    before = sample("tokengate_backend_attempts_total", backend="a", outcome="timeout")
    r = await post(client)
    assert text_of(r) == "Hello" and fake.calls == ["a.test", "b.test"]
    assert sample("tokengate_backend_attempts_total", backend="a", outcome="timeout") == before + 1


async def test_first_token_limit_does_not_apply_after_the_first_token(make_client):
    client, _ = await make_client(
        {"a": sse(delta("a"), 0.1, delta("b"), delta(finish="stop"), "[DONE]")},
        options={"a": {"first_token_timeout_s": 0.05}},
    )
    r = await post(client)
    assert text_of(r) == "ab" and events(r)[-1] == "[DONE]"


@pytest.mark.parametrize("status", [400, 404, 422])
async def test_stream_client_error_is_returned_without_fallback(make_client, status):
    client, fake = await make_client({"a": status, "b": sse(*GOOD)})
    r = await post(client)
    assert r.status_code == status
    assert r.json()["error"]["message"] == f"upstream {status}"
    assert fake.calls == ["a.test"]


async def test_all_backends_failing_gives_json_502(make_client):
    client, _ = await make_client({"a": 500, "b": sse(ROLE)})
    r = await post(client)
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "upstream_unavailable"


# ---- failures after the first token ------------------------------------------

@pytest.mark.parametrize(
    "tail",
    [[httpx.ReadError("reset")], [], [{"error": {"message": "oom"}}], ["not json"], [{"choices": [{"delta": "x"}]}]],
    ids=["reset", "early-end", "error-event", "bad-json", "delta-not-object"],
)
async def test_mid_stream_failure_is_reported_not_retried(make_client, tail):
    client, fake = await make_client({"a": sse(delta("partial answer"), *tail), "b": sse(*GOOD)})
    before = tokens("a", "completion"), streams("a", "upstream_error")
    r = await post(client)
    assert r.status_code == 200  # the status was already sent
    assert text_of(r) == "partial answer"
    assert json.loads(events(r)[-1])["error"]["type"] == "upstream_error"
    assert "[DONE]" not in r.text
    assert fake.calls == ["a.test"]
    assert tokens("a", "completion") == before[0] + 4  # 14 characters, estimated
    assert streams("a", "upstream_error") == before[1] + 1


async def test_total_timeout_ends_the_stream(make_client):
    client, _ = await make_client({"a": sse(delta("a"), 1.0, delta("b"))}, options={"a": {"timeout_s": 0.1}})
    r = await post(client)
    assert json.loads(events(r)[-1])["error"]["type"] == "timeout"
    assert "[DONE]" not in r.text


async def test_missing_usage_is_estimated_and_spends_the_budget(make_client):
    # Reserves 2 + 10 of 50; the estimate for 400 characters (100 tokens) then spends it all.
    client, _ = await make_client({"a": sse(delta("x" * 400), delta(finish="stop"), "[DONE]")}, daily_inr=50)
    body = {**BODY, "max_tokens": 10}
    before = sample("tokengate_estimated_usage_total", backend="a")
    assert (await post(client, body)).status_code == 200
    assert sample("tokengate_estimated_usage_total", backend="a") == before + 1
    r = await post(client, body)
    assert r.status_code == 429 and r.json()["error"]["type"] == "budget_exhausted"


@pytest.mark.parametrize("odd", ["lots", {"n": 1}, -500, True, 10**30])
async def test_odd_usage_numbers_still_end_the_stream_and_release_the_hold(make_client, odd):
    # Usage is untrusted upstream data. A string or dict used to raise inside settle: no
    # [DONE], no log line, and the hold of 22 leaked, so the second request got 429.
    # A negative count crashed the token metric, and could cancel out real usage in the
    # same reply. True is an int in Python and must not count as 1, and an absurd count
    # must not use up the day's budget. All count as 0, as in the non-streamed path.
    usage = {"choices": [], "usage": {"prompt_tokens": odd, "completion_tokens": 2}}
    lines = []
    client, _ = await make_client(
        {"a": sse(ROLE, delta("hi"), delta(finish="stop"), usage, "[DONE]")}, daily_inr=40, log_sink=lines.append
    )
    body = {**BODY, "max_tokens": 20}
    for _ in range(2):
        r = await post(client, body)
        assert r.status_code == 200 and events(r)[-1] == "[DONE]"
    assert len(lines) == 2
    assert [json.loads(line)["prompt_tokens"] for line in lines] == [0, 0]
    r = await post(client, {**BODY, "max_tokens": 40})
    assert r.status_code == 429 and "INR 36.0000 left" in r.json()["error"]["message"]


def test_token_count_accepts_up_to_the_ceiling():
    assert token_count(MAX_TOKEN_COUNT) == MAX_TOKEN_COUNT
    assert token_count(MAX_TOKEN_COUNT + 1) == 0
    assert token_count(1) == 1 and token_count(0) == 0


# ---- budget reservation --------------------------------------------------------

async def test_concurrent_streams_cannot_overspend_budget(make_client):
    # Each stream reserves 2 (prompt) + 20 (cap) = 22; a budget of 30 fits one at a time.
    client, _ = await make_client({"a": sse(*GOOD)}, delay_s=0.05, daily_inr=30)
    body = {**BODY, "max_tokens": 20}
    results = await asyncio.gather(*[post(client, body) for _ in range(10)])
    codes = sorted(r.status_code for r in results)
    assert codes == [200] + [429] * 9


async def test_completed_stream_settles_to_reported_usage(make_client):
    # Each hold of 22 is swapped for the reported 7 + 2 = 9. Without settling, only one
    # stream would fit in 40; with it, three do (27 used), then 13 is too little to hold 22.
    client, _ = await make_client({"a": sse(*GOOD)}, daily_inr=40)
    body = {**BODY, "max_tokens": 20}
    for _ in range(3):
        assert (await post(client, body)).status_code == 200
    r = await post(client, body)
    assert r.status_code == 429 and "INR 13.0000 left" in r.json()["error"]["message"]


async def test_stream_hold_released_when_no_backend_starts(make_client):
    # If the failed attempt kept its hold of 92, the second request would get 429, not 502.
    client, _ = await make_client({"a": 500}, daily_inr=100)
    body = {**BODY, "max_tokens": 90}
    assert (await post(client, body)).status_code == 502
    assert (await post(client, body)).status_code == 502


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_client_disconnect_is_charged_and_closes_upstream(spec_version):
    """ASGITransport buffers whole replies, so drive the ASGI app directly and hang up mid-stream."""
    closed = asyncio.Event()

    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                yield f"data: {json.dumps(delta('word '))}\n\n".encode()
                await asyncio.sleep(0.005)

        async def aclose(self):
            closed.set()

    fake = FakeBackends({"a": lambda request: httpx.Response(200, stream=Endless())})
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    app = create_app(make_settings(names=("a",)), upstream)
    before = tokens("a", "completion"), streams("a", "cancelled")

    gone = asyncio.Event()
    inbox = [{"type": "http.request", "body": json.dumps(BODY).encode(), "more_body": False}]
    sent = []

    async def receive():
        if inbox:
            return inbox.pop()
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if gone.is_set() and spec_version == "2.4":
            raise OSError("client gone")
        sent.append(message)
        if len(sent) >= 4:  # headers and three chunks
            gone.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": spec_version}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
        "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1), "server": ("gw", 80),
        "headers": [(b"authorization", f"Bearer {KEY}".encode()), (b"content-type", b"application/json")],
    }
    async with app.router.lifespan_context(app):
        try:
            await asyncio.wait_for(app(scope, receive, send), 2)
        except Exception as e:  # on 2.4 Starlette raises ClientDisconnect
            assert type(e).__name__ == "ClientDisconnect"
    await upstream.aclose()

    assert closed.is_set()
    assert streams("a", "cancelled") == before[1] + 1
    assert tokens("a", "completion") >= before[0] + 3


async def test_stream_respects_rate_limit(make_client):
    client, _ = await make_client({"a": sse(*GOOD)}, rpm=1)
    await post(client)
    r = await post(client)
    assert r.status_code == 429 and "retry-after" in r.headers


# ---- backend options ---------------------------------------------------------

async def test_non_stream_total_timeout_falls_back():
    async def handler(request):
        if request.url.host == "a.test":
            await asyncio.sleep(1)
        return httpx.Response(200, json=ok_body("from b"))

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(make_settings(options={"a": {"timeout_s": 0.05}}), upstream)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://gw") as client:
            r = await client.post("/v1/chat/completions", json={"messages": BODY["messages"]}, headers=AUTH)
    await upstream.aclose()
    assert r.status_code == 200 and r.headers["x-tokengate-backend"] == "b"


async def test_extra_body_goes_to_its_backend_only(make_client):
    extra = {"reasoning_effort": "none", "model": "sneaky", "stream": False}
    client, fake = await make_client({"a": 500, "b": sse(*GOOD)}, options={"a": {"extra_body": extra}})
    await post(client)
    first, second = fake.bodies
    assert first["reasoning_effort"] == "none"
    assert first["model"] == "model-a" and first["stream"] is True
    assert "reasoning_effort" not in second


def test_timeout_and_extra_body_settings_are_parsed(monkeypatch):
    backend = {"name": "local", "kind": "local", "base_url": "http://x/v1", "model": "m", "timeout_s": 300,
               "connect_timeout_s": 1, "first_token_timeout_s": 90, "extra_body": {"k": 1}}
    hosted = {"name": "h", "kind": "hosted", "base_url": "http://y", "model": "m", **NO_PRICE}
    monkeypatch.setenv("BACKENDS", json.dumps([backend, hosted]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    local, hosted = load_settings().backends
    assert (local.timeout_s, local.connect_timeout_s, local.first_token_timeout_s) == (300, 1, 90)
    assert local.extra_body == {"k": 1}
    assert (hosted.connect_timeout_s, hosted.first_token_timeout_s, hosted.extra_body) == (5, None, {})

    monkeypatch.setenv("BACKENDS", json.dumps([{**backend, "extra_body": [1]}]))
    with pytest.raises(ValueError):
        load_settings()
