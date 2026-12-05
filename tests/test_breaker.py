"""BackendHealth: the circuit breaker and the in-flight count, with an injected clock."""
import asyncio
import json

import httpx
import pytest

from app.breaker import BackendHealth, is_failure
from app.config import load_settings
from tests.conftest import KEY, NO_PRICE, ok_body
from tests.test_streaming import GOOD, ROLE, delta, sample, sse


def make(failures=3, cooldown=30, max_in_flight=None):
    now = [0.0]
    h = BackendHealth("x", failures_to_open=failures, cooldown_s=cooldown,
                      max_in_flight=max_in_flight, clock=lambda: now[0])
    return h, now


def call(h, outcome):
    """One whole call: admit, record, release. Returns the skip reason, if skipped."""
    skip, trial = h.admit()
    if skip:
        return skip
    h.record(outcome, trial)
    h.release()
    return None


@pytest.mark.parametrize("outcome, failure", [
    ("timeout", True), ("connect_error", True), ("bad_response", True), ("bad_stream", True),
    ("http_500", True), ("http_503", True), ("http_429", True),
    ("auth_rejected", True),
    ("http_400", False), ("http_404", False), ("empty_reply", False), ("ok", False),
])
def test_which_outcomes_count_as_failures(outcome, failure):
    assert is_failure(outcome) is failure


def test_opens_after_n_failures_in_a_row():
    h, _ = make(failures=3)
    for _ in range(2):
        call(h, "timeout")
    assert h.state == "closed"
    call(h, "timeout")
    assert h.state == "open"
    assert call(h, "ok") == "breaker_open"  # skipped, not called


def test_a_success_resets_the_count():
    h, _ = make(failures=3)
    for outcome in ["timeout", "timeout", "ok", "timeout", "timeout"]:
        call(h, outcome)
    assert h.state == "closed"


def test_client_errors_dont_count():
    # A 4xx means the request was wrong and the backend answered: it is up.
    h, _ = make(failures=2)
    for outcome in ["timeout", "http_400", "timeout"]:
        call(h, outcome)
    assert h.state == "closed"


def test_half_open_after_cooldown_lets_one_trial_through():
    h, now = make(failures=1, cooldown=30)
    call(h, "timeout")
    now[0] = 29.9
    assert h.admit() == ("breaker_open", False)
    now[0] = 30
    assert h.admit() == (None, True)  # the trial
    assert h.state == "half_open"
    assert h.admit() == ("breaker_open", False)  # everyone else waits for its result


def test_skipping_agrees_with_admit_without_changing_anything():
    # /readyz asks "would a call be skipped now?" without starting a trial.
    h, now = make(failures=1, cooldown=30)
    assert h.skipping() is False
    call(h, "timeout")
    now[0] = 29.9
    assert h.skipping() is True
    now[0] = 30
    assert h.skipping() is False and h.state == "open"  # cooldown over; nothing changed
    assert h.admit() == (None, True)  # the trial
    assert h.skipping() is True  # others wait for the trial's result
    h.record("ok", trial=True)
    h.release()
    assert h.skipping() is False


def test_trial_success_closes():
    h, now = make(failures=1, cooldown=30)
    call(h, "timeout")
    now[0] = 30
    assert call(h, "ok") is None
    assert h.state == "closed" and h.failures == 0


def test_trial_failure_opens_again_with_a_new_cooldown():
    h, now = make(failures=3, cooldown=30)
    for _ in range(3):
        call(h, "timeout")
    now[0] = 30
    call(h, "connect_error")  # one failed trial is enough, not three
    assert h.state == "open"
    now[0] = 59
    assert h.admit() == ("breaker_open", False)
    now[0] = 60
    assert h.admit() == (None, True)


def test_cancelled_trial_frees_the_slot():
    # Otherwise a client hanging up during the trial would block the backend for good.
    h, now = make(failures=1, cooldown=30)
    call(h, "timeout")
    now[0] = 30
    _, trial = h.admit()
    h.record("cancelled", trial)
    h.release()
    assert h.state == "half_open"
    assert h.admit() == (None, True)


def test_a_late_result_does_not_end_someone_elses_trial():
    # A call admitted while closed finishes during a trial: the trial slot stays taken.
    h, now = make(failures=1, cooldown=30)
    _, slow_trial = h.admit()  # slow call, admitted while closed
    call(h, "timeout")  # opens the breaker
    now[0] = 30
    _, trial = h.admit()
    assert trial
    h.record("http_400", slow_trial)  # the slow call ends with an answer: closes the breaker
    h.release()
    assert h.state == "closed"
    h.record("timeout", trial)  # the trial fails: open again
    h.release()
    assert h.state == "open"
    now[0] = 60
    assert h.admit() == (None, True)  # a fresh trial is allowed, not blocked by a stale flag


def test_a_late_result_leaves_a_running_trial_alone():
    # During a trial, a call admitted earlier ends: everyone else must still wait.
    h, now = make(failures=1, cooldown=30)
    _, slow_trial = h.admit()
    call(h, "timeout")
    now[0] = 30
    assert h.admit() == (None, True)
    h.record("cancelled", slow_trial)
    h.release()
    assert h.admit() == ("breaker_open", False)


def test_each_half_open_period_gets_its_own_trial():
    # A trial still running from an earlier period must not block the next period's trial.
    h, now = make(failures=1, cooldown=30)
    call(h, "timeout")
    now[0] = 30
    _, old_trial = h.admit()  # still running for the rest of the test
    assert old_trial
    h.record("ok", False)  # a late success from a call admitted before the breaker opened
    assert h.state == "closed"
    call(h, "timeout")  # opens again
    now[0] = 60
    assert h.admit() == (None, True)


def test_a_late_failure_does_not_restart_the_cooldown():
    # Decided 2026-11-30: calls admitted before the breaker opened and failing later add no
    # news (it's already open), so the cooldown still runs from the moment it opened.
    h, now = make(failures=2, cooldown=30)
    admitted = [h.admit()[1] for _ in range(4)]  # four calls in flight while closed
    for trial in admitted[:2]:
        h.record("timeout", trial)
        h.release()
    assert h.state == "open"
    for when, trial in zip([20, 29], admitted[2:], strict=True):
        now[0] = when
        h.record("timeout", trial)
        h.release()
    now[0] = 30
    assert h.admit() == (None, True)  # not 59


def test_a_late_failure_does_not_end_a_half_open_period():
    # Only the trial's own result decides it; an older call failing now is stale news.
    h, now = make(failures=1, cooldown=30)
    _, slow = h.admit()
    call(h, "timeout")
    now[0] = 30
    _, trial = h.admit()
    h.record("timeout", slow)
    h.release()
    assert h.state == "half_open"
    h.record("ok", trial)
    h.release()
    assert h.state == "closed"


def test_queue_full_skips_without_counting_as_a_failure():
    h, _ = make(failures=1, max_in_flight=2)
    assert h.admit() == (None, False)
    assert h.admit() == (None, False)
    assert h.admit() == ("queue_full", False)
    assert h.state == "closed" and h.in_flight == 2
    h.release()
    assert h.admit() == (None, False)


def test_no_queue_limit_by_default():
    h, _ = make()
    for _ in range(100):
        assert h.admit() == (None, False)
    assert h.in_flight == 100


def test_retry_after_counts_down_the_cooldown():
    h, now = make(failures=1, cooldown=30)
    assert h.retry_after() == 1
    call(h, "timeout")
    now[0] = 10.5
    assert h.retry_after() == 20
    now[0] = 29.9
    assert h.retry_after() == 1


# ---- through the gateway ------------------------------------------------------------

AUTH = {"Authorization": f"Bearer {KEY}"}
BODY = {"messages": [{"role": "user", "content": "hello"}]}
DOWN = httpx.ConnectError("refused")


async def post(client, stream=False):
    return await client.post("/v1/chat/completions", json={**BODY, "stream": stream}, headers=AUTH)


@pytest.mark.parametrize("stream", [False, True])
async def test_open_breaker_skips_the_backend_without_calling_it(make_client, stream):
    lines = []
    ok = sse(*GOOD) if stream else 200
    client, fake = await make_client({"a": DOWN, "b": ok}, options={"a": {"breaker_failures": 2}},
                                     log_sink=lines.append)
    for _ in range(2):
        assert (await post(client, stream)).status_code == 200
    assert fake.calls == ["a.test", "b.test"] * 2
    r = await post(client, stream)
    assert r.status_code == 200 and fake.calls[4:] == ["b.test"]
    assert r.headers["x-tg-fallback-reason"] == "breaker_open"
    attempts = json.loads(lines[-1])["attempts"]
    assert attempts[0] == {"backend": "a", "outcome": "breaker_open", "latency_ms": 0.0}
    assert sample("tokengate_breaker_state", backend="a") == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_every_backend_skipped_is_503_with_retry_after(make_client, stream):
    client, fake = await make_client({"a": DOWN}, options={"a": {"breaker_failures": 1, "breaker_cooldown_s": 30}})
    assert (await post(client, stream)).status_code == 502
    r = await post(client, stream)
    assert r.status_code == 503 and r.json()["error"]["type"] == "upstream_unavailable"
    assert 1 <= int(r.headers["retry-after"]) <= 30
    assert fake.calls == ["a.test"]  # the second request never reached it


async def test_client_errors_never_open_the_breaker(make_client):
    client, fake = await make_client({"a": 400}, options={"a": {"breaker_failures": 1}})
    for _ in range(3):
        assert (await post(client)).status_code == 400
    assert fake.calls == ["a.test"] * 3


async def test_full_queue_skips_to_the_next_backend(make_client):
    # a takes one call at a time; two at once: the second goes to b.
    client, fake = await make_client({"a": 200, "b": 200}, delay_s=0.05, options={"a": {"max_in_flight": 1}})
    results = await asyncio.gather(post(client), post(client))
    reasons = sorted(r.headers.get("x-tg-fallback-reason", "-") for r in results)
    assert reasons == ["-", "queue_full"]
    assert sorted(fake.calls) == ["a.test", "b.test"]


async def test_a_stream_holds_its_queue_slot_until_it_ends(make_client):
    # The slot is held for the whole stream, not just until the first token.
    slow = sse(ROLE, delta("hi"), 0.2, delta(finish="stop"), "[DONE]")
    client, fake = await make_client({"a": slow, "b": 200}, options={"a": {"max_in_flight": 1}})
    first = asyncio.create_task(post(client, stream=True))
    await asyncio.sleep(0.1)  # first stream is past its first token, still open
    r = await post(client)
    assert r.headers["x-tg-fallback-reason"] == "queue_full" and fake.calls == ["a.test", "b.test"]
    assert (await first).status_code == 200
    assert sample("tokengate_in_flight", backend="a") == 0
    r = await post(client, stream=True)  # a only streams
    assert "x-tg-fallback-reason" not in r.headers and fake.calls[-1] == "a.test"  # the slot is free again


@pytest.mark.parametrize("stream", [False, True])
async def test_a_cancelled_call_frees_its_queue_slot(make_client, stream):
    started = asyncio.Event()
    answer = sse(*GOOD) if stream else (lambda request: httpx.Response(200, json=ok_body()))

    async def first_call_hangs(request):
        if not started.is_set():
            started.set()
            await asyncio.Event().wait()
        return answer(request)

    client, fake = await make_client({"a": first_call_hangs}, options={"a": {"max_in_flight": 1}})
    task = asyncio.create_task(post(client, stream))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (await post(client, stream)).status_code == 200
    assert fake.calls == ["a.test", "a.test"]


async def test_a_normal_call_frees_its_queue_slot(make_client):
    # With one slot, two calls one after the other must both reach a.
    client, fake = await make_client({"a": 200, "b": 200}, options={"a": {"max_in_flight": 1}})
    for _ in range(3):
        r = await post(client)
        assert "x-tg-fallback-reason" not in r.headers
    assert fake.calls == ["a.test"] * 3


async def test_a_stream_that_fails_before_its_first_token_frees_its_slot(make_client):
    first = [True]

    def fails_once(request):
        if first[0]:
            first[0] = False
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return sse(*GOOD)(request)

    client, fake = await make_client({"a": fails_once, "b": sse(*GOOD)}, options={"a": {"max_in_flight": 1}})
    assert (await post(client, stream=True)).headers["x-tg-fallback-reason"] == "http_503"
    r = await post(client, stream=True)
    assert "x-tg-fallback-reason" not in r.headers
    assert fake.calls == ["a.test", "b.test", "a.test"]


@pytest.mark.parametrize("stream", [False, True])
async def test_skipped_then_failed_is_502_not_503(make_client, stream):
    # a is skipped (breaker open) and b really fails: a backend was called, so 502.
    client, fake = await make_client({"a": DOWN, "b": 500}, options={"a": {"breaker_failures": 1}})
    assert (await post(client, stream)).status_code == 502
    r = await post(client, stream)
    assert r.status_code == 502 and "retry-after" not in r.headers
    assert fake.calls == ["a.test", "b.test", "b.test"]


async def test_retry_after_is_the_soonest_backend(make_client):
    client, _ = await make_client({"a": DOWN, "b": DOWN}, options={
        "a": {"breaker_failures": 1, "breaker_cooldown_s": 30},
        "b": {"breaker_failures": 1, "breaker_cooldown_s": 5},
    })
    assert (await post(client)).status_code == 502
    r = await post(client)
    assert r.status_code == 503 and 1 <= int(r.headers["retry-after"]) <= 5


def test_breaker_and_queue_settings_are_parsed(monkeypatch):
    backend = {"name": "x", "kind": "local", "base_url": "http://x/v1", "model": "m",
               "breaker_failures": 3, "breaker_cooldown_s": 10, "max_in_flight": 2}
    monkeypatch.setenv("BACKENDS", json.dumps([backend, {**backend, "name": "y", "kind": "hosted", **NO_PRICE}]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    x, _ = load_settings().backends
    assert (x.breaker_failures, x.breaker_cooldown_s, x.max_in_flight) == (3, 10, 2)


def test_breaker_and_queue_defaults(monkeypatch):
    backend = {"name": "x", "kind": "local", "base_url": "http://x/v1", "model": "m"}
    monkeypatch.setenv("BACKENDS", json.dumps([backend]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    (x,) = load_settings().backends
    assert (x.breaker_failures, x.breaker_cooldown_s, x.max_in_flight) == (5, 30, None)


@pytest.mark.parametrize("field, value", [
    ("breaker_failures", 0), ("breaker_cooldown_s", 0), ("max_in_flight", 0),
])
def test_bad_breaker_settings_refuse_to_start(monkeypatch, field, value):
    backend = {"name": "x", "kind": "local", "base_url": "http://x/v1", "model": "m", field: value}
    monkeypatch.setenv("BACKENDS", json.dumps([backend]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    with pytest.raises(ValueError, match=field):
        load_settings()
