"""queue_wait_s: a backend at its max_in_flight can make calls wait for a free slot
instead of being skipped. For a provider's concurrency limit on the last backend in a
route (measured: Anthropic answers 429 "Number of concurrent requests ... exceeded your
organization's limit" past about 20 at once), waiting beats failing.
"""
import asyncio
import json

import pytest

from app.breaker import BackendHealth
from app.config import load_settings
from tests.conftest import KEY
from tests.test_streaming import GOOD, events, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]


async def post(client, **body):
    return await client.post("/v1/chat/completions", json={"messages": MSG, **body}, headers=AUTH)


async def test_a_full_backend_with_queue_wait_serves_the_extra_call_after_a_wait(make_client):
    lines = []
    client, fake = await make_client({"a": 200}, delay_s=0.1, log_sink=lines.append,
                                     options={"a": {"max_in_flight": 1, "queue_wait_s": 2}})
    first, second = await asyncio.gather(post(client), post(client))
    assert first.status_code == second.status_code == 200 and fake.calls == ["a.test", "a.test"]
    # The wait is not an attempt: each call has one attempt, and it succeeded.
    assert all([a["outcome"] for a in json.loads(line)["attempts"]] == ["ok"] for line in lines)


async def test_without_queue_wait_the_extra_call_is_skipped_as_before(make_client):
    client, fake = await make_client({"a": 200}, delay_s=0.1, options={"a": {"max_in_flight": 1}})
    statuses = sorted(r.status_code for r in await asyncio.gather(post(client), post(client)))
    assert statuses == [200, 503] and fake.calls == ["a.test"]


async def test_a_wait_that_runs_out_skips_the_backend(make_client):
    lines = []
    client, fake = await make_client({"a": 200}, delay_s=0.5, log_sink=lines.append,
                                     options={"a": {"max_in_flight": 1, "queue_wait_s": 0.1}})
    loop = asyncio.get_running_loop()
    start = loop.time()
    statuses = sorted(r.status_code for r in await asyncio.gather(post(client), post(client)))
    assert statuses == [200, 503] and fake.calls == ["a.test"]
    outcomes = sorted(json.loads(line)["attempts"][0]["outcome"] for line in lines)
    assert outcomes == ["ok", "queue_full"]
    assert loop.time() - start < 0.9


async def test_a_waiting_call_falls_back_when_its_wait_runs_out(make_client):
    client, fake = await make_client({"a": 200, "b": 200}, delay_s=0.3,
                                     options={"a": {"max_in_flight": 1, "queue_wait_s": 0.05}})
    rs = await asyncio.gather(post(client), post(client))
    assert [r.status_code for r in rs] == [200, 200] and sorted(fake.calls) == ["a.test", "b.test"]


async def test_a_stream_holds_its_slot_until_it_ends_and_the_next_one_waits(make_client):
    client, fake = await make_client({"a": sse(*GOOD)}, delay_s=0.1,
                                     options={"a": {"max_in_flight": 1, "queue_wait_s": 2}})
    rs = await asyncio.gather(post(client, stream=True), post(client, stream=True))
    assert all(events(r)[-1] == "[DONE]" for r in rs) and fake.calls == ["a.test", "a.test"]


async def test_wait_for_slot_wakes_on_release_and_times_out_otherwise():
    h = BackendHealth("x", max_in_flight=1)
    assert h.admit() == (None, False)
    loop = asyncio.get_running_loop()
    assert await h.wait_for_slot(loop.time() + 0.05) is False  # nobody released
    waiter = asyncio.create_task(h.wait_for_slot(loop.time() + 2))
    await asyncio.sleep(0.01)
    assert not waiter.done()
    h.release()
    assert await asyncio.wait_for(waiter, 1) is True


async def test_without_a_limit_there_is_nothing_to_wait_for():
    h = BackendHealth("x")
    assert await h.wait_for_slot(asyncio.get_running_loop().time()) is True


def _load(monkeypatch, extra):
    b = {"name": "c", "kind": "local", "base_url": "http://c/v1", "model": "m", **extra}
    monkeypatch.setenv("BACKENDS", json.dumps([b]))
    monkeypatch.setenv("GATEWAY_KEYS", '{"k":{"name":"demo"}}')
    return load_settings()


def test_queue_wait_is_read_from_config(monkeypatch):
    assert _load(monkeypatch, {"max_in_flight": 5, "queue_wait_s": 30}).backends[0].queue_wait_s == 30
    assert _load(monkeypatch, {}).backends[0].queue_wait_s == 0


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_a_bad_queue_wait_refuses_to_start(monkeypatch, bad):
    with pytest.raises(ValueError, match="queue_wait_s"):
        _load(monkeypatch, {"max_in_flight": 5, "queue_wait_s": bad})


def test_queue_wait_without_max_in_flight_refuses_to_start(monkeypatch):
    # Waiting needs a limit to wait for; alone it would silently do nothing.
    with pytest.raises(ValueError, match="queue_wait_s"):
        _load(monkeypatch, {"queue_wait_s": 5})


async def test_three_calls_for_one_slot_all_get_served_in_turn(make_client):
    # The loser of a wake-up race must wait again, not be skipped (the re-check loops in
    # wait_for_slot and in the router's re-admit). Two callers can't show this: with
    # three, one of the woken waiters always loses the race for the freed slot.
    client, fake = await make_client({"a": 200}, delay_s=0.1,
                                      options={"a": {"max_in_flight": 1, "queue_wait_s": 5}})
    responses = await asyncio.gather(post(client), post(client), post(client))
    assert [r.status_code for r in responses] == [200, 200, 200]
    assert fake.calls == ["a.test"] * 3
