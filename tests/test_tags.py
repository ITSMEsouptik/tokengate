"""Tags (milestone C4, build step 5): the caller labels a call with `X-TG-Tag`
(e.g. `brain.s0.research`, `lattice.enrich`) and the gateway stores it on the call's
log line, so spend and failures can be grouped by what the call was for.
"""
import json

import httpx
import pytest

from tests.conftest import KEY
from tests.test_streaming import GOOD, events, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]


async def post(client, tag=None, **body):
    headers = dict(AUTH)
    if tag is not None:
        headers["X-TG-Tag"] = tag
    return await client.post("/v1/chat/completions", json={"messages": MSG, **body}, headers=headers)


@pytest.mark.parametrize("tag", ["brain.s0.research", "lattice.enrich", "a", "x" * 64, "team-1:job_2/step.3"])
async def test_the_tag_is_stored_on_the_log_line(make_client, tag):
    lines = []
    client, _ = await make_client({"a": 200}, log_sink=lines.append)
    r = await post(client, tag=tag)
    assert r.status_code == 200
    assert json.loads(lines[-1])["tag"] == tag


async def test_a_streamed_call_stores_its_tag(make_client):
    lines = []
    client, _ = await make_client({"a": sse(*GOOD)}, log_sink=lines.append)
    r = await post(client, tag="brain.s0.research", stream=True)
    assert events(r)[-1] == "[DONE]"
    assert json.loads(lines[-1])["tag"] == "brain.s0.research"


async def test_no_tag_is_stored_as_null(make_client):
    lines = []
    client, _ = await make_client({"a": 200}, log_sink=lines.append)
    assert (await post(client)).status_code == 200
    assert json.loads(lines[-1])["tag"] is None


@pytest.mark.parametrize("tag", ["", "has space", "x" * 65, "quote\"d", "semi;colon", "ünï"])
async def test_a_bad_tag_is_refused_before_any_backend_call(make_client, tag):
    # Tags end up in logs and the call log table: refuse rather than store something
    # a log query can't match, or silently lose the label the caller's spend is grouped by.
    lines = []
    client, fake = await make_client({"a": 200}, log_sink=lines.append)
    r = await client.post("/v1/chat/completions", json={"messages": MSG},
                          headers={**AUTH, "X-TG-Tag": tag.encode("utf-8")})
    assert r.status_code == 400 and fake.calls == []
    error = r.json()["error"]
    assert error["type"] == "invalid_request" and "X-TG-Tag" in error["message"]
    assert json.loads(lines[-1])["tag"] is None  # the bad value never reaches the log


async def test_the_tag_is_kept_when_the_call_is_refused_later(make_client):
    # A refused call is still worth counting per tag (e.g. budget refusals per Brain stage).
    lines = []
    client, _ = await make_client({"a": 200}, log_sink=lines.append, daily_inr=1)
    r = await post(client, tag="brain.s1", max_tokens=50)
    assert r.status_code == 429
    assert json.loads(lines[-1])["tag"] == "brain.s1"


async def test_the_tag_is_not_sent_to_the_backend(make_client):
    # It describes the caller's work, not the provider's: providers don't get it.
    seen = []

    def backend(request: httpx.Request) -> httpx.Response:
        seen.append({k.lower() for k in request.headers})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    client, _ = await make_client({"a": backend})
    assert (await post(client, tag="brain.s0")).status_code == 200
    assert "x-tg-tag" not in seen[0]
