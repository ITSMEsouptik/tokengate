"""Trace IDs (milestone decision "Tracing"): accept the caller's W3C `traceparent`
and store its trace ID on the call's log line, so a Brain or Lattice trace can be
joined to the gateway's record of the same call. Full span export comes later.

traceparent = version "-" trace-id "-" parent-id "-" flags, lowercase hex:
    00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
An invalid header is ignored, as the W3C spec says: the call goes ahead untraced.
"""
import json

import pytest

from tests.conftest import KEY
from tests.test_streaming import GOOD, events, sse

AUTH = {"Authorization": f"Bearer {KEY}"}
MSG = [{"role": "user", "content": "hi"}]
TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"
GOOD_TP = f"00-{TRACE}-00f067aa0ba902b7-01"


async def post(client, traceparent=None, **body):
    headers = dict(AUTH)
    if traceparent is not None:
        headers["traceparent"] = traceparent
    return await client.post("/v1/chat/completions", json={"messages": MSG, **body}, headers=headers)


async def test_the_trace_id_is_stored_on_the_log_line(make_client):
    lines = []
    client, _ = await make_client({"a": 200}, log_sink=lines.append)
    assert (await post(client, traceparent=GOOD_TP)).status_code == 200
    assert json.loads(lines[-1])["trace_id"] == TRACE


async def test_a_streamed_call_stores_its_trace_id(make_client):
    lines = []
    client, _ = await make_client({"a": sse(*GOOD)}, log_sink=lines.append)
    r = await post(client, traceparent=GOOD_TP, stream=True)
    assert events(r)[-1] == "[DONE]"
    assert json.loads(lines[-1])["trace_id"] == TRACE


async def test_a_refused_call_keeps_its_trace_id(make_client):
    lines = []
    client, _ = await make_client({"a": 200}, log_sink=lines.append, daily_inr=1)
    assert (await post(client, traceparent=GOOD_TP, max_tokens=50)).status_code == 429
    assert json.loads(lines[-1])["trace_id"] == TRACE


async def test_no_traceparent_means_no_trace_id(make_client):
    lines = []
    client, _ = await make_client({"a": 200}, log_sink=lines.append)
    assert (await post(client)).status_code == 200
    assert json.loads(lines[-1])["trace_id"] is None


@pytest.mark.parametrize("value", [
    "",
    "garbage",
    f"00-{TRACE.upper()}-00f067aa0ba902b7-01",          # uppercase hex
    f"00-{'0' * 32}-00f067aa0ba902b7-01",               # all-zero trace id
    f"00-{TRACE}-{'0' * 16}-01",                        # all-zero parent id
    f"ff-{TRACE}-00f067aa0ba902b7-01",                  # version ff is forbidden
    f"00-{TRACE}-00f067aa0ba902b7-01-extra",            # version 00 has exactly four fields
    f"00-{TRACE[:-1]}-00f067aa0ba902b7-01",             # trace id too short
])
async def test_an_invalid_traceparent_is_ignored_not_refused(make_client, value):
    lines = []
    client, _ = await make_client({"a": 200}, log_sink=lines.append)
    assert (await post(client, traceparent=value)).status_code == 200
    assert json.loads(lines[-1])["trace_id"] is None


async def test_a_future_version_with_extra_fields_is_read(make_client):
    # The spec: a version we don't know may append fields; read the first four.
    lines = []
    client, _ = await make_client({"a": 200}, log_sink=lines.append)
    assert (await post(client, traceparent=f"01-{TRACE}-00f067aa0ba902b7-01-what-ever")).status_code == 200
    assert json.loads(lines[-1])["trace_id"] == TRACE
