"""After [DONE], the rest of an upstream stream's body is read before it is closed, so
httpx can put the connection back in its pool. Before, every streamed call opened a
new TCP connection to its backend (measured: 420 connects for 420 streamed calls,
against 20 for 420 plain ones), adding CPU and latency under load.
"""
import asyncio
import time

import httpx

from app.streaming import UpstreamStream

DONE_BODY = [b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
             b"data: [DONE]\n\n"]


class Body(httpx.AsyncByteStream):
    """An upstream body that can keep sending after [DONE], or hang there."""

    def __init__(self, parts, after_done=(), hang=False):
        self.parts, self.after_done, self.hang = parts, list(after_done), hang
        self.read_to_end = False

    async def __aiter__(self):
        for p in self.parts:
            yield p
        for p in self.after_done:
            yield p
        if self.hang:
            await asyncio.sleep(3600)
        self.read_to_end = True

    async def aclose(self):
        pass


async def finish(body: Body) -> UpstreamStream:
    response = httpx.Response(200, stream=body)
    stream = UpstreamStream("a", response, deadline=asyncio.get_running_loop().time() + 30)
    while await stream._read() is not None:
        pass
    await stream.aclose()
    return stream


async def test_the_body_after_done_is_read_before_closing():
    body = Body(DONE_BODY, after_done=[b"\n", b": trailing comment\n\n"])
    stream = await finish(body)
    assert stream.done and body.read_to_end


async def test_a_backend_that_never_ends_its_body_does_not_hold_the_close():
    body = Body(DONE_BODY, hang=True)
    start = time.perf_counter()
    stream = await finish(body)
    assert stream.done and time.perf_counter() - start < 1.0 and not body.read_to_end


async def test_a_stream_that_failed_is_not_drained():
    # After an error there is nothing worth keeping the connection for.
    bad = [b"data: not json\n\n", b"data: [DONE]\n\n"]
    body = Body(bad, after_done=[b"\n"])
    response = httpx.Response(200, stream=body)
    stream = UpstreamStream("a", response, deadline=asyncio.get_running_loop().time() + 30)
    try:
        await stream._read()
    except Exception:
        pass
    await stream.aclose()
    assert not body.read_to_end
