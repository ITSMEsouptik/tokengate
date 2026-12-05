"""An OpenAI-style backend with a fixed latency, for measuring the gateway itself.

FAKE_LATENCY_MS sets the delay before each reply (and before the first stream chunk).
GET /calls returns how many chat calls it has served.
"""
import asyncio
import json
import os

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

LATENCY_S = float(os.environ.get("FAKE_LATENCY_MS", "50")) / 1000
app = FastAPI()
calls = {"n": 0}
USAGE = {"prompt_tokens": 10, "completion_tokens": 5}


@app.get("/calls")
async def count():
    return calls


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": "fake", "object": "model"}]}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    calls["n"] += 1
    await asyncio.sleep(LATENCY_S)
    if not body.get("stream"):
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": USAGE}

    async def events():
        chunk = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]}
        yield f"data: {json.dumps(chunk)}\n\n"
        done = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": USAGE}
        yield f"data: {json.dumps(done)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
