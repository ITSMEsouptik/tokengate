"""The gate scripts (scripts/gate/): their arithmetic, and the budget-burst check run
end to end on every CI push (real gateway and fake backend processes, a few seconds).

The overhead check is timing-sensitive on shared CI runners, so it runs by hand only.
"""
import json
import subprocess
import sys

import pytest

from scripts.gate.servers import ROOT, percentile


@pytest.mark.parametrize("p, expected", [(50, 5), (95, 10), (99, 10), (10, 1), (100, 10)])
def test_percentile_is_nearest_rank(p, expected):
    assert percentile([float(v) for v in range(10, 0, -1)], p) == expected


def test_percentile_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        percentile([], 50)


def test_budget_burst_gate_passes():
    r = subprocess.run([sys.executable, "-m", "scripts.gate.budget_burst", "--cap", "60", "--waves", "2",
                        "--wave-size", "20"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "GATE budget burst: PASS" in r.stdout


def test_ttft_times_reasoning_and_answer_separately_and_stops_at_the_answer():
    # The TTFT check needs Ollama, so CI only checks how it reads a stream: reasoning
    # first, then the answer; it stops reading once the answer starts.
    import httpx

    from scripts.gate.ttft import one_call

    sent = []

    def lines():
        for delta in ({"role": "assistant"}, {"reasoning": "hmm"}, {"content": "Hello"}, {"content": " never read"}):
            sent.append(delta)
            yield f'data: {{"choices":[{{"index":0,"delta":{json.dumps(delta)}}}]}}\n\n'.encode()

    def handler(request):
        return httpx.Response(200, content=lines(), headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first_any, first_answer = one_call(client)
    assert first_any is not None and first_answer is not None and first_any <= first_answer
    assert len(sent) == 3  # stopped after the first answer token


@pytest.mark.parametrize("tail, done, error_event", [
    (['data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}', "data: [DONE]"], True, False),
    (['data: {"error":{"type":"upstream_error","message":"cut"}}'], False, True),
])
async def test_chaos_reads_a_finished_and_a_cut_stream(tail, done, error_event):
    # The chaos check needs Ollama and Claude, so CI only checks how it classifies a stream.
    import httpx

    from scripts.gate.chaos import Call, run_one

    lines = ['data: {"choices":[{"index":0,"delta":{"reasoning":"hmm"}}]}', *tail]

    def handler(request):
        body = "".join(f"{line}\n\n" for line in lines).encode()
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    call = Call(0, stream=True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await run_one(client, call)
    assert call.first_token_at is not None and (call.done, call.error_event) == (done, error_event)
    assert call.end_at >= call.first_token_at


def test_chain_through_gate_passes():
    # Two real gateway processes and a fake provider: deterministic, so it runs on every push.
    r = subprocess.run([sys.executable, "-m", "scripts.gate.chain"], cwd=ROOT, capture_output=True, text=True,
                       timeout=90)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "GATE chain-through (mechanics, both gateways local): PASS" in r.stdout
