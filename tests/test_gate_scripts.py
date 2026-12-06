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


def _deployed_chain(tmp_path, monkeypatch, capsys, tag_logged=True):
    """Run the deployed-mode chain check against a 'cloud' that is really a local gateway.

    The cloud's log is read with `cat`, the way the real run reads it over ssh."""
    from scripts.gate import chain
    from scripts.gate.servers import fake_backend, gateway

    cloud, fake = 18351, 18352
    provider = {"name": "provider", "kind": "hosted", "base_url": f"http://127.0.0.1:{fake}/v1", "model": "fake",
                "price_in_inr_per_mtok": 1_000_000, "price_out_inr_per_mtok": 1_000_000}
    keys = {"cloud-key": {"name": "pc", "rpm": 1000, "daily_inr": 60}}
    monkeypatch.setenv("CLOUD_GATEWAY_KEY", "cloud-key")
    with fake_backend(fake, 10, tmp_path), gateway(cloud, [provider], keys, tmp_path, TG_MODE="hosted-only"):
        code = chain.main(["--cloud-url", f"http://127.0.0.1:{cloud}/v1",
                           "--cloud-log-cmd", f"cat {tmp_path}/gateway-{cloud}.log"])
    return code, capsys.readouterr().out


def test_chain_through_deployed_mode_passes_against_a_cloud_gateway(tmp_path, monkeypatch, capsys):
    code, out = _deployed_chain(tmp_path, monkeypatch, capsys)
    assert code == 0, out
    assert "GATE chain-through (deployed cloud gateway): PASS" in out


def test_chain_through_deployed_mode_fails_when_the_cloud_log_is_unreadable(tmp_path, monkeypatch, capsys):
    from scripts.gate import chain
    from scripts.gate.servers import fake_backend, gateway

    cloud, fake = 18351, 18352
    provider = {"name": "provider", "kind": "hosted", "base_url": f"http://127.0.0.1:{fake}/v1", "model": "fake",
                "price_in_inr_per_mtok": 1_000_000, "price_out_inr_per_mtok": 1_000_000}
    monkeypatch.setenv("CLOUD_GATEWAY_KEY", "cloud-key")
    with fake_backend(fake, 10, tmp_path), gateway(
            cloud, [provider], {"cloud-key": {"name": "pc", "rpm": 1000, "daily_inr": 60}}, tmp_path,
            TG_MODE="hosted-only"):
        code = chain.main(["--cloud-url", f"http://127.0.0.1:{cloud}/v1", "--cloud-log-cmd", "echo nothing"])
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL  tag, trace ID and request ID arrive in the cloud log" in out


def test_chain_through_deployed_mode_needs_a_key_and_a_log_command(monkeypatch, capsys):
    from scripts.gate import chain

    monkeypatch.delenv("CLOUD_GATEWAY_KEY", raising=False)
    assert chain.main(["--cloud-url", "http://x/v1", "--cloud-log-cmd", "true"]) == 2
    with pytest.raises(SystemExit):
        chain.main(["--cloud-url", "http://x/v1"])


def test_chain_through_deployed_mode_does_not_mistake_a_rate_limit_for_the_budget(tmp_path, monkeypatch, capsys):
    from scripts.gate import chain
    from scripts.gate.servers import fake_backend, gateway

    cloud, fake = 18351, 18352
    provider = {"name": "provider", "kind": "hosted", "base_url": f"http://127.0.0.1:{fake}/v1", "model": "fake",
                "price_in_inr_per_mtok": 1_000_000, "price_out_inr_per_mtok": 1_000_000}
    # Plenty of budget but only 3 calls a minute: the cloud's refusals are rate limits, not the budget.
    keys = {"cloud-key": {"name": "pc", "rpm": 3, "daily_inr": 10_000}}
    monkeypatch.setenv("CLOUD_GATEWAY_KEY", "cloud-key")
    with fake_backend(fake, 10, tmp_path), gateway(cloud, [provider], keys, tmp_path, TG_MODE="hosted-only"):
        code = chain.main(["--cloud-url", f"http://127.0.0.1:{cloud}/v1", "--max-calls", "6",
                           "--cloud-log-cmd", f"cat {tmp_path}/gateway-{cloud}.log"])
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL  past the cloud budget the caller gets its 429 budget_exhausted" in out


def test_chain_through_deployed_mode_uses_the_cloud_route_name_it_is_given(tmp_path, monkeypatch, capsys):
    # A deployed cloud has named routes, not a "default" one: --cloud-model picks the route.
    from scripts.gate import chain
    from scripts.gate.servers import fake_backend, gateway

    cloud, fake = 18351, 18352
    provider = {"name": "provider", "kind": "hosted", "base_url": f"http://127.0.0.1:{fake}/v1", "model": "fake",
                "price_in_inr_per_mtok": 1_000_000, "price_out_inr_per_mtok": 1_000_000}
    keys = {"cloud-key": {"name": "pc", "rpm": 1000, "daily_inr": 60}}
    monkeypatch.setenv("CLOUD_GATEWAY_KEY", "cloud-key")
    args = ["--cloud-url", f"http://127.0.0.1:{cloud}/v1", "--cloud-log-cmd", f"cat {tmp_path}/gateway-{cloud}.log"]
    with fake_backend(fake, 10, tmp_path), gateway(cloud, [provider], keys, tmp_path, TG_MODE="hosted-only",
                                                    ROUTES='{"hosted": ["provider"]}', DEFAULT_ROUTE="hosted"):
        assert chain.main(args + ["--cloud-model", "hosted"]) == 0
        capsys.readouterr()
        assert chain.main(args + ["--cloud-model", "no-such-route"]) == 1
    assert "FAIL  a plain call succeeds through the chain" in capsys.readouterr().out


def test_the_cloud_log_is_read_from_raw_lines_and_from_gcloud_json():
    from scripts.gate.chain import _json_lines

    entry = {"event": "request", "request_id": "chain-1", "tag": "brain.chain"}
    other = {"event": "something else"}
    raw = "noise\n" + json.dumps(entry) + "\n" + json.dumps(other) + "\n{broken\n"
    assert _json_lines(raw) == [entry]
    gcloud = json.dumps([{"jsonPayload": entry, "severity": "DEFAULT"}, {"textPayload": "plain"},
                         {"jsonPayload": other}])
    assert _json_lines(gcloud) == [entry]
    assert _json_lines("[not json") == []


def test_gate_gateways_do_not_inherit_a_database_from_the_shell(monkeypatch):
    # A DATABASE_URL in the developer's shell or .env (a real Neon database, say) must not
    # make a gate script's throwaway gateway write its test calls there.
    from scripts.gate.servers import child_env

    monkeypatch.setenv("DATABASE_URL", "postgresql://real-database")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "kept")
    assert "DATABASE_URL" not in child_env({})
    assert child_env({})["ANTHROPIC_API_KEY"] == "kept"
    # A script that really wants one passes it explicitly.
    assert child_env({"DATABASE_URL": "postgresql://on-purpose"})["DATABASE_URL"] == "postgresql://on-purpose"


def test_a_gate_gateway_really_starts_without_the_shells_database(tmp_path, monkeypatch):
    # End to end through process(): with an unreachable DATABASE_URL in the shell, the
    # budget would never be restored and /readyz would say so.
    from scripts.gate.servers import fake_backend, gateway

    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:9/none")
    provider = {"name": "provider", "kind": "hosted", "base_url": "http://127.0.0.1:18353/v1", "model": "fake",
                "price_in_inr_per_mtok": 1, "price_out_inr_per_mtok": 1}
    with fake_backend(18353, 10, tmp_path), gateway(18354, [provider], {"k": {"name": "n", "rpm": 10, "daily_inr": 5}},
                                                     tmp_path):
        import httpx
        ready = httpx.get("http://127.0.0.1:18354/readyz", timeout=10).json()
    assert ready["budget_restored"] is True


def _run_deployed_with_log_filter(tmp_path, monkeypatch, capsys, jq, max_calls="12"):
    """Deployed mode against a local cloud, reading its log through `python -c` so a test can forge it."""
    from scripts.gate import chain
    from scripts.gate.servers import fake_backend, gateway

    cloud, fake = 18351, 18352
    provider = {"name": "provider", "kind": "hosted", "base_url": f"http://127.0.0.1:{fake}/v1", "model": "fake",
                "price_in_inr_per_mtok": 1_000_000, "price_out_inr_per_mtok": 1_000_000}
    keys = {"cloud-key": {"name": "pc", "rpm": 1000, "daily_inr": 60}}
    monkeypatch.setenv("CLOUD_GATEWAY_KEY", "cloud-key")
    script = tmp_path / "log.py"
    script.write_text("import json, sys\nlines=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]\n"
                      + jq + "\nfor e in lines: print(json.dumps(e))\n")
    with fake_backend(fake, 10, tmp_path), gateway(cloud, [provider], keys, tmp_path, TG_MODE="hosted-only"):
        code = chain.main(["--cloud-url", f"http://127.0.0.1:{cloud}/v1", "--max-calls", max_calls,
                           "--cloud-log-cmd", f"{sys.executable} {script} {tmp_path}/gateway-{cloud}.log"])
    return code, capsys.readouterr().out


def test_deployed_mode_fails_when_the_cloud_log_shows_a_provider_attempt_after_a_refusal(tmp_path, monkeypatch, capsys):
    forge = ("for e in lines:\n    if e.get('status') == 429:\n"
             "        e['attempts'] = [{'backend': 'provider', 'outcome': 'ok'}]")
    code, out = _run_deployed_with_log_filter(tmp_path, monkeypatch, capsys, forge)
    assert code == 1
    assert "FAIL  0 provider attempts at the cloud once its budget refused" in out


def test_deployed_mode_examines_the_first_refusals_own_log_line(tmp_path, monkeypatch, capsys):
    # 3 calls fit the cloud budget (15 each of 60), the 4th is the first refusal. With
    # --max-calls 4 it is also the last call: its own log line is then the evidence, and a
    # provider attempt on that line alone must fail the check.
    forge = ("for e in lines:\n    if e.get('request_id') == 'chain-4':\n"
             "        e['attempts'] = [{'backend': 'provider', 'outcome': 'ok'}]")
    code, out = _run_deployed_with_log_filter(tmp_path, monkeypatch, capsys, forge, max_calls="4")
    assert code == 1
    assert "FAIL  0 provider attempts at the cloud once its budget refused" in out


def test_deployed_mode_passes_when_the_only_refusal_is_the_last_call_and_its_line_is_clean(
        tmp_path, monkeypatch, capsys):
    code, out = _run_deployed_with_log_filter(tmp_path, monkeypatch, capsys, "pass", max_calls="4")
    assert code == 0, out



def test_gate_gateways_ignore_every_gateway_setting_in_the_shell(monkeypatch):
    # A TG_MODE, ROUTES or METRICS_ENABLED in the developer's shell must not change what a gate
    # script measures. The list below is checked against the names the gateway really reads.
    import re
    from pathlib import Path

    from scripts.gate.servers import NOT_INHERITED, child_env

    source = (Path(__file__).resolve().parent.parent / "app" / "config.py").read_text()
    read = set(re.findall(r'os\.environ\.get\("([A-Z_]+)"', source))
    read |= set(re.findall(r'_env_flag\("([A-Z_]+)"', source))
    read -= {"ANTHROPIC_API_KEY"}  # provider keys are named by the scripts' backends and must pass through
    assert read, "found no settings in app/config.py: the pattern is out of date"
    assert read <= set(NOT_INHERITED), sorted(read - set(NOT_INHERITED))
    for name in read:
        monkeypatch.setenv(name, "from-the-shell")
    env = child_env({"BACKENDS": "set-by-the-script"})
    assert not (read - {"BACKENDS"}) & set(env), sorted((read - {"BACKENDS"}) & set(env))
    assert env["BACKENDS"] == "set-by-the-script"
