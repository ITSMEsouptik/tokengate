"""The recorder writes real backend replies into the public repo, so its two safety rules
need tests (LIMITS L-077): only allowlisted response headers are saved, and a file that
contains an API key is refused before it is written."""
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "record_fixtures.py"
SECRET = "sk-ant-test-secret-0000"


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("record_fixtures", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OUT", tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    return module


def backend(request: httpx.Request) -> httpx.Response:
    # A provider that sends headers we must not keep, and echoes nothing secret.
    return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]},
                          headers={"set-cookie": "session=abc", "x-request-id": "req_1",
                                   "anthropic-organization-id": "org_1", "retry-after": "3"})


def test_only_allowlisted_headers_are_saved(recorder):
    seen = []
    with httpx.Client(transport=httpx.MockTransport(lambda r: seen.append(r) or backend(r))) as client:
        fixture = recorder.record(client, "claude-haiku", "plain")
    assert set(fixture["headers"]) == {"content-type", "retry-after"}
    # The key was sent upstream but is nowhere in what would be saved.
    assert seen[0].headers["authorization"] == f"Bearer {SECRET}"
    assert SECRET not in json.dumps(fixture)


def test_a_fixture_containing_the_key_is_refused_and_not_written(recorder, tmp_path):
    fixture = {"target": "claude-haiku", "scenario": "plain", "body": {"echo": f"Bearer {SECRET}"}}
    with pytest.raises(SystemExit, match="contains the API key"):
        recorder.save(fixture, [SECRET])
    assert list(tmp_path.rglob("*.json")) == []


def test_a_clean_fixture_is_written(recorder, tmp_path):
    path = recorder.save({"target": "claude-haiku", "scenario": "plain", "body": {}}, [SECRET])
    assert path == tmp_path / "claude-haiku" / "plain.json" and path.exists()
