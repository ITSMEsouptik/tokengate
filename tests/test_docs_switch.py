"""DOCS_ENABLED: /docs, /redoc and /openapi.json need no key. They show route shapes, not
spend, but on a public URL (Cloud Run) there is no reason to offer them (LIMITS L-124).
"""
import json

import pytest

from app.config import load_settings


async def test_the_api_docs_are_served_by_default(make_client):
    client, _ = await make_client({"a": 200})
    assert (await client.get("/openapi.json")).status_code == 200
    assert (await client.get("/docs")).status_code == 200


async def test_the_api_docs_are_not_served_when_switched_off(make_client):
    client, _ = await make_client({"a": 200}, docs_enabled=False)
    for path in ("/openapi.json", "/docs", "/redoc"):
        assert (await client.get(path)).status_code == 404, path
    assert (await client.get("/healthz")).status_code == 200  # the rest is unaffected


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("BACKENDS", json.dumps([{"name": "a", "kind": "hosted", "base_url": "http://a.test/v1",
                                                 "model": "m", "price_in_inr_per_mtok": 1,
                                                 "price_out_inr_per_mtok": 1}]))
    monkeypatch.setenv("GATEWAY_KEYS", json.dumps({"k": {"name": "n", "rpm": 1, "daily_inr": 1}}))
    monkeypatch.delenv("DOCS_ENABLED", raising=False)
    return monkeypatch


def test_the_env_flag_defaults_to_on_and_reads_false(env):
    assert load_settings().docs_enabled is True
    env.setenv("DOCS_ENABLED", "false")
    assert load_settings().docs_enabled is False


@pytest.mark.parametrize("value", ["off", "0", "no", "False", ""])
def test_anything_but_true_or_false_is_refused(env, value):
    env.setenv("DOCS_ENABLED", value)
    with pytest.raises(ValueError, match="DOCS_ENABLED"):
        load_settings()
