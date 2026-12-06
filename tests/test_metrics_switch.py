"""METRICS_ENABLED: /metrics has no authentication (Prometheus scrapes it from inside the
Compose network). On a public URL, such as Cloud Run, it would show every key's name,
spend and token counts to anyone, so the cloud deployment switches it off.
"""
import json

import pytest

from app.config import load_settings


async def test_metrics_are_served_by_default(make_client):
    client, _ = await make_client({"a": 200})
    assert (await client.get("/metrics")).status_code == 200


async def test_metrics_are_not_served_when_switched_off(make_client):
    client, _ = await make_client({"a": 200}, metrics_enabled=False)
    assert (await client.get("/metrics")).status_code == 404
    assert (await client.get("/healthz")).status_code == 200  # the rest is unaffected


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("BACKENDS", json.dumps([{"name": "a", "kind": "hosted", "base_url": "http://a.test/v1",
                                                 "model": "m", "price_in_inr_per_mtok": 1,
                                                 "price_out_inr_per_mtok": 1}]))
    monkeypatch.setenv("GATEWAY_KEYS", json.dumps({"k": {"name": "n", "rpm": 1, "daily_inr": 1}}))
    monkeypatch.delenv("METRICS_ENABLED", raising=False)
    return monkeypatch


def test_the_env_flag_defaults_to_on_and_reads_false(env):
    assert load_settings().metrics_enabled is True
    env.setenv("METRICS_ENABLED", "false")
    assert load_settings().metrics_enabled is False
    env.setenv("METRICS_ENABLED", "true")
    assert load_settings().metrics_enabled is True


@pytest.mark.parametrize("value", ["off", "0", "no", "False", ""])
def test_anything_but_true_or_false_is_refused(env, value):
    # "off" or 0 would be read as truthy or falsy by accident: fail at startup instead.
    env.setenv("METRICS_ENABLED", value)
    with pytest.raises(ValueError, match="METRICS_ENABLED"):
        load_settings()
