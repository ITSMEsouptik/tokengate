"""The committed deploy config must load, and its local model must be able to answer.

Why the second check: qwen3-vl:8b reasons first and often spends the whole max_tokens
on that reasoning, so the gateway sees an empty reply and falls back to paid Claude
(LIMITS L-105). Ollama ignores `think: false` for it. The `-instruct` variant of the
same model does not reason.
"""

import json
from pathlib import Path

import pytest

from app.config import load_settings

DEPLOY_ENV = Path(__file__).resolve().parent.parent / "deploy" / "tokengate.env"


def _read_env(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            env[key] = value
    return env


@pytest.fixture
def deployed(monkeypatch):
    for key, value in _read_env(DEPLOY_ENV).items():
        monkeypatch.setenv(key, value)
    # Secrets live in .env, which is not committed: stand-ins are enough to load.
    monkeypatch.setenv("GATEWAY_KEYS", json.dumps({"k": {"name": "t", "rpm": 60, "daily_inr": 5}}))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    return load_settings()


def test_deploy_config_loads_with_a_local_and_a_hosted_backend(deployed):
    kinds = {b.name: b.kind for b in deployed.backends}
    assert kinds == {"ollama": "local", "claude": "hosted"}


def test_deployed_local_model_does_not_reason(deployed):
    local = next(b for b in deployed.backends if b.kind == "local")
    # A reasoning variant would spend small max_tokens budgets on reasoning (L-105).
    assert local.model.endswith("-instruct"), local.model


def test_compose_publishes_ports_on_loopback_only():
    # Brain and Lattice run on this PC; nothing else on the network may reach the gateway,
    # its metrics or Prometheus. `8080:8080` would publish on every interface.
    import yaml

    compose = yaml.safe_load((DEPLOY_ENV.parent.parent / "docker-compose.yml").read_text())
    published = [p for svc in compose["services"].values() for p in svc.get("ports", [])]
    assert published, "expected the gateway and Prometheus to publish ports"
    assert all(str(p).startswith("127.0.0.1:") for p in published), published


def test_the_cloud_run_script_switches_metrics_off():
    # The Cloud Run URL is public and /metrics has no authentication (0044): the script must
    # set METRICS_ENABLED=false, and a script can't be unit tested, so pin the line.
    script = (DEPLOY_ENV.parent / "cloud-run.sh").read_text()
    assert '"METRICS_ENABLED": "false"' in script and '"TG_MODE": "hosted-only"' in script
    assert '"DOCS_ENABLED": "false"' in script


def test_the_deployed_claude_prices_follow_haiku_5_5_list_price(deployed):
    # Haiku 5.5 lists at $0.10 / $0.50 per million tokens (prompts up to 100K). The placeholders
    # used before were $1 / $5 (Haiku 4.5's), ten times too high (L-088). INR per USD was
    # about 95 to 97 when these were set: 9 to 10.5 in, five times that out leaves room for a
    # rate change and still catches a 10x error.
    claude = next(b for b in deployed.backends if b.name == "claude")
    assert 9.0 <= claude.price_in_inr_per_mtok <= 10.5, claude.price_in_inr_per_mtok
    assert claude.price_out_inr_per_mtok == pytest.approx(5 * claude.price_in_inr_per_mtok)


def test_the_cloud_run_script_sets_the_monthly_ceiling():
    # The PC sends its hosted calls to the cloud gateway, so the cloud's MONTHLY_INR is the one
    # ceiling on all hosted spend. A script can't be unit tested, so pin the lines.
    script = (DEPLOY_ENV.parent / "cloud-run.sh").read_text()
    assert 'CLOUD_MONTHLY_INR="${CLOUD_MONTHLY_INR:-1000}"' in script
    assert '"MONTHLY_INR": sys.argv[2]' in script and '"$CLOUD_MONTHLY_INR" > "$ENVFILE"' in script


def test_the_cloud_run_script_reads_its_secrets_from_the_tokengate_folder():
    # Secrets (database URL, the PC's cloud key) live outside every repo, in one private folder.
    script = (DEPLOY_ENV.parent / "cloud-run.sh").read_text()
    assert "$HOME/.tokengate/neon.url" in script and "$HOME/.tokengate/cloud-key" in script
