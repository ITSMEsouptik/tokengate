"""Configuration, read once from environment variables.

BACKENDS: JSON list, tried in order. Each entry:
  {"name": "gemini", "base_url": "https://.../v1beta/openai", "model": "gemini-2.5-flash",
   "api_key_env": "GEMINI_API_KEY", "timeout_s": 20}
  Optional per backend:
    timeout_s              total time allowed for one call, streamed or not (default 20)
    connect_timeout_s      time allowed to open the connection (default 5)
    first_token_timeout_s  streaming: time allowed until the first token (default: timeout_s)
    extra_body             object merged into requests to this backend only
Any OpenAI-compatible server works (vLLM, Ollama, Gemini's OpenAI endpoint, OpenAI).

GATEWAY_KEYS: JSON object mapping API key -> policy:
  {"sk-demo-123": {"name": "demo", "rpm": 10, "daily_tokens": 20000}}

DEMO_KEY_NAME: name of the policy the public demo page uses (default "demo").

TRUSTED_PROXY_HOPS: number of reverse proxies we run in front of the app (default 0).
  Decides how much of X-Forwarded-For to believe; see client_ip() in main.py.

DEFAULT_MAX_TOKENS: completion cap sent upstream when the client sends none (default 1024).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BackendConfig:
    name: str
    base_url: str
    model: str
    api_key: str | None = None
    timeout_s: float = 20.0  # total, per call
    connect_timeout_s: float = 5.0
    first_token_timeout_s: float | None = None  # None: same as timeout_s
    extra_body: dict = field(default_factory=dict)


@dataclass(frozen=True)
class KeyPolicy:
    name: str
    rpm: int = 10
    daily_tokens: int = 20_000


@dataclass(frozen=True)
class Settings:
    backends: list[BackendConfig]
    keys: dict[str, KeyPolicy]
    demo_key_name: str = "demo"
    demo_ip_rpm: int = 5
    max_prompt_chars: int = 4_000
    trusted_proxy_hops: int = 0
    default_max_tokens: int = 1_024
    extra: dict = field(default_factory=dict)

    def key_for_policy(self, policy_name: str) -> str | None:
        for key, policy in self.keys.items():
            if policy.name == policy_name:
                return key
        return None


def _parse_backends(raw: str) -> list[BackendConfig]:
    items = json.loads(raw)
    if not isinstance(items, list) or not items:
        raise ValueError("BACKENDS must be a non-empty JSON list")
    out = []
    for item in items:
        key_env = item.get("api_key_env")
        extra = item.get("extra_body", {})
        if not isinstance(extra, dict):
            raise ValueError(f"backend {item.get('name')}: extra_body must be a JSON object")
        first = item.get("first_token_timeout_s")
        out.append(
            BackendConfig(
                name=item["name"],
                base_url=item["base_url"].rstrip("/"),
                model=item["model"],
                api_key=os.environ.get(key_env) if key_env else None,
                timeout_s=float(item.get("timeout_s", 20)),
                connect_timeout_s=float(item.get("connect_timeout_s", 5)),
                first_token_timeout_s=None if first is None else float(first),
                extra_body=extra,
            )
        )
    return out


def _parse_keys(raw: str) -> dict[str, KeyPolicy]:
    items = json.loads(raw)
    if not isinstance(items, dict) or not items:
        raise ValueError("GATEWAY_KEYS must be a non-empty JSON object")
    return {
        key: KeyPolicy(
            name=p["name"],
            rpm=int(p.get("rpm", 10)),
            daily_tokens=int(p.get("daily_tokens", 20_000)),
        )
        for key, p in items.items()
    }


def load_settings() -> Settings:
    backends = os.environ.get("BACKENDS")
    keys = os.environ.get("GATEWAY_KEYS")
    if not backends or not keys:
        # Fail loudly: a gateway with no backends or no keys must not start.
        raise RuntimeError("BACKENDS and GATEWAY_KEYS environment variables are required")
    return Settings(
        backends=_parse_backends(backends),
        keys=_parse_keys(keys),
        demo_key_name=os.environ.get("DEMO_KEY_NAME", "demo"),
        demo_ip_rpm=int(os.environ.get("DEMO_IP_RPM", "5")),
        max_prompt_chars=int(os.environ.get("MAX_PROMPT_CHARS", "4000")),
        trusted_proxy_hops=int(os.environ.get("TRUSTED_PROXY_HOPS", "0")),
        default_max_tokens=int(os.environ.get("DEFAULT_MAX_TOKENS", "1024")),
    )
