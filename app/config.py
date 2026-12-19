"""Configuration, read once from environment variables.

BACKENDS: JSON list. Each entry:
  {"name": "gemini", "kind": "hosted", "base_url": "https://.../v1beta/openai",
   "model": "gemini-2.5-flash", "api_key_env": "GEMINI_API_KEY", "timeout_s": 20}
  kind (required): "local" (runs on our own machine) or "hosted" (a paid provider).
  Optional per backend:
    timeout_s              total time allowed for one call, streamed or not (default 20)
    connect_timeout_s      time allowed to open the connection (default 5)
    first_token_timeout_s  streaming: time allowed until the first token (default: timeout_s)
    extra_body             object merged into requests to this backend only
    breaker_failures       failures in a row that open its circuit breaker (default 5)
    breaker_cooldown_s     how long an open breaker skips it before one trial call (default 30)
    max_in_flight          calls at once before it is skipped (default: no limit)
    queue_wait_s           with max_in_flight: wait up to this long for a free slot instead of
                           skipping at once (default 0: skip)
    drop_params            request fields this backend refuses, removed before sending
    tokengate              true: the backend is another TokenGate (chain-through). It gets the
                           caller's X-TG-Tag, traceparent and X-Request-ID, and its
                           429 budget_exhausted is relayed as a budget refusal
    price_in_inr_per_mtok, price_out_inr_per_mtok
                           INR per million prompt / completion tokens. Required for hosted
                           backends; local ones default to 0 (free)
Any OpenAI-compatible server works (vLLM, Ollama, Gemini's OpenAI endpoint, OpenAI).

GATEWAY_KEYS: JSON object mapping API key -> policy:
  {"sk-demo-123": {"name": "demo", "rpm": 10, "daily_inr": 50}}
  daily_inr: the key's daily budget in INR (default 10). Local calls cost nothing.

ROUTES: JSON object mapping a model name to its fallback chain of backend names:
  {"local": ["ollama"], "article": ["ollama", "claude"]}
  A request's "model" picks the route; an unknown name gets 404. When ROUTES is not
  set, every request uses all BACKENDS in order, whatever model it names.

DEFAULT_ROUTE: the route for requests that name no model (default "default").

TG_MODE: "local-first" (default) or "hosted-only", which drops local backends from
  every route, for deployments with no local model (the cloud worker).

DEMO_KEY_NAME: name of the policy the public demo page uses (default "demo").

TRUSTED_PROXY_HOPS: number of reverse proxies we run in front of the app (default 0).
  Decides how much of X-Forwarded-For to believe; see client_ip() in main.py.

DEFAULT_MAX_TOKENS: completion cap sent upstream when the client sends none (default 1024).

MONTHLY_INR: one ceiling on hosted spend per UTC calendar month, shared by every key, on
  top of each key's daily_inr (default 0: no ceiling). Local calls never count.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

KINDS = ("local", "hosted")
MODES = ("local-first", "hosted-only")


@dataclass(frozen=True)
class BackendConfig:
    name: str
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)  # never printed or logged
    timeout_s: float = 20.0  # total, per call
    connect_timeout_s: float = 5.0
    first_token_timeout_s: float | None = None  # None: same as timeout_s
    extra_body: dict = field(default_factory=dict)
    kind: str = "hosted"  # required in BACKENDS; the default only serves code that builds configs
    breaker_failures: int = 5
    breaker_cooldown_s: float = 30.0
    max_in_flight: int | None = None  # None: no limit
    queue_wait_s: float = 0.0  # 0: a full backend is skipped at once
    # Request fields this backend refuses (e.g. Claude 5.5 answers 400 to `temperature`).
    # Removed from the request sent to this backend only; the caller is told in a header.
    drop_params: tuple[str, ...] = ()
    tokengate: bool = False  # another TokenGate (chain-through): gets the caller's context
    # INR per million tokens. Cost lives in config because prices change and differ per
    # deployment; the budget can only count what it is told.
    price_in_inr_per_mtok: float = 0.0
    price_out_inr_per_mtok: float = 0.0

    def cost_inr(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in_inr_per_mtok
                + completion_tokens * self.price_out_inr_per_mtok) / 1_000_000


@dataclass(frozen=True)
class KeyPolicy:
    name: str
    rpm: int = 10
    daily_inr: float = 10.0  # hosted spend per UTC day; local calls are free
    max_tokens: int | None = None  # completion cap for every request of this key; None: no cap


@dataclass(frozen=True)
class Settings:
    backends: list[BackendConfig]
    keys: dict[str, KeyPolicy] = field(repr=False)  # the dict's keys are the callers' API keys
    demo_key_name: str = "demo"
    demo_ip_rpm: int = 5
    max_prompt_chars: int = 4_000
    trusted_proxy_hops: int = 0
    default_max_tokens: int = 1_024
    routes: dict[str, list[str]] = field(default_factory=dict)  # empty: one route, all backends
    default_route: str = "default"
    mode: str = "local-first"
    extra: dict = field(default_factory=dict)
    database_url: str | None = field(default=None, repr=False)  # may hold a password
    call_log_queue: int = 1_000  # lines waiting for the database before new ones are dropped
    # /metrics has no authentication: off for a gateway on a public URL (METRICS_ENABLED=false).
    metrics_enabled: bool = True
    # /docs, /redoc and /openapi.json need no key: off for a gateway on a public URL (DOCS_ENABLED=false).
    docs_enabled: bool = True
    # Hosted spend per UTC calendar month, all keys together. 0: no ceiling.
    monthly_inr: float = 0.0

    def __post_init__(self) -> None:
        # Checked here, not per request, so a bad config stops the gateway at startup.
        try:
            monthly = float(self.monthly_inr)
        except (TypeError, ValueError):
            raise ValueError(f"MONTHLY_INR must be a number of INR, not {self.monthly_inr!r}") from None
        if not _finite_non_negative(monthly):
            raise ValueError("MONTHLY_INR must be a finite number, 0 or more (0: no ceiling)")
        names = [b.name for b in self.backends]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate backend names in BACKENDS: {names}")
        for b in self.backends:
            if b.kind not in KINDS:
                raise ValueError(f"backend {b.name}: kind must be one of {KINDS}, not {b.kind!r}")
            if b.breaker_failures < 1 or b.breaker_cooldown_s <= 0:
                raise ValueError(f"backend {b.name}: breaker_failures must be >= 1 and breaker_cooldown_s > 0")
            if b.max_in_flight is not None and b.max_in_flight < 1:
                raise ValueError(f"backend {b.name}: max_in_flight must be >= 1 (leave it out for no limit)")
            if not (math.isfinite(b.queue_wait_s) and b.queue_wait_s >= 0):
                raise ValueError(f"backend {b.name}: queue_wait_s must be a finite number, 0 or more")
            if b.queue_wait_s > 0 and b.max_in_flight is None:
                # Nothing would ever be full, so the setting would silently do nothing.
                raise ValueError(f"backend {b.name}: queue_wait_s needs max_in_flight")
        if self.mode not in MODES:
            raise ValueError(f"TG_MODE must be one of {MODES}, not {self.mode!r}")
        if self.mode == "hosted-only" and not any(b.kind == "hosted" for b in self.backends):
            raise ValueError("TG_MODE is hosted-only but there is no hosted backend")
        for route, chain in self.routes.items():
            if not chain:
                raise ValueError(f"route {route!r} is empty")
            if len(set(chain)) != len(chain):
                raise ValueError(f"route {route!r} lists a backend twice")
            unknown = [n for n in chain if n not in names]
            if unknown:
                raise ValueError(f"route {route!r} names unknown backend(s) {unknown}")
        if self.routes and self.default_route not in self.routes:
            raise ValueError(f"DEFAULT_ROUTE {self.default_route!r} is not in ROUTES")

    def chains(self, apply_mode: bool = True) -> dict[str, list[BackendConfig]]:
        """Each route's backends in order, with TG_MODE applied unless apply_mode is False.
        A chain may be empty."""
        by_name = {b.name: b for b in self.backends}
        routes = self.routes or {self.default_route: [b.name for b in self.backends]}
        allowed = {"local-first": KINDS, "hosted-only": ("hosted",)}[self.mode] if apply_mode else KINDS
        return {
            route: [by_name[n] for n in chain if by_name[n].kind in allowed]
            for route, chain in routes.items()
        }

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
        if "kind" not in item:
            # No default: a forgotten kind would silently treat a local model as hosted.
            raise ValueError(f"backend {item.get('name')}: kind is required (one of {KINDS})")
        backend = (
            BackendConfig(
                name=item["name"],
                base_url=item["base_url"].rstrip("/"),
                model=item["model"],
                api_key=os.environ.get(key_env) if key_env else None,
                timeout_s=float(item.get("timeout_s", 20)),
                connect_timeout_s=float(item.get("connect_timeout_s", 5)),
                first_token_timeout_s=None if first is None else float(first),
                extra_body=extra,
                kind=item["kind"],
                breaker_failures=int(item.get("breaker_failures", 5)),
                breaker_cooldown_s=float(item.get("breaker_cooldown_s", 30)),
                max_in_flight=None if item.get("max_in_flight") is None else int(item["max_in_flight"]),
                queue_wait_s=float(item.get("queue_wait_s", 0)),
                tokengate=_parse_flag(item, "tokengate"),
                drop_params=_parse_drop_params(item),
                **_parse_prices(item),
            )
        )
        if backend.tokengate and (backend.price_in_inr_per_mtok or backend.price_out_inr_per_mtok):
            # The upstream gateway does the charging; pricing the hop here would charge the
            # same call to this gateway's budget as well and halve the effective cap.
            raise ValueError(f"backend {backend.name}: a tokengate backend must be priced 0 "
                             "(the upstream gateway charges the call)")
        out.append(backend)
    return out


# The gateway sets or needs these itself; dropping one would break every call to the backend.
NEVER_DROPPED = ("model", "messages", "stream")


def _parse_drop_params(item: dict) -> tuple[str, ...]:
    value = item.get("drop_params", [])
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        raise ValueError(f"backend {item.get('name')}: drop_params must be a JSON list of field names")
    if bad := [p for p in value if p in NEVER_DROPPED]:
        raise ValueError(f"backend {item.get('name')}: drop_params cannot include {bad}")
    # extra_body still reaches the backend, so the reply would claim a field was dropped
    # while the backend received it.
    if both := [p for p in value if p in (item.get("extra_body") or {})]:
        raise ValueError(f"backend {item.get('name')}: {both} in both drop_params and extra_body")
    return tuple(value)


def _parse_flag(item: dict, name: str) -> bool:
    value = item.get(name, False)
    if not isinstance(value, bool):  # "yes" or 1 would read as true by accident
        raise ValueError(f"backend {item.get('name')}: {name} must be true or false")
    return value


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    if value not in ("true", "false"):  # "off" or "0" would read as truthy or falsy by accident
        raise ValueError(f"{name} must be true or false, not {value!r}")
    return value == "true"


def _finite_non_negative(value: float) -> bool:
    return math.isfinite(value) and value >= 0


def _env_inr(name: str) -> float:
    """An INR amount from the environment; unset or empty is 0 (no ceiling)."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number of INR, not {raw!r}") from None
    if not _finite_non_negative(value):
        # -5 would act as 0, NaN would fail every check, Infinity is no cap at all.
        raise ValueError(f"{name} must be a finite number, 0 or more (0: no ceiling)")
    return value


def _parse_prices(item: dict) -> dict:
    names = ("price_in_inr_per_mtok", "price_out_inr_per_mtok")
    if item.get("kind") == "hosted" and any(n not in item for n in names):
        # A hosted backend with no price would spend money the budget can't see.
        raise ValueError(f"backend {item.get('name')}: hosted backends need {names[0]} and {names[1]}")
    prices = {n: float(item.get(n, 0)) for n in names}
    # json.loads accepts NaN and Infinity, and `nan < 0` is False: check for finite too.
    if not all(_finite_non_negative(v) for v in prices.values()):
        raise ValueError(f"backend {item.get('name')}: a price must be a finite number, 0 or more")
    return prices


def _parse_keys(raw: str) -> dict[str, KeyPolicy]:
    items = json.loads(raw)
    if not isinstance(items, dict) or not items:
        raise ValueError("GATEWAY_KEYS must be a non-empty JSON object")
    for p in items.values():
        if "daily_tokens" in p:
            # Ignoring the old field would silently put the key on the default budget.
            raise ValueError(f"key {p.get('name')}: daily_tokens was replaced by daily_inr (INR per day)")
        if not _finite_non_negative(float(p.get("daily_inr", 10))):
            # -5 would act as 0, NaN would fail every check, Infinity is no cap at all.
            raise ValueError(f"key {p.get('name')}: daily_inr must be a finite number, 0 or more")
        cap = p.get("max_tokens")
        if cap is not None and (type(cap) is not int or cap < 1):  # type(): bool is an int too
            raise ValueError(f"key {p.get('name')}: max_tokens must be a positive integer")
    return {
        key: KeyPolicy(
            name=p["name"],
            rpm=int(p.get("rpm", 10)),
            daily_inr=float(p.get("daily_inr", 10)),
            max_tokens=p.get("max_tokens"),
        )
        for key, p in items.items()
    }


def _parse_routes(raw: str | None) -> dict[str, list[str]]:
    if not raw:
        return {}
    items = json.loads(raw)
    if not isinstance(items, dict) or not all(
        isinstance(chain, list) and all(isinstance(n, str) for n in chain) for chain in items.values()
    ):
        raise ValueError("ROUTES must be a JSON object mapping a model name to a list of backend names")
    return items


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
        routes=_parse_routes(os.environ.get("ROUTES")),
        default_route=os.environ.get("DEFAULT_ROUTE", "default"),
        mode=os.environ.get("TG_MODE", "local-first"),
        database_url=os.environ.get("DATABASE_URL") or None,
        call_log_queue=int(os.environ.get("CALL_LOG_QUEUE", "1000")),
        metrics_enabled=_env_flag("METRICS_ENABLED", True),
        docs_enabled=_env_flag("DOCS_ENABLED", True),
        monthly_inr=_env_inr("MONTHLY_INR"),
    )
