# TokenGate

An OpenAI-compatible LLM gateway in FastAPI. One endpoint in front of several model backends, with **ordered fallback**, **per-key limits** and **Prometheus metrics**.

**v0.1 status:** non-streaming chat completions only. Streaming and a local GPU backend are on the roadmap, not in this release.

## Architecture

```mermaid
flowchart LR
    C[Client<br/>Bearer key] --> A[Auth + validation]
    D[Demo page] --> DE["/demo/chat<br/>per-IP limit"] --> L
    A --> L[Per-key RPM +<br/>daily token budget]
    L --> R[Router]
    R -->|1st| B1[Backend 1]
    R -.->|timeout / conn error / 429 / 5xx| B2[Backend 2]
    R -.->|same rule| B3[Backend N]
    L --> M[(Prometheus<br/>/metrics)]
    R --> M
```

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat. `Authorization: Bearer <key>`. `stream: true` returns 400. Adds `X-TokenGate-Backend` and `X-TokenGate-Fallback` headers. |
| `POST /demo/chat` | Used by the demo page. Body `{"prompt": "..."}`. Uses the `demo` key policy server-side, per-IP limit, `max_tokens` capped at 400. Response includes a `gateway` object: backend, every attempt with outcome and latency, total ms, tokens left today. |
| `GET /` | Demo page |
| `GET /metrics` | Prometheus metrics |
| `GET /healthz` | Liveness and configured backend names |

## Configuration (environment variables)

| Variable | Meaning |
|---|---|
| `BACKENDS` | **Required.** JSON list, tried in order: `{"name","base_url","model","api_key_env","timeout_s"}`. `api_key_env` names the env var holding that backend's key. |
| `GATEWAY_KEYS` | **Required.** JSON object: `{"<key>": {"name": "demo", "rpm": 20, "daily_tokens": 50000}}` |
| `DEMO_KEY_NAME` | Policy name the demo page uses (default `demo`) |
| `DEMO_IP_RPM` | Demo requests per minute per visitor IP (default 5) |
| `MAX_PROMPT_CHARS` | Max total prompt characters (default 4000) |

The service refuses to start if `BACKENDS` or `GATEWAY_KEYS` is missing.

## Run locally

```bash
pip install -r requirements-dev.txt
pytest

export GEMINI_API_KEY=...        # your provider key, never committed
export BACKENDS='[{"name":"primary","base_url":"https://generativelanguage.googleapis.com/v1beta/openai","model":"<model>","api_key_env":"GEMINI_API_KEY","timeout_s":15}]'
export GATEWAY_KEYS='{"sk-local":{"name":"demo","rpm":20,"daily_tokens":50000}}'
uvicorn app.main:app_factory --factory --port 8080
```

Check current model names with your provider before using them.

### Show the fallback

Put a dead backend first. The demo page then shows attempt 1 failing and attempt 2 serving the reply:

```bash
export BACKENDS='[
  {"name":"dead-primary","base_url":"http://127.0.0.1:9999/v1","model":"x","timeout_s":2},
  {"name":"real","base_url":"https://generativelanguage.googleapis.com/v1beta/openai","model":"<model>","api_key_env":"GEMINI_API_KEY","timeout_s":15}
]'
```

## Deploy (Render)

`render.yaml` describes a single Docker web service. In Render, choose **New → Blueprint**, select this repository, and enter `GEMINI_API_KEY`, `GATEWAY_KEYS` and `BACKENDS` when asked. Keys stay in the dashboard, never in the repo. Run one instance only (limits are in memory), and cap spend on the provider key.

## Design decisions

- **Ordered fallback, not load balancing.** The first backend is the preferred one (cheapest or fastest, e.g. a local GPU later). Others exist only for availability, so order is the simplest correct policy.
- **No fallback on other 4xx.** A 400 or 401 means the request or credentials are wrong; retrying elsewhere wastes a call and hides the bug. Only timeouts, connection errors, 429 and 5xx indicate the *backend* is the problem.
- **In-memory limits.** Sliding-window RPM and a daily token budget (counted from the upstream `usage` field) live in the process. This is correct only because Cloud Run runs with `--max-instances 1`. Scaling out means moving this state to Redis.
- **Demo key stays server-side.** The browser calls `/demo/chat`; the gateway applies the demo policy itself, so no API key ships to the client. Abuse is bounded by the per-IP limit, the per-key RPM and the daily token budget.
- **Constant-time key comparison** (`hmac.compare_digest`) when checking the bearer key.

## Known limits

- No streaming yet.
- Single instance only (in-memory limits, lost on restart).
- The daily budget is checked before a call and charged after it, so one request can overshoot the budget slightly.
- Local GPU backend is not part of the public demo.
- An upstream 401 (bad provider key) is passed back to the caller as 401, which can look like a gateway auth failure.

## Roadmap

Streaming, local vLLM via a tunnel, Redis-backed limits, Grafana dashboard, benchmarks.
