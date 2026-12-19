# TokenGate

An OpenAI-compatible LLM gateway in FastAPI. One endpoint in front of several model backends, with **streaming**, **routes in config with ordered fallback**, **per-key limits** and **Prometheus metrics**.

**v0.2.0 status:** all 8 gate checks pass (see [Gate checks](#gate-checks-milestone-v020)). Streamed and non-streamed chat completions work. A local model served by Ollama works as the first backend; it is a local setup, not part of any public demo. The demo page does not stream.

## Architecture

```mermaid
flowchart LR
    C[Client<br/>Bearer key] --> A[Auth + validation]
    D[Demo page] --> DE["/demo/chat<br/>per-IP limit"] --> L
    A --> L[Per-key RPM +<br/>daily budget in INR]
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
| `POST /v1/chat/completions` | OpenAI-compatible chat, with or without `stream: true` (server-sent events). `Authorization: Bearer <key>`. `model` picks the route; optional `X-TG-Route` header (see [Routes](#routes)) and `X-TG-Tag` (see [Request log](#request-log)). Adds `X-TokenGate-Backend`, `X-TokenGate-Fallback`, `X-TG-Route-Used`, after a fallback `X-TG-Fallback-Reason`, `X-TG-Dropped-Params` when the backend that answered didn't receive some of your fields (see `drop_params`), `X-TG-Max-Tokens-Capped` when your key's `max_tokens` lowered the request's, and, for a non-streamed reply, `X-TG-Cost-INR` (see [Cost and budget](#cost-and-budget)). |
| `POST /demo/chat` | Used by the demo page. Body `{"prompt": "..."}`. Uses the `demo` key policy server-side, per-IP limit, `max_tokens` capped at 400. Response includes a `gateway` object: backend, every attempt with outcome and latency, total ms, cost, budget left today in INR. |
| `GET /` | Demo page |
| `GET /metrics` | Prometheus metrics |
| `GET /healthz` | Liveness and configured backend names |
| `GET /readyz` | Readiness, per backend: `breaker` (`closed`, `open`, `half_open`), `in_flight`, `max_in_flight`, `reachable` (local backends only: a live `GET <base_url>/models` within 2 s; any reply below 500 counts) and `usable`. Also `mode` and `budget_restored` (hosted backends are unusable until the budget is restored from the call log). `200 ready` while any backend is usable, else `503 not_ready`. No key needed; no URLs or keys in it |
| `GET /v1/models` | The routes this deployment can serve (`TG_MODE` applied), in OpenAI's list format: `id` is what you send as `model`; `kinds` lists the backend kinds in the route (which `X-TG-Route` values make sense). Needs a key |

## Configuration (environment variables)

| Variable | Meaning |
|---|---|
| `BACKENDS` | **Required.** JSON list: `{"name","kind","base_url","model","api_key_env"}` plus the optional fields below. `kind` is required: `local` (your own machine) or `hosted` (a provider). `api_key_env` names the env var holding that backend's key. |
| `ROUTES` | JSON object: model name → backend names, tried in order: `{"local": ["ollama"], "article": ["ollama", "claude"]}`. Unset: every request uses all `BACKENDS` in order, whatever `model` it names. |
| `DEFAULT_ROUTE` | Route for requests with no `model` (default `default`) |
| `TG_MODE` | `local-first` (default) or `hosted-only`, which drops `local` backends from every route |
| `GATEWAY_KEYS` | **Required.** JSON object: `{"<key>": {"name": "demo", "rpm": 20, "daily_inr": 50}}`. `daily_inr` is the key's spend per UTC day (default 10); local calls are free. The old `daily_tokens` field is refused at startup. Optional `max_tokens`: the key's completion cap; a request asking for more (`max_tokens` or `max_completion_tokens`) is lowered to it and the reply carries `X-TG-Max-Tokens-Capped`; a request with neither gets the smaller of `DEFAULT_MAX_TOKENS` and the cap |
| `DEMO_KEY_NAME` | Policy name the demo page uses (default `demo`) |
| `DEMO_IP_RPM` | Demo requests per minute per visitor IP (default 5) |
| `MAX_PROMPT_CHARS` | Max total prompt characters (default 4000). Text only: string contents and the `text` parts of list contents; images don't count here. Each image adds 1,600 tokens to the request's worst case held against the budget |
| `TRUSTED_PROXY_HOPS` | Reverse proxies you run in front of the app (default 0). With 0, `X-Forwarded-For` is ignored and the socket peer is the visitor; with N, the Nth entry from the right is. Set it to match your platform, or all demo visitors share one per-IP limit. |
| `DEFAULT_MAX_TOKENS` | Completion cap sent upstream when the client sends none (default 1024). The demo always uses 400. |
| `DATABASE_URL` | Postgres for the call log (see [Call log](#call-log-postgres)). Unset: no table, stdout only. Holds a password: keep it in `.env`; it is never printed |
| `CALL_LOG_QUEUE` | Lines waiting for the database before new ones are dropped (default 1000) |
| `METRICS_ENABLED` | `true` (default) or `false`. `/metrics` has no authentication, so set `false` for a gateway on a public URL: it would otherwise show every key's name, spend and token counts. Anything but `true` or `false` stops the start |
| `DOCS_ENABLED` | `true` (default) or `false`. `/docs`, `/redoc` and `/openapi.json` need no key; set `false` for a gateway on a public URL. Same strict parsing as `METRICS_ENABLED` |
| `MONTHLY_INR` | Float: one ceiling in INR on hosted spend per UTC calendar month, shared by all keys, on top of each key's `daily_inr`. 0 or unset: no ceiling. Only `hosted` backends count; a `local` backend never does, even with prices set. A hosted call holds its worst case against both its key's day and the month, or neither. Restored from the call log at startup together with today's spend; hosted calls are refused until both are restored, and without `DATABASE_URL` it starts at 0. Over it: `429 budget_exhausted` with `"scope": "monthly"` (a daily refusal has `"scope": "daily"`). Kept per process, like the daily budgets. A call's real cost counts in the day and month it finishes in, as the call log records it, so a restart restores the same totals (a call finishing in the very instant of midnight may land on the other side of it); calls running at midnight can take the new month slightly over. A hold from before midnight is never taken off the new day or month. A negative value or a non-number stops the start |

The service refuses to start if `BACKENDS` or `GATEWAY_KEYS` is missing, or if the routes don't fit the backends: a route names an unknown backend, lists one twice or is empty, `DEFAULT_ROUTE` is not a route, a `kind` or `TG_MODE` is not one of its values, backend names repeat, or `TG_MODE` is `hosted-only` with no hosted backend.

Optional fields per backend:

| Field | Default | Meaning |
|---|---|---|
| `connect_timeout_s` | 5 | Time to open the connection |
| `first_token_timeout_s` | `timeout_s` | Streaming only: time until the first token. Never longer than `timeout_s` |
| `timeout_s` | 20 | Total time for one call, including the whole stream |
| `extra_body` | `{}` | JSON object merged into requests to this backend only. It cannot override `model` or `stream` |
| `drop_params` | `[]` | Request fields this backend refuses, removed from what it is sent, e.g. `["temperature", "top_p"]` for Claude 5.5 models, which answer `400` to `temperature`. Other backends in the route still get them. `model`, `messages` and `stream` can't be listed |
| `breaker_failures` | 5 | Failures in a row that open this backend's circuit breaker |
| `breaker_cooldown_s` | 30 | How long an open breaker skips the backend before letting one trial call through |
| `max_in_flight` | no limit | Calls at once; above it the backend is skipped (load shedding). A stream counts until it ends |
| `tokengate` | false | `true` when the backend is another TokenGate (chain-through, below): it gets the caller's `X-TG-Tag`, `traceparent` and `X-Request-ID`, and its `429 budget_exhausted` reaches the caller as is and is not a breaker failure. Other backends never get those headers |
| `queue_wait_s` | 0 | With `max_in_flight`: a call to a full backend waits up to this many seconds for a free slot instead of being skipped. For a provider's concurrency limit on the last backend of a route (Anthropic refuses past about 20 calls at once per organisation on a new account) |
| `price_in_inr_per_mtok`, `price_out_inr_per_mtok` | 0 for `local`; **required** for `hosted` | INR per million prompt and completion tokens. A hosted backend without prices refuses to start: it would spend money the budget can't see |

## Cost and budget

Each call's cost is the answering backend's prices times the usage it reported. It appears as `X-TG-Cost-INR` on non-streamed replies (a stream's headers leave before its usage arrives), as `cost_inr` in the request log, and in the metric `tokengate_cost_inr_total{key, backend}`.

Each key has a daily budget in INR (`daily_inr`). Before calling a backend, the gateway holds the request's worst case (prompt estimate plus the completion cap, at the backend's prices) and swaps it for the real cost afterwards, so concurrent requests can't overspend. Local backends cost INR 0, so an exhausted budget only removes hosted backends from the route:

| Situation | Result |
|---|---|
| The local backend answers, hosted is over budget | `200`; the log's `budget_skipped` lists the hosted backends |
| The local backend fails, hosted is over budget | `429 budget_exhausted`, naming the skipped backends |
| No backend in the route fits the budget | `429 budget_exhausted` |

## Circuit breaker and queue depth

Each backend has a circuit breaker. After `breaker_failures` failures in a row (timeout, connection error, 429, 5xx, provider key refused, unusable reply or stream), it opens: the backend is skipped at once, without waiting for another timeout. After `breaker_cooldown_s`, one trial call goes through; success closes the breaker, failure opens it again. A call that started before the breaker opened and fails afterwards changes nothing: it's old news, so it neither restarts the cooldown nor ends a trial. A 4xx doesn't count: the backend answered, the request was wrong.

With `max_in_flight` set, a backend already handling that many calls is skipped too. That isn't counted as a failure: busy is not broken.

A skipped backend shows up like any other attempt, with outcome `breaker_open` or `queue_full` and 0 ms, so it appears in `X-TG-Fallback-Reason`, the request log and `tokengate_backend_attempts_total`. If every backend in the route is skipped, the answer is `503 upstream_unavailable` with `Retry-After`: no backend was called, so try again later. Gauges: `tokengate_breaker_state` (0 closed, 1 open, 2 half-open) and `tokengate_in_flight`, per backend.

## Routes

The request's `model` names a route; the route is a list of backends tried in order (see [Design decisions](#design-decisions) for the fallback rules). A request with no `model` uses `DEFAULT_ROUTE`.

| Header `X-TG-Route` | Keeps from the route's chain |
|---|---|
| `auto` (default) | every backend |
| `local` | `local` backends only: never sends the prompt to a provider |
| `hosted` | `hosted` backends only |

| Case | Response |
|---|---|
| `model` is not a route (only when `ROUTES` is set) | `404 model_not_found` |
| `X-TG-Route` is not one of the values above | `400 invalid_request` |
| `X-TG-Route` asks for a kind the route never lists (e.g. `hosted` on a local-only route) | `400 route_not_allowed`, in any mode |
| The route lists it, but `TG_MODE=hosted-only` removed it (e.g. `local` on a mixed route) | `503 no_backend_for_route`: the same request works on a `local-first` deployment |

These are checked before the rate limit and the token budget, so a refused route costs nothing. The response says which kind of backend answered (`X-TG-Route-Used: local | hosted`) and, after a fallback, why the first one was skipped (`X-TG-Fallback-Reason`: `timeout`, `connect_error`, `bad_response`, `bad_stream`, `auth_rejected`, `empty_reply`, `http_<code>`, `breaker_open` or `queue_full`).

## Streaming

- **Fallback only before the first token.** Until a backend produces its first token (text, reasoning or a tool call), any timeout, connection error, 429, 5xx or broken stream moves on to the next backend. The client sees nothing of the failed attempt.
- **A reply with no answer is a failure.** A reply that finishes without content, a refusal or a tool call (for example, a model that spends all of `max_tokens` on reasoning) moves on to the next backend. If none is left: `502 empty_reply`, whose message gives the `finish_reason`. It isn't counted toward the circuit breaker: a small `max_tokens` is often the caller's choice, not the backend's fault.
- **After the first token there is no fallback.** The HTTP status is already sent, so a later failure arrives as a final `data: {"error": ...}` event with no `data: [DONE]`. Treat a stream without `[DONE]` as incomplete. A stream that sent only reasoning and then finished ends this way too, with error type `empty_reply`.
- **Tokens are charged however the stream ends.** The gateway asks the backend for usage (`stream_options.include_usage`). If the stream is cancelled, fails or has no usage, it charges an estimate (about 4 characters per token, at least one per received chunk) and counts it in `tokengate_estimated_usage_total`.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer sk-local" \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

## Request log

Every request to `/v1/chat/completions` and `/demo/chat` writes one JSON line to stdout when it finishes (a stream, when it ends):

```json
{"event": "request", "request_id": "manual-1", "path": "/v1/chat/completions", "stream": false, "key": "local-test", "model": null, "route": "local", "status": 502, "error": "upstream_unavailable", "backend": null, "fell_back": false, "route_used": null, "fallback_reason": null, "attempts": [{"backend": "dead", "outcome": "connect_error", "latency_ms": 14.5}], "prompt_tokens": 0, "completion_tokens": 0, "usage_estimated": false, "stream_outcome": null, "ttft_ms": null, "latency_ms": 14.8}
```

- `X-Request-ID`: send one (letters, digits, `.`, `_`, `-`, up to 64) to follow a call across services; otherwise the gateway makes one. Either way it comes back in the response header.
- `X-TG-Tag`: label a call with what it is for (`brain.s0.research`, `lattice.enrich`): 1–64 letters, digits, `.`, `_`, `:`, `/`, `-`. Stored as `tag` on the log line, refused calls included. Any other value gets `400 invalid_request` before the rate limit and budget. Not sent to backends, and not a metric label (unbounded values would blow up Prometheus' series count).
- `traceparent` ([W3C Trace Context](https://www.w3.org/TR/trace-context/)): its trace ID is stored as `trace_id`, so your trace can be joined to the gateway's record of the call. An invalid header is ignored, never refused, as the spec says. Spans are not exported yet.
- `ttft_ms` (streams): from the request arriving to the first token, including failed attempts.
- `cost_inr`: the call's cost in INR (0 for local). `budget_skipped`: backends left out because their worst case didn't fit the key's budget. `tag`, `trace_id`: see above. (These were added after the example line above was captured.)
- Never logged: prompt text, replies, API keys (only the key's policy name), client IP addresses.

## Call log (Postgres)

Set `DATABASE_URL` (e.g. `postgresql://tg:<password>@localhost:5432/tokengate`) and every request line above also becomes a row in the `call_log` table, created at first connect. Without it, only the stdout line is written.

- **Off the request path:** a call only puts its finished line on an in-memory queue (`CALL_LOG_QUEUE`, default 1000 lines). A background task writes batches of up to 100 rows. A slow or dead database never delays or fails a call.
- **Overflow and errors are counted, not hidden:** `tokengate_call_log_rows_total{outcome="written"|"failed"|"dropped"}`. `failed` means a database error; that batch is lost from the table and the next one tries again. `dropped` means the queue was full. `lost` means still unwritten when shutdown gave up after 5 s. The stdout line is always written.
- **At shutdown,** queued lines get up to 5 seconds to reach the table.
- **Columns:** `ts`, `request_id`, `path`, `trace_id`, `key` (policy name), `tag`, `model`, `route`, `backend`, `route_used`, `fallback_reason`, `status`, `error`, `stream`, `stream_outcome`, `tokens_in`, `tokens_out`, `usage_estimated`, `cost_inr`, `latency_ms`, `ttft_ms`, `attempts` (JSON). Indexed on `(key, ts)` and `(tag, ts)`.

**Budget after a restart:** at startup the gateway adds each key's spend so far today (UTC), read from this table, to its budget, so a restart doesn't hand a key its full day back. Until that read has worked, a call that needs a hosted backend waits for it, up to 20 seconds (the first call after a scale-to-zero cold start arrives while a woken database is still answering); if it still hasn't worked, hosted backends are skipped and a hosted-only call gets `429 budget_exhausted` saying the budget is being restored. Local backends, which cost nothing, answer at once. The read is retried every 5 seconds while the database is down. Spend that never reached the table (rows dropped or failed above) is not counted. Without `DATABASE_URL`, a restart starts every budget from zero.

Spend per tag today:

```sql
SELECT tag, sum(cost_inr) FROM call_log WHERE ts >= date_trunc('day', now()) GROUP BY tag;
```

The tests for the real table run in CI against a Postgres service container (`TEST_DATABASE_URL`); locally they are skipped unless you set it.

## Local model (Ollama)

Install [Ollama](https://ollama.com), pull a model, and list it first in a route so hosted backends are only used when it fails:

```bash
export BACKENDS='[
  {"name":"local","kind":"local","base_url":"http://127.0.0.1:11434/v1","model":"qwen3-vl:8b-instruct","connect_timeout_s":2,"first_token_timeout_s":90,"timeout_s":180},
  {"name":"hosted","kind":"hosted","base_url":"https://generativelanguage.googleapis.com/v1beta/openai","model":"<model>","api_key_env":"GEMINI_API_KEY","timeout_s":60}
]'
export ROUTES='{"local": ["local"], "default": ["local", "hosted"]}'
```

- Give `first_token_timeout_s` room for loading the model on the first request.
- Use a model that does not reason. `qwen3-vl:8b` reasons before answering, its reasoning uses up `max_tokens`, and Ollama ignores `think: false` for it: in 5 of 12 test calls with `max_tokens` 1,500 (four different ways of asking it not to reason) the whole budget went on reasoning and the answer was empty, so the gateway fell back to the hosted backend. `qwen3-vl:8b-instruct` has no reasoning step and answered a short question in 4 tokens.
- With a reasoning model, the first token that ends the fallback window may be a reasoning token.

## Chain-through: one budget for two gateways

The PC gateway can use the cloud gateway as its hosted backend, so provider keys and the one hosted budget live only in the cloud:

```json
{"name": "cloud", "kind": "hosted", "base_url": "https://<cloud gateway>/v1", "model": "<cloud route>",
 "api_key_env": "CLOUD_GATEWAY_KEY", "tokengate": true, "price_in_inr_per_mtok": 0, "price_out_inr_per_mtok": 0}
```

- **Prices 0 at the PC:** the cloud gateway does the charging, so the PC's own budget never caps hosted calls.
- **Call logs can be joined:** the cloud's call log gets the same request ID, tag and trace ID as the PC's.
- **The cloud's budget refusals pass through:** they reach the caller as `429 budget_exhausted`.
- **Tested here:** `python -m scripts.gate.chain` runs both gateways on one machine; CI runs it on every push.

To run the cloud side on Google Cloud Run (scale to zero, one instance, hosted-only), with a serverless Postgres such as Neon for the call log:

```bash
GCP_PROJECT=<project> DATABASE_URL_FILE=~/.tokengate/neon.url deploy/cloud-run.sh
```

The script builds the image from a clean copy of `HEAD`, keeps the provider key, the database URL and the PC's gateway key in Secret Manager (read from files, never printed), switches `/metrics` and the API docs off (`METRICS_ENABLED=false`, `DOCS_ENABLED=false`) because the URL is public, and prints the service URL. The PC's key at the cloud is made once into `~/.tokengate/cloud-key` with a small daily cap; raise `CLOUD_KEY_DAILY_INR` for real use. Then check the chain against the deployed gateway, reading the cloud's own log with `gcloud`:

```bash
CLOUD_GATEWAY_KEY=$(cat ~/.tokengate/cloud-key) python -m scripts.gate.chain \
  --cloud-url <service URL>/v1 --cloud-model hosted \
  --cloud-log-cmd "gcloud logging read 'resource.type=cloud_run_revision AND jsonPayload.event=request' --project <project> --freshness=1h --limit=200 --format=json"
```

The script sends plain and streamed calls until the cloud's budget refuses three, then checks that the tag and trace ID reached the cloud's log and that the cloud made no provider attempt after its first refusal. This deployed mode is tested here against a local gateway standing in for the cloud.

**On the PC (Compose):** `deploy/tokengate.env` has the PC call Claude directly. To chain through the cloud instead, override three variables in your local `.env` (Compose loads it after `deploy/tokengate.env`, so it wins; nothing is committed): `BACKENDS` with the local backend and a `"tokengate": true` backend pointing at the cloud URL (as in the JSON above, `timeout_s` 90 to cover a cold start and the budget restore), `ROUTES` naming that backend instead of the direct Claude one, and `CLOUD_GATEWAY_KEY`. Then `docker compose up -d gateway`. With the local model down, a call to the `tokengate` route is answered by the cloud (`X-TokenGate-Backend: cloud`, `X-TG-Cost-INR: 0.000000` at the PC) and the same request ID, tag and trace ID are in the cloud's log.

- **One cap for hosted spend:** only the cloud gateway's limits count: the PC's key there (`CLOUD_KEY_DAILY_INR`) and the cloud's monthly ceiling (`CLOUD_MONTHLY_INR`, default 1000, set as `MONTHLY_INR`). The PC's per-key daily limits no longer cover hosted calls, because the cloud backend is priced 0 at the PC: one caller can use the whole cloud allowance. Give each caller its own cloud key if that matters.

## Run as a service (Docker Compose)

`docker-compose.yml` runs the gateway, Postgres for the call log and Prometheus, each with `restart: unless-stopped`. Ollama stays on the host and is reached at `host.docker.internal`.

```bash
cp .env.example .env            # fill in ANTHROPIC_API_KEY, POSTGRES_PASSWORD and GATEWAY_KEYS
docker compose up -d --build    # gateway on 127.0.0.1:8080, Prometheus on 127.0.0.1:9090
deploy/smoke.sh                 # with SMOKE_KEY=<one of your gateway keys>
```

- Configuration without secrets is in `deploy/tokengate.env`: backends, routes (including `tokengate`, the model name Lattice sends) and the Claude concurrency limit. Check the Claude prices there before use; they are placeholders.
- Secrets live only in `.env`, which git ignores.
- Ports are bound to 127.0.0.1, so only programs on the same machine can reach them.
- The call log lives in the `pgdata` volume, so budgets survive restarts and rebuilds.
- CI builds and starts the same stack on every push and runs `deploy/smoke.sh` against it. It then runs the same image with `TG_MODE=hosted-only`, the cloud mode (`deploy/smoke_hosted_only.sh`): only routes with a hosted backend are offered, and `X-TG-Route: local` gets 503. The smoke test checks health, the budget restore from Postgres, the routes, a call reaching the call log, Prometheus scraping the gateway, and the restore again after a gateway restart.

## Gate checks (milestone v0.2.0)

Each check is a script that starts a real gateway process (and, where needed, a fake backend with a fixed latency) and prints `PASS` or `FAIL`:

| Check | Command | Target | Last result |
| --- | --- | --- | --- |
| Gateway overhead | `python -m scripts.gate.overhead` | p95 < 20 ms over a fake backend with a fixed 50 ms latency | **PASS** (2026-12-05, dev PC under WSL2, n=200 per case): p95 2.6 ms plain and 2.0 ms streamed with one caller; 14.1 ms and 16.3 ms with 10 concurrent callers |
| Budget burst | `python -m scripts.gate.budget_burst` | 0 hosted calls after the daily cap; refusals are `429 budget_exhausted` | **PASS** (2026-12-05): 160 calls in 3 waves of 50 plus 10 more; 9 served (INR 135 of a 150 cap), 151 refused, 0 backend calls after the first refusal. Also run in CI (small) |
| Local time to first token | `python -m scripts.gate.ttft` (needs Ollama) | Reported: Brain's baseline for its < 2 s target | 2026-12-06, `qwen3-vl:8b-instruct` on an RTX 5060 Ti, 20 warm streamed calls: first token and first *answer* token both **p95 30 ms**, p50 29 ms. Cold start: 333 ms. (The reasoning model `qwen3-vl:8b`, 2026-12-05: first answer token p95 5.1 s, p50 3.1 s, because it reasons first.) |
| Chaos | `python -m scripts.gate.chaos` (needs Ollama and `ANTHROPIC_API_KEY`) | Ollama stopped mid-run during 50 requests (half streamed): calls with no token yet succeed via hosted with the reason logged; streams past their first token end with an error event | **PASS** twice in a row (2026-12-05): 49 calls with no token at the stop all answered by Claude (26 `connect_error`, 23 `breaker_open`); 1 stream cut mid-answer ended with an error event. Before `queue_wait_s` on Claude, 3 of 4 runs had a few 429s from Anthropic's concurrency limit |
| Chain-through | `python -m scripts.gate.chain` (local mechanics, also in CI); with `--cloud-url` against a deployed gateway | PC gateway → cloud gateway: calls succeed, tag and trace reach the cloud log, the cloud budget is the only cap | **PASS** against the deployed gateway (2026-12-06, Cloud Run in `asia-south1`, Neon Postgres, real Claude Haiku): a plain and a streamed call succeeded; the tag, trace ID and request ID were in the cloud's own log; 3 calls past the cloud's budget got `429 budget_exhausted`; the cloud made no provider attempt after its first refusal. 5 calls, 3 refused. Local mechanics also pass (2026-12-05) |
| Local load shedding (not a gate row) | `python -m scripts.gate.shed` (needs Ollama and `ANTHROPIC_API_KEY`) | With `max_in_flight` 1 on Ollama, simultaneous calls beyond one go to Claude, and the reply says why | **PASS** (2026-12-05): of 3 calls, 1 answered by Ollama, 2 by Claude with `X-TokenGate-Fallback: true`, `X-TG-Route-Used: hosted`, `X-TG-Fallback-Reason: queue_full`. Measured first: this Ollama generates one reply at a time |
| Cost log within 1% of provider usage | `python -m scripts.gate.cost` (needs `ANTHROPIC_API_KEY`) | 20 hosted calls: the gateway's token totals within 1% of Anthropic's | **PASS** (2026-12-06, 19:54:45–19:55:03 UTC, Haiku, 20 calls, half streamed): the gateway logged 440 input and 835 output tokens, none estimated. Anthropic's Console usage for that key and hour (hourly buckets only) was 552 input and 885 output: the gateway's 440 and 835 plus 112 and 50 for the cloud gateway's 3 calls in the same hour, so each total differs by 0.00%. An earlier hour also matched: 96 tokens in the Console, 96 logged |
| Budget survives a restart | `pytest tests/test_call_log_postgres.py` | After a restart a key has what it had left | **PASS** in CI against Postgres 16, and on the PC: `deploy/smoke.sh` restarts the Compose gateway and checks the budget is restored (2026-12-06); the 18 Postgres and restore tests also pass against a real Neon branch |

Overhead is a call's time through the gateway minus the median time of the same call straight to the backend, so it includes the gateway's own hop to the backend. With 10 concurrent callers and a fixed backend latency, calls arrive in step, so the tail includes queueing behind each other in the gateway's one event loop.

## Run locally

Dependencies are declared as ranges in `requirements.txt` and `requirements-dev.txt` and locked, with hashes, in `requirements.lock` (the image) and `requirements-dev.lock` (CI). After changing a range, regenerate both: `pip-compile --strip-extras --generate-hashes --allow-unsafe -o requirements.lock requirements.txt`, and the same for `-dev`. Each test times out after 30 s.

```bash
pip install --require-hashes -r requirements-dev.lock   # the exact versions CI tests
pytest

export GEMINI_API_KEY=...        # your provider key, never committed
export BACKENDS='[{"name":"primary","kind":"hosted","base_url":"https://generativelanguage.googleapis.com/v1beta/openai","model":"<model>","api_key_env":"GEMINI_API_KEY","timeout_s":15,"price_in_inr_per_mtok":<price>,"price_out_inr_per_mtok":<price>}]'
export GATEWAY_KEYS='{"sk-local":{"name":"demo","rpm":20,"daily_inr":50}}'
uvicorn app.main:app_factory --factory --port 8080
```

Check current model names with your provider before using them.

### Show the fallback

Put a dead backend first. The demo page then shows attempt 1 failing and attempt 2 serving the reply:

```bash
export BACKENDS='[
  {"name":"dead-primary","kind":"local","base_url":"http://127.0.0.1:9999/v1","model":"x","timeout_s":2},
  {"name":"real","kind":"hosted","base_url":"https://generativelanguage.googleapis.com/v1beta/openai","model":"<model>","api_key_env":"GEMINI_API_KEY","timeout_s":15}
]'
```

## Deploy

Not deployed yet. The `Dockerfile` builds the image; the planned host is Google Cloud Run. Whatever the host:

- Run exactly one instance: limits, budgets and circuit breakers are held in memory.
- Keep provider keys and `GATEWAY_KEYS` in the host's secret store, never in the repo, and cap spend at the provider.
- Set `TRUSTED_PROXY_HOPS` to the number of proxies in front of the gateway, or every demo visitor shares one per-IP limit.

## Design decisions

- **No splicing of replies.** Switching backends mid-stream would join two models' answers, so fallback stops at the first token.
- **Routes live in config, not code.** A new model or fallback chain is an environment change, so later backends (vLLM, a fine-tuned model) plug in without a code change.
- **`X-TG-Route` only narrows a route.** A caller can keep a prompt off paid providers (`local`), but cannot reach a backend the route doesn't list.
- **Ordered fallback, not load balancing.** The first backend is the preferred one (cheapest or fastest, e.g. a local GPU later). Others exist only for availability, so order is the simplest correct policy.
- **No fallback on other 4xx.** A 400 means the request is wrong; retrying elsewhere wastes a call and hides the bug. Timeouts, connection errors, 429 and 5xx indicate the *backend* is the problem.
- **A backend refusing our own key (401 or 403) falls back.** That key is the gateway's configuration, not the caller's, so the caller never sees the provider's 401. The attempt shows as `auth_rejected` and counts toward the circuit breaker, because a wrong key never fixes itself. If no backend is left: `502 gateway_misconfigured`.
- **In-memory limits.** Sliding-window RPM and a daily INR budget (priced from the upstream `usage` field, or estimated for incomplete streams) live in the process. This is correct only with a single instance. Scaling out means moving this state to Redis.
- **Demo key stays server-side.** The browser calls `/demo/chat`; the gateway applies the demo policy itself, so no API key ships to the client. Abuse is bounded by the per-IP limit, the per-key RPM and the daily budget.
- **Constant-time key comparison** (`hmac.compare_digest`) when checking the bearer key.

## Known limits

- The demo page does not stream.
- Estimated token counts are rough.
- Single instance only (in-memory limits, lost on restart).
- Requests, streamed or not, reserve an *estimate* of the prompt (4 chars per token) plus the completion cap, so real usage can overshoot the budget slightly.
- A local GPU backend is not part of any public demo.

## Hardening in v0.1.1

| Defect | Cause | Fix |
|---|---|---|
| Demo per-IP limit bypassed by sending any `X-Forwarded-For` | The leftmost header entry was used, and the client writes that one | `client_ip()` ignores the header unless `TRUSTED_PROXY_HOPS` is set, then takes the entry added by our own outermost proxy; falls back to the socket peer if the header is too short |
| Concurrent requests overspend the daily token budget | The budget was checked before the upstream call and charged after it, so every request in flight passed the check | Reserve the worst case (prompt estimate + completion cap) before the call, settle to real usage on success, release on failure. A completion cap is now always sent upstream |
| Upstream 200 with a non-JSON or non-object body gave a 500 | `resp.json()` ran outside any error handling | Recorded as attempt outcome `bad_response`; the next backend is tried, 502 if none is left |
| JSON body that is not an object (array, string, null) gave a 500 | `.get()` was called on whatever JSON arrived | 400 `invalid_request` on both endpoints |

Also: `max_tokens` / `max_completion_tokens` must be positive integers (else 400), and upstream `usage` numbers are untrusted: anything that is not a non-negative integer counts as 0.

## Roadmap

Hardening, Redis-backed limits, Postgres usage log, circuit breaker, Grafana dashboard, vLLM and benchmarks.
