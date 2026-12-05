#!/usr/bin/env bash
# Smoke test of the running Compose stack: run after `docker compose up -d --build --wait`.
# Uses the gateway key in $SMOKE_KEY. Exits non-zero on the first failed check.
set -euo pipefail
GW=http://127.0.0.1:8080
AUTH="Authorization: Bearer ${SMOKE_KEY:?set SMOKE_KEY}"

check() { echo "PASS  $1"; }
fail() { echo "FAIL  $1"; docker compose logs --tail 50 gateway; exit 1; }
retry() { # retry <seconds> <command...>: until it succeeds or time runs out
  local until=$((SECONDS + $1)); shift
  until "$@" >/dev/null 2>&1; do [ $SECONDS -lt $until ] || return 1; sleep 1; done
}

curl -fsS $GW/healthz >/dev/null && check "gateway /healthz" || fail "gateway /healthz"

restored() { curl -sS $GW/readyz | python3 -c "import json,sys; sys.exit(0 if json.load(sys.stdin)['budget_restored'] else 1)"; }
retry 30 restored && check "budget restored from the call log (Postgres reachable)" || fail "budget not restored"

curl -fsS -H "$AUTH" $GW/v1/models | python3 -c "
import json,sys; ids=[m['id'] for m in json.load(sys.stdin)['data']]; assert 'tokengate' in ids, ids" \
  && check "/v1/models lists the tokengate route (Lattice's model name)" || fail "/v1/models"

# A call goes through the whole path; whatever its answer, it must reach the call log.
code=$(curl -sS -o /dev/null -w '%{http_code}' -H "$AUTH" -H 'X-TG-Tag: smoke.compose' -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":5}' $GW/v1/chat/completions)
echo "      chat call answered HTTP $code"
rows() { [ "$(docker compose exec -T postgres psql -U tokengate -d tokengate -tAc \
  "select count(*) from call_log where tag = 'smoke.compose'")" -ge 1 ]; }
retry 20 rows && check "the call is in the Postgres call log" || fail "no call_log row"

scraped() { curl -fsS 'http://127.0.0.1:9090/api/v1/query?query=up%7Bjob%3D%22tokengate%22%7D' | python3 -c "
import json,sys; r=json.load(sys.stdin)['data']['result']; sys.exit(0 if r and r[0]['value'][1]=='1' else 1)"; }
retry 60 scraped && check "Prometheus scrapes the gateway" || fail "Prometheus target not up"

docker compose restart gateway >/dev/null
retry 60 curl -fsS $GW/healthz && check "gateway back after a restart" || fail "gateway did not come back"
retry 30 restored && check "budget restored again after the restart" || fail "budget not restored after restart"

echo "SMOKE: PASS"
