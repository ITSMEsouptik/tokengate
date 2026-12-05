#!/usr/bin/env bash
# The same image in the cloud's mode (milestone C8): TG_MODE=hosted-only drops local
# backends from every route. Run after `docker compose build`; uses $SMOKE_KEY.
set -euo pipefail
IMAGE=${IMAGE:-tokengate-gateway}
PORT=18081
id=$(docker run -d --rm -p 127.0.0.1:$PORT:8080 --env-file deploy/tokengate.env --env-file .env \
  -e TG_MODE=hosted-only "$IMAGE")
trap 'docker stop "$id" >/dev/null' EXIT
for _ in $(seq 1 30); do curl -fsS http://127.0.0.1:$PORT/healthz >/dev/null 2>&1 && break; sleep 1; done

curl -fsS http://127.0.0.1:$PORT/readyz | python3 -c "
import json,sys; r=json.load(sys.stdin); assert r['mode']=='hosted-only', r['mode']" \
  && echo "PASS  /readyz reports hosted-only" || { echo "FAIL  mode"; docker logs "$id"; exit 1; }

curl -fsS -H "Authorization: Bearer ${SMOKE_KEY:?set SMOKE_KEY}" http://127.0.0.1:$PORT/v1/models | python3 -c "
import json,sys
routes={m['id']: m['kinds'] for m in json.load(sys.stdin)['data']}
assert 'local' not in routes, routes                         # a local-only route can't be served
assert all(k == ['hosted'] for k in routes.values()), routes  # no local backend left in any route
assert 'tokengate' in routes, routes" \
  && echo "PASS  only hosted backends are offered (the local-only route is gone)" || { echo "FAIL  routes"; exit 1; }

code=$(curl -sS -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $SMOKE_KEY" -H 'X-TG-Route: local' \
  -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}]}' \
  http://127.0.0.1:$PORT/v1/chat/completions)
[ "$code" = "503" ] && echo "PASS  X-TG-Route: local is refused in hosted-only mode (503)" \
  || { echo "FAIL  X-TG-Route local gave $code"; exit 1; }
echo "SMOKE hosted-only: PASS"
