#!/usr/bin/env bash
# Deploy the cloud gateway to Google Cloud Run: hosted-only, scale to zero, one instance.
#
#   GCP_PROJECT=my-project deploy/cloud-run.sh
#
# Needs: gcloud logged in; the project has billing and the Cloud Run, Cloud Build,
# Artifact Registry and Secret Manager APIs on; a Postgres URL in $DATABASE_URL_FILE
# (a Neon direct, non-pooled endpoint); the provider key in .env (ANTHROPIC_API_KEY).
# Secrets go from files to Secret Manager and are never printed.
#
# Choices, and why:
#   --min-instances 0   pay only while it works (the PC gateway calls it as the hosted backend)
#   --max-instances 1   the budget and circuit breaker live in one process's memory
#   --no-cpu-throttling the call log is written after the response; throttled CPU would starve it
#   METRICS_ENABLED=false, DOCS_ENABLED=false  /metrics and the API docs have no authentication and the URL is public
#   MONTHLY_INR         the PC sends its hosted calls here, so this one ceiling covers all hosted spend
set -euo pipefail

: "${GCP_PROJECT:?set GCP_PROJECT}"
REGION="${REGION:-asia-south1}"
SERVICE="${SERVICE:-tokengate-cloud}"
REPO="${REPO:-tokengate}"
DATABASE_URL_FILE="${DATABASE_URL_FILE:-$HOME/.tokengate/neon.url}"
CLOUD_KEY_FILE="${CLOUD_KEY_FILE:-$HOME/.tokengate/cloud-key}"   # the key the PC uses at the cloud
CLOUD_KEY_DAILY_INR="${CLOUD_KEY_DAILY_INR:-0.03}"               # small on purpose: raise it for real use
CLOUD_MONTHLY_INR="${CLOUD_MONTHLY_INR:-1000}"                   # the one monthly ceiling on all hosted spend
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="$REGION-docker.pkg.dev/$GCP_PROJECT/$REPO/gateway:$(git -C "$ROOT" rev-parse --short HEAD)"
g() { gcloud --project "$GCP_PROJECT" "$@"; }

[ -s "$DATABASE_URL_FILE" ] || { echo "no database URL in $DATABASE_URL_FILE"; exit 1; }
grep -q '^ANTHROPIC_API_KEY=.' "$ROOT/.env" || { echo "ANTHROPIC_API_KEY missing in .env"; exit 1; }

echo "== 1. Artifact Registry repository ($REPO in $REGION)"
g artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 \
  || g artifacts repositories create "$REPO" --repository-format docker --location "$REGION" -q

echo "== 2. Build the image from a clean copy of HEAD (not the working folder: it holds private links)"
SRC="$(mktemp -d)"; trap 'rm -rf "$SRC"' EXIT
git -C "$ROOT" archive HEAD | tar -x -C "$SRC"
g builds submit "$SRC" --tag "$IMAGE" --region "$REGION" -q

echo "== 3. Secrets (values read from files, never printed)"
put_secret() {  # name, then the value on stdin
  if g secrets describe "$1" >/dev/null 2>&1; then g secrets versions add "$1" --data-file=- -q >/dev/null
  else g secrets create "$1" --data-file=- -q >/dev/null; fi
}
grep '^ANTHROPIC_API_KEY=' "$ROOT/.env" | head -1 | cut -d= -f2- | tr -d '\n' | put_secret tg-anthropic-api-key
tr -d '\n' < "$DATABASE_URL_FILE" | put_secret tg-database-url
if [ ! -s "$CLOUD_KEY_FILE" ]; then
  (umask 077; printf 'tg-cloud-%s' "$(openssl rand -hex 24)" > "$CLOUD_KEY_FILE")
  echo "   made the PC's key for the cloud gateway: $CLOUD_KEY_FILE"
fi
python3 - "$CLOUD_KEY_FILE" "$CLOUD_KEY_DAILY_INR" <<'PY' | put_secret tg-gateway-keys
import json, sys
key = open(sys.argv[1]).read().strip()
print(json.dumps({key: {"name": "pc", "rpm": 60, "daily_inr": float(sys.argv[2])}}), end="")
PY

echo "== 4. Runtime identity that can read only these secrets"
SA="tg-cloud-run"; SA_EMAIL="$SA@$GCP_PROJECT.iam.gserviceaccount.com"
g iam service-accounts describe "$SA_EMAIL" >/dev/null 2>&1 || g iam service-accounts create "$SA" -q
for s in tg-anthropic-api-key tg-database-url tg-gateway-keys; do
  g secrets add-iam-policy-binding "$s" --member "serviceAccount:$SA_EMAIL" \
    --role roles/secretmanager.secretAccessor -q >/dev/null
done

echo "== 5. Config (no secrets) from deploy/tokengate.env, hosted-only"
ENVFILE="$(mktemp)"
python3 - "$ROOT/deploy/tokengate.env" "$CLOUD_MONTHLY_INR" > "$ENVFILE" <<'PY'
import json, sys
env = {}
for line in open(sys.argv[1]):
    line = line.strip()
    if line and not line.startswith("#"):
        k, _, v = line.partition("=")
        env[k] = v
env.update({"TG_MODE": "hosted-only", "METRICS_ENABLED": "false", "DOCS_ENABLED": "false",
            "MONTHLY_INR": sys.argv[2]})
for k, v in env.items():  # YAML: a JSON string is a valid double-quoted scalar
    print(f"{k}: {json.dumps(v)}")
PY

echo "== 6. Deploy"
g run deploy "$SERVICE" --image "$IMAGE" --region "$REGION" --service-account "$SA_EMAIL" \
  --env-vars-file "$ENVFILE" \
  --set-secrets "ANTHROPIC_API_KEY=tg-anthropic-api-key:latest,DATABASE_URL=tg-database-url:latest,GATEWAY_KEYS=tg-gateway-keys:latest" \
  --min-instances 0 --max-instances 1 --no-cpu-throttling --cpu 1 --memory 512Mi \
  --timeout 300 --allow-unauthenticated -q
rm -f "$ENVFILE"

URL="$(g run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')"
echo
echo "DEPLOYED: $URL   (the PC's backend base_url is $URL/v1)"
