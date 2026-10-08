#!/usr/bin/env bash
# Build the app image, start it, wait for the health endpoint, and record the outcome honestly
# in reports/tables/docker_check.json (also when Docker is not available).
set -u
cd "$(dirname "$0")/.."
OUT=reports/tables/docker_check.json
write() { printf '{"docker_available": %s, "build_ok": %s, "serves_ok": %s, "detail": "%s", "checked_at": "%s"}\n' "$1" "$2" "$3" "$4" "$(date '+%Y-%m-%d %H:%M')" > "$OUT"; cat "$OUT"; }
if ! command -v docker >/dev/null 2>&1; then write false false false "docker CLI not installed"; exit 0; fi
if ! docker info >/dev/null 2>&1; then write false false false "docker CLI present but the daemon is not running (start Docker Desktop)"; exit 0; fi
# DOCKER_ANON=1: build with an empty, temporary Docker config so that pulling the PUBLIC base image
# never calls a credential helper (which can block on a keychain/sign-in prompt when nobody is at the keyboard).
if [ "${DOCKER_ANON:-0}" = "1" ]; then
  HOST=$(docker context inspect --format '{{.Endpoints.docker.Host}}' 2>/dev/null)
  ANON=$(mktemp -d); echo '{}' > "$ANON/config.json"
  [ -d "$HOME/.docker/cli-plugins" ] && ln -s "$HOME/.docker/cli-plugins" "$ANON/cli-plugins"
  export DOCKER_CONFIG="$ANON"; [ -n "$HOST" ] && export DOCKER_HOST="$HOST"
fi
if ! docker compose build; then write true false false "docker compose build failed"; exit 1; fi
docker compose up -d
ok=false
for i in $(seq 1 60); do
  if curl -fs http://localhost:8501/_stcore/health >/dev/null 2>&1; then ok=true; break; fi
  sleep 2
done
SIZE=$(docker image inspect plantdoc-app:latest --format '{{.Size}}' 2>/dev/null | awk '{printf "%.0f MB", $1/1e6}')
if $ok; then write true true true "image plantdoc-app:latest ($SIZE) built; /_stcore/health returned 200 on http://localhost:8501"
else write true true false "image built ($SIZE) but the health endpoint did not answer within 120 s"; fi
