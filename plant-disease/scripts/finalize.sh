#!/usr/bin/env bash
# Everything after training, in dependency order. Safe to re-run; each step logs to logs/finalize.log.
# Usage: scripts/finalize.sh [profile]
set -u
cd "$(dirname "$0")/.."
PROFILE="${1:-cpu_small}"
PY="${PYTHON:-.venv/bin/python}"
LOG="logs/finalize_${PROFILE}.log"
NOISE="cpu_feature_guard|To enable|I0000|W0000|local_rendezvous|epoch_iterator|data_adapters|UserWarning|return MobileNetV3|FutureWarning|warnings.warn|^INFO:|absl::InitializeLog"
step() {
  echo "=== $(date '+%H:%M:%S') $* ===" | tee -a "$LOG"
  "$@" 2>&1 | grep --line-buffered -v -E "$NOISE" | tee -a "$LOG"
  return "${PIPESTATUS[0]}"
}
step "$PY" -m src.evaluate --profile "$PROFILE"            || exit 1   # metrics, latency (run with an idle CPU), stress test, selection
step "$PY" -m src.export --profile "$PROFILE"              || exit 1   # calibration, TFLite/ONNX, parity, own photos
[ "$PROFILE" = "cpu_small" ] && step "$PY" scripts/make_examples.py
step "$PY" -m src.eda --profile "$PROFILE"                 || exit 1
step "$PY" -m src.figures --profile "$PROFILE"             || exit 1
step "$PY" scripts/screenshots.py --profile "$PROFILE"     || echo "screenshots FAILED" | tee -a "$LOG"
if [ "$PROFILE" = "cpu_small" ]; then
  step env DOCKER_ANON="${DOCKER_ANON:-0}" scripts/docker_check.sh
  if grep -q '"serves_ok": true' reports/tables/docker_check.json 2>/dev/null; then
    step "$PY" scripts/docker_app_test.py
    step env DOCKER_ANON="${DOCKER_ANON:-0}" bash -c 'if [ "$DOCKER_ANON" = 1 ]; then export DOCKER_CONFIG=$(mktemp -d); echo "{}" > $DOCKER_CONFIG/config.json; ln -s $HOME/.docker/cli-plugins $DOCKER_CONFIG/cli-plugins; export DOCKER_HOST=unix://$HOME/.docker/run/docker.sock; fi; docker compose down'
  fi
fi
step "$PY" notebooks/_build_notebooks.py --profile "$PROFILE" || echo "notebooks FAILED" | tee -a "$LOG"
step "$PY" -m src.figures --profile "$PROFILE"             || exit 1   # again: figure 14 etc. now see own photos / docker results
step "$PY" -m src.build_report --profile "$PROFILE"        || exit 1
step "$PY" -m src.build_slides --profile "$PROFILE"        || exit 1
echo "=== $(date '+%H:%M:%S') FINALIZE DONE ===" | tee -a "$LOG"
