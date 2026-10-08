#!/usr/bin/env bash
# Sequential training queue (one job at a time: every job wants all CPU cores).
# Usage: scripts/train_queue.sh [profile]   - finished runs are skipped, so it is safe to re-run.
set -u
cd "$(dirname "$0")/.."
PROFILE="${1:-cpu_small}"
PY="${PYTHON:-.venv/bin/python}"
LOG="logs/train_${PROFILE}.log"
NOISE="cpu_feature_guard|To enable|I0000|W0000|local_rendezvous|epoch_iterator|data_adapters|UserWarning|return MobileNetV3|FutureWarning|warnings.warn"
mkdir -p logs
run() {
  echo "=== $(date '+%H:%M:%S') $* ===" | tee -a "$LOG"
  "$PY" -m src.train --profile "$PROFILE" "$@" 2>&1 | grep --line-buffered -v -E "$NOISE" | tee -a "$LOG"
}
other() { [ "$1" = "mobilenetv2" ] && echo mobilenetv3s || echo mobilenetv2; }

# 1) Primary protocol: leakage-safe split, all model families
run --model mobilenetv3s --split safe
run --model mobilenetv2  --split safe
run --model cnn          --split safe
run --model baseline     --split safe

# 2) Benchmark size/latency and apply the selection rule (src/evaluate.py: select_model)
echo "=== $(date '+%H:%M:%S') evaluate (benchmark + selection) ===" | tee -a "$LOG"
"$PY" -m src.evaluate --profile "$PROFILE" --no-stress 2>&1 | grep --line-buffered -v -E "$NOISE" | tee -a "$LOG"
ARCH=$("$PY" -c "
from src.utils import load_config, load_json
from pathlib import Path
cfg = load_config('$PROFILE')
print(load_json(Path(cfg['paths']['tables']) / 'model_selection.json')['selected_run'].split('_')[0])" 2>/dev/null | tail -1)
ARCH="${ARCH:-mobilenetv3s}"
echo "=== selected architecture: $ARCH ===" | tee -a "$LOG"

# 3) Domain-gap experiment: field-style augmentation for the selected architecture
run --model "$ARCH" --split safe --aug robust

# 4) Leakage experiment: the same models on the original Kaggle train/valid split
run --model baseline --split original
run --model cnn      --split original
run --model "$ARCH"  --split original

# 5) Optional extras (lowest priority, safe to interrupt)
run --model autoencoder      --split safe
run --model "$(other "$ARCH")" --split original
run --model "$(other "$ARCH")" --split safe --aug robust
echo "=== $(date '+%H:%M:%S') QUEUE DONE ===" | tee -a "$LOG"
