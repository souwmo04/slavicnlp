#!/usr/bin/env bash
# GPU run queue (see PLAN.md). Runs sequentially; skips runs whose results.json already exists.
# Usage: bash scripts/run_queue.sh [seed]      logs -> runs/logs/<name>.log
set -u
cd "$(dirname "$0")/.."
SEED="${1:-42}"
mkdir -p runs/logs

run() {
  local name="$1"; shift
  if [ -f "runs/$name/results.json" ]; then echo "[skip] $name"; return; fi
  echo "[$(date +%H:%M)] start $name"
  if python -X utf8 "$@" --seed "$SEED" --out "runs/$name" > "runs/logs/$name.log" 2>&1; then
    echo "[$(date +%H:%M)] done  $name"
  else
    echo "[$(date +%H:%M)] FAIL  $name (see runs/logs/$name.log)"
  fi
}

run "r1-xlmr-base-s$SEED"         src/train_transformer.py
run "r2-xlmr-base-deb-s$SEED"     src/train_transformer.py --data data/processed_debiased
run "r3-imtl-base-deb-s$SEED"     src/train_multitask.py   --data data/processed_debiased
run "r4a-imtl-deb-intent-s$SEED"  src/train_multitask.py   --data data/processed_debiased --lambda_manip 0
run "r4b-imtl-deb-manip-s$SEED"   src/train_multitask.py   --data data/processed_debiased --lambda_intent 0
echo "[$(date +%H:%M)] queue finished"
