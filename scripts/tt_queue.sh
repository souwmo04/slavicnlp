#!/usr/bin/env bash
# Translate-train queue: NLLB sk/ru copies of 3000 train + 600 dev docs, then retrain R2 and R4b configs.
# Usage: bash scripts/tt_queue.sh [seed]      logs -> runs/logs/
set -u
cd "$(dirname "$0")/.."
SEED="${1:-42}"
PY="python -X utf8"
mkdir -p runs/logs
log(){ echo "[$(date +%H:%M)] $*"; }

if [ ! -f data/mt_train/rus_Cyrl/train.jsonl ]; then
  log "translate train (3000)"; $PY src/translate.py --input data/processed_debiased/train.jsonl --out data/mt_train --limit 3000 > runs/logs/mt_train.log 2>&1 || { log "FAIL translate train"; exit 1; }
fi
if [ ! -f data/mt_train/rus_Cyrl/dev.jsonl ]; then
  log "translate dev (600)"; $PY src/translate.py --input data/processed_debiased/dev.jsonl --out data/mt_train --limit 600 > runs/logs/mt_dev.log 2>&1 || { log "FAIL translate dev"; exit 1; }
fi
$PY src/build_translate_train.py > runs/logs/build_tt.log 2>&1 || { log "FAIL build"; exit 1; }

run() {
  local name="$1"; shift
  if [ -f "runs/$name/results.json" ]; then log "skip $name"; return; fi
  log "start $name"
  if $PY "$@" --seed "$SEED" --out "runs/$name" > "runs/logs/$name.log" 2>&1; then log "done  $name"
  else log "FAIL  $name"; return; fi
  log "mt-eval $name"
  $PY src/eval_model.py --model runs/$name/model --splits data/pseudo_surprise/slk_Latn/eval.jsonl data/pseudo_surprise/rus_Cyrl/eval.jsonl --tag pseudo > runs/logs/mteval_$name.log 2>&1 || log "FAIL mt-eval $name"
}
run "r5b-imtl-deb-manip-tt-s$SEED" src/train_multitask.py   --data data/processed_tt --lambda_intent 0
run "r5a-xlmr-base-deb-tt-s$SEED"  src/train_transformer.py --data data/processed_tt
log "tt queue finished"
