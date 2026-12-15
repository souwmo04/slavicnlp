#!/usr/bin/env bash
# R7: XLM-R large on raw text + translate-train; R6 second seed. ~2 h each on an RTX 4060 8 GB.
# Usage: bash scripts/large_queue.sh
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1  # models are cached; avoids failing when the network is down
PY="python -X utf8"
mkdir -p runs/logs
[ -f data/processed_tt_raw/train.jsonl ] || $PY src/build_translate_train.py --base data/processed --out data/processed_tt_raw
log(){ echo "[$(date +%H:%M)] $*"; }
run(){
  local name="$1"; shift
  if [ -f "runs/$name/results.json" ]; then log "skip $name"; return; fi
  log "start $name"
  if $PY "$@" --out "runs/$name" > "runs/logs/$name.log" 2>&1; then log "done  $name"
    $PY src/eval_model.py --model runs/$name/model --splits data/pseudo_surprise/slk_Latn/eval.jsonl data/pseudo_surprise/rus_Cyrl/eval.jsonl --tag pseudo > runs/logs/mteval_$name.log 2>&1 || log "FAIL mt-eval $name"
  else log "FAIL  $name"; fi
}
LARGE="--model xlm-roberta-large --lambda_intent 0 --bs 2 --grad_accum 16 --lr 1e-5"
run "r7-imtl-large-manip-rawtt-s42" src/train_multitask.py $LARGE --data data/processed_tt_raw --seed 42
run "r6-imtl-large-manip-tt-s1"     src/train_multitask.py $LARGE --data data/processed_tt --seed 1
run "r7-imtl-large-manip-rawtt-s1"   src/train_multitask.py $LARGE --data data/processed_tt_raw --seed 1
run "r7-imtl-large-manip-rawtt-s2"   src/train_multitask.py $LARGE --data data/processed_tt_raw --seed 2
log "large queue finished"
