#!/usr/bin/env bash
# Overnight queue: XLM-R large (best config) + extra seeds for the base-model claims.
# Usage: bash scripts/night_queue.sh <data_dir> <tag>     e.g. data/processed_tt tt
set -u
cd "$(dirname "$0")/.."
DATA="${1:-data/processed_tt}"; TAG="${2:-tt}"
PY="python -X utf8"
mkdir -p runs/logs
log(){ echo "[$(date +%H:%M)] $*"; }
mteval(){ $PY src/eval_model.py --model runs/$1/model --splits data/pseudo_surprise/slk_Latn/eval.jsonl data/pseudo_surprise/rus_Cyrl/eval.jsonl --tag pseudo > runs/logs/mteval_$1.log 2>&1 || log "FAIL mt-eval $1"; }
run(){
  local name="$1"; shift
  if [ -f "runs/$name/results.json" ]; then log "skip $name"; return 0; fi
  log "start $name"
  if $PY "$@" --out "runs/$name" > "runs/logs/$name.log" 2>&1; then log "done  $name"; mteval "$name"; return 0
  else log "FAIL  $name"; return 1; fi
}

# 1) large model, manipulation head (best C2 variant), embeddings frozen to fit 8 GB
run "r6-imtl-large-manip-$TAG-s42" src/train_multitask.py --model xlm-roberta-large --data "$DATA" \
    --lambda_intent 0 --bs 2 --grad_accum 16 --lr 1e-5 --seed 42 \
|| run "r6-imtl-large-manip-$TAG-l384-s42" src/train_multitask.py --model xlm-roberta-large --data "$DATA" \
    --lambda_intent 0 --bs 2 --grad_accum 16 --lr 1e-5 --max_len 384 --head 288 --seed 42

# 2) seeds 1 and 2 for the base-model ablation claims (debiasing, manip head, translate-train)
for S in 1 2; do
  run "r1-xlmr-base-s$S"              src/train_transformer.py --seed $S
  run "r2-xlmr-base-deb-s$S"          src/train_transformer.py --data data/processed_debiased --seed $S
  run "r4b-imtl-deb-manip-s$S"        src/train_multitask.py   --data data/processed_debiased --lambda_intent 0 --seed $S
  run "r5b-imtl-deb-manip-tt-s$S"     src/train_multitask.py   --data data/processed_tt --lambda_intent 0 --seed $S
done
log "night queue finished"
