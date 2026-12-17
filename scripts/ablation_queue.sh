#!/usr/bin/env bash
# (1) R6 third seed, (2) translate-train data-size ablation: R5b config with 25% / 50% of the translated
# copies x 3 seeds (0% = R4b, 100% = R5b already exist). Every model is scored on all translated splits.
# Usage: bash scripts/ablation_queue.sh      logs -> runs/logs/
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY="python -X utf8"
mkdir -p runs/logs
log(){ echo "[$(date +%H:%M)] $*"; }
PSEUDO="data/pseudo_surprise/slk_Latn/eval.jsonl data/pseudo_surprise/rus_Cyrl/eval.jsonl"
M2M="data/pseudo_surprise_m2m/slk_Latn/eval.jsonl data/pseudo_surprise_m2m/rus_Cyrl/eval.jsonl"
UNSEEN="data/pseudo_surprise/ces_Latn/eval.jsonl data/pseudo_surprise/ukr_Cyrl/eval.jsonl data/pseudo_surprise/bul_Cyrl/eval.jsonl"

score(){  # score <run>: all translated splits, skipping ones already done
  local n="$1" m="runs/$1/model"
  [ -f "runs/$n/pseudo_results.json" ] || $PY src/eval_model.py --model $m --splits $PSEUDO --tag pseudo > runs/logs/mteval_$n.log 2>&1 || log "FAIL pseudo $n"
  [ -f "runs/$n/m2m_results.json" ]    || $PY src/eval_model.py --model $m --splits $M2M --tag m2m > runs/logs/m2m_$n.log 2>&1 || log "FAIL m2m $n"
  [ -f "runs/$n/unseen_results.json" ] || $PY src/eval_model.py --model $m --splits $UNSEEN --tag unseen > runs/logs/unseen_$n.log 2>&1 || log "FAIL unseen $n"
}
run(){
  local name="$1"; shift
  if [ ! -f "runs/$name/results.json" ]; then
    log "start $name"
    $PY "$@" --out "runs/$name" > "runs/logs/$name.log" 2>&1 || { log "FAIL  $name"; return; }
    log "done  $name"
  fi
  score "$name"
}

LARGE="--model xlm-roberta-large --lambda_intent 0 --bs 2 --grad_accum 16 --lr 1e-5"
run "r6-imtl-large-manip-tt-s2" src/train_multitask.py $LARGE --data data/processed_tt --seed 2
for s in 42 1 2; do score "r6-imtl-large-manip-tt-s$s" ; done 2>/dev/null
for f in 25 50; do for s in 42 1 2; do
  run "r5b-tt$f-s$s" src/train_multitask.py --data data/processed_tt_f$f --lambda_intent 0 --seed $s
done; done
log "ablation queue finished"
