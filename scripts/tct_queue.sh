#!/usr/bin/env bash
# R8 = translation-consistency training (src/train_tct.py) on the R7 setting, 3 seeds; each model is scored
# on all translated splits (NLLB, M2M, unseen cs/uk/bg) and on the official test set.
# Usage: bash scripts/tct_queue.sh      logs -> runs/logs/
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY="python -X utf8"
mkdir -p runs/logs
log(){ echo "[$(date +%H:%M)] $*"; }
PSEUDO="data/pseudo_surprise/slk_Latn/eval.jsonl data/pseudo_surprise/rus_Cyrl/eval.jsonl"
M2M="data/pseudo_surprise_m2m/slk_Latn/eval.jsonl data/pseudo_surprise_m2m/rus_Cyrl/eval.jsonl"
UNSEEN="data/pseudo_surprise/ces_Latn/eval.jsonl data/pseudo_surprise/ukr_Cyrl/eval.jsonl data/pseudo_surprise/bul_Cyrl/eval.jsonl"

score(){
  local n="$1" m="runs/$1/model"
  [ -f "runs/$n/pseudo_results.json" ] || $PY src/eval_model.py --model $m --splits $PSEUDO --tag pseudo > runs/logs/mteval_$n.log 2>&1 || log "FAIL pseudo $n"
  [ -f "runs/$n/m2m_results.json" ]    || $PY src/eval_model.py --model $m --splits $M2M --tag m2m > runs/logs/m2m_$n.log 2>&1 || log "FAIL m2m $n"
  [ -f "runs/$n/unseen_results.json" ] || $PY src/eval_model.py --model $m --splits $UNSEEN --tag unseen > runs/logs/unseen_$n.log 2>&1 || log "FAIL unseen $n"
  [ -f "preds/$n/probs.csv" ] || $PY src/predict.py --model $m --input data/test/test_all.jsonl --out preds/$n > runs/logs/test_$n.log 2>&1 || log "FAIL test $n"
}
for s in 42 1 2; do
  name="r8-tct-large-rawtt-s$s"
  if [ ! -f "runs/$name/results.json" ]; then
    log "start $name"
    $PY src/train_tct.py --data data/processed_tt_raw --seed $s --out "runs/$name" > "runs/logs/$name.log" 2>&1 \
      || { log "FAIL  $name"; continue; }
    log "done  $name"
  fi
  score "$name"; log "scored $name"
done
log "tct queue finished"
