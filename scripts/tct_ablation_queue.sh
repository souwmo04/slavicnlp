#!/usr/bin/env bash
# Ablation of translation-consistency training (R8 = KL 1.0 + cos 0.5), 3 seeds each:
#   r8a-kl   : KL only        (lambda_cos 0)
#   r8b-cos  : cosine only    (lambda_kl 0)
#   r8c-pair : paired batches, no consistency loss (both 0): separates the loss from the paired batching
# Usage: bash scripts/tct_ablation_queue.sh     logs -> runs/logs/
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
}
run(){  # run <name> <lambda_kl> <lambda_cos> <seed>
  local name="$1"
  if [ ! -f "runs/$name/results.json" ]; then
    log "start $name"
    $PY src/train_tct.py --data data/processed_tt_raw --lambda_kl "$2" --lambda_cos "$3" --seed "$4" \
        --out "runs/$name" > "runs/logs/$name.log" 2>&1 || { log "FAIL  $name"; return; }
    log "done  $name"
  fi
  score "$name"
  rm -rf "runs/$name/model/encoder"/*.safetensors 2>/dev/null  # keep disk free: probs + results are enough
  log "scored $name"
}
for s in 42 1 2; do
  run "r8a-kl-s$s"   1.0 0.0 $s
  run "r8b-cos-s$s"  0.0 0.5 $s
  run "r8c-pair-s$s" 0.0 0.0 $s
done
log "tct ablation queue finished"
