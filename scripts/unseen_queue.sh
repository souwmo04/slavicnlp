#!/usr/bin/env bash
# Unseen Slavic languages (NLLB cs/uk/bg) + base-run sk/ru probabilities. Runs after robust_queue.sh.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY="python -X utf8"
log(){ echo "[$(date +%H:%M)] $*"; }
[ -f data/pseudo_surprise/bul_Cyrl/eval.jsonl ] || { log "NLLB cs/uk/bg"; $PY src/translate.py --langs ces_Latn ukr_Cyrl bul_Cyrl > runs/logs/mt_unseen.log 2>&1 || { log "FAIL NLLB unseen"; exit 1; }; }
UNSEEN="data/pseudo_surprise/ces_Latn/eval.jsonl data/pseudo_surprise/ukr_Cyrl/eval.jsonl data/pseudo_surprise/bul_Cyrl/eval.jsonl"
for m in runs/tfidf/model.pkl runs/{r1-xlmr-base,r4b-imtl-deb-manip,r5b-imtl-deb-manip-tt,r7-imtl-large-manip-rawtt}-s{42,1,2}/model; do
  d=$(dirname "$m"); [ -f "$d/unseen_bul_Cyrl_probs.csv" ] && continue
  n=$(basename "$d"); log "unseen $n"
  $PY src/eval_model.py --model "$m" --splits $UNSEEN --tag unseen > runs/logs/unseen_$n.log 2>&1 || log "FAIL unseen $n"
done
bash scripts/pseudo_probs_queue.sh
log "unseen queue finished"
