#!/usr/bin/env bash
# Score the official test set with every submission member; writes preds/<run>/probs.csv.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY="python -X utf8"; IN=data/test/test_all.jsonl
log(){ echo "[$(date +%H:%M)] $*"; }
for r in r7-imtl-large-manip-rawtt-s{42,1,2} r6-imtl-large-manip-tt-s{42,1,2} r1-xlmr-base-s42; do
  [ -f "preds/$r/probs.csv" ] && { log "skip $r"; continue; }
  log "predict $r"; $PY src/predict.py --model runs/$r/model --input $IN --out preds/$r > runs/logs/test_$r.log 2>&1 || log "FAIL $r"
done
[ -f preds/tfidf/probs.csv ] || $PY src/predict.py --model runs/tfidf/model.pkl --input $IN --out preds/tfidf > runs/logs/test_tfidf.log 2>&1 || log "FAIL tfidf"
log "test queue finished"
