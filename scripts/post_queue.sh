#!/usr/bin/env bash
# C4 chunk aggregation + C3 pseudo-surprise MT benchmark for the R1-R4 models.
set -u
cd "$(dirname "$0")/.."
mkdir -p runs/logs
PY="python -X utf8"
log(){ echo "[$(date +%H:%M)] $*"; }
for r in r1-xlmr-base-s42 r2-xlmr-base-deb-s42 r3-imtl-base-deb-s42 r4a-imtl-deb-intent-s42 r4b-imtl-deb-manip-s42; do
  log "chunk $r"; $PY src/chunk_infer.py --model runs/$r/model > runs/logs/chunk_$r.log 2>&1 || log "FAIL chunk $r"
done
if [ ! -f data/pseudo_surprise/rus_Cyrl/eval.jsonl ]; then
  log "translate"; $PY src/translate.py --langs slk_Latn rus_Cyrl > runs/logs/translate.log 2>&1 || log "FAIL translate"
fi
for r in runs/tfidf/model.pkl r1-xlmr-base-s42 r2-xlmr-base-deb-s42 r3-imtl-base-deb-s42 r4a-imtl-deb-intent-s42 r4b-imtl-deb-manip-s42; do
  m=$r; [[ $r != runs/* ]] && m=runs/$r/model
  log "mt-eval $r"; $PY src/eval_model.py --model $m --splits data/pseudo_surprise/slk_Latn/eval.jsonl data/pseudo_surprise/rus_Cyrl/eval.jsonl --tag pseudo > runs/logs/mteval_$(basename $r).log 2>&1 || log "FAIL mt-eval $r"
done
log "post-queue finished"
