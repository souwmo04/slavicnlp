#!/usr/bin/env bash
# Robustness of the pseudo-surprise benchmark (C3):
#  (a) unseen Slavic languages: NLLB eval -> Czech, Ukrainian, Bulgarian (no translate-train copies exist)
#  (b) second MT system: M2M100-418M eval -> Slovak, Russian (training copies came from NLLB)
# then score base/large models on both. Usage: bash scripts/robust_queue.sh
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY="python -X utf8"
mkdir -p runs/logs
log(){ echo "[$(date +%H:%M)] $*"; }

[ -f data/pseudo_surprise/bul_Cyrl/eval.jsonl ] || { log "NLLB cs/uk/bg"; $PY src/translate.py --langs ces_Latn ukr_Cyrl bul_Cyrl > runs/logs/mt_unseen.log 2>&1 || log "FAIL NLLB unseen"; }
[ -f data/pseudo_surprise_m2m/rus_Cyrl/eval.jsonl ] || { log "M2M sk/ru"; $PY src/translate.py --mt_model facebook/m2m100_418M --mt_revision refs/pr/27 --out data/pseudo_surprise_m2m --langs slk_Latn rus_Cyrl > runs/logs/mt_m2m.log 2>&1 || log "FAIL M2M"; }

UNSEEN="data/pseudo_surprise/ces_Latn/eval.jsonl data/pseudo_surprise/ukr_Cyrl/eval.jsonl data/pseudo_surprise/bul_Cyrl/eval.jsonl"
M2M="data/pseudo_surprise_m2m/slk_Latn/eval.jsonl data/pseudo_surprise_m2m/rus_Cyrl/eval.jsonl"
score(){
  local m="$1" n; n=$(basename "$(dirname "$m")"); [ "$n" = runs ] && n=tfidf
  log "score $n"
  $PY src/eval_model.py --model "$m" --splits $UNSEEN --tag unseen > runs/logs/unseen_$n.log 2>&1 || log "FAIL unseen $n"
  $PY src/eval_model.py --model "$m" --splits $M2M --tag m2m > runs/logs/m2m_$n.log 2>&1 || log "FAIL m2m $n"
}
score runs/tfidf/model.pkl
for S in 42 1 2; do
  for r in r1-xlmr-base r4b-imtl-deb-manip r5b-imtl-deb-manip-tt r7-imtl-large-manip-rawtt; do
    score runs/$r-s$S/model
  done
done
log "robust queue finished"
