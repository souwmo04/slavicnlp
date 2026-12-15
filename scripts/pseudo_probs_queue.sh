#!/usr/bin/env bash
# Re-score base runs on the NLLB sk/ru sets so per-document probabilities exist for significance tests.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
for S in 42 1 2; do for r in r1-xlmr-base r2-xlmr-base-deb r4b-imtl-deb-manip r5b-imtl-deb-manip-tt; do
  n=$r-s$S; [ -f runs/$n/pseudo_rus_Cyrl_probs.csv ] && continue
  echo "[$(date +%H:%M)] pseudo $n"
  python -X utf8 src/eval_model.py --model runs/$n/model --splits data/pseudo_surprise/slk_Latn/eval.jsonl data/pseudo_surprise/rus_Cyrl/eval.jsonl --tag pseudo > runs/logs/mteval_$n.log 2>&1 || echo FAIL $n
done; done
echo "[$(date +%H:%M)] pseudo probs finished"
