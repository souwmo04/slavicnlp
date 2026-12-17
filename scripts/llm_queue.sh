#!/usr/bin/env bash
# Zero-shot LLM baseline (Qwen3.5-4B, int8) on eval + all translated splits. ~2 h on an RTX 4060.
# Usage: bash scripts/llm_queue.sh [model_path]
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY="python -X utf8"
M="${1:-D:/langcode model/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}"
log(){ echo "[$(date +%H:%M)] $*"; }
SPLITS="data/processed/eval.jsonl data/pseudo_surprise/slk_Latn/eval.jsonl data/pseudo_surprise/rus_Cyrl/eval.jsonl data/pseudo_surprise_m2m/slk_Latn/eval.jsonl data/pseudo_surprise_m2m/rus_Cyrl/eval.jsonl data/pseudo_surprise/ces_Latn/eval.jsonl data/pseudo_surprise/ukr_Cyrl/eval.jsonl data/pseudo_surprise/bul_Cyrl/eval.jsonl"
log "llm smoke test"
$PY src/llm_baseline.py --model "$M" --load_8bit --out runs/llm-smoke --limit 8 --splits data/processed/eval.jsonl > runs/logs/llm_smoke.log 2>&1 || { log "FAIL llm smoke"; exit 1; }
log "llm full"
$PY src/llm_baseline.py --model "$M" --load_8bit --out runs/llm-qwen3.5-4b --splits $SPLITS > runs/logs/llm-qwen3.5-4b.log 2>&1 || log "FAIL llm full"
log "llm queue finished"
