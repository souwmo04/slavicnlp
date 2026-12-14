# Slavic NLP 2027: Disinformation Detection shared task

Binary classification (1 = disinformation, 0 = credible). Official metric: **F1 of the disinformation class**.
Task page: https://slavicnlp.github.io/disinformation-detection.html

## Deadlines
| | |
|---|---|
| Registration ([form](https://forms.gle/5N1dbYKXC29Ukxqe7)) | **18 Dec 2026** |
| Test data | 21 Dec 2026 |
| System responses (max 5 per language) | 7 Jan 2027 |
| Results | 10 Jan 2027 |
| Paper (4-page ACL short) | 13 Jan 2027 |

## Layout
```
data/raw/          official repos (MIPD, PCoT/MultiDis, MALINT), cloned from github.com/ArkadiusDS
data/processed/    unified train/dev/eval jsonl (made by prepare_data.py)
src/prepare_data.py     build splits + de-duplicate
src/tfidf_baseline.py   char n-gram TF-IDF + LogReg (CPU, ~minutes)
src/train_transformer.py  fine-tune XLM-R / any HF encoder (head+tail truncation, class weights, EN oversampling)
src/shortcuts.py        Novelty 1: shortcut probes + source-blind debiaser (writes data/processed_debiased)
src/train_multitask.py  Novelty 2: intent/manipulation-aware multi-task model + intent-consistency fusion
src/predict.py          test data -> one submission TSV per language
src/common.py           metric, threshold tuning, per-source report
runs/<name>/            models, results.json, dev/eval probabilities (for ensembling)
```

## Splits
| split | contents | n (disinfo) |
|---|---|---|
| train | MIPD train (pl) + MALINT train (en) | 11,475 (3,773) |
| dev | MIPD validation + MALINT valid | 3,415 (1,131) |
| eval | MIPD test + MALINT test + MultiDis test | 2,520 (771) |

MultiDis publishes text only for its test split, so it is used as held-out English data. English is ~7% of
training data, so `--en_upsample` (default 3) repeats it.

## Commands
```powershell
pip install -r requirements.txt
python scripts/download_data.py
python src/prepare_data.py
python src/tfidf_baseline.py
python src/train_transformer.py --model xlm-roberta-base --out runs/xlmr-base
python src/shortcuts.py --write_debiased
python src/train_multitask.py --data data/processed_debiased --out runs/imtl-base-deb
python src/predict.py --model runs/imtl-base-deb/model --input <test dir or file> --out submissions/imtl-base-deb
```
The decision threshold is tuned on dev and saved with the model; `--threshold` overrides it.

## Results so far (held-out eval, F1 positive class)
| system | ALL | MIPD (pl) | MALINT (en) | MultiDis (en) |
|---|---|---|---|---|
| TF-IDF char 2-5 + LogReg | 0.894 | 0.891 | 0.912 | 0.887 |
| XLM-R base | not run yet (GPU busy) | | | |

### Shortcut probes (`src/shortcuts.py`, TF-IDF trained on one *view* of each document)
Trivial "everything is disinformation" baseline: F1 ≈ 0.47.

| view | dev F1 | eval F1 | MIPD | MALINT | MultiDis |
|---|---|---|---|---|---|
| full text (raw) | 0.897 | 0.894 | 0.891 | 0.912 | 0.886 |
| **debiased text** | 0.892 | 0.875 | 0.887 | 0.872 | 0.840 |
| title suffix only | 0.506 | 0.475 | 0.498 | 0.467 | 0.413 |
| boilerplate sentences only | 0.624 | 0.564 | 0.631 | 0.507 | 0.441 |
| first 200 chars | 0.819 | 0.761 | 0.812 | 0.752 | 0.631 |
| last 200 chars | 0.809 | 0.797 | 0.821 | 0.737 | 0.785 |

1,420 boilerplate sentences (each in ≥8 training docs) appear in ~40% of documents; 14–17% of titles carry an
outlet suffix (some outlets are ~100% one class). Boilerplate alone is well above the trivial baseline, so
there is source leakage, but most of the signal survives debiasing. Debiasing hurts the English sets most,
which suggests the English models also rely partly on source cues.

See [PLAN.md](PLAN.md) for the research plan, GPU run queue and timeline.

## Earlier ideas (superseded by PLAN.md)
1. XLM-R base, then large (`--bs 2 --grad_accum 16 --lr 1e-5`) when the GPU is free.
2. Robustness to the surprise Slavic language: machine-translate train into Slovak/Russian/Czech;
   compare zero-shot cross-lingual vs translate-train.
3. LLM run: zero/few-shot or PCoT/MALINT-style persuasion- and intent-aware prompting.
4. Ensemble (average `prob` from runs/*/eval_probs.csv), re-tune threshold on dev.
5. Paper: ablations (data sources, truncation, EN oversampling), per-language results, error analysis,
   shortcut analysis from the caveat above.
