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
python src/predict.py --model runs/xlmr-base/model --input <test dir or file> --out submissions/xlmr-base
```
The decision threshold is tuned on dev and saved with the model; `--threshold` overrides it.

## Results so far (held-out eval, F1 positive class)
| system | ALL | MIPD (pl) | MALINT (en) | MultiDis (en) |
|---|---|---|---|---|
| TF-IDF char 2-5 + LogReg | 0.894 | 0.891 | 0.912 | 0.887 |
| XLM-R base | not run yet (GPU busy) | | | |

**Caveat:** TF-IDF is suspiciously strong. MIPD texts include outlet names / site boilerplate
(e.g. "- Strona Życia", "Gazeta.pl"), so char n-grams may be learning *source* rather than *content*.
That shortcut will not transfer to the surprise language. Check this (strip titles/boilerplate, or
evaluate on unseen outlets) and report it in the paper.

## Next steps (ideas for 5 runs + paper)
1. XLM-R base, then large (`--bs 2 --grad_accum 16 --lr 1e-5`) when the GPU is free.
2. Robustness to the surprise Slavic language: machine-translate train into Slovak/Russian/Czech;
   compare zero-shot cross-lingual vs translate-train.
3. LLM run: zero/few-shot or PCoT/MALINT-style persuasion- and intent-aware prompting.
4. Ensemble (average `prob` from runs/*/eval_probs.csv), re-tune threshold on dev.
5. Paper: ablations (data sources, truncation, EN oversampling), per-language results, error analysis,
   shortcut analysis from the caveat above.
