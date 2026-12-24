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
| R1 XLM-R base, raw | **0.919** | **0.925** | **0.914** | 0.902 |
| R2 XLM-R base, debiased | 0.900 | 0.903 | 0.871 | **0.919** |
| R3 IMTL (intent+manip), debiased | 0.890 | 0.905 | 0.854 | 0.875 |
| R4a IMTL intent only, debiased | 0.900 | 0.909 | 0.875 | 0.895 |
| R4b IMTL manip only, debiased | 0.912 | 0.917 | 0.892 | 0.917 |
| R5a XLM-R base, debiased + translate-train | 0.904 | 0.914 | 0.870 | 0.904 |
| R5b IMTL manip, debiased + translate-train | 0.903 | 0.908 | 0.890 | 0.901 |

Single seed (42); thresholds tuned on dev and frozen. Full numbers: `results/runs.json`
(rebuild with `python src/collect_results.py`).

### Seed-averaged results (mean ± std over seeds 42/1/2; slk/rus = pseudo-surprise, head+tail)
| config | seeds | ALL | MIPD | MALINT | MultiDis | slk | rus |
|---|---|---|---|---|---|---|---|
| r1-xlmr-base | 3 | 0.920 ± 0.003 | 0.928 ± 0.004 | 0.907 ± 0.012 | 0.903 ± 0.016 | 0.831 ± 0.017 | 0.796 ± 0.012 |
| r2-xlmr-base-deb | 3 | 0.896 ± 0.004 | 0.901 ± 0.002 | 0.868 ± 0.003 | 0.907 ± 0.013 | 0.822 ± 0.016 | 0.769 ± 0.017 |
| r3-imtl-base-deb | 1 | 0.890 | 0.905 | 0.854 | 0.875 | 0.809 | 0.747 |
| r4a-imtl-deb-intent | 1 | 0.900 | 0.909 | 0.875 | 0.895 | 0.802 | 0.787 |
| r4b-imtl-deb-manip | 3 | 0.908 ± 0.006 | 0.914 ± 0.010 | 0.887 ± 0.006 | 0.912 ± 0.004 | 0.822 ± 0.012 | 0.762 ± 0.026 |
| r5a-xlmr-base-deb-tt | 1 | 0.904 | 0.914 | 0.870 | 0.904 | 0.847 | 0.813 |
| r5b-imtl-deb-manip-tt | 3 | 0.906 ± 0.002 | 0.915 ± 0.006 | 0.883 ± 0.008 | 0.898 ± 0.006 | 0.853 ± 0.011 | 0.828 ± 0.009 |
| r6-imtl-large-manip-tt | 3 | 0.916 ± 0.003 | 0.922 ± 0.004 | 0.904 ± 0.008 | 0.907 ± 0.011 | 0.883 ± 0.003 | 0.863 ± 0.006 |
| r7-imtl-large-manip-rawtt | 3 | 0.918 ± 0.003 | 0.926 ± 0.003 | 0.904 ± 0.001 | 0.905 ± 0.010 | 0.884 ± 0.007 | 0.869 ± 0.005 |

R6 = XLM-R large, manipulation head, debiased + translate-train, word embeddings frozen (fits 8 GB).
R7 = the same on raw (not debiased) text + translate-train: current best system.

### Ensembles (`src/ensemble.py`: average member probabilities, threshold tuned on dev)
| ensemble | members | eval ALL | MIPD | MALINT | MultiDis | slk | rus |
|---|---|---|---|---|---|---|---|
| ens-r7-logit | 3 | 0.918 | 0.925 | 0.902 | 0.908 | 0.892 | 0.872 |
| ens-r7-prob | 3 | 0.918 | 0.926 | 0.899 | 0.908 | 0.890 | 0.873 |
| ens-r7r6-logit | 5 | 0.915 | 0.924 | 0.889 | 0.912 | 0.887 | 0.870 |
| ens-r7r6-prob | 5 | 0.914 | 0.923 | 0.892 | 0.908 | 0.891 | 0.871 |

The 3-seed R7 ensemble (`ens-r7-prob`) matches the seed mean in-language and adds ~+0.5 on sk/ru; its
main value is removing seed variance. Adding R6 members does not help. Planned primary submission: ens-r7-prob.

### Pseudo-surprise languages (C3: eval set machine-translated with NLLB-600M, F1 ALL)
| system | Slovak | Russian |
|---|---|---|
| TF-IDF | 0.702 | **0.105** |
| R1 XLM-R raw | **0.813** | 0.786 |
| R2 debiased | 0.809 | 0.774 |
| R3 IMTL | 0.809 | 0.747 |
| R4a IMTL intent | 0.802 | 0.787 |
| R4b IMTL manip | 0.809 | 0.789 |
| R5a debiased + translate-train | **0.847** | 0.813 |
| R5b IMTL manip + translate-train | **0.847** | **0.823** |

Original-language eval is ~0.91, so the surprise-language gap is ~10-13 F1; char n-grams collapse on Cyrillic.
Translate-train (NLLB sk/ru copies of 3,000 train + 600 dev docs, `src/build_translate_train.py`) adds
+3.4 to +4.0 F1 on both languages at < 1 F1 cost on the original languages. Caveat: the same MT system
produced the training copies and the benchmark, so the gain on native Slavic text may be smaller.

### Robustness: second MT system and unseen languages (F1 ALL, mean of 3 seeds)
The same 2,520-document eval set, translated by M2M100-418M (an MT system never used for training) and by NLLB
into three Slavic languages that are **not** in the translate-train data (Czech, Ukrainian, Bulgarian).

| system | sk NLLB | ru NLLB | sk M2M | ru M2M | cs (unseen) | uk (unseen) | bg (unseen) |
|---|---|---|---|---|---|---|---|
| TF-IDF | 0.702 | 0.105 | 0.686 | 0.117 | 0.685 | 0.084 | 0.167 |
| R1 base raw | 0.831 | 0.796 | 0.815 | 0.810 | 0.837 | 0.813 | 0.805 |
| R4b base IMTL manip | 0.822 | 0.762 | 0.811 | 0.797 | 0.817 | 0.780 | 0.790 |
| R5b R4b + translate-train | 0.853 | 0.828 | 0.848 | 0.811 | 0.855 | 0.827 | 0.821 |
| R6 large debiased + TT | 0.883 | 0.863 | **0.890** | 0.869 | 0.883 | 0.870 | 0.871 |
| R7 large raw + TT | 0.884 | 0.869 | 0.877 | 0.867 | 0.885 | 0.875 | 0.875 |
| ens-r7-prob (3 R7 seeds) | 0.890 | 0.873 | 0.881 | 0.875 | 0.891 | **0.884** | 0.878 |
| R8 R7 + translation consistency | 0.886 | 0.869 | 0.884 | 0.878 | 0.889 | 0.879 | 0.880 |
| **ens-r8-prob** (3 R8 seeds) | **0.890** | **0.877** | **0.889** | **0.883** | **0.896** | 0.883 | **0.883** |

R8 (`src/train_tct.py`) = R7 + translation-consistency training: every NLLB copy is batched with its original
document, and two extra losses (symmetric KL between the two predictions, weight 1.0; 1 − cosine between the two
[CLS] vectors, weight 0.5) make the decision invariant to language and MT style. In-language eval: R8 0.921 vs
R7 0.918 (3-seed mean); ens-r8 0.921 vs ens-r7 0.918. About 2h20m per seed on the RTX 4060.

Paired bootstrap (`src/significance.py`, 2,000 resamples, seed-averaged; full table in `results/significance.md`):

| comparison | sk M2M | ru M2M | cs | uk | bg |
|---|---|---|---|---|---|
| translate-train (R5b − R4b) | +3.8 *** | +1.4 (p=0.10) | +3.8 *** | +4.7 *** | +3.1 *** |
| large + TT vs base (R7 − R1) | +6.2 *** | +5.7 *** | +4.8 *** | +6.2 *** | +6.9 *** |
| translation consistency (R8 − R7) | +0.7 (p=0.04) | +1.1 (p=0.001) | +0.3 | +0.4 | +0.5 (p=0.11) |

*** p < 0.001. Takeaways:
- Translate-train transfers to Slavic languages it never saw (+3 to +5 F1), so it is not just matching the
  target language of the training copies.
- On Russian the base model's TT gain shrinks from +6.5 (NLLB) to +1.4 (M2M): part of that gain is adaptation to
  NLLB's translation style. The large model is stable across MT systems (≤ 0.7 F1 drop).
- The R7 ensemble scores 0.873-0.891 on every translated condition: the gap to the original languages (0.918) is
  3-5 F1, compared with 8-12 F1 for the base model.
- R7 (raw) vs R6 (debiased), 3 seeds each: no significant difference on 7 of 8 splits; R6 is better on Slovak M2M
  (+1.3, p=0.001). Raw text is at least as good as debiased text, not clearly better.
- Translation consistency (R8 − R7) helps exactly where the MT-style confound was found: on text from the unseen
  MT system (M2M: ru +1.1, p=0.001; sk +0.7, p=0.04), while on NLLB text, which both models trained on, it changes
  nothing (sk +0.3, ru 0.0). It never hurts: in-language eval +0.3, unseen languages +0.3 to +0.5 (n.s.).

### Translate-train data size (R5b config, fraction of the 3,000+600 translated docs per language, 3 seeds)
| translated data | eval | sk | ru | sk M2M | ru M2M | cs | uk | bg |
|---|---|---|---|---|---|---|---|---|
| 0% (= R4b) | 0.908 | 0.822 | 0.762 | 0.811 | 0.797 | 0.817 | 0.780 | 0.790 |
| 25% | 0.905 | 0.831 | 0.811 | 0.827 | 0.797 | 0.820 | 0.809 | 0.809 |
| 50% | 0.909 | 0.841 | 0.821 | 0.843 | 0.821 | 0.837 | 0.824 | 0.808 |
| 100% (= R5b) | 0.906 | **0.853** | **0.828** | **0.848** | 0.811 | **0.855** | **0.827** | **0.821** |

Slavic F1 rises with the amount of translated data on every split while in-language F1 stays flat; the curve has
not saturated at 100%, so more translated data would likely help further. Built with
`src/build_translate_train.py --frac`, run by `scripts/ablation_queue.sh`.

### Zero-shot LLM baseline (Qwen3.5-4B, int8, thinking off; `src/llm_baseline.py`)
The LLM reads the first 768 tokens and answers Yes/No; score = P(Yes)/(P(Yes)+P(No)). F1 at 0.5 and at a
threshold tuned on 1,000 dev docs (0.27).

| threshold | eval | sk | ru | sk M2M | ru M2M | cs | uk | bg |
|---|---|---|---|---|---|---|---|---|
| 0.5 (zero-shot) | 0.605 | 0.615 | 0.561 | 0.638 | 0.574 | 0.585 | 0.547 | 0.573 |
| dev-tuned | 0.741 | 0.552 | 0.516 | 0.576 | 0.507 | 0.549 | 0.505 | 0.531 |
| *ens-r7-prob, for reference* | *0.918* | *0.890* | *0.873* | *0.881* | *0.875* | *0.891* | *0.884* | *0.878* |

A 4B instruction-tuned LLM is 18-37 F1 below the fine-tuned encoder, and below TF-IDF on the original languages.
On translated text it flags most documents as disinformation (recall 0.88-0.98, precision 0.34-0.53): it seems to
read translationese as a sign of unreliability, so a threshold tuned on original-language dev does not transfer.

### Long-document chunk aggregation (C4, eval F1 ALL; aggregation picked on dev)
| model | head+tail | mean | max | mix (picked for) |
|---|---|---|---|---|
| R1 | **0.919** | 0.887 | 0.884 | 0.912 |
| R2 | 0.900 | 0.881 | 0.871 | **0.902** (R2) |
| R3 | 0.890 | 0.873 | 0.858 | **0.896** (R3) |
| R4a | 0.900 | 0.883 | 0.875 | **0.904** (R4a) |
| R4b | **0.911** | 0.891 | 0.879 | 0.910 |

Whole-article aggregation gives at most +0.6 F1; head+tail truncation already captures most of the signal.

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
