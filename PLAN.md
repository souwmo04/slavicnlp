# Research plan: Slavic NLP 2027 Disinformation Detection

**Working title:** *Who said it vs. why it was said: Shortcut-Debiased, Intent-Guided Multi-Task Learning
for Cross-Lingual Disinformation Detection*

## Claimed contributions (novelty)
1. **Outlet-shortcut analysis (Novelty 1, `src/shortcuts.py`).** Training data carries signals of *where* an
   article was scraped from, such as outlet names in titles, repeated site footers and scraper-specific encoding errors. These
   correlate strongly with the label. Probe classifiers trained on *only* these signals measure
   how much of a system's score comes from recognising sources. A simple, language-agnostic debiaser (title-suffix
   stripping, train-only boilerplate lexicon, mojibake repair) removes them.
2. **Harmonised cross-lingual intent taxonomy + multi-task learning (Novelty 2, `src/train_multitask.py`).**
   MIPD (pl) and MALINT (en) annotate the creator's *intention* with different schemes. We map both onto 6
   shared intents and train one encoder with a disinformation head, an intent head (both languages) and a
   manipulation-technique head (pl only, masked loss). This is the fine-tuned-encoder counterpart of
   PCoT/MALINT-style knowledge infusion. It is cheap, runs on an 8 GB GPU, and targets *why* rather than *who*.
3. **Intent-consistency fusion** at inference: combine p(disinfo) with the strongest intent probability,
   with the mixing weight tuned on dev.
4. **Surprise-language robustness (Novelty 3, todo):** translate-train into Slavic languages (sk/ru/cs/uk/bg),
   and evaluate zero-shot vs translate-train on held-out languages via a translate-test proxy.

## Status
| step | status |
|---|---|
| Baseline pipeline (data, TF-IDF, XLM-R, submission writer) | done |
| Shortcut probes + debiaser | done (see results/shortcut_probes.json) |
| Multi-task model + fusion + predict support | code done, CPU smoke-tested; GPU runs pending |
| Translate-train for surprise language | todo |
| LLM run (zero/few-shot intent-aware prompting) | todo, optional |

## GPU run queue (RTX 4060 8 GB; run one at a time, ~1-2 h each for base models)
```powershell
# R1  single-task XLM-R baseline (raw text)
python src/train_transformer.py --out runs/xlmr-base
# R2  single-task on debiased text            -> isolates Novelty 1
python src/train_transformer.py --data data/processed_debiased --out runs/xlmr-base-deb
# R3  multi-task, debiased (main system)      -> Novelty 1+2
python src/train_multitask.py --data data/processed_debiased --out runs/imtl-base-deb
# R4  ablations of R3: intent only / manip only
python src/train_multitask.py --data data/processed_debiased --lambda_manip 0 --out runs/imtl-deb-intentonly
python src/train_multitask.py --data data/processed_debiased --lambda_intent 0 --out runs/imtl-deb-maniponly
# R5  best config with xlm-roberta-large (if time; ~3x slower)
python src/train_multitask.py --model xlm-roberta-large --bs 2 --grad_accum 16 --lr 1e-5 --data data/processed_debiased --out runs/imtl-large-deb
```
Run each final config with 3 seeds (`--seed 1/2/3`) and report mean ± std. Reviewers value this.

## Timeline
| dates | work |
|---|---|
| 14-17 Dec | R1-R3 on GPU; **register by 18 Dec** |
| 17-20 Dec | R4 ablations, translate-train data (NLLB-600M/M2M) for sk/ru/cs |
| 21 Dec | test data released: check format, run `predict.py`, inspect languages |
| 22 Dec-5 Jan | R5 large model, ensembles, seeds; pick 5 runs per language |
| by 7 Jan | submit system responses (≤5 per language) |
| 7-13 Jan | write the 4-page paper (results arrive 10 Jan) |

## Five submission runs per language (proposal)
1. IMTL-large debiased (main)  2. IMTL-large debiased + fusion  3. IMTL-base debiased
4. single-task XLM-R debiased  5. ensemble of 1+3+4 (prob averaging)

## Paper outline (4 pages, ACL short)
1. Intro: the task, the shortcut problem, contributions
2. Data and shortcut analysis: probe table (title-suffix-only / boilerplate-only F1), debiaser
3. Method: harmonised intent taxonomy table, multi-task model, fusion
4. Experiments: dev/eval/official results, ablations (debias on/off, intent/manip heads), per-language
5. Analysis: per-intent errors, surprise-language behaviour; limitations
Cite MIPD, PCoT and MALINT (required).
