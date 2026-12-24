# Research plan: Slavic NLP 2027 Disinformation Detection

**Working title:** *Who Said It vs. Why It Was Said: Source-Blind, Intent-Guided Learning for
Cross-Lingual Disinformation Detection*

**One-sentence pitch:** disinformation detectors partly learn to recognise *outlets*; we measure this,
remove it, and replace it with supervision about the *intent* behind a text, using a shared intent
taxonomy that links the Polish and English annotation schemes. This is evaluated on simulated
surprise languages, because the official test set contains one.

## Goals
1. **A strong paper:** a clear story, 3 contributions, ablations, honest analysis. Acceptance depends on these, not on rank.
2. **Good accuracy:** a competitive official F1 through a large encoder, long-document aggregation, seeds and an ensemble.
3. **Our own pipeline and novelty:** every component is in this repo and reproducible from `scripts/`.

## Contributions (what the paper claims)
| # | contribution | code | status |
|---|---|---|---|
| C1 | **Source-shortcut audit**: probe classifiers on outlet-only views (title suffix, boilerplate, head/tail) plus a source-blind debiaser | `src/shortcuts.py` | done |
| C2 | **Harmonised cross-lingual intent taxonomy + multi-task learning (IMTL)**: disinformation, intent (pl+en) and manipulation (pl) heads; intent-consistency fusion | `src/train_multitask.py` | R3/R4 done: manip head helps (+1.2 over R2), intent head does not yet |
| C3 | **Pseudo-surprise-language benchmark**: machine-translate the held-out eval set into Slovak, Russian and other Slavic languages; measure zero-shot transfer of every system (this also removes byte-level outlet artefacts, so it doubles as a shortcut test) | `src/translate.py` | done: sk 0.81, ru 0.79 vs ~0.91 original; TF-IDF collapses on ru (0.10) |
| C4 | **Long-document chunk aggregation**: articles average ~1.5k tokens, while models see 512; run on all windows and aggregate (mean/max), tuned on dev | `src/chunk_infer.py` | done: small gain (≤ +0.6), minor result |

## Findings after R1-R4 (15 Dec, single seed)
- Debiasing costs ~2 F1 in-domain but gains ~2 on unseen-domain MultiDis: evidence the removed cues are outlet shortcuts.
- Manipulation auxiliary head is the best C2 variant (0.912); the intent head hurts English. Next: lower λ_intent and check seeds before claiming.
- Translate-train (R5a/R5b) closes about a third of that gap: +3.4-4.0 F1 on sk/ru, < 1 F1 change in-language. R6 (large) uses it.
- The biggest open gap is cross-lingual: ~10-13 F1 lost on sk/ru. Translate-train (step 5) is now the top accuracy priority, since the test set has a surprise Slavic language.

## Findings after 3 seeds (16 Dec)
- **Debiasing (R1→R2)**: -2.4 F1 in-domain, MultiDis +0.4 (within noise), sk -0.9 / ru -2.7. It does not buy
  robustness; reframe C1 as *measurement*: ~2.4 F1 of in-domain score rides on outlet cues (probes + R1-R2 gap).
- **Manipulation head (R2→R4b)**: +1.2 F1 ALL, +1.9 MALINT, larger than the seed std. Keep as C2.
- **Translate-train (R4b→R5b)**: +3.1 sk, +6.6 ru, -0.2 in-language. Strongest result; std ≤ 0.011.
- **Large (R6, 1 seed)**: 0.913 / sk 0.883 / ru 0.864. Best Slavic system.
- **R7 (large, raw + translate-train)**: 0.919 / sk 0.892 / ru 0.874: best system. R6 over 2 seeds: 0.916 ± 0.004,
  sk 0.881 ± 0.002, ru 0.866 ± 0.003, so R7's gain over R6 is above seed noise on sk/ru.
- **R7, 3 seeds**: 0.918 ± 0.003, sk 0.884 ± 0.007, ru 0.869 ± 0.005. R7 vs R6 on sk/ru is +0.3 (within noise);
  in-language +0.2. Claim: raw text is *at least as good* as debiased, not clearly better.
- **Ensemble** of the 3 R7 seeds: 0.918 / sk 0.890 / ru 0.873; adding R6 does not help.
- **Robustness (16 Dec night)**: second MT system (M2M100) and unseen languages (cs/uk/bg, NLLB).
  TT (R5b−R4b) on unseen langs: cs +3.8, uk +4.7, bg +3.1 (all p<0.001); M2M sk +3.8 ***, ru +1.4 (p=0.10),
  so part of the NLLB-ru gain is MT-style adaptation. R7−R1: +4.8 to +6.9 on every condition (p<0.001).
  ens-r7-prob: sk/ru M2M 0.881/0.875, cs/uk/bg 0.891/0.884/0.878. This is the paper's robustness section.
- **17-18 Dec**: (a) TT data-size curve 0/25/50/100% x 3 seeds: monotonic Slavic gains, flat in-language, not
  saturated. (b) R6 seed 2: R7 vs R6 not significant on 7/8 splits (R6 +1.3 on sk M2M). (c) Qwen3.5-4B zero-shot:
  eval 0.741 (tuned) / 0.605 (@0.5), translated 0.51-0.64; over-flags translated text. All in README.
- Training is finished. Submission runs per language: ens-r7-prob, R7-s42, R6 ensemble, R1-base, TF-IDF.
- (done) R7 seeds 1-2, then a probability-averaged ensemble (R7 seeds + R6 seeds) with dev-tuned threshold.
- Done: R7 = large on *raw* text + translate-train (debiasing costs accuracy); R6/R7 extra seeds; ensemble.

## Accuracy roadmap (ordered by expected gain per GPU hour)
1. Chunk aggregation at inference (no retraining needed): +? F1 on long articles.
2. `xlm-roberta-large` + IMTL (gradient checkpointing, bs 2 × accum 16; ~3× slower than base).
3. Three seeds of the best config; average probabilities (seed ensemble).
4. Cross-model ensemble (IMTL-large + single-task large + TF-IDF), threshold re-tuned on dev.
5. Optional: translate-train (add MT copies of a training subset in sk/ru) if C3 shows a big cross-lingual drop.
6. Optional: a QLoRA LLM classifier (Qwen 4B class) as one of the 5 runs, if time allows.

## Experiment matrix (each row = one GPU run; base ≈ 25 min, large ≈ 75 min)
| run | model | data | heads | purpose |
|---|---|---|---|---|
| R1 | XLM-R base | raw | dis | baseline |
| R2 | XLM-R base | debiased | dis | effect of C1 |
| R3 | XLM-R base | debiased | dis+intent+manip | effect of C2 (main base system) |
| R4a/b | XLM-R base | debiased | dis+intent / dis+manip | ablations of C2 |
| R5 | XLM-R large | debiased | best of R3/R4 | accuracy |
| R6 | R5 config, seeds 1-3 | | | mean ± std; seed ensemble |
| R7 | R1-R6 on pseudo-surprise sk/ru | | | C3 table |

## Timeline
| dates | work |
|---|---|
| 14-15 Dec | R1-R4, chunk aggregation, MT benchmark (done) |
| 16-18 Dec | R5 large, C3 table, decide translate-train |
| 19-20 Dec | R6 seeds + ensemble; freeze the 5 submission configs |
| 21 Dec | test data: check format and languages, run `predict.py` |
| 22 Dec-5 Jan | final predictions; start writing paper sections 1-3 |
| **7 Jan** | submit predictions (≤5 runs per language) |
| 10 Jan | official scores, then fill in the results and analysis |
| **13 Jan** | paper submission |

## Five submission runs per language (final, 24 Dec; built by src/make_submission.py + package_submission.py)
1. ens-r8: R8 (R7 + translation-consistency training) 3-seed ensemble, t=0.39 (primary)
2. ens-r7: R7 3-seed ensemble, t=0.56 (run 1 − run 2 = the consistency loss on the test set)
3. ens-r8r7: all 6 R7/R8 large models, t=0.36
4. ens-r6: R6 (debiased + TT) 3-seed ensemble, t=0.47 (run 2 − run 4 = debiasing on the test set)
5. r1-base: XLM-R base raw, no TT, t=0.06 (run 2 − run 5 = large + TT on the test set)
Runs 2, 4 and 5 are chosen so the official results double as ablations in the paper.
Test flag rates (ens-r8): EN 0.50, PL 0.56, SK 0.44, RU 0.20 (RU is low for every system).

## Paper outline (4 pages, ACL short)
1. **Introduction**: the task; the "who vs. why" problem; contributions C1-C4.
2. **Shortcut audit (C1)**: probe table; debiaser; what it removes.
3. **Method (C2, C4)**: taxonomy mapping table (MIPD ↔ MALINT ↔ shared), architecture, loss, fusion, chunking.
4. **Experiments**: data splits; dev/eval/official results; ablations (R1-R4); pseudo-surprise table (C3).
5. **Analysis**: per-intent errors, per-language results, where debiasing helps or hurts; limitations.
Must cite MIPD, PCoT and MALINT. Release the code: github.com/souwmo04/slavicnlp.
