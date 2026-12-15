# Error analysis: ensemble of 3 R7 seeds (XLM-R large, raw + translate-train), held-out eval

Threshold 0.56 (tuned on dev). 126 errors out of 2,520 documents (57 false positives, 69 false negatives).
Only document IDs are listed here; the texts belong to the source datasets.

## Where the errors are
| source | FN | FP | correct |
|---|---|---|---|
| MALINT | 18 | 12 | 470 |
| MIPD | 39 | 33 | 1449 |
| MultiDis | 12 | 12 | 475 |

- **Length**: the longest quartile is easiest (F1 0.949, 3.3% errors); the other quartiles have F1 0.897-0.914.
- **Confidence**: 78 of 126 errors are confident (p < 0.2 or p > 0.8); only 48 fall near the threshold.
  Threshold tuning cannot fix most errors.

## Recall on disinformation by manipulation technique (MIPD test positives, n ≥ 20)
| technique | n | recall |
|---|---|---|
| EMOTIONAL_CONTENT | 92 | 0.967 |
| REFERENCE_ERROR | 119 | 0.950 |
| FALSE_CAUSE | 95 | 0.947 |
| ANECDOTE | 44 | 0.932 |
| EXAGGERATION | 234 | 0.927 |
| STRAWMAN | 37 | 0.919 |
| WHATABOUTISM | 37 | 0.892 |
| CHERRY_PICKING | 149 | 0.879 |
| all positives | | 0.920 |

Techniques with overt surface cues (emotional language, broken references) are caught; techniques that
work through *selection* of true facts (cherry-picking, whataboutism) are missed most.

## Recall by harmonised intent (positives, PL + EN)
| intent | n | recall |
|---|---|---|
| other_intent | 32 | 0.969 |
| undermine_institutions | 224 | 0.951 |
| anti_science | 324 | 0.941 |
| undermine_intl_orgs_alliances | 163 | 0.914 |
| stereotypes_antagonisms | 249 | 0.900 |
| change_political_views | 77 | 0.870 |

## Qualitative: the 18 most confident errors (3 per source × label)
Style/label conflict explains 16 of 18:
- **Confident false positives (9/9)**: credible-labelled articles written in the register of fringe outlets
  (pro-life and anti-climate-policy sites, alternative-news portals, sensational titles).
  IDs: malint_5724, malint_4551, malint_4946, mipd_test_595, mipd_test_590, mipd_test_108,
  multidis_2935, multidis_2871, multidis_6104.
- **Confident misses (7/9)**: disinformation written in neutral wire-service or fact-check style
  (war reporting, policy reports, "we check" framing). IDs: multidis_5614, multidis_5759, malint_5504,
  malint_5264, malint_6497, mipd_test_251, mipd_test_198. Exceptions: multidis_2695 and mipd_test_669
  (mixed register).
- At least one confident false positive (multidis_2871) reads like a disinformation narrative, which
  suggests some label noise in the evaluation data.

**Takeaway for the paper**: even after translate-train and with a large model, the classifier largely
reads *register and outlet style*, consistent with the shortcut probes (C1). Errors are concentrated where
style and label disagree, which is exactly where outlet-independent evidence would be needed.
