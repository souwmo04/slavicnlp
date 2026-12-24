| comparison | split | ΔF1 | 95% CI | p |
|---|---|---|---|---|
| debiasing (R1 vs R2) | eval | +0.024 | [+0.015, +0.033] | 0.000 |
| debiasing (R1 vs R2) | slk (NLLB) | +0.009 | [-0.001, +0.019] | 0.070 |
| debiasing (R1 vs R2) | rus (NLLB) | +0.027 | [+0.014, +0.041] | 0.000 |
| manip head (R4b vs R2) | eval | +0.012 | [+0.006, +0.018] | 0.000 |
| manip head (R4b vs R2) | slk (NLLB) | -0.002 | [-0.009, +0.005] | 0.606 |
| manip head (R4b vs R2) | rus (NLLB) | -0.006 | [-0.016, +0.003] | 0.238 |
| translate-train base (R5b vs R4b) | eval | -0.002 | [-0.009, +0.004] | 0.480 |
| translate-train base (R5b vs R4b) | slk (NLLB) | +0.033 | [+0.020, +0.046] | 0.000 |
| translate-train base (R5b vs R4b) | rus (NLLB) | +0.065 | [+0.047, +0.084] | 0.000 |
| translate-train base (R5b vs R4b) | slk (M2M) | +0.038 | [+0.025, +0.051] | 0.000 |
| translate-train base (R5b vs R4b) | rus (M2M) | +0.014 | [-0.004, +0.031] | 0.104 |
| translate-train base (R5b vs R4b) | ces (unseen) | +0.038 | [+0.024, +0.052] | 0.000 |
| translate-train base (R5b vs R4b) | ukr (unseen) | +0.047 | [+0.030, +0.064] | 0.000 |
| translate-train base (R5b vs R4b) | bul (unseen) | +0.031 | [+0.017, +0.045] | 0.000 |
| large+TT vs base (R7 vs R1) | eval | -0.002 | [-0.011, +0.008] | 0.716 |
| large+TT vs base (R7 vs R1) | slk (NLLB) | +0.053 | [+0.038, +0.068] | 0.000 |
| large+TT vs base (R7 vs R1) | rus (NLLB) | +0.073 | [+0.055, +0.091] | 0.000 |
| large+TT vs base (R7 vs R1) | slk (M2M) | +0.062 | [+0.048, +0.077] | 0.000 |
| large+TT vs base (R7 vs R1) | rus (M2M) | +0.057 | [+0.041, +0.074] | 0.000 |
| large+TT vs base (R7 vs R1) | ces (unseen) | +0.048 | [+0.034, +0.062] | 0.000 |
| large+TT vs base (R7 vs R1) | ukr (unseen) | +0.062 | [+0.046, +0.079] | 0.000 |
| large+TT vs base (R7 vs R1) | bul (unseen) | +0.069 | [+0.053, +0.087] | 0.000 |
| raw vs debiased, large (R7 vs R6) | eval | +0.002 | [-0.007, +0.010] | 0.697 |
| raw vs debiased, large (R7 vs R6) | slk (NLLB) | +0.001 | [-0.007, +0.010] | 0.775 |
| raw vs debiased, large (R7 vs R6) | rus (NLLB) | +0.006 | [-0.002, +0.015] | 0.122 |
| raw vs debiased, large (R7 vs R6) | slk (M2M) | -0.013 | [-0.021, -0.006] | 0.001 |
| raw vs debiased, large (R7 vs R6) | rus (M2M) | -0.002 | [-0.009, +0.005] | 0.570 |
| raw vs debiased, large (R7 vs R6) | ces (unseen) | +0.002 | [-0.006, +0.010] | 0.606 |
| raw vs debiased, large (R7 vs R6) | ukr (unseen) | +0.005 | [-0.002, +0.013] | 0.148 |
| raw vs debiased, large (R7 vs R6) | bul (unseen) | +0.004 | [-0.004, +0.012] | 0.389 |
| translation consistency (R8 vs R7) | eval | +0.003 | [-0.003, +0.009] | 0.337 |
| translation consistency (R8 vs R7) | slk (NLLB) | +0.003 | [-0.004, +0.009] | 0.429 |
| translation consistency (R8 vs R7) | rus (NLLB) | -0.000 | [-0.007, +0.006] | 0.916 |
| translation consistency (R8 vs R7) | slk (M2M) | +0.007 | [+0.000, +0.014] | 0.037 |
| translation consistency (R8 vs R7) | rus (M2M) | +0.011 | [+0.004, +0.017] | 0.001 |
| translation consistency (R8 vs R7) | ces (unseen) | +0.004 | [-0.003, +0.010] | 0.284 |
| translation consistency (R8 vs R7) | ukr (unseen) | +0.004 | [-0.003, +0.011] | 0.258 |
| translation consistency (R8 vs R7) | bul (unseen) | +0.005 | [-0.001, +0.012] | 0.112 |
