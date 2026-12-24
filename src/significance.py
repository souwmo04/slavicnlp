"""Paired bootstrap significance tests between two configurations, averaged over seeds.

For configs A and B (each a set of seed runs), every run's binary predictions use its own frozen
dev threshold (results.json). One bootstrap sample resamples documents with replacement; the statistic
is mean_seed F1(A) - mean_seed F1(B) on that sample. The two-sided p-value is
2 * min(P(diff <= 0), P(diff >= 0)) over B samples (Koehn 2004 style, extended to seed sets).

Usage:
  python src/significance.py            # runs the comparisons in COMPARISONS, writes results/significance.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SEEDS = [42, 1, 2]

# (name, config A, config B, files to test, subsets)
COMPARISONS = [
    ("debiasing (R1 vs R2)", "r1-xlmr-base", "r2-xlmr-base-deb"),
    ("manip head (R4b vs R2)", "r4b-imtl-deb-manip", "r2-xlmr-base-deb"),
    ("translate-train base (R5b vs R4b)", "r5b-imtl-deb-manip-tt", "r4b-imtl-deb-manip"),
    ("large+TT vs base (R7 vs R1)", "r7-imtl-large-manip-rawtt", "r1-xlmr-base"),
    ("raw vs debiased, large (R7 vs R6)", "r7-imtl-large-manip-rawtt", "r6-imtl-large-manip-tt"),
    ("translation consistency (R8 vs R7)", "r8-tct-large-rawtt", "r7-imtl-large-manip-rawtt"),
]
SPLITS = {
    "eval": "eval_probs.csv",
    "slk (NLLB)": "pseudo_slk_Latn_probs.csv",
    "rus (NLLB)": "pseudo_rus_Cyrl_probs.csv",
    "slk (M2M)": "m2m_slk_Latn_probs.csv",
    "rus (M2M)": "m2m_rus_Cyrl_probs.csv",
    "ces (unseen)": "unseen_ces_Latn_probs.csv",
    "ukr (unseen)": "unseen_ukr_Cyrl_probs.csv",
    "bul (unseen)": "unseen_bul_Cyrl_probs.csv",
}


def f1_matrix(y, P, idx):
    """F1 of the positive class for each row of predictions P (runs x docs) on resample idx (B x n)."""
    yb = y[idx]                                  # B x n
    out = []
    for p in P:
        pb = p[idx]
        tp = (pb & yb).sum(1)
        fp = (pb & ~yb).sum(1)
        fn = (~pb & yb).sum(1)
        out.append(2 * tp / np.maximum(2 * tp + fp + fn, 1))
    return np.mean(out, axis=0)                  # mean over seeds, shape B


def load_preds(cfg, fname):
    preds, ids, y = [], None, None
    for s in SEEDS:
        run = RUNS / f"{cfg}-s{s}"
        f = run / fname
        if not f.exists():
            continue
        thr = json.loads((run / "results.json").read_text(encoding="utf-8"))["threshold"]
        df = pd.read_csv(f).sort_values("id").reset_index(drop=True)
        if ids is None:
            ids, y = df.id.to_numpy(), df.label.to_numpy().astype(bool)
        assert (df.id.to_numpy() == ids).all(), f"id mismatch in {f}"
        preds.append(df.prob.to_numpy() >= thr)
    return ids, y, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    res = []
    for name, A, Bc in COMPARISONS:
        for split, fname in SPLITS.items():
            ida, y, pa = load_preds(A, fname)
            idb, yb, pb = load_preds(Bc, fname)
            if not pa or not pb:
                continue
            assert (ida == idb).all()
            n = len(y)
            idx = rng.integers(0, n, size=(a.B, n))
            full = np.arange(n)[None, :]
            obs = float(f1_matrix(y, pa, full)[0] - f1_matrix(y, pb, full)[0])
            d = f1_matrix(y, pa, idx) - f1_matrix(y, pb, idx)
            p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
            lo, hi = np.percentile(d, [2.5, 97.5])
            row = {"comparison": name, "split": split, "seeds_A": len(pa), "seeds_B": len(pb),
                   "delta_F1": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)], "p": round(p, 4)}
            res.append(row)
            print(f"{name:36s} {split:13s} Δ={obs:+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.3f}"
                  f"  (seeds {len(pa)}/{len(pb)})")
    out = ROOT / "results" / "significance.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    lines = ["| comparison | split | ΔF1 | 95% CI | p |", "|---|---|---|---|---|"]
    lines += [f"| {r['comparison']} | {r['split']} | {r['delta_F1']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
              f" | {r['p']:.3f} |" for r in res]
    (ROOT / "results" / "significance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
