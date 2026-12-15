"""Ensemble several trained runs by averaging their per-document scores.

Each run directory holds dev_probs.csv and eval_probs.csv (written by the trainers) and, after
src/eval_model.py --tag pseudo, pseudo_<lang>_probs.csv for the machine-translated eval sets.
Scores are averaged over the documents all members share; the decision threshold is tuned on the
averaged dev scores (positive-class F1) and frozen for every other split.

Usage:
  python src/ensemble.py --runs runs/r7-imtl-large-manip-rawtt-s42 runs/r7-imtl-large-manip-rawtt-s1 \
      --name ens-r7 [--mode logit]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import best_threshold, report, save_json


def load(run: Path, name: str):
    f = run / name
    return pd.read_csv(f) if f.exists() else None


def combine(frames, mode):
    base = frames[0][["id", "source", "label"]]
    probs = []
    for fr in frames:
        p = fr.set_index("id").loc[base.id, "prob"].to_numpy()
        probs.append(np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)) if mode == "logit" else p)
    s = np.mean(probs, axis=0)
    if mode == "logit":
        s = 1 / (1 + np.exp(-s))
    return base.reset_index(drop=True), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["prob", "logit"], default="prob")
    ap.add_argument("--splits", nargs="+", default=["eval_probs.csv", "pseudo_slk_Latn_probs.csv",
                                                    "pseudo_rus_Cyrl_probs.csv"])
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs]

    def members(name):
        frames = [load(r, name) for r in runs]
        if any(f is None for f in frames):
            missing = [str(r) for r, f in zip(runs, frames) if f is None]
            print(f"skip {name}: missing in {missing}")
            return None
        ids = set.intersection(*(set(f.id) for f in frames))
        return [f[f.id.isin(ids)] for f in frames]

    dev = members("dev_probs.csv")
    assert dev is not None, "every run needs dev_probs.csv"
    dv, s_dev = combine(dev, a.mode)
    t, f = best_threshold(dv.label.to_numpy(), s_dev)
    out = {"runs": a.runs, "mode": a.mode, "threshold": t, "dev": report(dv, s_dev, t, "dev")}
    for name in a.splits:
        fr = members(name)
        if fr is None:
            continue
        df, s = combine(fr, a.mode)
        out[name.replace("_probs.csv", "")] = report(df, s, t, name)
    dst = Path("runs") / a.name
    dst.mkdir(parents=True, exist_ok=True)
    save_json(out, dst / "ensemble_results.json")
    print(f"\nsaved {dst / 'ensemble_results.json'}")


if __name__ == "__main__":
    main()
