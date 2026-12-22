"""Turn test-set probabilities (preds/<run>/probs.csv from src/predict.py) into submission TSVs.

A submission is one model or a probability-averaged ensemble with the threshold that src/ensemble.py
tuned on dev (runs/<ens>/ensemble_results.json). Writes submissions/<name>/<LANG>.tsv with header
documentID<TAB>disinformation_flag, one file per language (first two letters of documentID).

Usage:
  python src/make_submission.py --name run1_ens-r7 --members preds/r7-...-s42 preds/r7-...-s1 \
      --threshold_from runs/ens-r7-prob/ensemble_results.json
  python src/make_submission.py --name run2_r7-s42 --members preds/r7-...-s42   # model's own threshold
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--members", nargs="+", required=True, help="preds/<run> dirs with probs.csv")
    ap.add_argument("--threshold_from", default=None, help="ensemble_results.json with the dev threshold")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--out", default="submissions")
    a = ap.parse_args()

    frames = [pd.read_csv(Path(m) / "probs.csv").set_index("documentID").prob for m in a.members]
    ids = frames[0].index
    assert all(set(f.index) == set(ids) for f in frames), "members scored different documents"
    prob = sum(f.loc[ids] for f in frames) / len(frames)

    if a.threshold is not None:
        t = a.threshold
    elif a.threshold_from:
        t = json.loads(Path(a.threshold_from).read_text())["threshold"]
    else:  # single model: reuse the flags predict.py wrote with the model's own dev threshold
        assert len(a.members) == 1, "ensembles need --threshold_from or --threshold"
        flags = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(Path(a.members[0]).glob("??.tsv"))])
        flags = flags.set_index("documentID").disinformation_flag.loc[ids]
        t = None
    pred = (prob >= t).astype(int) if t is not None else flags

    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"documentID": ids, "disinformation_flag": pred.values})
    for lang, g in df.groupby(df.documentID.str[:2].str.upper()):
        g.to_csv(out / f"{lang}.tsv", sep="\t", index=False, encoding="utf-8", lineterminator="\n")
        print(f"{a.name}/{lang}.tsv: {len(g)} docs, {g.disinformation_flag.mean():.0%} flagged (t={t})")


if __name__ == "__main__":
    main()
