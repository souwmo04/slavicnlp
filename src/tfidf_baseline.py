"""Baseline 0: character n-gram TF-IDF + logistic regression.

Fast (a few minutes on CPU), language-agnostic, and the floor every other system must beat.
Threshold is tuned on dev for positive-class F1, then frozen for eval.

Usage: python src/tfidf_baseline.py [--data data/processed] [--out runs/tfidf]
"""
import argparse
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import best_threshold, read_jsonl, report, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="runs/tfidf")
    ap.add_argument("--max_chars", type=int, default=6000, help="truncate docs for speed")
    a = ap.parse_args()
    d, out = Path(a.data), Path(a.out)

    tr, dv, ev = (read_jsonl(d / f"{s}.jsonl") for s in ("train", "dev", "eval"))
    cut = lambda s: s.str[: a.max_chars]

    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000,
                        sublinear_tf=True, lowercase=True),
        LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"),
    )
    model.fit(cut(tr.text), tr.label)

    p_dev = model.predict_proba(cut(dv.text))[:, 1]
    t, f = best_threshold(dv.label, p_dev)
    print(f"best dev threshold {t} -> F1 {f:.3f}")
    res = {"threshold": t,
           "dev": report(dv, p_dev, t, "DEV"),
           "eval": report(ev, model.predict_proba(cut(ev.text))[:, 1], t, "EVAL (held-out)")}

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.pkl", "wb") as fh:
        pickle.dump({"model": model, "threshold": t, "max_chars": a.max_chars}, fh)
    save_json(res, out / "results.json")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
