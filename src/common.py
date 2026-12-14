"""Shared helpers: data loading, the official metric, threshold tuning, reports."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def read_jsonl(path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def f1_pos(y, p) -> float:
    """Official metric: F1 of the disinformation class (label 1)."""
    return f1_score(y, p, pos_label=1, zero_division=0)


def best_threshold(y, prob) -> tuple[float, float]:
    """Threshold on P(disinfo) that maximises F1 of the positive class."""
    best_t, best_f = 0.5, -1.0
    for t in np.arange(0.05, 0.951, 0.01):
        f = f1_pos(y, (prob >= t).astype(int))
        if f > best_f:
            best_t, best_f = float(t), f
    return round(best_t, 2), best_f


def report(df: pd.DataFrame, prob, threshold: float, title: str) -> dict:
    """Per-source and overall P/R/F1 (positive class) at a given threshold."""
    df = df.assign(prob=prob, pred=(np.asarray(prob) >= threshold).astype(int))
    rows = {}
    for name, g in [("ALL", df)] + list(df.groupby("source")):
        rows[name] = {
            "n": len(g),
            "P": precision_score(g.label, g.pred, zero_division=0),
            "R": recall_score(g.label, g.pred, zero_division=0),
            "F1": f1_pos(g.label, g.pred),
        }
    print(f"\n== {title}  (threshold={threshold})")
    print(f"{'source':10s} {'n':>6s} {'P':>6s} {'R':>6s} {'F1':>6s}")
    for k, v in rows.items():
        print(f"{k:10s} {v['n']:6d} {v['P']:6.3f} {v['R']:6.3f} {v['F1']:6.3f}")
    return rows


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
