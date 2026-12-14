"""Build unified train / dev / eval splits from the official shared-task datasets.

Output: data/processed/{train,dev,eval}.jsonl with fields
    id, text, label (1 = disinformation, 0 = credible), lang, source

Splits
    train : MIPD train (pl) + MALINT train (en)
    dev   : MIPD validation (pl) + MALINT valid (en)      -> model selection / threshold tuning
    eval  : MIPD test (pl) + MALINT test (en) + MultiDis test (en)  -> held-out numbers for the paper

MultiDis only ships article text for its test split (full_dataset.csv has URLs only),
so it is used purely as a held-out English set.

Usage: python src/prepare_data.py [--raw data/raw] [--out data/processed]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# Harmonised cross-lingual intent taxonomy (Novelty 2): MIPD (pl) and MALINT (en) annotate the
# creator's intention with different but overlapping schemes; we map both onto 6 shared intents.
INTENTS = ["anti_science", "undermine_institutions", "undermine_intl_orgs_alliances",
           "stereotypes_antagonisms", "change_political_views", "other_intent"]
MIPD_INTENT_MAP = {
    "NEGATING_SCIENTIFIC_FACTS": "anti_science",
    "UNDERMINING_THE_CREDIBILITY_OF_PUBLIC_INSTITUTIONS": "undermine_institutions",
    "CHALLENGING_AN_INTERNATIONAL_ORGANISATION": "undermine_intl_orgs_alliances",
    "WEAKENING_INTERNATIONAL_ALLIANCES": "undermine_intl_orgs_alliances",
    "PROMOTING_STEREOTYPES": "stereotypes_antagonisms",
    "CHANGE_OF_ELECTION_BELIEFS": "change_political_views",
    "UNDERMINING_INTERNATIONAL_COUNTRY_POSITION": "other_intent",
    "RAISING_MORALE_OF_ONE_SIDE_OF_CONFLICT": "other_intent",
    "CAUSE_PANIC": "other_intent",
}
MALINT_INTENT_MAP = {"PASV": "anti_science", "UCPI": "undermine_institutions",
                     "UIOA": "undermine_intl_orgs_alliances", "PSSA": "stereotypes_antagonisms",
                     "CPV": "change_political_views"}
# MIPD-only manipulation techniques (auxiliary task; masked for English).
MANIPS = ["REFERENCE_ERROR", "WHATABOUTISM", "STRAWMAN", "EMOTIONAL_CONTENT", "CHERRY_PICKING",
          "FALSE_CAUSE", "MISLEADING_CLICKBAI", "ANECDOTE", "LEADING_QUESTIONS", "EXAGGERATION",
          "QUOTE_MINING"]


def harmonise(df: pd.DataFrame, mapping: dict) -> list:
    out = np.zeros((len(df), len(INTENTS)), dtype=int)
    for col, tgt in mapping.items():
        out[:, INTENTS.index(tgt)] |= df[col].astype(bool).values
    return out.tolist()


def norm_key(t: str) -> str:
    return " ".join(str(t).split())[:300]


def load_mipd(raw: Path, split: str) -> pd.DataFrame:
    d = pd.read_csv(raw / "MIPD/data/disinformation" / f"{split}.csv")
    it = pd.read_csv(raw / "MIPD/data/intention" / f"{split}.csv")
    mn = pd.read_csv(raw / "MIPD/data/manipulation" / f"{split}.csv")
    assert (it.article == d.article).all() and (mn.article == d.article).all(), "MIPD files not row-aligned"
    return pd.DataFrame({
        "id": [f"mipd_{split}_{i}" for i in range(len(d))],
        "text": d["article"].astype(str),
        "label": d["disinformation"].astype(int),
        "lang": "pl",
        "source": "MIPD",
        "intent": harmonise(it, MIPD_INTENT_MAP),
        "manip": mn[MANIPS].astype(int).values.tolist(),
    })


def load_malint(raw: Path, split: str) -> pd.DataFrame:
    d = pd.read_csv(raw / "MALINT/data/MALINT" / f"{split}.csv")
    # 'content' glues title+body with no separator; rebuild it with a newline.
    text = d["article_title"].fillna("").astype(str).str.strip() + "\n" + d["article_body"].fillna("").astype(str)
    return pd.DataFrame({
        "id": "malint_" + d["article_id"].astype(str),
        "text": text,
        "label": (d["label"] == "Disinformation").astype(int),
        "lang": "en",
        "source": "MALINT",
        "intent": harmonise(d, MALINT_INTENT_MAP),
        "manip": None,  # not annotated in MALINT
    })


def load_multidis(raw: Path) -> pd.DataFrame:
    d = pd.read_csv(raw / "PCoT/data/MultiDis/test.csv")
    return pd.DataFrame({
        "id": "multidis_" + d["Article_ID"].astype(str),
        "text": d["content"].astype(str),
        "label": (d["label"] == "fake").astype(int),
        "lang": "en",
        "source": "MultiDis",
        "intent": None,
        "manip": None,
    })


def write_jsonl(df: pd.DataFrame, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in df.to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    train = pd.concat([load_mipd(raw, "train"), load_malint(raw, "train")], ignore_index=True)
    dev = pd.concat([load_mipd(raw, "validation"), load_malint(raw, "valid")], ignore_index=True)
    ev = pd.concat([load_mipd(raw, "test"), load_malint(raw, "test"), load_multidis(raw)], ignore_index=True)

    # De-duplicate: drop train duplicates and any train/dev doc that also appears in a later split.
    held = set(ev.text.map(norm_key))
    dev = dev[~dev.text.map(norm_key).isin(held)]
    held |= set(dev.text.map(norm_key))
    k = train.text.map(norm_key)
    train = train[~k.isin(held) & ~k.duplicated()]

    for name, df in [("train", train), ("dev", dev), ("eval", ev)]:
        write_jsonl(df, out / f"{name}.jsonl")
        stats = df.groupby("source").label.agg(n="size", pos="sum").to_dict("index")
        print(f"{name:5s} n={len(df):6d}  " + "  ".join(f"{s}: {v['n']} ({v['pos']} disinfo)" for s, v in stats.items()))


if __name__ == "__main__":
    main()
