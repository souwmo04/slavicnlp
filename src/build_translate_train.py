"""Translate-train: add NLLB Slovak/Russian copies of a training subset to the training data.

The pseudo-surprise benchmark (C3) showed a 10-13 F1 drop on machine-translated Slavic text. Here we
add machine-translated copies of part of the *training* (and dev) data, so the model sees Slavic text
with gold labels, intents and manipulation labels before the surprise test language.

Translations come from src/translate.py run on the debiased train/dev splits, so the translated
documents are already source-blind. The eval split is left untouched: the pseudo-surprise eval set
is built from eval documents only, which keeps train and test disjoint.

Usage:
  python src/build_translate_train.py --base data/processed_debiased --mt data/mt_train \
      --out data/processed_tt --langs slk_Latn rus_Cyrl
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

from common import read_jsonl


def write_jsonl(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", lines=True, force_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/processed_debiased")
    ap.add_argument("--mt", default="data/mt_train")
    ap.add_argument("--out", default="data/processed_tt")
    ap.add_argument("--langs", nargs="+", default=["slk_Latn", "rus_Cyrl"])
    ap.add_argument("--frac", type=float, default=1.0,
                    help="keep this fraction of the translated docs per language (data-size ablation)")
    a = ap.parse_args()
    base, mt, out = Path(a.base), Path(a.mt), Path(a.out)

    for split in ["train", "dev"]:
        parts = [read_jsonl(base / f"{split}.jsonl")]
        for lang in a.langs:
            f = mt / lang / f"{split}.jsonl"
            if f.exists():
                m = read_jsonl(f)
                if a.frac < 1.0:
                    m = m.sample(frac=a.frac, random_state=0)
                parts.append(m)
            else:
                print(f"missing {f}, skipped")
        df = pd.concat(parts, ignore_index=True)
        assert df.id.is_unique, f"duplicate ids in {split}"
        write_jsonl(df, out / f"{split}.jsonl")
        print(split, len(df), df.groupby("lang").label.agg(["count", "sum"]).to_dict("index"))

    shutil.copy(base / "eval.jsonl", out / "eval.jsonl")
    if (base / "debiaser.json").exists():
        shutil.copy(base / "debiaser.json", out / "debiaser.json")
    print("wrote", out)


if __name__ == "__main__":
    main()
