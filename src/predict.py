"""Predict on the official test data and write submission TSVs.

The task page says test files are UTF-8 and "named using a two-letter language code (uppercase),
followed by an underscore and a unique identifier" (e.g. PL_00123.txt). The exact layout is not
published yet, so this accepts either:
  * a directory of per-document text files  -> documentID = file name without extension
  * a .csv / .tsv / .jsonl table with an id column and a text column (--id_col / --text_col)

Output: one TSV per language (first two letters of documentID), with header
    documentID<TAB>disinformation_flag
Re-check the documentID convention against the released test data before submitting.

Usage:
  python src/predict.py --model runs/xlmr-base/model --input path/to/test --out submissions/run1
  python src/predict.py --model runs/tfidf/model.pkl  --input path/to/test --out submissions/tfidf
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_input(path: Path, id_col: str, text_col: str) -> pd.DataFrame:
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file() and not p.name.startswith("."))
        return pd.DataFrame({"documentID": [p.stem for p in files],
                             "text": [p.read_text(encoding="utf-8") for p in files]})
    if path.suffix == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:
        df = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", encoding="utf-8")
    return pd.DataFrame({"documentID": df[id_col].astype(str), "text": df[text_col].astype(str)})


def predict_transformer(model_dir: Path, texts, bs: int, use_fusion: bool):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from train_transformer import encode_head_tail

    cfg = json.loads((model_dir / "inference.json").read_text())
    if (model_dir / "debiaser.json").exists():
        from shortcuts import TextDebiaser
        texts = TextDebiaser.load(model_dir / "debiaser.json").transform(texts)
        print("applied training-time debiasing to test texts")
    multitask = cfg.get("type") == "multitask"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if multitask:
        from train_multitask import MultiTaskModel
        tok = AutoTokenizer.from_pretrained(model_dir / "encoder")
        model = MultiTaskModel.load(model_dir)
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model = model.to(dev).eval()
    if dev == "cuda":
        model.half()
    ids = encode_head_tail(tok, texts, cfg["max_len"], cfg["head"])
    probs, intents = [], []
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            batch = tok.pad({"input_ids": ids[i:i + bs]}, return_tensors="pt").to(dev)
            o = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            logits = o["logits"] if multitask else o.logits
            probs.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
            if multitask:
                intents.append(o["intent_logits"].float().cpu().numpy())
    prob = np.concatenate(probs)
    if multitask and use_fusion:
        from train_multitask import fuse
        return fuse(prob, np.concatenate(intents), cfg["alpha"]), cfg["threshold_fusion"]
    return prob, cfg["threshold"]


def predict_tfidf(pkl: Path, texts):
    with open(pkl, "rb") as fh:
        obj = pickle.load(fh)
    return obj["model"].predict_proba(pd.Series(texts).str[: obj["max_chars"]])[:, 1], obj["threshold"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="transformer model dir or tfidf model.pkl")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--id_col", default="documentID")
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--threshold", type=float, default=None, help="override the dev-tuned threshold")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--fusion", action="store_true", help="multitask models: use intent-consistency fusion")
    ap.add_argument("--chunk", action="store_true",
                    help="use the long-document chunk aggregation chosen by src/chunk_infer.py")
    a = ap.parse_args()

    df = load_input(Path(a.input), a.id_col, a.text_col)
    m = Path(a.model)
    if a.chunk:
        from chunk_infer import doc_scores, load_model
        tok, model, cfg, multitask, debiaser, dev = load_model(m)
        if "chunk_agg" not in cfg:
            raise SystemExit("run src/chunk_infer.py on this model first")
        texts = debiaser.transform(list(df.text)) if debiaser else list(df.text)
        prob = doc_scores(tok, model, multitask, dev, cfg, texts, cfg["chunk_stride"],
                          cfg["chunk_max_windows"])[cfg["chunk_agg"]]
        t = cfg["chunk_threshold"]
    else:
        prob, t = (predict_tfidf(m, df.text) if m.suffix == ".pkl"
                   else predict_transformer(m, list(df.text), a.bs, a.fusion))
    t = a.threshold if a.threshold is not None else t
    df["disinformation_flag"] = (prob >= t).astype(int)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.assign(prob=prob)[["documentID", "prob"]].to_csv(out / "probs.csv", index=False)
    lang = df.documentID.str[:2].str.upper()
    for l, g in df.groupby(lang):
        f = out / f"{l}.tsv"
        g[["documentID", "disinformation_flag"]].to_csv(f, sep="\t", index=False, encoding="utf-8", lineterminator="\n")
        print(f"{f}: {len(g)} docs, {int(g.disinformation_flag.sum())} flagged as disinformation (t={t})")


if __name__ == "__main__":
    main()
