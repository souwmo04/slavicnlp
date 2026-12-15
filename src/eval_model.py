"""Evaluate a trained model on any labelled jsonl split with its *frozen* dev threshold.

Used for the pseudo-surprise-language table (C3): no tuning on the evaluated data.
Applies the model's training-time debiaser automatically. Reports head+tail and, if chunk_infer.py
was run on the model, the chosen chunk aggregation.

Usage:
  python src/eval_model.py --model runs/r3-imtl-base-deb-s42/model --splits data/pseudo_surprise/*/eval.jsonl
  python src/eval_model.py --model runs/tfidf/model.pkl --splits data/pseudo_surprise/*/eval.jsonl
"""
import argparse
import glob
import pickle
from pathlib import Path

from common import read_jsonl, report, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--tag", default="pseudo_surprise")
    a = ap.parse_args()
    m = Path(a.model)
    files = sorted({f for s in a.splits for f in glob.glob(s)})

    if m.suffix == ".pkl":
        obj = pickle.load(open(m, "rb"))
        scorer = lambda texts: {"headtail": obj["model"].predict_proba([t[: obj["max_chars"]] for t in texts])[:, 1]}
        thr = {"headtail": obj["threshold"]}
        out_path = m.parent / f"{a.tag}_results.json"
    else:
        from chunk_infer import doc_scores, load_model
        tok, model, cfg, multitask, debiaser, dev = load_model(m)

        def scorer(texts):
            texts = debiaser.transform(texts) if debiaser else texts
            return doc_scores(tok, model, multitask, dev, cfg, texts,
                              cfg.get("chunk_stride", 384), cfg.get("chunk_max_windows", 8))
        thr = {"headtail": cfg["threshold"]}
        if "chunk_agg" in cfg:
            thr[cfg["chunk_agg"]] = cfg["chunk_threshold"]
        out_path = m.parent / f"{a.tag}_results.json"

    res = {}
    for f in files:
        df = read_jsonl(f)
        scores = scorer(list(df.text))
        for agg, t in thr.items():
            res[f"{Path(f).parent.name}/{agg}"] = report(df, scores[agg], t, f"{f}  agg={agg}")
        # per-document head+tail probabilities, for ensembling (src/ensemble.py)
        df.assign(prob=scores["headtail"])[["id", "source", "label", "prob"]].to_csv(
            out_path.parent / f"{a.tag}_{Path(f).parent.name}_probs.csv", index=False)
    save_json(res, out_path)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
