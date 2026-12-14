"""C4: long-document chunk aggregation at inference time (no retraining).

Articles average ~1.5k subword tokens; models are trained on 512 (head+tail). At inference we also
score every 512-token window of the document and aggregate the window probabilities. The aggregation
(head+tail only / mean / max / mean of head+tail and windows) and the threshold are chosen on dev,
then frozen for eval and test.

Works for single-task (train_transformer.py) and multi-task (train_multitask.py) models.

Usage:
  python src/chunk_infer.py --model runs/r3-imtl-base-deb-s42/model     # dev+eval report -> chunk_results.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import best_threshold, read_jsonl, report, save_json
from train_transformer import encode_head_tail

AGGS = ("headtail", "mean", "max", "mix")


def load_model(model_dir: Path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    cfg = json.loads((model_dir / "inference.json").read_text())
    multitask = cfg.get("type") == "multitask"
    if multitask:
        from train_multitask import MultiTaskModel
        tok, model = AutoTokenizer.from_pretrained(model_dir / "encoder"), MultiTaskModel.load(model_dir)
    else:
        tok, model = AutoTokenizer.from_pretrained(model_dir), AutoModelForSequenceClassification.from_pretrained(model_dir)
    debiaser = None
    if (model_dir / "debiaser.json").exists():
        from shortcuts import TextDebiaser
        debiaser = TextDebiaser.load(model_dir / "debiaser.json")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()
    if dev == "cuda":
        model.half()
    return tok, model, cfg, multitask, debiaser, dev


def windows(tok, text_ids, max_len: int, stride: int, max_windows: int):
    body = max_len - 2
    cls = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    starts = list(range(0, max(1, len(text_ids) - body + stride), stride))[:max_windows]
    return [[cls] + text_ids[s:s + body] + [sep] for s in starts]


@torch.no_grad()
def score(tok, model, multitask, dev, seqs, bs=32):
    order = np.argsort([len(s) for s in seqs])  # length-sorted batching for speed
    probs = np.zeros(len(seqs))
    for i in range(0, len(seqs), bs):
        idx = order[i:i + bs]
        batch = tok.pad({"input_ids": [seqs[j] for j in idx]}, return_tensors="pt").to(dev)
        o = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        logits = o["logits"] if multitask else o.logits
        probs[idx] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
    return probs


def doc_scores(tok, model, multitask, dev, cfg, texts, stride=384, max_windows=8):
    """Returns dict agg -> per-document probability."""
    ht = score(tok, model, multitask, dev, encode_head_tail(tok, texts, cfg["max_len"], cfg["head"]))
    ids = tok(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    seqs, owner = [], []
    for d, x in enumerate(ids):
        w = windows(tok, x, cfg["max_len"], stride, max_windows)
        seqs += w
        owner += [d] * len(w)
    wp = score(tok, model, multitask, dev, seqs)
    owner = np.asarray(owner)
    mean = np.array([wp[owner == d].mean() for d in range(len(texts))])
    mx = np.array([wp[owner == d].max() for d in range(len(texts))])
    return {"headtail": ht, "mean": mean, "max": mx, "mix": (ht + mean) / 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None, help="defaults to the data the model was trained on")
    ap.add_argument("--stride", type=int, default=384)
    ap.add_argument("--max_windows", type=int, default=8)
    a = ap.parse_args()
    mdir = Path(a.model)
    tok, model, cfg, multitask, debiaser, dev = load_model(mdir)
    # Splits in data/processed_debiased are already debiased, so read the raw splits and apply the debiaser here.
    data = Path(a.data or "data/processed")
    dv, ev = read_jsonl(data / "dev.jsonl"), read_jsonl(data / "eval.jsonl")
    prep = (lambda s: debiaser.transform(list(s))) if debiaser else list

    s_dv = doc_scores(tok, model, multitask, dev, cfg, prep(dv.text), a.stride, a.max_windows)
    s_ev = doc_scores(tok, model, multitask, dev, cfg, prep(ev.text), a.stride, a.max_windows)
    res, best = {}, None
    for agg in AGGS:
        t, f = best_threshold(dv.label.values, s_dv[agg])
        res[agg] = {"threshold": t, "dev": report(dv, s_dv[agg], t, f"DEV  agg={agg}"),
                    "eval": report(ev, s_ev[agg], t, f"EVAL agg={agg}")}
        if best is None or f > best[1] + 1e-4:
            best = (agg, f)
    res["selected_on_dev"] = best[0]
    print(f"\nselected aggregation on dev: {best[0]} (dev F1 {best[1]:.4f})")
    save_json(res, mdir.parent / "chunk_results.json")
    # Remember the choice so predict.py --chunk can reuse it.
    cfg.update({"chunk_agg": best[0], "chunk_threshold": res[best[0]]["threshold"],
                "chunk_stride": a.stride, "chunk_max_windows": a.max_windows})
    save_json(cfg, mdir / "inference.json")


if __name__ == "__main__":
    main()
