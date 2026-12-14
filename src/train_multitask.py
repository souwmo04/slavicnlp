"""Novelty 2: intent- and manipulation-aware multi-task learning (IMTL).

Instead of prompting an LLM with intent and persuasion knowledge (as the PCoT and MALINT papers do), we
inject that knowledge into a small multilingual encoder through auxiliary supervision:

    shared encoder (XLM-R) -> [CLS] -> head_dis    : disinformation vs credible     (all data)
                                     -> head_intent : 6 harmonised intents (pl + en, cross-lingual)
                                     -> head_manip  : 11 manipulation techniques (pl only, masked for en)

    L = CE_w(dis) + lambda_intent * BCE(intent | annotated) + lambda_manip * BCE(manip | annotated)

The harmonised intent taxonomy (src/prepare_data.py: INTENTS) links the Polish (MIPD) and English
(MALINT) annotation schemes, so the intent head is trained on both languages at once. The aim is a
representation of *why* a text is written, not *which outlet* wrote it, which should transfer better to
the unseen surprise language.

Optional intent-consistency fusion at inference:
    p = alpha * p_dis + (1 - alpha) * max_k sigmoid(intent_k)      (alpha tuned on dev)

Usage:
  python src/train_multitask.py --out runs/imtl-base
  python src/train_multitask.py --data data/processed_debiased --out runs/imtl-base-debiased
  python src/train_multitask.py --lambda_intent 0 --lambda_manip 0 --out runs/ablation-single  # == single task
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer, Trainer, TrainingArguments, set_seed

from common import best_threshold, f1_pos, read_jsonl, report, save_json
from train_transformer import KeepBest, encode_head_tail, softmax_pos

N_INTENT, N_MANIP = 6, 11


class MultiTaskModel(nn.Module):
    def __init__(self, encoder_name_or_path, n_intent=N_INTENT, n_manip=N_MANIP, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name_or_path)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head_dis = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Dropout(dropout), nn.Linear(h, 2))
        self.head_intent = nn.Linear(h, n_intent)
        self.head_manip = nn.Linear(h, n_manip)
        self.class_weights = None
        self.lambda_intent = self.lambda_manip = 0.0

    def forward(self, input_ids, attention_mask, labels=None, intent=None, intent_mask=None,
                manip=None, manip_mask=None):
        cls = self.drop(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0])
        logits = self.head_dis(cls)
        intent_logits, manip_logits = self.head_intent(cls), self.head_manip(cls)
        out = {"logits": logits, "intent_logits": intent_logits}
        if labels is not None:
            w = None if self.class_weights is None else self.class_weights.to(logits.device, logits.dtype)
            loss = nn.functional.cross_entropy(logits, labels, weight=w)
            loss = loss + self.lambda_intent * masked_bce(intent_logits, intent, intent_mask)
            loss = loss + self.lambda_manip * masked_bce(manip_logits, manip, manip_mask)
            out["loss"] = loss
        return out

    # --- persistence -------------------------------------------------------------------------
    def save(self, path: Path, tok, extra: dict):
        path.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(path / "encoder")
        tok.save_pretrained(path / "encoder")
        heads = {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}
        torch.save(heads, path / "heads.pt")
        save_json({"type": "multitask", **extra}, path / "inference.json")

    @classmethod
    def load(cls, path: Path):
        m = cls(path / "encoder")
        res = m.load_state_dict(torch.load(path / "heads.pt", map_location="cpu", weights_only=True), strict=False)
        bad = [k for k in res.missing_keys if not k.startswith("encoder.")] + list(res.unexpected_keys)
        if bad:
            raise RuntimeError(f"head weights did not load cleanly: {bad}")
        return m


def masked_bce(logits, target, mask):
    if target is None or mask is None or mask.sum() == 0:
        return logits.sum() * 0.0
    m = mask.bool()
    return nn.functional.binary_cross_entropy_with_logits(logits[m].float(), target[m].float())


class MTDataset(Dataset):
    def __init__(self, ids, df: pd.DataFrame):
        self.ids = ids
        self.labels = df.label.values
        self.intent = [v if isinstance(v, list) else None for v in df.get("intent", [None] * len(df))]
        self.manip = [v if isinstance(v, list) else None for v in df.get("manip", [None] * len(df))]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "labels": int(self.labels[i]),
                "intent": self.intent[i], "manip": self.manip[i]}


def make_collate(tok):
    def fn(batch):
        enc = tok.pad({"input_ids": [b["input_ids"] for b in batch]}, return_tensors="pt")
        enc["labels"] = torch.tensor([b["labels"] for b in batch])
        for key, n in (("intent", N_INTENT), ("manip", N_MANIP)):
            enc[key] = torch.tensor([b[key] if b[key] is not None else [0] * n for b in batch], dtype=torch.float)
            enc[f"{key}_mask"] = torch.tensor([b[key] is not None for b in batch])
        return enc
    return fn


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=np.float64)))


def fuse(p_dis, intent_logits, alpha):
    return alpha * p_dis + (1 - alpha) * sigmoid(intent_logits).max(-1)


def tune_fusion(y, p_dis, intent_logits):
    best = (1.0, *best_threshold(y, p_dis))
    for alpha in np.arange(0.0, 1.0, 0.1):
        t, f = best_threshold(y, fuse(p_dis, intent_logits, alpha))
        if f > best[2] + 1e-4:
            best = (round(float(alpha), 1), t, f)
    return best  # alpha, threshold, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="runs/imtl-base")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--head", type=int, default=384)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lambda_intent", type=float, default=0.5)
    ap.add_argument("--lambda_manip", type=float, default=0.3)
    ap.add_argument("--en_upsample", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N docs per split")
    ap.add_argument("--freeze_emb", type=int, default=-1,
                    help="freeze the word-embedding matrix (1/0; default: on for large models, "
                         "which otherwise do not fit 8 GB, and it keeps the multilingual vocabulary intact)")
    a = ap.parse_args()
    set_seed(a.seed)
    out, d = Path(a.out), Path(a.data)

    tr, dv, ev = (read_jsonl(d / f"{s}.jsonl") for s in ("train", "dev", "eval"))
    if a.limit:
        tr, dv, ev = (x.sample(min(a.limit, len(x)), random_state=0) for x in (tr, dv, ev))
    if a.en_upsample > 1:
        tr = pd.concat([tr] + [tr[tr.lang == "en"]] * (a.en_upsample - 1), ignore_index=True)
    print(f"train {len(tr)} | dev {len(dv)} | eval {len(ev)} | lambda_intent={a.lambda_intent} lambda_manip={a.lambda_manip}")

    tok = AutoTokenizer.from_pretrained(a.model)
    enc = lambda df: encode_head_tail(tok, df.text, a.max_len, a.head)
    ds_tr, ds_dv, ds_ev = MTDataset(enc(tr), tr), MTDataset(enc(dv), dv), MTDataset(enc(ev), ev)

    model = MultiTaskModel(a.model)
    pos = tr.label.mean()
    model.class_weights = torch.tensor([0.5 / (1 - pos), 0.5 / pos], dtype=torch.float)
    model.lambda_intent, model.lambda_manip = a.lambda_intent, a.lambda_manip
    if a.freeze_emb == 1 or (a.freeze_emb == -1 and "large" in a.model):
        model.encoder.embeddings.word_embeddings.weight.requires_grad_(False)
        print("froze word embeddings:", model.encoder.embeddings.word_embeddings.weight.numel(), "params")
    if "large" in a.model:
        # non-reentrant checkpointing keeps gradients flowing when the embedding output needs no grad
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def metrics(p):
        logits = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        prob = softmax_pos(logits)
        t, f = best_threshold(p.label_ids, prob)
        return {"f1_pos@0.5": f1_pos(p.label_ids, (prob >= 0.5).astype(int)), "f1_pos_best": f, "best_t": t}

    args = TrainingArguments(
        output_dir=str(out / "ckpt"), num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs * 2,
        gradient_accumulation_steps=a.grad_accum, warmup_ratio=0.1, weight_decay=0.01,
        fp16=torch.cuda.is_available(), eval_strategy="epoch", save_strategy="no",
        logging_steps=50, report_to="none", dataloader_num_workers=0, seed=a.seed,
        label_names=["labels"], remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_dv,
                      data_collator=make_collate(tok), compute_metrics=metrics)
    keep = KeepBest()
    trainer.add_callback(keep)
    trainer.train()
    if keep.state is not None:
        model.load_state_dict(keep.state)
        print(f"restored best dev weights ({keep.metric}={keep.best:.4f})")

    def run(ds):
        pr = trainer.predict(ds).predictions
        return softmax_pos(pr[0]), np.asarray(pr[1])

    p_dv, i_dv = run(ds_dv)
    p_ev, i_ev = run(ds_ev)
    t, _ = best_threshold(dv.label.values, p_dv)
    alpha, t_fuse, _ = tune_fusion(dv.label.values, p_dv, i_dv)
    res = {"args": vars(a), "threshold": t,
           "dev": report(dv, p_dv, t, "DEV (dis head)"),
           "eval": report(ev, p_ev, t, "EVAL (dis head)"),
           "fusion": {"alpha": alpha, "threshold": t_fuse,
                      "dev": report(dv, fuse(p_dv, i_dv, alpha), t_fuse, f"DEV (fusion a={alpha})"),
                      "eval": report(ev, fuse(p_ev, i_ev, alpha), t_fuse, f"EVAL (fusion a={alpha})")}}

    model.save(out / "model", tok, {"threshold": t, "alpha": alpha, "threshold_fusion": t_fuse,
                                    "max_len": a.max_len, "head": a.head, "data": a.data})
    if (d / "debiaser.json").exists():  # predict.py re-applies the same debiasing to test data
        shutil.copy(d / "debiaser.json", out / "model" / "debiaser.json")
    save_json(res, out / "results.json")
    for name, df, p, il in (("dev", dv, p_dv, i_dv), ("eval", ev, p_ev, i_ev)):
        pd.DataFrame({"id": df.id, "source": df.source, "label": df.label, "prob": p,
                      "prob_fused": fuse(p, il, alpha)}).to_csv(out / f"{name}_probs.csv", index=False)
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
