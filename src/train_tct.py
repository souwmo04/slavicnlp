"""Novelty 3: translation-consistency training (TCT).

Translate-train (R5/R6/R7) adds NLLB Slovak/Russian copies of training documents as extra, independent
examples. Our robustness study showed that part of that gain is adaptation to NLLB's output style: the
base model's Russian gain falls from +6.5 F1 (NLLB test text) to +1.4 (M2M100 test text).

TCT uses the translations as *paired* data instead. Every translated document is put in the same
batch as its original, and besides the usual losses the model is asked to treat the pair the same:

    L = CE(dis) + lambda_manip * BCE(manip)                     on originals and translations
      + lambda_kl  * symKL( p_dis(original) || p_dis(translation) )
      + lambda_cos * (1 - cos( h_CLS(original), h_CLS(translation) ))

so the label decision has to be invariant to language and to the MT system's style, which should help on
text from an unseen MT system and on unseen languages. Everything else (data, model, heads, schedule,
threshold tuning) is identical to R7, and the saved model loads with predict.py like any multitask run.

Usage (R7 settings + TCT):
  python src/train_tct.py --model xlm-roberta-large --lambda_intent 0 --bs 1 --grad_accum 32 --lr 1e-5 \
      --data data/processed_tt_raw --out runs/r8-tct-large-s42 --seed 42
"""
import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

from common import best_threshold, f1_pos, read_jsonl, report, save_json
from train_multitask import (N_INTENT, N_MANIP, MTDataset, MultiTaskModel, fuse, masked_bce, make_collate,
                             tune_fusion)
from train_transformer import KeepBest, encode_head_tail, softmax_pos

MT_SUFFIX = re.compile(r"_(slk_Latn|rus_Cyrl|ces_Latn|ukr_Cyrl|bul_Cyrl)$")


class TCTModel(MultiTaskModel):
    lambda_kl = lambda_cos = 0.0

    def forward(self, input_ids, attention_mask, labels=None, intent=None, intent_mask=None,
                manip=None, manip_mask=None, pair_a=None, pair_b=None):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        cls = self.drop(h)
        logits = self.head_dis(cls)
        intent_logits, manip_logits = self.head_intent(cls), self.head_manip(cls)
        out = {"logits": logits, "intent_logits": intent_logits}
        if labels is not None:
            w = None if self.class_weights is None else self.class_weights.to(logits.device, logits.dtype)
            loss = nn.functional.cross_entropy(logits, labels, weight=w)
            loss = loss + self.lambda_intent * masked_bce(intent_logits, intent, intent_mask)
            loss = loss + self.lambda_manip * masked_bce(manip_logits, manip, manip_mask)
            if pair_a is not None and pair_a.numel() > 0:
                la, lb = logits[pair_a].float().log_softmax(-1), logits[pair_b].float().log_softmax(-1)
                kl = 0.5 * (nn.functional.kl_div(la, lb, log_target=True, reduction="batchmean")
                            + nn.functional.kl_div(lb, la, log_target=True, reduction="batchmean"))
                cos = 1 - nn.functional.cosine_similarity(h[pair_a].float(), h[pair_b].float(), dim=-1).mean()
                loss = loss + self.lambda_kl * kl + self.lambda_cos * cos
            out["loss"] = loss
        return out


class PairedDataset(MTDataset):
    """Each translated document carries the encoded original as its partner."""

    def __init__(self, ids, df: pd.DataFrame, partner_ids):
        super().__init__(ids, df)
        self.partner = partner_ids

    def __getitem__(self, i):
        item = super().__getitem__(i)
        item["partner"] = self.partner[i]
        return item


def make_pair_collate(tok):
    base = make_collate(tok)

    def fn(batch):
        partners = [b for b in batch if b.get("partner") is not None]
        rows = [{k: v for k, v in b.items() if k != "partner"} for b in batch]
        rows += [{**{k: v for k, v in b.items() if k != "partner"}, "input_ids": b["partner"]} for b in partners]
        enc = base(rows)
        a = [i for i, b in enumerate(batch) if b.get("partner") is not None]
        enc["pair_a"] = torch.tensor(a, dtype=torch.long)
        enc["pair_b"] = torch.arange(len(batch), len(batch) + len(a), dtype=torch.long)
        return enc
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-large")
    ap.add_argument("--data", default="data/processed_tt_raw")
    ap.add_argument("--out", default="runs/r8-tct-large-s42")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--head", type=int, default=384)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=32)
    ap.add_argument("--lambda_intent", type=float, default=0.0)
    ap.add_argument("--lambda_manip", type=float, default=0.3)
    ap.add_argument("--lambda_kl", type=float, default=1.0)
    ap.add_argument("--lambda_cos", type=float, default=0.5)
    ap.add_argument("--en_upsample", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N docs per split")
    ap.add_argument("--freeze_emb", type=int, default=-1)
    a = ap.parse_args()
    set_seed(a.seed)
    out, d = Path(a.out), Path(a.data)

    tr, dv, ev = (read_jsonl(d / f"{s}.jsonl") for s in ("train", "dev", "eval"))
    if a.limit:
        tr, dv, ev = (x.sample(min(a.limit, len(x)), random_state=0) for x in (tr, dv, ev))
    if a.en_upsample > 1:
        tr = pd.concat([tr] + [tr[tr.lang == "en"]] * (a.en_upsample - 1), ignore_index=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    enc = lambda s: encode_head_tail(tok, s, a.max_len, a.head)
    ids_tr = enc(tr.text)
    first = {}  # id -> encoded text of its first occurrence (originals)
    for i, doc_id in enumerate(tr.id):
        first.setdefault(doc_id, ids_tr[i])
    orig_of = tr.id.str.replace(MT_SUFFIX, "", regex=True)
    is_mt = tr.id.str.contains(MT_SUFFIX)
    partner = [first.get(o) if m else None for o, m in zip(orig_of, is_mt)]
    n_pairs = sum(p is not None for p in partner)
    print(f"train {len(tr)} | pairs {n_pairs} | dev {len(dv)} | eval {len(ev)} | "
          f"lambda_kl={a.lambda_kl} lambda_cos={a.lambda_cos} lambda_manip={a.lambda_manip}")
    ds_tr = PairedDataset(ids_tr, tr, partner)
    ds_dv, ds_ev = MTDataset(enc(dv.text), dv), MTDataset(enc(ev.text), ev)

    model = TCTModel(a.model)
    pos = tr.label.mean()
    model.class_weights = torch.tensor([0.5 / (1 - pos), 0.5 / pos], dtype=torch.float)
    model.lambda_intent, model.lambda_manip = a.lambda_intent, a.lambda_manip
    model.lambda_kl, model.lambda_cos = a.lambda_kl, a.lambda_cos
    if a.freeze_emb == 1 or (a.freeze_emb == -1 and "large" in a.model):
        model.encoder.embeddings.word_embeddings.weight.requires_grad_(False)
    if "large" in a.model:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def metrics(p):
        logits = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        prob = softmax_pos(logits)
        t, f = best_threshold(p.label_ids, prob)
        return {"f1_pos@0.5": f1_pos(p.label_ids, (prob >= 0.5).astype(int)), "f1_pos_best": f, "best_t": t}

    args = TrainingArguments(
        output_dir=str(out / "ckpt"), num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.bs, per_device_eval_batch_size=max(2, a.bs * 2),
        gradient_accumulation_steps=a.grad_accum, warmup_ratio=0.1, weight_decay=0.01,
        fp16=torch.cuda.is_available(), eval_strategy="epoch", save_strategy="no",
        logging_steps=50, report_to="none", dataloader_num_workers=0, seed=a.seed,
        label_names=["labels"], remove_unused_columns=False,
    )
    pair_collate, plain_collate = make_pair_collate(tok), make_collate(tok)
    collate = lambda b: pair_collate(b) if "partner" in b[0] else plain_collate(b)
    trainer = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_dv,
                      data_collator=collate, compute_metrics=metrics)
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

    MultiTaskModel.save(model, out / "model", tok, {"threshold": t, "alpha": alpha, "threshold_fusion": t_fuse,
                                                    "max_len": a.max_len, "head": a.head, "data": a.data})
    if (d / "debiaser.json").exists():
        shutil.copy(d / "debiaser.json", out / "model" / "debiaser.json")
    save_json(res, out / "results.json")
    for name, df, p, il in (("dev", dv, p_dv, i_dv), ("eval", ev, p_ev, i_ev)):
        pd.DataFrame({"id": df.id, "source": df.source, "label": df.label, "prob": p,
                      "prob_fused": fuse(p, il, alpha)}).to_csv(out / f"{name}_probs.csv", index=False)
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
