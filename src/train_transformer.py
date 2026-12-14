"""Baseline 1: fine-tune a multilingual encoder (default xlm-roberta-base).

Design choices (all worth reporting / ablating in the paper):
  * head+tail truncation: articles average ~5-7k chars, so we keep the first `head` and
    last (max_len - head) tokens instead of only the beginning.
  * class-weighted cross-entropy (disinfo is ~1/3 of the data).
  * optional English oversampling (--en_upsample), since English is only ~7% of train.
  * model selection on dev positive-class F1; decision threshold tuned on dev, then frozen.

Usage:
  python src/train_transformer.py --model xlm-roberta-base --out runs/xlmr-base
  python src/train_transformer.py --model xlm-roberta-large --bs 2 --grad_accum 16 --lr 1e-5 --out runs/xlmr-large
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                          TrainerCallback, TrainingArguments, set_seed)

from common import best_threshold, f1_pos, read_jsonl, report, save_json


def encode_head_tail(tok, texts, max_len: int, head: int):
    """Tokenise; if too long keep `head` tokens from the start and the rest from the end."""
    body = max_len - 2  # room for <s> </s>
    ids = tok(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    cls = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    out = []
    for x in ids:
        if len(x) > body:
            x = x[:head] + x[-(body - head):]
        out.append([cls] + x + [sep])
    return out


class DS(Dataset):
    def __init__(self, ids, labels=None):
        self.ids, self.labels = ids, labels

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        item = {"input_ids": self.ids[i], "attention_mask": [1] * len(self.ids[i])}
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kw):
        super().__init__(*args, **kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = self.class_weights.to(outputs.logits.device, outputs.logits.dtype)
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss


class KeepBest(TrainerCallback):
    """Keep the best-on-dev weights in CPU memory.

    Replaces load_best_model_at_end: in transformers 5 the Trainer's checkpoint reload silently
    drops XLM-R LayerNorm weights (gamma/beta vs weight/bias key names)."""

    def __init__(self, metric="eval_f1_pos_best"):
        self.metric, self.best, self.state = metric, -1.0, None

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kw):
        v = (metrics or {}).get(self.metric)
        if v is not None and v > self.best and model is not None:
            self.best = v
            self.state = {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()}
            print(f"[KeepBest] new best {self.metric}={v:.4f} at epoch {state.epoch}")


def collate(tok):
    def fn(batch):
        labels = [b.pop("labels") for b in batch] if "labels" in batch[0] else None
        enc = tok.pad(batch, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor(labels)
        return enc
    return fn


def softmax_pos(logits):
    logits = np.asarray(logits, dtype=np.float64)
    e = np.exp(logits - logits.max(-1, keepdims=True))
    return (e / e.sum(-1, keepdims=True))[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="runs/xlmr-base")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--head", type=int, default=384)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--en_upsample", type=int, default=3, help="repeat English train docs N times")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N train/dev/eval docs")
    ap.add_argument("--freeze_emb", type=int, default=-1,
                    help="freeze the word-embedding matrix (1/0; default: on for large models)")
    a = ap.parse_args()
    set_seed(a.seed)
    out, d = Path(a.out), Path(a.data)

    tr, dv, ev = (read_jsonl(d / f"{s}.jsonl") for s in ("train", "dev", "eval"))
    if a.limit:
        tr, dv, ev = (x.sample(min(a.limit, len(x)), random_state=0) for x in (tr, dv, ev))
    if a.en_upsample > 1:
        tr = pd.concat([tr] + [tr[tr.lang == "en"]] * (a.en_upsample - 1), ignore_index=True)
    print(f"train {len(tr)} (en {int((tr.lang == 'en').sum())}) | dev {len(dv)} | eval {len(ev)}")

    tok = AutoTokenizer.from_pretrained(a.model)
    enc = lambda df: encode_head_tail(tok, df.text, a.max_len, a.head)
    ds_tr, ds_dv, ds_ev = DS(enc(tr), tr.label.values), DS(enc(dv), dv.label.values), DS(enc(ev), ev.label.values)

    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2)
    if a.freeze_emb == 1 or (a.freeze_emb == -1 and "large" in a.model):
        model.get_input_embeddings().weight.requires_grad_(False)
        print("froze word embeddings:", model.get_input_embeddings().weight.numel(), "params")
    pos = tr.label.mean()
    class_weights = torch.tensor([0.5 / (1 - pos), 0.5 / pos], dtype=torch.float)

    def metrics(p):
        prob = softmax_pos(p.predictions)
        t, f = best_threshold(p.label_ids, prob)
        return {"f1_pos@0.5": f1_pos(p.label_ids, (prob >= 0.5).astype(int)), "f1_pos_best": f, "best_t": t}

    args = TrainingArguments(
        output_dir=str(out / "ckpt"),
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=a.bs * 2,
        gradient_accumulation_steps=a.grad_accum,
        warmup_ratio=0.1,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        fp16=torch.cuda.is_available(),
        gradient_checkpointing="large" in a.model,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=0,
        seed=a.seed,
    )
    trainer = WeightedTrainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_dv,
                              data_collator=collate(tok), compute_metrics=metrics,
                              class_weights=class_weights)
    keep = KeepBest()
    trainer.add_callback(keep)
    trainer.train()
    if keep.state is not None:
        trainer.model.load_state_dict(keep.state)
        print(f"restored best dev weights ({keep.metric}={keep.best:.4f})")

    p_dev = softmax_pos(trainer.predict(ds_dv).predictions)
    p_ev = softmax_pos(trainer.predict(ds_ev).predictions)
    t, _ = best_threshold(dv.label.values, p_dev)
    res = {"args": vars(a), "threshold": t,
           "dev": report(dv, p_dev, t, "DEV"), "eval": report(ev, p_ev, t, "EVAL (held-out)")}

    trainer.save_model(str(out / "model"))
    tok.save_pretrained(str(out / "model"))
    save_json(res, out / "results.json")
    save_json({"threshold": t, "max_len": a.max_len, "head": a.head}, out / "model" / "inference.json")
    if (d / "debiaser.json").exists():  # predict.py re-applies the same debiasing to test data
        import shutil
        shutil.copy(d / "debiaser.json", out / "model" / "debiaser.json")
    # Keep probabilities for ensembling / error analysis.
    pd.DataFrame({"id": dv.id, "source": dv.source, "label": dv.label, "prob": p_dev}).to_csv(out / "dev_probs.csv", index=False)
    pd.DataFrame({"id": ev.id, "source": ev.source, "label": ev.label, "prob": p_ev}).to_csv(out / "eval_probs.csv", index=False)
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
