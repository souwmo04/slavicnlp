"""Zero-shot instruction-tuned LLM baseline.

The model reads one article and answers Yes/No to "Is this disinformation?". The score is
P(Yes) / (P(Yes) + P(No)) at the first answer token, so we can report F1 both at 0.5 (true zero-shot)
and at a threshold tuned on a dev subsample (same protocol as the fine-tuned models). No training.

Usage:
  python src/llm_baseline.py --model Qwen/Qwen2.5-3B-Instruct --out runs/llm-qwen3b \
      --splits data/processed/eval.jsonl data/pseudo_surprise/slk_Latn/eval.jsonl ...
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import best_threshold, read_jsonl, report, save_json

PROMPT = ("You are a fact-checking expert. Read the news article below (it may be in any language) and "
          "decide whether it is disinformation: false or misleading content, or content that uses "
          "manipulation techniques to deceive readers.\n\nArticle:\n{text}\n\n"
          "Is this article disinformation? Answer with only Yes or No.")


def build(tok, text, max_doc_tokens):
    ids = tok(text, add_special_tokens=False).input_ids[:max_doc_tokens]
    msg = [{"role": "user", "content": PROMPT.format(text=tok.decode(ids))}]
    # enable_thinking=False: Qwen3/3.5 answer directly (ignored by templates without a thinking mode)
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def score(model, tok, texts, bs, max_doc_tokens, yes_ids, no_ids):
    out = []
    for i in range(0, len(texts), bs):
        prompts = [build(tok, t, max_doc_tokens) for t in texts[i:i + bs]]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, -1)
        y = torch.logsumexp(lp[:, yes_ids], -1)
        n = torch.logsumexp(lp[:, no_ids], -1)
        out.extend(torch.sigmoid(y - n).tolist())
        if (i // bs) % 50 == 0:
            print(f"  {i + len(prompts)}/{len(texts)}", flush=True)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="data/processed/dev.jsonl")
    ap.add_argument("--dev_n", type=int, default=1000, help="dev subsample for threshold tuning")
    ap.add_argument("--splits", nargs="+", default=["data/processed/eval.jsonl"])
    ap.add_argument("--limit", type=int, default=0, help="score only the first N docs (smoke test)")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max_doc_tokens", type=int, default=768)
    ap.add_argument("--load_8bit", action="store_true", help="bitsandbytes int8 weights (4B on 8 GB GPU)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if a.device == "cuda" else torch.float32
    kw = {"dtype": dtype}
    if a.load_8bit:
        kw.update(quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map={"": 0})
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    except ValueError:  # multimodal checkpoints (e.g. Qwen3.5) register only the image-text class
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(a.model, **kw)
    if not a.load_8bit:
        model = model.to(a.device)
    model.eval()
    print("loaded", type(model).__name__, f"{torch.cuda.memory_allocated() / 1e9:.1f} GB" if a.device == "cuda" else "")
    ids = lambda words: sorted({tok(w, add_special_tokens=False).input_ids[0] for w in words})
    yes_ids, no_ids = ids(["Yes", " Yes", "yes"]), ids(["No", " No", "no"])

    def run(path, n=0):
        df = read_jsonl(path)
        if n:
            df = df.sample(n=min(n, len(df)), random_state=0) if n > 100 else df.head(n)
        df = df.reset_index(drop=True)
        prob = score(model, tok, df.text.tolist(), a.bs, a.max_doc_tokens, yes_ids, no_ids)
        return df, prob

    dev, dprob = run(a.dev, a.limit or a.dev_n)
    thr, _ = best_threshold(dev.label.values, dprob)
    res = {"model": a.model, "threshold": thr, "dev": report(dev, dprob, thr, "dev (tuned)")}
    for s in a.splits:
        df, prob = run(s, a.limit)
        name = s.replace("\\", "/").split("/")[-2]
        name = "eval" if name.startswith("processed") else name
        if "pseudo_surprise_m2m" in s.replace("\\", "/"):
            name = "m2m_" + name  # same language dirs as the NLLB splits
        res[f"{name}/zero_shot_0.5"] = report(df, prob, 0.5, f"{name} @0.5")
        res[f"{name}/tuned"] = report(df, prob, thr, f"{name} @dev-thr")
        pd.DataFrame({"id": df.id, "source": df.source, "label": df.label, "prob": prob}) \
            .to_csv(out / f"{name}_probs.csv", index=False)
    save_json(res, out / "llm_results.json")
    print("saved", out / "llm_results.json")


if __name__ == "__main__":
    main()
