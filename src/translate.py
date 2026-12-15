"""C3: build a pseudo-surprise-language benchmark by machine-translating the held-out eval set.

The official test set contains unannounced ("surprise") Slavic language(s). To estimate how each
system transfers, we translate eval.jsonl (Polish MIPD + English MALINT/MultiDis) into other Slavic
languages with NLLB-200 and evaluate every model zero-shot (src/eval_model.py).
Translation also destroys byte-level outlet artefacts (encoding errors, exact boilerplate strings),
so it doubles as a test of shortcut reliance.

To bound cost, each document is truncated to its first --max_chars characters (models mostly see the
beginning anyway), split into sentences and translated sentence by sentence (greedy decoding).

Usage:
  python src/translate.py --langs slk_Latn rus_Cyrl              # -> data/pseudo_surprise/<lang>/eval.jsonl
  python src/translate.py --langs ces_Latn ukr_Cyrl bul_Cyrl --limit 300
  python src/translate.py --input data/processed_debiased/train.jsonl --out data/mt_train --limit 3000
  python src/translate.py --mt_model facebook/m2m100_418M --mt_revision refs/pr/27 --out data/pseudo_surprise_m2m
The output keeps the input file name: data/<out>/<lang>/<input name>.
NLLB codes: slk_Latn ces_Latn rus_Cyrl ukr_Cyrl bul_Cyrl hrv_Latn slv_Latn srp_Cyrl mkd_Cyrl bel_Cyrl
"""
import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import read_jsonl

SRC_CODE = {"pl": "pol_Latn", "en": "eng_Latn"}
# M2M100 uses ISO-639-1 codes; output folders keep the NLLB-style names for both systems.
M2M_CODE = {"pol_Latn": "pl", "eng_Latn": "en", "slk_Latn": "sk", "rus_Cyrl": "ru", "ces_Latn": "cs",
            "ukr_Cyrl": "uk", "bul_Cyrl": "bg", "hrv_Latn": "hr", "slv_Latn": "sl", "srp_Cyrl": "sr",
            "mkd_Cyrl": "mk", "bel_Cyrl": "be"}
SENT = re.compile(r'(?<=[.!?…])\s+|\n+')


def sentences(text: str, max_chars: int):
    out, n = [], 0
    for s in SENT.split(text.replace('" "', '"\n"')):
        s = s.strip()
        if not s:
            continue
        if n + len(s) > max_chars and out:
            break
        out.append(s[:600])
        n += len(s)
    return out


@torch.no_grad()
def translate_batch(tok, model, sents, src, tgt, dev, bs):
    m2m = "m2m100" in model.config._name_or_path.lower()  # NLLB is also model_type m2m_100
    tok.src_lang = M2M_CODE[src] if m2m else src
    bos = tok.get_lang_id(M2M_CODE[tgt]) if m2m else tok.convert_tokens_to_ids(tgt)
    out = [None] * len(sents)
    order = sorted(range(len(sents)), key=lambda i: len(sents[i]))
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        enc = tok([sents[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=200).to(dev)
        gen = model.generate(**enc, forced_bos_token_id=bos,
                             max_new_tokens=256, num_beams=1)
        for j, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[j] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/eval.jsonl")
    ap.add_argument("--out", default="data/pseudo_surprise")
    ap.add_argument("--langs", nargs="+", default=["slk_Latn", "rus_Cyrl"])
    ap.add_argument("--mt_model", default="facebook/nllb-200-distilled-600M")
    # main ships only pytorch_model.bin (blocked by transformers for torch<2.6); the official
    # Hugging Face SFconvertbot PR holds the same weights as safetensors.
    ap.add_argument("--mt_revision", default="refs/pr/45")
    ap.add_argument("--max_chars", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="translate only N docs (stratified by source)")
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0, help="seed for the --limit sample")
    a = ap.parse_args()

    df = read_jsonl(a.input)
    if a.limit:
        df = df.groupby("source", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max(1, a.limit * len(g) // len(df))), random_state=a.seed))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.mt_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        a.mt_model, revision=a.mt_revision, use_safetensors=True,
        dtype=torch.float16 if dev == "cuda" else None).to(dev).eval()

    for tgt in a.langs:
        out_path = Path(a.out) / tgt / Path(a.input).name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for lang, g in df.groupby("lang"):
            sents, owner = [], []
            for i, t in enumerate(g.text):
                ss = sentences(t, a.max_chars)
                sents += ss
                owner += [i] * len(ss)
            print(f"[{tgt}] {lang}: {len(g)} docs, {len(sents)} sentences", flush=True)
            tr = translate_batch(tok, model, sents, SRC_CODE[lang], tgt, dev, a.bs)
            docs = [[] for _ in range(len(g))]
            for o, t in zip(owner, tr):
                docs[o].append(t)
            for r, parts in zip(g.to_dict("records"), docs):
                rows.append({**r, "id": f"{r['id']}_{tgt}", "text": " ".join(parts), "lang": tgt,
                             "source": f"{r['source']}->{tgt[:3]}", "orig_lang": lang})
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} docs to {out_path}", flush=True)


if __name__ == "__main__":
    main()
