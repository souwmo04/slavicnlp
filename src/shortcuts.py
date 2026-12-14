"""Novelty 1: outlet-shortcut analysis and source-blind text debiasing.

Observation: MIPD articles carry signals of *where* an article was scraped from, which correlate
strongly with the label but say nothing about whether the content is disinformation:
  * outlet / author names appended to titles ("... - Strona Życia": 34/34 disinformation),
  * site boilerplate footers repeated across hundreds of articles,
  * scraper-specific encoding corruption ("moŋe byæ" for "może być").
A classifier can score well by recognising outlets, which will not transfer to unseen outlets or to the
surprise test language.

TextDebiaser removes these signals in a language-agnostic way:
  1. strip a short " - Outlet" / " | Outlet" suffix from the title,
  2. drop boilerplate sentences, defined as any sentence found in >= min_docs *training* documents
     (learned from train only, so no test leakage),
  3. repair common cp1250 / latin-1 mojibake.

Probe experiments (python src/shortcuts.py) train the TF-IDF model on different *views* of each
document. If a view that holds only boilerplate or the title suffix still scores well, the dataset contains a
shortcut. Results are written to results/shortcut_probes.json.

Usage:
  python src/shortcuts.py                      # run probes
  python src/shortcuts.py --write_debiased     # also write data/processed_debiased/{train,dev,eval}.jsonl
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import best_threshold, f1_pos, read_jsonl, save_json

MOJIBAKE = str.maketrans({"ŋ": "ż", "æ": "ć", "¿": "ż", "³": "ł", "¹": "ą", "ê": "ę", "¦": "Ś",
                          "¥": "Ą", "œ": "ś", "Ÿ": "ź", "ñ": "ń", "£": "Ł", "Œ": "Ś"})
SENT_SPLIT = re.compile(r'(?<=[.!?…"”])\s+|\n+')
TITLE_RE = re.compile(r'^\s*"(.*?)"\s+"', re.S)
SUFFIX_RE = re.compile(r'\s[-–—|]\s[^-–—|]{2,40}$')


def _norm(s: str) -> str:
    return " ".join(s.strip().strip('"“”').split()).lower()


def split_sents(text: str):
    return [s for s in SENT_SPLIT.split(text) if s.strip()]


def strip_title_suffix(text: str) -> str:
    m = TITLE_RE.match(text)
    if m:
        title = SUFFIX_RE.sub("", m.group(1))
        return f'"{title}" "' + text[m.end():]
    first, nl, rest = text.partition("\n")  # MALINT style: title on first line
    if nl and len(first) < 300:
        return SUFFIX_RE.sub("", first) + nl + rest
    return text


class TextDebiaser:
    def __init__(self, min_docs: int = 8, min_len: int = 20):
        self.min_docs, self.min_len = min_docs, min_len
        self.boilerplate: set[str] = set()

    def fit(self, texts):
        df = Counter()
        for t in texts:
            df.update({_norm(s) for s in split_sents(t) if len(s.strip()) >= self.min_len})
        self.boilerplate = {s for s, c in df.items() if c >= self.min_docs}
        return self

    def is_boiler(self, s: str) -> bool:
        return _norm(s) in self.boilerplate

    def transform_one(self, text: str) -> str:
        text = strip_title_suffix(text.translate(MOJIBAKE))
        return " ".join(s for s in split_sents(text) if not self.is_boiler(s))

    def boiler_only(self, text: str) -> str:
        return " ".join(s for s in split_sents(text.translate(MOJIBAKE)) if self.is_boiler(s))

    def transform(self, texts):
        return [self.transform_one(t) for t in texts]

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"min_docs": self.min_docs, "min_len": self.min_len,
                   "boilerplate": sorted(self.boilerplate)},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False)

    @classmethod
    def load(cls, path):
        o = json.load(open(path, encoding="utf-8"))
        d = cls(o["min_docs"], o["min_len"])
        d.boilerplate = set(o["boilerplate"])
        return d


def title_suffix(text: str) -> str:
    m = TITLE_RE.match(text)
    title = m.group(1) if m else text.partition("\n")[0][:300]
    s = SUFFIX_RE.search(title)
    return s.group(0) if s else ""


def tfidf_probe(tr_x, tr_y, dv_x, dv_y, ev_x, ev_y, ev_src):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000, sublinear_tf=True),
        LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"))
    model.fit(tr_x, tr_y)
    t, f_dev = best_threshold(dv_y, model.predict_proba(dv_x)[:, 1])
    pred = (model.predict_proba(ev_x)[:, 1] >= t).astype(int)
    out = {"dev_F1": round(f_dev, 4), "eval_F1": round(f1_pos(ev_y, pred), 4)}
    for s in sorted(set(ev_src)):
        m = np.asarray(ev_src) == s
        out[f"eval_{s}"] = round(f1_pos(np.asarray(ev_y)[m], pred[m]), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--min_docs", type=int, default=8)
    ap.add_argument("--max_chars", type=int, default=6000)
    ap.add_argument("--write_debiased", action="store_true")
    ap.add_argument("--no_probes", action="store_true", help="only fit the debiaser / write data")
    a = ap.parse_args()
    d = Path(a.data)
    tr, dv, ev = (read_jsonl(d / f"{s}.jsonl") for s in ("train", "dev", "eval"))

    deb = TextDebiaser(min_docs=a.min_docs).fit(tr.text)
    print(f"boilerplate sentences learned from train: {len(deb.boilerplate)}")
    for name, df in [("train", tr), ("dev", dv), ("eval", ev)]:
        hit = df.text.map(lambda t: any(deb.is_boiler(s) for s in split_sents(t)))
        suf = df.text.map(title_suffix) != ""
        print(f"  {name}: docs with boilerplate {hit.mean():.1%}, with title suffix {suf.mean():.1%}")

    cut = lambda xs: [x[: a.max_chars] for x in xs]
    views = {
        "full_text (raw)": lambda df: cut(df.text),
        "debiased_text": lambda df: cut(deb.transform(df.text)),
        "title_suffix_only": lambda df: [title_suffix(t) or "<none>" for t in df.text],
        "boilerplate_only": lambda df: [deb.boiler_only(t) or "<none>" for t in df.text],
        "first_200_chars": lambda df: [t[:200] for t in df.text],
        "last_200_chars": lambda df: [t[-200:] for t in df.text],
    }
    res = {}
    for name, f in ({} if a.no_probes else views).items():
        res[name] = tfidf_probe(f(tr), tr.label, f(dv), dv.label, f(ev), ev.label, list(ev.source))
        print(f"{name:20s} " + "  ".join(f"{k}={v:.3f}" for k, v in res[name].items()), flush=True)
    if not a.no_probes:
        res["_meta"] = {"n_boilerplate": len(deb.boilerplate), "min_docs": a.min_docs}
        save_json(res, "results/shortcut_probes.json")

    out = Path("data/processed_debiased")
    deb.save(out / "debiaser.json")
    if a.write_debiased:
        for name, df in [("train", tr), ("dev", dv), ("eval", ev)]:
            df = df.assign(text=deb.transform(df.text))
            with open(out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
                for r in df.to_dict("records"):
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote debiased splits to {out}")


if __name__ == "__main__":
    main()
