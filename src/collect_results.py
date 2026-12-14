"""Collect every run's metrics into results/runs.json and results/main_table.md.

Reads runs/*/results.json (+ chunk_results.json, pseudo_results.json when present)
and runs/tfidf/results.json. Only metrics are copied: no text, no model weights.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "results"


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f1(block, key):
    return block.get(key, {}).get("F1") if block else None


def pseudo_by_lang(pr):
    """Aggregate pseudo-surprise per target language from per-source entries."""
    if not pr:
        return {}
    out = {}
    res = pr.get("headtail", pr)
    for split, block in res.items():
        if not isinstance(block, dict):
            continue
        lang = "slk" if "slk" in split else "rus" if "rus" in split else split
        out[lang] = block.get("ALL", {}).get("F1")
    return out


def main():
    rows = {}
    for d in sorted(RUNS.iterdir()):
        r = load(d / "results.json")
        if not r:
            continue
        row = {
            "threshold": r.get("threshold"),
            "dev": f1(r.get("dev"), "ALL"),
            "eval": {k: v["F1"] for k, v in r.get("eval", {}).items()},
        }
        if "fusion" in r:
            row["fusion"] = {"alpha": r["fusion"]["alpha"],
                             "eval": {k: v["F1"] for k, v in r["fusion"]["eval"].items()}}
        c = load(d / "chunk_results.json")
        if c:
            row["chunk"] = c
        p = load(d / "pseudo_results.json")
        if p:
            row["pseudo"] = p
        rows[d.name] = row
    OUT.mkdir(exist_ok=True)
    (OUT / "runs.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    cols = ["ALL", "MIPD", "MALINT", "MultiDis"]
    lines = ["| run | dev F1 | " + " | ".join(f"eval {c}" for c in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for name, row in rows.items():
        ev = row["eval"]
        cells = [f"{ev[c]:.3f}" if c in ev else "–" for c in cols]
        dev = f"{row['dev']:.3f}" if row["dev"] is not None else "–"
        lines.append(f"| {name} | {dev} | " + " | ".join(cells) + " |")
    (OUT / "main_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
