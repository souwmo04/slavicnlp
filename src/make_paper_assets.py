"""Build the paper's figures (PDF) and LaTeX tables from the saved results files.

    python src/make_paper_assets.py      -> paper/figures/*.pdf, paper/tables/*.tex

Every number is read from runs/*/ and results/significance.json, so the assets can be rebuilt after any change.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS, OUT = ROOT / "runs", ROOT / "paper"
SEEDS = [42, 1, 2]
SPLITS = [  # (column label, file, key)
    ("EN+PL", "results.json", None),
    ("sk NLLB", "pseudo_results.json", "slk_Latn/headtail"),
    ("ru NLLB", "pseudo_results.json", "rus_Cyrl/headtail"),
    ("sk M2M", "m2m_results.json", "slk_Latn/headtail"),
    ("ru M2M", "m2m_results.json", "rus_Cyrl/headtail"),
    ("cs", "unseen_results.json", "ces_Latn/headtail"),
    ("uk", "unseen_results.json", "ukr_Cyrl/headtail"),
    ("bg", "unseen_results.json", "bul_Cyrl/headtail"),
]
ENS_KEYS = ["eval", "pseudo_slk_Latn", "pseudo_rus_Cyrl", "m2m_slk_Latn", "m2m_rus_Cyrl",
            "unseen_ces_Latn", "unseen_ukr_Cyrl", "unseen_bul_Cyrl"]
LLM_KEYS = ["eval", "slk_Latn", "rus_Cyrl", "m2m_slk_Latn", "m2m_rus_Cyrl", "ces_Latn", "ukr_Cyrl", "bul_Cyrl"]
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def run_scores(run_dir):
    out = []
    for _, f, key in SPLITS:
        r = load(run_dir / f)
        out.append(r["eval"]["ALL"]["F1"] if key is None else r[key]["ALL"]["F1"])
    return np.array(out)


def config(name, seeds=SEEDS):
    m = np.array([run_scores(RUNS / f"{name}-s{s}") for s in seeds if (RUNS / f"{name}-s{s}").exists()])
    return m.mean(0), m.std(0), len(m)


def ensemble(name):
    r = load(RUNS / name / "ensemble_results.json")
    return np.array([r[k]["ALL"]["F1"] for k in ENS_KEYS])


def single(run):
    return run_scores(RUNS / run)


def llm():
    r = load(RUNS / "llm-qwen3.5-4b" / "llm_results.json")
    return np.array([r[f"{k}/tuned"]["ALL"]["F1"] if isinstance(r[f"{k}/tuned"], dict) and "ALL" in r[f"{k}/tuned"]
                     else r[f"{k}/tuned"]["F1"] for k in LLM_KEYS])


def style():
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})


# ---------------------------------------------------------------------------------------------- tables
def fmt_row(label, vals, best):
    cells = [(f"\\textbf{{{v*100:.1f}}}" if b else f"{v*100:.1f}") for v, b in zip(vals, best)]
    return f"{label} & " + " & ".join(cells) + r" \\"


def table_main():
    rows = [("TF-IDF + LogReg", single("tfidf"), "b"),
            ("Qwen3.5-4B zero-shot", llm(), "b"),
            ("XLM-R base", config("r1-xlmr-base")[0], "m"),
            ("\\quad + debias. + manip. head + TT", config("r5b-imtl-deb-manip-tt")[0], "m"),
            ("XLM-R large + manip. + TT (R7)", config("r7-imtl-large-manip-rawtt")[0], "m"),
            ("\\quad + translation consistency (R8)", config("r8-tct-large-rawtt")[0], "m"),
            ("Ensemble R7 (3 seeds)", ensemble("ens-r7-prob"), "e"),
            ("Ensemble R8 (3 seeds)", ensemble("ens-r8-prob"), "e")]
    best = np.max([r[1] for r in rows], axis=0)
    lines = [r"\begin{table*}[t]", r"\centering\small", r"\resizebox{\textwidth}{!}{\begin{tabular}{l|c|cc|cc|ccc}", r"\toprule",
             r" & \multicolumn{1}{c|}{original} & \multicolumn{2}{c|}{NLLB (seen MT)} & "
             r"\multicolumn{2}{c|}{M2M100 (unseen MT)} & \multicolumn{3}{c}{unseen languages (NLLB)} \\",
             "System & " + " & ".join(s[0] for s in SPLITS) + r" \\", r"\midrule"]
    prev = None
    for label, vals, grp in rows:
        if prev and grp != prev:
            lines.append(r"\midrule")
        lines.append(fmt_row(label, vals, np.isclose(vals, best)))
        prev = grp
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{F1 of the disinformation class on our held-out evaluation set (2,520 documents) and its "
              r"machine translations. Encoder rows are means over 3 seeds; thresholds are tuned on dev and frozen. "
              r"TT = translate-train (NLLB Slovak/Russian copies of 3,000 training documents).}",
              r"\label{tab:main}", r"\end{table*}"]
    return "\n".join(lines)


def table_sig():
    sig = load(ROOT / "results" / "significance.json")
    comps = [("translate-train (base)", "translate-train base (R5b vs R4b)"),
             ("large + TT vs base", "large+TT vs base (R7 vs R1)"),
             ("translation consistency", "translation consistency (R8 vs R7)")]
    split_names = ["eval", "slk (NLLB)", "rus (NLLB)", "slk (M2M)", "rus (M2M)",
                   "ces (unseen)", "ukr (unseen)", "bul (unseen)"]
    lines = [r"\begin{table}[t]", r"\centering\small\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\columnwidth}{!}{\begin{tabular}{l" + "r" * len(split_names) + "}", r"\toprule",
             "$\\Delta$F1 & " + " & ".join(s[0] for s in SPLITS) + r" \\", r"\midrule"]
    for label, comp in comps:
        cells = []
        for sp in split_names:
            r = next(x for x in sig if x["comparison"] == comp and x["split"] == sp)
            star = "$^{***}$" if r["p"] < 0.001 else "$^{**}$" if r["p"] < 0.01 else "$^{*}$" if r["p"] < 0.05 else ""
            d = r["delta_F1"] * 100
            cells.append(f"{0.0 if abs(d) < 0.05 else d:+.1f}{star}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{Paired bootstrap tests (2,000 resamples, averaged over 3 seeds per system). "
              r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}", r"\label{tab:sig}", r"\end{table}"]
    return "\n".join(lines)


def table_ablation():
    """Component ladder (each row adds one change) + TCT loss ablation. Columns are split-group means."""
    groups = [("EN+PL", [0]), ("NLLB", [1, 2]), ("M2M", [3, 4]), ("unseen", [5, 6, 7])]

    def cells(name):
        if not any((RUNS / f"{name}-s{s}" / "unseen_results.json").exists() for s in SEEDS):
            return ["--"] * len(groups), 0
        m, _, n = config(name, [s for s in SEEDS if (RUNS / f"{name}-s{s}" / "unseen_results.json").exists()])
        return [f"{m[idx].mean() * 100:.1f}" for _, idx in groups], n

    ladder = [("XLM-R base, raw text", "r1-xlmr-base"),
              ("+ debiasing + manip. head", "r4b-imtl-deb-manip"),
              ("+ translate-train", "r5b-imtl-deb-manip-tt"),
              ("$\\rightarrow$ XLM-R large", "r6-imtl-large-manip-tt"),
              ("$\\rightarrow$ raw text (R7)", "r7-imtl-large-manip-rawtt"),
              ("+ consistency (R8)", "r8-tct-large-rawtt")]
    tct = [("R8: KL + cosine", "r8-tct-large-rawtt"),
           ("KL only", "r8a-kl"),
           ("cosine only", "r8b-cos"),
           ("paired batches, no loss", "r8c-pair"),
           ("no pairing (= R7)", "r7-imtl-large-manip-rawtt")]
    lines = [r"\begin{table}[t]", r"\centering\small\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{lcccc}", r"\toprule",
             "Configuration & " + " & ".join(g for g, _ in groups) + r" \\", r"\midrule",
             r"\multicolumn{5}{l}{\textit{(a) cumulative changes}} \\"]
    for label, name in ladder:
        c, _ = cells(name)
        lines.append(f"{label} & " + " & ".join(c) + r" \\")
    lines += [r"\midrule", r"\multicolumn{5}{l}{\textit{(b) consistency loss (XLM-R large)}} \\"]
    for label, name in tct:
        c, _ = cells(name)
        lines.append(f"{label} & " + " & ".join(c) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Ablations (F1, mean of 3 seeds). NLLB, M2M and unseen are averages over sk/ru, sk/ru and "
              r"cs/uk/bg (Table~\ref{tab:main}). In (a) each row changes one thing relative to the row above.}",
              r"\label{tab:ablation}", r"\end{table}"]
    return "\n".join(lines)


def table_runs():
    return "\n".join([
        r"\begin{table}[t]", r"\centering\small\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{clcccc}", r"\toprule",
        r"Run & System & EN & PL & SK & RU \\", r"\midrule",
        r"1 & Ensemble R8 & -- & -- & -- & -- \\",
        r"2 & Ensemble R7 & -- & -- & -- & -- \\",
        r"3 & Ensemble R7+R8 & -- & -- & -- & -- \\",
        r"4 & Ensemble R6 (debiased) & -- & -- & -- & -- \\",
        r"5 & XLM-R base & -- & -- & -- & -- \\",
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Official test results (F1, disinformation class). To be filled in when results are released.}",
        r"\label{tab:test}", r"\end{table}"])


# ---------------------------------------------------------------------------------------------- figures
def fig_datasize():
    fracs = [0, 25, 50, 100]
    names = ["r4b-imtl-deb-manip", "r5b-tt25", "r5b-tt50", "r5b-imtl-deb-manip-tt"]
    M = np.array([config(n)[0] for n in names]) * 100  # 4 x 8
    series = [("original (EN+PL)", M[:, 0], INK2),
              ("NLLB sk/ru", M[:, 1:3].mean(1), BLUE),
              ("M2M sk/ru", M[:, 3:5].mean(1), ORANGE),
              ("unseen cs/uk/bg", M[:, 5:8].mean(1), AQUA)]
    fig, ax = plt.subplots(figsize=(3.1, 2.1))
    ends = sorted(((y[-1], label) for label, y, _ in series), reverse=True)
    placed, gap = {}, 0.9  # push end labels apart so they never overlap
    for i, (v, label) in enumerate(ends):
        placed[label] = v if i == 0 else min(v, placed[ends[i - 1][1]] - gap)
    for label, y, c in series:
        ax.plot(fracs, y, color=c, lw=1.6, marker="o", ms=4)
        ax.annotate(label, (100, y[-1]), xytext=(104, placed[label]), textcoords="data", va="center",
                    fontsize=7, color=INK, annotation_clip=False)
    ax.set_xticks(fracs, [f"{f}%" for f in fracs])
    ax.set_xlabel("translated training data used")
    ax.set_ylabel("F1 (%)")
    ax.set_xlim(-5, 100)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "figures" / "datasize.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figures" / "datasize.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def fig_consistency():
    r7, s7, _ = config("r7-imtl-large-manip-rawtt")
    r8, s8, _ = config("r8-tct-large-rawtt")
    sig = {x["split"]: x["p"] for x in load(ROOT / "results" / "significance.json")
           if x["comparison"] == "translation consistency (R8 vs R7)"}
    split_names = ["eval", "slk (NLLB)", "rus (NLLB)", "slk (M2M)", "rus (M2M)",
                   "ces (unseen)", "ukr (unseen)", "bul (unseen)"]
    labels = [s[0] for s in SPLITS]
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    for yi, a, b in zip(y, r7 * 100, r8 * 100):
        ax.plot([a, b], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter(r7 * 100, y, s=26, color=BLUE, label="R7 (translate-train)", zorder=2, edgecolor="white", lw=1)
    ax.scatter(r8 * 100, y, s=26, color=ORANGE, label="R8 (+ consistency)", zorder=3, edgecolor="white", lw=1)
    for yi, sp, a, b in zip(y, split_names, r7 * 100, r8 * 100):
        p = sig[sp]
        star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        if star:
            ax.annotate(star, (max(a, b), yi), xytext=(4, -1), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel("F1 (%), mean of 3 seeds")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=6.5, frameon=False)
    fig.savefig(OUT / "figures" / "consistency.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figures" / "consistency.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    style()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    for name, fn in (("main", table_main), ("significance", table_sig), ("test_runs", table_runs),
                     ("ablation", table_ablation)):
        (OUT / "tables" / f"{name}.tex").write_text(fn() + "\n", encoding="utf-8")
    fig_datasize()
    fig_consistency()
    print("wrote", sorted(str(p.relative_to(ROOT)) for p in OUT.rglob("*.*")))


if __name__ == "__main__":
    main()
