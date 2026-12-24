"""Method figure: translation-consistency training (paper/figures/method.pdf and .png)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "paper" / "figures"
BLUE, ORANGE, INK, INK2, FILL, ENC = "#257de0", "#f47230", "#191919", "#666666", "#f4f4f4", "#e8f0fb"

plt.rcParams.update({"font.family": "serif", "font.size": 6.5, "mathtext.fontset": "stix", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.3, 2.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 74)
ax.axis("off")


def box(x, y, w, h, text, edge=INK2, face=FILL, color=INK, weight="normal", size=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                lw=0.9, edgecolor=edge, facecolor=face))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size, weight=weight)


def arrow(x1, y1, x2, y2, color=INK2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=7, lw=0.9,
                                 color=color, linestyle=ls, shrinkA=0, shrinkB=0))


# inputs
box(2, 60, 34, 10, "original document\n(EN / PL)", edge=BLUE)
box(64, 60, 34, 10, "NLLB translation\n(SK / RU)", edge=ORANGE)
arrow(36.8, 65, 63.2, 65)
ax.text(50, 66.6, "MT", ha="center", fontsize=6, color=INK2)

# shared encoder
box(2, 42, 96, 8, "shared encoder: XLM-R large (same weights)", face=ENC, edge=BLUE, weight="bold")
arrow(19, 59.2, 19, 50.8, color=BLUE)
arrow(81, 59.2, 81, 50.8, color=ORANGE)

# representations
box(4, 27, 30, 7, r"$h_{\mathrm{orig}}$ ([CLS])", edge=BLUE)
box(66, 27, 30, 7, r"$h_{\mathrm{trans}}$ ([CLS])", edge=ORANGE)
arrow(19, 41.2, 19, 34.8, color=BLUE)
arrow(81, 41.2, 81, 34.8, color=ORANGE)
arrow(34.8, 30.5, 65.2, 30.5, style="<|-|>", color=INK)
ax.text(50, 27.6, r"$1-\cos$", ha="center", va="top", fontsize=6.5, color=INK)

# heads / predictions
box(2, 10, 34, 9, r"$p_{\mathrm{orig}}$" + "\n(dis. + manip.)", edge=BLUE)
box(64, 10, 34, 9, r"$p_{\mathrm{trans}}$" + "\n(dis. + manip.)", edge=ORANGE)
arrow(19, 26.2, 19, 19.8, color=BLUE)
arrow(81, 26.2, 81, 19.8, color=ORANGE)
arrow(36.8, 14.5, 63.2, 14.5, style="<|-|>", color=INK)
ax.text(50, 11.6, "sym. KL", ha="center", va="top", fontsize=6.5, color=INK)

# loss line
ax.text(50, 2.5, r"$\mathcal{L}=\mathrm{CE}+0.3\,\mathrm{BCE}_{\mathrm{manip}}"
                 r"+1.0\,\mathrm{symKL}+0.5\,(1-\cos)$",
        ha="center", va="center", fontsize=6.5, color=INK)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "method.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT / "method.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
print("wrote", OUT / "method.pdf")
