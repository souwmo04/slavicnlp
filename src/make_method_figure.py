"""Method figure (Figure 1) with Flaticon icons -> paper/figures/method.pdf/png.

Icons: Freepik "lineal color" set from flaticon.com (free licence, attribution required:
"Icons made by Freepik from www.flaticon.com" -- see the paper's acknowledgements).
Icons are downloaded on first run into assets/icons/ (gitignored; not redistributed).
Usage: python -X utf8 src/make_method_figure.py
"""
import pathlib
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
ICON_DIR = ROOT / "assets" / "icons"
OUT = ROOT / "paper" / "figures"
ICONS = {  # name -> flaticon id
    "news": 2965879, "news2": 2537856, "translate": 3988114, "robot": 2814666,
    "scale": 1719305, "fake": 4410262, "shield": 1962508,
}
BLUE, ORANGE = "#257de0", "#f47230"
INK, GREY = "#111111", "#555555"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.2,
                     "mathtext.fontset": "dejavusans"})


def icon(name):
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    p = ICON_DIR / f"{name}.png"
    if not p.exists():
        i = str(ICONS[name])
        url = f"https://cdn-icons-png.flaticon.com/512/{i[:-3]}/{i}.png"
        urllib.request.urlretrieve(url, p)
    return Image.open(p).convert("RGBA")


def put(ax, name, x, y, zoom):
    """Place an icon at full resolution (imshow embeds all 512 px in the PDF; OffsetImage would
    resample it down to its on-page size at 72 dpi, which made the icons blurry)."""
    img = icon(name)
    w_in = zoom * img.width / 72                                  # on-page width in inches
    fig = ax.figure
    units_x = (ax.get_xlim()[1] - ax.get_xlim()[0]) / fig.get_figwidth()
    units_y = (ax.get_ylim()[1] - ax.get_ylim()[0]) / fig.get_figheight()
    hw, hh = w_in * units_x / 2, w_in * img.height / img.width * units_y / 2
    ax.imshow(img, extent=(x - hw, x + hw, y - hh, y + hh), zorder=4,
              interpolation="none", aspect="auto")


def label(ax, x, y, s, size=6.2, color=INK, weight="bold", **kw):
    ax.text(x, y, s, ha="center", va="top", fontsize=size, color=color,
            fontweight=weight, linespacing=1.15, zorder=5, **kw)


def arrow(ax, a, b, color=INK, ls="-", rad=0.0, lw=0.9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=lw,
                                 color=color, linestyle=ls, zorder=3,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def panel(ax, x, y, w, h, title, tint, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=tint, ec=edge, lw=0.8, zorder=1))
    ax.add_patch(FancyBboxPatch((x, y + h - 6.2), w, 6.2,
                                boxstyle="round,pad=0,rounding_size=1.6",
                                fc=edge, ec=edge, lw=0.8, zorder=1.5))
    ax.add_patch(plt.Rectangle((x, y + h - 6.2), w, 3, fc=edge, ec="none", zorder=1.6))
    ax.text(x + 2.5, y + h - 3.1, title, ha="left", va="center", fontsize=6.8,
            fontweight="bold", color="white", zorder=2)


def pill(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=1.4",
                                fc=fc, ec="none", zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=5.8, color="white",
            fontweight="bold", zorder=4)


def main():
    fig = plt.figure(figsize=(3.35, 3.25))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 97); ax.axis("off")

    # ---------------- (a) translate-train ----------------
    panel(ax, 1, 66, 98, 30, "(a) Translate-train data", "#eef5fd", BLUE)
    put(ax, "news", 16, 80.5, 0.034)
    label(ax, 16, 74.2, "Training article\n(EN / PL)")
    put(ax, "translate", 50, 82, 0.026)
    label(ax, 50, 77.0, "NLLB-200", size=5.8)
    label(ax, 50, 73.8, "label is copied", size=5.3, color=GREY, weight="normal")
    arrow(ax, (26, 80.5), (40.5, 80.5))
    arrow(ax, (59.5, 80.5), (74, 80.5))
    put(ax, "news2", 84, 80.5, 0.034)
    label(ax, 84, 74.2, "Translated copy\n(SK / RU / CS ...)")

    # ---------------- (b) consistency training ----------------
    panel(ax, 1, 9, 98, 55, "(b) Translation-consistency training (R8)", "#fff3ec", ORANGE)
    yo, yt = 48.5, 26.5            # rows: original / translation
    put(ax, "news", 10, yo + 1.5, 0.026)
    label(ax, 10, yo - 4.6, "Original", size=5.9)
    put(ax, "news2", 10, yt + 1.5, 0.026)
    label(ax, 10, yt - 4.6, "Translation", size=5.9)
    ax.text(10, 37.5, "same\nbatch", ha="center", va="center", fontsize=5.0,
            color=GREY, style="italic", zorder=5, linespacing=1.1)
    put(ax, "robot", 32, 40.0, 0.036)
    label(ax, 32, 32.1, "Shared\nXLM-R\nencoder", size=5.9)
    arrow(ax, (17, yo + 1), (25, 43.0), color=BLUE)
    arrow(ax, (17, yt + 2), (25, 36.5), color=ORANGE)
    pill(ax, 55, yo, 16, 6.4, r"$p_{\mathrm{orig}}$,  $h_{\mathrm{orig}}$", BLUE)
    pill(ax, 55, yt, 16, 6.4, r"$p_{\mathrm{trans}}$,  $h_{\mathrm{trans}}$", ORANGE)
    label(ax, 55, yo - 4.2, "dis. + manip. heads", size=4.9, color=GREY, weight="normal")
    label(ax, 55, yt - 4.2, "dis. + manip. heads", size=4.9, color=GREY, weight="normal")
    arrow(ax, (39, 43.5), (46.5, yo), color=BLUE)
    arrow(ax, (39, 36.0), (46.5, yt), color=ORANGE)
    # consistency box
    ax.add_patch(FancyBboxPatch((70, 21.5), 27.5, 32, boxstyle="round,pad=0,rounding_size=1.4",
                                fc="white", ec=GREY, lw=0.6, ls=(0, (2.5, 1.5)), zorder=2))
    put(ax, "scale", 83.75, 46.5, 0.024)
    label(ax, 83.75, 40.4, "Consistency\nloss", size=5.9)
    ax.text(83.75, 31.8, r"sym. KL$(p_{\mathrm{orig}}, p_{\mathrm{trans}})$" "\n"
            r"$+\,0.5\,(1-\cos(h_{\mathrm{orig}}, h_{\mathrm{trans}}))$",
            ha="center", va="top", fontsize=4.3, color=INK, zorder=5, linespacing=1.4)
    arrow(ax, (63, yo), (69.5, 45.0), color=GREY, ls=(0, (2, 1.4)), lw=0.8)
    arrow(ax, (63, yt), (69.5, 30.0), color=GREY, ls=(0, (2, 1.4)), lw=0.8)
    # gold labels + total loss
    put(ax, "fake", 8, 13.5, 0.020)
    put(ax, "shield", 15, 13.5, 0.018)
    ax.text(19.5, 13.5, "gold label", ha="left", va="center", fontsize=5.4,
            fontweight="bold", color=INK, zorder=5)
    ax.text(65, 13.5, r"$\mathcal{L} = \mathcal{L}_{\mathrm{CE}}^{\mathrm{dis}}"
            r" + 0.3\,\mathcal{L}_{\mathrm{BCE}}^{\mathrm{manip}}"
            r" + \mathcal{L}_{\mathrm{KL}} + 0.5\,\mathcal{L}_{\mathrm{cos}}$",
            ha="center", va="center", fontsize=5.8, color=INK, zorder=5)
    arrow(ax, (14, 4.2), (21, 4.2), color=INK)
    ax.text(22.5, 4.2, "forward pass", va="center", fontsize=5.4, color=INK)
    arrow(ax, (52, 4.2), (59, 4.2), color=GREY, ls=(0, (2, 1.4)), lw=0.8)
    ax.text(60.5, 4.2, "consistency loss", va="center", fontsize=5.4, color=INK)

    ax.set_xlim(0, 100); ax.set_ylim(0, 97)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "method.pdf")
    fig.savefig(OUT / "method.png", dpi=400)
    print("wrote", OUT / "method.pdf")


if __name__ == "__main__":
    main()
