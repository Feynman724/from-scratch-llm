"""
Shared editorial plotting theme matching https://blog.oppenheimer123.xyz/assets/style.css
Palette tokens extracted directly from the live blog stylesheet:
  --bg:#FAF8F3  --card:#FFFDF9  --paper:#F4F1E9
  --ink:#202124 --ink-2:#3C4043 --ink-3:#5F6368
  --line:#E6E2D8
  --c1:#2A78D6  --c2:#EB6834  --c3:#1BAF7A  --c0:#9AA0A6
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BLOG_COLORS = {
    "bg": "#FAF8F3",
    "card": "#FFFDF9",
    "paper": "#F4F1E9",
    "ink": "#202124",
    "ink2": "#3C4043",
    "ink3": "#5F6368",
    "line": "#E6E2D8",
    "c1": "#2A78D6",     # Cobalt blue (primary / modern / flagship)
    "c2": "#EB6834",     # Vermilion orange (accent / Muon / highlight)
    "c3": "#1BAF7A",     # Emerald green (secondary / QK-Norm / positive)
    "c4": "#7C5CDB",     # Muted editorial violet (4th series)
    "c5": "#D99B26",     # Warm ochre gold (5th series)
    "c0": "#9AA0A6",     # Neutral grey (baseline / reference)
    "c0_soft": "#E8EAED",
    "danger": "#D93025", # Failure / spike
}


def apply_blog_theme():
    # Pick best available CJK + clean sans fonts on macOS / Linux
    available = {f.name for f in font_manager.fontManager.ttflist}
    sans_candidates = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "Heiti TC",
        "STHeiti",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    chosen_fonts = [f for f in sans_candidates if f in available]
    if "DejaVu Sans" not in chosen_fonts:
        chosen_fonts.append("DejaVu Sans")

    plt.rcParams.update({
        "figure.facecolor": BLOG_COLORS["bg"],
        "axes.facecolor": BLOG_COLORS["card"],
        "savefig.facecolor": BLOG_COLORS["bg"],
        "savefig.edgecolor": "none",
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.22,
        "font.family": "sans-serif",
        "font.sans-serif": chosen_fonts,
        "axes.unicode_minus": False,
        "text.color": BLOG_COLORS["ink"],
        "axes.labelcolor": BLOG_COLORS["ink2"],
        "axes.edgecolor": BLOG_COLORS["line"],
        "axes.linewidth": 1.0,
        "axes.titlesize": 12.5,
        "axes.titleweight": "semibold",
        "axes.titlepad": 12,
        "axes.labelsize": 10.5,
        "xtick.color": BLOG_COLORS["ink3"],
        "ytick.color": BLOG_COLORS["ink3"],
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "grid.color": BLOG_COLORS["line"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.75,
        "grid.alpha": 0.85,
        "legend.facecolor": BLOG_COLORS["card"],
        "legend.edgecolor": BLOG_COLORS["line"],
        "legend.framealpha": 0.94,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def style_ax(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BLOG_COLORS["line"])
    ax.spines["bottom"].set_color(BLOG_COLORS["line"])
    ax.tick_params(length=4, width=0.8, color=BLOG_COLORS["line"])
