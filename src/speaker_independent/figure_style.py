"""Visual style of the manuscript figures (palette, typography, panel helpers).

Taken over unchanged from the original figure scripts in src/figures/ so that the
speaker-independent figures are visually indistinguishable from the published ones.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

NAVY = "#183153"
PINK = "#F4B6C2"
BLUE = "#A9D6E5"
BLUE2 = "#7BAEC0"
BEIGE = "#D8B59C"
PURPLE = "#D9C8E2"
GRAY = "#607386"
GRID = "#E6EDF3"
WHITE = "#FFFFFF"
GREEN = "#C7E1D5"
PINK_LT = "#FAEEF1"
REGIMES = ["Within", "Cross", "Pooled", "LODO"]
RC = {"Within": PURPLE, "Cross": BEIGE, "Pooled": BLUE, "LODO": PINK}
CORPUS_COLORS = {"SAUDI": PINK, "YSED": BLUE, "ERDMA": BEIGE, "KEDAS": PURPLE}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11.1, "axes.titlesize": 13.0, "axes.titleweight": "bold",
    "axes.labelsize": 10.8, "axes.labelweight": "bold", "xtick.labelsize": 10.0, "ytick.labelsize": 10.0,
    "legend.fontsize": 9.6, "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def figure(height=14.8, height_ratios=(1.12, 1.02, 1.10), top=.955, hspace=.44):
    fig = plt.figure(figsize=(17.3, height))
    gs = GridSpec(3, 2, figure=fig, height_ratios=list(height_ratios), left=.088, right=.963, top=top, bottom=.070,
                  hspace=hspace, wspace=.29)
    return fig, gs


def title(ax, text, pad=12):
    ax.set_title(text, loc="left", pad=pad, color=NAVY, fontweight="bold")


def soften(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, lw=.8, alpha=.9)
    ax.set_axisbelow(True)


def labx(ax, text):
    ax.set_xlabel(text, fontweight="bold", color=NAVY)


def laby(ax, text):
    ax.set_ylabel(text, fontweight="bold", color=NAVY)


def soft_spines(ax):
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#C8D7E2")
    ax.tick_params(colors=NAVY)


def draw_heat(ax, mat, rows, cols, title_text, vmin=0, vmax=1, fmt=".3f", cmap=None):
    if cmap is None:
        cmap = LinearSegmentedColormap.from_list("sci", ["#F5F9FB", "#A9D6E5", "#D8B59C", "#F4B6C2"])
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, fontsize=10, fontweight="bold", color=NAVY)
    ax.set_yticks(range(len(rows)), rows, fontsize=10, fontweight="bold", color=NAVY)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=10.2, fontweight="bold",
                        color=NAVY)
    for k in np.arange(-.5, len(cols), 1):
        ax.axvline(k, color="white", lw=2)
    for k in np.arange(-.5, len(rows), 1):
        ax.axhline(k, color="white", lw=2)
    ax.tick_params(length=0)
    title(ax, title_text)
    return im


def dot_handles(items, marker="o", size=8):
    return [Line2D([], [], ls="none", marker=m if isinstance(m, str) else marker, markersize=size, color=c,
                   markeredgecolor=NAVY, markeredgewidth=.35, label=lab) for lab, c, m in items]


DISPLAY_NAMES = {"ERDMA": "ERD-MA"}      # corpus names as printed in figures (data keys stay unchanged)


def display_names(fig):
    """Replace internal corpus keys by their printed names in every text of a figure (titles, labels, ticks,
    legends, annotations), including fixed tick labels that matplotlib regenerates at draw time."""
    from matplotlib.text import Text

    def fix(t):
        for k, v in DISPLAY_NAMES.items():
            t = t.replace(k, v)
        return t

    fig.canvas.draw()                       # materialize tick labels before rewriting them
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            labels = [t.get_text() for t in axis.get_ticklabels()]
            if any(k in lab for lab in labels for k in DISPLAY_NAMES):
                axis.set_ticks(axis.get_ticklocs())
                axis.set_ticklabels([fix(lab) for lab in labels])
    for txt in fig.findobj(Text):
        t = txt.get_text()
        if any(k in t for k in DISPLAY_NAMES):
            txt.set_text(fix(t))


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    display_names(fig)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(out_dir / f"{name}.{ext}", dpi=350, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)
