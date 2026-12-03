"""One chart style for every notebook: thin marks, recessive grid, fixed colour order.

Colours are the validated reference palette (colour-blind safe for the first 3 slots on any
chart type). Use them in this order and never cycle; single-series charts use SERIES[0].
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2 = "#191919", "#666666"  # primary / secondary text
GRID, AXIS, NEUTRAL = "#e7e7e7", "#c2c2c2", "#9c9c9c"


LATIN_FONTS = ["Segoe UI", "Helvetica", "Arial"]
CJK_FONTS = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "Noto Sans TC"]  # for 中文 labels


def _font_family() -> list[str]:
    """First installed Latin font + first installed Traditional Chinese font. An explicit list is
    needed: matplotlib only falls back per character between fonts named in font.family."""
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    picks = [next((f for f in group if f in installed), None) for group in (LATIN_FONTS, CJK_FONTS)]
    return [f for f in picks if f] + ["DejaVu Sans"]


def use_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": _font_family(),
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelcolor": INK_2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.major.size": 0, "ytick.major.size": 0, "text.color": INK,
        "lines.linewidth": 2.0, "lines.markersize": 6, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def label_end(ax, x, y, text, color=INK_2, dx=4) -> None:
    """Direct label at the end of a line (text in ink, not in the series colour)."""
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", va="center",
                color=color, fontsize=9)


def label_ends(ax, items, min_gap_frac: float = 0.06, dx: int = 4) -> None:
    """Direct labels for several line ends, nudged apart vertically so they never overlap.

    items: list of (x, y, text) in data coordinates.
    """
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    shifted = mpl.transforms.offset_copy(ax.transData, fig=ax.figure, x=dx, y=0, units="points")
    placed: list[float] = []
    for x, y, text in sorted(items, key=lambda t: t[1]):
        y_lab = max(y, placed[-1] + gap) if placed else y
        placed.append(y_lab)
        ax.text(x, y_lab, text, transform=shifted, va="center", ha="left", color=INK_2, fontsize=9,
                clip_on=False)


def pct_axis(ax, axis: str = "y", decimals: int = 0) -> None:
    fmt = mpl.ticker.PercentFormatter(xmax=1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def plain_log_axis(ax, axis: str = "x") -> None:
    """Log axis with 1, 10, 100 instead of 10^0, 10^1, 10^2."""
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def thousands_axis(ax, axis: str = "y") -> None:
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k" if abs(v) >= 1000 else f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def legend_above(ax, ncols: int = 3) -> None:
    """Legend in one row between the title and the plot, so it never sits on the data."""
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=ncols, borderaxespad=0.2,
              handlelength=1.6, columnspacing=1.4)


def save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.show()
