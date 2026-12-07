"""The one figure style of the project: top-1 accuracy of every method, one panel per degradation level."""
import numpy as np

from .data import load_manifest

TITLES = {"val": "LISA validation split", "test": "LISA test split",
          "collected_val": "collected validation frames", "collected_test": "collected test frames"}
INK, SOFT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
# Colour is the method family.
GREY, BLUE, ORANGE, GREEN = "#52514e", "#2a78d6", "#eb6834", "#1baf7a"
FAMILIES = [("No restoration", GREY), ("Classical", BLUE), ("Learning-based", ORANGE),
            ("Learning-based, adapted to our camera", GREEN)]


def accuracy_bars(path, split, what, panels, clean, rows, note=""):
    """Horizontal bars with their 95% intervals.

    panels  (panel title, {method: (top1, ci_lo, ci_hi)}) per degradation level, fractions
    clean   top-1 on clean frames (fraction), drawn as the dotted reference
    rows    (method, label, colour) from top to bottom; methods without a result are left out
    note    extra words for the line under the title
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if any(r[0] in values for _, values in panels)]
    y = np.arange(len(rows))[::-1]
    width = max(7, 2.6 + (3.2 if len(panels) < 3 else 2.5) * len(panels))
    columns = 4 if width > 8 else 2  # legend columns; a narrow figure needs two rows
    legend = 0.3 if columns == 4 else 0.52  # inches kept free below the panels
    height = 1.3 + legend + 0.33 * len(rows)
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
    fig, axes = plt.subplots(1, len(panels), figsize=(width, height), sharey=True, facecolor=SURFACE, squeeze=False)
    for ax, (title, values) in zip(axes[0], panels):
        ax.set_facecolor(SURFACE)
        ax.axvline(100 * clean, color=MUTED, lw=1, ls=(0, (2, 3)))
        for pos, (method, _, colour) in zip(y, rows):
            if method in values:
                top1, lo, hi = (100 * v for v in values[method])
                ax.barh(pos, top1, height=0.62, color=colour)
                ax.plot([lo, hi], [pos, pos], color=INK, lw=1, solid_capstyle="butt")
        ax.set_title(title, loc="left", color=SOFT, fontsize=10)
        ax.set_xlim(0, 105)
        ax.set_ylim(-0.6, len(rows) - 0.1)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Top-1 accuracy (%)", color=SOFT)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#c3c2b7")
        ax.tick_params(colors=MUTED, length=0)
    axes[0, 0].set_yticks(y, [label for _, label, _ in rows])
    axes[0, 0].tick_params(axis="y", labelcolor=INK)
    used = {colour for _, _, colour in rows}
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in FAMILIES if c in used],
               [label for label, c in FAMILIES if c in used], frameon=False, labelcolor=INK, loc="lower left",
               bbox_to_anchor=(0.01, 0.0), ncol=columns, handlelength=1.2, columnspacing=1.4, fontsize=9)
    groups = "signs" if split.startswith("collected") else "road segments"
    fig.suptitle(f"Sign recognition after {what}, {TITLES[split]} ({len(load_manifest(split))} signs)",
                 x=0.01, y=1 - 0.1 / height, ha="left", va="top", color=INK, fontsize=11, fontweight="bold")
    fig.text(0.01, 1 - 0.38 / height, f"Frozen ResNet-18; {note}dotted line is the clean accuracy "
             f"({100 * clean:.1f}%); black lines are 95% intervals from resampling {groups}",
             color=SOFT, fontsize=9, va="top")
    fig.tight_layout(rect=(0, legend / height, 1, 1 - 0.48 / height))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
