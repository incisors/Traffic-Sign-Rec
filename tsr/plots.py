"""The one figure style of the project: top-1 accuracy against degradation level."""
import numpy as np

from .data import load_manifest

TITLES = {"val": "LISA validation split", "test": "LISA test split",
          "collected_val": "collected validation frames", "collected_test": "collected test frames"}
INK, SOFT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
# Colour is the method family: no restoration, classical, learning-based, adapted to our camera.
GREY, BLUE, ORANGE, GREEN = "#52514e", "#2a78d6", "#eb6834", "#1baf7a"
DASHED = (0, (4, 2))  # the reference variant of a family; solid is the deployable one


def heading(split):
    return f"{TITLES[split]} ({len(load_manifest(split))} signs)"


def groups(split):
    """What the 95% intervals resample."""
    return "signs" if split.startswith("collected") else "road segments"


def accuracy_lines(path, split, what, xlabel, levels, clean, series, legend="lower left"):
    """Line chart with every point on its tick.

    levels  the degradation levels on the x axis, evenly spaced
    clean   top-1 on clean frames (fraction), drawn as the dotted reference
    series  (label, colour, dash, marker, {level: (top1, ci_lo, ci_hi)}), fractions, in drawing order
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
    fig, ax = plt.subplots(figsize=(7, 4.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    last = len(levels) - 1
    ax.axhline(100 * clean, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.text(last + 0.3, 100 * clean + 1.5, f"clean {100 * clean:.1f}%", color=SOFT, ha="right", va="bottom", fontsize=9)
    for label, colour, dash, marker, points in series:
        x = [i for i, level in enumerate(levels) if level in points]
        if not x:
            continue
        top1, lo, hi = 100 * np.array([points[levels[i]] for i in x]).T
        ax.errorbar(x, top1, yerr=[top1 - lo, hi - top1],
                    color=colour, ls=dash, lw=2, marker=marker, ms=7, mec=SURFACE, mew=1.2,
                    elinewidth=1, capsize=3, label=label)
    ax.set_xticks(range(len(levels)), [str(level) for level in levels])
    ax.set_xlim(-0.3, last + 0.3)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel(xlabel, color=SOFT)
    ax.set_ylabel("Top-1 accuracy (%)", color=SOFT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=0)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([h[0] for h in handles], labels, frameon=False, loc=legend, labelcolor=INK, handlelength=3)
    ax.set_title(f"Sign recognition after {what}, {heading(split)}\n", loc="left", color=INK, fontsize=11,
                 fontweight="bold")
    ax.text(0, 1.03, f"Frozen ResNet-18; bars are 95% intervals from resampling {groups(split)}",
            transform=ax.transAxes, color=SOFT, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
