"""The figure style of the project: lines against the degradation level for one artifact,
bars for the combined experiment."""
import numpy as np

from .data import load_manifest

TITLES = {"val": "LISA validation split", "test": "LISA test split",
          "collected_val": "collected validation frames", "collected_test": "collected test frames"}
INK, SOFT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
# Colour is the method family.
GREY, BLUE, ORANGE, GREEN = "#52514e", "#2a78d6", "#eb6834", "#1baf7a"
DASHED = (0, (4, 2))  # the reference variant of a family; solid is the deployable one
FAMILIES = [("No restoration", GREY), ("Classical", BLUE), ("Learning-based", ORANGE),
            ("Learning-based, adapted to our camera", GREEN)]


def _heading(fig, split, what, note, height, where=None):
    """`where` replaces the name and size of `split` for data that is not a manifest split."""
    groups = "signs" if where or split.startswith("collected") else "road segments"
    where = where or f"{TITLES[split]} ({len(load_manifest(split))} signs)"
    fig.suptitle(f"Sign recognition after {what}, {where}",
                 x=0.01, y=1 - 0.1 / height, ha="left", va="top", color=INK, fontsize=11, fontweight="bold")
    fig.text(0.01, 1 - 0.38 / height, f"Frozen ResNet-18; {note}95% intervals from resampling {groups}",
             color=SOFT, fontsize=9, va="top")


def accuracy_lines(path, split, what, xlabel, levels, clean, series):
    """The same results twice. Left: every method on the full scale, each point on its tick.
    Right: the restoration methods alone on a magnified scale, set side by side within each
    level so that their intervals can be told apart.

    levels  the degradation levels on the x axis, evenly spaced
    clean   top-1 on clean frames (fraction), drawn as the dotted reference
    series  (label, colour, dash, marker, {level: (top1, ci_lo, ci_hi)}), fractions;
            the first one is no restoration
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [s for s in series if any(level in s[4] for level in levels)]
    width, height, last = 10, 4.9, len(levels) - 1
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(width, height), facecolor=SURFACE,
                                     gridspec_kw=dict(width_ratios=(1, 1.2)))
    floor = 100.0
    for ax, chosen, spread in ((full, series, 0), (zoom, series[1:], 0.1)):
        for k, (label, colour, dash, marker, points) in enumerate(chosen):
            x = np.array([i for i, level in enumerate(levels) if level in points])
            top1, lo, hi = 100 * np.array([points[levels[i]] for i in x]).T
            bars = ax is zoom or k == 0  # on the full scale only no restoration has room for its interval
            ax.errorbar(x + spread * (k - (len(chosen) - 1) / 2), top1, yerr=[top1 - lo, hi - top1] if bars else None,
                        color=colour, ls=dash, lw=2, marker=marker, ms=7, mec=SURFACE, mew=1.2,
                        elinewidth=1.2, capsize=3, label=label)
            if ax is zoom:
                floor = min(floor, lo.min())
        ax.set_facecolor(SURFACE)
        ax.axhline(100 * clean, color=MUTED, lw=1, ls=(0, (2, 3)))
        ax.set_xticks(range(len(levels)), [str(level) for level in levels])
        ax.set_xlabel(xlabel, color=SOFT)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        ax.tick_params(colors=MUTED, length=0)
    full.set_title("All methods", loc="left", color=SOFT, fontsize=10)
    full.set_xlim(-0.3, last + 0.3)
    full.set_ylim(0, 105)
    full.set_yticks(range(0, 101, 20))
    full.set_ylabel("Top-1 accuracy (%)", color=SOFT)
    full.text(last + 0.3, 100 * clean + 1.5, f"clean {100 * clean:.1f}%", color=SOFT, ha="right", va="bottom", fontsize=9)
    bottom = min(5 * int(floor // 5), 85)
    zoom.set_title("Restoration methods, magnified; points are offset within each level", loc="left", color=SOFT,
                   fontsize=10)
    zoom.set_xlim(-0.5, last + 0.5)
    zoom.set_ylim(bottom, 101)
    zoom.set_yticks(range(bottom, 101, 5))
    for i in range(len(levels)):  # one band per level, so the offset points read as one group
        zoom.axvspan(i - 0.38, i + 0.38, color=GRID, alpha=0.35, lw=0)
    handles, labels = full.get_legend_handles_labels()
    fig.legend([h[0] for h in handles], labels, frameon=False, labelcolor=INK, loc="lower left",
               bbox_to_anchor=(0.01, 0.0), ncol=3, handlelength=3, columnspacing=1.6, fontsize=9)
    _heading(fig, split, what, "dotted line is the clean accuracy; bars are ", height)
    fig.tight_layout(rect=(0, 0.52 / height, 1, 1 - 0.55 / height), w_pad=2)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def accuracy_bars(path, split, what, panels, clean, rows, note="", where=None):
    """Horizontal bars with their 95% intervals.

    panels  (panel title, {method: (top1, ci_lo, ci_hi)}) per degradation level, fractions
    clean   top-1 on clean frames (fraction), drawn as the dotted reference
    rows    (method, label, colour) from top to bottom; methods without a result are left out
    note    extra words for the line under the title
    where   see _heading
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
    _heading(fig, split, what, f"{note}dotted line is the clean accuracy ({100 * clean:.1f}%); black lines are ",
             height, where)
    fig.tight_layout(rect=(0, legend / height, 1, 1 - 0.48 / height))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
