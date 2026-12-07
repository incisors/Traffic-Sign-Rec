"""Combined blur + noise (proposal Sec. 5.4): each frozen per-artifact method alone and in
both orders, for the classical chain (BM3D, Wiener) and the AI chain (DnCNN, NAFNet).
Nothing is tuned here. Results are merged into results/combined/<split>_L<blur>_s<sigma>.csv.

    python -m tsr.combined_ablation                           # all nine rows, validation
    python -m tsr.combined_ablation --split test              # final run: test or collected_test
    python -m tsr.combined_ablation bm3d_wiener wiener_bm3d   # only these rows
    python -m tsr.combined_ablation dncnn_nafnet_adapted --split collected_test

A method ending in _adapted uses the DnCNN / NAFNet weights adapted to our own camera.
Runs are pinned to 8 logical CPUs by default (--cores N to change, --cores 0 for all).
"""
import argparse
import csv
import functools
import json

import numpy as np
import psutil

from . import config
from .blur_ablation import SETTINGS, measured_wiener
from .denoise import DNCNN_COLLECTED, DNCNN_FINETUNED, bm3d_denoise, dncnn_denoise
from .evaluate import evaluate, group_ci
from .noise_ablation import BM3D_ROI, TITLES, files as noise_files

RESULTS = config.ROOT / "results" / "combined"
COLUMNS = ["method", "blur_len", "sigma", "top1", "ci_lo", "ci_hi", "nll", "psnr", "ssim"]
METHODS = ["none", "bm3d", "wiener", "bm3d_wiener", "wiener_bm3d",
           "dncnn", "nafnet", "dncnn_nafnet", "nafnet_dncnn"]


def restorer(method):
    """-> keyword arguments for evaluate(). Chains are named first step _ second step."""
    adapted = method.endswith("_adapted")
    method = method.removesuffix("_adapted")
    if method == "none":
        return {}
    if method == "bm3d":
        return dict(restore=bm3d_denoise, roi_margin=BM3D_ROI)
    dncnn = functools.partial(dncnn_denoise, weights=DNCNN_COLLECTED if adapted else DNCNN_FINETUNED)
    if method == "dncnn":
        return dict(restore=dncnn)
    if "wiener" in method:
        settings = json.loads(SETTINGS.read_text(encoding="utf-8"))

        def wiener(frame, file=None):  # blind PSF estimate, K from the frozen lookup table
            return measured_wiener(frame, file, settings["k0"], settings["bins"], {})

        if method == "wiener":
            return dict(restore=wiener)
        if method == "wiener_bm3d":  # Wiener on the full frame, then BM3D on the sign region
            return dict(restore_frame=wiener, restore=bm3d_denoise, roi_margin=BM3D_ROI)
        if method == "bm3d_wiener":  # Wiener needs the whole denoised frame: full-frame BM3D
            return dict(restore=lambda frame: wiener(bm3d_denoise(frame)))
    if "nafnet" in method:
        from . import nafnet
        deblur = nafnet.restorer(nafnet.COLLECTED if adapted else nafnet.FINETUNED)
        if method == "nafnet":
            return dict(restore=deblur)
        if method == "dncnn_nafnet":
            return dict(restore=lambda frame: deblur(dncnn(frame)))
        if method == "nafnet_dncnn":
            return dict(restore=lambda frame: dncnn(deblur(frame)))
    raise ValueError(f"unknown method {method}")


def files(split, blur_len, sigma):
    stem = f"{split}_L{blur_len}_s{sigma}"
    return RESULTS / f"{stem}.csv", RESULTS / f"{stem}_correct.npz"


def run(methods, split, blur_len, sigma):
    RESULTS.mkdir(parents=True, exist_ok=True)
    table_file, correct_file = files(split, blur_len, sigma)
    for method in methods:
        res = evaluate(sigma=sigma, blur_len=blur_len, split=split, **restorer(method))
        table, correct = {}, {}
        if table_file.exists():
            with open(table_file, newline="") as f:
                table = {r["method"]: r for r in csv.DictReader(f)}
            correct = dict(np.load(correct_file))
        correct[method] = res["correct"]
        lo, hi = group_ci(res["correct"], split)
        table[method] = dict(method=method, blur_len=blur_len, sigma=sigma, ci_lo=lo, ci_hi=hi,
                             **{k: res[k] for k in ("top1", "nll", "psnr", "ssim")})
        with open(table_file, "w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows(table.values())
        np.savez(correct_file, **correct)
        print(f"{split} L={blur_len} sigma={sigma} {method:21s} top-1 {res['top1']:.4f} [{lo:.3f}, {hi:.3f}]  "
              f"nll {res['nll']:.4f}  PSNR {res['psnr']:.2f}  SSIM {res['ssim']:.4f}", flush=True)


def plot(split):
    """Bar chart of every finished row of one split, one panel per degradation level."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .data import load_manifest

    levels = {}  # (blur_len, sigma) -> method -> row
    for path in RESULTS.glob(f"{split}_L*_s*.csv"):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                levels.setdefault((int(r["blur_len"]), int(r["sigma"])), {})[r["method"]] = r
    levels = dict(sorted(levels.items()))
    ink, soft, muted, grid, surface = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
    grey, blue, orange, green = "#52514e", "#2a78d6", "#eb6834", "#1baf7a"
    # name -> (label, colour). Colour is the method family, as in the single-artifact figures.
    series = {
        "none": ("No restoration", grey),
        "bm3d": ("BM3D only", blue),
        "wiener": ("Wiener only", blue),
        "bm3d_wiener": ("BM3D → Wiener", blue),
        "wiener_bm3d": ("Wiener → BM3D", blue),
        "dncnn": ("DnCNN only", orange),
        "nafnet": ("NAFNet only", orange),
        "dncnn_nafnet": ("DnCNN → NAFNet", orange),
        "nafnet_dncnn": ("NAFNet → DnCNN", orange),
        "dncnn_nafnet_adapted": ("DnCNN → NAFNet, adapted", green),
    }
    names = [m for m in series if any(m in rows for rows in levels.values())]
    y = np.arange(len(names))[::-1]
    with open(noise_files(split)[0], newline="") as f:  # the sigma 0 row of the noise table
        clean = 100 * float(next(r for r in csv.DictReader(f) if r["sigma"] == "0")["top1"])

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
    columns = 4 if len(levels) > 1 else 2  # legend columns; a single panel is too narrow for one row
    legend = 0.3 if columns == 4 else 0.52  # inches kept free below the panels
    width, height = max(7, 2.6 + 3.2 * len(levels)), 1.3 + legend + 0.33 * len(names)
    fig, axes = plt.subplots(1, len(levels), figsize=(width, height), sharey=True, facecolor=surface, squeeze=False)
    for ax, ((blur_len, sigma), rows) in zip(axes[0], levels.items()):
        ax.set_facecolor(surface)
        ax.axvline(clean, color=muted, lw=1, ls=(0, (2, 3)))
        ax.text(clean - 1.5, len(names) - 0.42, f"clean {clean:.1f}%", color=soft, ha="right", va="bottom", fontsize=9)
        for pos, name in zip(y, names):
            if name in rows:
                top1, lo, hi = (100 * float(rows[name][k]) for k in ("top1", "ci_lo", "ci_hi"))
                ax.barh(pos, top1, height=0.62, color=series[name][1])
                ax.plot([lo, hi], [pos, pos], color=ink, lw=1, solid_capstyle="butt")
        ax.set_title(f"{blur_len} px blur + σ {sigma}", loc="left", color=soft, fontsize=10)
        ax.set_xlim(0, 105)
        ax.set_ylim(-0.6, len(names) - 0.1)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Top-1 accuracy (%)", color=soft)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#c3c2b7")
        ax.tick_params(colors=muted, length=0)
    axes[0, 0].set_yticks(y, [series[m][0] for m in names])
    axes[0, 0].tick_params(axis="y", labelcolor=ink)
    families = [("No restoration", grey), ("Classical", blue), ("Learning-based, LISA fine-tuned", orange),
                ("Learning-based, adapted to our camera", green)]
    used = {series[m][1] for m in names}
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in families if c in used],
               [label for label, c in families if c in used], frameon=False, labelcolor=ink,
               loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=columns, handlelength=1.2, columnspacing=1.4,
               fontsize=9)
    groups = "signs" if split.startswith("collected") else "road segments"
    fig.suptitle(f"Sign recognition after blur and noise, {TITLES[split]} ({len(load_manifest(split))} signs)",
                 x=0.01, y=1 - 0.1 / height, ha="left", va="top", color=ink, fontsize=11, fontweight="bold")
    fig.text(0.01, 1 - 0.38 / height, "Frozen ResNet-18; blur is applied first, then noise; "
             f"lines are 95% intervals from resampling {groups}", color=soft, fontsize=9, va="top")
    fig.tight_layout(rect=(0, legend / height, 1, 1 - 0.48 / height))
    fig.savefig(RESULTS / f"{split}.png", dpi=200, facecolor=surface)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="*", default=METHODS)
    parser.add_argument("--split", choices=("val", "test", "collected_val", "collected_test"), default="val")
    parser.add_argument("--blur-len", type=int, default=config.COMBINED["blur_len"])
    parser.add_argument("--sigma", type=int, default=config.COMBINED["sigma"])
    parser.add_argument("--cores", type=int, default=8, help="logical CPUs this run may use (0 = all)")
    parser.add_argument("--plot", action="store_true", help="only draw results/combined/<split>.png")
    args = parser.parse_args()
    if args.plot:
        plot(args.split)
    else:
        if args.cores:
            psutil.Process().cpu_affinity(list(range(args.cores)))
        run(args.methods, args.split, args.blur_len, args.sigma)
