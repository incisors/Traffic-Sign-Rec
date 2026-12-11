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

from . import config, plots
from .blur_ablation import SETTINGS, measured_wiener
from .denoise import DNCNN_COLLECTED, DNCNN_FINETUNED, bm3d_denoise, dncnn_denoise
from .evaluate import evaluate, group_ci
from .noise_ablation import BM3D_ROI, files as noise_files

RESULTS = config.ROOT / "results" / "combined"
COLUMNS = ["method", "blur_len", "sigma", "top1", "ci_lo", "ci_hi", "nll", "psnr", "ssim"]
METHODS = ["none", "bm3d", "wiener", "bm3d_wiener", "wiener_bm3d",
           "dncnn", "nafnet", "dncnn_nafnet", "nafnet_dncnn"]
SERIES = [("none", "No restoration", plots.GREY),
          ("bm3d", "BM3D only", plots.BLUE),
          ("wiener", "Wiener only", plots.BLUE),
          ("bm3d_wiener", "BM3D → Wiener", plots.BLUE),
          ("wiener_bm3d", "Wiener → BM3D", plots.BLUE),
          ("dncnn", "DnCNN only", plots.ORANGE),
          ("nafnet", "NAFNet only", plots.ORANGE),
          ("dncnn_nafnet", "DnCNN → NAFNet", plots.ORANGE),
          ("nafnet_dncnn", "NAFNet → DnCNN", plots.ORANGE),
          ("dncnn_nafnet_adapted", "DnCNN → NAFNet, adapted", plots.GREEN)]  # (method, label, colour) for the figures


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
    levels = {}  # (blur_len, sigma) -> method -> (top1, ci_lo, ci_hi)
    for path in RESULTS.glob(f"{split}_L*_s*.csv"):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                levels.setdefault((int(r["blur_len"]), int(r["sigma"])), {})[r["method"]] = tuple(
                    float(r[k]) for k in ("top1", "ci_lo", "ci_hi"))
    with open(noise_files(split)[0], newline="") as f:  # the sigma 0 row of the noise table
        clean = float(next(r for r in csv.DictReader(f) if r["sigma"] == "0")["top1"])
    plots.accuracy_bars(RESULTS / f"{split}.png", split, "blur and noise",
                        [(f"{blur_len} px blur + σ {sigma}", values) for (blur_len, sigma), values in sorted(levels.items())],
                        clean, SERIES, note="blur first, then noise; ")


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
