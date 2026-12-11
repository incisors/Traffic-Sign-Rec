"""Combined experiment on real sensor noise: motion blur plus the noise of the phone pairs.

The input is the low-ISO window blurred with the PSF of tsr.degrade, plus the noise of the
high-ISO photo of the same window (that photo minus the exposure-matched low-ISO one), so
blur first, then noise, and length 0 gives back the high-ISO photo. Methods and weights are
those of tsr.combined_ablation, run on the 112 px window.

    python -m tsr.real_combined           # every row at both blur lengths, then the figure
    python -m tsr.real_combined --plot    # only redraw the figure

Writes results/real_combined/: summary.csv, correct.npz, paired_differences.csv, accuracy.png.
"""
import argparse
import csv

import numpy as np
import psutil
import torch
from scipy.ndimage import convolve
from skimage.metrics import structural_similarity

from . import config, plots
from .classifier import load_classifier, logits
from .combined_ablation import SERIES, restorer
from .degrade import blur_angle, line_psf
from .evaluate import bootstrap_groups, psnr
from .real_noise import PAIRS, load_pairs, match_exposure

RESULTS = config.ROOT / "results" / "real_combined"
LENGTHS = (10, 20)
METHODS = [method for method, _, _ in SERIES]
CONTRASTS = [("bm3d_wiener", "wiener_bm3d"), ("dncnn_nafnet", "nafnet_dncnn"), ("bm3d_wiener", "bm3d"),
             ("wiener_bm3d", "bm3d"), ("dncnn_nafnet", "dncnn"), ("dncnn_nafnet", "bm3d_wiener"),
             ("dncnn_nafnet", "wiener_bm3d"), ("dncnn_nafnet", "bm3d"), ("dncnn_nafnet_adapted", "dncnn_nafnet")]


def degraded(rows, images, length):
    """-> (uint8 windows, source frame names): blurred low-ISO window plus the real noise."""
    with open(PAIRS / "sheets" / "samples.csv", newline="") as f:
        files = {r["id"]: r["file"] for r in csv.DictReader(f)}  # the blur angle is seeded by the frame
    out = []
    for r, clean, noisy in zip(rows, images["clean"], images["noisy"]):
        sharp = match_exposure(clean, noisy)
        blurred = convolve(sharp, line_psf(length, blur_angle(files[r["id"]]))[..., None], mode="mirror")
        out.append(np.clip(np.rint(noisy - sharp + blurred), 0, 255).astype(np.uint8))
    return np.stack(out), [files[r["id"]] for r in rows]


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, images = load_pairs()
    labels = torch.tensor([int(r["label"]) for r in rows])
    signs = np.array([r["sign_id"] for r in rows])
    model, table, correct, differences = load_classifier(), [], {}, []
    for length in LENGTHS:
        inputs, files = degraded(rows, images, length)
        for method in METHODS:
            steps = restorer(method)
            windows = inputs
            if "restore_frame" in steps:
                windows = np.stack([steps["restore_frame"](w, f) for w, f in zip(windows, files)])
            if "restore" in steps:
                windows = np.stack([steps["restore"](w) for w in windows])
            scores = logits(model, windows)
            hit = correct[f"{method}_{length}"] = (scores.argmax(1) == labels).numpy()
            lo, hi = bootstrap_groups(hit, signs)
            matched = [match_exposure(w, ref) for w, ref in zip(windows, images["clean"])]
            table.append(dict(
                method=method, blur_len=length, samples=len(rows), top1=hit.mean(), ci_lo=lo, ci_hi=hi,
                nll=float(torch.nn.functional.cross_entropy(scores, labels)),
                psnr=np.mean([psnr(ref, w) for w, ref in zip(matched, images["clean"])]),
                ssim=np.mean([structural_similarity(ref.astype(np.float32), w, channel_axis=2, data_range=255)
                              for w, ref in zip(matched, images["clean"])])))
            print(f"L={length} {method:21s} top-1 {hit.mean():.4f} [{lo:.3f}, {hi:.3f}]  nll {table[-1]['nll']:.4f}  "
                  f"PSNR {table[-1]['psnr']:.2f}  SSIM {table[-1]['ssim']:.4f}", flush=True)
        for a, b in CONTRASTS:
            delta = correct[f"{a}_{length}"].astype(int) - correct[f"{b}_{length}"].astype(int)
            lo, hi = bootstrap_groups(delta, signs)
            differences.append(dict(method=a, reference=b, blur_len=length, delta_top1=delta.mean(), ci_lo=lo,
                                    ci_hi=hi, gained=int((delta == 1).sum()), lost=int((delta == -1).sum())))
    for name, content in (("summary.csv", table), ("paired_differences.csv", differences)):
        with open(RESULTS / name, "w", newline="") as f:
            writer = csv.DictWriter(f, list(content[0]))
            writer.writeheader()
            writer.writerows(content)
    np.savez(RESULTS / "correct.npz", **correct)


def plot():
    with open(RESULTS / "summary.csv", newline="") as f:
        table = list(csv.DictReader(f))
    with open(config.ROOT / "results" / "real_noise" / "summary.csv", newline="") as f:
        clean = float(next(r for r in csv.DictReader(f) if r["method"] == "clean")["top1"])
    panels = [(f"{length} px blur + real noise", {r["method"]: tuple(float(r[k]) for k in ("top1", "ci_lo", "ci_hi"))
                                                 for r in table if int(r["blur_len"]) == length})
              for length in LENGTHS]
    plots.accuracy_bars(RESULTS / "accuracy.png", None, "blur and real noise", panels, clean, SERIES,
                        where=f"phone photos of a screen ({table[0]['samples']} signs)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="only redraw the figure")
    parser.add_argument("--cores", type=int, default=8, help="logical CPUs this run may use (0 = all)")
    args = parser.parse_args()
    if args.cores:
        psutil.Process().cpu_affinity(list(range(args.cores)))
    if not args.plot:
        run()
    plot()
