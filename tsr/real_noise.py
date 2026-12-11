"""Artifact A on real sensor noise: 128 collected sign windows shown on a monitor and
photographed with a phone at low ISO (clean) and at high ISO (noisy), see
collected/phone_pairs/README.txt. No noise is added here; the methods and weights are those
of tsr.noise_ablation, run on the 112 px window because there is no full frame.

    python -m tsr.real_noise           # every row, then the figures
    python -m tsr.real_noise --plot    # only redraw the figures

Writes results/real_noise/: summary.csv, correct.npz, paired_differences.csv, accuracy.png,
examples.png, and capture.png if the original photos are in collected/phone/.
"""
import argparse
import csv
import functools
import time

import numpy as np
import psutil
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from . import config, plots
from .classifier import load_classifier, logits
from .denoise import DNCNN_COLLECTED, DNCNN_FINETUNED, bm3d_denoise, dncnn_denoise
from .evaluate import bootstrap_groups, psnr

PAIRS = config.COLLECTED / "phone_pairs"
PHOTOS = config.COLLECTED / "phone"  # the eight photos the windows were cut from
RESULTS = config.ROOT / "results" / "real_noise"
CAPTURE = {"clean": "ISO 54, 1/30 s", "noisy": "ISO 12000, 1/4000 s"}
# name -> (label, colour); the first three are inputs, the rest restore the high-ISO window
METHODS = {
    "digital": ("Original window (not photographed)", plots.GREY),
    "clean": ("Low-ISO photo", plots.GREY),
    "none": ("No restoration", plots.GREY),
    "bm3d_measured": ("BM3D, σ measured on grey patches", plots.BLUE),
    "bm3d_estimated": ("BM3D, estimated σ", plots.BLUE),
    "dncnn_pretrained": ("DnCNN, pretrained", plots.ORANGE),
    "dncnn_finetuned": ("DnCNN, LISA fine-tuned", plots.ORANGE),
    "dncnn_collected": ("DnCNN, adapted to our camera", plots.GREEN),
}
RESTORED = list(METHODS)[3:]
CONTRASTS = ([("none", "clean")] + [(m, "none") for m in RESTORED] + [(m, "clean") for m in RESTORED]
             + [("bm3d_estimated", "bm3d_measured"), ("dncnn_finetuned", "dncnn_pretrained"),
                ("dncnn_finetuned", "bm3d_estimated"), ("dncnn_collected", "dncnn_finetuned")])
COLUMNS = ["method", "samples", "top1", "ci_lo", "ci_hi", "top1_test_only", "nll", "psnr", "ssim", "seconds"]


def load_pairs():
    """-> (rows of pairs.csv, {"digital" | "clean" | "noisy": uint8 N x 112 x 112 x 3})."""
    with open(PAIRS / "pairs.csv", newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    return rows, {k: np.stack([np.asarray(Image.open(PAIRS / r[k]).convert("RGB")) for r in rows])
                  for k in ("digital", "clean", "noisy")}


def measured_sigma():
    """sheet -> noise std of its high-ISO photo: mean over the flat grey patches, at window scale."""
    with open(PAIRS / "grey_patch_noise.csv", newline="") as f:
        patches = [r for r in csv.DictReader(f) if r["kind"] == "noisy"]
    return {s: float(np.mean([float(r["sigma_window"]) for r in patches if r["sheet"] == s]))
            for s in {r["sheet"] for r in patches}}


def match_exposure(image, ref):
    """`image` after the gain and offset per channel that bring it closest to `ref`. The two
    photos differ in exposure, so without this PSNR would measure brightness, not noise."""
    out = np.empty(image.shape, np.float32)
    for c in range(3):
        gain, offset = np.polyfit(image[..., c].ravel().astype(np.float32), ref[..., c].ravel().astype(np.float32), 1)
        out[..., c] = gain * image[..., c] + offset
    return np.clip(out, 0, 255)


def restored_windows(method, rows, noisy):
    """-> (uint8 windows, mean seconds per window) for one restoration method."""
    restore = {"bm3d_estimated": bm3d_denoise, "dncnn_pretrained": dncnn_denoise,
               "dncnn_finetuned": functools.partial(dncnn_denoise, weights=DNCNN_FINETUNED),
               "dncnn_collected": functools.partial(dncnn_denoise, weights=DNCNN_COLLECTED)}.get(method)
    sigma = measured_sigma()
    start = time.perf_counter()
    out = np.stack([bm3d_denoise(w, sigma=sigma[r["sheet"]]) if restore is None else restore(w)
                    for r, w in zip(rows, noisy)])
    return out, (time.perf_counter() - start) / len(rows)


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, images = load_pairs()
    labels = torch.tensor([int(r["label"]) for r in rows])
    signs = np.array([r["sign_id"] for r in rows])
    test_only = np.array([r["split"] == "collected_test" for r in rows])
    model, table, correct = load_classifier(), [], {}
    for method in METHODS:
        if method in RESTORED:
            windows, seconds = restored_windows(method, rows, images["noisy"])
        else:
            windows, seconds = images["noisy" if method == "none" else method], 0.0
        scores = logits(model, windows)
        hit = correct[method] = (scores.argmax(1) == labels).numpy()
        lo, hi = bootstrap_groups(hit, signs)
        matched = [match_exposure(w, ref) for w, ref in zip(windows, images["clean"])]
        table.append(dict(
            method=method, samples=len(rows), top1=hit.mean(), ci_lo=lo, ci_hi=hi, top1_test_only=hit[test_only].mean(),
            nll=float(torch.nn.functional.cross_entropy(scores, labels)),
            psnr=np.mean([psnr(ref, w) for w, ref in zip(matched, images["clean"])]),
            ssim=np.mean([structural_similarity(ref.astype(np.float32), w, channel_axis=2, data_range=255)
                          for w, ref in zip(matched, images["clean"])]),
            seconds=seconds))
        print(f"{method:17s} top-1 {hit.mean():.4f} [{lo:.3f}, {hi:.3f}]  test-only {hit[test_only].mean():.4f}  "
              f"nll {table[-1]['nll']:.4f}  PSNR {table[-1]['psnr']:.2f}  SSIM {table[-1]['ssim']:.4f}  "
              f"{seconds:.3f} s/window", flush=True)
    differences = []
    for a, b in CONTRASTS:
        delta = correct[a].astype(int) - correct[b].astype(int)
        lo, hi = bootstrap_groups(delta, signs)
        differences.append(dict(method=a, reference=b, delta_top1=delta.mean(), ci_lo=lo, ci_hi=hi,
                                gained=int((delta == 1).sum()), lost=int((delta == -1).sum())))
    for name, content in (("summary.csv", table), ("paired_differences.csv", differences)):
        with open(RESULTS / name, "w", newline="") as f:
            writer = csv.DictWriter(f, list(content[0]))
            writer.writeheader()
            writer.writerows(content)
    np.savez(RESULTS / "correct.npz", **correct)


def plot():
    with open(RESULTS / "summary.csv", newline="") as f:
        table = {r["method"]: r for r in csv.DictReader(f)}
    values = {m: tuple(float(r[k]) for k in ("top1", "ci_lo", "ci_hi")) for m, r in table.items()}
    plots.accuracy_bars(
        RESULTS / "accuracy.png", None, "denoising", [(f"Noisy: {CAPTURE['noisy']}. Clean: {CAPTURE['clean']}", values)],
        values["clean"][0], [(m, *METHODS[m]) for m in ["none", *RESTORED]],
        where=f"phone photos of a screen ({table['none']['samples']} signs)")
    examples()
    if PHOTOS.exists():
        capture()


def capture(ids=("002", "022", "014")):
    """How the pairs were made: both photos of the first sheet, and three windows cut from each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(PAIRS / "pairs.csv", newline="", encoding="gbk") as f:  # the photo names are Chinese
        first = next(r for r in csv.DictReader(f) if r["sheet"] == "1")
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9})
    fig = plt.figure(figsize=(9, 5.1), facecolor=plots.SURFACE)
    grid = fig.add_gridspec(2, 6, height_ratios=(4.5 * 3 / 4, 1.5), left=0, right=1, bottom=0, top=0.94,
                            wspace=0.03, hspace=0.03)
    for side, kind in enumerate(("clean", "noisy")):
        photo = Image.open(PHOTOS / first[f"{kind}_photo"]).convert("RGB")
        photo.thumbnail((1400, 1400))
        axes = [fig.add_subplot(grid[0, 3 * side:3 * side + 3])]
        axes[0].imshow(photo)
        axes[0].set_title(f"{'Low' if kind == 'clean' else 'High'}-ISO photo of the screen ({CAPTURE[kind]})",
                          color=plots.INK, fontsize=10)
        for k, name in enumerate(ids):
            axes.append(fig.add_subplot(grid[1, 3 * side + k]))
            axes[-1].imshow(Image.open(PAIRS / f"{kind}_448" / f"{name}.png"))
        for ax in axes:
            ax.axis("off")
    fig.savefig(RESULTS / "capture.png", dpi=130, facecolor=plots.SURFACE)
    plt.close(fig)


def examples(count=7):
    """One column per sign, one row per input or method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, images = load_pairs()
    pick = np.linspace(0, len(rows) - 1, count).astype(int)
    chosen = [rows[i] for i in pick]
    strips = {"clean": images["clean"][pick], "none": images["noisy"][pick]}
    for method in ("bm3d_estimated", "dncnn_pretrained", "dncnn_finetuned", "dncnn_collected"):
        strips[method] = restored_windows(method, chosen, images["noisy"][pick])[0]
    labels = {**{m: label for m, (label, _) in METHODS.items()},
              "clean": f"Low-ISO photo\n{CAPTURE['clean']}", "none": f"High-ISO photo\n{CAPTURE['noisy']}"}
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9})
    fig, axes = plt.subplots(len(strips), count, figsize=(1.9 + 1.15 * count, 1.15 * len(strips)), facecolor=plots.SURFACE)
    for line, (method, strip) in zip(axes, strips.items()):
        for ax, window in zip(line, strip):
            ax.imshow(window)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
        line[0].set_ylabel(labels[method], rotation=0, ha="right", va="center", color=plots.INK)
    fig.tight_layout(pad=0.4, h_pad=0.2, w_pad=0.2)
    fig.savefig(RESULTS / "examples.png", dpi=200, facecolor=plots.SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="only redraw the figures")
    parser.add_argument("--cores", type=int, default=8, help="logical CPUs this run may use (0 = all)")
    args = parser.parse_args()
    if args.cores:
        psutil.Process().cpu_affinity(list(range(args.cores)))
    if not args.plot:
        run()
    plot()
