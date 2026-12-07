"""Tune Wiener on LISA validation and evaluate the six motion-blur conditions."""
import argparse
import csv
import json

import numpy as np

from . import config
from .data import estimate_sigma, load_clean_frame, load_manifest
from .degrade import blur_angle
from .evaluate import bootstrap_groups, evaluate, evaluate_rows
from .wiener import cepstral_templates, estimate_psf, parameter_bin, wiener

RESULTS = config.ROOT / "results" / "motion_blur"
SETTINGS = RESULTS / "wiener.json"
METHODS = ("none", "oracle", "estimated", "adaptive", "nafnet_pretrained", "nafnet_finetuned", "nafnet_collected")
CANDIDATES = (0.0003, 0.003, 0.03)


def measured_wiener(frame, file, k0, table, estimates):
    length, angle = estimate_psf(frame)
    # The filename only indexes the diagnostic record after blind estimation.
    key = parameter_bin(length, estimate_sigma(frame))
    estimates[file] = length, angle, key
    return wiener(frame, length, angle, table.get(key, k0))


def tune():
    """Select global and per-bin regularization by validation Top-1 accuracy."""
    rows = load_manifest("val")
    bins, hits = [], []
    for length in config.BLUR_LENGTHS:
        scores = []
        for k in CANDIDATES:
            estimates = {}

            def restore(frame, file):
                return measured_wiener(frame, file, k, {}, estimates)

            result = evaluate(blur_len=length, split="val", restore_frame=restore)
            scores.append(result["correct"])
            print(f"Tune L={length:2d} K={k:g} Top-1={result['top1']:.4f}", flush=True)
        hits.append(np.stack(scores))
        bins.extend(estimates[r["file"]][2] for r in rows)
    hits = np.concatenate(hits, axis=1)
    k0 = CANDIDATES[int(hits.sum(axis=1).argmax())]
    bins = np.asarray(bins)
    table = {}
    for key in np.unique(bins):
        mask = bins == key
        if mask.sum() >= 20:
            counts = hits[:, mask].sum(axis=1)
            # Keep the global setting when it ties for first in a bin.
            table[key] = k0 if counts[CANDIDATES.index(k0)] == counts.max() else CANDIDATES[int(counts.argmax())]
    settings = dict(k0=k0, bins=table, counts={b: int((bins == b).sum()) for b in np.unique(bins)},
                    candidates=CANDIDATES, split="val")
    RESULTS.mkdir(exist_ok=True, parents=True)
    temp = SETTINGS.with_suffix(".tmp")
    temp.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    temp.replace(SETTINGS)
    print(f"Frozen settings: {SETTINGS}", flush=True)


def run(methods, lengths, split):
    rows, load_frame = load_manifest(split), load_clean_frame
    groups = np.asarray([r["group"] for r in rows])
    folder = RESULTS / split
    folder.mkdir(parents=True, exist_ok=True)
    settings = {}
    if any(m in ("oracle", "estimated", "adaptive") for m in methods):
        if not SETTINGS.exists():
            raise FileNotFoundError("Run python -m tsr.blur_ablation --tune first.")
        settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    for method in methods:
        restore = None
        if method.startswith("nafnet_"):
            from . import nafnet
            weights = {"nafnet_pretrained": nafnet.PRETRAINED, "nafnet_finetuned": nafnet.FINETUNED,
                       "nafnet_collected": nafnet.COLLECTED}[method]
            restore = nafnet.restorer(weights)
        if method in ("estimated", "adaptive"):
            cepstral_templates()  # Exclude one-time model setup from per-frame latency.
        conditions = ([0] if method == "none" else []) + list(lengths)
        for length in conditions:
            estimates = {}
            callback = None
            if method == "oracle":
                def callback(frame, file):
                    return wiener(frame, length, blur_angle(file), settings["k0"])
            elif method in ("estimated", "adaptive"):
                lookup = settings["bins"] if method == "adaptive" else {}

                def callback(frame, file):
                    return measured_wiener(frame, file, settings["k0"], lookup, estimates)

            result = evaluate_rows(rows, load_frame, restore=restore, blur_len=length, restore_frame=callback)
            lo, hi = bootstrap_groups(result["correct"], groups)
            result["groups"] = groups
            result.update(method=method, length=length, ci_lo=lo, ci_hi=hi,
                          length_mae=np.nan, angle_mae=np.nan)
            if estimates:
                result["length_mae"] = np.mean([abs(l - length) for l, _, _ in estimates.values()])
                result["angle_mae"] = np.mean([abs((a - blur_angle(f) + 90) % 180 - 90)
                                               for f, (_, a, _) in estimates.items()])
            path = folder / f"{method}_{length}.npz"
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **result)
            temp.replace(path)
            print(f"{method:18s} L={length:2d} Top-1={result['top1']:.4f} "
                  f"PSNR={result['psnr']:.2f} SSIM={result['ssim']:.4f}", flush=True)


def report(split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = RESULTS / split
    rows = []
    for method in METHODS:
        for length in (0, *config.BLUR_LENGTHS):
            path = folder / f"{method}_{length}.npz"
            if path.exists():
                with np.load(path) as record:
                    rows.append({k: record[k].item() for k in record.files if k not in ("correct", "groups")})
    if not rows:
        raise ValueError(f"No completed evaluations in {folder}")
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ("method", "length", "top1", "ci_lo", "ci_hi", "nll",
                                    "psnr", "ssim", "seconds", "length_mae", "angle_mae"))
        writer.writeheader()
        writer.writerows(rows)
    with (folder / "paired_differences.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("method", "reference", "length", "delta_top1", "ci_lo", "ci_hi"))
        for method, reference in (("estimated", "oracle"), ("adaptive", "estimated"),
                                  ("nafnet_finetuned", "nafnet_pretrained"),
                                  ("nafnet_collected", "nafnet_finetuned"),
                                  ("nafnet_finetuned", "adaptive")):
            for length in config.BLUR_LENGTHS:
                a = folder / f"{method}_{length}.npz"
                b = folder / f"{reference}_{length}.npz"
                if a.exists() and b.exists():
                    with np.load(a) as left, np.load(b) as right:
                        groups = left["groups"]
                        if not np.array_equal(groups, right["groups"]):
                            raise ValueError(f"Group order differs between {a.name} and {b.name}")
                        delta = left["correct"].astype(int) - right["correct"].astype(int)
                    writer.writerow((method, reference, length, delta.mean(), *bootstrap_groups(delta, groups)))
    fig, ax = plt.subplots(figsize=(7.6, 4.7), layout="constrained")
    labels = ("No restoration", "Oracle Wiener", "Blind Wiener", "Adaptive Wiener",
              "GoPro NAFNet", "LISA-tuned NAFNet", "NAFNet adapted to our camera")
    series = {m: [r for r in rows if r["method"] == m and r["length"]] for m in METHODS}
    def points(method):
        return [(r["length"], r["top1"]) for r in series[method]]
    wiener_tie = bool(series["estimated"]) and points("adaptive") == points("estimated")
    for method, label in zip(METHODS, labels):
        if wiener_tie and method == "adaptive":
            continue
        if wiener_tie and method == "estimated":
            label = "Blind / adaptive Wiener"
        data = series[method]
        if data:
            style = "--s" if method in ("oracle", "nafnet_pretrained") else "-o"
            ax.plot([r["length"] for r in data], [100 * r["top1"] for r in data], style, label=label,
                    color=f"C{METHODS.index(method)}")  # one colour per method in every figure
    for r in rows:
        if r["length"] == 0:
            ax.axhline(100 * r["top1"], linestyle=":", color="0.4", label="Clean")
    dataset = split.replace("_", " ").capitalize() if split.startswith("collected") else f"LISA {split}"
    ax.set(xlabel="Motion blur length (px)", ylabel="Top-1 accuracy (%)",
           title=f"Traffic sign recognition under motion blur | {dataset}",
           xticks=config.BLUR_LENGTHS, ylim=(0, 103))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9, ncol=2)
    fig.savefig(folder / "accuracy.png", dpi=180)
    plt.close(fig)
    print(f"Summary and plot: {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*", metavar="METHOD", help=", ".join(METHODS))
    parser.add_argument("--lengths", nargs="+", type=int, choices=config.BLUR_LENGTHS, default=config.BLUR_LENGTHS)
    parser.add_argument("--split", choices=("val", "test", "collected_val", "collected_test"), default="val")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--tune", action="store_true", help="fit the Wiener parameters on validation only")
    actions.add_argument("--report", action="store_true", help="summarize all completed conditions for this split")
    args = parser.parse_args()
    if set(args.methods) - set(METHODS):
        parser.error("Available methods: " + ", ".join(METHODS))
    if args.tune and args.split != "val":
        parser.error("Wiener tuning uses the validation split")
    if args.tune:
        tune()
    elif args.report:
        report(args.split)
    else:
        run(args.methods or METHODS, args.lengths, args.split)
        report(args.split)
