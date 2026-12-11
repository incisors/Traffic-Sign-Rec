"""Collect every evaluation run into one place: results/final/.

    python -m tsr.report

Reads the result files written by tsr.noise_ablation, tsr.blur_ablation,
tsr.combined_ablation, tsr.real_noise and tsr.real_combined and writes
    all_runs.csv            one row per run with its full configuration and scores
    paired_differences.csv  accuracy differences between methods on the same samples
    RESULTS.md              the frozen configuration, the decisions and every table
"""
import csv
import hashlib
import subprocess

import numpy as np

from . import config, noise_ablation, real_combined, real_noise
from .blur_ablation import RESULTS as BLUR_RESULTS, SETTINGS
from .combined_ablation import RESULTS as COMBINED_RESULTS
from .data import load_manifest
from .evaluate import group_ci

FINAL = config.ROOT / "results" / "final"
SPLITS = {  # split -> (stage, dataset name)
    "val": ("1 development", "LISA validation"),
    "collected_val": ("1 development", "Collected validation"),
    "test": ("2 LISA test", "LISA test"),
    "collected_test": ("3 collected test", "Collected test"),
}
BM3D_SCOPE = "sign window + 64 px margin"
FULL = "full frame"
# experiment -> method -> (what it is, weights or parameters, where restoration runs)
METHODS = {
    "noise": {
        "none": ("No restoration", "", ""),
        "bm3d_oracle": ("BM3D, true sigma given", "bm3d 4.0.3", BM3D_SCOPE),
        "bm3d_estimated": ("BM3D, sigma estimated from the region (Haar MAD)", "bm3d 4.0.3", BM3D_SCOPE),
        "dncnn_pretrained": ("DnCNN-B, public weights", "data/dncnn/dncnn_color_blind.pth", FULL),
        "dncnn_finetuned": ("DnCNN-B, fine-tuned on LISA train", "data/dncnn/dncnn_finetuned.pth", FULL),
        "dncnn_collected": ("DnCNN-B, LISA model adapted on collected_train (modified method)",
                            "data/dncnn/dncnn_collected.pth", FULL),
        "bm3d_scaled_1.25": ("BM3D, estimated sigma x 1.25 (earlier exploratory run, outside the final plan)",
                             "bm3d 4.0.3", BM3D_SCOPE),
    },
    "blur": {
        "none": ("No restoration", "", ""),
        "oracle": ("Wiener, true PSF given", "K = 0.003", FULL),
        "estimated": ("Wiener, PSF estimated by cepstrum", "K = 0.003", FULL),
        "adaptive": ("Wiener, estimated PSF, K from the (length, noise) lookup", "all bins K = 0.003", FULL),
        "nafnet_pretrained": ("NAFNet, GoPro weights", "data/nafnet/NAFNet-GoPro-width32.pth", FULL),
        "nafnet_finetuned": ("NAFNet, fine-tuned on LISA train", "data/nafnet/NAFNet-LISA-width32.pth", FULL),
        "nafnet_collected": ("NAFNet, LISA model adapted on collected_train (modified method)",
                             "data/nafnet/NAFNet-collected-width32.pth", FULL),
    },
    "combined": {
        "none": ("No restoration", "", ""),
        "bm3d": ("BM3D only (estimated sigma)", "bm3d 4.0.3", BM3D_SCOPE),
        "wiener": ("Wiener only (estimated PSF)", "K lookup, all 0.003", FULL),
        "bm3d_wiener": ("Classical chain: BM3D then Wiener", "as above", FULL + " for both steps"),
        "wiener_bm3d": ("Classical chain: Wiener then BM3D", "as above", "Wiener full frame, BM3D " + BM3D_SCOPE),
        "dncnn": ("DnCNN only (LISA fine-tuned)", "data/dncnn/dncnn_finetuned.pth", FULL),
        "nafnet": ("NAFNet only (LISA fine-tuned)", "data/nafnet/NAFNet-LISA-width32.pth", FULL),
        "dncnn_nafnet": ("AI chain: DnCNN then NAFNet (LISA fine-tuned)", "dncnn_finetuned + NAFNet-LISA", FULL),
        "nafnet_dncnn": ("AI chain: NAFNet then DnCNN (LISA fine-tuned)", "NAFNet-LISA + dncnn_finetuned", FULL),
        "dncnn_nafnet_adapted": ("AI chain: DnCNN then NAFNet (adapted on collected_train, modified method)",
                                 "dncnn_collected + NAFNet-collected", FULL),
        "nafnet_dncnn_adapted": ("AI chain: NAFNet then DnCNN (adapted on collected_train, modified method)",
                                 "NAFNet-collected + dncnn_collected", FULL),
    },
}
CONTRASTS = {  # experiment -> (method, reference): accuracy of method minus accuracy of reference
    "noise": [("bm3d_estimated", "bm3d_oracle"), ("dncnn_finetuned", "dncnn_pretrained"),
              ("dncnn_finetuned", "bm3d_estimated"), ("dncnn_collected", "dncnn_finetuned"),
              ("dncnn_collected", "bm3d_estimated")],
    "blur": [("estimated", "oracle"), ("adaptive", "estimated"), ("nafnet_finetuned", "nafnet_pretrained"),
             ("nafnet_finetuned", "estimated"), ("nafnet_collected", "nafnet_finetuned"),
             ("nafnet_collected", "estimated")],
    "combined": [("bm3d_wiener", "wiener_bm3d"), ("dncnn_nafnet", "nafnet_dncnn"),
                 ("bm3d_wiener", "bm3d"), ("wiener_bm3d", "bm3d"), ("dncnn_nafnet", "dncnn"),
                 ("dncnn_nafnet", "bm3d_wiener"), ("dncnn_nafnet", "wiener_bm3d"),
                 ("dncnn_nafnet_adapted", "dncnn_nafnet"), ("nafnet_dncnn_adapted", "nafnet_dncnn")],
}


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def collect():
    """-> (runs, correct): one dict per run, and (experiment, split, blur_len, sigma, method) -> bools."""
    runs, correct = [], {}

    def add(experiment, split, blur_len, sigma, row, hits, source):
        method = row["method"]
        what, weights, scope = METHODS[experiment].get(method, (method, "", ""))
        stage, dataset = SPLITS[split]
        runs.append(dict(
            stage=stage, dataset=dataset, split=split, samples=len(hits), experiment=experiment,
            blur_len=blur_len, sigma=sigma, method=method, description=what, weights=weights, scope=scope,
            top1=row["top1"], ci_lo=row["ci_lo"], ci_hi=row["ci_hi"], nll=row["nll"], psnr=row["psnr"],
            ssim=row["ssim"], seconds=row.get("seconds", ""), source=source.relative_to(config.ROOT).as_posix()))
        correct[(experiment, split, blur_len, sigma, method)] = hits

    for split in SPLITS:
        table, hits, _ = noise_ablation.files(split)
        if table.exists():
            saved = np.load(hits)
            for r in read(table):
                add("noise", split, 0, int(r["sigma"]), r, saved[f"{r['method']}_{r['sigma']}"], table)
        table = BLUR_RESULTS / split / "summary.csv"
        if table.exists():
            for r in read(table):
                with np.load(table.parent / f"{r['method']}_{r['length']}.npz") as saved:
                    add("blur", split, int(r["length"]), 0, r, saved["correct"], table)
        for table in sorted(COMBINED_RESULTS.glob(f"{split}_L*_s*.csv")):
            saved = np.load(table.with_name(table.stem + "_correct.npz"))
            for r in read(table):
                add("combined", split, int(r["blur_len"]), int(r["sigma"]), r, saved[r["method"]], table)
    return runs, correct


def paired(correct):
    rows = []
    for (experiment, split, blur_len, sigma, method), hits in correct.items():
        for a, b in CONTRASTS[experiment]:
            other = correct.get((experiment, split, blur_len, sigma, b))
            if a == method and other is not None:
                delta = hits.astype(int) - other.astype(int)
                lo, hi = group_ci(delta, split)
                rows.append(dict(dataset=SPLITS[split][1], split=split, experiment=experiment, blur_len=blur_len,
                                 sigma=sigma, method=a, reference=b, delta_top1=delta.mean(), ci_lo=lo, ci_hi=hi,
                                 gained=int((delta == 1).sum()), lost=int((delta == -1).sum())))
    return rows


def chain_orders(runs):
    """Stage 1 decision: per chain, the order with the higher LISA validation top-1 at the
    main combined level (lower NLL breaks a tie). Also the best top-1 of all nine rows."""
    main = {r["method"]: r for r in runs if r["experiment"] == "combined" and r["split"] == "val"
            and (r["blur_len"], r["sigma"]) == (config.COMBINED["blur_len"], config.COMBINED["sigma"])}
    if not {"bm3d_wiener", "wiener_bm3d", "dncnn_nafnet", "nafnet_dncnn"} <= set(main):
        return None

    def better(a, b):
        return max(a, b, key=lambda m: (float(main[m]["top1"]), -float(main[m]["nll"])))

    return dict(classical=better("bm3d_wiener", "wiener_bm3d"), ai=better("dncnn_nafnet", "nafnet_dncnn"),
                best=max(float(r["top1"]) for r in main.values()))


def real_noise_runs():
    """-> (runs, differences, markdown lines) of tsr.real_noise; empty before it has been run."""
    table = real_noise.RESULTS / "summary.csv"
    if not table.exists():
        return [], [], []
    dataset, source = "Phone pairs (real noise)", table.relative_to(config.ROOT).as_posix()
    runs = [dict(stage="4 real noise", dataset=dataset, split="phone_pairs", samples=r["samples"],
                 experiment="real_noise", blur_len=0, sigma="", method=r["method"],
                 description=real_noise.METHODS[r["method"]][0], weights=METHODS["noise"].get(r["method"], ("", ""))[1],
                 scope="112 px window" if r["method"] in real_noise.RESTORED else "", top1=r["top1"],
                 ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], nll=r["nll"], psnr=r["psnr"], ssim=r["ssim"],
                 seconds=r["seconds"], source=source) for r in read(table)]
    differences = [dict(dataset=dataset, split="phone_pairs", experiment="real_noise", blur_len=0, sigma="",
                        method=d["method"], reference=d["reference"], delta_top1=float(d["delta_top1"]),
                        ci_lo=float(d["ci_lo"]), ci_hi=float(d["ci_hi"]), gained=d["gained"], lost=d["lost"])
                   for d in read(real_noise.RESULTS / "paired_differences.csv")]
    out = ["", f"## {dataset}: {runs[0]['samples']} collected sign windows, stage 4", "",
           f"Each window was shown on a monitor and photographed twice: `clean` at {real_noise.CAPTURE['clean']}, "
           f"the noisy input at {real_noise.CAPTURE['noisy']}. No noise is added. Restoration runs on the 112 px "
           "window. PSNR is against the low-ISO photo after fitting one gain and offset per channel, because the "
           "two photos differ in exposure.", "",
           "| method | description | top-1 % [95% interval] | PSNR dB |", "|---|---|---|---|"]
    out += [f"| `{r['method']}` | {r['description']} | {100 * float(r['top1']):.1f} [{100 * float(r['ci_lo']):.1f}, "
            f"{100 * float(r['ci_hi']):.1f}] | {float(r['psnr']):.2f} |" for r in runs]
    out += ["", "Paired top-1 differences in points (method minus reference, same samples):", "",
            "| method | reference | difference [95% interval] | gained / lost |", "|---|---|---|---|"]
    out += [f"| `{d['method']}` | `{d['reference']}` | {100 * d['delta_top1']:+.1f} [{100 * d['ci_lo']:+.1f}, "
            f"{100 * d['ci_hi']:+.1f}] | {d['gained']} / {d['lost']} |" for d in differences]
    table = real_combined.RESULTS / "summary.csv"
    if not table.exists():
        return runs, differences, out
    source = table.relative_to(config.ROOT).as_posix()
    combined = [dict(stage="4 real noise", dataset=dataset, split="phone_pairs", samples=r["samples"],
                     experiment="real_combined", blur_len=r["blur_len"], sigma="", method=r["method"],
                     description=METHODS["combined"][r["method"]][0], weights=METHODS["combined"][r["method"]][1],
                     scope="112 px window" if r["method"] != "none" else "", top1=r["top1"], ci_lo=r["ci_lo"],
                     ci_hi=r["ci_hi"], nll=r["nll"], psnr=r["psnr"], ssim=r["ssim"], seconds="", source=source)
                for r in read(table)]
    steps = [dict(dataset=dataset, split="phone_pairs", experiment="real_combined", blur_len=d["blur_len"], sigma="",
                  method=d["method"], reference=d["reference"], delta_top1=float(d["delta_top1"]),
                  ci_lo=float(d["ci_lo"]), ci_hi=float(d["ci_hi"]), gained=d["gained"], lost=d["lost"])
             for d in read(real_combined.RESULTS / "paired_differences.csv")]
    levels = list(dict.fromkeys(r["blur_len"] for r in combined))
    out += ["", f"## {dataset}: combined, blur plus real noise", "",
            "The low-ISO window is blurred, then the noise of the high-ISO photo of the same window is added. "
            "Top-1 % [95% interval] / PSNR dB", "",
            "| method | description | " + " | ".join(f"L {v} + real noise" for v in levels) + " |",
            "|---|---|" + "---|" * len(levels)]
    for method in dict.fromkeys(r["method"] for r in combined):
        cells = {r["blur_len"]: f"{100 * float(r['top1']):.1f} [{100 * float(r['ci_lo']):.1f}, "
                                f"{100 * float(r['ci_hi']):.1f}] / {float(r['psnr']):.2f}"
                 for r in combined if r["method"] == method}
        out.append(f"| `{method}` | {METHODS['combined'][method][0]} | " + " | ".join(cells[v] for v in levels) + " |")
    out += ["", "Paired top-1 differences in points (method minus reference, same samples):", "",
            "| method | reference | level | difference [95% interval] | gained / lost |", "|---|---|---|---|---|"]
    out += [f"| `{d['method']}` | `{d['reference']}` | L {d['blur_len']} | {100 * d['delta_top1']:+.1f} "
            f"[{100 * d['ci_lo']:+.1f}, {100 * d['ci_hi']:+.1f}] | {d['gained']} / {d['lost']} |"
            for d in sorted(steps, key=lambda d: real_combined.CONTRASTS.index((d["method"], d["reference"])))]
    return runs + combined, differences + steps, out


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "missing"


def level(r):
    if r["experiment"] == "noise":
        return f"sigma {r['sigma']}"
    if r["experiment"] == "blur":
        return f"L {r['blur_len']}"
    return f"L {r['blur_len']} + sigma {r['sigma']}"


def markdown(runs, differences):
    out = ["# Final results", "",
           "Generated by `python -m tsr.report` from the result files named in the `source` column of",
           "`all_runs.csv`. One run = one method at one degradation level over one whole split.", "",
           "## Frozen configuration", "",
           f"- Code: commit `{subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, cwd=config.ROOT).stdout.strip()}`"
           " plus the uncommitted working tree at the time of the runs.",
           f"- Classifier: frozen ResNet-18, {config.WINDOW} px window upsampled x{config.UPSAMPLE}, "
           f"`data/classifier.pt` (sha256 {sha256(config.CHECKPOINT)}).",
           f"- Noise: additive Gaussian, sigma in {config.NOISE_SIGMAS}; blur: linear PSF, length in "
           f"{config.BLUR_LENGTHS} px, per-frame angle; combined: blur {config.COMBINED['blur_len']} px then "
           f"sigma {config.COMBINED['sigma']}. Noise field and blur angle are seeded by the file name.",
           f"- Wiener settings: `results/motion_blur/wiener.json` (sha256 {sha256(SETTINGS)}), tuned on blur-only "
           "LISA validation images and reused unchanged in the combined experiment.",
           "- BM3D restores the sign window plus a 64 px margin, except in `bm3d_wiener`, where the Wiener step "
           "needs the whole denoised frame.", "- Weights:"]
    for path in sorted({m[1] for e in ("noise", "blur") for m in METHODS[e].values() if m[1].startswith("data/")}):
        out.append(f"  - `{path}` sha256 {sha256(config.ROOT / path)}")
    out += ["- Splits:"]
    for split, (stage, dataset) in SPLITS.items():
        rows = load_manifest(split)
        out.append(f"  - `{split}`: {dataset}, {len(rows)} samples, {len({r['group'] for r in rows})} groups (stage {stage})")
    orders = chain_orders(runs)
    if orders:
        out += ["", "## Stage 1 decisions (LISA validation, combined)", "",
                f"- Classical chain order: `{orders['classical']}`; AI chain order: `{orders['ai']}` "
                "(higher top-1, lower NLL on a tie).",
                f"- Best of the nine rows: {100 * orders['best']:.1f}%. Rule fixed in advance: add the milder level "
                "(blur 10 + sigma 15) on LISA only if every row is below 30%. "
                + ("So the milder level is run." if orders["best"] < 0.3 else "So the milder level is not run.")]
    for split, (stage, dataset) in sorted(SPLITS.items(), key=lambda kv: kv[1]):
        for experiment in METHODS:
            sel = [r for r in runs if r["split"] == split and r["experiment"] == experiment]
            if not sel:
                continue
            levels = list(dict.fromkeys(level(r) for r in sorted(sel, key=lambda r: (r["blur_len"], r["sigma"]))))
            out += ["", f"## {dataset}: {experiment} ({sel[0]['samples']} samples, stage {stage})", "",
                    "Top-1 % [95% group-bootstrap interval] / PSNR dB", "",
                    "| method | description | " + " | ".join(levels) + " |", "|---|---|" + "---|" * len(levels)]
            for method in dict.fromkeys([*METHODS[experiment], *(r["method"] for r in sel)]):
                cells = {level(r): f"{100 * float(r['top1']):.1f} [{100 * float(r['ci_lo']):.1f}, "
                                   f"{100 * float(r['ci_hi']):.1f}] / {float(r['psnr']):.2f}"
                         for r in sel if r["method"] == method}
                if cells:
                    what = METHODS[experiment].get(method, (method,))[0]
                    out.append(f"| `{method}` | {what} | " + " | ".join(cells.get(v, "") for v in levels) + " |")
            diffs = [d for d in differences if d["split"] == split and d["experiment"] == experiment]
            if diffs:
                out += ["", "Paired top-1 differences in points (method minus reference, same samples):", "",
                        "| method | reference | level | difference [95% interval] | gained / lost |", "|---|---|---|---|---|"]
                for d in sorted(diffs, key=lambda d: (CONTRASTS[experiment].index((d["method"], d["reference"])),
                                                      d["blur_len"], d["sigma"])):
                    out.append(f"| `{d['method']}` | `{d['reference']}` | {level(d)} | {100 * d['delta_top1']:+.1f} "
                               f"[{100 * d['ci_lo']:+.1f}, {100 * d['ci_hi']:+.1f}] | {d['gained']} / {d['lost']} |")
    return "\n".join(out) + "\n"


def main():
    FINAL.mkdir(parents=True, exist_ok=True)
    runs, correct = collect()
    differences = paired(correct)
    real_runs, real_differences, real_lines = real_noise_runs()
    for name, rows in (("all_runs.csv", runs + real_runs), ("paired_differences.csv", differences + real_differences)):
        with open(FINAL / name, "w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (FINAL / "RESULTS.md").write_text(markdown(runs, differences) + "\n".join(real_lines) + "\n" * bool(real_lines),
                                      encoding="utf-8")
    print(f"{len(runs + real_runs)} runs, {len(differences + real_differences)} paired differences -> {FINAL}")
    print("stage 1 decisions:", chain_orders(runs))


if __name__ == "__main__":
    main()
