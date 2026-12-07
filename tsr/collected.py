"""Build data/collected_manifest.csv from collected/annotations.csv (our own frames).

    python -m tsr.collected

annotations.csv has one row per sign: file, cls, x1, y1, x2, y2, sign_id, with the box in
pixels of the original image. Boxes are rescaled here to the downscaled frame that
load_clean_frame returns, so the rows read like LISA rows.

Signs are split by recording day (collected/meta.csv: file, datetime, night) into
collected_train and collected_val, used to adapt the learned models to our camera, and
collected_test, used once for the final evaluation. Validation and test keep one frame
per sign: the one whose sign is closest in size to the median LISA sign, so that a given
sigma or blur length is as strong relative to the sign as on LISA. Training keeps every
frame.
"""
import collections
import csv
import random

import numpy as np
from PIL import Image

from . import config
from .data import load_manifest

DEV_SIGNS = {"collected_train": 130, "collected_val": 70}  # the other signs are the test set


def split_by_day(day_of, night):
    """sign -> split. Whole days go to one split; among 300 shuffles of the days keep the
    one closest to DEV_SIGNS in size and to the overall share of night signs."""
    days = sorted(set(day_of.values()))
    size = collections.Counter(day_of.values())
    dark = collections.Counter(d for s, d in day_of.items() if night[s])
    share = sum(dark.values()) / len(day_of)
    best = None
    for seed in range(300):
        order = days[:]
        random.Random(seed).shuffle(order)
        part, count, nights = {}, collections.Counter(), collections.Counter()
        for d in order:
            split = next((s for s, n in DEV_SIGNS.items() if count[s] < n), "collected_test")
            part[d] = split
            count[split] += size[d]
            nights[split] += dark[d]
        deviation = sum(abs(count[s] - n) + abs(nights[s] - share * n) for s, n in DEV_SIGNS.items())
        if best is None or deviation < best[0]:
            best = deviation, part
    return {s: best[1][d] for s, d in day_of.items()}


def main():
    lisa = load_manifest()
    label = {r["cls"]: r["label"] for r in lisa}
    target = float(np.median([max(r["x2"] - r["x1"], r["y2"] - r["y1"]) for r in lisa]))
    with open(config.COLLECTED / "annotations.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(config.COLLECTED / "meta.csv", newline="") as f:
        meta = {r["file"]: r for r in csv.DictReader(f)}
    day = {file: r["datetime"][:10] for file, r in meta.items()}
    split = split_by_day({r["sign_id"]: day[r["file"]] for r in rows},
                         {r["sign_id"]: meta[r["file"]]["night"] == "True" for r in rows})
    group = {s: i for i, s in enumerate(sorted(split))}
    scale = {}
    kept = collections.defaultdict(list)  # sign -> [(distance from the target size, row)]
    for r in rows:
        if r["file"] not in scale:
            with Image.open(config.COLLECTED / "images" / r["file"]) as image:
                scale[r["file"]] = config.LONG_SIDE / max(image.size)
        x1, y1, x2, y2 = (round(int(r[k]) * scale[r["file"]]) for k in ("x1", "y1", "x2", "y2"))
        kept[r["sign_id"]].append((abs(max(x2 - x1, y2 - y1) - target), dict(
            file=f"collected/images/{r['file']}", cls=r["cls"], label=label[r["cls"]],
            x1=x1, y1=y1, x2=x2, y2=y2, cx=(x1 + x2) // 2, cy=(y1 + y2) // 2,
            camera="dash", group=group[r["sign_id"]], split=split[r["sign_id"]])))
    recs = []
    for sign in sorted(kept):
        frames = kept[sign]
        if split[sign] != "collected_train":
            frames = [min(frames, key=lambda f: f[0])]
        recs.extend(rec for _, rec in frames)
    with open(config.COLLECTED_MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    print(f"{len(rows)} annotations, {len(split)} signs -> {config.COLLECTED_MANIFEST}")
    splits = [*DEV_SIGNS, "collected_test"]
    count = collections.Counter((r["split"], r["cls"]) for r in recs)
    print(f"{'class':20s}" + "".join(f"{s[10:]:>7s}" for s in splits))
    for cls in sorted(label, key=label.get):
        print(f"{cls:20s}" + "".join(f"{count[(s, cls)]:7d}" for s in splits))
    print(f"{'samples':20s}" + "".join(f"{sum(r['split'] == s for r in recs):7d}" for s in splits))
    print(f"{'signs':20s}" + "".join(f"{sum(v == s for v in split.values()):7d}" for s in splits))
    print(f"{'days':20s}" + "".join(f"{len({day[r['file'][17:]] for r in recs if r['split'] == s}):7d}" for s in splits))


if __name__ == "__main__":
    main()
