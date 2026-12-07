"""Load annotated phone photographs for the held-out motion-blur comparison."""
import csv

import numpy as np
from PIL import Image, ImageOps

from . import config
from .data import load_manifest

MANIFEST = config.ROOT / "data" / "photos" / "manifest.csv"


def photo_size(width, height):
    scale = min(1, 1024 / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def load_photos(manifest=MANIFEST):
    if not manifest.exists():
        raise FileNotFoundError(f"Add your annotated photo manifest at {manifest}. See README.md.")
    classes = {r["cls"]: r["label"] for r in load_manifest("train")}
    rows, sizes = [], {}
    root = manifest.parent.resolve()
    with manifest.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"file", "cls", "group", "x1", "y1", "x2", "y2"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected CSV columns: {', '.join(sorted(required))}")
        for r in reader:
            file = r["file"]
            if file not in sizes:
                path = (root / file).resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f"Photo outside the manifest directory: {file}")
                with Image.open(path) as im:
                    sizes[file] = ImageOps.exif_transpose(im).size
            w, h = sizes[file]
            new_w, new_h = photo_size(w, h)
            x1, y1, x2, y2 = (float(r[col]) for col in ("x1", "y1", "x2", "y2"))
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and r["group"].strip()):
                raise ValueError(f"Invalid box or physical sign group on CSV line {reader.line_num}")
            rows.append(dict(file=file, group=r["group"], label=classes[r["cls"]],
                             cx=min(new_w - 1, round((x1 + x2) * new_w / (2 * w))),
                             cy=min(new_h - 1, round((y1 + y2) * new_h / (2 * h)))))
    if not rows:
        raise ValueError("The photo manifest has no sign annotations")

    def load_frame(file):
        with Image.open(root / file) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            return np.asarray(rgb.resize(photo_size(*rgb.size), Image.Resampling.LANCZOS))

    return rows, load_frame
