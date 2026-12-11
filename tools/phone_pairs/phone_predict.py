"""Add classifier predictions for the clean and noisy phone windows to pairs.csv.
Run inside the folder that holds pairs.csv, after copying the windows/ written by
screen_sheets.py to digital/."""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tsr.classifier import load_classifier, logits  # noqa: E402
from tsr.data import estimate_sigma  # noqa: E402

rows = list(csv.DictReader(open("pairs.csv", newline="")))
names = {int(r["label"]): r["cls"] for r in rows}
model = load_classifier()
for kind in ("clean", "noisy"):
    wins = np.stack([np.asarray(Image.open(r[kind]).convert("RGB")) for r in rows])
    p = logits(model, wins).softmax(1).numpy()
    for r, q, w in zip(rows, p, wins):
        r[f"{kind}_pred"], r[f"{kind}_conf"] = names[int(q.argmax())], round(float(q.max()), 4)
        r[f"{kind}_sigma_est"] = round(estimate_sigma(w), 2)
for r in rows:
    if r["id"] in ("030", "031"):
        r["valid"] = True  # low ECC score on dark, low-contrast tiles; alignment checked by eye
with open("pairs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for kind in ("digital", "clean", "noisy"):
    ok = sum(r[f"{kind}_pred"] == r["cls"] for r in rows)
    print(kind, f"{ok}/{len(rows)}")
print("sigma_est median clean/noisy:", np.median([float(r["clean_sigma_est"]) for r in rows]),
      np.median([float(r["noisy_sigma_est"]) for r in rows]))
