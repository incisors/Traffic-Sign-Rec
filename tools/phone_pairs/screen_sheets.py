"""128 daytime classifier windows on four 3840x2160 sheets (4 x 8), to be shown full screen on a
4K monitor and photographed with a phone at several ISO settings (real sensor noise).

    python tools/phone_pairs/screen_sheets.py OUT_DIR
Writes sheet_1..4.png, windows/NNN.png (the 112x112 digital windows) and samples.csv.
"""
import csv
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from tsr import config  # noqa: E402
from tsr.classifier import load_classifier, logits  # noqa: E402
from tsr.data import crop_window, load_clean_frame, load_manifest  # noqa: E402

PER_CLASS = {"yield": 3}       # the rest share 125 as evenly as possible
TOTAL, SEED = 128, 0
W, H, ROWS, COLS = 3840, 2160, 4, 8
SCALE = 4                        # nearest-neighbour: one window pixel = 4x4 screen pixels
TILE = config.WINDOW * SCALE     # 448
GAP_X, LABEL_H, GAP_Y = 16, 40, 12
X0 = (W - (COLS * TILE + (COLS - 1) * GAP_X)) // 2
PITCH_Y = TILE + LABEL_H + GAP_Y
Y0 = (H - (ROWS * PITCH_Y - GAP_Y)) // 2
MARK = 64                        # corner markers: white square with a black centre
GREYS = (64, 128, 192)           # flat patches for measuring the captured noise level
BG = 24


def pick(rows):
    """One frame per sign; prefer collected_test signs, fill from the other splits."""
    meta = {r["file"]: r for r in csv.DictReader(open(PROJECT / "collected" / "meta.csv", newline=""))}
    target = {}
    by_sign = {}
    for r in rows:
        m = meta[r["file"].split("/")[-1]]
        if m["night"] == "True":
            continue
        r["sign_id"], r["night"] = m["sign_id"], False
        size = max(int(r["x2"]) - int(r["x1"]), int(r["y2"]) - int(r["y1"]))
        r["size_1024"] = size
        by_sign.setdefault(m["sign_id"], []).append(r)
    lisa = load_manifest()  # same frame choice as tsr.collected: closest to the median LISA sign
    lisa_median = float(np.median([max(int(r["x2"]) - int(r["x1"]), int(r["y2"]) - int(r["y1"])) for r in lisa]))
    for s, frames in by_sign.items():
        target[s] = min(frames, key=lambda f: abs(f["size_1024"] - lisa_median))
    classes = sorted({r["cls"] for r in target.values()})
    rest = [c for c in classes if c not in PER_CLASS]
    left = TOTAL - sum(PER_CLASS.values())
    quota = dict(PER_CLASS)
    for i, c in enumerate(rest):
        quota[c] = left // len(rest) + (i < left % len(rest))
    rng = random.Random(SEED)
    chosen = []
    for c in classes:
        signs = sorted(s for s, r in target.items() if r["cls"] == c)
        rng.shuffle(signs)
        signs.sort(key=lambda s: target[s]["split"] != "collected_test")  # stable: test first
        assert len(signs) >= quota[c], (c, len(signs), quota[c])
        chosen += [target[s] for s in signs[:quota[c]]]
    rng.shuffle(chosen)  # mix classes across sheets and positions
    return chosen


def marker(draw, x, y):
    draw.rectangle([x, y, x + MARK - 1, y + MARK - 1], fill=(255, 255, 255))
    q = MARK // 4
    draw.rectangle([x + q, y + q, x + MARK - q - 1, y + MARK - q - 1], fill=(0, 0, 0))


def main(out):
    out = Path(out)
    (out / "windows").mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(config.COLLECTED_MANIFEST, newline="")))
    names = {int(r["label"]): r["cls"] for r in rows}
    chosen = pick(rows)
    wins, frame, file = [], None, None
    for r in sorted(chosen, key=lambda r: r["file"]):
        if r["file"] != file:
            file, frame = r["file"], load_clean_frame(r["file"])
        r["win"] = crop_window(frame, int(r["cx"]), int(r["cy"]))
    model = load_classifier()
    prob = logits(model, np.stack([r["win"] for r in chosen])).softmax(1).numpy()
    font = ImageFont.truetype("arial.ttf", 30)
    recs = []
    for sheet in range(len(chosen) // (ROWS * COLS)):
        img = Image.new("RGB", (W, H), (BG, BG, BG))
        d = ImageDraw.Draw(img)
        for x, y in ((8, 8), (W - 8 - MARK, 8), (8, H - 8 - MARK), (W - 8 - MARK, H - 8 - MARK)):
            marker(d, x, y)
        for i, g in enumerate(GREYS):  # top and bottom margins, centred
            for y in (8, H - 8 - MARK):
                x = W // 2 + (i - 1) * (MARK + 24) - MARK // 2
                d.rectangle([x, y, x + MARK - 1, y + MARK - 1], fill=(g, g, g))
        for k in range(ROWS * COLS):
            n = sheet * ROWS * COLS + k
            r, row, col = chosen[n], k // COLS, k % COLS
            x, y = X0 + col * (TILE + GAP_X), Y0 + row * PITCH_Y
            Image.fromarray(r["win"]).save(out / "windows" / f"{n + 1:03d}.png")
            img.paste(Image.fromarray(r["win"]).resize((TILE, TILE), Image.NEAREST), (x, y))
            d.text((x + TILE // 2, y + TILE + LABEL_H // 2), f"{n + 1:03d}", fill=(230, 230, 230),
                   font=font, anchor="mm")
            p = prob[n]
            recs.append(dict(id=f"{n + 1:03d}", sheet=sheet + 1, row=row + 1, col=col + 1,
                             screen_x=x, screen_y=y, screen_size=TILE, scale=SCALE,
                             cls=r["cls"], label=r["label"], sign_id=r["sign_id"], split=r["split"],
                             file=r["file"], cx=r["cx"], cy=r["cy"],
                             x1=r["x1"], y1=r["y1"], x2=r["x2"], y2=r["y2"], box_size_1024=r["size_1024"],
                             clean_pred=names[int(p.argmax())], clean_conf=round(float(p.max()), 4),
                             clean_correct=names[int(p.argmax())] == r["cls"],
                             clean_p_true=round(float(p[int(r["label"])]), 4)))
        img.save(out / f"sheet_{sheet + 1}.png")
    with open(out / "samples.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    print(f"{len(recs)} samples, clean accuracy {sum(r['clean_correct'] for r in recs)}/{len(recs)}")


if __name__ == "__main__":
    main(sys.argv[1])
