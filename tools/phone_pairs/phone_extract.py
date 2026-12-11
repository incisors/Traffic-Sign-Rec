"""Cut the 128 windows back out of the phone photos of the four screen sheets and pair them.

    python tools/phone_pairs/phone_extract.py PHOTO_DIR SHEET_DIR OUT_DIR    # needs opencv-python

PHOTO_DIR holds 8 photos: the 4 low-ISO (clean) ones first, then the 4 high-ISO (noisy) ones,
each group in sheet order 1-4 (file names sort that way). For each photo the corner markers
give a homography to screen pixels; each tile is then refined by ECC (affine) against the
digital tile, warped to 448x448 screen pixels and area-downsampled to the 112x112 window.
"""
import csv
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

from phone_markers import find_markers

W, H, MARK, TILE = 3840, 2160, 64, 448
SCREEN_MARKS = np.float32([[40, 40], [W - 40, 40], [40, H - 40], [W - 40, H - 40]])
GREYS = (64, 128, 192)


def homography(found):
    """From the four marker centres; a marker that disagrees with the other three (out of
    frame, mis-detected) is replaced by the affine prediction from those three."""
    err, pred, skew = [], [], []
    for k in range(4):
        rest = [i for i in range(4) if i != k]
        A = cv2.getAffineTransform(SCREEN_MARKS[rest], found[rest])
        pred.append(A @ np.append(SCREEN_MARKS[k], 1))
        err.append(np.hypot(*(pred[k] - found[k])))
        sv = np.linalg.svd(A[:, :2], compute_uv=False)
        skew.append(sv[0] / sv[1])  # ~1 for a roughly frontal photo; a wrong marker shears it
    k = int(np.argmin(skew))  # the marker whose removal leaves the most consistent three
    if err[k] > 400:  # perspective alone moves a corner by ~100 px; a wrong marker by far more
        found = found.copy()
        found[k] = pred[k]
        print(f"  marker {k} replaced by prediction {np.round(pred[k])} (off by {err[k]:.0f} px)")
    return cv2.getPerspectiveTransform(SCREEN_MARKS, found)  # screen -> photo


def warp(photo, Hs, x, y, size, A=None):
    """size x size screen-pixel patch at (x, y), optionally through an extra affine A in
    patch coordinates (patch -> patch), sampled from the photo."""
    T = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)
    M = Hs @ T
    if A is not None:
        M = M @ np.vstack([A, [0, 0, 1]])
    return cv2.warpPerspective(photo, M, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def inside(Hs, x, y, shape):
    c = np.float32([[x, y], [x + TILE, y], [x, y + TILE], [x + TILE, y + TILE]]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(c, Hs).reshape(-1, 2)
    return bool((p[:, 0] >= 0).all() and (p[:, 0] < shape[1]).all() and (p[:, 1] >= 0).all() and (p[:, 1] < shape[0]).all())


def ecc(ref, patch):
    """Affine warp (patch coords) aligning patch to ref, grayscale; identity if ECC fails."""
    r = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    A = np.eye(2, 3, dtype=np.float32)
    try:
        cc, A = cv2.findTransformECC(r, p, A, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 9)
    except cv2.error:
        return np.eye(2, 3, dtype=np.float32), float("nan")
    return A, float(cc)


def patch_noise(photo, Hs):
    """Noise std of the six flat grey patches, at screen scale (1:1) and at window scale (/4)."""
    out = []
    for i, g in enumerate(GREYS):
        x = W // 2 + (i - 1) * (MARK + 24) - MARK // 2
        for y in (8, H - 8 - MARK):
            p = warp(photo, Hs, x + 12, y + 12, 40).astype(np.float32)
            q = cv2.resize(p, (10, 10), interpolation=cv2.INTER_AREA)
            out.append((g, p.reshape(-1, 3).std(0).mean(), q.reshape(-1, 3).std(0).mean(), p.mean()))
    return out


def main(photo_dir, sheet_dir, out_dir):
    photos = sorted(glob.glob(str(Path(photo_dir) / "*.jpg")))
    assert len(photos) == 8, photos
    out = Path(out_dir)
    for d in ("clean", "noisy", "clean_448", "noisy_448"):
        (out / d).mkdir(parents=True, exist_ok=True)
    samples = list(csv.DictReader(open(Path(sheet_dir) / "samples.csv", newline="")))
    sheets = {s: cv2.imread(str(Path(sheet_dir) / f"sheet_{s}.png")) for s in range(1, 5)}
    info, noise = {}, []
    for k, f in enumerate(photos):
        kind, sheet = ("clean", "noisy")[k // 4], k % 4 + 1
        print(kind, sheet, Path(f).name)
        photo = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        Hs = homography(find_markers(photo))
        for g, s1, s4, m in patch_noise(photo, Hs):
            noise.append(dict(kind=kind, sheet=sheet, grey=g, mean=round(m, 1),
                              sigma_screen=round(s1, 2), sigma_window=round(s4, 2)))
        for r in (r for r in samples if int(r["sheet"]) == sheet):
            x, y = int(r["screen_x"]), int(r["screen_y"])
            ok = inside(Hs, x, y, photo.shape)
            ref = sheets[sheet][y:y + TILE, x:x + TILE]
            A, cc = ecc(ref, warp(photo, Hs, x, y, TILE)) if ok else (None, float("nan"))
            tile = warp(photo, Hs, x, y, TILE, A)
            win = cv2.resize(tile, (112, 112), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"{kind}_448" / f"{r['id']}.png"), tile)
            cv2.imwrite(str(out / kind / f"{r['id']}.png"), win)
            info[(kind, r["id"])] = dict(photo=Path(f).name, in_frame=ok, ecc=round(cc, 4),
                                         shift=round(float(np.hypot(A[0, 2], A[1, 2])), 1) if A is not None else "")
    rows = []
    for r in samples:
        c, n = info[("clean", r["id"])], info[("noisy", r["id"])]
        rows.append(dict(id=r["id"], cls=r["cls"], label=r["label"], sign_id=r["sign_id"], split=r["split"],
                         sheet=r["sheet"], digital=f"digital/{r['id']}.png",
                         clean=f"clean/{r['id']}.png", noisy=f"noisy/{r['id']}.png",
                         clean_photo=c["photo"], noisy_photo=n["photo"],
                         clean_ecc=c["ecc"], noisy_ecc=n["ecc"],
                         valid=c["in_frame"] and n["in_frame"] and c["ecc"] > 0.5 and n["ecc"] > 0.3,
                         digital_pred=r["clean_pred"], digital_conf=r["clean_conf"]))
    with open(out / "pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "grey_patch_noise.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(noise[0]))
        w.writeheader()
        w.writerows(noise)
    print("invalid:", [(r["id"], r["clean_ecc"], r["noisy_ecc"]) for r in rows if not r["valid"]])


if __name__ == "__main__":
    main(*sys.argv[1:4])
