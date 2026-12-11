"""Find the four corner markers (white square, black centre) in each phone photo; save overlays."""
import glob
import sys

import cv2
import numpy as np


def find_markers(img):
    """Centres of the four markers (TL, TR, BL, BR) in full-resolution pixels."""
    s = 4
    g = cv2.cvtColor(cv2.resize(img, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    cands = []
    for t in (60, 80, 100, 120, 150):
        _, b = cv2.threshold(g, t, 255, cv2.THRESH_BINARY)
        cs, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            continue
        for i, c in enumerate(cs):
            child = hier[0][i][2]
            if child < 0 or hier[0][i][3] >= 0:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if not (8 <= w <= 40 and 0.75 < w / h < 1.33):
                continue
            if cv2.contourArea(c) < 0.7 * w * h:
                continue
            ic = cs[child]
            ia = cv2.contourArea(ic)
            if not (0.12 < ia / (w * h) < 0.45):
                continue
            m = cv2.moments(ic)
            cands.append((m["m10"] / m["m00"] * s, m["m01"] / m["m00"] * s))
    cands = np.array(cands)
    H, W = img.shape[:2]
    out = []
    for cx, cy in ((0, 0), (W, 0), (0, H), (W, H)):
        d = np.hypot(cands[:, 0] - cx, cands[:, 1] - cy)
        near = cands[np.abs(d - d.min()) < 20]
        out.append(near.mean(0))
    return np.array(out, np.float32)


if __name__ == "__main__":
    for f in sorted(glob.glob(sys.argv[1] + "/*.jpg")):
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        p = find_markers(img)
        print(f[-12:], np.round(p).astype(int).tolist())
        for x, y in p:
            cv2.circle(img, (int(x), int(y)), 40, (0, 255, 0), 8)
        cv2.imencode(".jpg", cv2.resize(img, None, fx=0.25, fy=0.25))[1].tofile(sys.argv[2] + "/" + f[-12:])
