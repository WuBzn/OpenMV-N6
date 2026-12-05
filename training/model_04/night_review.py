"""Candidate boxes of the 1205 night frames, and crop grids to judge them by eye.

    python -B night_review.py build <set>                              -> dataset/night_review/<set>/<kind>.csv
    python -B night_review.py grid <set> <kind> <start> <count> <out.jpg>
    python -B night_review.py zoom <set> <kind> <out.jpg> id id ...   (big tiles of the given ids)

Sets: night = 1205 clips 1-41 (train + val), test = the 1204 test frames (night,
fixed by hand: to check the decisions against).

Candidates (xyxy normalized, after the autolabel rules; label = score >= 0.4),
shuffled with seed 0 so a grid of the first ids is a random sample:
  person  every person label box
  rare    every bus / truck / bicycle label box
  unsure  teacher boxes 0.2-0.4, >= 20 px tall at 400, with IoU < 0.3 to every label box
  car     car label boxes >= 20 px tall, taller than wide (w/h < 0.95 in pixels) and
          score < 0.65: at night mostly a scooter's rear with its tail light
  car2    car label boxes >= 20 px tall, w/h < 0.95 with score >= 0.65, or
          w/h 0.95-1.1 with score < 0.65 (fewer scooters; ids 0-29 judged)
The decisions go to dataset/night_review/<set>/decisions.txt, applied by fix_night.py.
Run from training/model_04.
"""
import csv
import random
import sys

import cv2
import numpy as np

from autolabel import DATA, apply_rules, read_yolo, to_xyxy

OUT = DATA / "night_review"
NAMES = ("bic", "bus", "car", "moto", "pers", "truck")
TILE = 160


def iou(a, b):
    ix = max(0, min(a[3], b[3]) - max(a[1], b[1])) * max(0, min(a[4], b[4]) - max(a[2], b[2]))
    return ix / ((a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - ix + 1e-9)


def frames(which):
    for r in csv.DictReader(open(DATA / "manifest.csv")):
        if which == "night" and r["source"].startswith("1205") and int(r["clip"]) <= 41:
            yield r["split"], r["image"][:-4]
        if which == "test" and r["source"] == "1204_m1_recorder_256" and r["split"] == "test":
            yield r["split"], r["image"][:-4]


def boxes(split, stem):
    t = apply_rules([to_xyxy(b) for b in read_yolo(DATA / "teacher" / split / (stem + ".txt"))])
    return [b for b in t if b[5] >= 0.4], [b for b in t if b[5] < 0.4]


def car_kind(b):
    if b[0] != 2 or (b[4] - b[2]) * 400 < 20:
        return None
    aspect = (b[3] - b[1]) * 640 / ((b[4] - b[2]) * 400)
    if aspect < 0.95:
        return "car" if b[5] < 0.65 else "car2"
    return "car2" if aspect < 1.1 and b[5] < 0.65 else None


def build(which):
    out = OUT / which
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, stem in frames(which):
        lab, uns = boxes(split, stem)
        for b in lab:
            kind = "person" if b[0] == 4 else "rare" if b[0] in (0, 1, 5) else car_kind(b)
            if kind:
                rows.append((kind, split, stem, b[0], "%.3f" % b[5]) + tuple("%.5f" % v for v in b[1:5]))
        for u in uns:
            if (u[4] - u[2]) * 400 >= 20 and all(iou(u, l) < 0.3 for l in lab):
                rows.append(("unsure", split, stem, u[0], "%.3f" % u[5]) + tuple("%.5f" % v for v in u[1:5]))
    for kind in ("person", "rare", "unsure", "car", "car2"):
        sel = [r for r in rows if r[0] == kind]
        random.Random(0).shuffle(sel)
        with open(out / (kind + ".csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("id", "split", "stem", "cls", "score", "x1", "y1", "x2", "y2"))
            for i, r in enumerate(sel):
                w.writerow((i,) + r[1:])
        print(kind, len(sel))


def grid(which, kind, start, count, out, ids=None, tile=None, per_row=8):
    """Crops of the candidates (yellow) with the frame's other label boxes (grey)."""
    global TILE
    TILE = tile or TILE
    rows = list(csv.DictReader(open(OUT / which / (kind + ".csv"))))
    rows = [r for r in rows if int(r["id"]) in ids] if ids else rows[start:start + count]
    tiles = []
    for r in rows:
        img = cv2.imdecode(np.fromfile(str(DATA / "images" / r["split"] / (r["stem"] + ".jpg")), np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        lab, _ = boxes(r["split"], r["stem"])
        x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        X1, Y1, X2, Y2 = x1 * W, y1 * H, x2 * W, y2 * H
        side = max(X2 - X1, Y2 - Y1) * 2.0 + 40
        cx, cy = (X1 + X2) / 2, (Y1 + Y2) / 2
        a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        c, d = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
        crop = img[b:d, a:c].copy()
        s = TILE / max(c - a, d - b)
        crop = cv2.resize(crop, (max(1, int((c - a) * s)), max(1, int((d - b) * s))))
        for l in lab:
            if iou(l, [0, x1, y1, x2, y2]) < 0.95:
                p = (int((l[1] * W - a) * s), int((l[2] * H - b) * s)), (int((l[3] * W - a) * s), int((l[4] * H - b) * s))
                cv2.rectangle(crop, p[0], p[1], (150, 150, 150), 1)
        cv2.rectangle(crop, (int((X1 - a) * s), int((Y1 - b) * s)), (int((X2 - a) * s), int((Y2 - b) * s)), (0, 255, 255), 2)
        tile = np.zeros((TILE + 16, TILE, 3), np.uint8)
        tile[:crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(tile, "%s %s %s" % (r["id"], NAMES[int(r["cls"])], r["score"][1:4]), (2, TILE + 12), 0, 0.42, (255, 255, 255), 1)
        tiles.append(tile)
    while len(tiles) % per_row:
        tiles.append(np.zeros_like(tiles[0]))
    g = np.vstack([np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)])
    cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(out)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    elif sys.argv[1] == "zoom":
        grid(sys.argv[2], sys.argv[3], 0, 0, sys.argv[4], {int(i) for i in sys.argv[5:]}, 320, 4)
    else:
        grid(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
