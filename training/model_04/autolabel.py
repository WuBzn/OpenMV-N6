"""Label the model_04 frames with a large COCO teacher (run it on a GPU).

    python autolabel.py --device 0      teacher on the images that have no
                                        dataset/teacher/ file yet, then write
                                        the labels of every image
    python -B autolabel.py --relabel    only rebuild the labels from
                                        dataset/teacher/ (no model; after a
                                        rule change)

The teacher is TEACHER (Ultralytics downloads it on first use) with test-time
augmentation at IMGSZ. dataset/teacher/ comes from model_03's run, so on
model_04's dataset only the new frames (1205) are predicted. The labeling rules
(../model_03/labeling_rules.md):
  - COCO classes map to ours; other COCO classes are dropped.
  - A person on a motorcycle or bicycle box is merged into that box: either the
    person lies mostly inside it, or the person's centre is over it, the feet
    are inside its height and the head is above it.
  - Two vehicle boxes of different classes on one object (IoU >= SAME_OBJECT):
    the lower-scoring one is dropped.
  - Boxes lower than MIN_H_640 px (640-wide scale) are dropped.

Writes
  dataset/teacher/<split>/<image>.txt   every box >= KEEP_CONF, with its score
                                        (only for images that had none)
  dataset/labels/<split>/<image>.txt    boxes >= LABEL_CONF, for every frame but
                                        the old 548 and the frames listed in
                                        dataset/reviewed.txt (label_studio.py apply)
  dataset/review.csv                    per image: boxes, unsure boxes
                                        (KEEP_CONF..LABEL_CONF), rare classes;
                                        test first, then the top rows
and prints teacher-vs-human precision and recall on the old 548 images.
"""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset"
TEACHER = "yolo11x.pt"
IMGSZ = 1280
KEEP_CONF = 0.2
LABEL_CONF = 0.4
MIN_H_640 = 8.0
INSIDE = 0.6  # A person this much inside a bike box is its rider.
SAME_OBJECT = 0.7  # Two vehicle boxes of different classes at this IoU are one object.
COCO_TO_OURS = {0: 4, 1: 0, 2: 2, 3: 3, 5: 1, 7: 5}  # person, bicycle, car, motorcycle, bus, truck
BICYCLE, BUS, CAR, MOTORCYCLE, PERSON, TRUCK = range(6)
RARE = (BICYCLE, BUS, TRUCK)


def rides(p, k):
    """p: person, k: bike, both [cls, x1, y1, x2, y2, score] in one scale."""
    kh = k[4] - k[2]
    inter = max(0.0, min(p[3], k[3]) - max(p[1], k[1])) * max(0.0, min(p[4], k[4]) - max(p[2], k[2]))
    if inter >= INSIDE * (p[3] - p[1]) * (p[4] - p[2]):
        return True
    return (k[1] <= (p[1] + p[3]) / 2 <= k[3] and k[2] <= p[4] <= k[4] + 0.1 * kh
            and p[2] < k[2] and p[4] - p[2] < 3 * kh)


def merge_riders(boxes):
    """Riders join their bike's box (the union of the two)."""
    bikes = [b for b in boxes if b[0] in (BICYCLE, MOTORCYCLE)]
    out = []
    for b in boxes:
        bike = next((k for k in bikes if rides(b, k)), None) if b[0] == PERSON else None
        if bike is None:
            out.append(b)
        else:
            bike[1:5] = min(bike[1], b[1]), min(bike[2], b[2]), max(bike[3], b[3]), max(bike[4], b[4])
    return out


def one_class_per_object(boxes):
    """The teacher's NMS is per class, so a minibus can come out as both bus and
    truck, an SUV as car and truck: keep the higher-scoring box. Persons are left
    to merge_riders."""
    out = []
    for b in sorted(boxes, key=lambda b: -b[5]):
        if b[0] == PERSON or not any(
                k[0] not in (PERSON, b[0]) and iou(to_cxcywh(b)[1:5], to_cxcywh(k)[1:5]) >= SAME_OBJECT
                for k in out):
            out.append(b)
    return out


def apply_rules(boxes):
    """[cls, x1, y1, x2, y2, score] in one scale."""
    return one_class_per_object(merge_riders(boxes))


def teacher_boxes(result):
    """Normalized [cls, cx, cy, w, h, score] after the rules."""
    h, w = result.orig_shape
    boxes = []
    for (x1, y1, x2, y2), c, s in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                      result.boxes.conf.tolist()):
        if int(c) in COCO_TO_OURS:
            boxes.append([COCO_TO_OURS[int(c)], x1 / w, y1 / h, x2 / w, y2 / h, s])
    boxes = [b for b in apply_rules(boxes) if (b[4] - b[2]) * h * 640.0 / w >= MIN_H_640]
    return [to_cxcywh(b) for b in boxes]


def to_xyxy(b):
    return [b[0], b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2, b[5]]


def to_cxcywh(b):
    return [b[0], (b[1] + b[3]) / 2, (b[2] + b[4]) / 2, b[3] - b[1], b[4] - b[2], b[5]]


def yolo_line(b, score=False):
    line = "%d %.6f %.6f %.6f %.6f" % tuple(b[:5])
    return line + (" %.3f" % b[5] if score else "") + "\n"


def read_yolo(path):
    rows = [line.split() for line in open(path)] if path.exists() else []
    return [[int(r[0])] + [float(v) for v in r[1:]] for r in rows if len(r) >= 5]


def iou(a, b):
    """a, b: (cx, cy, w, h), normalized."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


def check_old(thresholds=(0.25, 0.3, 0.4, 0.5)):
    """Teacher vs the human labels of the old 548 images, same class, IoU >= 0.5."""
    stems = [p.stem for p in (DATA / "labels" / "train").glob("old_*.txt")]
    for t in thresholds:
        tp = fp = fn = 0
        for stem in stems:
            ref = read_yolo(DATA / "labels" / "train" / (stem + ".txt"))
            teacher = read_yolo(DATA / "teacher" / "train" / (stem + ".txt"))
            pred = [to_cxcywh(b) for b in apply_rules([to_xyxy(b) for b in teacher]) if b[5] >= t]
            used = set()
            for p in sorted(pred, key=lambda p: -p[5]):
                best, best_i = 0.5, None
                for i, r in enumerate(ref):
                    if i not in used and r[0] == p[0] and iou(p[1:5], r[1:5]) >= best:
                        best, best_i = iou(p[1:5], r[1:5]), i
                if best_i is None:
                    fp += 1
                else:
                    used.add(best_i)
                    tp += 1
            fn += len(ref) - len(used)
        print("old 548, teacher conf >= %.2f: precision %.3f recall %.3f (tp %d fp %d fn %d)"
              % (t, tp / max(1, tp + fp), tp / max(1, tp + fn), tp, fp, fn))


class Writer:
    """Writes labels/ (skipping reviewed frames) and review.csv."""

    def __init__(self):
        listed = DATA / "reviewed.txt"
        self.reviewed = set(listed.read_text().split()) if listed.exists() else set()
        self.review = []

    def add(self, split, stem, boxes):
        if stem.startswith("old_"):
            return
        if "%s/%s" % (split, stem) not in self.reviewed:
            (DATA / "labels" / split / (stem + ".txt")).write_text(
                "".join(yolo_line(b) for b in boxes if b[5] >= LABEL_CONF))
        unsure = sum(1 for b in boxes if b[5] < LABEL_CONF)
        rare = sum(1 for b in boxes if b[0] in RARE and b[5] >= LABEL_CONF)
        self.review.append((unsure + 2 * rare, stem + ".jpg", split, len(boxes) - unsure, unsure, rare))

    def close(self):
        self.review.sort(key=lambda r: (r[2] != "test", -r[0]))
        with open(DATA / "review.csv", "w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("priority", "image", "split", "boxes", "unsure", "rare"))
            writer.writerows(self.review)


def predict_missing(device, batch):
    """Teacher boxes for every image that has no dataset/teacher/ file yet."""
    from ultralytics import YOLO
    model = None
    for split in ("train", "val", "test"):
        (DATA / "teacher" / split).mkdir(parents=True, exist_ok=True)
        todo = [str(p) for p in sorted((DATA / "images" / split).glob("*.jpg"))
                if not (DATA / "teacher" / split / (p.stem + ".txt")).exists()]
        print(split, len(todo), "images to predict")
        if not todo:
            continue
        model = model or YOLO(TEACHER)
        # Give a list file, not a Python list: Ultralytics turns a list into one
        # batch of every image (20 GiB for model_03's train), ignoring `batch`.
        listed = DATA / ("predict_%s.txt" % split)
        listed.write_text("\n".join(todo) + "\n")
        results = model.predict(str(listed), imgsz=IMGSZ, conf=KEEP_CONF, iou=0.6, augment=True,
                                classes=sorted(COCO_TO_OURS), device=device, batch=batch,
                                half=True, stream=True, verbose=False)
        for result in results:
            path = DATA / "teacher" / split / (Path(result.path).stem + ".txt")
            path.write_text("".join(yolo_line(b, True) for b in teacher_boxes(result)))
        listed.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None, help="e.g. 0 for the first GPU")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--relabel", action="store_true", help="rebuild from dataset/teacher/ only")
    args = parser.parse_args()

    if not args.relabel:
        predict_missing(args.device, args.batch)
    writer = Writer()
    for split in ("train", "val", "test"):
        for path in sorted((DATA / "teacher" / split).glob("*.txt")):
            boxes = apply_rules([to_xyxy(b) for b in read_yolo(path)])
            writer.add(split, path.stem, [to_cxcywh(b) for b in boxes])
    writer.close()
    check_old()


if __name__ == "__main__":
    main()
