"""Apply the by-eye decisions of dataset/night_review/<set>/decisions.txt to the teacher labels.

    python -B fix_night.py test    score the fixed 1204 test labels against the hand-fixed ones
    python -B fix_night.py night   write dataset/labels for the 1205 night frames, add them
                                   to reviewed.txt and pack night_fix.zip for the workstation

decisions.txt has one "<kind> <id> <action>" per judged box (kinds and ids: the
csv files of night_review.py). Start: the teacher's label boxes (score >= 0.4
after the autolabel rules). Then
  person / rare / car   d deletes, a class letter (y b c m p t) changes the class,
                        r makes a rider a motorcycle (bicycle if the bike under it
                        is one): the union with the bike / car box under it (label
                        or unsure), else the box grows 40 % downwards
  unsure boxes          a class letter adds the box with that class
  rules                 an edited box on a box of its new class (IoU > 0.5, or 70 %
                        of the smaller inside) is the same object: their union;
                        so is a car / motorcycle box 70 % inside a bigger one of its
                        class with the same bottom (the teacher's double boxes);
                        a bicycle box mostly inside a motorcycle box is dropped
Boxes nobody judged keep the teacher's label. Run from training/model_04.
"""
import csv
import sys
import zipfile
from pathlib import Path

from autolabel import DATA, apply_rules, read_yolo, to_xyxy
from night_review import frames

HERE = Path(__file__).resolve().parent
ZIP = HERE / "night_fix.zip"
CLS = {"y": 0, "b": 1, "c": 2, "m": 3, "p": 4, "t": 5}
BICYCLE, MOTORCYCLE = 0, 3


def inter(a, b):
    return max(0, min(a[3], b[3]) - max(a[1], b[1])) * max(0, min(a[4], b[4]) - max(a[2], b[2]))


def area(a):
    return (a[3] - a[1]) * (a[4] - a[2])


def iou(a, b):
    i = inter(a, b)
    return i / (area(a) + area(b) - i + 1e-12)


def same(a, row):
    return a[0] == int(row["cls"]) and all(abs(a[k + 1] - float(row[n])) < 1e-4
                                            for k, n in enumerate(("x1", "y1", "x2", "y2")))


def bike_under(p, boxes):
    """A bike or car box whose top lies in the rider's lower part and that is under the rider."""
    cx, h = (p[1] + p[3]) / 2, p[4] - p[2]
    best = None
    for k in boxes:
        if k is p or k[0] not in (BICYCLE, 2, MOTORCYCLE, 5):
            continue
        if k[1] <= cx <= k[3] and p[2] + 0.3 * h <= k[2] <= p[4] and k[4] > p[4] - 0.05 * h:
            if best is None or k[5] > best[5]:
                best = k
    return best


def fixed(which):
    """{(split, stem): [cls, x1, y1, x2, y2]} for every frame of the set."""
    folder = DATA / "night_review" / which
    rows = {}
    for kind in ("person", "rare", "unsure", "car", "car2"):
        if (folder / (kind + ".csv")).exists():
            for r in csv.DictReader(open(folder / (kind + ".csv"))):
                rows[kind, int(r["id"])] = r
    decisions = {}
    for line in open(folder / "decisions.txt", encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            kind, i, action = line.split()
            r = rows[kind, int(i)]
            decisions.setdefault((r["split"], r["stem"]), []).append((kind, r, action))
    out = {}
    for split, stem in frames(which):
        teacher = apply_rules([to_xyxy(b) for b in read_yolo(DATA / "teacher" / split / (stem + ".txt"))])
        labels = [b for b in teacher if b[5] >= 0.4]
        unsure = [b for b in teacher if b[5] < 0.4]
        drop, added, edited = [], [], []
        for kind, r, action in decisions.get((split, stem), []):
            pool = unsure if kind == "unsure" else labels
            box = next(b for b in pool if same(b, r))
            if action != "d":
                edited.append(box)
            if kind == "unsure":
                added.append([CLS[action]] + box[1:])
                edited[-1] = added[-1]
            elif action == "d":
                drop.append(box)
            elif action == "r":
                bike = bike_under(box, labels + unsure)
                box[0] = BICYCLE if bike is not None and bike[0] == BICYCLE else MOTORCYCLE
                if bike is None:
                    box[4] = min(1.0, box[4] + 0.4 * (box[4] - box[2]))
                else:
                    box[1:5] = (min(box[1], bike[1]), min(box[2], bike[2]),
                                max(box[3], bike[3]), max(box[4], bike[4]))
                    drop.append(bike)
            else:
                box[0] = CLS[action]
        boxes = [b for b in labels if not any(b is d for d in drop)] + added
        # An edited box that lands on a box of its new class (a rider grown onto the
        # scooter's own box) is the same object: keep their union once.
        for e in edited:
            if not any(e is b for b in boxes):
                continue
            for o in [b for b in boxes if b is not e and b[0] == e[0]
                      and (iou(b, e) > 0.5 or inter(b, e) > 0.7 * min(area(b), area(e)))]:
                e[1:5] = (min(e[1], o[1]), min(e[2], o[2]), max(e[3], o[3]), max(e[4], o[4]))
                boxes = [b for b in boxes if b is not o]
        # At night the teacher often boxes one vehicle twice: rider + scooter and the
        # scooter's rear, or a car and its lit rear. A car / motorcycle box mostly
        # inside a bigger one of its class with the same bottom (the same ground
        # point) is that vehicle; a farther one behind it ends higher up.
        for big in sorted(boxes, key=area, reverse=True):
            if big[0] not in (2, MOTORCYCLE) or not any(big is b for b in boxes):
                continue
            for o in [b for b in boxes if b is not big and b[0] == big[0] and area(b) <= area(big)
                      and inter(b, big) > 0.7 * area(b) and abs(b[4] - big[4]) < 0.1 * (big[4] - big[2])]:
                big[1:5] = (min(big[1], o[1]), min(big[2], o[2]), max(big[3], o[3]), max(big[4], o[4]))
                boxes = [b for b in boxes if b is not o]
        motos = [b for b in boxes if b[0] == MOTORCYCLE]
        boxes = [b for b in boxes if not (b[0] == BICYCLE and any(inter(b, m) > 0.5 * min(area(b), area(m)) for m in motos))]
        out[split, stem] = [[b[0]] + [min(1.0, max(0.0, v)) for v in b[1:5]] for b in boxes]
    return out


def score(pred, ref):
    used, tp = set(), 0
    for p in pred:
        best = max(((iou(p, ref[i]), i) for i in range(len(ref)) if i not in used and ref[i][0] == p[0]), default=(0, None))
        if best[0] >= 0.5:
            used.add(best[1])
            tp += 1
    return tp, len(pred), len(ref)


def main():
    which = sys.argv[1]
    result = fixed(which)
    if which == "test":
        for name, use in (("teacher", False), ("teacher + fixes", True)):
            tp = n = m = 0
            for (split, stem), boxes in result.items():
                ref = [to_xyxy(b + [1.0])[:5] for b in read_yolo(DATA / "labels" / split / (stem + ".txt"))]
                if not use:
                    boxes = [b[:5] for b in apply_rules([to_xyxy(b) for b in read_yolo(
                        DATA / "teacher" / split / (stem + ".txt"))]) if b[5] >= 0.4]
                a, b, c = score(boxes, ref)
                tp, n, m = tp + a, n + b, m + c
            print("%-16s precision %.3f recall %.3f (tp %d, boxes %d, yours %d)" % (name, tp / n, tp / m, tp, n, m))
        return
    reviewed = set((DATA / "reviewed.txt").read_text().split())
    for (split, stem), boxes in result.items():
        (DATA / "labels" / split / (stem + ".txt")).write_text("".join(
            "%d %.6f %.6f %.6f %.6f\n" % (b[0], (b[1] + b[3]) / 2, (b[2] + b[4]) / 2, b[3] - b[1], b[4] - b[2])
            for b in boxes), newline="\n")
        reviewed.add("%s/%s" % (split, stem))
    (DATA / "reviewed.txt").write_text("".join(line + "\n" for line in sorted(reviewed)), newline="\n")
    print(len(result), "night frames written")
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for split, stem in result:
            z.write(DATA / "labels" / split / (stem + ".txt"), "dataset/labels/%s/%s.txt" % (split, stem))
        z.write(DATA / "reviewed.txt", "dataset/reviewed.txt")
        for path in sorted((DATA / "night_review" / which).glob("*.*")):
            z.write(path, path.relative_to(HERE).as_posix())
        for name in ("README.md", "night_review.py", "fix_night.py"):
            z.write(HERE / name, name)
    print("%s: %d files" % (ZIP.name, len(zipfile.ZipFile(ZIP).namelist())))


if __name__ == "__main__":
    main()
