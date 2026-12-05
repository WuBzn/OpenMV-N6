"""Review labels in Label Studio: write the import file, read the export back.

    python -B label_studio.py tasks train 1205_        -> dataset/ls_train_1205_tasks.json
    python -B label_studio.py tasks train 1205_ 100    the same, 100 random images
    python -B label_studio.py apply <export.json> train
    python -B label_studio.py compare train 1205_      teacher vs your fixed labels

tasks: one task per image of the split whose name starts with the optional
prefix (highest review.csv priority first, or a random sample of the given
size: a spot check of the teacher), with dataset/labels/<split> (the
teacher's boxes) as the pre-annotation and a line above the image listing the
teacher's unsure boxes (likely misses). Label Studio serves the images from
local files, so start it with (Linux; on Windows `set` the two variables):
    export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
    export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=<this folder>/dataset
    label-studio start
and give the project the labeling config printed by `tasks` plus a "Local
files" source storage at <this folder>/dataset/images/<split> (do not sync it).

apply: reads an Export -> JSON file and rewrites dataset/labels/<split>/<image>.txt
for every task that has an annotation, and lists those frames in
dataset/reviewed.txt so autolabel.py never overwrites them. It prints how many
tasks have none.

compare: for the reviewed frames, how many of the teacher's training boxes you
kept, deleted or changed the class of and how many you added, per trip (and
night/day where the trip's sources.csv says), with the teacher's precision and
recall against your labels.
"""
import csv
import json
import random
import sys
from pathlib import Path

from autolabel import DATA, HERE, LABEL_CONF, apply_rules, iou, read_yolo, to_cxcywh, to_xyxy

VIDEOS = HERE.parents[1] / "videos" / "openmv_n6"

NAMES = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
MIN_CHECK_H = 16 / 400  # Unsure boxes lower than this are not worth a hint.
URL = "/data/local-files/?d=images/%s/%s"
LABEL_CONFIG = """<View>
  <Header value="$check" size="5"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image">
%s  </RectangleLabels>
</View>""" % "".join('    <Label value="%s"/>\n' % n for n in NAMES)


def image_size(path):
    from PIL import Image  # cv2.imread cannot open paths with 桌面 in them
    with Image.open(path) as image:
        return image.size


def check_text(labels, teacher):
    """The teacher's unsure boxes (below LABEL_CONF, not on a label box, at least
    MIN_CHECK_H high): often a half-hidden or edge-cut object that needs a box."""
    unsure = [t for t in teacher if t[5] < LABEL_CONF and t[4] >= MIN_CHECK_H
              and not any(iou(t[1:5], l[1:5]) >= 0.5 for l in labels)]
    where = lambda cx: "左" if cx < 1 / 3 else "中" if cx < 2 / 3 else "右"
    return "待確認：" + "、".join("%s %s %.2f" % (where(t[1]), NAMES[t[0]], t[5])
                                  for t in sorted(unsure, key=lambda t: t[1])) if unsure else "—"


def tasks(split, prefix="", count=None):
    images = sorted((DATA / "images" / split).glob(prefix + "*.jpg"))
    if count:
        images = random.Random(0).sample(images, int(count))
    else:
        priority = {row["image"]: int(row["priority"]) for row in csv.DictReader(open(DATA / "review.csv"))}
        images.sort(key=lambda p: -priority.get(p.name, 0))
    out = []
    for image in images:
        w, h = image_size(image)
        labels = read_yolo(DATA / "labels" / split / (image.stem + ".txt"))
        result = []
        for i, (c, cx, cy, bw, bh) in enumerate(b[:5] for b in labels):
            cx, cy, bw, bh = (v * 100 for v in (cx, cy, bw, bh))
            result.append({
                "id": "%s_%d" % (image.stem, i), "from_name": "label", "to_name": "image",
                "type": "rectanglelabels", "original_width": w, "original_height": h,
                "value": {"x": cx - bw / 2, "y": cy - bh / 2, "width": bw, "height": bh,
                          "rotation": 0, "rectanglelabels": [NAMES[c]]}})
        teacher = read_yolo(DATA / "teacher" / split / (image.stem + ".txt"))
        out.append({"data": {"image": URL % (split, image.name), "check": check_text(labels, teacher)},
                    "predictions": [{"model_version": "yolo11x_teacher", "result": result}]})
    path = DATA / ("ls_%s_%stasks.json" % (split, prefix.rstrip("_") + "_" if prefix else ""))
    path.write_text(json.dumps(out))
    print("%d tasks -> %s\n\nLabeling config:\n%s" % (len(out), path, LABEL_CONFIG))


def apply(export, split):
    """Also lists the frames in dataset/reviewed.txt, so autolabel.py leaves them alone."""
    listed = DATA / "reviewed.txt"
    reviewed = set(listed.read_text().split()) if listed.exists() else set()
    done = missing = 0
    for task in json.load(open(export, encoding="utf-8")):
        name = task["data"]["image"].rsplit("/", 1)[-1]
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not annotations:
            missing += 1
            continue
        lines = []
        for r in annotations[-1]["result"]:
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            lines.append("%d %.6f %.6f %.6f %.6f\n" % (
                NAMES.index(v["rectanglelabels"][0]), (v["x"] + v["width"] / 2) / 100,
                (v["y"] + v["height"] / 2) / 100, v["width"] / 100, v["height"] / 100))
        (DATA / "labels" / split / (Path(name).stem + ".txt")).write_text("".join(lines))
        reviewed.add("%s/%s" % (split, Path(name).stem))
        done += 1
    listed.write_text("".join(line + "\n" for line in sorted(reviewed)))
    print("%s: %d labels written, %d tasks without an annotation" % (split, done, missing))


def light_of(stem, source):
    """'night' or 'day' from the trip's sources.csv light column, else ''."""
    path = VIDEOS / source / "sources.csv"
    if not path.exists():
        return ""
    clip = int(stem.rsplit("_c", 1)[1][:2])
    return next((row.get("light") or "" for row in csv.DictReader(open(path)) if int(row["clip"]) == clip), "")


def compare(split, prefix=""):
    """Teacher labels (boxes >= LABEL_CONF after the rules: what training uses)
    against your reviewed labels, on the reviewed frames of the split. A teacher
    box is kept if one of yours has the same class at IoU >= 0.5, a class change
    if one of yours has another class there."""
    stems = [r.split("/", 1)[1] for r in (DATA / "reviewed.txt").read_text().split()
             if r.startswith("%s/%s" % (split, prefix))]
    source = {row["image"][:-4]: row["source"] for row in csv.DictReader(open(DATA / "manifest.csv"))}
    groups, added, deleted, changed = {}, {}, {}, {}
    for stem in stems:
        yours = read_yolo(DATA / "labels" / split / (stem + ".txt"))
        teacher = [to_cxcywh(b) for b in apply_rules([to_xyxy(b) for b in read_yolo(
            DATA / "teacher" / split / (stem + ".txt"))]) if b[5] >= LABEL_CONF]
        free, matched, kept, swapped = set(range(len(yours))), set(), 0, 0
        order = sorted(range(len(teacher)), key=lambda j: -teacher[j][5])
        for same_class in (True, False):
            for j in order:
                t = teacher[j]
                if j in matched:
                    continue
                best = max(((iou(t[1:5], yours[i][1:5]), i) for i in free
                            if (yours[i][0] == t[0]) == same_class), default=(0, None))
                if best[0] < 0.5:
                    continue
                free.discard(best[1])
                matched.add(j)
                if same_class:
                    kept += 1
                else:
                    swapped += 1
                    key = "%s→%s" % (NAMES[t[0]], NAMES[yours[best[1]][0]])
                    changed[key] = changed.get(key, 0) + 1
        for j in set(range(len(teacher))) - matched:
            name = NAMES[teacher[j][0]]
            deleted[name] = deleted.get(name, 0) + 1
        for i in free:
            added[NAMES[yours[i][0]]] = added.get(NAMES[yours[i][0]], 0) + 1
        row = (1, len(yours), len(teacher), kept, len(free), len(teacher) - kept - swapped, swapped)
        name = " ".join(filter(None, (source[stem], light_of(stem, source[stem]))))
        for key in ("all", name):
            groups[key] = [a + b for a, b in zip(groups.get(key, [0] * 7), row)]
    print("%-28s %6s %6s %7s %6s %6s %7s %6s %9s %6s" % (
        "", "images", "yours", "teacher", "kept", "added", "deleted", "class", "precision", "recall"))
    for key, (n, yours, teacher, kept, add, delete, swap) in sorted(groups.items(), key=lambda g: g[0] != "all"):
        print("%-28s %6d %6d %7d %6d %6d %7d %6d %9.3f %6.3f" % (
            key, n, yours, teacher, kept, add, delete, swap, kept / max(1, teacher), kept / max(1, yours)))
    for title, counts in (("added by you", added), ("deleted by you", deleted), ("class changes", changed)):
        print("%s: %s" % (title, ", ".join("%s %d" % kv for kv in sorted(counts.items(), key=lambda kv: -kv[1]))))


if __name__ == "__main__":
    if sys.argv[1] == "tasks":
        tasks(*sys.argv[2:5])
    elif sys.argv[1] == "compare":
        compare(*sys.argv[2:4])
    else:
        apply(sys.argv[2], sys.argv[3])
