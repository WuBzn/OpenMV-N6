"""Review labels in Label Studio: write the import file, read the export back.

    python -B label_studio.py tasks test                 -> dataset/ls_test_tasks.json
    python -B label_studio.py apply <export.json> test

tasks: one task per image of the split, with dataset/labels/<split> (the
teacher's boxes) as the pre-annotation and a line above the image listing the
teacher's unsure boxes (likely misses). Label Studio serves the images from
local files, so start it with (cmd):
    set LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
    set LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=<this folder>\\dataset
    label-studio start
and give the project the labeling config printed by `tasks` plus a "Local
files" source storage at <this folder>\\dataset\\images\\<split> (do not sync it).

apply: reads an Export -> JSON file and rewrites dataset/labels/<split>/<image>.txt
for every task that has an annotation, and lists those frames in
dataset/reviewed.txt so autolabel.py never overwrites them. It prints how many
tasks have none.
"""
import json
import sys
from pathlib import Path

from autolabel import DATA, LABEL_CONF, iou, read_yolo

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


def tasks(split):
    out = []
    for image in sorted((DATA / "images" / split).glob("*.jpg")):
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
    path = DATA / ("ls_%s_tasks.json" % split)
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


if __name__ == "__main__":
    if sys.argv[1] == "tasks":
        tasks(sys.argv[2])
    else:
        apply(sys.argv[2], sys.argv[3])
