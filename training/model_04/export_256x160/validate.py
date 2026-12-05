"""Score model_04 against model_03 at 256x160, the way the board runs them.

Frame sets:
- test: model_03's human-reviewed 361 frames / 1,287 boxes, also split by trip
  (1121 day 640x400, 1130 day 320x200, 1204 c17-20 night);
- 1205 val: 339 frames of the new trip, night (clips 1-41) and day. Its labels
  are the teacher's, night boxes fixed by eye, i.e. the kind model_04 trained
  on, so it favours model_04: a second look at night only, not the verdict.
Metrics as in model_03's validate.py: mAP50 and mAP50-95 the Ultralytics way
(conf 0.001, NMS IoU 0.7, multi-label), and precision / recall at the board's
lowest score 0.3 (one class per anchor, NMS IoU 0.45, same class, IoU >= 0.5).
Results go to validation.json.

Run in this folder after quantize.py:  python validate.py
"""

import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.nms import non_max_suppression

from quantize import DATASET, FP32, H, INT8, W, model_input, read_image

HERE = Path(__file__).resolve().parent
M03 = HERE.parents[1] / "model_03" / "export_256x160"
MODELS = (("model_04 FP32", FP32), ("model_04 int8", INT8),
          ("model_03 FP32", M03 / "my_model_03.onnx"),
          ("model_03 int8 (board now)", M03 / "my_model_03_256x160_int8.onnx"))
NAMES = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
IOUV = np.linspace(0.5, 0.95, 10)
STRIDES = {8: slice(0, 640), 16: slice(640, 800), 32: slice(800, 840)}  # 32x20, 16x10, 8x5
NIGHT_CLIPS = 41  # 1205 clips 1-41 are the night trip, 42-55 the day trip


def frame_sets():
    test = sorted((DATASET / "images" / "test").glob("*.jpg"))
    with open(DATASET / "manifest.csv", encoding="utf-8") as f:
        val = [r for r in csv.DictReader(f)
               if r["split"] == "val" and r["source"] == "1205_m1_recorder_256"]
    val_dir = DATASET / "images" / "val"
    return {
        "test": test,
        "test 1121 day": [p for p in test if p.name.startswith("1121_")],
        "test 1130 day 320x200": [p for p in test if p.name.startswith("1130_")],
        "test 1204 night": [p for p in test if p.name.startswith("1204_")],
        "1205 val night (teacher labels)":
            [val_dir / r["image"] for r in val if int(r["clip"]) <= NIGHT_CLIPS],
        "1205 val day (teacher labels)":
            [val_dir / r["image"] for r in val if int(r["clip"]) > NIGHT_CLIPS],
    }


def labels(image):
    rows = np.loadtxt(DATASET / "labels" / image.parent.name / (image.stem + ".txt"),
                      ndmin=2).reshape(-1, 5)
    cx, cy, w, h = rows[:, 1] * W, rows[:, 2] * H, rows[:, 3] * W, rows[:, 4] * H
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1), rows[:, 0].astype(int)


def correct(pred, boxes, classes):
    """Ultralytics' matching: [n_pred, 10] true where a same-class label is hit."""
    hits = np.zeros((len(pred), len(IOUV)), bool)
    if not len(pred) or not len(boxes):
        return hits
    iou = box_iou(torch.tensor(boxes, dtype=torch.float32), pred[:, :4]).numpy()
    iou *= classes[:, None] == pred[:, 5].numpy().astype(int)[None]
    for k, threshold in enumerate(IOUV):
        matches = np.argwhere(iou >= threshold)
        if len(matches):
            matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            hits[matches[:, 1], k] = True
    return hits


def run(path, images):
    """Per frame: the mAP inputs and the board-style hits at score 0.3."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    per_frame, top = {}, dict.fromkeys(STRIDES, 0.0)
    for image in images:
        boxes, classes = labels(image)
        out = torch.from_numpy(session.run(None, {name: model_input(read_image(image))})[0])
        for stride, anchors in STRIDES.items():
            top[stride] = max(top[stride], float(out[0, 4:, anchors].max()))
        pred = non_max_suppression(out, 0.001, 0.7, multi_label=True)[0]
        ap_in = (correct(pred, boxes, classes), pred[:, 4].numpy(), pred[:, 5].numpy(), classes)
        pred = non_max_suppression(out, 0.3, 0.45)[0]
        board = (correct(pred, boxes, classes)[:, 0], pred[:, 5].numpy().astype(int), classes)
        per_frame[image] = (ap_in, board)
    return per_frame, {"max score at stride %d" % s: round(v, 3) for s, v in top.items()}


def summary(per_frame, images):
    hits, conf, pred_cls, target_cls = (np.concatenate(x) for x in
                                        zip(*(per_frame[i][0] for i in images)))
    ap, present = ap_per_class(hits, conf, pred_cls, target_cls)[5:7]
    hit, board_cls, true_cls = (np.concatenate(x) for x in zip(*(per_frame[i][1] for i in images)))

    def pr(pred_mask, true_mask):
        tp = int(hit[pred_mask].sum())
        return [round(tp / max(int(pred_mask.sum()), 1), 3), round(tp / max(int(true_mask.sum()), 1), 3)]

    return {
        "frames": len(images), "boxes": len(true_cls),
        "mAP50": round(float(ap[:, 0].mean()), 3),
        "mAP50-95": round(float(ap.mean()), 3),
        "P, R at score 0.3": pr(np.ones(len(hit), bool), np.ones(len(true_cls), bool)),
        "per class: mAP50, P, R at 0.3, boxes": {
            NAMES[c]: [round(float(a), 3)] + pr(board_cls == c, true_cls == c) + [int((true_cls == c).sum())]
            for c, a in zip(present, ap[:, 0])},
    }


def main():
    sets = frame_sets()
    images = sorted({i for s in sets.values() for i in s})
    report = {}
    for label, path in MODELS:
        per_frame, top = run(path, images)
        report[label] = {"sanity": top} | {s: summary(per_frame, imgs) for s, imgs in sets.items()}
        print("done", label)
    (HERE / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print("\n%-32s" % "mAP50 / R at 0.3" + "".join("%26s" % m for m, _ in MODELS))
    for s in sets:
        print("%-32s" % s + "".join("%19.3f / %.3f" % (report[m][s]["mAP50"], report[m][s]["P, R at score 0.3"][1])
                                    for m, _ in MODELS))


if __name__ == "__main__":
    main()
