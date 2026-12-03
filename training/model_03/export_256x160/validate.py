"""Score the exports on the human-reviewed test set (361 frames, 1,287 boxes).

Compared: model_03 FP32 ONNX, its int8 export (what goes on the board) and the
int8 model on the board until now (model_02 v2). Frames are resized to 256x160
as on the board; `yolo val rect=True` pads them to 256x192 instead, so its
numbers differ a little.
- mAP50 and mAP50-95 the Ultralytics way (conf 0.001, NMS IoU 0.7, multi-label);
- precision and recall at the board's lowest score 0.3 (one class per anchor,
  NMS IoU 0.45), same class and IoU >= 0.5;
- the highest stride-32 score, to see that no level is capped at 0.5.
Results go to validation.json.

Run in this folder after quantize.py:  python validate.py
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.nms import non_max_suppression

from quantize import DATASET, FP32, H, INT8, W, model_input, read_image

HERE = Path(__file__).resolve().parent
MODEL_02 = HERE.parents[1] / "model_02_256" / "export_256x160" / "my_model_02_256x160_v2_int8.onnx"
NAMES = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
IOUV = np.linspace(0.5, 0.95, 10)
STRIDE32 = slice(800, 840)  # anchors: 32x20 (stride 8), 16x10 (16), 8x5 (32)


def test_set():
    for image in sorted((DATASET / "images" / "test").glob("*.jpg")):
        rows = np.loadtxt(DATASET / "labels" / "test" / (image.stem + ".txt"),
                          ndmin=2).reshape(-1, 5)
        cx, cy, w, h = rows[:, 1] * W, rows[:, 2] * H, rows[:, 3] * W, rows[:, 4] * H
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        yield read_image(image), boxes, rows[:, 0].astype(int)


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


def score(path, frames):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    stats, board, s32 = [], [0, 0, 0], 0.0
    for bgr, boxes, classes in frames:
        out = torch.from_numpy(session.run(None, {name: model_input(bgr)})[0])
        s32 = max(s32, float(out[0, 4:, STRIDE32].max()))
        pred = non_max_suppression(out, 0.001, 0.7, multi_label=True)[0]
        hits = correct(pred, boxes, classes)
        stats.append((hits, pred[:, 4].numpy(), pred[:, 5].numpy(), classes))
        pred = non_max_suppression(out, 0.3, 0.45)[0]
        board[0] += int(correct(pred, boxes, classes)[:, 0].sum())
        board[1] += len(pred)
        board[2] += len(boxes)
    hits, conf, pred_cls, target_cls = (np.concatenate(x) for x in zip(*stats))
    ap = ap_per_class(hits, conf, pred_cls, target_cls)[5]
    return {
        "mAP50": round(float(ap[:, 0].mean()), 3),
        "mAP50-95": round(float(ap.mean()), 3),
        "mAP50 per class": {n: round(float(a), 3) for n, a in zip(NAMES, ap[:, 0])},
        "at score 0.3": {"precision": round(board[0] / max(board[1], 1), 3),
                         "recall": round(board[0] / board[2], 3)},
        "stride-32 max score": round(s32, 3),
    }


def main():
    frames = list(test_set())
    report = {"test frames": len(frames), "test boxes": sum(len(b) for _, b, _ in frames)}
    for label, path in (("model_03 FP32", FP32), ("model_03 int8", INT8),
                        ("model_02 v2 int8 (board until now)", MODEL_02)):
        report[label] = score(path, frames)
        print(label, json.dumps(report[label], ensure_ascii=False))
    (HERE / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
