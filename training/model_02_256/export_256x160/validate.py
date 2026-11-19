"""Compare the 160x256 int8 model with FP32 and with the .pt at 192 / 256.

Labeled: training-set images from data.zip (seen in training, so absolute
numbers are optimistic; use them to compare configurations).
Unlabeled: held-out N6 clips (not used for calibration), int8 vs FP32 agreement.
"""

import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torchvision.ops import batched_nms, box_iou
from ultralytics import YOLO

from quantize import H, PT, W, REPO, letterbox, n6_clips, n6_frames

HERE = Path(__file__).resolve().parent
CONF, NMS_IOU, MATCH_IOU = 0.3, 0.7, 0.5


def onnx_detect(session, bgr):
    h, w = bgr.shape[:2]
    scale = min(W / w, H / h)
    left, top = (W - round(w * scale)) // 2, (H - round(h * scale)) // 2
    out = session.run(None, {session.get_inputs()[0].name: letterbox(bgr)})[0][0]
    boxes, scores = out[:4].T, out[4:].T
    cls, conf = scores.argmax(1), scores.max(1)
    keep = conf >= CONF
    if not keep.any():
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    cx, cy, bw, bh = boxes[keep].T
    xyxy = np.stack([(cx - bw / 2 - left) / scale, (cy - bh / 2 - top) / scale,
                     (cx + bw / 2 - left) / scale, (cy + bh / 2 - top) / scale], 1)
    t = torch.from_numpy(xyxy).float()
    idx = batched_nms(t, torch.from_numpy(conf[keep]).float(),
                      torch.from_numpy(cls[keep]), NMS_IOU).numpy()
    return xyxy[idx], conf[keep][idx], cls[keep][idx]


def pt_detect(model, bgr, imgsz):
    r = model.predict(bgr, imgsz=imgsz, rect=False, conf=CONF, iou=NMS_IOU,
                      verbose=False, device="cpu")[0]
    return (r.boxes.xyxy.numpy(), r.boxes.conf.numpy(), r.boxes.cls.numpy().astype(int))


def match(pred, gt_boxes, gt_cls):
    """True positives (same class, IoU >= 0.5, greedy by score), preds, gts."""
    boxes, conf, cls = pred
    if len(boxes) == 0 or len(gt_boxes) == 0:
        return 0, len(boxes), len(gt_boxes)
    ious = box_iou(torch.tensor(boxes).float(), torch.tensor(gt_boxes).float()).numpy()
    used, tp = set(), 0
    for i in np.argsort(-conf):
        cand = [(ious[i, j], j) for j in range(len(gt_boxes))
                if j not in used and gt_cls[j] == cls[i] and ious[i, j] >= MATCH_IOU]
        if cand:
            used.add(max(cand)[1])
            tp += 1
    return tp, len(boxes), len(gt_boxes)


def labeled_images():
    z = zipfile.ZipFile(REPO / "training" / "model_02_256" / "data.zip")
    for name in sorted(n for n in z.namelist() if n.startswith("images/")):
        img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        label = "labels/" + Path(name).stem + ".txt"
        rows = [list(map(float, line.split())) for line in
                z.read(label).decode().splitlines() if line.strip()] if label in z.namelist() else []
        gt = np.array([[(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                       for _, cx, cy, bw, bh in rows]).reshape(-1, 4)
        yield img, gt, np.array([int(r[0]) for r in rows], int)


def main():
    fp32 = ort.InferenceSession(str(HERE / "my_model_02.onnx"), providers=["CPUExecutionProvider"])
    int8 = ort.InferenceSession(str(HERE / "my_model_02_256x160_int8.onnx"), providers=["CPUExecutionProvider"])
    pt = YOLO(str(PT))
    configs = {
        "pt 192x192 (like the current board model, FP32)": lambda img: pt_detect(pt, img, 192),
        "pt 256x256 (training size, FP32)": lambda img: pt_detect(pt, img, 256),
        "onnx 256x160 FP32": lambda img: onnx_detect(fp32, img),
        "onnx 256x160 int8 (the new .bin)": lambda img: onnx_detect(int8, img),
    }
    totals = {k: [0, 0, 0] for k in configs}
    small = {k: [0, 0] for k in configs}  # recall for GT narrower than 60 px in 640-wide terms
    for img, gt, gt_cls in labeled_images():
        width_640 = (gt[:, 2] - gt[:, 0]) * 640.0 / img.shape[1] if len(gt) else np.zeros(0)
        small_idx = np.where(width_640 < 60)[0]
        for name, fn in configs.items():
            pred = fn(img)
            tp, n_pred, n_gt = match(pred, gt, gt_cls)
            totals[name] = [a + b for a, b in zip(totals[name], (tp, n_pred, n_gt))]
            if len(small_idx):
                stp, _, sgt = match(pred, gt[small_idx], gt_cls[small_idx])
                small[name] = [small[name][0] + stp, small[name][1] + sgt]
    report = {"labeled": {}, "n6_agreement": {}}
    for name, (tp, n_pred, n_gt) in totals.items():
        report["labeled"][name] = {
            "precision": round(tp / max(n_pred, 1), 3), "recall": round(tp / max(n_gt, 1), 3),
            "small_recall(<60px of 640)": round(small[name][0] / max(small[name][1], 1), 3),
            "gt": n_gt, "small_gt": small[name][1]}

    _, held_out = n6_clips()
    frames = n6_frames(held_out, every=10)
    agree = {"frames": len(frames), "fp32_dets": 0, "int8_dets": 0, "matched": 0,
             "iou": [], "score_diff": [], "width_ratio": []}
    for frame in frames:
        a, b = onnx_detect(fp32, frame), onnx_detect(int8, frame)
        agree["fp32_dets"] += len(a[0])
        agree["int8_dets"] += len(b[0])
        if len(a[0]) and len(b[0]):
            ious = box_iou(torch.tensor(a[0]).float(), torch.tensor(b[0]).float()).numpy()
            for i in range(len(a[0])):
                j = int(ious[i].argmax())
                if ious[i, j] >= 0.5 and a[2][i] == b[2][j]:
                    agree["matched"] += 1
                    agree["iou"].append(float(ious[i, j]))
                    agree["score_diff"].append(float(b[1][j] - a[1][i]))
                    agree["width_ratio"].append(float((b[0][j, 2] - b[0][j, 0]) / (a[0][i, 2] - a[0][i, 0])))
    for key in ("iou", "score_diff", "width_ratio"):
        values = np.array(agree.pop(key))
        agree[key] = {"median": round(float(np.median(values)), 4),
                      "p10": round(float(np.percentile(values, 10)), 4),
                      "p90": round(float(np.percentile(values, 90)), 4)} if len(values) else None
    report["n6_agreement"] = agree
    print(json.dumps(report, indent=2, ensure_ascii=False))
    (HERE / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
