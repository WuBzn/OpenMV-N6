"""Compare my_model_02_256x160_v2_int8.onnx with FP32 and with the first int8 export.

Same data and matching as validate.py. The first export is scored twice: as
onnxruntime runs it (float Concat, so no cap) and as the board ran it (class
scores capped at 0.5, see quantize_v2.py). In v2 the class Concat is already
int8 with one scale for all three levels, so onnxruntime should match the board.
Results go to validation_v2.json.
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torchvision.ops import box_iou

import validate as v
from quantize import n6_clips, n6_frames

HERE = Path(__file__).resolve().parent
STRIDE32 = slice(800, 840)  # anchors: 32x20 (stride 8), 16x10 (16), 8x5 (32)


class Capped:
    """The first int8 export as the board ran it: class scores <= 0.5."""

    def __init__(self, session):
        self.session = session

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, names, feeds):
        out = self.session.run(names, feeds)
        out[0] = out[0].copy()
        out[0][:, 4:] = np.minimum(out[0][:, 4:], 0.5)
        return out


def session(name):
    return ort.InferenceSession(str(HERE / name), providers=["CPUExecutionProvider"])


def agreement(ref, test, frames):
    agree = {"frames": len(frames), "ref_dets": 0, "test_dets": 0, "matched": 0,
             "iou": [], "score_diff": []}
    for frame in frames:
        a, b = v.onnx_detect(ref, frame), v.onnx_detect(test, frame)
        agree["ref_dets"] += len(a[0])
        agree["test_dets"] += len(b[0])
        if len(a[0]) and len(b[0]):
            ious = box_iou(torch.tensor(a[0]).float(), torch.tensor(b[0]).float()).numpy()
            for i in range(len(a[0])):
                j = int(ious[i].argmax())
                if ious[i, j] >= 0.5 and a[2][i] == b[2][j]:
                    agree["matched"] += 1
                    agree["iou"].append(float(ious[i, j]))
                    agree["score_diff"].append(float(b[1][j] - a[1][i]))
    for key in ("iou", "score_diff"):
        values = np.array(agree.pop(key))
        agree[key] = {"median": round(float(np.median(values)), 4),
                      "p10": round(float(np.percentile(values, 10)), 4),
                      "p90": round(float(np.percentile(values, 90)), 4)} if len(values) else None
    return agree


def max_scores(sess, frames):
    """Highest class score per frame, overall and on stride-32 anchors."""
    overall, s32 = [], []
    for frame in frames:
        out = sess.run(None, {sess.get_inputs()[0].name: v.letterbox(frame)})[0][0]
        overall.append(float(out[4:].max()))
        s32.append(float(out[4:, STRIDE32].max()))
    return {"max": round(max(overall), 3), "median_frame_max": round(float(np.median(overall)), 3),
            "stride32_max": round(max(s32), 3)}


def main():
    fp32 = session("my_model_02.onnx")
    v1 = session("my_model_02_256x160_int8.onnx")
    v2 = session("my_model_02_256x160_v2_int8.onnx")
    configs = {
        "onnx FP32": fp32,
        "v1 int8, desktop (float Concat)": v1,
        "v1 int8, as on the board (scores <= 0.5)": Capped(v1),
        "v2 int8": v2,
    }
    totals = {k: [0, 0, 0] for k in configs}
    small = {k: [0, 0] for k in configs}
    for img, gt, gt_cls in v.labeled_images():
        width_640 = (gt[:, 2] - gt[:, 0]) * 640.0 / img.shape[1] if len(gt) else np.zeros(0)
        small_idx = np.where(width_640 < 60)[0]
        for name, sess in configs.items():
            pred = v.onnx_detect(sess, img)
            tp, n_pred, n_gt = v.match(pred, gt, gt_cls)
            totals[name] = [a + b for a, b in zip(totals[name], (tp, n_pred, n_gt))]
            if len(small_idx):
                stp, _, sgt = v.match(pred, gt[small_idx], gt_cls[small_idx])
                small[name] = [small[name][0] + stp, small[name][1] + sgt]
    report = {"labeled": {}}
    for name, (tp, n_pred, n_gt) in totals.items():
        report["labeled"][name] = {
            "precision": round(tp / max(n_pred, 1), 3), "recall": round(tp / max(n_gt, 1), 3),
            "small_recall(<60px of 640)": round(small[name][0] / max(small[name][1], 1), 3),
            "gt": n_gt}

    _, held_out = n6_clips()
    frames = n6_frames(held_out, every=10)
    report["n6_v2_vs_fp32"] = agreement(fp32, v2, frames)
    report["n6_max_scores"] = {"onnx FP32": max_scores(fp32, frames),
                               "v1 int8, desktop": max_scores(v1, frames),
                               "v2 int8": max_scores(v2, frames)}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    (HERE / "validation_v2.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
