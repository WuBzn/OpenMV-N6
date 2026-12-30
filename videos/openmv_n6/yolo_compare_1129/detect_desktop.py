"""Run a desktop YOLO on a trip's recorded frames and log the boxes like the board.

    python -B detect_desktop.py <arm> <trip> [<trip> ...] [--clips 23 37]   (from the repo root)

Arms:
  v2_256  my_model_02_256x160_v2_int8.onnx (the board's 256x160 model) in
          onnxruntime: the 640x400 JPEG resized to 256x160 with INTER_LINEAR
          (the closest match to the board, 2026-11-19).
  pt_640  training/model_02_640/my_model.pt (same 548 images, yolov8n, 60
          epochs, imgsz 640) in FP32: the frame letterboxed to 640x640.
  m03_256 training/model_03/export_256x160/my_model_03_256x160_int8.onnx
          (model_03, retrained on N6 road frames 2026-12-04; the N6 model
          from then on), run like v2_256.
  m04_256 training/model_04/export_256x160/my_model_04_256x160_int8.onnx
          (model_04, + the 1205 night/day ride, deployed 2026-12-05), run
          like v2_256.

Both use the board's post-processing (m1_recorder_256.py with OpenMV's
ml.utils.NMS): boxes whose best class score is >= SCORE_THRESHOLD, then a
class-agnostic Gaussian Soft-NMS (score * exp(-IoU^2 / sigma), sigma 0.1)
keeping >= NMS_THRESHOLD, coordinates rounded in model-input pixels and then
scaled to camera pixels (2.5 px steps for 256x160, as on the board). Camera
pixels are the meta.json frame size, also when the recorder saved smaller
JPEGs (1130: 320x200), because the board's logs are in camera pixels.

Writes yolo_compare_1129/<arm>/<trip name>/road_NNNN_detections.csv with the
board's columns (frame, class_id, score, x, y, w, h) for every frame of
road_NNNN_frames.csv that has a JPEG; with --clips only for those clips (the
renderers treat the other clips as frames without boxes).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "code/M7 Replay")
import m0_recorder_replay as m0  # noqa: E402

HERE = Path(__file__).resolve().parent
SCORE_THRESHOLD, NMS_THRESHOLD, SIGMA = 0.3, 0.1, 0.1
V2_ONNX = "training/model_02_256/export_256x160/my_model_02_256x160_v2_int8.onnx"
PT_640_WEIGHTS = "training/model_02_640/my_model.pt"
M03_ONNX = "training/model_03/export_256x160/my_model_03_256x160_int8.onnx"
M04_ONNX = "training/model_04/export_256x160/my_model_04_256x160_int8.onnx"


class V2_256:
    """(pred [4 + classes, anchors] in model pixels, model box -> camera box)."""
    onnx = V2_ONNX

    def __init__(self):
        import onnxruntime as ort
        self.session = ort.InferenceSession(self.onnx, providers=["CPUExecutionProvider"])
        self.name = self.session.get_inputs()[0].name

    def __call__(self, bgr, camera):
        x = cv2.resize(bgr, (256, 160), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32) / 255.0
        pred = self.session.run(None, {self.name: x})[0][0]
        sx, sy = camera[0] / 256.0, camera[1] / 160.0
        return pred, lambda bx, by, bw, bh: (int(bx * sx), int(by * sy), int(bw * sx),
                                             int(bh * sy))


class PT_640:
    def __init__(self):
        import torch
        from ultralytics import YOLO
        self.torch = torch
        self.model = YOLO(PT_640_WEIGHTS).model.float().eval()

    def __call__(self, bgr, camera):
        h, w = bgr.shape[:2]
        scale = 640.0 / max(h, w)
        nw, nh = round(w * scale), round(h * scale)
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if scale != 1 else bgr
        left, top = (640 - nw) // 2, (640 - nh) // 2
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = img
        x = self.torch.from_numpy(
            np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))[None]).float() / 255.0
        with self.torch.no_grad():
            pred = self.model(x)
        pred = (pred[0] if isinstance(pred, (list, tuple)) else pred)[0].numpy()
        k = camera[0] / w  # JPEG -> camera pixels
        return pred, lambda bx, by, bw, bh: (int((bx - left) / scale * k),
                                             int((by - top) / scale * k),
                                             int(bw / scale * k), int(bh / scale * k))


class M03_256(V2_256):
    onnx = M03_ONNX


class M04_256(V2_256):
    onnx = M04_ONNX


ARMS = {"v2_256": V2_256, "pt_640": PT_640, "m03_256": M03_256, "m04_256": M04_256}


def iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def detect(pred, to_camera):
    """[(class_id, score, (x, y, w, h))] in camera pixels, after Soft-NMS."""
    scores = pred[4:].max(0)
    keep = np.nonzero(scores >= SCORE_THRESHOLD)[0]
    if not len(keep):
        return []
    cx, cy, bw, bh = pred[:4, keep]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    scores, classes = scores[keep].astype(np.float64), pred[4:, keep].argmax(0)
    left, out = list(range(len(keep))), []
    while left:
        i = max(left, key=lambda j: scores[j])
        if scores[i] < NMS_THRESHOLD:
            break
        left.remove(i)
        out.append(i)
        if left:
            scores[left] *= np.exp(-iou(boxes[i], boxes[left]) ** 2 / SIGMA)
    found = []
    for i in out:
        x1, y1, x2, y2 = (int(round(v)) for v in boxes[i])
        found.append((int(classes[i]), float(scores[i]), to_camera(x1, y1, x2 - x1, y2 - y1)))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("trips", nargs="+", type=Path)
    parser.add_argument("--clips", nargs="+", type=int)
    args = parser.parse_args()
    arm = args.arm
    model = ARMS[arm]()
    for trip in args.trips:
        out_dir = HERE / arm / trip.name
        out_dir.mkdir(parents=True, exist_ok=True)
        start, count, boxes = time.time(), 0, 0
        camera = m0.frame_size(m0.load_meta(trip))
        for prefix in m0.clip_prefixes(trip):
            if args.clips and m0.clip_number(prefix) not in args.clips:
                continue
            name = Path(prefix).name
            jpegs = m0.mjpeg_frames(prefix + ".mjpeg")
            with open(out_dir / (name + "_detections.csv"), "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("frame", "class_id", "score", "x", "y", "w", "h"))
                for row in m0.read_rows(prefix + "_frames.csv"):
                    frame = int(row["frame"])
                    if frame >= len(jpegs):
                        continue
                    bgr = cv2.imdecode(np.frombuffer(jpegs[frame], np.uint8), cv2.IMREAD_COLOR)
                    for class_id, score, box in detect(*model(bgr, camera)):
                        writer.writerow((frame, class_id, "%.6f" % score) + box)
                        boxes += 1
                    count += 1
            print("%s %s %s: %d frames, %d boxes, %.0f s" % (
                arm, trip.name, name, count, boxes, time.time() - start), flush=True)


if __name__ == "__main__":
    main()
