"""Quantize the 160x256 YOLOv8 ONNX to int8 QDQ for the N6 NPU.

The backbone and head convolutions are int8; the box decode (DFL softmax,
dist2bbox) and class sigmoid stay float, so the output keeps float32 boxes
in model-input pixels, like the 192 model the deploy script expects.
"""

import io
import random
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import shape_inference
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PT = HERE.parent / "my_model.pt"
H, W = 160, 256


def export_fp32(dst):
    """FP32 ONNX at 160x256 (NCHW, boxes in input pixels); not kept in git."""
    import shutil
    import tempfile
    from ultralytics import YOLO
    with tempfile.TemporaryDirectory() as tmp:
        pt = shutil.copy(PT, Path(tmp) / "my_model_02.pt")  # Export lands beside it.
        out = YOLO(pt).export(format="onnx", imgsz=[H, W], opset=13,
                              simplify=False, dynamic=False, batch=1)
        shutil.move(out, dst)


def letterbox(bgr):
    """OpenMV Normalization: keep aspect, center, black padding, RGB in [0, 1]."""
    h, w = bgr.shape[:2]
    scale = min(W / w, H / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((H, W, 3), np.uint8)
    top, left = (H - nh) // 2, (W - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[None]  # NCHW


def n6_frames(clips, every):
    frames = []
    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % every == 0:
                frames.append(frame)
            index += 1
    return frames


def n6_clips():
    clips = sorted((REPO / "videos" / "openmv_n6").glob("*/road_*.mjpeg"))
    calib = [c for i, c in enumerate(clips) if i % 2 == 0]
    held_out = [c for i, c in enumerate(clips) if i % 2 == 1]
    return calib, held_out


def training_images(count, seed=0):
    z = zipfile.ZipFile(REPO / "training" / "model_02_256" / "data.zip")
    names = sorted(n for n in z.namelist() if n.startswith("images/"))
    random.Random(seed).shuffle(names)
    out = []
    for name in names[:count]:
        data = np.frombuffer(z.read(name), np.uint8)
        out.append(cv2.imdecode(data, cv2.IMREAD_COLOR))
    return out


class Reader(CalibrationDataReader):
    def __init__(self, images, input_name):
        self.items = iter([{input_name: letterbox(img)} for img in images])

    def get_next(self):
        return next(self.items, None)


def decode_tail_nodes(model):
    """Nodes downstream of the six final head convolutions.

    Ultralytics 8.4 reshapes each level's box logits (64 channels) and class
    logits (6 channels) and concatenates them into [1, 64, N] and [1, 6, N];
    the convolutions feeding those Reshapes are the last NPU layers.
    """
    inferred = shape_inference.infer_shapes(model)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(inferred.graph.value_info) + list(inferred.graph.output)}
    producers = {o: n for n in model.graph.node for o in n.output}
    concats = [n for n in model.graph.node if n.op_type == "Concat"
               and len(n.input) == 3
               and all(producers[i].op_type == "Reshape" for i in n.input)
               and shapes.get(n.output[0], [None, None])[1] in (64, 6)]
    assert len(concats) == 2, [c.name for c in concats]
    heads = [producers[producers[i].input[0]] for c in concats for i in c.input]
    assert len(heads) == 6 and all(h.op_type == "Conv" for h in heads), heads
    consumers = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    tail, stack = set(), [h.output[0] for h in heads]
    while stack:
        for n in consumers.get(stack.pop(), []):
            if n.name not in tail:
                tail.add(n.name)
                stack.extend(n.output)
    return heads, sorted(tail)


def main():
    src = HERE / "my_model_02.onnx"
    pre = HERE / "my_model_02_pre.onnx"
    dst = HERE / "my_model_02_256x160_int8.onnx"
    if not src.exists():
        export_fp32(src)
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=False)
    model = onnx.load(str(pre))
    heads, tail = decode_tail_nodes(model)
    print("head concats:", [h.name for h in heads])
    print("float tail: %d nodes:" % len(tail),
          sorted({n.op_type for n in model.graph.node if n.name in tail}))

    calib_clips, _ = n6_clips()
    images = n6_frames(calib_clips, every=12) + training_images(120)
    random.Random(1).shuffle(images)
    print("calibration images:", len(images))
    quantize_static(
        str(pre), str(dst), Reader(images, model.graph.input[0].name),
        quant_format=QuantFormat.QDQ, per_channel=True,
        weight_type=QuantType.QInt8, activation_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=tail,
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
    print("saved", dst)


if __name__ == "__main__":
    sys.exit(main())
