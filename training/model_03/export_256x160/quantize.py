"""Quantize ../my_model_03.pt (YOLOv8n, imgsz 256) to the int8 256x160 ONNX for the N6.

Same layout as model_02's v2 export, which runs on the board from ROMFS
(../../model_02_256/export_256x160/README.md):
- every conv, the head Reshapes and the two Concats are int8; only the DFL
  softmax, the box decode and the class sigmoid after them stay float;
- the three class-logit convs, their Reshapes and the class Concat share one
  fixed range CLS_RANGE, so no level is capped at score 0.5.
Calibration: every CALIB_EVERY-th new N6 training frame of model_03 (day,
night, garage); the old 548 and the test trips are left out.

Run in this folder:  python quantize.py
"""

import csv
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

HERE = Path(__file__).resolve().parent
DATASET = HERE.parent / "dataset"
PT = HERE.parent / "my_model_03.pt"
FP32 = HERE / "my_model_03.onnx"
PRE = HERE / "my_model_03_pre.onnx"
INT8 = HERE / "my_model_03_256x160_int8.onnx"
H, W = 160, 256
CLS_RANGE = (-16.0, 8.0)  # logits: sigmoid -16 = 1e-7, sigmoid 8 = 0.9997
CALIB_EVERY = 4


def read_image(path):
    """cv2.imread cannot open paths with 桌面 in them."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def model_input(bgr):
    """A 16:10 N6 frame as the board feeds it: 256x160 RGB in [0, 1], NCHW."""
    h, w = bgr.shape[:2]
    assert w * H == h * W, (w, h)
    rgb = cv2.cvtColor(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_LINEAR),
                       cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def export_fp32():
    """Export in a temp folder: Ultralytics writes beside the .pt."""
    from ultralytics import YOLO
    with tempfile.TemporaryDirectory() as tmp:
        pt = shutil.copy(PT, Path(tmp) / PT.name)
        out = YOLO(pt).export(format="onnx", imgsz=[H, W], opset=13,
                              simplify=False, dynamic=False, batch=1)
        shutil.move(out, FP32)


def calibration_paths():
    with open(DATASET / "manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["split"] == "train" and r["source"] != "old_548"]
    return [DATASET / "images" / "train" / r["image"] for r in rows[::CALIB_EVERY]]


class Reader(CalibrationDataReader):
    def __init__(self, paths, input_name):
        self.paths, self.input_name = iter(paths), input_name

    def get_next(self):
        path = next(self.paths, None)
        return None if path is None else {self.input_name: model_input(read_image(path))}


def float_tail(model):
    """The DFL Softmax and the class Sigmoid, plus everything after them."""
    producers = {o: n for n in model.graph.node for o in n.output}
    consumers = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    last = producers[model.graph.output[0].name]  # Concat of boxes and scores
    starts = [n for n in model.graph.node if n.op_type == "Softmax"]
    starts += [producers[i] for i in last.input if producers[i].op_type == "Sigmoid"]
    assert len(starts) == 2, [s.name for s in starts]
    tail, stack = {s.name for s in starts}, [o for s in starts for o in s.output]
    while stack:
        for n in consumers.get(stack.pop(), []):
            if n.name not in tail:
                tail.add(n.name)
                stack.extend(n.output)
    return sorted(tail), starts[1]


def class_tensors(model, sigmoid):
    """Class Concat output, its three Reshape inputs and their head-conv inputs."""
    producers = {o: n for n in model.graph.node for o in n.output}
    concat = producers[sigmoid.input[0]]
    assert concat.op_type == "Concat" and len(concat.input) == 3, concat.name
    names = [concat.output[0]]
    for i in concat.input:
        reshape = producers[i]
        conv = producers[reshape.input[0]]
        assert reshape.op_type == "Reshape" and conv.op_type == "Conv", (reshape.name, conv.name)
        names += [reshape.output[0], conv.output[0]]
    return names


def main():
    if not FP32.exists():
        export_fp32()
    quant_pre_process(str(FP32), str(PRE), skip_symbolic_shape=False)
    model = onnx.load(str(PRE))
    tail, sigmoid = float_tail(model)
    print("float tail: %d nodes:" % len(tail),
          sorted({n.op_type for n in model.graph.node if n.name in tail}))
    rmin, rmax = (np.float32(v) for v in CLS_RANGE)  # ORT needs NumPy scalars
    overrides = {name: [{"rmin": rmin, "rmax": rmax}]
                 for name in class_tensors(model, sigmoid)}
    paths = calibration_paths()
    print("calibration frames:", len(paths))
    # Pass the ModelProto, not the path: ORT's shape inference on a path cannot
    # open this folder's non-ASCII name (桌面) on Windows.
    quantize_static(
        model, str(INT8), Reader(paths, model.graph.input[0].name),
        quant_format=QuantFormat.QDQ, per_channel=True,
        weight_type=QuantType.QInt8, activation_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=tail,
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True,
                       "TensorQuantOverrides": overrides})
    print("saved", INT8)


if __name__ == "__main__":
    main()
