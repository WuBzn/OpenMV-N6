"""Quantize the 160x256 YOLOv8 ONNX to int8 QDQ the way the working 192 model is.

The 192x192 model (deploy/openmv_n6/yolo_model_192x192.bin) runs on the N6; the first 256x160 export did
not. Its .bin shows the difference: the head's per-level Reshapes and the two
Concats (box logits, class logits) are int8 there, and only the DFL softmax,
the box decode and the class sigmoid are float. quantize.py left everything
after the six head convolutions float, so ST Edge AI had to re-quantize the
Concat itself and took the stride-32 level's zero point (127) for all three
levels: no class logit could go above 0 and no score above 0.5.

On top of the 192 layout, the three class-logit tensors, their Reshapes and
the class Concat get one fixed range (CLS_RANGE). MinMax calibration never saw
a positive stride-32 logit, so that level alone would still stop at 0.5.

Run in this folder:  python quantize_v2.py
"""

import random
import sys
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

import quantize as v1  # export_fp32, letterbox, calibration images

HERE = Path(__file__).resolve().parent
CLS_RANGE = (-16.0, 8.0)  # logits: sigmoid -16 = 1e-7, sigmoid 8 = 0.9997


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
    sigmoid = starts[1]
    return sorted(tail), sigmoid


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
    src = HERE / "my_model_02.onnx"
    pre = HERE / "my_model_02_pre.onnx"
    dst = HERE / "my_model_02_256x160_v2_int8.onnx"
    if not src.exists():
        v1.export_fp32(src)
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=False)
    model = onnx.load(str(pre))
    tail, sigmoid = float_tail(model)
    print("float tail: %d nodes:" % len(tail),
          sorted({n.op_type for n in model.graph.node if n.name in tail}))
    rmin, rmax = (np.float32(v) for v in CLS_RANGE)  # ORT needs NumPy scalars
    overrides = {name: [{"rmin": rmin, "rmax": rmax}]
                 for name in class_tensors(model, sigmoid)}
    print("class range %s on:" % (CLS_RANGE,), sorted(overrides))

    calib_clips, _ = v1.n6_clips()
    images = v1.n6_frames(calib_clips, every=12) + v1.training_images(120)
    random.Random(1).shuffle(images)
    print("calibration images:", len(images))
    # Pass the ModelProto, not the path: ORT's shape inference on a path cannot
    # open this folder's non-ASCII name (桌面) on Windows.
    quantize_static(
        model, str(dst), v1.Reader(images, model.graph.input[0].name),
        quant_format=QuantFormat.QDQ, per_channel=True,
        weight_type=QuantType.QInt8, activation_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=tail,
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True,
                       "TensorQuantOverrides": overrides})
    print("saved", dst)


if __name__ == "__main__":
    sys.exit(main())
