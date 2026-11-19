"""Cut the int8 ONNX before its float tail: the six int8 head convs become the outputs.

On the N6 the full model (my_model_02_256x160_int8.onnx) returned NaN for
every value (2026-11-19 board self-test, test A), while
the same ONNX on the desktop is fine. Everything after the head convs
(dequantize, reshape, concat, sigmoid, DFL softmax and box decoding) runs as
float software epochs on the CPU. This variant keeps only the int8 part, so
every epoch runs on the NPU; yolo_tracker.YoloV8RawHead decodes the outputs
on the board, and only for anchors that pass the score threshold.

Outputs, in this order (float here, int8 with its own scale and zero point
after conversion):
    box_p3 [1, 64, 20, 32]  cls_p3 [1, 6, 20, 32]   (stride 8)
    box_p4 [1, 64, 10, 16]  cls_p4 [1, 6, 10, 16]   (stride 16)
    box_p5 [1, 64, 5, 8]    cls_p5 [1, 6, 5, 8]     (stride 32)

Run in this folder:
    python make_raw_head.py
Checks that decoding the cut outputs on the desktop reproduces output0 of
the full model, then writes my_model_02_256x160_int8_rawhead.onnx.
Convert like the full model, plus channel-last outputs:
    stedgeai generate --model my_model_02_256x160_int8_rawhead.onnx --target stm32n6
        --st-neural-art default@neuralart.json --relocatable
        --inputs-ch-position chlast --outputs-ch-position chlast --output-data-type int8
The report's epoch table must not list any SW epoch.
"""

from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
FULL = HERE / "my_model_02_256x160_int8.onnx"
OUT = HERE / "my_model_02_256x160_int8_rawhead.onnx"
NAMES = ("box_p3", "cls_p3", "box_p4", "cls_p4", "box_p5", "cls_p5")
# The DequantizeLinear after each Quantize stays: ST Edge AI treats a tensor as int8
# only when it sees the Q -> DQ pair (without the DQ the head convs ran as float
# software epochs). --output-data-type int8 then makes the outputs int8 again.
SOURCES = tuple("/model.22/%s.%d/%s.%d.2/Conv_output_0_DequantizeLinear_Output" % (branch, i, branch, i)
                for i in range(3) for branch in ("cv2", "cv3"))
sys.path.insert(0, str(HERE.parents[2] / "deploy" / "openmv_n6"))
import yolo_tracker as deploy  # noqa: E402


def cut(model):
    graph = model.graph
    producers = {out: node for node in graph.node for out in node.output}
    # Rename each source tensor to its output name, then keep only what feeds them.
    for source, name in zip(SOURCES, NAMES):
        if source not in producers:
            raise SystemExit("tensor not found: " + source)
        for node in graph.node:
            node.output[:] = [name if o == source else o for o in node.output]
            node.input[:] = [name if i == source else i for i in node.input]
    needed, stack = set(), list(NAMES)
    while stack:
        tensor = stack.pop()
        node = next((n for n in graph.node if tensor in n.output), None)
        if node is None or id(node) in needed:
            continue
        needed.add(id(node))
        stack.extend(node.input)
    kept = [n for n in graph.node if id(n) in needed]
    del graph.node[:]
    graph.node.extend(kept)
    used = {i for n in kept for i in n.input}
    initializers = [t for t in graph.initializer if t.name in used]
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    del graph.output[:]
    for name in NAMES:
        h, w = {"p3": (20, 32), "p4": (10, 16), "p5": (5, 8)}[name[-2:]]
        channels = 64 if name.startswith("box") else 6
        graph.output.append(onnx.helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, [1, channels, h, w]))
    del graph.value_info[:]
    return model


def quant_params(model):
    """(scale, zero_point) of each output, from its DequantizeLinear node."""
    init = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer}
    params = []
    for name in NAMES:
        node = next(n for n in model.graph.node if name in n.output)
        params.append((float(init[node.input[1]]), int(init[node.input[2]])))
    return params


def main():
    model = cut(onnx.load(str(FULL)))
    onnx.checker.check_model(model)
    onnx.save(model, str(OUT))
    params = quant_params(model)

    rng = np.random.default_rng(0)
    full = ort.InferenceSession(str(FULL), providers=["CPUExecutionProvider"])
    raw = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    worst_score = worst_box = 0.0
    for _ in range(4):
        x = rng.random((1, 3, 160, 256), dtype=np.float32)
        expected = full.run(None, {"images": x})[0][0]
        outputs = raw.run(None, {"images": x})
        # The board gets these as channel-last int8 values.
        layers = [(np.round(o.transpose(0, 2, 3, 1) / scale + zero).astype(np.int8), scale, zero)
                  for o, (scale, zero) in zip(outputs, params)]
        indices, columns, _ = deploy.decode_raw_head(layers, 0.0)
        assert indices == list(range(expected.shape[1]))
        decoded = np.array(columns, dtype=np.float32).T
        worst_score = max(worst_score, float(np.abs(decoded[4:] - expected[4:]).max()))
        worst_box = max(worst_box, float(np.abs(decoded[:4] - expected[:4]).max()))
    print("decoded vs full model on 4 random inputs: score diff %.2e, box diff %.2e px"
          % (worst_score, worst_box))
    if worst_score > 1e-4 or worst_box > 1e-2:
        raise SystemExit("decoding does not match the full model")
    print("output quantization:", dict(zip(NAMES, params)))
    print("Wrote", OUT.name)


if __name__ == "__main__":
    main()
