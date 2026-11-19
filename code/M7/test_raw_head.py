"""Tests for the raw-head decoder in deploy/openmv_n6/yolo_tracker.py.

The raw-head model (training/model_02_256/export_256x160/make_raw_head.py)
stops at the six int8 head convs; the board decodes them with
decode_raw_head / YoloV8RawHead. These tests compare that decoder with an
independent NumPy version of the YOLOv8 tail (make_anchors, DFL, dist2bbox)
and check that YoloV8RawHead hands NMS the same boxes as YoloV8PixelBoxes
does for the equivalent full-model output.
"""

from pathlib import Path
import random
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy" / "openmv_n6"))
import yolo_tracker as deploy  # noqa: E402

SIZES = ((20, 32), (10, 16), (5, 8))  # 160x256 input at strides 8, 16, 32.
# Quantization of the real raw-head outputs (make_raw_head.py prints them).
QUANT = ((0.1259, -38), (0.1550, 105), (0.0962, -23), (0.2225, 111),
         (0.1308, -55), (0.1333, 127))


def random_layers(seed):
    """Channel-last int8 outputs with a few strong class logits."""
    rng = np.random.default_rng(seed)
    layers = []
    for level, (h, w) in enumerate(SIZES):
        for kind, channels in enumerate((64, len(deploy.LABELS))):
            scale, zero = QUANT[2 * level + kind]
            values = rng.integers(-128, 128, (1, h, w, channels))
            if kind == 1:  # Mostly background, like a real frame.
                values = np.minimum(values, zero - 10)
                hot = rng.integers(0, h * w, 6)
                values.reshape(h * w, channels)[hot, rng.integers(0, channels, 6)] = 127
            layers.append((values.astype(np.int8), scale, zero))
    return layers


def reference_output(layers):
    """[10, 840] like the full model's output0, computed independently."""
    columns = []
    for level, stride in enumerate((8, 16, 32)):
        box, box_scale, box_zero = layers[2 * level]
        cls, cls_scale, cls_zero = layers[2 * level + 1]
        h, w = box.shape[1:3]
        dist = (box.reshape(h * w, 4, 16).astype(np.float64) - box_zero) * box_scale
        prob = np.exp(dist - dist.max(axis=2, keepdims=True))
        prob /= prob.sum(axis=2, keepdims=True)
        ltrb = (prob * np.arange(16)).sum(axis=2)
        ys, xs = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
        anchors = np.stack([xs.ravel(), ys.ravel()], axis=1)
        x1y1, x2y2 = anchors - ltrb[:, :2], anchors + ltrb[:, 2:]
        boxes = np.concatenate([(x1y1 + x2y2) / 2, x2y2 - x1y1], axis=1) * stride
        logits = (cls.reshape(h * w, -1).astype(np.float64) - cls_zero) * cls_scale
        columns.append(np.concatenate([boxes, 1 / (1 + np.exp(-logits))], axis=1))
    return np.concatenate(columns).T


class FakeModel:
    def __init__(self, layers, order=None):
        order = order or list(range(len(layers)))
        self.layers_in = [layers[i] for i in order]
        self.output_shape = [layer[0].shape for layer in self.layers_in]
        self.output_scale = tuple(layer[1] for layer in self.layers_in)
        self.output_zero_point = tuple(layer[2] for layer in self.layers_in)
        self.input_shape = [(1, 160, 256, 3)]

    def outputs(self):
        return [layer[0] for layer in self.layers_in]


class FullModel:
    input_shape = [(1, 160, 256, 3)]
    output_shape = [(1, 10, 840)]


class Input:
    roi = (0, 0, 640, 400)


class RecordingNMS:
    def __init__(self, width, height, roi):
        self.boxes = []

    def add_bounding_box(self, *box):
        self.boxes.append(tuple(float(v) if i < 5 else int(v) for i, v in enumerate(box)))

    def get_bounding_boxes(self, threshold, sigma):
        return self.boxes


class DecodeTests(unittest.TestCase):
    def test_matches_reference_for_every_anchor(self):
        for seed in range(3):
            layers = random_layers(seed)
            indices, columns, best = deploy.decode_raw_head(layers, 0.0)
            expected = reference_output(layers)
            self.assertEqual(indices, list(range(840)))
            got = np.array(columns).T
            np.testing.assert_allclose(got[4:], expected[4:], atol=1e-5)
            np.testing.assert_allclose(got[:4], expected[:4], atol=1e-3)
            self.assertAlmostEqual(best, expected[4:].max(), places=5)

    def test_threshold_keeps_exactly_the_anchors_above_it(self):
        layers = random_layers(7)
        expected = reference_output(layers)
        for threshold in (0.3, 0.5):
            indices, columns, _ = deploy.decode_raw_head(layers, threshold)
            above = set(np.nonzero(expected[4:].max(axis=0) >= threshold)[0].tolist())
            self.assertTrue(above)
            self.assertEqual(set(indices), above)
            np.testing.assert_allclose(np.array(columns).T, expected[:, indices], atol=1e-3)

    def test_layers_are_found_by_shape_in_any_output_order(self):
        layers = random_layers(3)
        order = list(range(6))
        random.Random(1).shuffle(order)
        model = FakeModel(layers, order)
        found = deploy.YoloV8RawHead(None).layers(model, model.outputs())
        for (a, scale_a, zero_a), (b, scale_b, zero_b) in zip(found, layers):
            self.assertIs(a, b)
            self.assertEqual((scale_a, zero_a), (scale_b, zero_b))

    def test_nms_gets_the_same_boxes_as_the_full_model_postprocess(self):
        layers = random_layers(5)
        model = FakeModel(layers)
        raw = deploy.YoloV8RawHead(RecordingNMS)
        full = deploy.YoloV8PixelBoxes(RecordingNMS)
        raw_boxes = raw(model, [Input], model.outputs())
        full_boxes = full(FullModel, [Input], [reference_output(layers).astype(np.float32)[None]])
        self.assertTrue(raw_boxes)
        self.assertEqual(len(raw_boxes), len(full_boxes))
        for a, b in zip(raw_boxes, full_boxes):
            np.testing.assert_allclose(a[:5], b[:5], atol=1e-3)
            self.assertEqual(a[5], b[5])
        self.assertAlmostEqual(raw.last_max_score, full.last_max_score, places=5)

    def test_make_postprocess_follows_the_output_count(self):
        self.assertIsInstance(deploy.make_postprocess(FakeModel(random_layers(0)), RecordingNMS),
                              deploy.YoloV8RawHead)
        self.assertIsInstance(deploy.make_postprocess(FullModel, RecordingNMS),
                              deploy.YoloV8PixelBoxes)


if __name__ == "__main__":
    unittest.main()
