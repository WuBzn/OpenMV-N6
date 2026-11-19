"""Tests for the 256x160 recorder (code/M0 Recording/m0_recorder_256.py).

It is m0_recorder_192.py with another model and choose_model(), which falls
back from the ROMFS model to the card copy. The shared parts are tested in
test_m0_recorder_192.py; here: decoding a [1, 10, 840] output with
256x160 pixel boxes, the log columns, and every choose_model() case.
"""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_log_replay  # noqa: E402  (also puts code/M0 on sys.path)
import m0_recorder_256 as recorder  # noqa: E402
from test_m0_recorder_192 import CAR, PERSON, FakeNMS, Input  # noqa: E402

ROM, SD = recorder.MODEL_PATHS
ANCHORS = 840  # 32x20 + 16x10 + 8x5


def model_output(nan=False):
    """[1, 10, 840] like yolo_model_256x160.bin: boxes in 256x160 pixels, then scores."""
    out = np.zeros((10, ANCHORS), np.float32)
    out[0] = np.linspace(4, 252, ANCHORS)
    out[1] = np.linspace(4, 156, ANCHORS)
    out[2:4] = 10
    out[4:] = 0.01
    out[0:4, 100] = (200, 60, 40, 20)
    out[4 + CAR, 100] = 0.9
    out[0:4, 820] = (30, 120, 12, 30)
    out[4 + PERSON, 820] = 0.4
    if nan:
        out[:, 5] = np.nan
    return out.reshape(1, 10, ANCHORS)


class FakeModel:
    input_shape = [(1, 160, 256, 3)]
    output_shape = [(1, 10, ANCHORS)]
    output_scale = [1.0]
    output_zero_point = [0]

    def __init__(self, path, nan=False, fail=False):
        self.path, self.nan, self.fail = path, nan, fail

    def predict(self, images, callback):
        if self.fail:
            raise OSError("NPU error")
        return callback(self, [Input()], [model_output(self.nan)])


class DecodeTests(unittest.TestCase):
    def test_pixel_boxes_at_256x160(self):
        post = recorder.YoloV8Detect(FakeNMS)
        found = recorder.flatten(post(FakeModel(ROM), [Input()], [model_output()]))
        self.assertEqual(found, [(CAR, 0.9, (180.0, 50.0, 40.0, 20.0)),
                                 (PERSON, 0.4, (24.0, 105.0, 12.0, 30.0))])
        self.assertAlmostEqual(post.max_score, 0.9, places=5)

    def test_columns_match_m0_recorder(self):
        m0 = check_log_replay.m0_recorder
        self.assertEqual(recorder.FRAME_COLUMNS, m0.FRAME_COLUMNS)
        self.assertEqual(recorder.DETECTION_COLUMNS, m0.DETECTION_COLUMNS)
        self.assertEqual(recorder.IMU_COLUMNS, m0.IMU_COLUMNS)

    def test_rom_model_comes_first(self):
        self.assertTrue(ROM.startswith("/rom/") and SD.startswith("/sdcard/"))


class ChooseModelTests(unittest.TestCase):
    def choose(self, present, nan=(), fail=()):
        loaded = []

        def load(path):
            loaded.append(path)
            return FakeModel(path, nan=path in nan, fail=path in fail)

        post = recorder.YoloV8Detect(FakeNMS)
        with patch("builtins.print"):
            model, path, check = recorder.choose_model(
                load, object(), post, exists=lambda p: p in present)
        self.assertEqual(model.path, path)
        return path, check, loaded

    def test_rom_model_ok(self):
        path, check, loaded = self.choose(present=(ROM, SD))
        self.assertEqual((path, loaded), (ROM, [ROM]))
        self.assertEqual(check, [[ROM, "ok"]])

    def test_rom_nan_falls_back_to_card(self):
        path, check, _ = self.choose(present=(ROM, SD), nan=(ROM,))
        self.assertEqual(path, SD)
        self.assertEqual(check, [[ROM, "nan"], [SD, "ok"]])

    def test_rom_missing_uses_card(self):
        path, check, _ = self.choose(present=(SD,))
        self.assertEqual(path, SD)
        self.assertEqual(check, [[ROM, "missing"], [SD, "ok"]])

    def test_rom_error_uses_card(self):
        path, check, _ = self.choose(present=(ROM, SD), fail=(ROM,))
        self.assertEqual(path, SD)
        self.assertTrue(check[0][1].startswith("error: OSError"), check)

    def test_both_nan_keeps_the_last_so_video_still_records(self):
        path, check, _ = self.choose(present=(ROM, SD), nan=(ROM, SD))
        self.assertEqual(path, SD)
        self.assertEqual(check, [[ROM, "nan"], [SD, "nan"]])

    def test_rom_nan_and_card_missing_keeps_rom(self):
        path, check, _ = self.choose(present=(ROM,), nan=(ROM,))
        self.assertEqual(path, ROM)
        self.assertEqual(check, [[ROM, "nan"], [SD, "missing"]])

    def test_no_model_raises(self):
        with self.assertRaises(RuntimeError):
            self.choose(present=())


if __name__ == "__main__":
    unittest.main()
