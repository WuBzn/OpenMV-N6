"""Tests for the 192x192 recorder (code/M0 Recording/m0_recorder_192.py) and
render_trip_video.py.

A synthetic trip is written with the recorder's own ClipLog, plus an MJPEG in
the N6's AVI layout (RIFF, "movi", one "00dc" chunk per JPEG). check_log_replay
must summarize it, and the renderer must put each logged box on its frame.
The board-only parts (camera, NPU, mjpeg, IMU) need a real N6 run.
"""

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_log_replay  # noqa: E402  (also puts code/M0 on sys.path)
import m0_recorder_192 as recorder  # noqa: E402
import render_trip_video as render  # noqa: E402

WIDTH, HEIGHT = 640, 400
CAR, PERSON = 2, 4


def frame_image(index):
    image = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    cv2.putText(image, str(index), (20, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
    return image


def avi_bytes(jpegs, index=True):
    """An AVI laid out like the N6's mjpeg module output."""
    movi = b"".join(b"00dc" + struct.pack("<I", len(j)) + j + b"\0" * (len(j) & 1)
                    for j in jpegs)
    hdrl = b"hdrl" + b"avih" + struct.pack("<I", 56) + bytes(56)
    body = (b"AVI " + b"LIST" + struct.pack("<I", len(hdrl)) + hdrl
            + b"LIST" + struct.pack("<I", 4 + len(movi)) + b"movi" + movi)
    if index:
        body += b"idx1" + struct.pack("<I", 16 * len(jpegs)) + bytes(16 * len(jpegs))
    return b"RIFF" + struct.pack("<I", len(body)) + body


def synthetic_detections(index):
    if index % 4 == 3:
        return []
    found = [(CAR, 0.82, (200 + index, 120, 80, 60))]
    if index % 2:
        found.append((PERSON, 0.41, (500, 150, 30, 70)))
    return found


def write_trip(folder, clip_lengths=(6, 5), with_detections=True):
    """Mirror m0_recorder_192.main(): meta, clips.csv, a ClipLog and MJPEG per clip."""
    meta = {"recorder": "m0_recorder_192", "run_model": True, "run_tracker": False,
            "model": "/rom/yolo_model_192x192.bin", "labels": list(recorder.LABELS),
            "frame_width": WIDTH, "frame_height": HEIGHT}
    recorder.write_text("%s/meta.json" % folder, json.dumps(meta))
    recorder.write_text("%s/clips.csv" % folder, ",".join(recorder.CLIP_COLUMNS) + "\n")
    t_ms, index = 0, 0
    sampler = recorder.ImuSampler(lambda: (12.5, -0.4, (0.1, -0.2, 0.3), (10.0, 0.0, -980.0)))
    for clip, length in enumerate(clip_lengths, 1):
        prefix = "%s/road_%04d" % (folder, clip)
        log = recorder.ClipLog(prefix)
        jpegs = []
        try:
            for _ in range(length):
                t_ms += 80
                imu_values = sampler.read(t_ms)
                jpegs.append(cv2.imencode(".jpg", frame_image(index))[1].tobytes())
                sampler.poll(t_ms + 30)
                detections = synthetic_detections(index) if with_detections else []
                max_score = max([0.12] + [s for _, s, _ in detections])
                log.write(t_ms, imu_values, sampler.take(),
                          (20.0, 3.0, 33.0, None, 0.5, 0.1), detections, max_score)
                index += 1
        finally:
            log.close()
            recorder.write_text("%s/clips.csv" % folder, log.summary_row(clip), "a")
        Path(prefix + ".mjpeg").write_bytes(avi_bytes(jpegs))


class FakeNMS:
    def __init__(self, width, height, roi):
        self.boxes = []

    def add_bounding_box(self, x1, y1, x2, y2, score, class_id):
        self.boxes.append((class_id, round(score, 3), (round(x1, 1), round(y1, 1),
                                                         round(x2 - x1, 1), round(y2 - y1, 1))))

    def get_bounding_boxes(self, threshold, sigma):
        grouped = [[] for _ in recorder.LABELS]
        for class_id, score, box in self.boxes:
            grouped[class_id].append((box, score))
        return grouped


class FakeModel:
    input_shape = [(1, 192, 192, 3)]

    def __init__(self, shape, scale=0.0, zero=0):
        self.output_shape = [shape]
        self.output_scale = [scale]
        self.output_zero_point = [zero]


class Input:
    roi = (0, 0, WIDTH, HEIGHT)


def model_output(anchors=756):
    """[10, anchors] like yolo_model_192x192.bin: pixel boxes, then class scores."""
    out = np.zeros((10, anchors), np.float32)
    out[0] = out[1] = np.linspace(4, 188, anchors)
    out[2:4] = 10
    out[4:] = 0.01
    out[0:4, 100] = (96, 80, 40, 20)
    out[4 + CAR, 100] = 0.8
    out[0:4, 500] = (30, 100, 12, 30)
    out[4 + PERSON, 500] = 0.45
    out[4, 600] = 0.2  # Under the threshold.
    return out


class YoloV8DetectTests(unittest.TestCase):
    expected = [(CAR, 0.8, (76.0, 70.0, 40.0, 20.0)), (PERSON, 0.45, (24.0, 85.0, 12.0, 30.0))]

    def detect(self, model, output):
        post = recorder.YoloV8Detect(FakeNMS)
        found = recorder.flatten(post(model, [Input()], [output]))
        return post, found

    def test_pixel_boxes(self):
        post, found = self.detect(FakeModel((1, 10, 756)), model_output().reshape(1, 10, 756))
        self.assertEqual(found, self.expected)
        self.assertAlmostEqual(post.max_score, 0.8, places=5)

    def test_normalized_and_anchor_major_outputs(self):
        normalized = model_output()
        normalized[:4] /= 192
        self.assertEqual(self.detect(FakeModel((1, 10, 756)),
                                     normalized.reshape(1, 10, 756))[1], self.expected)
        anchor_major = model_output().T.copy().reshape(1, 756, 10)
        self.assertEqual(self.detect(FakeModel((1, 756, 10)), anchor_major)[1], self.expected)

    def test_nan_output_gives_no_boxes_and_nan_score(self):
        output = model_output()
        output[2, 7] = np.nan
        post, found = self.detect(FakeModel((1, 10, 756)), output.reshape(1, 10, 756))
        self.assertEqual(found, [])
        self.assertTrue(post.has_nan)
        self.assertNotEqual(post.max_score, post.max_score)
        self.assertEqual(recorder.frame_row(0, 0, (0.0, 0.0, None, None), [None] * 6,
                                            post.max_score).rstrip().split(",")[-1], "nan")


class TripFormatTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        write_trip(self.folder)

    def tearDown(self):
        self.temp.cleanup()

    def test_columns_match_m0_recorder(self):
        m0 = check_log_replay.m0_recorder
        self.assertEqual(recorder.FRAME_COLUMNS, m0.FRAME_COLUMNS)
        self.assertEqual(recorder.DETECTION_COLUMNS, m0.DETECTION_COLUMNS)
        self.assertEqual(recorder.IMU_COLUMNS, m0.IMU_COLUMNS)
        self.assertFalse((self.folder / "road_0001_tracks.csv").exists())

    def test_replay_check_summarizes_detection_only_trip(self):
        report = check_log_replay.check_trip(self.folder)
        with patch("builtins.print") as printed:
            check_log_replay.print_report(self.folder, report)
        lines = [" ".join(str(a) for a in call.args) for call in printed.call_args_list]
        expected = sum(len(synthetic_detections(i)) for i in range(11))
        self.assertEqual(report["warnings"], [])
        self.assertEqual((report["frames"], report["replayed"], report["detections"]),
                         (11, 0, expected))
        self.assertEqual(report["clips"][0]["stage_ms"]["track"], None)
        self.assertEqual(report["clips"][0]["stage_ms"]["model"], 33.0)
        self.assertTrue(lines[-1].startswith("Detections only (no tracker log): 11 frames"),
                        lines[-1])

    def test_long_detection_only_run_without_boxes_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            write_trip(temp, clip_lengths=(160, 150), with_detections=False)
            report = check_log_replay.check_trip(temp)
            with patch("builtins.print") as printed:
                check_log_replay.print_report(temp, report)
        last = " ".join(str(a) for a in printed.call_args_list[-1].args)
        self.assertTrue(report["no_detections"])
        self.assertTrue(last.startswith("FAIL: the model ran on 310 frames"), last)


class MjpegReaderTests(unittest.TestCase):
    def test_reads_every_chunk_and_stops_at_index(self):
        jpegs = [b"\xff\xd8abc\xff\xd9", b"\xff\xd8abcd\xff\xd9"]  # Odd and even sizes.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "a.mjpeg")
            path.write_bytes(avi_bytes(jpegs))
            self.assertEqual(render.mjpeg_frames(path), jpegs)

    def test_clip_cut_short_keeps_complete_frames(self):
        jpegs = [bytes([0xFF, 0xD8]) + bytes([i]) * 100 + b"\xff\xd9" for i in range(5)]
        data = avi_bytes(jpegs, index=False)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "a.mjpeg")
            path.write_bytes(data[:-50])  # Power cut in the middle of the last frame.
            self.assertEqual(render.mjpeg_frames(path), jpegs[:4])


class RenderTests(unittest.TestCase):
    def test_draw_detections_uses_class_color(self):
        image = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
        drawn = render.draw_detections(image, [(CAR, 0.8, (100.4, 200.0, 50.0, 40.0)),
                                               (PERSON, 0.2, (300, 50, 20, 40))],
                                       recorder.LABELS, min_score=0.3)
        self.assertEqual(drawn, 1)
        self.assertEqual(tuple(image[240, 125]), render.COLORS[CAR])  # Bottom edge.
        self.assertEqual(tuple(image[70, 300]), (90, 90, 90))  # Below min_score.

    def test_render_trip_puts_boxes_on_logged_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            write_trip(temp)
            with patch("builtins.print"):
                self.assertEqual(render.main([temp]), 0)
            out = Path(temp, "render")
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ["road_0001_boxes.mp4", "road_0002_boxes.mp4"])
            capture = cv2.VideoCapture(str(out / "road_0001_boxes.mp4"))
            rendered = []
            try:
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    rendered.append(image.astype(int))
            finally:
                capture.release()  # Windows cannot delete an open file.
        self.assertEqual(len(rendered), 6)
        for index, image in enumerate(rendered):
            # The car box's left edge, away from the label and the info line.
            x = 200 + index
            edge = np.abs(image[150:170, x - 1:x + 2] - 90).mean()
            if synthetic_detections(index):
                self.assertGreater(edge, 40, "frame %d has no box" % index)
            else:
                self.assertLess(edge, 15, "frame %d has a box" % index)


if __name__ == "__main__":
    unittest.main()
