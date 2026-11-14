"""Desktop replay checks for the deployed N6 Kalman tracker."""

import importlib.util
from itertools import permutations
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "openmv_n6" / "my_model_02_n6.py"
SPEC = importlib.util.spec_from_file_location("n6_tracker", SCRIPT)
tracker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tracker)


class KalmanTrackingTests(unittest.TestCase):
    def test_hungarian_assignment_finds_rectangular_minimum(self):
        matrices = (
            ((4, 1, 3), (2, 0, 5), (3, 2, 2)),
            ((0.1, 0.2, 32, 32), (0.15, 1.15, 32, 32)),
            ((1e6, 32, 32), (0.2, 32, 32)),
        )
        for cost in matrices:
            chosen = tracker.hungarian_assignment(cost)
            self.assertEqual(len(set(chosen)), len(cost))
            total = sum(cost[row][column] for row, column in enumerate(chosen))
            expected = min(sum(cost[row][column] for row, column in enumerate(choice))
                           for choice in permutations(range(len(cost[0])), len(cost)))
            self.assertAlmostEqual(total, expected)
        self.assertEqual(tracker.hungarian_assignment([]), [])

    def test_hungarian_association_avoids_greedy_trap(self):
        manager = tracker.TrackManager()
        manager.frame_size = (640, 480)
        first = tracker.Track(1, 2, 0.9, (100, 80, 60, 50), 640, 480)
        second = tracker.Track(2, 2, 0.9, (140, 80, 60, 50), 640, 480)
        manager.tracks = [first, second]
        manager.next_id = 3
        detections = [(2, 0.9, (110, 80, 60, 50)),
                      (2, 0.9, (130, 80, 60, 50))]
        overlaps = {(100, 110): 0.9, (100, 130): 0.8,
                    (140, 110): 0.85, (140, 130): 0.1}

        def overlap(predicted, detected):
            return overlaps[round(predicted[0]), round(detected[0])]

        with patch.object(tracker, "box_iou", side_effect=overlap):
            tracks = manager.step(detections, 640, 480, 0.1)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(first.last_detection_box, detections[1][2])
        self.assertEqual(second.last_detection_box, detections[0][2])
        self.assertTrue(all(track.matched for track in tracks))

    def test_hungarian_leaves_incompatible_track_unmatched(self):
        manager = tracker.TrackManager()
        manager.step([(2, 0.9, (100, 80, 60, 50))], 640, 480, None)
        original_id = manager.tracks[0].id
        tracks = manager.step([(4, 0.9, (100, 80, 60, 50))], 640, 480, 0.1)
        by_id = {track.id: track for track in tracks}
        self.assertEqual(len(by_id), 2)
        self.assertFalse(by_id[original_id].matched)
        self.assertTrue(next(track for track in tracks if track.class_id == 4).matched)

    def test_box_round_trip_and_constant_velocity(self):
        kf = tracker.BoxKalmanFilter((100, 60, 80, 100), 640, 480)
        for got, expected in zip(kf.box(), (100, 60, 80, 100)):
            self.assertAlmostEqual(got, expected, places=3)
        for frame in range(1, 25):
            kf.predict(0.1)
            kf.update((100 + frame * 2, 60 + frame, 80, 100))
        self.assertAlmostEqual(kf.box()[0], 148, delta=2)
        self.assertAlmostEqual(float(kf.x[4]) * 640, 20, delta=3)

    def test_static_box_jitter_reduction(self):
        kf = tracker.BoxKalmanFilter((100, 60, 80, 100), 640, 480)
        offsets = (8, -7, 6, -8, 7, -6) * 8
        filtered_errors = []
        for offset in offsets:
            kf.predict(0.1)
            kf.update((100 + offset, 60, 80, 100))
            filtered_errors.append(abs(kf.box()[0] - 100))
        self.assertLess(sum(filtered_errors[12:]) / len(filtered_errors[12:]), 4)

    def test_long_irregular_sequence_stays_finite(self):
        kf = tracker.BoxKalmanFilter((80, 70, 55, 45), 640, 480)
        elapsed = 0.0
        for frame in range(1, 601):
            dt = 0.055 + (frame % 5) * 0.008
            elapsed += dt
            kf.predict(dt)
            if frame % 17 != 0:
                width = 55 + 8 * math.sin(elapsed * 0.3)
                height = 45 + 5 * math.sin(elapsed * 0.2)
                kf.update((80 + 8 * elapsed + 3 * math.sin(frame),
                           70 + 4 * elapsed, width, height))
            self.assertTrue(all(math.isfinite(float(value)) for value in kf.x))
            self.assertTrue(all(math.isfinite(float(value)) for value in kf.box()))

    def test_gap_prediction_and_track_recovery(self):
        manager = tracker.TrackManager()
        manager.step([(2, 0.9, (100, 80, 60, 50))], 640, 480, None)
        tracks = manager.step([(2, 0.9, (104, 80, 60, 50))], 640, 480, 0.1)
        track_id = tracks[0].id
        for _ in range(2):
            tracks = manager.step([], 640, 480, 0.1)
            self.assertEqual(tracks[0].id, track_id)
            self.assertFalse(tracks[0].matched)
        tracks = manager.step([(2, 0.9, (116, 80, 60, 50))], 640, 480, 0.1)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].id, track_id)
        self.assertTrue(tracks[0].matched)

    def test_track_confirmation_requires_consecutive_matches(self):
        manager = tracker.TrackManager()
        manager.step([(2, 0.9, (100, 80, 60, 50))], 640, 480, None)
        self.assertFalse(manager.tracks[0].confirmed)
        manager.step([], 640, 480, 0.1)
        manager.step([(2, 0.9, (100, 80, 60, 50))], 640, 480, 0.1)
        self.assertFalse(manager.tracks[0].confirmed)
        manager.step([(2, 0.9, (100, 80, 60, 50))], 640, 480, 0.1)
        self.assertTrue(manager.tracks[0].confirmed)

    def test_distinct_targets_keep_ids(self):
        manager = tracker.TrackManager()
        manager.step([(2, 0.9, (40, 80, 60, 50)),
                      (2, 0.9, (350, 80, 60, 50)),
                      (4, 0.9, (210, 200, 30, 70))], 640, 480, None)
        initial = {round(t.filter.box()[0]): t.id for t in manager.tracks}
        for frame in range(1, 8):
            manager.step([(2, 0.9, (40 + frame * 3, 80, 60, 50)),
                          (2, 0.9, (350 - frame * 2, 80, 60, 50)),
                          (4, 0.9, (210, 200 + frame, 30, 70))], 640, 480, 0.1)
        by_id = {t.id: t for t in manager.tracks}
        self.assertEqual(len(by_id), 3)
        self.assertAlmostEqual(by_id[initial[40]].filter.box()[0], 61, delta=3)
        self.assertAlmostEqual(by_id[initial[350]].filter.box()[0], 336, delta=3)

    def test_invalid_boxes_scores_and_long_gap(self):
        self.assertFalse(tracker.valid_box((0, 0, 0, 10), 640, 480))
        self.assertFalse(tracker.valid_box((math.nan, 0, 10, 10), 640, 480))
        manager = tracker.TrackManager()
        manager.step([(2, 0.3, (100, 80, 60, 50)),
                      (2, 0.9, (math.nan, 0, 20, 20))], 640, 480, None)
        self.assertEqual(manager.tracks, [])
        manager.step([(2, 0.9, (100, 80, 60, 50))], 640, 480, 0.1)
        old_id = manager.tracks[0].id
        manager.step([(2, 0.9, (100, 80, 60, 50))], 640, 480, 1.5)
        self.assertNotEqual(manager.tracks[0].id, old_id)

    def test_per_class_birth_and_update_thresholds_preserve_existing_id(self):
        self.assertEqual(tracker.NEW_SCORE_BY_CLASS,
                         (0.5, 0.5, 0.6, 0.6, 0.5, 0.5))
        self.assertEqual(tracker.UPDATE_SCORE_BY_CLASS,
                         (0.3, 0.3, 0.4, 0.4, 0.3, 0.3))
        box = (100, 80, 60, 50)
        for class_id, (new_score, update_score) in enumerate(zip(
                tracker.NEW_SCORE_BY_CLASS, tracker.UPDATE_SCORE_BY_CLASS)):
            with self.subTest(class_id=class_id):
                manager = tracker.TrackManager()
                self.assertEqual(manager.step([(class_id, new_score - 0.01, box)],
                                              640, 480, None), [])
                tracks = manager.step([(class_id, new_score, box)],
                                      640, 480, 0.1)
                self.assertEqual(len(tracks), 1)
                track_id = tracks[0].id
                tracks = manager.step([(class_id, update_score - 0.01, box)],
                                      640, 480, 0.1)
                self.assertFalse(tracks[0].matched)
                tracks = manager.step([(class_id, update_score, box)],
                                      640, 480, 0.1)
                self.assertEqual(len(tracks), 1)
                self.assertEqual(tracks[0].id, track_id)
                self.assertTrue(tracks[0].matched)

    def test_model_output_is_interpreted_in_input_pixels(self):
        captured = []

        class FakeNMS:
            def __init__(self, width, height, roi):
                self.width, self.height, self.roi = width, height, roi

            def add_bounding_box(self, *values):
                captured.append(values)

            def get_bounding_boxes(self, threshold, sigma):
                return [[((50, 60, 20, 30), 0.8)]]

        class FakeModel:
            input_shape = [(1, 192, 192, 3)]
            output_shape = [(1, 10, 756)]

        class FakeInput:
            roi = (0, 0, 640, 480)

        output = np.zeros((1, 10, 756), dtype=np.float32)
        output[0, :4, 10] = (100, 90, 40, 20)
        output[0, 4, 10] = 0.9
        processor = tracker.YoloV8PixelBoxes(FakeNMS)
        processor(FakeModel(), [FakeInput()], [output])
        self.assertEqual(tuple(float(v) for v in captured[0][:4]), (80, 80, 120, 100))
        self.assertEqual(int(captured[0][5]), 0)
        self.assertAlmostEqual(processor.last_max_score, 0.9, places=5)

    def test_ulab_solver_path_with_compatible_host_stub(self):
        fake_ulab = types.ModuleType("ulab")
        fake_ulab.numpy = np
        fake_ulab.scipy = types.SimpleNamespace(
            linalg=types.SimpleNamespace(
                cho_solve=lambda lower, rhs: np.linalg.solve(lower @ lower.T, rhs)
            )
        )
        with patch.dict(sys.modules, {"ulab": fake_ulab}):
            spec = importlib.util.spec_from_file_location("n6_ulab_stub", SCRIPT)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        self.assertTrue(module.IS_ULAB)
        kf = module.BoxKalmanFilter((100, 60, 80, 100), 640, 480)
        kf.predict(0.1)
        kf.update((102, 61, 80, 100))
        self.assertAlmostEqual(kf.box()[0], 102, delta=1)


if __name__ == "__main__":
    unittest.main()
