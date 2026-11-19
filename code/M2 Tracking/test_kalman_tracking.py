"""Desktop tests for the tracker in m2_tracker_256.py (m2_tracker_192.py is the
same file with another model path).

    python -B -m unittest discover -s "code/M2 Tracking" -p test_kalman_tracking.py -v
"""

import importlib.util
from itertools import permutations
import math
from pathlib import Path
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parent / "m2_tracker_256.py"
SPEC = importlib.util.spec_from_file_location("m2_tracker", SCRIPT)
tracker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tracker)

BICYCLE, BUS, CAR, MOTORCYCLE, PERSON, TRUCK = range(6)


class KalmanTrackingTests(unittest.TestCase):
    def test_hungarian_assignment_finds_rectangular_minimum(self):
        for cost in (((4, 1, 3), (2, 0, 5), (3, 2, 2)),
                     ((0.1, 0.2, 32, 32), (0.15, 1.15, 32, 32)),
                     ((1e6, 32, 32), (0.2, 32, 32))):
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
        first = tracker.Track(1, CAR, 0.9, (100, 80, 60, 50), 640, 480)
        second = tracker.Track(2, CAR, 0.9, (140, 80, 60, 50), 640, 480)
        manager.tracks, manager.next_id = [first, second], 3
        detections = [(CAR, 0.9, (110, 80, 60, 50)), (CAR, 0.9, (130, 80, 60, 50))]
        overlaps = {(100, 110): 0.9, (100, 130): 0.8, (140, 110): 0.85, (140, 130): 0.1}

        def overlap(predicted, detected):
            return overlaps[round(predicted[0]), round(detected[0])]

        with patch.object(tracker, "box_iou", side_effect=overlap):
            tracks = manager.step(detections, 640, 480, 0.1)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(first.last_detection_box, detections[1][2])
        self.assertEqual(second.last_detection_box, detections[0][2])

    def test_vehicle_classes_share_a_track(self):
        # A scooter: bicycle far away, then motorcycle, then car close up.
        manager = tracker.TrackManager()
        manager.step([(BICYCLE, 0.9, (100, 80, 30, 40))], 640, 480, None)
        track_id = manager.tracks[0].id
        for frame, class_id in enumerate((MOTORCYCLE, CAR, TRUCK, BUS), 1):
            tracks = manager.step([(class_id, 0.9, (100 + frame, 80, 30, 40))],
                                  640, 480, 0.1)
            self.assertEqual([(t.id, t.class_id, t.matched) for t in tracks],
                             [(track_id, class_id, True)])

    def test_person_does_not_match_a_vehicle_track(self):
        manager = tracker.TrackManager()
        manager.step([(CAR, 0.9, (100, 80, 60, 50))], 640, 480, None)
        car_id = manager.tracks[0].id
        tracks = manager.step([(PERSON, 0.9, (100, 80, 60, 50))], 640, 480, 0.1)
        by_id = {track.id: track for track in tracks}
        self.assertEqual(len(by_id), 2)
        self.assertFalse(by_id[car_id].matched)
        self.assertEqual(by_id[car_id].class_id, CAR)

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
        errors = []
        for offset in (8, -7, 6, -8, 7, -6) * 8:
            kf.predict(0.1)
            kf.update((100 + offset, 60, 80, 100))
            errors.append(abs(kf.box()[0] - 100))
        self.assertLess(sum(errors[12:]) / len(errors[12:]), 4)

    def test_long_irregular_sequence_stays_finite(self):
        kf = tracker.BoxKalmanFilter((80, 70, 55, 45), 640, 480)
        elapsed = 0.0
        for frame in range(1, 601):
            dt = 0.055 + (frame % 5) * 0.008
            elapsed += dt
            kf.predict(dt)
            if frame % 17:
                kf.update((80 + 8 * elapsed + 3 * math.sin(frame), 70 + 4 * elapsed,
                           55 + 8 * math.sin(elapsed * 0.3),
                           45 + 5 * math.sin(elapsed * 0.2)))
            self.assertTrue(all(math.isfinite(float(v)) for v in kf.x))

    def test_gap_prediction_and_track_recovery(self):
        manager = tracker.TrackManager()
        manager.step([(CAR, 0.9, (100, 80, 60, 50))], 640, 480, None)
        track_id = manager.step([(CAR, 0.9, (104, 80, 60, 50))], 640, 480, 0.1)[0].id
        for _ in range(2):
            tracks = manager.step([], 640, 480, 0.1)
            self.assertEqual((tracks[0].id, tracks[0].matched), (track_id, False))
        tracks = manager.step([(CAR, 0.9, (116, 80, 60, 50))], 640, 480, 0.1)
        self.assertEqual([(t.id, t.matched) for t in tracks], [(track_id, True)])

    def test_track_is_dropped_after_max_misses(self):
        manager = tracker.TrackManager()
        manager.step([(CAR, 0.9, (100, 80, 60, 50))], 640, 480, None)
        for _ in range(tracker.MAX_MISSES):
            self.assertEqual(len(manager.step([], 640, 480, 0.1)), 1)
        self.assertEqual(manager.step([], 640, 480, 0.1), [])

    def test_track_confirmation_requires_consecutive_matches(self):
        manager = tracker.TrackManager()
        manager.step([(CAR, 0.9, (100, 80, 60, 50))], 640, 480, None)
        self.assertFalse(manager.tracks[0].confirmed)
        manager.step([], 640, 480, 0.1)
        manager.step([(CAR, 0.9, (100, 80, 60, 50))], 640, 480, 0.1)
        self.assertFalse(manager.tracks[0].confirmed)
        manager.step([(CAR, 0.9, (100, 80, 60, 50))], 640, 480, 0.1)
        self.assertTrue(manager.tracks[0].confirmed)

    def test_distinct_targets_keep_ids(self):
        manager = tracker.TrackManager()
        manager.step([(CAR, 0.9, (40, 80, 60, 50)), (CAR, 0.9, (350, 80, 60, 50)),
                      (PERSON, 0.9, (210, 200, 30, 70))], 640, 480, None)
        initial = {round(t.filter.box()[0]): t.id for t in manager.tracks}
        for frame in range(1, 8):
            manager.step([(CAR, 0.9, (40 + frame * 3, 80, 60, 50)),
                          (CAR, 0.9, (350 - frame * 2, 80, 60, 50)),
                          (PERSON, 0.9, (210, 200 + frame, 30, 70))], 640, 480, 0.1)
        by_id = {t.id: t for t in manager.tracks}
        self.assertEqual(len(by_id), 3)
        self.assertAlmostEqual(by_id[initial[40]].filter.box()[0], 61, delta=3)
        self.assertAlmostEqual(by_id[initial[350]].filter.box()[0], 336, delta=3)

    def test_invalid_boxes_low_scores_and_long_gap(self):
        self.assertFalse(tracker.valid_box((0, 0, 0, 10), 640, 480))
        self.assertFalse(tracker.valid_box((math.nan, 0, 10, 10), 640, 480))
        manager = tracker.TrackManager()
        manager.step([(CAR, 0.3, (100, 80, 60, 50)),
                      (CAR, 0.9, (math.nan, 0, 20, 20))], 640, 480, None)
        self.assertEqual(manager.tracks, [])
        manager.step([(CAR, 0.9, (100, 80, 60, 50))], 640, 480, 0.1)
        old_id = manager.tracks[0].id
        manager.step([(CAR, 0.9, (100, 80, 60, 50))], 640, 480, 1.5)
        self.assertNotEqual(manager.tracks[0].id, old_id)

    def test_per_class_birth_and_update_thresholds(self):
        box = (100, 80, 60, 50)
        for class_id, (new, update) in enumerate(zip(tracker.NEW_SCORE_BY_CLASS,
                                                     tracker.UPDATE_SCORE_BY_CLASS)):
            with self.subTest(class_id=class_id):
                manager = tracker.TrackManager()
                self.assertEqual(manager.step([(class_id, new - 0.01, box)],
                                              640, 480, None), [])
                track_id = manager.step([(class_id, new, box)], 640, 480, 0.1)[0].id
                tracks = manager.step([(class_id, update - 0.01, box)], 640, 480, 0.1)
                self.assertFalse(tracks[0].matched)
                tracks = manager.step([(class_id, update, box)], 640, 480, 0.1)
                self.assertEqual([(t.id, t.matched) for t in tracks], [(track_id, True)])


if __name__ == "__main__":
    unittest.main()
