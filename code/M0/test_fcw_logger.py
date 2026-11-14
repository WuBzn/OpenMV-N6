"""Round-trip tests for the M0 per-frame logs.

A synthetic trip is written with the board's ClipLog and TrackManager code,
then check_log_replay must reproduce it. This checks the log format and the
replay plumbing; board-versus-desktop float32 agreement needs a real N6 log.
"""

import builtins
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_log_replay  # noqa: E402  (also puts deploy/openmv_n6 on sys.path)

fcw_logger = check_log_replay.fcw_logger
tracker = fcw_logger.tracker
CLIP_LENGTHS = (30, 25)
GAP_INDEX = 40  # A 1.3 s pause here makes the tracker reset, as on the board.


def synthetic_detections(index):
    """Two cars with tied int8-like scores, plus a flickering motorcycle."""
    grow = index * 0.6
    detections = [(2, 0.8125, (int(300 - grow), int(150 - grow / 2),
                               int(40 + 2 * grow), int(30 + grow)))]
    if index % 7 != 3:  # Missed detections leave predicted-only frames.
        detections.append((2, 0.8125, (420 + index, 160, 36, 28)))
    if index % 3:  # Scores around NEW_SCORE (0.6): tracks start, miss and end.
        detections.append((3, 0.55 + 0.02 * (index % 5), (100 + 2 * index, 200, 14, 24)))
    return detections


def write_trip(folder):
    fcw_logger.write_meta(str(folder), {
        "frame_width": 640, "frame_height": 400,
        "tracker": fcw_logger.tracker_params(),
    })
    manager = tracker.TrackManager()
    t_ms, last_t_ms, index = 0, None, 0
    for clip, length in enumerate(CLIP_LENGTHS, 1):
        log = fcw_logger.ClipLog("%s/road_%04d" % (folder, clip))
        try:
            for frame in range(length):
                t_ms += 1300 if index == GAP_INDEX else 95 + (index * 7) % 20
                dt = fcw_logger.frame_dt(t_ms, last_t_ms)
                last_t_ms = t_ms
                detections = synthetic_detections(index)
                tracks = manager.step(detections, 640, 400, dt)
                gyro = None if index % 2 else (0.1, -0.2, 0.3)
                log.write(frame, t_ms, (1.5, -0.3, gyro, (10.0, 20.0, -1000.0)),
                          detections, tracks, (1.0, 2.0, 3.0, 4.0, 5.0))
                index += 1
        finally:
            log.close()


def edit_lines(path, change):
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(change(lines)))


class ClipLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        write_trip(self.folder)

    def tearDown(self):
        self.temp.cleanup()

    def test_replay_matches_log(self):
        report = check_log_replay.check_trip(self.folder)
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["frames"], sum(CLIP_LENGTHS))
        self.assertGreater(report["track_rows"], sum(CLIP_LENGTHS))
        self.assertEqual(report["mismatched_frames"], 0, report["messages"])

    def test_tracks_continue_across_clips(self):
        _, _, first = check_log_replay.load_clip(str(self.folder / "road_0001"))
        _, _, second = check_log_replay.load_clip(str(self.folder / "road_0002"))
        last_ids = set(first[CLIP_LENGTHS[0] - 1])
        self.assertTrue(last_ids)
        self.assertEqual(set(second[0]), last_ids)

    def test_changed_track_is_reported(self):
        path = self.folder / "road_0002_tracks.csv"

        def shift_kf_x(lines):
            fields = lines[5].split(",")
            fields[6] = "%.3f" % (float(fields[6]) + 1.0)
            lines[5] = ",".join(fields)
            return lines

        edit_lines(path, shift_kf_x)
        report = check_log_replay.check_trip(self.folder)
        self.assertGreaterEqual(report["mismatched_frames"], 1)
        self.assertIn("Kalman box", report["messages"][0])

    def test_unflushed_tail_is_ignored(self):
        # Frame rows are flushed last, so a power cut can leave detection and
        # track rows for frames that *_frames.csv does not list yet.
        edit_lines(self.folder / "road_0002_frames.csv", lambda lines: lines[:-3])
        edit_lines(self.folder / "road_0002_tracks.csv",
                   lambda lines: lines[:-1] + [lines[-1][:10]])
        report = check_log_replay.check_trip(self.folder)
        self.assertEqual(report["frames"], sum(CLIP_LENGTHS) - 3)
        self.assertEqual(report["mismatched_frames"], 0, report["messages"])

    def test_missing_gyro_is_blank(self):
        frames, _, _ = check_log_replay.load_clip(str(self.folder / "road_0001"))
        self.assertEqual(frames[0]["gyro_x_dps"], "0.10")
        self.assertEqual((frames[1]["gyro_x_dps"], frames[1]["gyro_z_dps"]), ("", ""))
        self.assertEqual(frames[1]["acc_z_mg"], "-1000.0")

    def test_changed_tracker_setting_warns(self):
        meta_path = self.folder / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["tracker"]["max_tracks"] += 1
        meta_path.write_text(json.dumps(meta))
        report = check_log_replay.check_trip(self.folder)
        self.assertEqual(len(report["warnings"]), 1)
        self.assertIn("max_tracks", report["warnings"][0])

    def test_rows_use_spec_columns(self):
        for suffix, columns in (("_frames.csv", fcw_logger.FRAME_COLUMNS),
                                ("_detections.csv", fcw_logger.DETECTION_COLUMNS),
                                ("_tracks.csv", fcw_logger.TRACK_COLUMNS)):
            lines = (self.folder / ("road_0001" + suffix)).read_text().splitlines()
            self.assertEqual(lines[0], ",".join(columns))
            self.assertTrue(all(line.count(",") == len(columns) - 1 for line in lines))


def tie_reversing_sorted(items, key=None, reverse=False):
    """A valid but unstable sort, like MicroPython's: equal keys come out reversed."""
    return builtins.sorted(list(items)[::-1], key=key, reverse=reverse)


class TieOrderTests(unittest.TestCase):
    def test_tied_scores_keep_input_order_with_unstable_sort(self):
        boxes = [(100, 100, 40, 30), (300, 100, 40, 30), (500, 100, 40, 30)]
        for order in ((0, 1, 2), (2, 0, 1)):
            manager = tracker.TrackManager()
            detections = [(2, 0.8125, boxes[i]) for i in order]
            with patch.object(tracker, "sorted", tie_reversing_sorted, create=True):
                tracks = manager.step(detections, 640, 400, None)
            self.assertEqual([track.last_detection_box for track in tracks],
                             [boxes[i] for i in order])


if __name__ == "__main__":
    unittest.main()
