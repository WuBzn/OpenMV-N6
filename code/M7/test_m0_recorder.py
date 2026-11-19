"""Round-trip tests for the M0 recorder's per-frame logs.

A synthetic trip is written with the recorder's ClipLog and the deployed
TrackManager, then check_log_replay must reproduce it. This checks the log
format and the replay plumbing; board-versus-desktop float32 agreement needs
a real N6 log.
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
import check_log_replay  # noqa: E402  (also puts M0 and deploy on sys.path)

recorder = check_log_replay.m0_recorder
tracker = check_log_replay.tracker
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


def synthetic_imu(index):
    gyro = None if index % 2 else (0.1, -0.2, 0.3)
    return (1.5, -0.3, gyro, (10.0, 20.0, -1000.0))


def write_trip(folder, with_model=True, clip_lengths=CLIP_LENGTHS, with_detections=True):
    """Mirror m0_recorder.main(): meta, clips.csv and one ClipLog per clip."""
    meta = {"run_model": with_model, "frame_width": 640, "frame_height": 400}
    if with_model:
        meta["tracker"] = recorder.tracker_params(tracker)
    recorder.write_text("%s/meta.json" % folder, json.dumps(meta))
    recorder.write_text("%s/clips.csv" % folder, ",".join(recorder.CLIP_COLUMNS) + "\n")
    manager = tracker.TrackManager()
    t_ms, last_t_ms, index = 0, None, 0
    sampler = recorder.ImuSampler(lambda: synthetic_imu(index))
    for clip, length in enumerate(clip_lengths, 1):
        log = recorder.ClipLog("%s/road_%04d" % (folder, clip), with_model)
        try:
            for _ in range(length):
                t_ms += 1300 if index == GAP_INDEX else 95 + (index * 7) % 20
                imu_values = sampler.read(t_ms)
                sampler.poll(t_ms + 10)  # Too soon after the frame's read: skipped.
                if with_model:
                    sampler.poll(t_ms + 50)
                    detections = synthetic_detections(index)
                    if not with_detections:
                        detections = []
                    tracks = manager.step(detections, 640, 400,
                                          recorder.frame_dt(t_ms, last_t_ms))
                    max_score = max([0.21] + [score for _, score, _ in detections])
                    log.write(t_ms, imu_values, sampler.take(),
                              (1.0, 2.0, 3.0, 4.0, 5.0, 0.5), detections, tracks,
                              max_score)
                else:
                    log.write(t_ms, imu_values, sampler.take(),
                              (1.0, 2.0, None, None, None, 0.5))
                last_t_ms = t_ms
                index += 1
        finally:
            log.close()
            recorder.write_text("%s/clips.csv" % folder, log.summary_row(clip), "a")


def edit_lines(path, change):
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(change(lines)))


class TripTestCase(unittest.TestCase):
    with_model = True

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        write_trip(self.folder, self.with_model)

    def tearDown(self):
        self.temp.cleanup()


class ModelTripTests(TripTestCase):
    def test_replay_matches_log(self):
        report = check_log_replay.check_trip(self.folder)
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["replayed"], sum(CLIP_LENGTHS))
        self.assertGreater(report["track_rows"], sum(CLIP_LENGTHS))
        self.assertEqual(report["mismatched_frames"], 0, report["messages"])

    def test_tracks_continue_across_clips(self):
        _, _, first = check_log_replay.load_clip(str(self.folder / "road_0001"))
        _, _, second = check_log_replay.load_clip(str(self.folder / "road_0002"))
        last_ids = set(first[CLIP_LENGTHS[0] - 1])
        self.assertTrue(last_ids)
        self.assertEqual(set(second[0]), last_ids)

    def test_changed_track_is_reported(self):
        def shift_kf_x(lines):
            fields = lines[5].split(",")
            fields[6] = "%.3f" % (float(fields[6]) + 1.0)
            lines[5] = ",".join(fields)
            return lines

        edit_lines(self.folder / "road_0002_tracks.csv", shift_kf_x)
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
        self.assertEqual(report["replayed"], sum(CLIP_LENGTHS) - 3)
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

    def test_imu_log_has_frame_read_then_extra_reads(self):
        frames, _, _ = check_log_replay.load_clip(str(self.folder / "road_0001"))
        imu = check_log_replay.load_imu(str(self.folder / "road_0001"))
        self.assertEqual(len(imu), 2 * len(frames))
        for row in frames:
            first, extra = [r for r in imu if r["frame"] == row["frame"]]
            self.assertEqual(first, {name: row[name] for name in recorder.IMU_COLUMNS})
            self.assertEqual(int(extra["t_ms"]), int(row["t_ms"]) + 50)
        clip = check_log_replay.check_trip(self.folder)["clips"][0]
        self.assertEqual(clip["imu_reads"], 2 * CLIP_LENGTHS[0])
        self.assertGreater(clip["imu_hz"], clip["fps"])
        self.assertLessEqual(clip["imu_max_gap_ms"], 114 - 50)

    def test_rows_use_spec_columns(self):
        for suffix, columns in (("_frames.csv", recorder.FRAME_COLUMNS),
                                ("_imu.csv", recorder.IMU_COLUMNS),
                                ("_detections.csv", recorder.DETECTION_COLUMNS),
                                ("_tracks.csv", recorder.TRACK_COLUMNS)):
            lines = (self.folder / ("road_0001" + suffix)).read_text().splitlines()
            self.assertEqual(lines[0], ",".join(columns))
            self.assertTrue(all(line.count(",") == len(columns) - 1 for line in lines))

    def test_max_score_and_detections_are_summarized(self):
        frames, detections, _ = check_log_replay.load_clip(str(self.folder / "road_0001"))
        self.assertEqual(frames[0]["model_max_score"], "0.8125")
        report = check_log_replay.check_trip(self.folder)
        clip = report["clips"][0]
        self.assertEqual(clip["detections"],
                         sum(len(synthetic_detections(i)) for i in range(CLIP_LENGTHS[0])))
        self.assertEqual(clip["max_score"]["max"], 0.8125)
        self.assertEqual(report["detections"],
                         sum(len(synthetic_detections(i)) for i in range(sum(CLIP_LENGTHS))))
        self.assertFalse(report["no_detections"])

    def test_trip_before_max_score_column_still_loads(self):
        # fcw_trip_001-004 were recorded without model_max_score.
        def drop_last_column(lines):
            return [line.rstrip("\n").rsplit(",", 1)[0] + "\n" for line in lines]

        for clip in (1, 2):
            edit_lines(self.folder / ("road_%04d_frames.csv" % clip), drop_last_column)
        report = check_log_replay.check_trip(self.folder)
        self.assertEqual(report["replayed"], sum(CLIP_LENGTHS))
        self.assertEqual(report["mismatched_frames"], 0, report["messages"])
        self.assertIsNone(report["clips"][0]["max_score"])

    def test_clips_csv_counts_frames_and_fps(self):
        lines = (self.folder / "clips.csv").read_text().splitlines()
        self.assertEqual(lines[0], ",".join(recorder.CLIP_COLUMNS))
        rows = [line.split(",") for line in lines[1:]]
        self.assertEqual([int(row[1]) for row in rows], list(CLIP_LENGTHS))
        frames, _, _ = check_log_replay.load_clip(str(self.folder / "road_0001"))
        first, last = int(frames[0]["t_ms"]), int(frames[-1]["t_ms"])
        self.assertEqual(rows[0][:4], ["1", str(CLIP_LENGTHS[0]), str(first), str(last)])
        self.assertAlmostEqual(float(rows[0][4]),
                               (CLIP_LENGTHS[0] - 1) * 1000.0 / (last - first), places=2)


class NoDetectionTripTests(unittest.TestCase):
    """fcw_trip_004: the model ran 11,577 frames and never detected anything."""

    def run_trip(self, clip_lengths):
        with tempfile.TemporaryDirectory() as temp:
            write_trip(temp, clip_lengths=clip_lengths, with_detections=False)
            report = check_log_replay.check_trip(temp)
            with patch("builtins.print") as printed:
                check_log_replay.print_report(temp, report)
        lines = [" ".join(str(arg) for arg in call.args) for call in printed.call_args_list]
        return report, lines

    def test_long_run_without_detections_fails(self):
        report, lines = self.run_trip((200, 150))
        self.assertEqual(report["mismatched_frames"], 0)
        self.assertTrue(report["no_detections"])
        self.assertTrue(lines[-1].startswith("FAIL: the model ran on 350 frames"), lines[-1])
        self.assertFalse(any(line.startswith("PASS") for line in lines))
        self.assertEqual(report["clips"][0]["max_score"], {"median": 0.21, "max": 0.21})

    def test_short_run_without_detections_passes(self):
        report, lines = self.run_trip((20,))
        self.assertFalse(report["no_detections"])
        self.assertTrue(lines[-1].startswith("PASS"), lines[-1])


class VideoOnlyTripTests(TripTestCase):
    with_model = False

    def test_summary_without_model(self):
        self.assertFalse((self.folder / "road_0001_detections.csv").exists())
        report = check_log_replay.check_trip(self.folder)
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["frames"], sum(CLIP_LENGTHS))
        self.assertEqual(report["replayed"], 0)
        stages = report["clips"][0]["stage_ms"]
        self.assertEqual((stages["record"], stages["model"], stages["imu_poll"]),
                         (2.0, None, 0.5))
        self.assertEqual(report["clips"][0]["imu_reads"], CLIP_LENGTHS[0])


class ImuSamplerTests(unittest.TestCase):
    def test_poll_waits_min_interval_after_any_read(self):
        reads = iter(range(100))
        sampler = recorder.ImuSampler(lambda: next(reads), min_interval_ms=20)
        sampler.poll(0)       # First read of the trip: no previous read.
        sampler.poll(19)
        sampler.read(25)      # The frame's read always happens.
        sampler.poll(44)
        sampler.poll(45)
        self.assertEqual(sampler.take(), [(0, 0), (25, 1), (45, 2)])
        self.assertEqual(sampler.take(), [])
        sampler.poll(64)      # Still timed from the read at 45, across take().
        sampler.poll(65)
        self.assertEqual(sampler.take(), [(65, 3)])


class StageTimerTests(unittest.TestCase):
    def test_laps_charge_stages_and_repeat_imu_poll(self):
        ticks = iter((1000, 1010, 1025, 1027, 1070, 1071))
        timer = recorder.StageTimer(lambda: next(ticks), lambda a, b: a - b)
        timer.start()
        timer.lap(recorder.S_SNAPSHOT)
        timer.lap(recorder.S_RECORD)
        timer.lap(recorder.S_IMU_POLL)
        timer.lap(recorder.S_MODEL)
        timer.lap(recorder.S_IMU_POLL)
        self.assertEqual(timer.us, [10, 15, 43, None, None, 3])
        self.assertEqual(recorder.STAGES[recorder.S_IMU_POLL], "imu_poll")


class DrawTracksTests(unittest.TestCase):
    def test_boxes_are_integer_pixels(self):
        # OpenMV v5.0.1's draw_predictions raises TypeError on float boxes.
        class Image:
            def width(self):
                return 640

            def height(self):
                return 400

        manager = tracker.TrackManager()
        for t in range(3):
            tracks = manager.step([(2, 0.8125, (300 + 3 * t, 150, 41, 31))],
                                  640, 400, None if t == 0 else 0.1)
        drawn = []
        tracker.draw_tracks(Image(), tracks,
                            lambda image, boxes, labels, colors, format: drawn.extend(boxes))
        self.assertTrue(drawn)
        for box in drawn:
            self.assertTrue(all(type(value) is int for value in box), box)
            self.assertGreater(min(box[2:]), 0)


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
