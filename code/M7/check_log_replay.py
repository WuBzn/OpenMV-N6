"""Replay an M0 trip log on the desktop and compare it with the board.

Usage:
    python code/M7/check_log_replay.py <fcw_trip folder> [--tolerance 0.05]

Reads every road_NNNN_{frames,detections,tracks}.csv written by the M0
recorder in clip order, feeds the logged detections and dt (from t_ms) to the
desktop TrackManager, and checks that every frame's tracks match
*_tracks.csv. Track id, class, confirmed and matched must be equal, detection
boxes and scores exact, and Kalman boxes within --tolerance pixels (the board
computes in float32). Only frames listed in *_frames.csv are replayed, so rows
after the last flush before a power cut are ignored.

Also prints the frame count, FPS, mean stage times, and the IMU read rate and
longest gap between reads (*_imu.csv) per clip, plus the detection count
and model_max_score per clip. Trips recorded with RUN_MODEL = False, or by
m0_recorder_192.py / m0_recorder_256.py (detections, no *_tracks.csv), only get this summary.
Exit status 1 = mismatch, or the model ran for
NO_DETECTION_FRAMES or more frames without a single detection (an empty log
always "matches", so that is a FAIL, not a PASS).
"""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
# The M0 folder name may carry a description, such as "M0 Recording".
M0_DIR = next(path for path in sorted((ROOT / "code").iterdir())
              if path.is_dir() and path.name[:2] == "M0"
              and not path.name[2:3].isdigit())
sys.path.insert(0, str(ROOT / "deploy" / "openmv_n6"))
sys.path.insert(0, str(M0_DIR))
import m0_recorder  # noqa: E402
import yolo_tracker as tracker  # noqa: E402

DEFAULT_SIZE = (640, 400)
MAX_MESSAGES = 20
# Trips recorded before model_max_score was added (fcw_trip_001-004, 2026-11-18).
OLD_FRAME_COLUMNS = m0_recorder.FRAME_COLUMNS[:-1]
# A model that runs this many frames without one detection is not working.
NO_DETECTION_FRAMES = 300
KF_COLUMNS = ("kf_x", "kf_y", "kf_w", "kf_h")
DET_COLUMNS = ("det_x", "det_y", "det_w", "det_h")


def read_rows(path, columns, *older_columns):
    """CSV rows as dicts; rows cut short (for example by a power loss) are dropped.

    older_columns are earlier headers of the same file that are still accepted.
    """
    lines = Path(path).read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()  # The last write stopped before its newline.
    reader = csv.DictReader(lines)
    header = tuple(reader.fieldnames or ())
    if header not in [tuple(c) for c in (columns,) + older_columns]:
        raise ValueError("%s: unexpected columns %s" % (path, reader.fieldnames))
    columns = header
    return [row for row in reader
            if None not in row and all(row[name] is not None for name in columns)]


def parse_coord(text):
    # Integers stay integers, matching the board's NMS output exactly.
    return int(text) if text.lstrip("-").isdigit() else float(text)


def load_clip(prefix):
    """Frame rows, plus detections and tracks by frame.

    Detections and tracks are None without the model; tracks alone are None
    for a detection-only clip (m0_recorder_192.py, m0_recorder_256.py).
    """
    frames = read_rows(prefix + "_frames.csv", m0_recorder.FRAME_COLUMNS, OLD_FRAME_COLUMNS)
    if not Path(prefix + "_detections.csv").exists():
        return frames, None, None
    detections, tracks = {}, {}
    for row in read_rows(prefix + "_detections.csv", m0_recorder.DETECTION_COLUMNS):
        box = tuple(parse_coord(row[name]) for name in ("x", "y", "w", "h"))
        detections.setdefault(int(row["frame"]), []).append(
            (int(row["class_id"]), float(row["score"]), box))
    if not Path(prefix + "_tracks.csv").exists():
        return frames, detections, None
    for row in read_rows(prefix + "_tracks.csv", m0_recorder.TRACK_COLUMNS):
        tracks.setdefault(int(row["frame"]), {})[int(row["track_id"])] = row
    return frames, detections, tracks


def load_imu(prefix):
    """*_imu.csv rows, or None when the clip has no IMU log."""
    path = prefix + "_imu.csv"
    return read_rows(path, m0_recorder.IMU_COLUMNS) if Path(path).exists() else None


def compare_tracks(logged, replayed, tolerance):
    """Differences between the board's track rows and the replayed tracks."""
    replayed = {track.id: track for track in replayed}
    if set(logged) != set(replayed):
        return ["track ids: board %s, replay %s" % (sorted(logged), sorted(replayed))]
    problems = []
    for track_id in sorted(logged):
        row, track = logged[track_id], replayed[track_id]
        board = (int(row["class_id"]), row["confirmed"] == "1", row["matched"] == "1")
        replay = (track.class_id, bool(track.confirmed), bool(track.matched))
        if board != replay:
            problems.append("#%d (class, confirmed, matched): board %s, replay %s"
                            % (track_id, board, replay))
            continue
        error = max(abs(float(row[name]) - value)
                    for name, value in zip(KF_COLUMNS, track.filter.box()))
        if error > tolerance:
            problems.append("#%d Kalman box differs by %.3f px" % (track_id, error))
        if track.matched:
            board_det = tuple(parse_coord(row[name]) for name in DET_COLUMNS)
            if board_det != tuple(track.last_detection_box) or \
                    abs(float(row["det_score"]) - track.score) > 1e-6:
                problems.append("#%d detection: board %s %s, replay %s %.6f" % (
                    track_id, board_det, row["det_score"],
                    tuple(track.last_detection_box), track.score))
    return problems


def compare_params(meta):
    """Warnings for tracker settings that differ from the desktop module."""
    logged = meta.get("tracker")
    if logged is None:
        return ["meta.json has no tracker settings"]
    current = m0_recorder.tracker_params(tracker)
    warnings = []
    for name in sorted(set(logged) | set(current)):
        a, b = logged.get(name), current.get(name)
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            same = all(x == y if isinstance(x, str) else abs(x - y) < 1e-6
                       for x, y in zip(a, b))
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            same = abs(a - b) < 1e-6
        else:
            same = a == b
        if not same:
            warnings.append("tracker %s: board %s, desktop %s" % (name, a, b))
    return warnings


def rate_hz(times):
    span = times[-1] - times[0] if len(times) > 1 else 0
    return (len(times) - 1) * 1000.0 / span if span else None


def clip_summary(name, frames, imu=None, detections=None):
    stages = {}
    for stage in m0_recorder.STAGES:
        values = [float(row["stage_ms_" + stage]) for row in frames
                  if row["stage_ms_" + stage]]
        stages[stage] = sum(values) / len(values) if values else None
    imu_times = [int(row["t_ms"]) for row in imu or ()]
    scores = sorted(float(row["model_max_score"]) for row in frames
                    if row.get("model_max_score"))
    return {
        "clip": name,
        "frames": len(frames),
        "fps": rate_hz([int(row["t_ms"]) for row in frames]),
        "stage_ms": stages,
        "detections": None if detections is None else sum(
            len(detections.get(int(row["frame"]), ())) for row in frames),
        "max_score": {"median": scores[len(scores) // 2], "max": scores[-1]}
        if scores else None,
        "gyro": any(row["gyro_x_dps"] for row in frames),
        "imu_reads": len(imu_times),
        "imu_hz": rate_hz(imu_times),
        "imu_max_gap_ms": max((b - a for a, b in zip(imu_times, imu_times[1:])),
                              default=None),
    }


def check_trip(folder, tolerance=0.05):
    folder = Path(folder)
    prefixes = sorted(str(path)[:-len("_frames.csv")]
                      for path in folder.glob("road_*_frames.csv"))
    if not prefixes:
        raise FileNotFoundError("no road_*_frames.csv in %s" % folder)
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    width = meta.get("frame_width", DEFAULT_SIZE[0])
    height = meta.get("frame_height", DEFAULT_SIZE[1])

    report = {"meta": meta, "clips": [], "frames": 0, "replayed": 0,
              "detection_only_frames": 0,
              "track_rows": 0, "mismatched_frames": 0, "first_mismatch": None,
              "detections": 0, "no_detections": False,
              "messages": [], "warnings": []}
    if not meta:
        report["warnings"].append("meta.json not found")
    elif meta.get("run_model", True) and meta.get("run_tracker", True):
        report["warnings"].extend(compare_params(meta))
    manager = tracker.TrackManager()
    last_t_ms = None
    for prefix in prefixes:
        name = Path(prefix).name
        frames, detections, tracks = load_clip(prefix)
        if not frames:
            report["warnings"].append("%s: no complete frame rows" % name)
            continue
        imu = load_imu(prefix)
        if imu is None:
            report["warnings"].append("%s: no _imu.csv" % name)
        report["clips"].append(clip_summary(name, frames, imu, detections))
        report["frames"] += len(frames)
        if detections is None:  # Recorded with RUN_MODEL = False.
            continue
        report["detections"] += report["clips"][-1]["detections"]
        if tracks is None:  # Detection-only clip: nothing to replay.
            report["detection_only_frames"] += len(frames)
            continue
        for row in frames:
            frame, t_ms = int(row["frame"]), int(row["t_ms"])
            dt = m0_recorder.frame_dt(t_ms, last_t_ms)
            last_t_ms = t_ms
            replayed = manager.step(detections.get(frame, []), width, height, dt)
            logged = tracks.get(frame, {})
            report["replayed"] += 1
            report["track_rows"] += len(logged)
            problems = compare_tracks(logged, replayed, tolerance)
            if problems:
                report["mismatched_frames"] += 1
                if report["first_mismatch"] is None:
                    report["first_mismatch"] = (name, frame)
                for problem in problems:
                    if len(report["messages"]) < MAX_MESSAGES:
                        report["messages"].append("%s frame %d: %s" % (name, frame, problem))
    report["model_frames"] = report["replayed"] + report["detection_only_frames"]
    if report["model_frames"] >= NO_DETECTION_FRAMES and not report["detections"]:
        # Replaying nothing always matches, so this must not count as a PASS.
        report["no_detections"] = True
    return report


def print_report(folder, report):
    meta = report["meta"]
    model = ("model %s input %s, ROI %s" % (
        meta.get("model"), meta.get("input_shape"), meta.get("model_roi"))
        if meta.get("run_model", True) else "recorded without the model")
    print("%s: %d clips, %d frames, %s" % (
        Path(folder).name, len(report["clips"]), report["frames"], model))
    for clip in report["clips"]:
        fps = "%.2f fps" % clip["fps"] if clip["fps"] else "fps n/a"
        stages = " ".join("%s %.1f" % (stage, clip["stage_ms"][stage])
                          for stage in m0_recorder.STAGES
                          if clip["stage_ms"][stage] is not None)
        imu = ("imu %.1f Hz (max gap %d ms)" % (clip["imu_hz"], clip["imu_max_gap_ms"])
               if clip["imu_hz"] else "imu n/a")
        model = ""
        if clip["detections"] is not None:
            model = ", detections %d" % clip["detections"]
            if clip["max_score"]:
                model += ", max score median %.3f max %.3f" % (
                    clip["max_score"]["median"], clip["max_score"]["max"])
        print("  %s: %d frames, %s, stage ms: %s, gyro %s, %s%s" % (
            clip["clip"], clip["frames"], fps, stages,
            "yes" if clip["gyro"] else "no", imu, model))
    for warning in report["warnings"]:
        print("WARNING:", warning)
    for message in report["messages"]:
        print("MISMATCH:", message)
    if report["no_detections"]:
        print("FAIL: the model ran on %d frames but logged no detections. The replay has "
              "nothing to compare. Check model_max_score (nan = the model output NaN) and, "
              "for m0_recorder_256.py, model_check in meta.json." % report["model_frames"])
    elif report["mismatched_frames"]:
        print("FAIL: %d of %d frames differ; first at %s frame %d" % (
            report["mismatched_frames"], report["replayed"], *report["first_mismatch"]))
    elif report["replayed"]:
        print("PASS: %d frames, %d track rows match the board" % (
            report["replayed"], report["track_rows"]))
    elif report["detection_only_frames"]:
        print("Detections only (no tracker log): %d frames, %d detections. "
              "Draw them on the video with code/M7/render_trip_video.py." % (
                  report["detection_only_frames"], report["detections"]))
    else:
        print("No detection logs to replay; summary only.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trip", help="fcw_trip_NNN folder copied from the microSD")
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="allowed Kalman box difference in pixels (default 0.05)")
    args = parser.parse_args()
    report = check_trip(args.trip, args.tolerance)
    print_report(args.trip, report)
    return 1 if report["mismatched_frames"] or report["no_detections"] else 0


if __name__ == "__main__":
    sys.exit(main())
