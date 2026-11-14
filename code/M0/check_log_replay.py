"""Replay an M0 trip log on the desktop and compare it with the board.

Usage:
    python code/M0/check_log_replay.py <fcw_trip folder> [--tolerance 0.05]

Reads every road_NNNN_{frames,detections,tracks}.csv in clip order, feeds the
logged detections and dt (from t_ms) to the desktop TrackManager, and checks
that every frame's tracks match *_tracks.csv. Track id, class, confirmed and
matched must be equal, detection boxes and scores exact, and Kalman boxes
within --tolerance pixels (the board computes in float32). Only frames listed
in *_frames.csv are replayed, so rows after the last flush before a power cut
are ignored.

Also prints FPS and mean stage times per clip. Exit status 1 = mismatch.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy" / "openmv_n6"))
import fcw_logger  # noqa: E402

tracker = fcw_logger.tracker
DEFAULT_SIZE = (640, 400)
MAX_MESSAGES = 20
KF_COLUMNS = ("kf_x", "kf_y", "kf_w", "kf_h")
DET_COLUMNS = ("det_x", "det_y", "det_w", "det_h")


def read_rows(path, columns):
    """CSV rows as dicts; rows cut short (for example by a power loss) are dropped."""
    lines = Path(path).read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()  # The last write stopped before its newline.
    reader = csv.DictReader(lines)
    if tuple(reader.fieldnames or ()) != tuple(columns):
        raise ValueError("%s: unexpected columns %s" % (path, reader.fieldnames))
    return [row for row in reader
            if None not in row and all(row[name] is not None for name in columns)]


def parse_coord(text):
    # Integers stay integers, matching the board's NMS output exactly.
    return int(text) if text.lstrip("-").isdigit() else float(text)


def load_clip(prefix):
    frames = read_rows(prefix + "_frames.csv", fcw_logger.FRAME_COLUMNS)
    detections, tracks = {}, {}
    for row in read_rows(prefix + "_detections.csv", fcw_logger.DETECTION_COLUMNS):
        box = tuple(parse_coord(row[name]) for name in ("x", "y", "w", "h"))
        detections.setdefault(int(row["frame"]), []).append(
            (int(row["class_id"]), float(row["score"]), box))
    for row in read_rows(prefix + "_tracks.csv", fcw_logger.TRACK_COLUMNS):
        tracks.setdefault(int(row["frame"]), {})[int(row["track_id"])] = row
    return frames, detections, tracks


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
    current = fcw_logger.tracker_params()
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


def clip_summary(name, frames):
    times = [int(row["t_ms"]) for row in frames]
    span = times[-1] - times[0] if len(times) > 1 else 0
    stages = {stage: sum(float(row["stage_ms_" + stage]) for row in frames) / len(frames)
              for stage in fcw_logger.STAGES}
    return {
        "clip": name,
        "frames": len(frames),
        "fps": (len(frames) - 1) * 1000.0 / span if span else None,
        "stage_ms": stages,
        "gyro": any(row["gyro_x_dps"] for row in frames),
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

    report = {"meta": meta, "clips": [], "frames": 0, "track_rows": 0,
              "mismatched_frames": 0, "first_mismatch": None, "messages": [],
              "warnings": compare_params(meta) if meta else ["meta.json not found"]}
    manager = tracker.TrackManager()
    last_t_ms = None
    for prefix in prefixes:
        name = Path(prefix).name
        frames, detections, tracks = load_clip(prefix)
        if not frames:
            report["warnings"].append("%s: no complete frame rows" % name)
            continue
        report["clips"].append(clip_summary(name, frames))
        for row in frames:
            frame, t_ms = int(row["frame"]), int(row["t_ms"])
            dt = fcw_logger.frame_dt(t_ms, last_t_ms)
            last_t_ms = t_ms
            replayed = manager.step(detections.get(frame, []), width, height, dt)
            logged = tracks.get(frame, {})
            report["frames"] += 1
            report["track_rows"] += len(logged)
            problems = compare_tracks(logged, replayed, tolerance)
            if problems:
                report["mismatched_frames"] += 1
                if report["first_mismatch"] is None:
                    report["first_mismatch"] = (name, frame)
                for problem in problems:
                    if len(report["messages"]) < MAX_MESSAGES:
                        report["messages"].append("%s frame %d: %s" % (name, frame, problem))
    return report


def print_report(folder, report):
    meta = report["meta"]
    print("%s: %d clips, %d frames, model %s input %s, ROI %s" % (
        Path(folder).name, len(report["clips"]), report["frames"],
        meta.get("model"), meta.get("input_shape"), meta.get("model_roi")))
    for clip in report["clips"]:
        fps = "%.2f fps" % clip["fps"] if clip["fps"] else "fps n/a"
        stages = " ".join("%s %.1f" % (stage, clip["stage_ms"][stage])
                          for stage in fcw_logger.STAGES)
        print("  %s: %d frames, %s, stage ms: %s, gyro %s" % (
            clip["clip"], clip["frames"], fps, stages, "yes" if clip["gyro"] else "no"))
    for warning in report["warnings"]:
        print("WARNING:", warning)
    for message in report["messages"]:
        print("MISMATCH:", message)
    if report["mismatched_frames"]:
        print("FAIL: %d of %d frames differ; first at %s frame %d" % (
            report["mismatched_frames"], report["frames"], *report["first_mismatch"]))
    else:
        print("PASS: %d frames, %d track rows match the board" % (
            report["frames"], report["track_rows"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trip", help="fcw_trip_NNN folder copied from the microSD")
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="allowed Kalman box difference in pixels (default 0.05)")
    args = parser.parse_args()
    report = check_trip(args.trip, args.tolerance)
    print_report(args.trip, report)
    return 1 if report["mismatched_frames"] else 0


if __name__ == "__main__":
    sys.exit(main())
