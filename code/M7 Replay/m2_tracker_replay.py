"""M2 replay: run the M2 tracker on a trip's logged detections, check it
against the board and draw the tracks.

Usage:
    python "code/M7 Replay/m2_tracker_replay.py" <trip folder> [--clips 1 2] [--no-video]

Every logged detection and dt (from t_ms) goes through the tracker in
code/M2 Tracking: the file named by meta.json "recorder" for trips from
m2_tracker_*.py, otherwise m2_tracker_256.py (both files share the same
tracker), so trips from m1_recorder_*.py can be tracked on the desktop too.
All clips are replayed in order without a reset in between, as on the board;
--clips only selects the videos to write.

For an m2_tracker_*.py trip every frame's tracks must match *_tracks.csv:
id, class, confirmed and matched equal, detection exact, Kalman box within
TOLERANCE_PX (the board computes in float32). Exit status 1 = a mismatch.

Writes <trip>/render/road_NNNN_tracks.mp4 with the confirmed tracks
("car #3"); gray with "pred" = no detection in that frame.
"""

import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m0_recorder_replay as m0  # noqa: E402
import m1_recorder_replay as m1  # noqa: E402

M2_DIR = next(path for path in (HERE.parent).iterdir()
              if path.is_dir() and path.name.split()[0] == "M2")
TOLERANCE_PX = 0.05
GRAY = (128, 128, 128)
MAX_MESSAGES = 20


def load_tracker(recorder):
    name = recorder if recorder.startswith("m2_tracker_") else "m2_tracker_256"
    spec = importlib.util.spec_from_file_location(name, M2_DIR / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_board_tracks(prefix):
    """{frame: {track_id: row}} from road_NNNN_tracks.csv, or None without it."""
    path = prefix + "_tracks.csv"
    if not Path(path).exists():
        return None
    tracks = {}
    for row in m0.read_rows(path):
        tracks.setdefault(int(row["frame"]), {})[int(row["track_id"])] = row
    return tracks


def compare(board, tracks):
    """Differences between the board's track rows and the replayed tracks."""
    replayed = {track.id: track for track in tracks}
    if set(board) != set(replayed):
        return ["track ids: board %s, replay %s" % (sorted(board), sorted(replayed))]
    problems = []
    for track_id in sorted(board):
        row, track = board[track_id], replayed[track_id]
        logged = (int(row["class_id"]), row["confirmed"] == "1", row["matched"] == "1")
        replay = (track.class_id, track.confirmed, track.matched)
        if logged != replay:
            problems.append("#%d (class, confirmed, matched): board %s, replay %s"
                            % (track_id, logged, replay))
            continue
        error = max(abs(float(row[name]) - value) for name, value in
                    zip(("kf_x", "kf_y", "kf_w", "kf_h"), track.filter.box()))
        if error > TOLERANCE_PX:
            problems.append("#%d Kalman box differs by %.3f px" % (track_id, error))
        if track.matched:
            det = tuple(m1.parse_coord(row[name])
                        for name in ("det_x", "det_y", "det_w", "det_h"))
            if det != tuple(track.last_detection_box) or \
                    abs(float(row["det_score"]) - track.score) > 1e-6:
                problems.append("#%d detection: board %s %s, replay %s %.6f" % (
                    track_id, det, row["det_score"],
                    tuple(track.last_detection_box), track.score))
    return problems


def snapshot(tracker, tracks, size):
    """What to draw for a frame: (box, color, label) of each confirmed track,
    clipped to the frame like the board's draw_tracks()."""
    shown = []
    for track in tracks:
        box = tracker.clip_box(track.filter.box(), *size)
        if not track.confirmed or box is None:
            continue
        label = "%s #%d" % (m1.LABELS[track.class_id], track.id)
        color = m1.COLORS[track.class_id] if track.matched else GRAY
        shown.append((box, color, label if track.matched else label + " pred"))
    return shown


def main(argv=None):
    args = m0.parse_args(__doc__.splitlines()[0], argv)
    meta = m0.load_meta(args.trip)
    tracker = load_tracker(meta.get("recorder", ""))
    manager = tracker.TrackManager()
    size = (meta.get("frame_width", 640), meta.get("frame_height", 400))
    print("%s: %s, model %s, tracker %s" % (
        args.trip.name, meta.get("recorder"), meta.get("model"), tracker.__name__))
    if "tracker" in meta and \
            meta["tracker"] != json.loads(json.dumps(tracker.tracker_params())):
        print("WARNING: the board's tracker settings differ from %s.py" % tracker.__name__)

    last_t_ms = None
    compared = mismatched = 0
    messages = []
    for prefix in m0.clip_prefixes(args.trip):
        name = Path(prefix).name
        frames = m0.read_rows(prefix + "_frames.csv")
        detections = m1.load_detections(prefix)
        board = load_board_tracks(prefix)
        drawn, ids = {}, set()
        for row in frames:
            frame, t_ms = int(row["frame"]), int(row["t_ms"])
            dt = None if last_t_ms is None else (t_ms - last_t_ms) / 1000.0
            last_t_ms = t_ms
            tracks = manager.step(detections.get(frame, []), size[0], size[1], dt)
            drawn[frame] = snapshot(tracker, tracks, size)
            ids.update(track.id for track in tracks if track.confirmed)
            if board is None:
                continue
            compared += 1
            problems = compare(board.get(frame, {}), tracks)
            if problems:
                mismatched += 1
                messages.extend("%s frame %d: %s" % (name, frame, p) for p in problems)

        selected = not args.clips or m0.clip_number(prefix) in args.clips
        if not selected:
            continue
        _, text = m1.detection_summary(frames, detections)
        print("  %s, %s, confirmed track ids %d" % (m0.summary(prefix, frames), text, len(ids)))
        if args.no_video:
            continue

        def draw(image, frame):
            shown = drawn.get(frame, ())
            for box, color, label in shown:
                m1.draw_box(image, box, color, label)
            return "boxes %d  tracks %d" % (len(detections.get(frame, ())), len(shown))

        out = args.trip / "render" / (name + "_tracks.mp4")
        count = m0.render(prefix, out, frames, draw)
        print("    %d video frames -> %s" % (count, out))

    for message in messages[:MAX_MESSAGES]:
        print("MISMATCH:", message)
    if mismatched:
        print("FAIL: %d of %d frames differ from the board" % (mismatched, compared))
        return 1
    if compared:
        print("PASS: %d frames match the board" % compared)
    return 0


if __name__ == "__main__":
    sys.exit(main())
