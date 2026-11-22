"""M4 replay: run the M4 tracker and scale TTC on a trip's logged detections,
check them against the board and draw the TTC.

Usage:
    python "code/M7 Replay/m4_ttc_replay.py" <trip folder> [--clips 1 2] [--no-video]

Every logged detection and dt (from t_ms) goes through TrackManager and
TTCManager of code/M4 TTC/m4_ttc_256.py, all clips in order without a reset,
as on the board; --clips only selects the clips to write. Works for trips of
m4_ttc_256.py, m2_tracker_*.py and m1_recorder_*.py:

  m4 trip   every frame's tracks must match *_tracks.csv as in
            m2_tracker_replay.py, plus scale_status and ttc_ready equal and
            ell, lambda, sigma_lambda within TTC_TOLERANCE (the board
            computes in float32)
  m2 trip   the tracker part must match (M4 uses the M2 tracker unchanged);
            the TTC is computed on the desktop only
  m1 trip   nothing to compare

Exit status 1 = a mismatch. Writes to <trip>/render/:

  road_NNNN_ttc.mp4          confirmed tracks, "car #3 2.4s" when the TTC is
                             ready and below TTC_SHOW_SECONDS; gray "pred" =
                             no detection
  road_NNNN_ttc_tracks.csv   the replayed tracks in the board's *_tracks.csv
                             format (only for trips without board TTC)

The summary line counts frames where a confirmed, measured track with a
ready TTC has lambda - sigma_lambda > 1 / 3 s (the design's level-1 trigger
condition, k = 1).
"""

import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m0_recorder_replay as m0  # noqa: E402
import m1_recorder_replay as m1  # noqa: E402
import m2_tracker_replay as m2  # noqa: E402

M4_DIR = next(path for path in (HERE.parent).iterdir()
              if path.is_dir() and path.name.split()[0] == "M4")
TTC_TOLERANCE = 1e-3
WATCH_TTC_SECONDS = 3.0


def load_m4():
    spec = importlib.util.spec_from_file_location("m4_ttc_256", M4_DIR / "m4_ttc_256.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def has_ttc_columns(prefix):
    """True for a *_tracks.csv written by m4_ttc_256.py."""
    path = Path(prefix + "_tracks.csv")
    if not path.exists():
        return False
    with open(path) as tracks_file:
        return "lambda" in tracks_file.readline().strip().split(",")


def compare_ttc(board, ttc):
    """Differences between the board's TTC columns and the replayed filters
    (call only when the track ids match)."""
    problems = []
    for track_id in sorted(board):
        row, scale = board[track_id], ttc.filters.get(track_id)
        if int(row["scale_status"]) != ttc.status[track_id] or \
                (row["ell"] == "") != (scale is None):
            problems.append("#%d scale_status/filter: board %s %s, replay %d %s" % (
                track_id, row["scale_status"], "none" if row["ell"] == "" else "yes",
                ttc.status[track_id], "none" if scale is None else "yes"))
            continue
        if scale is None:
            continue
        if int(row["ttc_ready"]) != scale.ready():
            problems.append("#%d ttc_ready: board %s, replay %d" % (
                track_id, row["ttc_ready"], scale.ready()))
            continue
        error = max(abs(float(row[name]) - value) for name, value in (
            ("ell", scale.ell), ("lambda", scale.lam),
            ("sigma_lambda", scale.sigma_lambda())))
        if error > TTC_TOLERANCE:
            problems.append("#%d TTC filter differs by %.6f" % (track_id, error))
    return problems


def watched(m4, tracks, ttc):
    """Ids of confirmed tracks measured this frame with a ready, confident TTC
    below WATCH_TTC_SECONDS."""
    return [track.id for track in tracks
            if track.confirmed and ttc.status[track.id] == m4.SCALE_UPDATED
            and ttc.filters[track.id].ready()
            and ttc.filters[track.id].lam - ttc.filters[track.id].sigma_lambda()
            > 1.0 / WATCH_TTC_SECONDS]


def snapshot(m4, tracks, ttc, size):
    """(box, color, label) of each confirmed track, clipped like on the board."""
    shown = []
    for track in tracks:
        box = m4.clip_box(track.filter.box(), *size)
        if not track.confirmed or box is None:
            continue
        label = "%s #%d" % (m1.LABELS[track.class_id], track.id)
        if not track.matched:
            label += " pred"
        scale = ttc.filters.get(track.id)
        seconds = scale.ttc() if scale is not None and scale.ready() else None
        if seconds is not None and seconds < m4.TTC_SHOW_SECONDS:
            label += " %.1fs" % seconds
        shown.append((box, m1.COLORS[track.class_id] if track.matched else m2.GRAY, label))
    return shown


def main(argv=None):
    args = m0.parse_args(__doc__.splitlines()[0], argv)
    meta = m0.load_meta(args.trip)
    m4 = load_m4()
    manager, ttc = m4.TrackManager(), m4.TTCManager()
    size = m0.frame_size(meta)
    print("%s: %s, model %s" % (args.trip.name, meta.get("recorder"), meta.get("model")))
    for key, params in (("tracker", m4.tracker_params()), ("ttc", m4.ttc_params())):
        if key in meta and meta[key] != json.loads(json.dumps(params)):
            print("WARNING: the board's %s settings differ from m4_ttc_256.py" % key)

    last_t_ms = None
    compared = mismatched = ttc_compared = 0
    messages = []
    for prefix in m0.clip_prefixes(args.trip):
        name = Path(prefix).name
        frames = m0.read_rows(prefix + "_frames.csv")
        detections = m1.load_detections(prefix)
        board = m2.load_board_tracks(prefix)
        board_ttc = has_ttc_columns(prefix)
        drawn, ids, rows, watch_frames, watch_ids = {}, set(), [], 0, set()
        for row in frames:
            frame, t_ms = int(row["frame"]), int(row["t_ms"])
            dt = None if last_t_ms is None else (t_ms - last_t_ms) / 1000.0
            last_t_ms = t_ms
            tracks = manager.step(detections.get(frame, []), size[0], size[1], dt)
            ttc.step(tracks, dt, size[0], size[1])
            drawn[frame] = snapshot(m4, tracks, ttc, size)
            ids.update(track.id for track in tracks if track.confirmed)
            close = watched(m4, tracks, ttc)
            watch_frames += 1 if close else 0
            watch_ids.update(close)
            if not board_ttc:
                rows.append(m4.track_rows(frame, t_ms, tracks, ttc))
            if board is None:
                continue
            compared += 1
            problems = m2.compare(board.get(frame, {}), tracks)
            if not problems and board_ttc:
                ttc_compared += 1
                problems = compare_ttc(board.get(frame, {}), ttc)
            if problems:
                mismatched += 1
                messages.extend("%s frame %d: %s" % (name, frame, p) for p in problems)

        if args.clips and m0.clip_number(prefix) not in args.clips:
            continue
        _, text = m1.detection_summary(frames, detections)
        print("  %s, %s, confirmed track ids %d, TTC < %gs (lambda - sigma) %d frames %s"
              % (m0.summary(prefix, frames), text, len(ids), WATCH_TTC_SECONDS,
                 watch_frames, sorted(watch_ids)))
        out_dir = args.trip / "render"
        if not board_ttc:
            out_dir.mkdir(exist_ok=True)
            out = out_dir / (name + "_ttc_tracks.csv")
            out.write_text(",".join(m4.TRACK_COLUMNS) + "\n" + "".join(rows))
            print("    replayed tracks -> %s" % out)
        if args.no_video:
            continue

        def draw(image, frame):
            shown = drawn.get(frame, ())
            for box, color, label in shown:
                m1.draw_box(image, box, color, label)
            return "boxes %d  tracks %d" % (len(detections.get(frame, ())), len(shown))

        out = out_dir / (name + "_ttc.mp4")
        count = m0.render(prefix, out, frames, draw, size)
        print("    %d video frames -> %s" % (count, out))

    for message in messages[:m2.MAX_MESSAGES]:
        print("MISMATCH:", message)
    if mismatched:
        print("FAIL: %d of %d frames differ from the board" % (mismatched, compared))
        return 1
    if compared:
        print("PASS: %d frames match the board (%s)" % (
            compared, "tracks and TTC" if ttc_compared
            else "tracks only; the board logged no TTC"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
