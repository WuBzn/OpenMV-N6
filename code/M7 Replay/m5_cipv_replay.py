"""M5 replay: run the M5 tracker, TTC and CIPV choice on a trip's logged
detections and IMU reads, check them against the board and draw the CIPV.

Usage:
    python "code/M7 Replay/m5_cipv_replay.py" <trip folder> [--clips 1 2] [--no-video]

Every logged detection, dt (from t_ms) and IMU read goes through TrackManager,
TTCManager, CIPVSelector and EgoMotion of code/M5 CIPV/m5_cipv_256.py, all
clips in order without a reset, as on the board; --clips only selects the
clips to write. Works for trips of m5_cipv_256.py and of every earlier
recorder that ran the model (m4_ttc_256.py, m2_tracker_*.py, m1_recorder_*.py,
m0_recorder_* with the model):

  m5 trip      tracks as in m2_tracker_replay.py, TTC as in m4_ttc_replay.py,
               plus in_path and is_cipv equal, gap_m and range_m within
               CIPV_TOLERANCE, and per frame horizon_v, path_u, yaw_left_dps,
               cipv_id and cipv_state
  m2, m4 trip  the tracker part must match; TTC (a CIPV handover moves a
               filter) and CIPV are computed on the desktop only
  m1 trip      nothing to compare

Labels (optional): <trip>/cipv_labels.csv with columns
clip,first_frame,last_frame,cipv_ids,note. cipv_ids are the replay's track ids
that are the right CIPV in those frames (several after an ID break), separated
by spaces; empty = there should be no CIPV. The summary then gives the share
of labelled frames whose CIPV is right.

Exit status 1 = a mismatch. Writes to <trip>/render/:

  road_NNNN_cipv.mp4         the path (light green, fading with distance,
                             bent as at 30 km/h), the CIPV white with its ready TTC,
                             in-path tracks in class colors, others gray
  road_NNNN_cipv_tracks.csv  the replayed tracks in the board's *_tracks.csv
                             format (only for trips without board CIPV)

The summary line counts frames where a confirmed, measured track with a ready
TTC has lambda - sigma_lambda > 1 / 3 s (the M4 summary), and frames where the
CIPV does: the warnings M5 leaves for M6.
"""

import importlib.util
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m0_recorder_replay as m0  # noqa: E402
import m1_recorder_replay as m1  # noqa: E402
import m2_tracker_replay as m2  # noqa: E402
import m4_ttc_replay as m4r  # noqa: E402

M5_DIR = next(path for path in (HERE.parent).iterdir()
              if path.is_dir() and path.name.split()[0] == "M5")
CIPV_TOLERANCE = 2e-3  # gap_m in metres; range_m and horizon_v relative.
WATCH_TTC_SECONDS = 3.0
CORRIDOR_COLOR = (144, 238, 144)  # BGR light green
CORRIDOR_EDGE_COLOR = (0, 200, 0)
CORRIDOR_ALPHA = 0.35             # At the bottom row; 0 at the far end.
WARN_ZONE_COLOR = (70, 185, 70)   # BGR deeper green: the warning zone,
WARN_ZONE_ALPHA_GAIN = 1.5        # this much less transparent.
DRAW_SPEED_MPS = 8.0              # Drawing only: bend as if at 30 km/h.
CIPV_COLOR = (255, 255, 255)
STATE_NAMES = ("none", "measured", "held", "handover")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_m5():
    return load_module(M5_DIR / "m5_cipv_256.py", "m5_cipv_256")


def _floats(row, names):
    if not row[names[0]]:
        return None
    return tuple(float(row[name]) for name in names)


def load_imu(prefix):
    """{frame: [(t_ms, (pitch, roll, gyro, acc))]} from *_imu.csv, as the
    board's ImuSampler gave them to EgoMotion."""
    reads = {}
    path = prefix + "_imu.csv"
    if not Path(path).exists():
        return reads
    for row in m0.read_rows(path):
        values = (float(row["pitch_deg"]), float(row["roll_deg"]),
                  _floats(row, ("gyro_x_dps", "gyro_y_dps", "gyro_z_dps")),
                  _floats(row, ("acc_x_mg", "acc_y_mg", "acc_z_mg")))
        reads.setdefault(int(row["frame"]), []).append((int(row["t_ms"]), values))
    return reads


def has_column(prefix, suffix, column):
    path = Path(prefix + suffix)
    if not path.exists():
        return False
    with open(path) as log_file:
        return column in log_file.readline().strip().split(",")


def load_labels(trip):
    """{clip: [(first_frame, last_frame, ids or empty set)]}."""
    path = Path(trip) / "cipv_labels.csv"
    labels = {}
    if not path.exists():
        return labels
    for row in m0.read_rows(path):
        ids = {int(value) for value in row["cipv_ids"].split()}
        labels.setdefault(int(row["clip"]), []).append(
            (int(row["first_frame"]), int(row["last_frame"]), ids))
    return labels


def label_for(labels, frame):
    for first, last, ids in labels:
        if first <= frame <= last:
            return ids
    return None


class Pipeline:
    """One frame of the board's loop: tracker, TTC, CIPV, then EgoMotion with
    the frame's IMU reads (used by the next frame)."""

    def __init__(self, module):
        self.m = module
        self.manager, self.ttc = module.TrackManager(), module.TTCManager()
        self.ego, self.cipv = module.EgoMotion(), module.CIPVSelector()
        self.last_t_ms = None

    def step(self, t_ms, detections, imu_reads, size):
        """Returns (tracks, dt, ego); ego is EgoMotion.snapshot() (horizon,
        path_u, yaw_left) as the CIPV step used it."""
        dt = None if self.last_t_ms is None else (t_ms - self.last_t_ms) / 1000.0
        self.last_t_ms = t_ms
        tracks = self.manager.step(detections, size[0], size[1], dt)
        self.ttc.step(tracks, dt, size[0], size[1])
        ego = self.ego.snapshot()
        self.cipv.step(tracks, self.ttc, self.ego, dt, size[0], size[1])
        self.after_cipv(tracks, dt)
        self.ego.step(tracks, self.ttc, imu_reads, size[0], size[1])
        return tracks, dt, ego

    def after_cipv(self, tracks, dt):
        """Later stages (M6) run here, before EgoMotion."""


def near(logged, value, tolerance):
    return abs(float(logged) - value) <= tolerance * max(1.0, abs(value))


def compare_cipv(board, row, cipv, ego):
    """Differences between the board's CIPV columns (tracks and frame row)
    and the replay (call only when the track ids match)."""
    problems = []
    for track_id in sorted(board):
        logged = board[track_id]
        gap, distance = cipv.geometry[track_id]
        flags = (logged["in_path"] == "1", logged["is_cipv"] == "1")
        replay = (track_id in cipv.in_path, track_id == cipv.id)
        if flags != replay:
            problems.append("#%d (in_path, is_cipv): board %s, replay %s" % (
                track_id, flags, replay))
        elif not (near(logged["gap_m"], gap, CIPV_TOLERANCE)
                  and near(logged["range_m"], distance, CIPV_TOLERANCE)):
            problems.append("#%d gap/range: board %s %s, replay %.3f %.2f" % (
                track_id, logged["gap_m"], logged["range_m"], gap, distance))
    frame = (row["cipv_id"], int(row["cipv_state"]))
    replay = ("" if cipv.id is None else str(cipv.id), cipv.state)
    if frame != replay:
        problems.append("CIPV (id, state): board %s, replay %s" % (frame, replay))
    horizon, path_u, yaw_left = ego
    if not (near(row["horizon_v"], horizon, CIPV_TOLERANCE)
            and near(row["path_u"], path_u, CIPV_TOLERANCE)
            and abs(float(row["yaw_left_dps"]) - math.degrees(yaw_left)) <= 1e-3):
        problems.append("ego: board horizon %s path_u %s yaw %s, replay %.2f %.2f %.3f" % (
            row["horizon_v"], row["path_u"], row["yaw_left_dps"], horizon, path_u,
            math.degrees(yaw_left)))
    return problems


def watched(m5, tracks, ttc, track_ids=None):
    """Ids of confirmed tracks (or of track_ids) measured this frame with a
    ready TTC and lambda - sigma_lambda > 1 / WATCH_TTC_SECONDS."""
    result = []
    for track in tracks:
        if track_ids is None and not track.confirmed:
            continue
        if track_ids is not None and track.id not in track_ids:
            continue
        scale = ttc.filters.get(track.id)
        if ttc.status[track.id] == m5.SCALE_UPDATED and scale.ready() and \
                scale.lam - scale.sigma_lambda() > 1.0 / WATCH_TTC_SECONDS:
            result.append(track.id)
    return result


def cipv_label(m5, track, ttc, cipv):
    label = "CIPV %s #%d" % (m1.LABELS[track.class_id], track.id)
    scale = ttc.filters.get(track.id)
    seconds = scale.ttc() if scale is not None and scale.ready() else None
    if seconds is not None and seconds < m5.TTC_SHOW_SECONDS:
        label += " %.1fs" % seconds
    if cipv.state != m5.CIPV_MEASURED:
        label += " " + STATE_NAMES[cipv.state]
    return label


def snapshot(m5, tracks, ttc, cipv, size, cipv_color=CIPV_COLOR):
    """(box, color, label) per shown track, like the board's draw_tracks()."""
    shown = []
    for track in tracks:
        box = m5.clip_box(track.filter.box(), *size)
        if not (track.confirmed or track.id == cipv.id) or box is None:
            continue
        label = "%s #%d" % (m1.LABELS[track.class_id], track.id)
        if not track.matched:
            label += " pred"
        if track.id == cipv.id:
            shown.append((box, cipv_color, cipv_label(m5, track, ttc, cipv)))
        elif track.matched and track.id in cipv.in_path:
            shown.append((box, m5.COLORS[track.class_id][::-1], label))  # RGB -> BGR
        else:
            shown.append((box, m2.GRAY, label))
    return shown


def corridor(m5, ego, size):
    """(horizon, [(row, centre, half, warn_half)]): the path in each image
    row from the horizon down, path_limit() and warn_limit() at the row's
    ground range, in pixels. The bend is bend_bearing() at a look-ahead of
    range / DRAW_SPEED_MPS, so the drawn path curves; the CIPV step bends it
    per track by its TTC instead."""
    horizon, path_u, yaw_left = ego
    rows = []
    for v in range(max(int(horizon + m5.CIPV_MIN_GROUND_PX), 0), size[1]):
        metres_per_px = m5.CAMERA_HEIGHT_M / (v - horizon)
        range_m = m5.FOCAL_PX * metres_per_px
        centre = path_u - m5.FOCAL_PX * m5.bend_bearing(yaw_left, range_m / DRAW_SPEED_MPS)
        rows.append((v, centre, m5.path_limit(range_m) / metres_per_px,
                     m5.warn_limit(range_m) / metres_per_px))
    return horizon, rows


def draw_corridor(image, path):
    """Light green over the path and deeper green over its warning zone, more
    transparent with distance, with a stronger edge; ticks at the horizon on
    both frame edges."""
    horizon, rows = path
    if rows:
        height, width = image.shape[:2]
        alpha = np.zeros((height, width), np.float32)
        zone = np.zeros((height, width), bool)
        far, near_row = rows[0][0], rows[-1][0]

        def span(centre, half):
            return max(int(round(centre - half)), 0), min(int(round(centre + half)), width - 1)

        for v, centre, half, warn_half in rows:
            a = CORRIDOR_ALPHA * (v - far) / max(near_row - far, 1)
            x1, x2 = span(centre, half)
            if x2 > x1:
                alpha[v, x1:x2 + 1] = a
                alpha[v, x1] = alpha[v, x2] = min(1.0, 2.5 * a)
            x1, x2 = span(centre, warn_half)
            if x2 > x1:
                alpha[v, x1:x2 + 1] = WARN_ZONE_ALPHA_GAIN * a
                zone[v, x1:x2 + 1] = True
        color = np.where(zone[:, :, None], np.array(WARN_ZONE_COLOR, np.float32),
                         np.array(CORRIDOR_COLOR, np.float32))
        alpha = alpha[:, :, None]
        image[:] = (image * (1 - alpha) + color * alpha).astype(np.uint8)
    y = int(round(horizon))
    cv2.line(image, (0, y), (12, y), CORRIDOR_EDGE_COLOR, 2)
    cv2.line(image, (image.shape[1] - 12, y), (image.shape[1], y), CORRIDOR_EDGE_COLOR, 2)


class ClipStats:
    def __init__(self):
        self.frames = self.cipv_frames = self.handovers = self.switches = 0
        self.watch_any = self.watch_cipv = 0
        self.watch_any_ids, self.watch_cipv_ids, self.cipv_ids = set(), set(), set()
        self.labelled = self.right = 0
        self.last_id = None

    def add(self, m5, tracks, ttc, cipv, expected):
        self.frames += 1
        if cipv.id is not None:
            self.cipv_frames += 1
            self.cipv_ids.add(cipv.id)
            if self.last_id is not None and cipv.id != self.last_id:
                self.switches += 1
            self.last_id = cipv.id
        self.handovers += cipv.state == m5.CIPV_HANDOVER
        close = watched(m5, tracks, ttc)
        self.watch_any += bool(close)
        self.watch_any_ids.update(close)
        mine = watched(m5, tracks, ttc, {cipv.id}) if cipv.id is not None else []
        self.watch_cipv += bool(mine)
        self.watch_cipv_ids.update(mine)
        if expected is not None:
            self.labelled += 1
            self.right += (cipv.id in expected) if expected else cipv.id is None

    def text(self):
        text = ("CIPV in %d/%d frames, ids %d, switches %d, handovers %d; "
                "TTC < %gs (lambda - sigma): any track %d frames %s, CIPV %d frames %s"
                % (self.cipv_frames, self.frames, len(self.cipv_ids), self.switches,
                   self.handovers, WATCH_TTC_SECONDS, self.watch_any,
                   sorted(self.watch_any_ids), self.watch_cipv, sorted(self.watch_cipv_ids)))
        if self.labelled:
            text += "; labels: CIPV right in %d/%d frames (%.1f%%)" % (
                self.right, self.labelled, 100.0 * self.right / self.labelled)
        return text


def check_settings(meta, module, keys):
    for key, params in keys:
        if key in meta and meta[key] != json.loads(json.dumps(params)):
            print("WARNING: the board's %s settings differ from %s.py" % (key, module.RECORDER))


def main(argv=None):
    args = m0.parse_args(__doc__.splitlines()[0], argv)
    meta = m0.load_meta(args.trip)
    m5 = load_m5()
    pipeline = Pipeline(m5)
    size = m0.frame_size(meta)
    labels = load_labels(args.trip)
    print("%s: %s, model %s" % (args.trip.name, meta.get("recorder"), meta.get("model")))
    check_settings(meta, m5, (("tracker", m5.tracker_params()), ("ttc", m5.ttc_params()),
                              ("cipv", m5.cipv_params())))

    compared = mismatched = cipv_compared = 0
    messages, total = [], ClipStats()
    for prefix in m0.clip_prefixes(args.trip):
        name, clip = Path(prefix).name, m0.clip_number(prefix)
        frames = m0.read_rows(prefix + "_frames.csv")
        detections = m1.load_detections(prefix)
        imu = load_imu(prefix)
        board = m2.load_board_tracks(prefix)
        board_cipv = has_column(prefix, "_frames.csv", "cipv_id")
        stats, drawn, rows = ClipStats(), {}, []
        for row in frames:
            frame, t_ms = int(row["frame"]), int(row["t_ms"])
            tracks, _, ego = pipeline.step(
                t_ms, detections.get(frame, []), imu.get(frame, []), size)
            ttc, cipv = pipeline.ttc, pipeline.cipv
            expected = label_for(labels.get(clip, ()), frame)
            stats.add(m5, tracks, ttc, cipv, expected)
            total.add(m5, tracks, ttc, cipv, expected)
            drawn[frame] = (snapshot(m5, tracks, ttc, cipv, size), corridor(m5, ego, size),
                            "CIPV %s %s" % ("-" if cipv.id is None else "#%d" % cipv.id,
                                            STATE_NAMES[cipv.state]))
            if not board_cipv:
                rows.append(m5.track_rows(frame, t_ms, tracks, ttc, cipv))
            if board is None:
                continue
            compared += 1
            board_frame = board.get(frame, {})
            problems = m2.compare(board_frame, tracks)
            if not problems and board_cipv:
                cipv_compared += 1
                problems = (m4r.compare_ttc(board_frame, ttc)
                            + compare_cipv(board_frame, row, cipv, ego))
            if problems:
                mismatched += 1
                messages.extend("%s frame %d: %s" % (name, frame, p) for p in problems)

        if args.clips and clip not in args.clips:
            continue
        print("  %s" % m0.summary(prefix, frames))
        print("    %s" % stats.text())
        out_dir = args.trip / "render"
        if not board_cipv:
            out_dir.mkdir(exist_ok=True)
            out = out_dir / (name + "_cipv_tracks.csv")
            out.write_text(",".join(m5.TRACK_COLUMNS) + "\n" + "".join(rows))
            print("    replayed tracks -> %s" % out)
        if args.no_video:
            continue
        if not Path(prefix + ".mjpeg").exists():
            print("    no %s.mjpeg (renamed?): no video" % name)
            continue

        def draw(image, frame):
            if frame not in drawn:
                return None
            shown, path, text = drawn[frame]
            draw_corridor(image, path)
            for box, color, label in shown:
                m1.draw_box(image, box, color, label)
            return text

        out = out_dir / (name + "_cipv.mp4")
        count = m0.render(prefix, out, frames, draw, size)
        print("    %d video frames -> %s" % (count, out))

    print("  all clips: %s" % total.text())
    for message in messages[:m2.MAX_MESSAGES]:
        print("MISMATCH:", message)
    if mismatched:
        print("FAIL: %d of %d frames differ from the board" % (mismatched, compared))
        return 1
    if compared:
        print("PASS: %d frames match the board (%s)" % (
            compared, "tracks, TTC and CIPV" if cipv_compared
            else "tracks only; the board logged no CIPV"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
