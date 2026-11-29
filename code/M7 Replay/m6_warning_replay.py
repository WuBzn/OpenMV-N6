"""M6 replay: run the M6 tracker, TTC, CIPV and warning on a trip's logged
detections and IMU reads, check them against the board, list the warnings
and draw them.

Usage:
    python "code/M7 Replay/m6_warning_replay.py" <trip folder> [--clips 1 2] [--no-video] [--sweep]

The pipeline is code/M6 Warning/m6_warning_256.py, run as in
m5_cipv_replay.py (all clips in order without a reset), for trips of
m6_warning_256.py and of every earlier recorder that ran the model:

  m6 trip      everything m5_cipv_replay.py checks, plus warn_level equal and
               lambda_c within CIPV_TOLERANCE
  m5 trip      tracks, TTC and CIPV must match; the warning is desktop only
  m2, m4 trip  the tracker part must match
  m1 trip      nothing to compare

Each warning onset (the level rising to 1 or 2) is listed with the CIPV, its
filter TTC, the conservative TTC 1 / lambda_c, range, closing speed and a
reference TTC: the slope of ln(detection width) over
+-REFERENCE_SECONDS around the onset, a non-causal fit as in the 2026-11-22
review. In an approach test the reference TTC at an onset is the warning
time; on the road every onset is one to check in the video.

--sweep also runs WarningLogic with the SWEEP settings (k, level-1 TTC with
level 2 one second shorter, persistence) on the same CIPV and prints, per
setting, the number of level-1 onsets (any warning) and their reference
TTCs.

Exit status 1 = a mismatch. Writes <trip>/render/road_NNNN_warning.mp4: as
m5_cipv_replay.py, with the CIPV white, yellow or red for level 0, 1, 2 and a
red frame at level 2.
"""

import math
from pathlib import Path
import sys

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m0_recorder_replay as m0  # noqa: E402
import m1_recorder_replay as m1  # noqa: E402
import m2_tracker_replay as m2  # noqa: E402
import m4_ttc_replay as m4r  # noqa: E402
import m5_cipv_replay as m5r  # noqa: E402

M6_DIR = next(path for path in (HERE.parent).iterdir()
              if path.is_dir() and path.name.split()[0] == "M6")
REFERENCE_SECONDS = 0.35
LEVEL_COLORS = ((255, 255, 255), (0, 255, 255), (0, 0, 255))  # BGR: white, yellow, red.
LEVEL_NAMES = ("none", "caution", "WARNING")
SWEEP = [(k, ttc1, persist) for k in (0.5, 1.0) for ttc1 in (2.5, 3.0, 3.5)
         for persist in (0.0, 0.2, 0.3)]


def load_m6():
    return m5r.load_module(M6_DIR / "m6_warning_256.py", "m6_warning_256")


class WarningPipeline(m5r.Pipeline):
    """The M5 pipeline plus WarningLogic (and the sweep's variants)."""

    def __init__(self, module, sweep=()):
        super().__init__(module)
        self.warning = module.WarningLogic()
        self.variants = [module.WarningLogic(k=k, ttc_seconds=(ttc1, ttc1 - 1.0),
                                             persist_seconds=persist)
                         for k, ttc1, persist in sweep]

    def after_cipv(self, tracks, dt):
        self.warning.step(self.cipv, self.ttc, dt)
        for variant in self.variants:
            variant.step(self.cipv, self.ttc, dt)


class Widths:
    """Each track's detection widths over the trip, for the reference TTC."""

    def __init__(self, module, frame_width):
        self.m, self.frame_width = module, frame_width
        self.widths = {}  # track id -> [(seconds, ln w)]

    def add(self, t_ms, tracks):
        for track in tracks:
            width = self.m.scale_width(track, self.frame_width)
            if width is not None:
                self.widths.setdefault(track.id, []).append((t_ms / 1000.0, math.log(width)))

    def reference_ttc(self, track_id, t_ms):
        """1 / slope of ln w over +-REFERENCE_SECONDS, None when not closing
        or with fewer than 4 widths."""
        t = t_ms / 1000.0
        points = [(s, ell) for s, ell in self.widths.get(track_id, ())
                  if abs(s - t) <= REFERENCE_SECONDS]
        if len(points) < 4:
            return None
        mean_s = sum(s for s, _ in points) / len(points)
        mean_ell = sum(ell for _, ell in points) / len(points)
        slope = (sum((s - mean_s) * (ell - mean_ell) for s, ell in points)
                 / sum((s - mean_s) ** 2 for s, _ in points))
        return 1.0 / slope if slope > 0 else None


def compare_warning(row, warning):
    level, text, value = int(row["warn_level"]), row["lambda_c"], warning.lambda_c
    if level == warning.level and (text == "") == (value is None) and \
            (value is None or m5r.near(text, value, m5r.CIPV_TOLERANCE)):
        return []
    return ["warning (level, lambda_c): board %d %s, replay %d %s" % (
        level, text, warning.level, value)]


def _seconds(value):
    return "-" if value is None else "%.2f" % value


def ttc_of(lam):
    """1 / lam, None when not closing."""
    return None if lam is None or lam <= 0 else 1.0 / lam


def main(argv=None):
    parser_args = [arg for arg in (argv if argv is not None else sys.argv[1:])
                   if arg != "--sweep"]
    sweep = len(parser_args) != len(argv if argv is not None else sys.argv[1:])
    args = m0.parse_args(__doc__.splitlines()[0], parser_args)
    meta = m0.load_meta(args.trip)
    m6 = load_m6()
    pipeline = WarningPipeline(m6, SWEEP if sweep else ())
    size = m0.frame_size(meta)
    widths = Widths(m6, size[0])
    print("%s: %s, model %s" % (args.trip.name, meta.get("recorder"), meta.get("model")))
    m5r.check_settings(meta, m6, (("tracker", m6.tracker_params()), ("ttc", m6.ttc_params()),
                                  ("cipv", m6.cipv_params()),
                                  ("warning", m6.warning_params())))

    compared = mismatched = warn_compared = 0
    messages, onsets = [], []  # onsets: (clip, frame, t_ms, level, track id, class, ...)
    variant_onsets = [[] for _ in pipeline.variants]
    for prefix in m0.clip_prefixes(args.trip):
        name, clip = Path(prefix).name, m0.clip_number(prefix)
        frames = m0.read_rows(prefix + "_frames.csv")
        detections = m1.load_detections(prefix)
        imu = m5r.load_imu(prefix)
        board = m2.load_board_tracks(prefix)
        board_cipv = m5r.has_column(prefix, "_frames.csv", "cipv_id")
        board_warning = m5r.has_column(prefix, "_frames.csv", "warn_level")
        drawn, level_frames = {}, [0, 0, 0]
        for row in frames:
            frame, t_ms = int(row["frame"]), int(row["t_ms"])
            previous = pipeline.warning.level
            before = [variant.level for variant in pipeline.variants]
            tracks, _, ego = pipeline.step(
                t_ms, detections.get(frame, []), imu.get(frame, []), size)
            ttc, cipv, warning = pipeline.ttc, pipeline.cipv, pipeline.warning
            widths.add(t_ms, tracks)
            level_frames[warning.level] += 1
            cipv_track = next((t for t in tracks if t.id == cipv.id), None)
            if warning.level > previous:
                scale = ttc.filters.get(cipv.id)
                onsets.append((clip, frame, t_ms, warning.level, cipv.id,
                               m1.LABELS[cipv_track.class_id], scale.ttc(),
                               ttc_of(warning.lambda_c), cipv.range_m,
                               cipv.range_m * scale.lam))
            for variant, level, found in zip(pipeline.variants, before, variant_onsets):
                if variant.level >= 1 and level == 0:
                    found.append((t_ms, cipv.id))
            drawn[frame] = (m5r.snapshot(m6, tracks, ttc, cipv, size,
                                         LEVEL_COLORS[warning.level]),
                            m5r.corridor(m6, ego, size), warning.level,
                            "CIPV %s %s  level %d  TTC_c %s s" % (
                                "-" if cipv.id is None else "#%d" % cipv.id,
                                m5r.STATE_NAMES[cipv.state], warning.level,
                                _seconds(ttc_of(warning.lambda_c))))
            if board is None:
                continue
            compared += 1
            board_frame = board.get(frame, {})
            problems = m2.compare(board_frame, tracks)
            if not problems and board_cipv:
                problems = (m4r.compare_ttc(board_frame, ttc)
                            + m5r.compare_cipv(board_frame, row, cipv, ego))
            if not problems and board_warning:
                warn_compared += 1
                problems = compare_warning(row, warning)
            if problems:
                mismatched += 1
                messages.extend("%s frame %d: %s" % (name, frame, p) for p in problems)

        if args.clips and clip not in args.clips:
            continue
        print("  %s" % m0.summary(prefix, frames))
        print("    frames at level 0/1/2: %d/%d/%d" % tuple(level_frames))
        if args.no_video:
            continue
        if not Path(prefix + ".mjpeg").exists():
            print("    no %s.mjpeg (renamed?): no video" % name)
            continue

        def draw(image, frame):
            if frame not in drawn:
                return None
            shown, path, level, text = drawn[frame]
            m5r.draw_corridor(image, path)
            for box, color, label in shown:
                m1.draw_box(image, box, color, label)
            if level == 2:
                cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1),
                              LEVEL_COLORS[2], 6)
            return text

        out = args.trip / "render" / (name + "_warning.mp4")
        count = m0.render(prefix, out, frames, draw, size)
        print("    %d video frames -> %s" % (count, out))

    print("  warning onsets (clip frame level CIPV: filter TTC, conservative TTC, "
          "reference TTC, range, closing speed):")
    for clip, frame, t_ms, level, track_id, label, seconds, seconds_c, distance, speed \
            in onsets:
        if args.clips and clip not in args.clips:
            continue
        print("    c%d f%d  level %d  %s #%d  TTC %s s  TTC_c %s s  reference %s s  "
              "range %.1f m  %.0f km/h" % (
                  clip, frame, level, label, track_id, _seconds(seconds), _seconds(seconds_c),
                  _seconds(widths.reference_ttc(track_id, t_ms)), distance, speed * 3.6))
    level2 = [onset for onset in onsets if onset[3] == 2]
    print("  level-2 onsets %d, level-1 onsets %d" % (len(level2), len(onsets) - len(level2)))
    if sweep:
        print("  sweep: k, level-1 TTC, persistence -> level-1 onsets, reference TTCs")
        for (k, ttc1, persist), found in zip(SWEEP, variant_onsets):
            references = [widths.reference_ttc(track_id, t_ms) for t_ms, track_id in found]
            print("    k %.1f  T1 %.1f s  %.1f s -> %2d  %s" % (
                k, ttc1, persist, len(found),
                " ".join(_seconds(value) for value in references)))

    for message in messages[:m2.MAX_MESSAGES]:
        print("MISMATCH:", message)
    if mismatched:
        print("FAIL: %d of %d frames differ from the board" % (mismatched, compared))
        return 1
    if compared:
        print("PASS: %d frames match the board (%s)" % (
            compared, "tracks, TTC, CIPV and warning" if warn_compared
            else "the parts the board logged"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
