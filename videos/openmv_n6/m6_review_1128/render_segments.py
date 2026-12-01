"""Render M6 review segments.

    python -B render_segments.py <out_dir> [--long] [--only L1 02 ...]   (from the repo root)

Layout: the camera view with the path and the CIPV at the top left, the
current values below it, and on the right the CIPV's distance, its lambda =
1/TTC with the warning level, and the ego motion from the IMU over time.
Without --long the short SEGMENTS are rendered over their whole length (and
overview.jpg); --long renders LONG_SEGMENTS with the plots showing the last
WINDOW_SECONDS. --only renders the segments of either list whose names start
with the given prefixes.
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "code/M7 Replay")
import m0_recorder_replay as m0  # noqa: E402
import m1_recorder_replay as m1  # noqa: E402
import m5_cipv_replay as r  # noqa: E402
import m6_warning_replay as w  # noqa: E402

V = "videos/openmv_n6/"
G = V + "1121_m4_ttc_parkinglot_test/"
# (name, trip, clip, first, last, title[, key frame])
SEGMENTS = [
    ("01_1121c5_253_follow_red_suv", V + "1121_m2_tracker_256", 5, 330, 410,
     "TRUE: follow red SUV #253, it brakes"),
    ("02_1121c7_425_approach_suv", V + "1121_m2_tracker_256", 7, 140, 215,
     "TRUE: approach SUV #425"),
    ("03_1119c7_524_stop_behind_car", V + "1119_m0_recorder_256", 7, 180, 250,
     "TRUE: stop behind car #524"),
    ("04_1119c7_484_alley_suv", V + "1119_m0_recorder_256", 7, 20, 90,
     "TRUE: alley, slow SUV #484"),
    ("05_garage_car_approach_c2_80", G + "car_approach", 2, 235, 300,
     "GARAGE: approach parked car #80"),
    ("06_garage_scooter_30kmh_c4_210", G + "motorbike_approach", 4, 45, 105,
     "GARAGE: scooter at 30 km/h #210 (seen late)"),
    ("07_1119c3_handover_260_263", V + "1119_m0_recorder_256", 3, 365, 425,
     "HANDOVER: scooter at light #260 -> #263"),
    ("08_garage_turn_parked_car_c2_95", G + "motorbike_approach_motion", 2, 250, 300,
     "REMOVED: parked car swept in a turn #95", 280),
    ("09_1119c6_384_swerve_parked_car", V + "1119_m0_recorder_256", 6, 80, 182,
     "NO WARNING: swerve round parked car #384", 128),
    ("10_1121c6_302_narrow_street", V + "1121_m2_tracker_256", 6, 55, 115,
     "NARROW STREET: oncoming car #302"),
    ("11_1121c8_510_taxi_crossing", V + "1121_m2_tracker_256", 8, 100, 175,
     "FALSE: ego stopped, taxi #510 turns across"),
    ("12_1119c6_404_parked_scooter", V + "1119_m0_recorder_256", 6, 155, 210,
     "FALSE: scooter #404 parked at the right"),
]
# (name, trip, [(clip, first, last), ...], title): two whole clips, ~2 min.
LONG_SEGMENTS = [
    ("L1_1121c5-6_follow_pass_suv_narrow_street", V + "1121_m2_tracker_256",
     [(5, 0, 431), (6, 0, 419)], "1121 c5-6: follow + pass red SUV #253, narrow street"),
    ("L2_1121c7-8_approach_taxi_narrow_streets", V + "1121_m2_tracker_256",
     [(7, 0, 392), (8, 0, 428)], "1121 c7-8: SUV #425, taxi #510, narrow streets"),
    ("L3_1119c6-7_scooters_alley_stop", V + "1119_m0_recorder_256",
     [(6, 0, 471), (7, 0, 491)], "1119 c6-7: scooters, #384, alley #484, stop #524"),
    # The rest of the road footage, not reviewed yet (as long as the trips allow).
    ("L4_1119c1-5_light_260", V + "1119_m0_recorder_256",
     [(1, 0, 424), (2, 0, 480), (3, 0, 494), (4, 0, 484), (5, 0, 481)],
     "1119 c1-5: #106, #249, scooter at light #260"),
    ("L5_1119c8-9_540_560", V + "1119_m0_recorder_256",
     [(8, 0, 477), (9, 0, 46)], "1119 c8-9: #540, then #560"),
    ("L6_1121c1-4_93_92_215", V + "1121_m2_tracker_256",
     [(1, 0, 159), (2, 0, 352), (3, 0, 439), (4, 0, 425)], "1121 c1-4: #93 / #92, #215"),
    ("L7_1121-192_c1-9_whole_trip", V + "1121_m2_tracker_192",
     [(c, 0, 600) for c in range(1, 10)], "1121 192 model, whole trip"),
    ("L8_1119-192_c1-9", V + "1119_m0_recorder_192",
     [(c, 0, 600) for c in range(1, 10)], "1119 192 model, c1-9"),
    ("L9_1119-192_c10-18", V + "1119_m0_recorder_192",
     [(c, 0, 600) for c in range(10, 19)], "1119 192 model, c10-18"),
    # 2026-11-30 board run of m6_warning_256: the drive only (parked facing a
    # plant until c3 f230, the garage wall in c13 cut).
    ("B1_1130_board_m6_drive", V + "1130_m6_warning_256",
     [(3, 230, 487)] + [(c, 0, 600) for c in range(4, 13)],
     "1130 board run (M6 on the N6): the whole drive"),
    # The same drive with the horizon seeded from the first 20 car boxes
    # (2026-11-30); the B1 video was rendered before, as the board ran it.
    ("B2_1130_horizon_seed_drive", V + "1130_m6_warning_256",
     [(3, 230, 487)] + [(c, 0, 600) for c in range(4, 13)],
     "1130 drive, horizon from the first 20 car boxes"),
]
_M6 = w.load_m6()
WARN_K, WARN_TTC = _M6.WARN_K, _M6.WARN_TTC_SECONDS
WINDOW_SECONDS = 10.0

# Forward acceleration from the IMU: acc_z points backwards on these mounts
# (x up, acc_z < 0 while accelerating), plus the mount tilt's share of
# gravity, which differs per trip (-3 to 140 mg) and drifts with the sag.
ACCEL_AVG_SECONDS = 1.0    # Mean over this long before the frame.
ACCEL_BASE_SECONDS = 30.0  # Tilt: the median of acc_z over +- this.

# Layout (pixels). The camera frame is 640 x 400.
INFO_H = 170     # White area under the camera view.
PANEL_W = 520    # Plot column.
PLOT_L, PLOT_R = 56, PANEL_W - 16
RANGE_BOX, LAM_BOX, LEVEL_BOX = (30, 150), (190, 330), (334, 342)
LEGEND_Y = 358
ACCEL_BOX, YAW_BOX = (392, 446), (456, 510)
STRAIGHT_DPS, STEADY_MPS2 = 2.0, 0.3  # Info text: below these, no turn / speed change.
RANGE_MAX_M = 30.0
LAM_MIN, LAM_MAX = -0.5, 1.25   # 1/s
ACCEL_MAX = 3.0                 # m/s2
YAW_MAX = 30.0                  # deg/s

# Colors, BGR.
LEVEL_BGR = ((255, 255, 255), (0, 255, 255), (0, 0, 255))  # Boxes on the camera view.
TEXT, MUTED, FAINT = (35, 35, 35), (125, 125, 125), (238, 238, 238)
GRID, AXIS = (225, 225, 225), (170, 170, 170)
RANGE_BGR, RANGE_LINE, HELD_BGR = (190, 110, 30), (230, 205, 175), (175, 175, 175)
BAND_BGR, LAM_BGR, LAM_C_BGR = (245, 222, 195), (215, 150, 70), (90, 40, 20)
L1_BGR, L2_BGR = (0, 150, 240), (40, 40, 220)
LEVEL_FILL = ((236, 236, 236), (0, 195, 255), (40, 40, 220))
BADGE = (("NO WARNING", (236, 236, 236), MUTED), ("CAUTION  level 1", (0, 195, 255), TEXT),
         ("WARNING  level 2", (40, 40, 220), (255, 255, 255)))
ACCEL_BGR, BRAKE_BGR = (70, 160, 60), (60, 60, 210)
LEFT_BGR, RIGHT_BGR = (200, 120, 40), (40, 140, 230)
NOW_BGR = (0, 160, 0)

FONTS = {}


def font(size, weight="regular"):
    path = {"regular": "segoeui.ttf", "semibold": "seguisb.ttf", "bold": "segoeuib.ttf"}[weight]
    key = (size, weight)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype("C:/Windows/Fonts/" + path, size)
    return FONTS[key]


class Canvas:
    """A BGR image for cv2 shapes plus text drawn with PIL at the end."""

    def __init__(self, width, height):
        self.img = np.full((height, width, 3), 255, np.uint8)
        self.texts = []

    def text(self, x, y, text, size=13, color=TEXT, anchor="ls", weight="regular"):
        self.texts.append((x, y, text, size, color, anchor, weight))

    def finish(self):
        image = Image.fromarray(self.img[:, :, ::-1])
        draw = ImageDraw.Draw(image)
        for x, y, text, size, color, anchor, weight in self.texts:
            draw.text((x, y), text, fill=color[::-1], font=font(size, weight), anchor=anchor)
        return np.asarray(image)[:, :, ::-1].copy()


def ttc_text(lam):
    return "%.1f s" % (1 / lam) if lam is not None and lam > 0 else "∞"


def mjpeg_path(trip, clip):
    path = Path(trip) / ("road_%04d.mjpeg" % clip)
    return path if path.exists() else next(Path(trip).glob("road_%04d*.mjpeg" % clip))


def acc_z_series(trip):
    """(t s, acc_z mg) of every IMU read of the trip, in time order."""
    points = []
    for prefix in m0.clip_prefixes(trip):
        for samples in r.load_imu(prefix).values():
            points += [(t_ms / 1000.0, acc[2]) for t_ms, (_, _, _, acc) in samples
                       if acc is not None]
    points.sort()
    return np.array([p[0] for p in points]), np.array([p[1] for p in points])


def forward_accel(ts, acc_z, t):
    """m/s2 at t (+ speeding up, - braking): minus the mean acc_z over the
    last ACCEL_AVG_SECONDS less its median over +-ACCEL_BASE_SECONDS."""
    a, b = np.searchsorted(ts, [t - ACCEL_AVG_SECONDS, t], side="right")
    c, d = np.searchsorted(ts, [t - ACCEL_BASE_SECONDS, t + ACCEL_BASE_SECONDS])
    if b <= a:
        return None
    return -(acc_z[a:b].mean() - np.median(acc_z[c:d])) * 9.81e-3


def collect(trip, wanted):
    """{(clip, frame): record} for frames inside the wanted (clip, first, last)."""
    m6 = w.load_m6()
    p = w.WarningPipeline(m6)
    size = m0.frame_size(m0.load_meta(trip))
    ts, acc_z = acc_z_series(trip)
    last_clip = max(c for c, _, _ in wanted)
    records = {}
    for prefix in m0.clip_prefixes(trip):
        clip = m0.clip_number(prefix)
        if clip > last_clip:
            break
        dets, imu = m1.load_detections(prefix), r.load_imu(prefix)
        for row in m0.read_rows(prefix + "_frames.csv"):
            f, t_ms = int(row["frame"]), int(row["t_ms"])
            tracks, _, ego = p.step(t_ms, dets.get(f, []), imu.get(f, []), size)
            if not any(c == clip and a <= f <= b for c, a, b in wanted):
                continue
            cipv, ttc, warning = p.cipv, p.ttc, p.warning
            scale = None if cipv.id is None else ttc.filters.get(cipv.id)
            track = next((t for t in tracks if t.id == cipv.id), None)
            geometry = cipv.geometry.get(cipv.id)  # None: held, its track is gone.
            records[(clip, f)] = dict(
                t=t_ms / 1000.0, size=size, clip=clip, frame=f,
                shown=r.snapshot(m6, tracks, ttc, cipv, size, LEVEL_BGR[warning.level]),
                path=r.corridor(m6, ego, size),
                yaw=math.degrees(ego[2]), accel=forward_accel(ts, acc_z, t_ms / 1000.0),
                level=warning.level, cipv=cipv.id, state=r.STATE_NAMES[cipv.state],
                label=None if track is None else m1.LABELS[track.class_id],
                gap=None if geometry is None else geometry[0],
                range=None if geometry is None else geometry[1],
                lam=None if scale is None else scale.lam,
                sigma=None if scale is None else scale.sigma_lambda(),
                ready=scale is not None and scale.ready(),
                lam_c=warning.lambda_c,
                inside=cipv.id in cipv.inside, in_path=cipv.id in cipv.in_path)
    return records


def scaler(box, low, high):
    """value -> pixel row inside box = (top, bottom), clipped."""
    top, bottom = box

    def y_of(value):
        value = min(max(value, low), high)
        return int(round(bottom - (value - low) / (high - low) * (bottom - top)))
    return y_of


def fill_strip(img, seg, key, x_of, y_of, up_bgr, down_bgr):
    """Area between `key` and zero, colored by its sign."""
    zero = y_of(0.0)
    for a, b in zip(seg, seg[1:]):
        if a[key] is None or b[key] is None:
            continue
        x1, x2 = x_of(a["t"]), x_of(b["t"])
        cv2.fillPoly(img, [np.array([(x1, zero), (x1, y_of(a[key])), (x2, y_of(b[key])),
                                     (x2, zero)], np.int32)],
                     up_bgr if a[key] + b[key] >= 0 else down_bgr, cv2.LINE_AA)


def plots(seg, index, height, window):
    """The plot column: distance, lambda and level, ego motion; over the
    segment, or over the last `window` seconds with now at the right."""
    canvas = Canvas(PANEL_W, height)
    img = canvas.img
    start, now_t = seg[0]["t"], seg[index]["t"]
    if window is None:
        t0, span, origin = start, max(seg[-1]["t"] - start, 1e-3), start
    else:
        t0, span, origin = now_t - window, window, now_t
        seg = [rec for rec in seg[:index + 1] if rec["t"] >= t0]

    def x_of(t):
        return int(round(PLOT_L + (t - t0) / span * (PLOT_R - PLOT_L)))

    def frame(box):
        cv2.rectangle(img, (PLOT_L, box[0]), (PLOT_R, box[1]), AXIS, 1)

    # Time grid through all plots.
    step = 2.0 if span <= 12 else 5.0
    tick = math.ceil((t0 - origin) / step - 1e-9) * step
    while origin + tick <= t0 + span + 1e-6:
        x = x_of(origin + tick)
        for top, bottom in (RANGE_BOX, LAM_BOX, ACCEL_BOX, YAW_BOX):
            cv2.line(img, (x, top + 1), (x, bottom - 1), FAINT, 1)
        canvas.text(x, YAW_BOX[1] + 18, "now" if window and abs(tick) < 1e-6 else "%g" % tick,
                    12, MUTED, "ms")
        tick += step
    canvas.text((PLOT_L + PLOT_R) // 2, YAW_BOX[1] + 38,
                "seconds before now" if window else "seconds", 12, MUTED, "ms")

    # CIPV changes through the distance and lambda plots.
    last_label = -99
    for a, b in zip(seg, seg[1:]):
        if b["cipv"] != a["cipv"]:
            x = x_of(b["t"])
            for top, bottom in (RANGE_BOX, LAM_BOX):
                cv2.line(img, (x, top + 1), (x, bottom - 1), GRID, 1)
            if x - last_label >= 34:
                canvas.text(x + 3, RANGE_BOX[0] + 13,
                            "#%d" % b["cipv"] if b["cipv"] is not None else "none", 11, MUTED)
                last_label = x

    # 1. CIPV distance.
    y_of = scaler(RANGE_BOX, 0.0, RANGE_MAX_M)
    canvas.text(PANEL_W // 2, RANGE_BOX[0] - 9, "CIPV distance (m)", 15, TEXT, "ms", "semibold")
    for metres in (10, 20):
        cv2.line(img, (PLOT_L + 1, y_of(metres)), (PLOT_R - 1, y_of(metres)), GRID, 1)
    for metres in (0, 10, 20, 30):
        canvas.text(PLOT_L - 8, y_of(metres), "%d" % metres, 12, MUTED, "rm")
    for a, b in zip(seg, seg[1:]):
        if a["range"] is not None and b["range"] is not None and a["cipv"] == b["cipv"]:
            cv2.line(img, (x_of(a["t"]), y_of(a["range"])), (x_of(b["t"]), y_of(b["range"])),
                     RANGE_LINE, 1, cv2.LINE_AA)
    for rec in seg:
        if rec["range"] is not None:
            cv2.circle(img, (x_of(rec["t"]), y_of(rec["range"])), 2,
                       HELD_BGR if rec["state"] == "held" else RANGE_BGR, -1, cv2.LINE_AA)
    frame(RANGE_BOX)

    # 2. lambda: band lambda +- sigma, lambda, lambda - k sigma; level below.
    y_of = scaler(LAM_BOX, LAM_MIN, LAM_MAX)
    canvas.text(PANEL_W // 2, LAM_BOX[0] - 9, "λ = 1 / TTC   (axis marks: TTC)", 15, TEXT, "ms",
                "semibold")
    for a, b in zip(seg, seg[1:]):
        if a["lam"] is not None and b["lam"] is not None and a["cipv"] == b["cipv"]:
            xa, xb = x_of(a["t"]), x_of(b["t"])
            cv2.fillPoly(img, [np.array([
                (xa, y_of(a["lam"] + a["sigma"])), (xb, y_of(b["lam"] + b["sigma"])),
                (xb, y_of(b["lam"] - b["sigma"])), (xa, y_of(a["lam"] - a["sigma"]))],
                np.int32)], BAND_BGR, cv2.LINE_AA)
    for lam, color in ((0.0, AXIS), (1.0, GRID)):
        cv2.line(img, (PLOT_L + 1, y_of(lam)), (PLOT_R - 1, y_of(lam)), color, 1)
    canvas.text(PLOT_L - 8, y_of(0.0), "∞", 13, MUTED, "rm")
    canvas.text(PLOT_L - 8, y_of(1.0), "1 s", 12, MUTED, "rm")
    for seconds, color in zip(WARN_TTC, (L1_BGR, L2_BGR)):
        cv2.line(img, (PLOT_L + 1, y_of(1 / seconds)), (PLOT_R - 1, y_of(1 / seconds)), color, 1,
                 cv2.LINE_AA)
        canvas.text(PLOT_L - 8, y_of(1 / seconds), "%g s" % seconds, 12, color, "rm",
                    "semibold")
    for a, b in zip(seg, seg[1:]):
        if a["cipv"] != b["cipv"]:
            continue
        if a["lam"] is not None and b["lam"] is not None:
            cv2.line(img, (x_of(a["t"]), y_of(a["lam"])), (x_of(b["t"]), y_of(b["lam"])),
                     LAM_BGR, 1, cv2.LINE_AA)
        if a["lam_c"] is not None and b["lam_c"] is not None:
            cv2.line(img, (x_of(a["t"]), y_of(a["lam_c"])), (x_of(b["t"]), y_of(b["lam_c"])),
                     LAM_C_BGR, 2 if b["inside"] else 1, cv2.LINE_AA)
    frame(LAM_BOX)
    # Legend under the level strip.
    x, y = PLOT_L, LEGEND_Y
    cv2.rectangle(img, (x, y - 5), (x + 16, y + 5), BAND_BGR, -1)
    canvas.text(x + 21, y, "λ ± σ", 11, MUTED, "lm")
    x += 66
    cv2.line(img, (x, y), (x + 16, y), LAM_BGR, 1, cv2.LINE_AA)
    canvas.text(x + 21, y, "λ", 11, MUTED, "lm")
    x += 40
    cv2.line(img, (x, y), (x + 16, y), LAM_C_BGR, 2, cv2.LINE_AA)
    canvas.text(x + 21, y, "λ − %gσ  (warns above the 3 s / 2 s lines)" % WARN_K, 11, MUTED, "lm")
    for a, b in zip(seg, seg[1:]):
        cv2.rectangle(img, (x_of(a["t"]), LEVEL_BOX[0]), (x_of(b["t"]), LEVEL_BOX[1]),
                      LEVEL_FILL[a["level"]], -1)
    canvas.text(PLOT_L - 8, (LEVEL_BOX[0] + LEVEL_BOX[1]) // 2, "level", 11, MUTED, "rm")

    # 3. Ego motion.
    canvas.text(PANEL_W // 2, ACCEL_BOX[0] - 9, "ego motion (IMU, 1 s average)", 15, TEXT, "ms",
                "semibold")
    y_of = scaler(ACCEL_BOX, -ACCEL_MAX, ACCEL_MAX)
    fill_strip(img, seg, "accel", x_of, y_of, ACCEL_BGR, BRAKE_BGR)
    cv2.line(img, (PLOT_L + 1, y_of(0.0)), (PLOT_R - 1, y_of(0.0)), AXIS, 1)
    frame(ACCEL_BOX)
    canvas.text(PLOT_L - 8, ACCEL_BOX[0] + 9, "accel", 12, ACCEL_BGR, "rm", "semibold")
    canvas.text(PLOT_L - 8, ACCEL_BOX[1] - 9, "brake", 12, BRAKE_BGR, "rm", "semibold")
    canvas.text(PLOT_L + 6, ACCEL_BOX[0] + 4, "±%g m/s²" % ACCEL_MAX, 11, MUTED, "lt")
    y_of = scaler(YAW_BOX, -YAW_MAX, YAW_MAX)
    fill_strip(img, seg, "yaw", x_of, y_of, LEFT_BGR, RIGHT_BGR)
    cv2.line(img, (PLOT_L + 1, y_of(0.0)), (PLOT_R - 1, y_of(0.0)), AXIS, 1)
    frame(YAW_BOX)
    canvas.text(PLOT_L - 8, YAW_BOX[0] + 9, "left", 12, LEFT_BGR, "rm", "semibold")
    canvas.text(PLOT_L - 8, YAW_BOX[1] - 9, "right", 12, RIGHT_BGR, "rm", "semibold")
    canvas.text(PLOT_L + 6, YAW_BOX[0] + 4, "±%g °/s" % YAW_MAX, 11, MUTED, "lt")

    x = x_of(now_t)
    for top, bottom in (RANGE_BOX, LAM_BOX, ACCEL_BOX, YAW_BOX):
        cv2.line(img, (x, top), (x, bottom), NOW_BGR, 1)
    return canvas.finish()


def info(rec, title, trip, seg_start, seg_end, fps, width):
    """The white area under the camera view: what the frame is and what M5,
    M6 and the IMU say now."""
    canvas = Canvas(width, INFO_H)
    canvas.text(16, 28, title, 17, TEXT, "ls", "bold")
    canvas.text(16, 50, "%s   clip %d   frame %d   t %.1f / %.1f s   %.1f fps" % (
        Path(trip).name, rec["clip"], rec["frame"], rec["t"] - seg_start, seg_end - seg_start,
        fps), 13, MUTED)
    cv2.line(canvas.img, (16, 62), (width - 16, 62), GRID, 1)

    rows = []
    if rec["cipv"] is None:
        rows.append(("CIPV", "none", TEXT))
        rows.append(("distance", "-", MUTED))
    else:
        rows.append(("CIPV", "#%d %s   %s" % (rec["cipv"], rec["label"] or "", rec["state"]), TEXT))
        rows.append(("distance", "-" if rec["range"] is None else
                     "%.1f m   gap %+.2f m   %s" % (
                         rec["range"], rec["gap"],
                         "warning zone" if rec["inside"] else
                         "path edge (no warning)" if rec["in_path"] else "outside path"),
                     TEXT))
    if rec["lam"] is None:
        rows.append(("TTC", "-", MUTED))
    else:
        speed = max(rec["range"] * rec["lam"] * 3.6, 0.0) if rec["range"] is not None else 0.0
        rows.append(("TTC", "%s   conservative %s   closing %.0f km/h%s" % (
            ttc_text(rec["lam"]), "-" if rec["lam_c"] is None else ttc_text(rec["lam_c"]),
            speed, "" if rec["ready"] else "   (warm-up)"), TEXT))
    motion = []
    if rec["accel"] is not None:
        motion.append("steady speed" if abs(rec["accel"]) < STEADY_MPS2 else "%s %.1f m/s²" % (
            "accelerating" if rec["accel"] > 0 else "braking", abs(rec["accel"])))
    motion.append("going straight" if abs(rec["yaw"]) < STRAIGHT_DPS else "turning %s %.0f °/s" % (
        "left" if rec["yaw"] > 0 else "right", abs(rec["yaw"])))
    rows.append(("ego", "   ".join(motion), TEXT))
    for i, (key, value, color) in enumerate(rows):
        y = 86 + 22 * i
        canvas.text(16, y, key, 13, MUTED)
        canvas.text(88, y, value, 14, color)

    # Warning badge on the right.
    text, fill, ink = BADGE[rec["level"]]
    x1, y1, x2, y2 = width - 186, 74, width - 16, 124
    cv2.rectangle(canvas.img, (x1, y1), (x2, y2), fill, -1, cv2.LINE_AA)
    canvas.text((x1 + x2) // 2, (y1 + y2) // 2, text, 15, ink, "mm", "bold")
    canvas.text((x1 + x2) // 2, y2 + 18, "M6 warning", 12, MUTED, "ms")
    return canvas.finish()


def render(name, trip, parts, title, records, out_dir, key_frame=None, window=None):
    """parts: [(clip, first, last)] played one after the other; key_frame is a
    frame of the first part (default: the highest warning)."""
    items = []  # (clip, frame, jpeg)
    for clip, first, last in parts:
        jpegs = m0.mjpeg_frames(mjpeg_path(trip, clip))
        items += [(clip, f, jpegs[f]) for f in range(first, last + 1)
                  if (clip, f) in records and f < len(jpegs)]
    seg = [records[(clip, f)] for clip, f, _ in items]
    fps = m0.rate_hz([int(rec["t"] * 1000) for rec in seg]) or 8.0
    width, height = seg[0]["size"]
    total_h = height + INFO_H
    out = out_dir / (name + ".mp4")
    writer = imageio_ffmpeg.write_frames(
        str(out), (width + PANEL_W, total_h), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
        quality=None, macro_block_size=1, ffmpeg_log_level="error",
        output_params=["-crf", "20", "-preset", "veryfast", "-movflags", "+faststart"])
    writer.send(None)
    key = ([i for i, item in enumerate(items) if item[:2] == (parts[0][0], key_frame)][0]
           if key_frame is not None else
           max(range(len(seg)), key=lambda i: (seg[i]["level"], seg[i]["lam_c"] or -9)))
    still = None
    try:
        for i, (clip, f, jpeg) in enumerate(items):
            rec = seg[i]
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            img = cv2.resize(img, (width, height))
            r.draw_corridor(img, rec["path"])
            for box, color, label in rec["shown"]:
                m1.draw_box(img, box, color, label)
            if rec["level"] == 2:
                cv2.rectangle(img, (0, 0), (width - 1, height - 1), LEVEL_BGR[2], 6)
            left = np.vstack([img, info(rec, title, trip, seg[0]["t"], seg[-1]["t"], fps, width)])
            frame = np.hstack([left, plots(seg, i, total_h, window)])
            if i == key:
                still = frame
            writer.send(np.ascontiguousarray(frame[:, :, ::-1]).tobytes())
    finally:
        writer.close()
    cv2.imwrite(str(out_dir / (name + ".jpg")), still)
    return out, still, len(items), fps


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--long", action="store_true", help="render LONG_SEGMENTS")
    parser.add_argument("--only", nargs="+", default=None,
                        help="render the segments whose names start with these")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    short = [(name, trip, [(clip, first, last)], title, key[0] if key else None, None)
             for name, trip, clip, first, last, title, *key in SEGMENTS]
    long = [(name, trip, parts, title, None, WINDOW_SECONDS)
            for name, trip, parts, title in LONG_SEGMENTS]
    if args.only:
        segments = [seg for seg in short + long
                    if any(seg[0].startswith(prefix) for prefix in args.only)]
    else:
        segments = long if args.long else short
    stills = []
    for trip in dict.fromkeys(seg[1] for seg in segments):
        mine = [seg for seg in segments if seg[1] == trip]
        records = collect(trip, [part for seg in mine for part in seg[2]])
        for name, _, parts, title, key, window in mine:
            out, still, count, fps = render(name, trip, parts, title, records, args.out_dir,
                                            key, window)
            stills.append((name, still))
            print("%s: %d frames at %.1f fps (%.0f s) -> %s" % (name, count, fps, count / fps, out))
    if args.only or args.long:
        return
    stills.sort()
    tiles = [cv2.resize(s, (s.shape[1] // 2, s.shape[0] // 2)) for _, s in stills]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(args.out_dir / "overview.jpg"), sheet)


if __name__ == "__main__":
    main()
