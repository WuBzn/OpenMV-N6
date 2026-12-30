"""Render model comparison review segments: M6 on each arm's boxes.

    python -B videos/openmv_n6/yolo_compare_1129/render_compare.py [--only C1 ...]   (from the repo root)

Layout: the camera view of the v2_256 arm (model_02, the board's model until
2026-12-04) on the left and of each other desktop arm that detect_desktop.py
has run on the trip next to it (pt_640: the 640 model; m03_256: model_03, the
retrained N6 model; m04_256: model_04; with v2_256 alone the video is
<name>_256.mp4), each with its path, tracks, CIPV and the m6_review_1128 info
area below; on the right the CIPV distance and lambda_c = lambda - k sigma of
every arm (with the board's own boxes) over the last WINDOW_SECONDS, each
arm's warning level, and the ego motion. A segment that names its arms shows
only those, without the board's boxes. render_tracks.py renders the same
segments with the M2 tracks only.
"""
import argparse
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

sys.path.insert(0, "code/M7 Replay")
sys.path.insert(0, "videos/openmv_n6/m6_review_1128")
import m0_recorder_replay as m0  # noqa: E402
import m1_recorder_replay as m1  # noqa: E402
import m5_cipv_replay as r  # noqa: E402
import render_segments as rs  # noqa: E402

HERE = Path(__file__).resolve().parent
V = "videos/openmv_n6/"
# (name, trip, [(clip, first, last)][, arms])
SEGMENTS = [
    ("C1_1119-256_c6-7_scooters_alley_stop", V + "1119_m0_recorder_256",
     [(6, 0, 471), (7, 0, 491)]),
    ("C2_1121-192_c1-2_parked_car_scooter_pedestrians", V + "1121_m2_tracker_192",
     [(1, 0, 500), (2, 0, 447)]),
    # model_02 (v2_256) vs model_03 (m03_256) on the test trips, 2026-12-04.
    ("D1_1130_c8_mixer_truck_old_vs_new", V + "1130_m6_warning_256", [(8, 0, 442)]),
    ("D2_1121_c2-3_scooter_ahead_new_warns_earlier", V + "1121_m2_tracker_256",
     [(2, 250, 352), (3, 0, 80)]),
    ("D3_1121_c4_old_only_L1_scooter", V + "1121_m2_tracker_256", [(4, 200, 320)]),
    ("D4_1121_c8_crossing_car_new_L2_person_old_L1", V + "1121_m2_tracker_256", [(8, 0, 428)]),
    ("D5_1130_c5_scooter_L2_both", V + "1130_m6_warning_256", [(5, 240, 460)]),
    ("D6_1130_c6_stop_behind_scooter", V + "1130_m6_warning_256", [(6, 60, 260)]),
    ("D7_1130_c11_crossing_bus_new_L1", V + "1130_m6_warning_256", [(11, 90, 400)]),
    ("D8_1204_c19_night_scooter_ahead", V + "1204_m1_recorder_256", [(19, 90, 270)]),
    # model_02 vs model_04, ~2 min each, 2026-12-05.
    ("E1_1130_c5-6_scooter_L2_then_stop_m02_vs_m04", V + "1130_m6_warning_256",
     [(5, 0, 460), (6, 0, 450)], ("v2_256", "m04_256")),
    ("E2_1204_c18-19_night_pedestrians_scooter_ahead_m02_vs_m04", V + "1204_m1_recorder_256",
     [(18, 0, 531), (19, 0, 541)], ("v2_256", "m04_256")),
    # 1205 night val clips (not trained on; ~2x the traffic of 1204 c18-19), not adjacent.
    ("E3_1205_c23+c37_night_traffic_m02_vs_m04", V + "1205_m1_recorder_256",
     [(23, 0, 498), (37, 0, 463)], ("v2_256", "m04_256")),
]
DESKTOP = ("v2_256", "pt_640", "m03_256", "m04_256")
ARM_TITLE = {"v2_256": "model_02 256x160 int8  (old N6 model)",
             "pt_640": "640x640 FP32  (desktop only)",
             "m03_256": "model_03 256x160 int8  (N6 model 12-04)",
             "m04_256": "model_04 256x160 int8  (new N6 model)"}
ARM_LEGEND = {"v2_256": "model_02", "pt_640": "640 FP32", "m03_256": "model_03",
              "m04_256": "model_04"}
ARM_BGR = {"board": (165, 165, 165), "v2_256": (190, 110, 30), "pt_640": (160, 50, 170),
           "m03_256": (140, 140, 0), "m04_256": (50, 150, 40)}
NAMES = {"board": "board", "v2_256": "m02", "pt_640": "640", "m03_256": "m03",
         "m04_256": "m04"}
WINDOW_SECONDS = 10.0
GAP_SECONDS = 2.0  # A longer step between a segment's parts is a cut (parts not adjacent).

PANEL_W, PLOT_L, PLOT_R = rs.PANEL_W, rs.PLOT_L, rs.PLOT_R
RANGE_BOX, LAM_BOX = (30, 150), (180, 310)
LEVEL_TOP, LEVEL_H, LEVEL_STEP = 318, 9, 13
LEGEND_Y = 372
ACCEL_BOX, YAW_BOX = (404, 452), (464, 512)


LOAD_DETECTIONS = m1.load_detections  # collect() swaps the module's own for detections().


def detections(arm, trip, prefix):
    """The arm's boxes of a clip: none where detect_desktop.py --clips left it out."""
    path = HERE / arm / Path(trip).name / Path(prefix).name
    return LOAD_DETECTIONS(str(path)) if Path(str(path) + "_detections.csv").exists() else {}


def collect(arm, trip, wanted):
    """rs.collect() with the arm's boxes."""
    original = rs.m1.load_detections
    if arm != "board":
        rs.m1.load_detections = lambda prefix: detections(arm, trip, prefix)
    try:
        return rs.collect(trip, wanted)
    finally:
        rs.m1.load_detections = original


def close_gaps(segs):
    """Trip time -> video time where a segment's parts are not adjacent: each
    cut is played as one frame step, so the time axis, the info line and the
    fps follow the video."""
    seg = next(iter(segs.values()))
    steps = [b["t"] - a["t"] for a, b in zip(seg, seg[1:])]
    frame_dt, shift = float(np.median(steps)), 0.0
    for i, step in enumerate(steps, 1):
        if step > GAP_SECONDS:
            shift += step - frame_dt
        for arm_seg in segs.values():
            arm_seg[i]["t"] -= shift


def plots(segs, index, height, names):
    """The plot column for frame `index`; segs: {arm: [record]} in the order
    drawn, names: {arm: short name}."""
    arms = list(segs)
    canvas = rs.Canvas(PANEL_W, height)
    img = canvas.img
    now_t = segs["v2_256"][index]["t"]
    t0, span = now_t - WINDOW_SECONDS, WINDOW_SECONDS
    window = {arm: [rec for rec in seg[:index + 1] if rec["t"] >= t0]
              for arm, seg in segs.items()}

    def x_of(t):
        return int(round(PLOT_L + (t - t0) / span * (PLOT_R - PLOT_L)))

    for tick in range(-10, 1, 2):
        x = x_of(now_t + tick)
        for top, bottom in (RANGE_BOX, LAM_BOX, ACCEL_BOX, YAW_BOX):
            cv2.line(img, (x, top + 1), (x, bottom - 1), rs.FAINT, 1)
        canvas.text(x, YAW_BOX[1] + 18, "now" if tick == 0 else "%d" % tick, 12, rs.MUTED, "ms")
    canvas.text((PLOT_L + PLOT_R) // 2, YAW_BOX[1] + 38, "seconds before now", 12, rs.MUTED,
                "ms")

    def lines(box, key, y_of, thick=None):
        for arm in arms:
            seg = window[arm]
            for a, b in zip(seg, seg[1:]):
                if a[key] is not None and b[key] is not None and a["cipv"] == b["cipv"]:
                    width = 2 if thick and b[thick] and arm != "board" else 1
                    cv2.line(img, (x_of(a["t"]), y_of(a[key])), (x_of(b["t"]), y_of(b[key])),
                             ARM_BGR[arm], width, cv2.LINE_AA)
        cv2.rectangle(img, (PLOT_L, box[0]), (PLOT_R, box[1]), rs.AXIS, 1)

    # 1. CIPV distance per arm.
    y_of = rs.scaler(RANGE_BOX, 0.0, rs.RANGE_MAX_M)
    canvas.text(PANEL_W // 2, RANGE_BOX[0] - 9, "CIPV distance (m)", 15, rs.TEXT, "ms",
                "semibold")
    for metres in (10, 20):
        cv2.line(img, (PLOT_L + 1, y_of(metres)), (PLOT_R - 1, y_of(metres)), rs.GRID, 1)
    for metres in (0, 10, 20, 30):
        canvas.text(PLOT_L - 8, y_of(metres), "%d" % metres, 12, rs.MUTED, "rm")
    lines(RANGE_BOX, "range", y_of)
    for arm in arms:
        for rec in window[arm]:
            if rec["range"] is not None:
                cv2.circle(img, (x_of(rec["t"]), y_of(rec["range"])), 2, ARM_BGR[arm], -1,
                           cv2.LINE_AA)

    # 2. lambda_c per arm, thick inside the warning zone; the level strips.
    y_of = rs.scaler(LAM_BOX, rs.LAM_MIN, rs.LAM_MAX)
    canvas.text(PANEL_W // 2, LAM_BOX[0] - 9, "λ − %gσ = 1 / conservative TTC" % rs.WARN_K, 15,
                rs.TEXT, "ms", "semibold")
    for lam, color in ((0.0, rs.AXIS), (1.0, rs.GRID)):
        cv2.line(img, (PLOT_L + 1, y_of(lam)), (PLOT_R - 1, y_of(lam)), color, 1)
    canvas.text(PLOT_L - 8, y_of(0.0), "∞", 13, rs.MUTED, "rm")
    canvas.text(PLOT_L - 8, y_of(1.0), "1 s", 12, rs.MUTED, "rm")
    for seconds, color in zip(rs.WARN_TTC, (rs.L1_BGR, rs.L2_BGR)):
        cv2.line(img, (PLOT_L + 1, y_of(1 / seconds)), (PLOT_R - 1, y_of(1 / seconds)), color,
                 1, cv2.LINE_AA)
        canvas.text(PLOT_L - 8, y_of(1 / seconds), "%g s" % seconds, 12, color, "rm",
                    "semibold")
    lines(LAM_BOX, "lam_c", y_of, thick="inside")
    for i, arm in enumerate(arms):
        top = LEVEL_TOP + i * LEVEL_STEP
        seg = window[arm]
        for a, b in zip(seg, seg[1:]):
            cv2.rectangle(img, (x_of(a["t"]), top), (x_of(b["t"]), top + LEVEL_H),
                          rs.LEVEL_FILL[a["level"]], -1)
        canvas.text(PLOT_L - 8, top + LEVEL_H // 2, names[arm], 11, ARM_BGR[arm], "rm",
                    "semibold")
    x = PLOT_L
    for arm in arms:
        cv2.line(img, (x, LEGEND_Y), (x + 18, LEGEND_Y), ARM_BGR[arm], 2, cv2.LINE_AA)
        canvas.text(x + 23, LEGEND_Y, ARM_LEGEND[arm], 11, rs.MUTED, "lm")
        x += 112
    canvas.text(x, LEGEND_Y, "thick: in the warning zone", 11, rs.MUTED, "lm")

    # 3. Ego motion (the IMU, the same for every arm).
    seg = window["v2_256"]
    canvas.text(PANEL_W // 2, ACCEL_BOX[0] - 9, "ego motion (IMU, 1 s average)", 15, rs.TEXT,
                "ms", "semibold")
    y_of = rs.scaler(ACCEL_BOX, -rs.ACCEL_MAX, rs.ACCEL_MAX)
    rs.fill_strip(img, seg, "accel", x_of, y_of, rs.ACCEL_BGR, rs.BRAKE_BGR)
    cv2.line(img, (PLOT_L + 1, y_of(0.0)), (PLOT_R - 1, y_of(0.0)), rs.AXIS, 1)
    cv2.rectangle(img, (PLOT_L, ACCEL_BOX[0]), (PLOT_R, ACCEL_BOX[1]), rs.AXIS, 1)
    canvas.text(PLOT_L - 8, ACCEL_BOX[0] + 9, "accel", 12, rs.ACCEL_BGR, "rm", "semibold")
    canvas.text(PLOT_L - 8, ACCEL_BOX[1] - 9, "brake", 12, rs.BRAKE_BGR, "rm", "semibold")
    y_of = rs.scaler(YAW_BOX, -rs.YAW_MAX, rs.YAW_MAX)
    rs.fill_strip(img, seg, "yaw", x_of, y_of, rs.LEFT_BGR, rs.RIGHT_BGR)
    cv2.line(img, (PLOT_L + 1, y_of(0.0)), (PLOT_R - 1, y_of(0.0)), rs.AXIS, 1)
    cv2.rectangle(img, (PLOT_L, YAW_BOX[0]), (PLOT_R, YAW_BOX[1]), rs.AXIS, 1)
    canvas.text(PLOT_L - 8, YAW_BOX[0] + 9, "left", 12, rs.LEFT_BGR, "rm", "semibold")
    canvas.text(PLOT_L - 8, YAW_BOX[1] - 9, "right", 12, rs.RIGHT_BGR, "rm", "semibold")
    x = x_of(now_t)
    for top, bottom in (RANGE_BOX, LAM_BOX, ACCEL_BOX, YAW_BOX):
        cv2.line(img, (x, top), (x, bottom), rs.NOW_BGR, 1)
    return canvas.finish()


def camera(jpeg, rec, size):
    img = cv2.resize(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), size)
    r.draw_corridor(img, rec["path"])
    for box, color, label in rec["shown"]:
        m1.draw_box(img, box, color, label)
    if rec["level"] == 2:
        cv2.rectangle(img, (0, 0), (size[0] - 1, size[1] - 1), rs.LEVEL_BGR[2], 6)
    return img


def arms_of(trip, arms=None):
    """The desktop arms to show: the given ones, or all that have run on the trip."""
    return list(arms) if arms else [arm for arm in DESKTOP
                                    if (HERE / arm / Path(trip).name).exists()]


def render(name, trip, parts, arms=None):
    shown = arms_of(trip, arms)
    model = m0.load_meta(trip)["model"]
    ARM_LEGEND["board"] = "board " + ("192" if "192" in model else "256") + " log"
    records = {arm: collect(arm, trip, parts) for arm in ([] if arms else ["board"]) + shown}
    items = []
    for clip, first, last in parts:
        jpegs = m0.mjpeg_frames(rs.mjpeg_path(trip, clip))
        items += [(clip, f, jpegs[f]) for f in range(first, last + 1)
                  if (clip, f) in records["v2_256"] and f < len(jpegs)]
    segs = {arm: [records[arm][(clip, f)] for clip, f, _ in items] for arm in records}
    close_gaps(segs)
    seg = segs["v2_256"]
    fps = m0.rate_hz([int(rec["t"] * 1000) for rec in seg]) or 8.0
    width, height = seg[0]["size"]
    total_h = height + rs.INFO_H
    if shown == ["v2_256"]:
        name += "_256"
    out = HERE / (name + ".mp4")
    writer = imageio_ffmpeg.write_frames(
        str(out), (len(shown) * width + PANEL_W, total_h), fps=fps, codec="libx264",
        pix_fmt_out="yuv420p", quality=None, macro_block_size=1, ffmpeg_log_level="error",
        output_params=["-crf", "20", "-preset", "veryfast", "-movflags", "+faststart"])
    writer.send(None)
    # Still: the frame where the arms' levels differ most, then the highest level,
    # then the middle of the longest stretch where only some desktop arms have a CIPV.
    differs = [len({segs[arm][i]["cipv"] is None for arm in shown}) > 1
               for i in range(len(seg))]
    run = [0] * len(seg)
    for i in range(len(seg)):
        run[i] = run[i - 1] + 1 if differs[i] and i else int(differs[i])
    end = max(range(len(seg)), key=lambda i: run[i])
    middle = end - run[end] // 2
    key = max(range(len(seg)), key=lambda i: (
        max(rec[i]["level"] for rec in segs.values())
        - min(rec[i]["level"] for rec in segs.values()),
        max(segs[arm][i]["level"] for arm in shown), i == middle))
    still = None
    try:
        for i, (clip, f, jpeg) in enumerate(items):
            columns = []
            for arm in shown:
                rec = segs[arm][i]
                columns.append(np.vstack([
                    camera(jpeg, rec, (width, height)),
                    rs.info(rec, ARM_TITLE[arm], trip, seg[0]["t"], seg[-1]["t"], fps, width)]))
            frame = np.hstack(columns + [plots(segs, i, total_h, NAMES)])
            if len(shown) > 1:
                cv2.line(frame, (width, 0), (width, total_h - 1), rs.AXIS, 2)
            if i == key:
                still = frame
            writer.send(np.ascontiguousarray(frame[:, :, ::-1]).tobytes())
    finally:
        writer.close()
    # cv2.imwrite cannot open the non-ASCII repo path (桌面).
    (HERE / (name + ".jpg")).write_bytes(cv2.imencode(".jpg", still)[1].tobytes())
    return out, len(items), fps


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", default=None)
    args = parser.parse_args()
    for name, trip, parts, *arms in SEGMENTS:
        if args.only and not any(name.startswith(p) for p in args.only):
            continue
        out, count, fps = render(name, trip, parts, *arms)
        print("%s: %d frames at %.1f fps (%.0f s) -> %s" % (name, count, fps, count / fps, out))


if __name__ == "__main__":
    main()
