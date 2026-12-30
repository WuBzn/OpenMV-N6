"""Figure: four warnings on the road with the final detector (two day, two night).

    python -B report/scripts/make_examples.py [png of the bare frames, to set PLATES]

Replays the trip through code/M6 Warning/m6_warning_256.py in memory, draws the
riding path, the warning zone and the warned vehicle, blurs the license plates
(PLATES, set by hand) and writes report/figures/examples.jpg.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "M7 Replay"))
import m0_recorder_replay as m0  # noqa: E402
import m1_recorder_replay as m1  # noqa: E402
import m5_cipv_replay as m5r  # noqa: E402
import m6_warning_replay as m6r  # noqa: E402

V = ROOT / "videos" / "openmv_n6"
DETECTIONS = V / "yolo_compare_1129" / "m04_256"
# trip, clip, frame, caption, brightness gain
SHOTS = [("1121_m2_tracker_256", 3, 9, "(a) Day, motorcycle", 1.0),
         ("1121_m2_tracker_256", 7, 175, "(b) Day, car", 1.0),
         ("1204_m1_recorder_256", 5, 444, "(c) Night, motorcycle", 1.4),
         ("1204_m1_recorder_256", 15, 288, "(d) Night, car", 1.4)]
PLATES = {0: [(196, 286, 54, 40)], 1: [(332, 196, 44, 28), (600, 214, 40, 26)],
          2: [(255, 231, 50, 31)], 3: [(237, 214, 51, 31)]}  # (x, y, w, h) in camera pixels
COLORS = {0: (255, 255, 255), 1: (0, 200, 255), 2: (40, 40, 255)}  # BGR by level


def shot(trip, clip, frame):
    m6, trip = m6r.load_m6(), V / trip
    size, pipeline = m0.frame_size(m0.load_meta(trip)), m6r.WarningPipeline(m6)
    for prefix in m0.clip_prefixes(trip):
        boxes = m1.load_detections(str(DETECTIONS / trip.name / Path(prefix).name))
        imu = m5r.load_imu(prefix)
        for row in m0.read_rows(prefix + "_frames.csv"):
            f = int(row["frame"])
            tracks, _, ego = pipeline.step(int(row["t_ms"]), boxes.get(f, []), imu.get(f, []), size)
            if m0.clip_number(prefix) == clip and f == frame:
                image = cv2.imdecode(np.frombuffer(m0.mjpeg_frames(prefix + ".mjpeg")[f], np.uint8), 1)
                cipv = next(t for t in tracks if t.id == pipeline.cipv.id)
                return (image, m5r.corridor(m6, ego, size), m6.clip_box(cipv.filter.box(), *size),
                        pipeline.warning.level, pipeline.cipv.range_m, m6r.ttc_of(pipeline.warning.lambda_c))


raw = len(sys.argv) > 1
panels = []
for i, (trip, clip, frame, caption, gain) in enumerate(SHOTS):
    image, path, (x, y, w, h), level, range_m, ttc = shot(trip, clip, frame)
    image = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    for px, py, pw, ph in PLATES[i]:
        image[py:py + ph, px:px + pw] = cv2.GaussianBlur(image[py:py + ph, px:px + pw], (0, 0), 9)
    print(caption, (x, y, w, h), "level", level, "range %.1f" % range_m, "conservative TTC %.2f" % ttc)
    if not raw:
        m5r.draw_corridor(image, path)
        image = cv2.resize(image, (960, 600), interpolation=cv2.INTER_CUBIC)
        x, y, w, h = (int(v * 1.5) for v in (x, y, w, h))
        cv2.rectangle(image, (x, y), (x + w, y + h), COLORS[level], 4)
        text = "Level %d   %.1f m   TTC %.1f s" % (level, range_m, ttc)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(image, (0, 0), (tw + 24, th + 26), (0, 0, 0), -1)
        cv2.putText(image, text, (12, th + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLORS[level], 2, cv2.LINE_AA)
    panels.append(image)
gap = 10
height, width = panels[0].shape[:2]
sheet = np.full((2 * height + gap, 2 * width + gap, 3), 255, np.uint8)
for i, image in enumerate(panels):
    r, c = divmod(i, 2)
    sheet[r * (height + gap):r * (height + gap) + height, c * (width + gap):c * (width + gap) + width] = image
out = Path(sys.argv[1]) if raw else ROOT / "report" / "figures" / "examples.jpg"
# imencode + write_bytes: cv2.imwrite fails silently on a path with non-ASCII characters
out.write_bytes(cv2.imencode(out.suffix, sheet, [] if raw else [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
print(out)
