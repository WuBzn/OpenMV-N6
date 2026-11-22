"""M1 replay: draw the board's detections from m1_recorder_192.py / m1_recorder_256.py.

Usage:
    python "code/M7 Replay/m1_recorder_replay.py" <trip folder> [--clips 1 2] [--no-video]

Prints the M0 summary plus the detection count and model_max_score per clip,
and writes <trip>/render/road_NNNN_boxes.mp4 with every logged box (camera
pixels, after Soft-NMS) exactly as the board logged it. Exit status 1 when the
model ran NO_DETECTION_FRAMES or more frames without a single box (the model
is not working on the board).
"""

from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m0_recorder_replay as m0  # noqa: E402

LABELS = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
# BGR versions of the board's overlay colors, in LABELS order.
COLORS = ((0, 0, 255), (0, 128, 255), (255, 255, 0),
          (255, 0, 255), (0, 255, 0), (0, 255, 255))
NO_DETECTION_FRAMES = 300


def parse_coord(text):
    # NMS boxes are integer pixels; keeping them integers keeps them exact.
    return int(text) if text.lstrip("-").isdigit() else float(text)


def load_detections(prefix):
    """{frame: [(class_id, score, (x, y, w, h))]} from road_NNNN_detections.csv."""
    detections = {}
    for row in m0.read_rows(prefix + "_detections.csv"):
        box = tuple(parse_coord(row[name]) for name in ("x", "y", "w", "h"))
        detections.setdefault(int(row["frame"]), []).append(
            (int(row["class_id"]), float(row["score"]), box))
    return detections


def draw_box(image, box, color, text):
    x, y, w, h = box
    x1, y1 = int(round(x)), int(round(y))
    cv2.rectangle(image, (x1, y1), (int(round(x + w)), int(round(y + h))), color, 2)
    m0.put_label(image, text, x1, y1 - 2, color)


def detection_summary(frames, detections):
    count = sum(len(detections.get(int(row["frame"]), ())) for row in frames)
    scores = sorted(float(row["model_max_score"]) for row in frames
                    if row.get("model_max_score"))  # Older logs lack it.
    text = "detections %d" % count
    if scores:
        text += ", max score median %.3f max %.3f" % (scores[len(scores) // 2], scores[-1])
    return count, text


def main(argv=None):
    args = m0.parse_args(__doc__.splitlines()[0], argv)
    meta = m0.load_meta(args.trip)
    print("%s: %s, model %s" % (args.trip.name, meta.get("recorder"), meta.get("model")))
    model_frames = total = 0
    for prefix in m0.clip_prefixes(args.trip):
        if args.clips and m0.clip_number(prefix) not in args.clips:
            continue
        frames = m0.read_rows(prefix + "_frames.csv")
        detections = load_detections(prefix)
        count, text = detection_summary(frames, detections)
        model_frames, total = model_frames + len(frames), total + count
        print("  %s, %s" % (m0.summary(prefix, frames), text))
        if args.no_video:
            continue

        def draw(image, frame):
            boxes = detections.get(frame, ())
            for class_id, score, box in boxes:
                draw_box(image, box, COLORS[class_id],
                         "%s %.2f" % (LABELS[class_id], score))
            return "boxes %d" % len(boxes)

        out = args.trip / "render" / (Path(prefix).name + "_boxes.mp4")
        frames_written = m0.render(prefix, out, frames, draw, m0.frame_size(meta))
        print("    %d video frames -> %s" % (frames_written, out))
    if model_frames >= NO_DETECTION_FRAMES and not total:
        print("FAIL: the model ran on %d frames but logged no detections." % model_frames)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
