"""Render full N6 MJPEG recordings with the current deployed tracker.

Detection uses the local 256-pixel .pt model. This offline replay does not
reproduce N6 .bin inference, Soft-NMS, or measured hardware timing.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
REPLAY_PATH = ROOT / "analysis/1106_tracker_test/n6_replay/replay_n6_mjpeg.py"
SPEC = importlib.util.spec_from_file_location("n6_replay", REPLAY_PATH)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)
tracker = replay.tracker


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=ROOT / "videos/openmv_n6/1107")
    parser.add_argument("--model", type=Path,
                        default=ROOT / "training/model_02_256/my_model.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--conf", type=float,
                        default=min(tracker.UPDATE_SCORE_BY_CLASS))
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--only", nargs="*", help="Optional source stems")
    return parser.parse_args()


def render_frame(frame, tracks):
    height, width = frame.shape[:2]
    for track in tracks:
        if not track.confirmed:
            continue
        box = tracker.clip_box(track.filter.box(), width, height)
        if box is None:
            continue
        color = (tuple(reversed(tracker.COLORS[track.class_id]))
                 if track.matched else (128, 128, 128))
        label = "{} #{}".format(tracker.LABELS[track.class_id], track.id)
        if not track.matched:
            label += " PRED"
        replay.draw_box(frame, box, label, color, font_scale=0.5, min_text_y=20)
    return frame


def render_video(source, output, model, args):
    if output.exists():
        raise FileExistsError(output)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise OSError("Cannot open {}".format(source))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Invalid video metadata: {}".format(source))

    encoded = output.with_name(output.stem + ".encoding.mp4")
    converted = output.with_name(output.stem + ".h264.mp4")
    if encoded.exists() or converted.exists():
        capture.release()
        raise FileExistsError("Temporary output already exists for {}".format(output))
    writer = cv2.VideoWriter(str(encoded), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise OSError("Cannot write {}".format(encoded))

    manager = tracker.TrackManager()
    processed = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            detections = replay.detect(model, frame, args)
            tracks = manager.step(detections, width, height,
                                  None if processed == 0 else 1.0 / fps)
            writer.write(render_frame(frame, tracks))
            processed += 1
            if processed % 200 == 0:
                print("{}: {} frames".format(source.name, processed), flush=True)
    finally:
        capture.release()
        writer.release()
    if not processed:
        raise ValueError("No frames decoded from {}".format(source))

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel",
                    "error", "-i", str(encoded), "-c:v", "libx264", "-preset",
                    "fast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags",
                    "+faststart", str(converted)], check=True)
    check = cv2.VideoCapture(str(converted))
    verified = 0
    try:
        while check.read()[0]:
            verified += 1
    finally:
        check.release()
    if verified != processed:
        raise ValueError("{}: output has {} frames, expected {}".format(
            source.name, verified, processed))
    os.replace(converted, output)
    encoded.unlink()
    print("Saved {} ({} frames, {:.2f} s)".format(
        output.name, processed, processed / fps), flush=True)


def main():
    args = arguments()
    if args.conf > min(tracker.UPDATE_SCORE_BY_CLASS):
        raise ValueError("Confidence floor exceeds a tracker update threshold")
    sources = sorted(args.input_dir.glob("road_*.mjpeg"))
    if args.only:
        sources = [source for source in sources if source.stem in args.only]
    if not sources:
        raise ValueError("No source videos found")
    model = YOLO(str(args.model))
    labels = tuple(model.names[i] for i in range(len(tracker.LABELS)))
    if labels != tracker.LABELS:
        raise ValueError("Model labels differ from tracker labels")
    for source in sources:
        output = source.with_name(source.stem + "_tracker.mp4")
        if output.exists():
            print("Already exists: {}".format(output.name), flush=True)
            continue
        render_video(source, output, model, args)


if __name__ == "__main__":
    main()
