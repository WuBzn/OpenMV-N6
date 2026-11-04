"""Replay one detector stream through greedy and Hungarian track association.

This is a desktop comparison using the local .pt model, not an OpenMV N6 run.
The greedy assignment follows the previous TrackManager candidate ordering.
"""

import argparse
import json
import math
from pathlib import Path

import cv2

import compare_kf_video as replay


ROOT = Path(__file__).resolve().parents[1]
tracker = replay.tracker


def greedy_assignment(costs):
    """Select valid pairs in descending quality, as the previous tracker did."""
    track_count = len(costs)
    if not track_count:
        return []
    detection_count = len(costs[0]) - track_count
    assignment = [detection_count + ti for ti in range(track_count)]
    candidates = []
    for ti, row in enumerate(costs):
        for di in range(detection_count):
            if row[di] != tracker.ASSIGNMENT_INVALID_COST:
                candidates.append((1.25 - row[di], ti, di))
    candidates.sort(reverse=True)
    used_detections = set()
    for _, ti, di in candidates:
        if assignment[ti] >= detection_count and di not in used_detections:
            assignment[ti] = di
            used_detections.add(di)
    return assignment


def draw_tracks(frame, tracks, panel_width, title, frame_number, time_s):
    source_height, source_width = frame.shape[:2]
    panel_height = round(source_height * panel_width / source_width)
    panel = cv2.resize(frame, (panel_width, panel_height))
    scale_x, scale_y = panel_width / source_width, panel_height / source_height
    for track in tracks:
        if not track.confirmed:
            continue
        box = tracker.clip_box(track.filter.box(), source_width, source_height)
        if box is None:
            continue
        color = (tuple(reversed(tracker.COLORS[track.class_id]))
                 if track.matched else (128, 128, 128))
        suffix = "" if track.matched else " PRED"
        label = "{} #{}{}".format(tracker.LABELS[track.class_id], track.id, suffix)
        replay.draw_box(panel, box, label, color, scale_x, scale_y)
    cv2.rectangle(panel, (0, 0), (panel_width, 43), (18, 18, 18), -1)
    cv2.putText(panel, "{}  t={:.1f}s".format(title, time_s), (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return panel


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path,
                        default=ROOT / "training" / "model_02_256" / "my_model.pt")
    parser.add_argument("--start", type=float, default=8.0)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--panel-width", type=int, default=960)
    return parser.parse_args()


def main():
    args = arguments()
    if args.start < 0 or args.seconds <= 0 or args.panel_width < 320:
        raise ValueError("Invalid start, seconds, or panel width")
    output = args.output.resolve()
    summary_path = output.with_name(output.stem + "_summary.json")
    if output.exists() or summary_path.exists():
        raise FileExistsError("Comparison output already exists")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise OSError("Cannot open video: {}".format(args.video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Source video has no valid FPS")
    start_frame = round(args.start * fps)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    model = replay.YOLO(str(args.model))
    labels = tuple(model.names[i] for i in range(len(tracker.LABELS)))
    if labels != tracker.LABELS:
        capture.release()
        raise ValueError("Model class order differs from tracker: {}".format(labels))

    greedy = tracker.TrackManager()
    hungarian = tracker.TrackManager()
    hungarian_assignment = tracker.hungarian_assignment
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    frames = 0
    counts = {"raw_detections": 0, "greedy_track_frames": 0,
              "hungarian_track_frames": 0, "greedy_predicted_only": 0,
              "hungarian_predicted_only": 0}
    first_240 = {key: 0 for key in counts}
    try:
        while frames < round(args.seconds * fps):
            ok, frame = capture.read()
            if not ok:
                break
            frame_number = start_frame + frames
            time_s = frame_number / fps
            detections = replay.detect(model, frame, args)
            height, width = frame.shape[:2]
            dt = None if frames == 0 else 1.0 / fps
            try:
                tracker.hungarian_assignment = greedy_assignment
                greedy_tracks = greedy.step(detections, width, height, dt)
            finally:
                tracker.hungarian_assignment = hungarian_assignment
            hungarian_tracks = hungarian.step(detections, width, height, dt)

            left = draw_tracks(frame, greedy_tracks, args.panel_width,
                               "GREEDY + KALMAN", frame_number, time_s)
            right = draw_tracks(frame, hungarian_tracks, args.panel_width,
                                "HUNGARIAN + KALMAN", frame_number, time_s)
            if writer is None:
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (left.shape[1] + right.shape[1], left.shape[0]))
                if not writer.isOpened():
                    raise OSError("Cannot create output video: {}".format(output))
            writer.write(cv2.hconcat((left, right)))

            values = {
                "raw_detections": len(detections),
                "greedy_track_frames": len(greedy_tracks),
                "hungarian_track_frames": len(hungarian_tracks),
                "greedy_predicted_only": sum(t.confirmed and not t.matched
                                             for t in greedy_tracks),
                "hungarian_predicted_only": sum(t.confirmed and not t.matched
                                                for t in hungarian_tracks),
            }
            for key, value in values.items():
                counts[key] += value
                if frames < 240:
                    first_240[key] += value
            frames += 1
            if frames % 150 == 0:
                print("Processed {} frames: {}".format(frames, output.name), flush=True)
    finally:
        tracker.hungarian_assignment = hungarian_assignment
        capture.release()
        if writer is not None:
            writer.release()
    if not frames:
        raise ValueError("No video frames were processed")
    summary = {
        "source_video": str(args.video.resolve()), "model": str(args.model.resolve()),
        "output_video": str(output), "start_s": args.start,
        "requested_seconds": args.seconds, "actual_seconds": frames / fps,
        "fps": fps, "processed_frames": frames, "imgsz": args.imgsz,
        "preprocessing": "square letterbox (rect=False)",
        "confidence": args.conf, "nms_iou": args.iou,
        "note": "Desktop .pt inference; both trackers receive identical detections. Not an N6 hardware run.",
        "counts": counts, "first_240_frames": first_240,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
