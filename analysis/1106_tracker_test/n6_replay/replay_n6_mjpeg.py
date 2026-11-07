"""Replay the deployed tracker on a frame interval from an N6 MJPEG recording.

Detection uses the local 256-pixel .pt model. This is an offline approximation,
not inference with the N6 .bin, its Soft-NMS, or hardware timing.
"""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[3]
DEPLOY_SCRIPT = ROOT / "deploy/openmv_n6/my_model_02_n6.py"
SPEC = importlib.util.spec_from_file_location("n6_tracker", DEPLOY_SCRIPT)
tracker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tracker)
SHORT_LABELS = ("Bi", "Bu", "Ca", "Mo", "Pe", "Tr")


def detect(model, frame, args):
    result = model.predict(frame, imgsz=args.imgsz, rect=False, conf=args.conf,
                           iou=args.iou, device=args.device, verbose=False)[0]
    detections = []
    for item in result.boxes:
        class_id = int(item.cls[0])
        score = float(item.conf[0])
        x1, y1, x2, y2 = (float(value) for value in item.xyxy[0])
        detections.append((class_id, score, (x1, y1, x2 - x1, y2 - y1)))
    return detections


def draw_box(panel, box, label, color, font_scale=0.55, min_text_y=48):
    x, y, w, h = box
    panel_h, panel_w = panel.shape[:2]
    x1, y1 = max(0, round(x)), max(0, round(y))
    x2, y2 = min(panel_w - 1, round(x + w)), min(panel_h - 1, round(y + h))
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2)
    text_y = max(min_text_y, y1 - 6)
    cv2.putText(panel, label, (x1 + 2, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(panel, label, (x1 + 2, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, 1, cv2.LINE_AA)


def make_panel(frame, detections, tracks, frame_number, time_s,
               review_conf=None, right_title=None):
    height, width = frame.shape[:2]
    left, right = frame.copy(), frame.copy()
    for class_id, score, box in detections:
        if class_id < len(tracker.LABELS):
            color = tuple(reversed(tracker.COLORS[class_id]))
            class_name = (SHORT_LABELS[class_id] if review_conf is not None
                          else tracker.LABELS[class_id])
            draw_box(left, box, "{} {:.2f}".format(class_name, score), color,
                     0.45 if review_conf is not None else 0.55,
                     68 if review_conf is not None else 48)
    for track in tracks:
        if not track.confirmed:
            continue
        box = tracker.clip_box(track.filter.box(), width, height)
        if box is None:
            continue
        color = (tuple(reversed(tracker.COLORS[track.class_id]))
                 if track.matched else (128, 128, 128))
        suffix = "" if track.matched else " PRED"
        class_name = (SHORT_LABELS[track.class_id] if review_conf is not None
                      else tracker.LABELS[track.class_id])
        label = "{} #{}{}".format(class_name, track.id, suffix)
        if review_conf is not None and track.matched:
            label += " {:.2f}".format(track.score)
        draw_box(right, box, label, color,
                 0.45 if review_conf is not None else 0.55,
                 68 if review_conf is not None else 48)
    if review_conf is None:
        for panel, title in ((left, "RAW YOLO"), (right, "YOLO + KALMAN")):
            cv2.rectangle(panel, (0, 0), (width, 36), (15, 15, 15), -1)
            cv2.putText(panel, "{}  frame={}  t={:.2f}s".format(
                title, frame_number, time_s), (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.68, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        if right_title is None:
            right_title = "TRACKER Ca/Mo .60/.40  others .50/.30"
        titles = ((left, "RAW YOLO >= {:.2f}".format(review_conf)),
                  (right, right_title))
        for panel, title in titles:
            cv2.rectangle(panel, (0, 0), (width, 58), (15, 15, 15), -1)
            cv2.putText(panel, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(panel, "frame={}  source_t={:.2f}s".format(
                frame_number, time_s), (12, 48), cv2.FONT_HERSHEY_SIMPLEX,
                0.54, (255, 255, 255), 1, cv2.LINE_AA)
        legend = "Bi bicycle   Bu bus   Ca car   Mo motorcycle   Pe person   Tr truck"
        left = cv2.copyMakeBorder(left, 0, 28, 0, 0, cv2.BORDER_CONSTANT,
                                  value=(15, 15, 15))
        right = cv2.copyMakeBorder(right, 0, 28, 0, 0, cv2.BORDER_CONSTANT,
                                   value=(15, 15, 15))
        for panel in (left, right):
            cv2.putText(panel, legend, (10, height + 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.43, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate((left, right), axis=1)


def track_row(frame_number, time_s, track):
    filtered = track.filter.box()
    raw = track.last_detection_box if track.matched else (None,) * 4
    return {
        "frame": frame_number, "time_s": round(time_s, 6),
        "track_id": track.id, "class_id": track.class_id,
        "class_name": tracker.LABELS[track.class_id],
        "score": track.score if track.matched else "",
        "matched": int(track.matched), "confirmed": int(track.confirmed),
        "raw_x": raw[0], "raw_y": raw[1], "raw_w": raw[2], "raw_h": raw[3],
        "kf_x": filtered[0], "kf_y": filtered[1],
        "kf_w": filtered[2], "kf_h": filtered[3],
        "vx_px_s": float(track.filter.x[4]) * track.filter.width,
        "vy_px_s": float(track.filter.x[5]) * track.filter.height,
    }


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path,
                        default=ROOT / "training/model_02_256/my_model.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--h264", action="store_true",
                        help="Transcode the finished MP4 for browser playback (requires imageio-ffmpeg)")
    parser.add_argument("--threshold-review", action="store_true",
                        help="Show confidence gates and save every raw detection to a CSV")
    parser.add_argument("--compare-thresholds", action="store_true",
                        help="Show raw YOLO, previous tracker, and new per-class tracker")
    return parser.parse_args()


def main():
    args = arguments()
    if args.start_frame < 0 or args.frames <= 0:
        raise ValueError("Invalid frame interval")
    if args.compare_thresholds:
        if args.conf > min(tracker.UPDATE_SCORE_BY_CLASS):
            raise ValueError("Comparison confidence must allow all update candidates")
        args.threshold_review = True
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.model))
    model_labels = tuple(model.names[i] for i in range(len(tracker.LABELS)))
    if model_labels != tracker.LABELS:
        raise ValueError("Model labels differ from deployed tracker")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise OSError("Cannot open recording: {}".format(args.video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        raise ValueError("Recording has no FPS metadata")

    # OpenCV reports an incorrect frame count for OpenMV MJPEG and seek lands
    # at the wrong frame. Decode and discard preceding frames instead.
    for _ in range(args.start_frame):
        if not capture.read()[0]:
            raise ValueError("Start frame is past the recording")

    manager = tracker.TrackManager()
    old_manager = (tracker.TrackManager((0.4,) * len(tracker.LABELS),
                                        (0.2,) * len(tracker.LABELS))
                   if args.compare_thresholds else None)
    writer = None
    rows = []
    old_rows = []
    raw_rows = []
    preview_frames = []
    processed = 0
    raw_count = 0
    confirmed_count = 0
    predicted_count = 0
    try:
        while processed < args.frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame_number = args.start_frame + processed
            height, width = frame.shape[:2]
            detections = detect(model, frame, args)
            dt = None if processed == 0 else 1.0 / fps
            tracks = manager.step(detections, width, height, dt)
            if old_manager is not None:
                old_tracks = old_manager.step(detections, width, height, dt)
                old_panel = make_panel(
                    frame, detections, old_tracks, frame_number, frame_number / fps,
                    args.conf, "PREVIOUS  new .40 / update .20")
                new_panel = make_panel(
                    frame, detections, tracks, frame_number, frame_number / fps,
                    args.conf, "NEW  Ca/Mo .60/.40  others .50/.30")
                panel = np.concatenate((old_panel[:, :width], old_panel[:, width:],
                                        new_panel[:, width:]), axis=1)
                old_rows.extend(track_row(frame_number, frame_number / fps, track)
                                for track in old_tracks)
            else:
                panel = make_panel(frame, detections, tracks,
                                   frame_number, frame_number / fps,
                                   args.conf if args.threshold_review else None)
            if writer is None:
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (panel.shape[1], panel.shape[0]))
                if not writer.isOpened():
                    raise OSError("Cannot write {}".format(output))
            writer.write(panel)
            if processed % max(1, args.frames // 5) == 0:
                preview_frames.append(panel)
            rows.extend(track_row(frame_number, frame_number / fps, track)
                        for track in tracks)
            if args.threshold_review:
                raw_rows.extend((frame_number, round(frame_number / fps, 6),
                                 class_id, tracker.LABELS[class_id], score,
                                 *box)
                                for class_id, score, box in detections)
            raw_count += len(detections)
            confirmed_count += sum(track.confirmed for track in tracks)
            predicted_count += sum(track.confirmed and not track.matched
                                   for track in tracks)
            processed += 1
            if processed % 50 == 0:
                print("Processed", processed, "frames", flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not processed:
        raise ValueError("No frames in selected interval")

    if args.h264:
        import imageio_ffmpeg
        temporary = output.with_name(output.stem + ".h264.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner",
                        "-loglevel", "error", "-y", "-i", str(output),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(temporary)], check=True)
        check = cv2.VideoCapture(str(temporary))
        verified = 0
        while check.read()[0]:
            verified += 1
        check.release()
        if verified != processed:
            raise ValueError("H.264 output has {} frames, expected {}".format(
                verified, processed))
        os.replace(temporary, output)

    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ("frame", "time_s", "track_id", "class_id", "class_name",
                  "score", "matched", "confirmed", "raw_x", "raw_y", "raw_w",
                  "raw_h", "kf_x", "kf_y", "kf_w", "kf_h", "vx_px_s", "vy_px_s")
        csv_writer = csv.DictWriter(handle, fieldnames=fields)
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    if args.compare_thresholds:
        old_csv_path = output.with_name(output.stem + "_old.csv")
        with old_csv_path.open("w", newline="", encoding="utf-8") as handle:
            old_writer = csv.DictWriter(handle, fieldnames=fields)
            old_writer.writeheader()
            old_writer.writerows(old_rows)
    if args.threshold_review:
        raw_csv_path = output.with_name(output.stem + "_raw.csv")
        with raw_csv_path.open("w", newline="", encoding="utf-8") as handle:
            raw_writer = csv.writer(handle)
            raw_writer.writerow(("frame", "time_s", "class_id", "class_name",
                                 "score", "x", "y", "w", "h"))
            raw_writer.writerows(raw_rows)
    preview_path = output.with_name(output.stem + "_preview.jpg")
    cv2.imwrite(str(preview_path), np.vstack(preview_frames),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    summary = {
        "source_video": str(args.video.resolve()),
        "output_video": str(output),
        "model": str(args.model.resolve()),
        "start_frame": args.start_frame,
        "processed_frames": processed,
        "source_fps_metadata": fps,
        "approximate_start_s": args.start_frame / fps,
        "approximate_duration_s": processed / fps,
        "raw_detection_count": raw_count,
        "confirmed_track_frames": confirmed_count,
        "predicted_only_track_frames": predicted_count,
        "unique_confirmed_track_ids": len({r["track_id"] for r in rows if r["confirmed"]}),
        "model_input": args.imgsz,
        "confidence": args.conf,
        "new_track_score_by_class": dict(zip(tracker.LABELS,
                                               tracker.NEW_SCORE_BY_CLASS)),
        "update_score_by_class": dict(zip(tracker.LABELS,
                                            tracker.UPDATE_SCORE_BY_CLASS)),
        "threshold_review": args.threshold_review,
        "compare_thresholds": args.compare_thresholds,
        "nms_iou": args.iou,
        "output_codec": "H.264" if args.h264 else "MPEG-4 Part 2",
        "note": "Real N6 camera footage, offline .pt detection and deployed TrackManager; not N6 .bin inference, Soft-NMS, or measured hardware FPS.",
    }
    if args.compare_thresholds:
        summary["old_tracker"] = {
            "model_confidence_floor": args.conf,
            "new_score": 0.4,
            "update_score": 0.2,
            "confirmed_track_frames": sum(r["confirmed"] for r in old_rows),
            "predicted_only_track_frames": sum(r["confirmed"] and not r["matched"]
                                               for r in old_rows),
            "unique_confirmed_track_ids": len({r["track_id"] for r in old_rows
                                               if r["confirmed"]}),
        }
    summary_path = output.with_name(output.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
