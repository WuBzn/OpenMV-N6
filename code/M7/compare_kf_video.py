"""Compare raw YOLO detections with the deployed Kalman tracker on a video.

This runs the local .pt checkpoint, not the N6 STAI .bin. It reuses the exact
BoxKalmanFilter and TrackManager classes from the deployed N6 script.
"""

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
DEPLOY_SCRIPT = ROOT / "deploy" / "openmv_n6" / "my_model_02_n6.py"
SPEC = importlib.util.spec_from_file_location("n6_tracker", DEPLOY_SCRIPT)
tracker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tracker)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Road video (.TS, .mp4, etc.)")
    parser.add_argument("--model", type=Path,
                        default=ROOT / "training" / "model_02_256" / "my_model.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis" / "kf_compare.mp4")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in source-video seconds")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=256, help="Square YOLO input size")
    parser.add_argument("--conf", type=float, default=0.4, help="Local YOLO confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="Local YOLO NMS IoU threshold")
    parser.add_argument("--device", default="cpu", help="Ultralytics device, e.g. cpu or 0")
    parser.add_argument("--panel-width", type=int, default=960)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def detect(model, frame, args):
    # Keep the source aspect ratio, then pad to a fixed square model input.
    # Results.boxes.xyxy is mapped back to the original frame by Ultralytics.
    result = model.predict(frame, imgsz=args.imgsz, rect=False, conf=args.conf,
                           iou=args.iou, device=args.device, verbose=False)[0]
    detections = []
    for item in result.boxes:
        class_id = int(item.cls[0])
        score = float(item.conf[0])
        x1, y1, x2, y2 = (float(value) for value in item.xyxy[0])
        detections.append((class_id, score, (x1, y1, x2 - x1, y2 - y1)))
    return detections


def draw_box(panel, box, label, color, scale_x, scale_y):
    x, y, w, h = box
    x1, y1 = round(x * scale_x), round(y * scale_y)
    x2, y2 = round((x + w) * scale_x), round((y + h) * scale_y)
    panel_h, panel_w = panel.shape[:2]
    if x2 <= 0 or y2 <= 0 or x1 >= panel_w or y1 >= panel_h:
        return
    x1, x2 = max(0, x1), min(panel_w - 1, x2)
    y1, y2 = max(0, y1), min(panel_h - 1, y2)
    cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2)
    text_y = max(48, y1 - 6)
    cv2.putText(panel, label, (x1 + 2, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(panel, label, (x1 + 2, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 1, cv2.LINE_AA)


def make_panel(frame, panel_width, detections, tracks, frame_number, time_s):
    source_h, source_w = frame.shape[:2]
    panel_height = round(source_h * panel_width / source_w)
    left = cv2.resize(frame, (panel_width, panel_height))
    right = left.copy()
    sx, sy = panel_width / source_w, panel_height / source_h
    for class_id, score, box in detections:
        if class_id >= len(tracker.LABELS):
            continue
        color = tuple(reversed(tracker.COLORS[class_id]))
        draw_box(left, box, "{} {:.2f}".format(tracker.LABELS[class_id], score),
                 color, sx, sy)
    for track in tracks:
        if not track.confirmed:
            continue
        box = tracker.clip_box(track.filter.box(), source_w, source_h)
        if box is None:
            continue
        color = tuple(reversed(tracker.COLORS[track.class_id])) if track.matched else (128, 128, 128)
        suffix = "" if track.matched else " PRED"
        label = "{} #{}{}".format(tracker.LABELS[track.class_id], track.id, suffix)
        draw_box(right, box, label, color, sx, sy)
    for panel, title in ((left, "RAW YOLO"), (right, "YOLO + KALMAN")):
        cv2.rectangle(panel, (0, 0), (panel_width, 36), (15, 15, 15), -1)
        cv2.putText(panel, "{}  frame={}  t={:.2f}s".format(title, frame_number, time_s),
                    (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255),
                    2, cv2.LINE_AA)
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


def roughness(rows, prefix):
    """RMS second difference of box centres, using consecutive matched frames."""
    by_track = {}
    for row in rows:
        if row["matched"] and row["confirmed"]:
            by_track.setdefault(row["track_id"], []).append(row)
    errors = []
    for samples in by_track.values():
        for a, b, c in zip(samples, samples[1:], samples[2:]):
            if c["frame"] != b["frame"] + 1 or b["frame"] != a["frame"] + 1:
                continue
            ax = a[prefix + "_x"] + a[prefix + "_w"] / 2
            bx = b[prefix + "_x"] + b[prefix + "_w"] / 2
            cx = c[prefix + "_x"] + c[prefix + "_w"] / 2
            ay = a[prefix + "_y"] + a[prefix + "_h"] / 2
            by = b[prefix + "_y"] + b[prefix + "_h"] / 2
            cy = c[prefix + "_y"] + c[prefix + "_h"] / 2
            errors.append((cx - 2 * bx + ax) ** 2 + (cy - 2 * by + ay) ** 2)
    return (math.sqrt(sum(errors) / len(errors)) if errors else None, len(errors))


def save_plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_track = {}
    for row in rows:
        if row["confirmed"]:
            by_track.setdefault(row["track_id"], []).append(row)
    if not by_track:
        return None
    track_id = max(by_track, key=lambda key: sum(row["matched"] for row in by_track[key]))
    samples = by_track[track_id]
    times = [row["time_s"] for row in samples]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for axis, name, field in zip(axes, ("Centre X", "Centre Y", "Box width"), ("x", "y", "w")):
        raw_t, raw_v, kf_v = [], [], []
        for row in samples:
            if row["matched"]:
                raw_t.append(row["time_s"])
                raw_v.append(row["raw_" + field] +
                             (row["raw_w"] / 2 if field == "x" else
                              row["raw_h"] / 2 if field == "y" else 0))
            kf_v.append(row["kf_" + field] +
                        (row["kf_w"] / 2 if field == "x" else
                         row["kf_h"] / 2 if field == "y" else 0))
        axis.scatter(raw_t, raw_v, s=12, alpha=0.7, label="Raw YOLO")
        axis.plot(times, kf_v, linewidth=1.5, label="Kalman")
        axis.set_ylabel(name + " (px)")
        axis.grid(alpha=0.25)
    axes[0].legend()
    axes[-1].set_xlabel("Source video time (s)")
    fig.suptitle("Longest confirmed track: ID {} ({})".format(
        track_id, samples[0]["class_name"]))
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return track_id


def main():
    args = arguments()
    if args.start < 0 or args.max_frames <= 0 or args.panel_width < 320:
        raise ValueError("Start, max-frames, or panel-width is invalid")
    output = args.output.resolve()
    csv_path = output.with_suffix(".csv")
    plot_path = output.with_suffix(".png")
    summary_path = output.with_name(output.stem + "_summary.json")
    for path in (output, csv_path, plot_path, summary_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError("{} exists; use --overwrite or a new --output".format(path))
    output.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise OSError("Cannot open video: {}".format(args.video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Video has no valid FPS; convert it to constant-frame-rate first")
    frame_number = round(args.start * fps)
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    model = YOLO(str(args.model))
    model_labels = tuple(model.names[i] for i in range(len(tracker.LABELS)))
    if model_labels != tracker.LABELS:
        capture.release()
        raise ValueError("Model class order differs from N6 tracker: {}".format(model_labels))

    writer = None
    manager = tracker.TrackManager()
    rows = []
    frames = 0
    raw_count = 0
    try:
        while frames < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            time_s = frame_number / fps  # Source time, independent of inference speed.
            detections = detect(model, frame, args)
            tracks = manager.step(detections, width, height, None if frames == 0 else 1 / fps)
            comparison = make_panel(frame, args.panel_width, detections,
                                    tracks, frame_number, time_s)
            if writer is None:
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (comparison.shape[1], comparison.shape[0]))
                if not writer.isOpened():
                    raise OSError("Cannot create output video: {}".format(output))
            writer.write(comparison)
            rows.extend(track_row(frame_number, time_s, track) for track in tracks)
            raw_count += len(detections)
            frames += 1
            frame_number += 1
            if frames % 50 == 0:
                print("Processed", frames, "frames")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not frames:
        raise ValueError("No frames were read from the selected video interval")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ("frame", "time_s", "track_id", "class_id", "class_name",
                  "score", "matched", "confirmed", "raw_x", "raw_y", "raw_w", "raw_h",
                  "kf_x", "kf_y", "kf_w", "kf_h", "vx_px_s", "vy_px_s")
        csv_writer = csv.DictWriter(handle, fieldnames=fields)
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    raw_roughness, pairs = roughness(rows, "raw")
    kf_roughness, _ = roughness(rows, "kf")
    plotted_track = save_plot(rows, plot_path)
    paired = [row for row in rows if row["matched"] and row["confirmed"]]
    centre_gaps = [
        math.hypot(row["raw_x"] + row["raw_w"] / 2 -
                   row["kf_x"] - row["kf_w"] / 2,
                   row["raw_y"] + row["raw_h"] / 2 -
                   row["kf_y"] - row["kf_h"] / 2)
        for row in paired
    ]
    width_gaps = [abs(row["raw_w"] - row["kf_w"]) for row in paired]
    summary = {
        "video": str(args.video.resolve()), "model": str(args.model.resolve()),
        "note": "Local .pt inference; not an exact N6 .bin / Soft-NMS replay.",
        "source_fps": fps, "start_s": args.start, "processed_frames": frames,
        "imgsz": args.imgsz, "preprocessing": "square letterbox (rect=False)",
        "confidence": args.conf, "nms_iou": args.iou,
        "raw_detection_count": raw_count, "track_rows": len(rows),
        "roughness_definition": "RMS centre second difference on consecutive matched, confirmed frames (px/frame^2); lower can also indicate lag.",
        "roughness_triplets": pairs, "raw_roughness": raw_roughness,
        "kalman_roughness": kf_roughness, "plotted_track_id": plotted_track,
        "paired_confirmed_frames": len(paired),
        "median_centre_gap_px": float(np.median(centre_gaps)) if centre_gaps else None,
        "median_width_gap_px": float(np.median(width_gaps)) if width_gaps else None,
        "predicted_only_track_frames": sum(row["confirmed"] and not row["matched"]
                                           for row in rows),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Saved:", output, csv_path, plot_path if plotted_track is not None else "(no plot)",
          summary_path)


if __name__ == "__main__":
    main()
