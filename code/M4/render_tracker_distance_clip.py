"""Offline N6 tracker replay with exploratory ground distance labels.

This uses local .pt inference and an uncalibrated y-to-distance fit. It is a
visual prototype, not an FCW warning or a measured N6 .bin run.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np
from ultralytics import YOLO

# render_n6_tracker_videos lives in code/M7 (replay and evaluation).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "M7"))
from render_n6_tracker_videos import replay, tracker  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "videos/openmv_n6/1107/road_0016.mjpeg"
DEFAULT_MODEL = ROOT / "training/model_02_256/my_model.pt"
DEFAULT_OUTPUT = ROOT / "analysis/state_estimator/road_0016_1107_tracker_distance.mp4"
DEFAULT_GEOMETRY = ROOT / "analysis/state_estimator/road_0005_1107_roll_corrected.json"
DEFAULT_DISTANCE = ROOT / "analysis/state_estimator/road_0005_1107_y_distance_rough.json"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    parser.add_argument("--distance-map", type=Path, default=DEFAULT_DISTANCE)
    parser.add_argument("--start", type=float, default=27.0)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--distance-scale", type=float, default=0.85,
                        help="Exploratory multiplier on the paint-mark distance curve")
    return parser.parse_args()


class DistanceFilter:
    """Constant-velocity Kalman filter for one track's forward distance."""

    ACCEL_STD_M_S2 = 10.0
    CONTACT_Y_STD_PX = 2.0

    def __init__(self, distance_m, measurement_std_m):
        self.x = np.array([distance_m, 0.0], dtype=float)
        self.P = np.diag([measurement_std_m ** 2, 15.0 ** 2])

    def predict(self, dt):
        F = np.array([[1.0, dt], [0.0, 1.0]])
        q = self.ACCEL_STD_M_S2 ** 2
        Q = q * np.array([[dt ** 4 / 4, dt ** 3 / 2],
                          [dt ** 3 / 2, dt ** 2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, distance_m, measurement_std_m):
        innovation = distance_m - self.x[0]
        S = self.P[0, 0] + measurement_std_m ** 2
        K = self.P[:, 0] / S
        self.x += K * innovation
        A = np.eye(2)
        A[:, 0] -= K
        KRK = np.outer(K, K) * measurement_std_m ** 2
        self.P = A @ self.P @ A.T + KRK

    @property
    def distance_m(self):
        return max(0.0, float(self.x[0]))


def transform_point(matrix, x, y):
    return (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2],
            matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2])


def transformed_box(matrix, box, width, height):
    x, y, w, h = box
    corners = [transform_point(matrix, u, v) for u, v in
               ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]
    left = max(0, round(min(p[0] for p in corners)))
    top = max(0, round(min(p[1] for p in corners)))
    right = min(width - 1, round(max(p[0] for p in corners)))
    bottom = min(height - 1, round(max(p[1] for p in corners)))
    return (left, top, right, bottom) if right > left and bottom > top else None


def label_for_track(track, smoothed_distance_m, has_current_measurement):
    score = "{:.2f}".format(track.score) if track.matched else "--"
    if smoothed_distance_m is None:
        distance = "far" if track.matched else "--"
    elif track.matched and not has_current_measurement:
        distance = "far"
    else:
        distance = "~{:.0f}m".format(smoothed_distance_m)
    label = "YOLO:{} ID{} {}".format(score, track.id, distance)
    if not track.matched:
        label += " PRED"
    return label


def draw_labeled_box(frame, box, label, color, label_rectangles):
    left, top, right, bottom = box
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.40
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    label_width = text_width + 8
    label_height = text_height + baseline + 6
    x = max(0, min(left, frame.shape[1] - label_width))
    y = max(0, top - label_height - 2)
    for _ in range(8):
        rectangle = (x, y, x + label_width, y + label_height)
        overlaps = any(x < r[2] and x + label_width > r[0] and
                       y < r[3] and y + label_height > r[1]
                       for r in label_rectangles)
        if not overlaps:
            break
        y = max(0, y - label_height - 2)
    label_rectangles.append((x, y, x + label_width, y + label_height))
    cv2.rectangle(frame, (x, y), (x + label_width, y + label_height),
                  (12, 12, 12), -1)
    cv2.putText(frame, label, (x + 4, y + text_height + 3), font, scale,
                color, 1, cv2.LINE_AA)


def main():
    args = arguments()
    if args.start < 0 or args.seconds <= 0 or args.distance_scale <= 0:
        raise ValueError("Invalid source interval or distance scale")
    if args.conf > min(tracker.UPDATE_SCORE_BY_CLASS):
        raise ValueError("Model score floor must reach every update threshold")
    output = args.output.resolve()
    csv_path = output.with_suffix(".csv")
    json_path = output.with_suffix(".json")
    preview_path = output.with_name(output.stem + "_preview.jpg")
    encoded = output.with_name(output.stem + ".encoding.mp4")
    converted = output.with_name(output.stem + ".h264.mp4")
    for path in (output, csv_path, json_path, preview_path, encoded, converted):
        if path.exists():
            raise FileExistsError(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    geometry = json.loads(args.geometry.read_text(encoding="utf-8"))
    distance_map = json.loads(args.distance_map.read_text(encoding="utf-8"))
    matrix = np.asarray(geometry["source_to_output_affine_2x3"], dtype=float)
    crop_x, crop_y, out_width, out_height = geometry["crop_xywh_in_rotated_image"]
    source_width, source_height = geometry["source_width"], geometry["source_height"]
    roll = geometry["rotation_ccw_degrees"]
    baseline_scale = distance_map["scale_m_px"]
    scale = baseline_scale * args.distance_scale
    horizon = distance_map["horizon_y_px"]
    cutoff = distance_map["ignore_if_y_less_than"]
    rotation = cv2.getRotationMatrix2D(tuple(geometry["rotation_centre_xy"]),
                                        roll, 1.0)

    model = YOLO(str(args.model))
    names = tuple(model.names[i] for i in range(len(tracker.LABELS)))
    if names != tracker.LABELS:
        raise ValueError("Model classes differ from deployed tracker")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise OSError("Cannot open recording")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0 or int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) != source_width or \
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) != source_height:
        capture.release()
        raise ValueError("Unexpected source FPS or image size")
    start_frame = round(args.start * fps)
    requested_frames = round(args.seconds * fps)
    for _ in range(start_frame):
        if not capture.read()[0]:
            capture.release()
            raise ValueError("Start is beyond the recording")
    writer = cv2.VideoWriter(str(encoded), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (out_width, out_height))
    if not writer.isOpened():
        capture.release()
        raise OSError("Cannot write output")

    manager = tracker.TrackManager()
    distance_filters = {}
    rows = []
    preview_frames = []
    processed = 0
    try:
        while processed < requested_frames:
            ok, frame = capture.read()
            if not ok:
                break
            source_frame = start_frame + processed
            detections = replay.detect(model, frame, args)
            dt = None if processed == 0 else 1.0 / fps
            tracks = manager.step(detections, source_width, source_height, dt)
            active_ids = {track.id for track in tracks}
            distance_filters = {track_id: filt for track_id, filt in
                                distance_filters.items() if track_id in active_ids}
            corrected = cv2.warpAffine(
                frame, rotation, (source_width, source_height),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0))
            panel = corrected[crop_y:crop_y + out_height,
                              crop_x:crop_x + out_width].copy()
            cv2.line(panel, (0, cutoff), (out_width - 1, cutoff),
                     (0, 165, 255), 1, cv2.LINE_AA)

            rendered = []
            for track in tracks:
                raw_y = None
                baseline_distance = None
                raw_distance = None
                contact = None
                if track.matched:
                    x, y, w, h = track.last_detection_box
                    contact = transform_point(matrix, x + w / 2, y + h)
                    raw_y = contact[1]
                    if cutoff <= raw_y < out_height:
                        baseline_distance = baseline_scale / (raw_y - horizon)
                        raw_distance = scale / (raw_y - horizon)
                measurement_std = None
                if raw_distance is not None:
                    derivative = scale / (raw_y - horizon) ** 2
                    measurement_std = max(0.4, min(12.0,
                                                   derivative * DistanceFilter.CONTACT_Y_STD_PX))
                filt = distance_filters.get(track.id)
                if filt is None and raw_distance is not None:
                    filt = DistanceFilter(raw_distance, measurement_std)
                    distance_filters[track.id] = filt
                elif filt is not None:
                    filt.predict(dt)
                    if raw_distance is not None:
                        filt.update(raw_distance, measurement_std)
                smoothed = filt.distance_m if filt is not None else None
                display_distance = smoothed
                if smoothed is not None and raw_distance is not None and \
                        raw_distance < 20.0:
                    # A delayed smoother must not display an approaching object
                    # much farther away than its current ground-point reading.
                    display_distance = min(
                        smoothed, raw_distance + max(1.0, 0.1 * raw_distance))
                if track.confirmed:
                    box = transformed_box(matrix, track.filter.box(),
                                          out_width, out_height)
                    rows.append({
                        "source_frame": source_frame,
                        "source_time_s": round(source_frame / fps, 6),
                        "track_id": track.id,
                        "class_name": tracker.LABELS[track.class_id],
                        "yolo_score": track.score if track.matched else "",
                        "matched": int(track.matched),
                        "contact_x_px": contact[0] if contact else "",
                        "contact_y_px": raw_y if raw_y is not None else "",
                        "baseline_distance_m": (baseline_distance if baseline_distance is not None
                                                else ""),
                        "raw_distance_m": raw_distance if raw_distance is not None else "",
                        "smoothed_distance_m": smoothed if smoothed is not None else "",
                        "display_distance_m": (display_distance if display_distance is not None
                                               else ""),
                    })
                    if box is not None:
                        rendered.append((track, box, display_distance,
                                         raw_distance is not None, contact))
            label_rectangles = []
            rendered.sort(key=lambda item: (item[1][1], item[1][0]))
            for track, box, smoothed, has_measurement, contact in rendered:
                color = (tuple(reversed(tracker.COLORS[track.class_id]))
                         if track.matched else (155, 155, 155))
                label = label_for_track(track, smoothed, has_measurement)
                draw_labeled_box(panel, box, label, color, label_rectangles)
                if has_measurement and contact is not None:
                    cx, cy = round(contact[0]), round(contact[1])
                    if 0 <= cx < out_width and 0 <= cy < out_height:
                        cv2.circle(panel, (cx, cy), 3, (0, 220, 255), -1,
                                   cv2.LINE_AA)
            writer.write(panel)
            if processed in {0, requested_frames // 3,
                             2 * requested_frames // 3, requested_frames - 1}:
                preview_frames.append(panel.copy())
            processed += 1
            if processed % 50 == 0:
                print("Processed {} frames".format(processed), flush=True)
    finally:
        capture.release()
        writer.release()
    if not processed:
        raise ValueError("No frames processed")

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
        raise ValueError("H.264 output has {} frames; expected {}".format(
            verified, processed))
    os.replace(converted, output)
    encoded.unlink()

    fields = ("source_frame", "source_time_s", "track_id", "class_name",
              "yolo_score", "matched", "contact_x_px", "contact_y_px",
              "baseline_distance_m", "raw_distance_m", "smoothed_distance_m",
              "display_distance_m")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if preview_frames:
        preview = np.vstack(preview_frames)
        encoded_preview, buffer = cv2.imencode(".jpg", preview,
                                                [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not encoded_preview:
            raise OSError("Could not encode preview")
        buffer.tofile(preview_path)
    summary = {
        "source_video": str(args.video.resolve()),
        "output_video": str(output),
        "model": str(args.model.resolve()),
        "tracker_implementation": str(Path(tracker.__file__).resolve()),
        "start_frame": start_frame,
        "processed_frames": processed,
        "source_fps_metadata": fps,
        "approximate_start_s": start_frame / fps,
        "approximate_duration_s": processed / fps,
        "output_size_wh": [out_width, out_height],
        "geometry_metadata": str(args.geometry.resolve()),
        "distance_map_metadata": str(args.distance_map.resolve()),
        "distance_scale": args.distance_scale,
        "distance_formula_m": "{} / (y_px - {})".format(scale, horizon),
        "distance_smoothing": {
            "state": "forward_distance_m, forward_velocity_m_s",
            "acceleration_std_m_s2": DistanceFilter.ACCEL_STD_M_S2,
            "contact_y_std_px": DistanceFilter.CONTACT_Y_STD_PX,
            "near_distance_display_cap": "if raw <20 m, display <= raw + max(1 m, 10% raw)",
            "predicted_tracks": "distance prediction only; no YOLO score or measurement update",
        },
        "note": "Offline .pt replay and exploratory paint-mark scale; not an N6 .bin "
                "run, camera calibration, measured distance, or FCW warning.",
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved {} ({} frames)".format(output, processed), flush=True)


if __name__ == "__main__":
    main()
