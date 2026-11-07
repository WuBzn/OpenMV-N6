"""Replay N6 tracker with road zones, approximate distance and relative speed.

Positive relative speed means the measured forward gap is opening. This is an
offline visual prototype using an uncalibrated road-distance fit.
"""

import argparse
from collections import deque
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image
from ultralytics import YOLO

from render_tracker_distance_clip import (replay, tracker, transform_point,
                                          transformed_box)
from render_road_zones import (DEFAULT_CLIPS, DISTANCE_MAP, GEOMETRY,
                               PANEL_WIDTH, ROOT, STATE, make_frame,
                               panel_image, zone_grid)


OUTPUT_DIR = STATE / "tracker_zones_speed"
MODEL = ROOT / "training/model_02_256/my_model.pt"
PIXEL_MEDIAN_FRAMES = 5
DISTANCE_SMOOTHING_TAU_S = 0.5
SPEED_WINDOW_S = 3.0
MIN_SPEED_SPAN_S = 1.8
MIN_SPEED_POINTS = 8
MAX_TREND_RESIDUAL_M = 2.0
MAX_DISPLAY_SPEED_KMH = 80.0


class CausalGroundMotion:
    """Smooth contact y, then fit a causal distance trend for relative speed."""

    def __init__(self, scale, horizon):
        self.scale = scale
        self.horizon = horizon
        self.pixel_window = deque(maxlen=PIXEL_MEDIAN_FRAMES)
        self.distance_window = deque()
        self.last_measurement_time = None
        self.smoothed_y_px = None
        self.distance_m = None
        self.speed_kmh = None
        self.trend_residual_m = None
        self.trend_span_s = 0.0

    def update(self, time_s, contact_y_px):
        self.pixel_window.append(contact_y_px)
        median_y = statistics.median(self.pixel_window)
        if self.smoothed_y_px is None:
            self.smoothed_y_px = median_y
        else:
            dt = max(0.0, time_s - self.last_measurement_time)
            alpha = 1.0 - math.exp(-dt / DISTANCE_SMOOTHING_TAU_S)
            self.smoothed_y_px += alpha * (median_y - self.smoothed_y_px)
        self.last_measurement_time = time_s
        self.distance_m = self.scale / (self.smoothed_y_px - self.horizon)
        self.distance_window.append((time_s, self.distance_m))
        while self.distance_window and time_s - self.distance_window[0][0] > SPEED_WINDOW_S:
            self.distance_window.popleft()

        self.trend_span_s = time_s - self.distance_window[0][0]
        self.speed_kmh = None
        self.trend_residual_m = None
        if (len(self.distance_window) < MIN_SPEED_POINTS or
                self.trend_span_s < MIN_SPEED_SPAN_S):
            return
        mean_time = statistics.mean(t for t, _ in self.distance_window)
        mean_distance = statistics.mean(d for _, d in self.distance_window)
        denominator = sum((t - mean_time) ** 2 for t, _ in self.distance_window)
        if denominator <= 0:
            return
        slope = sum((t - mean_time) * (d - mean_distance)
                    for t, d in self.distance_window) / denominator
        residuals = [d - (mean_distance + slope * (t - mean_time))
                     for t, d in self.distance_window]
        self.speed_kmh = slope * 3.6  # positive: gap opening
        self.trend_residual_m = math.sqrt(
            sum(residual ** 2 for residual in residuals) / len(residuals))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", nargs="+", default=DEFAULT_CLIPS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def draw_track(road, box, label, color, occupied):
    """Render a slim box and a compact, collision-aware caption."""
    left, top, right, bottom = box
    cv2.rectangle(road, (left, top), (right, bottom), color, 1, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.38
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    card_width = text_width + 8
    card_height = text_height + baseline + 5
    x = max(0, min(left, road.shape[1] - card_width))
    y = max(0, top - card_height - 2)
    for _ in range(8):
        rectangle = (x, y, x + card_width, y + card_height)
        if not any(x < ox2 and x + card_width > ox1 and
                   y < oy2 and y + card_height > oy1
                   for ox1, oy1, ox2, oy2 in occupied):
            break
        y = max(0, y - card_height - 2)
    occupied.append((x, y, x + card_width, y + card_height))
    cv2.rectangle(road, (x, y), (x + card_width, y + card_height),
                  (17, 24, 31), -1)
    cv2.line(road, (x, y), (x + card_width, y), color, 1, cv2.LINE_AA)
    cv2.putText(road, label, (x + 4, y + text_height + 2), font, scale,
                (238, 246, 247), 1, cv2.LINE_AA)


def track_label(track, distance_m, speed_kmh, has_measurement):
    name = tracker.LABELS[track.class_id]
    prefix = "{}#{}".format(name, track.id)
    if distance_m is None or (track.matched and not has_measurement):
        distance = "far"
    else:
        distance = "~{:.0f}m".format(distance_m)
    if speed_kmh is None:
        speed = "--"
    elif abs(speed_kmh) < 0.5:
        speed = "0km/h"
    else:
        speed = "{:+.0f}km/h".format(speed_kmh)
    label = "{} {} {}".format(prefix, distance, speed)
    if not track.matched:
        label += " P"
    return label


def render_clip(clip, args, model, geometry, distance_map):
    meta_path = STATE / (clip + "_1107_tracker_distance.json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    source = ROOT / "videos/openmv_n6/1107" / (clip + ".mjpeg")
    output = args.output_dir / (clip + "_1107_tracker_zones_speed.mp4")
    csv_path = output.with_suffix(".csv")
    json_path = output.with_suffix(".json")
    preview_path = output.with_name(output.stem + "_preview.jpg")
    encoded = output.with_name(output.stem + ".encoding.mp4")
    converted = output.with_name(output.stem + ".h264.mp4")
    if output.exists() and not args.overwrite:
        raise FileExistsError(output)
    if encoded.exists() or converted.exists():
        raise FileExistsError("Temporary render exists for {}".format(clip))

    crop = geometry["crop_xywh_in_rotated_image"]
    crop_x, crop_y, width, height = crop
    source_width, source_height = geometry["source_width"], geometry["source_height"]
    matrix = np.asarray(geometry["source_to_output_affine_2x3"], dtype=float)
    rotation = cv2.getRotationMatrix2D(tuple(geometry["rotation_centre_xy"]),
                                       geometry["rotation_ccw_degrees"], 1.0)
    baseline_scale = distance_map["scale_m_px"]
    scale = baseline_scale * metadata["distance_scale"]
    horizon = distance_map["horizon_y_px"]
    cutoff = distance_map["ignore_if_y_less_than"]
    grid = zone_grid(clip, width, height, scale, horizon, cutoff)
    panel = panel_image(clip, metadata, grid[-1], cutoff, height,
                        integrated=True)
    count = metadata["processed_frames"]
    start = metadata["start_frame"]

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise OSError("Cannot open {}".format(source))
    writer = None
    rows = []
    preview = None
    processed = 0
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if abs(fps - metadata["source_fps_metadata"]) > 0.01:
            raise ValueError("Source FPS changed for {}".format(clip))
        if (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (
                    source_width, source_height):
            raise ValueError("Source size changed for {}".format(clip))
        for _ in range(start):
            if not capture.grab():
                raise ValueError("Source ends before selected interval")
        writer = cv2.VideoWriter(str(encoded), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width + PANEL_WIDTH, height))
        if not writer.isOpened():
            raise OSError("Cannot write {}".format(encoded))

        manager = tracker.TrackManager()
        ground_motion = {}
        while processed < count:
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Source ends inside selected interval")
            detections = replay.detect(model, frame, args)
            dt = None if processed == 0 else 1.0 / fps
            tracks = manager.step(detections, source_width, source_height, dt)
            active_ids = {track.id for track in tracks}
            ground_motion = {track_id: state for track_id, state in
                             ground_motion.items() if track_id in active_ids}

            canvas = make_frame(frame, rotation, crop, grid, panel,
                                (processed + 1) / count)
            road = canvas[:height, :width]
            rendered = []
            for track in tracks:
                raw_y = None
                contact = None
                baseline_distance = None
                raw_distance = None
                if track.matched:
                    x, y, w, h = track.last_detection_box
                    contact = transform_point(matrix, x + w / 2, y + h)
                    raw_y = contact[1]
                    if cutoff <= raw_y < height:
                        baseline_distance = baseline_scale / (raw_y - horizon)
                        raw_distance = scale / (raw_y - horizon)
                state = ground_motion.get(track.id)
                if state is None and raw_distance is not None:
                    state = CausalGroundMotion(scale, horizon)
                    ground_motion[track.id] = state
                if state is not None and raw_distance is not None:
                    state.update((start + processed) / fps, raw_y)
                smoothed = state.distance_m if state is not None else None
                display_distance = smoothed
                filtered_speed = state.speed_kmh if state is not None else None
                trend_residual = (state.trend_residual_m if state is not None
                                  else None)
                trend_span = state.trend_span_s if state is not None else 0.0
                speed_valid = (filtered_speed is not None and
                               raw_distance is not None and
                               trend_residual <= MAX_TREND_RESIDUAL_M and
                               abs(filtered_speed) <= MAX_DISPLAY_SPEED_KMH)
                display_speed = filtered_speed if speed_valid else None

                if not track.confirmed:
                    continue
                box = transformed_box(matrix, track.filter.box(), width, height)
                rows.append({
                    "source_frame": start + processed,
                    "source_time_s": round((start + processed) / fps, 6),
                    "track_id": track.id,
                    "class_name": tracker.LABELS[track.class_id],
                    "yolo_score": track.score if track.matched else "",
                    "matched": int(track.matched),
                    "contact_x_px": contact[0] if contact else "",
                    "contact_y_px": raw_y if raw_y is not None else "",
                    "baseline_distance_m": (baseline_distance if baseline_distance is not None else ""),
                    "raw_distance_m": raw_distance if raw_distance is not None else "",
                    "smoothed_contact_y_px": (state.smoothed_y_px if state is not None else ""),
                    "smoothed_distance_m": smoothed if smoothed is not None else "",
                    "display_distance_m": display_distance if display_distance is not None else "",
                    "filtered_relative_speed_kmh": (filtered_speed if filtered_speed is not None else ""),
                    "trend_span_s": trend_span if state is not None else "",
                    "trend_residual_m": trend_residual if trend_residual is not None else "",
                    "display_relative_speed_kmh": (display_speed if display_speed is not None else ""),
                })
                if box is not None:
                    rendered.append((track, box, display_distance,
                                     display_speed, raw_distance is not None,
                                     contact))

            occupied = []
            rendered.sort(key=lambda item: (item[1][1], item[1][0]))
            for track, box, distance, speed, has_measurement, contact in rendered:
                color = (tuple(reversed(tracker.COLORS[track.class_id]))
                         if track.matched else (155, 155, 155))
                draw_track(road, box,
                           track_label(track, distance, speed, has_measurement),
                           color, occupied)
                if has_measurement and contact is not None:
                    cx, cy = round(contact[0]), round(contact[1])
                    if 0 <= cx < width and 0 <= cy < height:
                        cv2.circle(road, (cx, cy), 2, (0, 220, 255), -1,
                                   cv2.LINE_AA)

            writer.write(canvas)
            if processed == count // 2:
                preview = canvas.copy()
            processed += 1
            if processed % 50 == 0:
                print("{}: {} / {} frames".format(clip, processed, count), flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel",
                    "error", "-y", "-i", str(encoded), "-c:v", "libx264",
                    "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(converted)], check=True)
    check = cv2.VideoCapture(str(converted))
    try:
        verified = 0
        while check.read()[0]:
            verified += 1
        if verified != count or processed != count:
            raise ValueError("{}: rendered {}, decoded {}, expected {}".format(
                clip, processed, verified, count))
    finally:
        check.release()
    os.replace(converted, output)
    encoded.unlink()

    fields = ("source_frame", "source_time_s", "track_id", "class_name",
              "yolo_score", "matched", "contact_x_px", "contact_y_px",
              "baseline_distance_m", "raw_distance_m", "smoothed_contact_y_px",
              "smoothed_distance_m", "display_distance_m", "filtered_relative_speed_kmh",
              "trend_span_s", "trend_residual_m",
              "display_relative_speed_kmh")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if preview is not None:
        success, buffer = cv2.imencode(".jpg", preview,
                                       [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not success:
            raise OSError("Could not encode preview")
        preview_path.write_bytes(buffer.tobytes())
    summary = {
        "source_video": str(source),
        "output_video": str(output),
        "source_interval_frames": [start, start + count],
        "source_fps_metadata": fps,
        "processed_frames": processed,
        "output_size_wh": [width + PANEL_WIDTH, height],
        "tracker_implementation": str(Path(tracker.__file__).resolve()),
        "distance_formula_m": "{} / (y_px - {})".format(scale, horizon),
        "relative_speed": {
            "unit": "km/h",
            "definition": "slope of the causal smoothed-distance trend; positive = opening, negative = closing",
            "pixel_median_frames": PIXEL_MEDIAN_FRAMES,
            "distance_smoothing_time_constant_s": DISTANCE_SMOOTHING_TAU_S,
            "speed_trend_window_s": SPEED_WINDOW_S,
            "minimum_trend_span_for_display_s": MIN_SPEED_SPAN_S,
            "minimum_trend_points_for_display": MIN_SPEED_POINTS,
            "maximum_trend_residual_for_display_m": MAX_TREND_RESIDUAL_M,
            "maximum_absolute_display_speed_kmh": MAX_DISPLAY_SPEED_KMH,
        },
        "note": "Offline .pt replay with uncalibrated visual distance and speed estimates; "
                "not a measured N6 run or an FCW warning.",
    }
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    print("Saved {} ({} frames)".format(output, processed), flush=True)


def write_overview(clips, output_dir):
    if len(clips) < 2:
        return
    previews = [Image.open(output_dir / (clip + "_1107_tracker_zones_speed_preview.jpg"))
                for clip in clips]
    width, height = previews[0].size
    overview = Image.new("RGB", (width * 2, height * ((len(clips) + 1) // 2)),
                         (17, 24, 31))
    for index, preview in enumerate(previews):
        overview.paste(preview, ((index % 2) * width, (index // 2) * height))
        preview.close()
    overview.save(output_dir / "tracker_zones_speed_overview.jpg", quality=91)


def main():
    args = arguments()
    if args.conf > min(tracker.UPDATE_SCORE_BY_CLASS):
        raise ValueError("Confidence floor exceeds a tracker update threshold")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    geometry = json.loads(GEOMETRY.read_text(encoding="utf-8"))
    distance_map = json.loads(DISTANCE_MAP.read_text(encoding="utf-8"))
    model = YOLO(str(args.model))
    labels = tuple(model.names[i] for i in range(len(tracker.LABELS)))
    if labels != tracker.LABELS:
        raise ValueError("Model labels differ from deployed tracker")
    for clip in args.clips:
        render_clip(clip, args, model, geometry, distance_map)
    write_overview(args.clips, args.output_dir)


if __name__ == "__main__":
    main()
