"""Render the symmetric 640x400 road_0009 zone and provisional distance bands."""

import json
import os
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from render_road_zones import zone_grid


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "analysis/state_estimator/1108_review/road_0009_zone"
CONFIG = OUTPUT / "road_0009_config.json"
REFERENCE_FRAME = 504


def blend(frame, grid):
    tint, alpha, lines, line_alpha, _ = grid
    result = (frame.astype(np.float32) * (1 - alpha[..., None]) +
              tint.astype(np.float32) * alpha[..., None]).astype(np.uint8)
    return (result.astype(np.float32) * (1 - line_alpha[..., None]) +
            lines.astype(np.float32) * line_alpha[..., None]).astype(np.uint8)


def write_png(path, frame):
    success, encoded = cv2.imencode(".png", frame)
    if not success:
        raise OSError("Cannot encode {}".format(path))
    encoded.tofile(str(path))


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    distance = json.loads((ROOT / config["distance_map"]).read_text(encoding="utf-8"))
    source = ROOT / config["source_video"]
    width, height = 640, 400
    centre = config["lane_center_x"]
    top = config["lane_half_width_at_cutoff"]
    bottom = config["lane_half_width_at_bottom"]
    edges = [centre - top, centre + top, centre - bottom, centre + bottom]
    common = dict(lane_edges=edges,
                  cutoff_color=config.get("cutoff_color_rgb"),
                  lane_line_thickness=config.get("lane_line_thickness", 1),
                  lane_line_strength=config.get("lane_line_strength"))
    scale = distance["scale_m_px"] * config["distance_scale"]
    horizon = distance["horizon_y_px"]
    cutoff = config["ignore_if_y_less_than"]
    clean_grid = zone_grid(config["clip"], width, height, scale, horizon,
                           cutoff, distances_m=[], **common)
    metric_grid = zone_grid(config["clip"], width, height, scale, horizon,
                            cutoff, distances_m=config["distance_bands_m"],
                            **common)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise OSError(source)
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    start = round(config["start_s"] * fps)
    count = round(config["seconds"] * fps)
    if not (start <= REFERENCE_FRAME < start + count):
        raise ValueError("Reference frame is outside review interval")
    capture.set(cv2.CAP_PROP_POS_FRAMES, REFERENCE_FRAME)
    ok, reference = capture.read()
    if not ok or reference.shape[:2] != (height, width):
        raise ValueError("Expected full 640 x 400 reference frame")
    write_png(OUTPUT / "road_0009_zone_clean.png", blend(reference, clean_grid))
    write_png(OUTPUT / "road_0009_zone_distances.png",
              blend(reference, metric_grid))

    temporary = OUTPUT / "road_0009_zone_distance.encoding.mp4"
    converted = OUTPUT / "road_0009_zone_distance.h264.mp4"
    final = OUTPUT / "road_0009_zone_distance.mp4"
    if temporary.exists() or converted.exists():
        raise FileExistsError("Temporary render already exists")
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        raise OSError(temporary)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    processed = 0
    try:
        while processed < count:
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Source ended during review interval")
            result = blend(frame, metric_grid)
            writer.write(result)
            processed += 1
    finally:
        capture.release()
        writer.release()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel",
                    "error", "-y", "-i", str(temporary), "-c:v", "libx264",
                    "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(converted)], check=True)
    check = cv2.VideoCapture(str(converted))
    try:
        output_frames = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
        if output_frames != count:
            raise ValueError("Output has {} frames, expected {}".format(
                output_frames, count))
    finally:
        check.release()
    os.replace(converted, final)
    temporary.unlink()
    print("Saved {} frames, {:.2f} seconds; reference frame {}".format(
        processed, processed / fps, REFERENCE_FRAME))


if __name__ == "__main__":
    main()
