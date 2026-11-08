"""Draw an illustrative perspective and distance grid on selected N6 road clips.

The grid is fixed in camera coordinates. Its distances reuse the exploratory
paint-mark fit; lane boundaries are visual guides, not measured lane detections.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "analysis/state_estimator"
DEFAULT_CLIPS = ("road_0010", "road_0011", "road_0015", "road_0016")
OUTPUT_DIR = STATE / "road_zones"
GEOMETRY = STATE / "road_0005_1107_roll_corrected.json"
DISTANCE_MAP = STATE / "road_0005_1107_y_distance_rough.json"
FONT = Path("C:/Windows/Fonts/msjh.ttc")
FONT_BOLD = Path("C:/Windows/Fonts/msjhbd.ttc")
PANEL_WIDTH = 254
DISTANCES_M = (10, 5, 3, 2)
# Estimated lane-marker positions at y=160 and y=349 in each corrected clip.
# They were placed against representative white lane markings, not detected.
LANE_EDGES = {
    "road_0010": (210, 275, -180, 520),
    "road_0011": (245, 310, 35, 550),
    "road_0015": (240, 300, -70, 560),
    "road_0016": (258, 309, -65, 635),
}

# RGB colours for the right-hand legend. OpenCV drawing uses BGR below.
MINT = (81, 224, 185)
AMBER = (255, 194, 77)
CORAL = (255, 100, 105)
GREEN = (97, 210, 133)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", nargs="+", default=DEFAULT_CLIPS,
                        help="Clip stems, e.g. road_0010 road_0016")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--preview-only", action="store_true",
                        help="Save one still per clip before rendering videos")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace videos created by a previous render")
    return parser.parse_args()


def load_settings(clip):
    if not clip.startswith("road_") or not clip[5:].isdigit():
        raise ValueError("Invalid clip stem: {}".format(clip))
    source = ROOT / "videos/openmv_n6/1107" / (clip + ".mjpeg")
    metadata_path = STATE / (clip + "_1107_tracker_distance.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return source, metadata


def zone_grid(clip, width, height, scale, horizon, cutoff, lane_edges=None,
              distances_m=None, cutoff_color=None, lane_line_thickness=1,
              lane_line_strength=None):
    """Return a static translucent grid and the y positions used by the key."""
    if lane_edges is None and (width, height) != (560, 350):
        raise ValueError("Lane guide was composed for corrected 560 x 350 video")
    if lane_edges is None and clip not in LANE_EDGES:
        raise ValueError("No lane guide for {}".format(clip))
    edges = lane_edges if lane_edges is not None else LANE_EDGES[clip]
    if len(edges) != 4:
        raise ValueError("Lane guide needs four x coordinates")
    distances = distances_m if distances_m is not None else DISTANCES_M
    positions = {metres: round(horizon + scale / metres)
                 for metres in distances
                 if cutoff < round(horizon + scale / metres) < height}
    if not positions and distances_m != []:
        raise ValueError("No distance lines remain below the don't-care boundary")

    tint = np.zeros((height, width, 3), dtype=np.uint8)
    alpha = np.zeros((height, width), dtype=np.float32)

    def lane_x(y, side, outer=False):
        fraction = (y - cutoff) / (height - 1 - cutoff)
        left_top, right_top, left_bottom, right_bottom = edges
        left = left_top + fraction * (left_bottom - left_top)
        right = right_top + fraction * (right_bottom - right_top)
        # Red always bounds precisely the central third of the yellow pair.
        if outer:
            return round(left if side < 0 else right)
        return round(left + (right - left) * (1 if side < 0 else 2) / 3)

    def fill_region(points, color, strength):
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.asarray(points, dtype=np.int32), 255)
        inside = mask > 0
        tint[inside] = color[::-1]
        alpha[inside] = strength

    top, bottom = cutoff, height - 1
    # Colour the complete road plane below the cutoff: red in the centre,
    # yellow on each side, and green beyond the outer perspective rays.
    fill_region([(0, top), (lane_x(top, -1, True), top),
                 (lane_x(bottom, -1, True), bottom), (0, bottom)], GREEN, 0.08)
    fill_region([(lane_x(top, -1, True), top), (lane_x(top, -1), top),
                 (lane_x(bottom, -1), bottom),
                 (lane_x(bottom, -1, True), bottom)], AMBER, 0.10)
    fill_region([(lane_x(top, -1), top), (lane_x(top, 1), top),
                 (lane_x(bottom, 1), bottom), (lane_x(bottom, -1), bottom)],
                CORAL, 0.14)
    fill_region([(lane_x(top, 1), top), (lane_x(top, 1, True), top),
                 (lane_x(bottom, 1, True), bottom),
                 (lane_x(bottom, 1), bottom)], AMBER, 0.10)
    fill_region([(lane_x(top, 1, True), top), (width - 1, top),
                 (width - 1, bottom), (lane_x(bottom, 1, True), bottom)],
                GREEN, 0.08)

    lines = np.zeros_like(tint)
    line_alpha = np.zeros((height, width), dtype=np.float32)

    def draw_line(p1, p2, color, thickness, strength):
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.line(mask, p1, p2, 255, thickness, cv2.LINE_AA)
        coverage = mask.astype(np.float32) / 255 * strength
        replace = coverage > line_alpha
        lines[replace] = color
        line_alpha[replace] = coverage[replace]

    for side in (-1, 1):
        draw_line((lane_x(cutoff, side, outer=True), cutoff),
                  (lane_x(height - 1, side, outer=True), height - 1),
                  AMBER[::-1], lane_line_thickness,
                  lane_line_strength if lane_line_strength is not None else 0.65)
        draw_line((lane_x(cutoff, side), cutoff),
                  (lane_x(height - 1, side), height - 1),
                  CORAL[::-1], lane_line_thickness,
                  lane_line_strength if lane_line_strength is not None else 0.70)
    boundary_rgb = cutoff_color if cutoff_color is not None else AMBER
    draw_line((0, cutoff), (width - 1, cutoff), boundary_rgb[::-1],
              2 if cutoff_color is not None else 1,
              0.86 if cutoff_color is not None else 0.62)
    for metres, y in positions.items():
        draw_line((0, y), (width - 1, y), MINT[::-1], 1, 0.46)
    return tint, alpha, lines, line_alpha, positions


def font(path, size):
    return ImageFont.truetype(str(path), size)


def panel_image(clip, metadata, positions, cutoff, height, integrated=False,
                calibration_label=None, distances_m=None,
                measurement_cutoff=None, extrapolate_distance=False):
    canvas = Image.new("RGB", (PANEL_WIDTH, height), (17, 24, 31))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((16, 15, 41, 40), radius=7, fill=(31, 50, 56))
    draw.line((22, 32, 28, 21, 35, 32), fill=MINT, width=2)
    title = "追蹤與路面分區" if integrated else "道路透視分區"
    subtitle = "相對速度：+遠離 / -接近" if integrated else "前方路面  ·  示意估計"
    draw.text((51, 15), title, font=font(FONT_BOLD, 19), fill=(239, 246, 247))
    draw.text((18, 50), subtitle, font=font(FONT, 12),
              fill=(151, 172, 178))
    if calibration_label:
        draw.text((18, 64), calibration_label, font=font(FONT, 10),
                  fill=(234, 189, 119))
    draw.line((18, 75, PANEL_WIDTH - 18, 75), fill=(46, 64, 71), width=1)
    draw.text((18, 86), "距離帶", font=font(FONT_BOLD, 12), fill=(151, 172, 178))
    distances = distances_m if distances_m is not None else DISTANCES_M
    for index, metres in enumerate(distances):
        y = 114 + index * 35
        visible = metres in positions
        colour = MINT if visible else (99, 117, 119)
        draw.line((19, y + 9, 49, y + 9), fill=colour, width=2)
        draw.ellipse((29, y + 5, 37, y + 13), fill=colour)
        draw.text((61, y - 3), "{} m".format(metres),
                  font=font(FONT_BOLD, 17),
                  fill=(230, 244, 241) if visible else (129, 146, 149))
        draw.text((157, y + 1),
                  "y = {}".format(positions[metres]) if visible else "忽略區",
                  font=font(FONT, 11), fill=(136, 159, 166))
    draw.line((18, 257, PANEL_WIDTH - 18, 257), fill=(46, 64, 71), width=1)
    for x, colour, label in ((19, CORAL, "中央"), (96, AMBER, "兩側"),
                             (173, GREEN, "外側")):
        draw.rounded_rectangle((x, 267, x + 11, 278), radius=3, fill=colour)
        draw.text((x + 16, 262), label, font=font(FONT, 11),
                  fill=(208, 220, 221))
    if extrapolate_distance:
        draw.text((18, 287), "* y < {} 外推估距  ·  待實測".format(cutoff),
                  font=font(FONT, 11), fill=(234, 189, 119))
    elif measurement_cutoff is not None and measurement_cutoff > cutoff:
        draw.text((18, 281), "y < {} 區域外".format(cutoff),
                  font=font(FONT, 11), fill=(234, 189, 119))
        draw.text((18, 296), "y < {} 不估距  ·  待實測".format(
            measurement_cutoff), font=font(FONT, 11), fill=(234, 189, 119))
    else:
        draw.text((18, 287), "y < {} 不估距  ·  尚未校正".format(cutoff),
                  font=font(FONT, 11), fill=(234, 189, 119))
    draw.line((18, 312, PANEL_WIDTH - 18, 312), fill=(46, 64, 71), width=1)
    start = metadata["approximate_start_s"]
    end = start + metadata["approximate_duration_s"]
    draw.text((18, 320), "{}   {:02.0f}–{:02.0f}s".format(clip.upper(), start, end),
              font=font(FONT, 11), fill=(151, 172, 178))
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def make_frame(frame, rotation, crop, static_grid, panel, progress):
    source_height, source_width = frame.shape[:2]
    corrected = cv2.warpAffine(frame, rotation, (source_width, source_height),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0, 0, 0))
    x, y, width, height = crop
    road = corrected[y:y + height, x:x + width].copy()
    tint, alpha, lines, line_alpha, _ = static_grid
    road = (road.astype(np.float32) * (1 - alpha[..., None]) +
            tint.astype(np.float32) * alpha[..., None]).astype(np.uint8)
    road = (road.astype(np.float32) * (1 - line_alpha[..., None]) +
            lines.astype(np.float32) * line_alpha[..., None]).astype(np.uint8)
    canvas = np.concatenate((road, panel), axis=1)
    panel_width = panel.shape[1]
    cv2.rectangle(canvas, (width + 18, height - 7),
                  (width + panel_width - 18, height - 5), (61, 71, 67), -1)
    bar_width = round((panel_width - 36) * progress)
    if bar_width:
        cv2.rectangle(canvas, (width + 18, height - 7),
                      (width + 18 + bar_width, height - 5), MINT[::-1], -1)
    return canvas


def render_clip(clip, args, geometry, distance_map):
    source, metadata = load_settings(clip)
    width, height = metadata["output_size_wh"]
    crop = geometry["crop_xywh_in_rotated_image"]
    if (width, height) != tuple(crop[2:]):
        raise ValueError("Output size differs from camera geometry")
    cutoff = distance_map["ignore_if_y_less_than"]
    scale = distance_map["scale_m_px"] * metadata["distance_scale"]
    horizon = distance_map["horizon_y_px"]
    grid = zone_grid(clip, width, height, scale, horizon, cutoff)
    panel = panel_image(clip, metadata, grid[-1], cutoff, height)
    rotation = cv2.getRotationMatrix2D(tuple(geometry["rotation_centre_xy"]),
                                       geometry["rotation_ccw_degrees"], 1.0)
    start = metadata["start_frame"]
    count = metadata["processed_frames"]
    preview_frame = 0 if clip == "road_0016" else count // 2
    output = args.output_dir / (clip + "_1107_road_zones.mp4")
    preview = output.with_name(output.stem + "_preview.jpg")
    if not args.preview_only and output.exists() and not args.overwrite:
        raise FileExistsError(output)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise OSError("Cannot open {}".format(source))
    writer = None
    encoded = output.with_name(output.stem + ".encoding.mp4")
    converted = output.with_name(output.stem + ".h264.mp4")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if abs(fps - metadata["source_fps_metadata"]) > 0.01:
            raise ValueError("Source FPS changed for {}".format(clip))
        if (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (
                    geometry["source_width"], geometry["source_height"]):
            raise ValueError("Source size changed for {}".format(clip))
        for _ in range(start):
            if not capture.grab():
                raise ValueError("Source ends before selected interval")
        if not args.preview_only:
            if encoded.exists() or converted.exists():
                raise FileExistsError("Temporary output exists for {}".format(clip))
            writer = cv2.VideoWriter(str(encoded), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (width + PANEL_WIDTH, height))
            if not writer.isOpened():
                raise OSError("Cannot write {}".format(encoded))
        rendered = 0
        while rendered < count:
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Source ends inside selected interval")
            result = make_frame(frame, rotation, crop, grid, panel,
                                (rendered + 1) / count)
            if rendered == preview_frame:
                success, data = cv2.imencode(".jpg", result,
                                             [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not success:
                    raise OSError("Cannot save {}".format(preview))
                preview.write_bytes(data.tobytes())
            if writer is not None:
                writer.write(result)
            rendered += 1
            if args.preview_only and rendered > preview_frame:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if args.preview_only:
        print("Preview: {}".format(preview), flush=True)
        return
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel",
                    "error", "-y", "-i", str(encoded), "-c:v", "libx264", "-preset",
                    "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags",
                    "+faststart", str(converted)], check=True)
    check = cv2.VideoCapture(str(converted))
    try:
        verified = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
        if verified != count:
            raise ValueError("{}: got {} frames, expected {}".format(
                clip, verified, count))
    finally:
        check.release()
    os.replace(converted, output)
    encoded.unlink()
    print("Saved {} ({} frames, {:.1f} s)".format(output, count, count / fps),
          flush=True)


def write_overview(clips, output_dir):
    if len(clips) < 2:
        return
    previews = [Image.open(output_dir / (clip + "_1107_road_zones_preview.jpg"))
                for clip in clips]
    width, height = previews[0].size
    columns = 2
    rows = (len(previews) + columns - 1) // columns
    overview = Image.new("RGB", (width * columns, height * rows), (17, 24, 31))
    for index, preview in enumerate(previews):
        overview.paste(preview, ((index % columns) * width,
                                 (index // columns) * height))
        preview.close()
    overview.save(output_dir / "road_zones_overview.jpg", quality=91)


def main():
    args = arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    geometry = json.loads(GEOMETRY.read_text(encoding="utf-8"))
    distance_map = json.loads(DISTANCE_MAP.read_text(encoding="utf-8"))
    for clip in args.clips:
        render_clip(clip, args, geometry, distance_map)
    write_overview(args.clips, args.output_dir)


if __name__ == "__main__":
    main()
