"""Draw the board's logged detections onto an M0 trip's video.

Usage:
    python code/M7/render_trip_video.py <fcw_trip folder> [--out DIR]
        [--clips 1 2] [--min-score 0.5] [--no-info]

For each road_NNNN.mjpeg with a road_NNNN_frames.csv, writes
<out>/road_NNNN_boxes.mp4 (H.264, plays in a browser). Frame N of the MJPEG
gets the road_NNNN_detections.csv rows whose frame is N, exactly as the board
logged them (camera pixels, after Soft-NMS), and a line with the board's FPS
for that frame (from t_ms), frame/total, model_max_score and the box count.
Works for trips from
m0_recorder.py, m0_recorder_192.py and m0_recorder_256.py. --out defaults to <trip>/render.

Frames are read straight from the AVI chunks, so a clip whose MJPEG was never
closed (power cut) still renders up to its last complete frame. The MP4 plays
at the clip's mean FPS from t_ms; the overlay shows the board's own t_ms.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_log_replay  # noqa: E402  (also puts code/M0 on sys.path)

DEFAULT_LABELS = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
# BGR versions of the board's overlay colors, in LABELS order.
COLORS = ((0, 0, 255), (0, 128, 255), (255, 255, 0),
          (255, 0, 255), (0, 255, 0), (0, 255, 255))
FONT = cv2.FONT_HERSHEY_SIMPLEX
DEFAULT_FPS = 10.0  # Only when a clip has fewer than two logged frames.


def mjpeg_frames(path):
    """JPEG bytes of every complete video chunk in an OpenMV MJPEG (AVI) file.

    Walks the chunks after "movi" in order and stops at the index (idx1),
    at bytes that are not a chunk header, or at a chunk cut short.
    """
    data = Path(path).read_bytes()
    movi = data.find(b"movi")
    if data[:4] != b"RIFF" or movi < 0:
        raise ValueError("%s is not an AVI (MJPEG) file" % path)
    frames, pos = [], movi + 4
    while pos + 8 <= len(data):
        fourcc = data[pos:pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        end = pos + 8 + size
        if fourcc == b"idx1" or not fourcc.isalnum() or end > len(data):
            break
        if fourcc[2:] in (b"dc", b"db"):
            frames.append(data[pos + 8:end])
        pos = end + (size & 1)  # Chunks are padded to an even size.
    return frames


def labels_from(meta):
    labels = meta.get("labels") or (meta.get("tracker") or {}).get("labels")
    return tuple(labels) if labels else DEFAULT_LABELS


def put_label(image, text, x, y, color, scale=0.5):
    """Text on a filled box whose bottom-left corner is (x, y)."""
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    x, y = max(0, x), max(h + base, y)
    cv2.rectangle(image, (x, y - h - base), (x + w, y), color, -1)
    ink = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
    cv2.putText(image, text, (x, y - base), FONT, scale, ink, 1, cv2.LINE_AA)


def draw_detections(image, detections, labels, min_score=0.0):
    """Draw (class_id, score, (x, y, w, h)) boxes; returns how many were drawn."""
    drawn = 0
    for class_id, score, (x, y, w, h) in detections:
        if score < min_score:
            continue
        color = COLORS[class_id % len(COLORS)]
        x1, y1 = int(round(x)), int(round(y))
        x2, y2 = int(round(x + w)), int(round(y + h))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        name = labels[class_id] if 0 <= class_id < len(labels) else str(class_id)
        put_label(image, "%s %.2f" % (name, score), x1, y1 - 2, color)
        drawn += 1
    return drawn


def frame_fps(times_ms):
    """Board FPS of each frame: 1000 / ms since the previous logged frame.

    times_ms maps frame -> t_ms. The first frame uses the gap to the next one.
    Frames without a usable gap get None.
    """
    frames = sorted(times_ms)
    fps = {}
    for i, frame in enumerate(frames):
        other = frames[i - 1] if i else (frames[1] if len(frames) > 1 else None)
        gap = abs(times_ms[frame] - times_ms[other]) if other is not None else 0
        fps[frame] = 1000.0 / gap if gap > 0 else None
    return fps


def info_text(frame, total, row, count, fps=None):
    if row is None:
        return "frame %d/%d: not in the log" % (frame, total)
    parts = ["FPS %.1f" % fps if fps else "FPS -", "frame %d/%d" % (frame, total)]
    score = row.get("model_max_score")
    if score:
        parts.append("max score %.3f" % float(score))
    parts.append("boxes %d" % count)
    return "  ".join(parts)


def render_clip(prefix, out_path, labels=DEFAULT_LABELS, min_score=0.0, info=True):
    """Write one clip's MP4; returns frame and box counts."""
    clip = Path(prefix).name
    rows, detections, _ = check_log_replay.load_clip(prefix)
    rows_by_frame = {int(row["frame"]): row for row in rows}
    fps_by_frame = frame_fps({f: int(row["t_ms"]) for f, row in rows_by_frame.items()})
    detections = detections or {}
    jpegs = mjpeg_frames(prefix + ".mjpeg")
    if not jpegs:
        raise ValueError("%s.mjpeg has no complete frames" % prefix)
    fps = check_log_replay.rate_hz([int(row["t_ms"]) for row in rows]) or DEFAULT_FPS
    first = cv2.imdecode(np.frombuffer(jpegs[0], np.uint8), cv2.IMREAD_COLOR)
    height, width = first.shape[:2]

    writer = imageio_ffmpeg.write_frames(
        str(out_path), (width, height), fps=fps, codec="libx264",
        pix_fmt_out="yuv420p", quality=None, macro_block_size=1,
        ffmpeg_log_level="error",
        output_params=["-crf", "20", "-preset", "veryfast", "-movflags", "+faststart"])
    writer.send(None)
    boxes = bad_frames = 0
    try:
        for index, jpeg in enumerate(jpegs):
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (height, width):
                bad_frames += 1
                image = np.zeros((height, width, 3), np.uint8)
            count = draw_detections(image, detections.get(index, ()), labels, min_score)
            boxes += count
            if info:
                put_label(image, info_text(index, len(jpegs), rows_by_frame.get(index), count,
                                           fps_by_frame.get(index)),
                          0, 18, (40, 40, 40))
            writer.send(np.ascontiguousarray(image[:, :, ::-1]).tobytes())
    finally:
        writer.close()
    return {"clip": clip, "video_frames": len(jpegs), "logged_frames": len(rows),
            "fps": fps, "boxes": boxes, "bad_frames": bad_frames, "out": Path(out_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trip", type=Path, help="fcw_trip_NNN folder copied from the microSD")
    parser.add_argument("--out", type=Path, help="output folder (default: <trip>/render)")
    parser.add_argument("--clips", type=int, nargs="+", help="clip numbers, e.g. 1 2")
    parser.add_argument("--min-score", type=float, default=0.0,
                        help="draw only boxes with at least this score (default: all logged)")
    parser.add_argument("--no-info", action="store_true", help="leave out the text line")
    args = parser.parse_args(argv)

    meta_path = args.trip / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    labels = labels_from(meta)
    videos = sorted(args.trip.glob("road_*.mjpeg"))
    if args.clips:
        videos = [v for v in videos if int(v.stem.split("_")[1]) in args.clips]
    if not videos:
        print("No road_*.mjpeg to render in %s" % args.trip)
        return 1
    out = args.out or args.trip / "render"
    out.mkdir(parents=True, exist_ok=True)
    print("%s: model %s, %d clips -> %s" % (args.trip.name, meta.get("model"), len(videos), out))
    for video in videos:
        prefix = str(video.with_suffix(""))
        if not Path(prefix + "_frames.csv").exists():
            print("  %s: no _frames.csv, skipped" % video.stem)
            continue
        result = render_clip(prefix, out / (video.stem + "_boxes.mp4"), labels,
                             args.min_score, not args.no_info)
        print("  %s: %d frames (%d logged), %.1f fps, %d boxes -> %s" % (
            result["clip"], result["video_frames"], result["logged_frames"],
            result["fps"], result["boxes"], result["out"].name))
        if result["video_frames"] != result["logged_frames"]:
            print("    note: the MJPEG and _frames.csv have different frame counts "
                  "(normal after a power cut); frames without a log row are marked")
        if result["bad_frames"]:
            print("    note: %d frames could not be decoded (drawn black)" % result["bad_frames"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
