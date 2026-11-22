"""M0 replay: clip summary and MP4 video of a trip folder.

Usage:
    python "code/M7 Replay/m0_recorder_replay.py" <trip folder> [--clips 1 2] [--no-video]

For trips from m0_recorder.py (works for every recorder's trip). Prints per
clip the frame count, FPS (from t_ms), mean stage times and IMU, and writes
<trip>/render/road_NNNN.mp4 (H.264) with a line showing the board's FPS, the
frame index and pitch/roll. Frames are read straight from the AVI chunks, so a
clip whose MJPEG was never closed (power cut) still renders up to its last
complete frame. A video recorded smaller than the camera frame (m4_ttc_256.py
records at half size) is scaled up to it, so overlays use camera pixels.
m1_recorder_replay.py and m2_tracker_replay.py build on this file.
"""

import argparse
import csv
import json
from pathlib import Path
import struct
import sys

import cv2
import imageio_ffmpeg
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
DEFAULT_FPS = 10.0  # Only for a clip with fewer than two logged frames.
INFO_COLOR = (40, 40, 40)


def read_rows(path):
    """CSV rows as dicts; a row cut short (by a power loss) is dropped."""
    lines = Path(path).read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()  # The last write stopped before its newline.
    return [row for row in csv.DictReader(lines)
            if None not in row and None not in row.values()]


def rate_hz(times_ms):
    span = times_ms[-1] - times_ms[0] if len(times_ms) > 1 else 0
    return (len(times_ms) - 1) * 1000.0 / span if span else None


def mjpeg_frames(path):
    """JPEG bytes of every complete video chunk in an OpenMV MJPEG (AVI) file.

    Walks the chunks after "movi" in order and stops at the index (idx1), at
    bytes that are not a chunk header, or at a chunk cut short.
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


def put_label(image, text, x, y, color, scale=0.5):
    """Text on a filled box whose bottom-left corner is (x, y)."""
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    x, y = max(0, x), max(h + base, y)
    cv2.rectangle(image, (x, y - h - base), (x + w, y), color, -1)
    ink = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
    cv2.putText(image, text, (x, y - base), FONT, scale, ink, 1, cv2.LINE_AA)


def parse_args(description, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("trip", type=Path, help="trip folder copied from the microSD, e.g. m1_recorder_256_trip_01")
    parser.add_argument("--clips", type=int, nargs="+", help="clip numbers, e.g. 1 2")
    parser.add_argument("--no-video", action="store_true", help="print the summary only")
    return parser.parse_args(argv)


def load_meta(trip):
    path = Path(trip) / "meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def frame_size(meta):
    """(width, height) of the camera frame: the pixels of every logged box."""
    return meta.get("frame_width", 640), meta.get("frame_height", 400)


def clip_prefixes(trip):
    """road_NNNN path prefixes (without suffix) that have a _frames.csv, in order."""
    return sorted(str(path)[:-len("_frames.csv")]
                  for path in Path(trip).glob("road_*_frames.csv"))


def clip_number(prefix):
    return int(Path(prefix).name.split("_")[1])


def summary(prefix, frames):
    """Frames, FPS, mean stage times and IMU of one clip, as one line."""
    stages = []
    for column in (frames[0] if frames else ()):
        if column.startswith("stage_ms_"):
            values = [float(row[column]) for row in frames if row[column]]
            if values:
                stages.append("%s %.1f" % (column[len("stage_ms_"):],
                                           sum(values) / len(values)))
    fps = rate_hz([int(row["t_ms"]) for row in frames])
    text = "%s: %d frames, %s, stage ms: %s, gyro %s" % (
        Path(prefix).name, len(frames), "%.2f fps" % fps if fps else "fps n/a",
        " ".join(stages), "yes" if any(row["gyro_x_dps"] for row in frames) else "no")
    if Path(prefix + "_imu.csv").exists():
        times = [int(row["t_ms"]) for row in read_rows(prefix + "_imu.csv")]
        if len(times) > 1:
            text += ", imu %.1f Hz (max gap %d ms)" % (
                rate_hz(times), max(b - a for a, b in zip(times, times[1:])))
    return text


def render(prefix, out_path, frames, draw, size):
    """Write one clip's MP4; returns the number of video frames.

    size is frame_size(meta): the MP4 has the camera's size, and video frames
    recorded smaller are scaled up to it. draw(image, frame) draws the overlay
    of MJPEG frame `frame` (its index in the clip) in camera pixels and returns
    text for the info line, or None.
    """
    jpegs = mjpeg_frames(prefix + ".mjpeg")
    if not jpegs:
        raise ValueError("%s.mjpeg has no complete frames" % prefix)
    times = {int(row["frame"]): int(row["t_ms"]) for row in frames}
    fps = rate_hz(sorted(times.values())) or DEFAULT_FPS
    width, height = size
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(out_path), (width, height), fps=fps, codec="libx264",
        pix_fmt_out="yuv420p", quality=None, macro_block_size=1,
        ffmpeg_log_level="error",
        output_params=["-crf", "20", "-preset", "veryfast", "-movflags", "+faststart"])
    writer.send(None)
    try:
        for index, jpeg in enumerate(jpegs):
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                image = np.zeros((height, width, 3), np.uint8)  # Undecodable frame.
            elif image.shape[:2] != (height, width):
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            gap = (times[index] - times[index - 1]
                   if index in times and index - 1 in times else 0)
            info = ["FPS %.1f" % (1000.0 / gap) if gap > 0 else "FPS -",
                    "frame %d/%d" % (index, len(jpegs))]
            if index not in times:
                info.append("not in the log")
            text = draw(image, index)
            if text:
                info.append(text)
            put_label(image, "  ".join(info), 0, 18, INFO_COLOR)
            writer.send(np.ascontiguousarray(image[:, :, ::-1]).tobytes())
    finally:
        writer.close()
    return len(jpegs)


def main(argv=None):
    args = parse_args(__doc__.splitlines()[0], argv)
    meta = load_meta(args.trip)
    print("%s: %s" % (args.trip.name, meta.get("recorder", "unknown recorder")))
    for prefix in clip_prefixes(args.trip):
        if args.clips and clip_number(prefix) not in args.clips:
            continue
        frames = read_rows(prefix + "_frames.csv")
        print("  " + summary(prefix, frames))
        if args.no_video:
            continue
        rows = {int(row["frame"]): row for row in frames}

        def draw(image, frame):
            row = rows.get(frame)
            return row and "pitch %s roll %s" % (row["pitch_deg"], row["roll_deg"])

        out = args.trip / "render" / (Path(prefix).name + ".mp4")
        count = render(prefix, out, frames, draw, frame_size(meta))
        print("    %d video frames -> %s" % (count, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
