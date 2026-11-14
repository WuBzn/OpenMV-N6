"""Rotate an OpenMV recording around its image centre without resizing it."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True,
                        help="Approximate source start time in seconds")
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--angle-ccw", type=float, required=True,
                        help="Positive degrees rotate the image counterclockwise")
    parser.add_argument("--crop-borders", action="store_true",
                        help="Centre-crop the valid image area without resizing")
    return parser.parse_args()


def valid_centre_crop(width, height, transform):
    """Find the largest even-sized, source-aspect crop with no black pixels."""
    rotation = math.atan2(transform[0, 1], transform[0, 0])
    cosine, sine = abs(math.cos(rotation)), abs(math.sin(rotation))
    aspect = width / height
    half_height = min((width / 2) / (aspect * cosine + sine),
                      (height / 2) / (aspect * sine + cosine))
    divisor = math.gcd(width, height)
    unit_width, unit_height = width // divisor, height // divisor
    scale = min(divisor, int((2 * half_height) // unit_height))
    mask = cv2.warpAffine(
        np.full((height, width), 255, dtype=np.uint8),
        transform, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    while scale > 0:
        crop_width, crop_height = unit_width * scale, unit_height * scale
        x = (width - crop_width) // 2
        y = (height - crop_height) // 2
        if crop_width % 2 == 0 and crop_height % 2 == 0 and \
                mask[y:y + crop_height, x:x + crop_width].min() == 255:
            return x, y, crop_width, crop_height
        scale -= 1
    raise ValueError("No border-free centre crop found")


def main():
    args = arguments()
    if args.start < 0 or args.seconds <= 0 or args.output.suffix.lower() != ".mp4":
        raise ValueError("Invalid time interval or output format")
    output = args.output.resolve()
    metadata_path = output.with_suffix(".json")
    encoded = output.with_name(output.stem + ".encoding.mp4")
    converted = output.with_name(output.stem + ".h264.mp4")
    for path in (output, metadata_path, encoded, converted):
        if path.exists():
            raise FileExistsError(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise OSError("Cannot open {}".format(args.video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Invalid source video metadata")

    start_frame = round(args.start * fps)
    requested_frames = round(args.seconds * fps)
    centre = ((width - 1) / 2, (height - 1) / 2)
    transform = cv2.getRotationMatrix2D(centre, args.angle_ccw, 1.0)
    crop = (valid_centre_crop(width, height, transform) if args.crop_borders
            else (0, 0, width, height))
    crop_x, crop_y, crop_width, crop_height = crop
    output_transform = transform.copy()
    output_transform[0, 2] -= crop_x
    output_transform[1, 2] -= crop_y
    inverse = cv2.invertAffineTransform(output_transform)
    writer = cv2.VideoWriter(str(encoded), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (crop_width, crop_height))
    if not writer.isOpened():
        capture.release()
        raise OSError("Cannot write {}".format(encoded))
    processed = 0
    try:
        # OpenCV seeking is inaccurate for these MJPEG files.
        for _ in range(start_frame):
            if not capture.read()[0]:
                raise ValueError("Start time is past the recording")
        while processed < requested_frames:
            ok, frame = capture.read()
            if not ok:
                break
            corrected = cv2.warpAffine(
                frame, transform, (width, height), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            writer.write(corrected[crop_y:crop_y + crop_height,
                                   crop_x:crop_x + crop_width])
            processed += 1
    finally:
        capture.release()
        writer.release()
    if processed == 0:
        raise ValueError("No frames were processed")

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
        raise ValueError("Output has {} frames; expected {}".format(
            verified, processed))
    os.replace(converted, output)
    encoded.unlink()
    metadata = {
        "source_video": str(args.video.resolve()),
        "output_video": str(output),
        "source_fps_metadata": fps,
        "start_frame": start_frame,
        "processed_frames": processed,
        "approximate_start_s": start_frame / fps,
        "approximate_duration_s": processed / fps,
        "source_width": width,
        "source_height": height,
        "output_width": crop_width,
        "output_height": crop_height,
        "rotation_ccw_degrees": args.angle_ccw,
        "rotation_centre_xy": centre,
        "crop_xywh_in_rotated_image": crop,
        "source_to_output_affine_2x3": output_transform.tolist(),
        "output_to_source_affine_2x3": inverse.tolist(),
        "border": "none after centre crop" if args.crop_borders else "constant black",
        "resized": False,
        "note": "Image roll correction only; camera pitch and ground-plane scale are not calibrated.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n",
                             encoding="utf-8")
    print("Saved {}: {} frames ({:.2f} s)".format(
        output, processed, processed / fps))
    print("Transform metadata: {}".format(metadata_path))


if __name__ == "__main__":
    main()
