"""Convert raw recordings under videos/ into browser-playable MP4 files.

Run from anywhere with: python code/laptop/convert_videos_to_mp4.py
Original .mjpeg, .TS, and .NMEA files are retained. Existing MP4 files are skipped.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import uuid

import imageio_ffmpeg


VIDEOS = Path(__file__).resolve().parents[2] / "videos"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def convert(source):
    target = source.with_suffix(".mp4")
    if target.exists():
        return source, "skipped", ""

    temporary = target.with_name(f".{target.stem}.{uuid.uuid4().hex}.tmp.mp4")
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(source)]
    if source.suffix.lower() == ".mjpeg":
        command += ["-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-pix_fmt", "yuv420p"]
    else:
        command += ["-map", "0:v:0", "-map", "0:a?", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "128k"]
    command += ["-movflags", "+faststart", "-y", str(temporary)]

    try:
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
        if result.returncode != 0 or not temporary.exists() or temporary.stat().st_size == 0:
            return source, "failed", result.stderr[-2000:]
        temporary.replace(target)
        return source, "converted", ""
    except Exception as error:
        return source, "failed", str(error)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    sources = sorted(path for path in VIDEOS.rglob("*")
                     if path.is_file() and path.suffix.lower() in {".mjpeg", ".ts"})
    counts = {"converted": 0, "skipped": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed(pool.submit(convert, source) for source in sources):
            source, status, detail = future.result()
            counts[status] += 1
            print(f"[{sum(counts.values())}/{len(sources)}] {status}: {source.relative_to(VIDEOS)}", flush=True)
            if detail:
                print(detail, file=sys.stderr, flush=True)
    print(counts, flush=True)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
