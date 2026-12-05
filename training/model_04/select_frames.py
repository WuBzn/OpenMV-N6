"""Build model_04's dataset: model_03's dataset plus the frames of the new trips.

    python -B select_frames.py         build dataset/ and to_workstation.zip
    python -B select_frames.py --zip   rewrite only the zip (after a script change)

Copies ../model_03/dataset (images, labels, teacher, reviewed.txt, manifest.csv,
data.yaml) to dataset/, then samples each clip of NEW_TRIPS like model_03 did:
every STEP_S seconds by t_ms, skipping a sample that looks like the last kept
one (mean grey difference under SAME on an 80x50 thumbnail). Every VAL_EVERY-th
new clip goes to val. The test set is model_03's, unchanged, so model_03 and
model_04 are scored on the same reviewed images.

Also writes to_workstation.zip: the new images plus every text file of the
dataset (labels, teacher, reviewed.txt, manifest.csv, data.yaml) and the scripts,
for a workstation that already has model_03's images (README.md, step 1).
"""
import csv
import re
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
VIDEOS = REPO / "videos" / "openmv_n6"
OLD = HERE.parent / "model_03" / "dataset"
OUT = HERE / "dataset"
ZIP = HERE / "to_workstation.zip"
SCRIPTS = ("README.md", "select_frames.py", "autolabel.py", "label_studio.py", "start_label_studio.ps1")

# 1205 clips 19-20: the mount drooped and the camera was being adjusted.
NEW_TRIPS = (("1205_m1_recorder_256", set(range(1, 56)) - {19, 20}),)
STEP_S = 1.0
SAME = 6.0
VAL_EVERY = 7


def clips(folder):
    for path in sorted(folder.glob("road_*.mjpeg")):
        yield int(re.match(r"road_(\d{4})", path.name).group(1)), path


def thumb(jpeg):
    grey = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return cv2.resize(grey, (80, 50), interpolation=cv2.INTER_AREA).astype(np.float32)


def pick(folder, clip, mjpeg):
    """(frame, t_s, jpeg bytes) of the kept samples."""
    data = mjpeg.read_bytes()
    starts = [m.start() for m in re.finditer(b"\xff\xd8\xff", data)]
    ends = starts[1:] + [len(data)]
    times = [int(row["t_ms"]) / 1000.0 for row in csv.DictReader(open(folder / ("road_%04d_frames.csv" % clip)))]
    last, next_t = None, times[0]
    for i in range(min(len(starts), len(times))):
        if times[i] < next_t:
            continue
        next_t = times[i] + STEP_S
        # Cut at the JPEG's end marker: AVI chunk headers (and the index after
        # the last frame) follow it in the MJPEG file.
        jpeg = data[starts[i]:data.rfind(b"\xff\xd9", starts[i], ends[i]) + 2]
        small = thumb(jpeg)
        if last is not None and np.abs(small - last).mean() < SAME:
            continue
        last = small
        yield i, times[i], jpeg


def main():
    if OUT.exists():
        raise SystemExit("%s exists; delete it to rebuild" % OUT)
    for sub in ("images", "labels", "teacher"):
        shutil.copytree(OLD / sub, OUT / sub, ignore=shutil.ignore_patterns("*.cache"))
    for name in ("reviewed.txt", "manifest.csv", "data.yaml"):
        shutil.copyfile(OLD / name, OUT / name)

    rows, new_clips = [], 0
    for folder_name, wanted in NEW_TRIPS:
        folder = VIDEOS / folder_name
        for clip, mjpeg in clips(folder):
            if clip not in wanted:
                continue
            new_clips += 1
            split = "val" if new_clips % VAL_EVERY == 0 else "train"
            kept = 0
            for frame, t_s, jpeg in pick(folder, clip, mjpeg):
                name = "%s_c%02d_f%04d.jpg" % (folder_name, clip, frame)
                (OUT / "images" / split / name).write_bytes(jpeg)
                rows.append((name, split, folder_name, clip, frame, "%.3f" % t_s))
                kept += 1
            print("%-30s c%02d %-5s %4d" % (folder_name, clip, split, kept))

    with open(OUT / "manifest.csv", "a", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    counts = {}
    for row in rows:
        counts[row[1]] = counts.get(row[1], 0) + 1
    print("new frames:", counts)
    pack()


def pack():
    new = {name for name, _ in NEW_TRIPS}
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:
        for row in csv.DictReader(open(OUT / "manifest.csv")):
            if row["source"] in new:
                z.write(OUT / "images" / row["split"] / row["image"],
                        "dataset/images/%s/%s" % (row["split"], row["image"]))
        for path in sorted(OUT.rglob("*")):
            if path.suffix in (".txt", ".csv", ".yaml") and path.is_file():
                z.write(path, path.relative_to(HERE).as_posix())
        for name in SCRIPTS:
            z.write(HERE / name, name)
    print("%s: %.0f MB" % (ZIP.name, ZIP.stat().st_size / 1e6))


if __name__ == "__main__":
    pack() if sys.argv[1:] == ["--zip"] else main()
