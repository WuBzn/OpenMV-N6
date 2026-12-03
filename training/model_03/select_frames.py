"""Pick the model_03 frames from the N6 road recordings.

    python -B select_frames.py

Each clip is sampled every STEP_S seconds (by t_ms, or the AVI frame rate for
the 1106-1108 clips that have no frames.csv). A sample that looks like the last
kept one (mean grey difference under SAME on an 80x50 thumbnail) is skipped,
so stops at lights and parked tests give only a few frames.

Test trips are whole trips that never go into training. In the training pool
every VAL_EVERY-th clip goes to val, so val frames come from other minutes than
the train frames. The old 548 labelled images go into train as old_*.

Writes dataset/images/{train,val,test}/*.jpg (the MJPEG's own JPEG bytes, not
re-encoded), dataset/labels/train/old_*.txt, dataset/manifest.csv and
dataset/data.yaml. New frames have no labels yet: autolabel.py makes them.
"""
import csv
import re
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
VIDEOS = REPO / "videos" / "openmv_n6"
OLD_ZIP = REPO / "training" / "model_02_256" / "data.zip"
OUT = HERE / "dataset"
NAMES = ("bicycle", "bus", "car", "motorcycle", "person", "truck")

PARKING = "1121_m4_ttc_parkinglot_test/"
TRIPS = (  # (folder under videos/openmv_n6, clips (None = all), pool)
    ("1106", None, "train"),
    ("1107", None, "train"),
    ("1108", None, "train"),
    ("1119_m0_recorder_192", None, "train"),
    ("1119_m0_recorder_256", None, "train"),
    ("1121_m2_tracker_192", None, "train"),
    ("1121_m4_ttc_256", None, "train"),
    (PARKING + "6m_car_stationary", None, "train"),
    (PARKING + "7m_motorbike_stationary", None, "train"),
    (PARKING + "car_approach", None, "train"),
    (PARKING + "motorbike_approach", None, "train"),
    (PARKING + "motorbike_approach_motion", None, "train"),
    ("1204_m1_recorder_256", range(1, 17), "train"),
    ("1121_m2_tracker_256", None, "test"),
    ("1130_m6_warning_256", None, "test"),
    ("1204_m1_recorder_256", range(17, 21), "test"),
)
STEP_S = {"train": 1.0, "test": 3.0}
SAME = 6.0
VAL_EVERY = 7


def clips(folder):
    for path in sorted(folder.glob("road_*.mjpeg")):
        yield int(re.match(r"road_(\d{4})", path.name).group(1)), path


def frame_times(folder, clip, mjpeg, count):
    frames = folder / ("road_%04d_frames.csv" % clip)
    if frames.exists():
        return [int(row["t_ms"]) / 1000.0 for row in csv.DictReader(open(frames))]
    fps = cv2.VideoCapture(str(mjpeg)).get(cv2.CAP_PROP_FPS)
    return [i / fps for i in range(count)]


def thumb(jpeg):
    grey = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return cv2.resize(grey, (80, 50), interpolation=cv2.INTER_AREA).astype(np.float32)


def pick(folder, clip, mjpeg, step):
    """(frame, t_s, jpeg bytes) of the kept samples."""
    data = mjpeg.read_bytes()
    starts = [m.start() for m in re.finditer(b"\xff\xd8\xff", data)]
    ends = starts[1:] + [len(data)]
    times = frame_times(folder, clip, mjpeg, len(starts))
    last, next_t = None, times[0]
    for i in range(min(len(starts), len(times))):
        if times[i] < next_t:
            continue
        next_t = times[i] + step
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
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    rows, train_clips = [], 0
    for folder_name, wanted, pool in TRIPS:
        folder = VIDEOS / folder_name
        tag = folder_name.replace("/", "-")
        for clip, mjpeg in clips(folder):
            if wanted is not None and clip not in wanted:
                continue
            split = pool
            if pool == "train":
                train_clips += 1
                if train_clips % VAL_EVERY == 0:
                    split = "val"
            kept = 0
            for frame, t_s, jpeg in pick(folder, clip, mjpeg, STEP_S[pool]):
                name = "%s_c%02d_f%04d.jpg" % (tag, clip, frame)
                (OUT / "images" / split / name).write_bytes(jpeg)
                rows.append((name, split, folder_name, clip, frame, "%.3f" % t_s))
                kept += 1
            print("%-50s c%02d %-5s %4d" % (folder_name, clip, split, kept))

    with zipfile.ZipFile(OLD_ZIP) as old:
        for member in old.namelist():
            path = Path(member)
            if path.parent.name not in ("images", "labels") or not path.suffix:
                continue
            dest = OUT / path.parent.name / "train" / ("old_" + path.name)
            with old.open(member) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if path.parent.name == "images":
                rows.append((dest.name, "train", "old_548", "", "", ""))

    with open(OUT / "manifest.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("image", "split", "source", "clip", "frame", "t_s"))
        writer.writerows(rows)
    (OUT / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join("  %d: %s\n" % item for item in enumerate(NAMES)))

    counts = {}
    for row in rows:
        key = (row[1], "old" if row[2] == "old_548" else "new")
        counts[key] = counts.get(key, 0) + 1
    print(counts)


if __name__ == "__main__":
    main()
