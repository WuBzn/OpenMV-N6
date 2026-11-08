"""Extract time-labelled contact sheets from the 1108 road_0009 replay."""

from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[4]
VIDEO = ROOT / "analysis/state_estimator/1108_review/road_0009_zone/road_0009_1108_15_60_tracker_zones_state.mp4"
OUT = Path(__file__).resolve().parent
SOURCE_FPS = 10.782
SOURCE_START_FRAME = 162
TIMES = [
    15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 20.5,
    21, 21.5, 22, 22.5, 23, 23.5, 24, 24.5, 25,
    43.5, 44, 44.5, 45, 45.5, 46,
]
LATE_TIMES = [float(t) for t in range(25, 60)]
INSPECT_TIMES = (15.5, 17.0, 20.0, 22.0, 22.5, 43.5, 44.5, 46.0)


def make_sheet(times, filename):
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError("Could not read replay video")
    cell_w, cell_h = 402, 225
    columns = 4
    rows = (len(times) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "#101820")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 19)
    for i, source_time in enumerate(times):
        source_frame = round(source_time * SOURCE_FPS)
        video_frame = source_frame - SOURCE_START_FRAME
        cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame)
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        thumb = Image.fromarray(frame).resize((cell_w, 200))
        x, y = (i % columns) * cell_w, (i // columns) * cell_h
        sheet.paste(thumb, (x, y + 25))
        draw.text((x + 8, y + 2), f"{source_time:.1f} s | frame {source_frame}",
                  fill="white", font=font)
    cap.release()
    output = OUT / filename
    sheet.save(output, quality=92)
    print(output)


def main():
    make_sheet(TIMES, "candidate_contact_sheet.jpg")
    make_sheet(LATE_TIMES, "candidate_contact_sheet_late.jpg")
    cap = cv2.VideoCapture(str(VIDEO))
    for source_time in INSPECT_TIMES:
        source_frame = round(source_time * SOURCE_FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame - SOURCE_START_FRAME)
        ok, frame = cap.read()
        if ok:
            rgb = cv2.cvtColor(frame[:, :640], cv2.COLOR_BGR2RGB)
            Image.fromarray(rgb).save(OUT / f"inspect_{source_frame:04d}.png")
    cap.release()


if __name__ == "__main__":
    main()
