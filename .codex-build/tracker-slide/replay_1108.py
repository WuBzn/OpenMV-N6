"""Collect paired raw and Kalman boxes from the existing 1108 road_0009 replay."""
import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import cv2
from ultralytics import YOLO

root = Path.cwd()
replay_path = root / 'analysis/1106_tracker_test/n6_replay/replay_n6_mjpeg.py'
spec = importlib.util.spec_from_file_location('replay_n6_mjpeg', replay_path)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

video = root / 'videos/openmv_n6/1108/road_0009.mp4'
model_path = root / 'training/model_02_256/my_model.pt'
output = root / '.codex-build/tracker-slide/road_0009_1108_raw_vs_kf.csv'
capture = cv2.VideoCapture(str(video))
if not capture.isOpened():
    raise OSError(f'Cannot open {video}')
fps = capture.get(cv2.CAP_PROP_FPS)
width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
start, end = 162, 647
for _ in range(start):
    if not capture.grab():
        raise RuntimeError('Video ended before start frame')
model = YOLO(str(model_path))
args = SimpleNamespace(imgsz=256, conf=0.30, iou=0.50, device='cpu')
manager = replay.tracker.TrackManager()
fields = ['source_frame','source_time_s','track_id','class_name','matched','score',
          'raw_x','raw_y','raw_w','raw_h','kf_x','kf_y','kf_w','kf_h']
rows = []
try:
    for frame_index in range(start, end):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f'Video ended at frame {frame_index}')
        detections = replay.detect(model, frame, args)
        tracks = manager.step(detections, width, height, None if frame_index == start else 1/fps)
        for track in tracks:
            if not track.confirmed:
                continue
            raw = track.last_detection_box if track.matched else ('','','','')
            filtered = track.filter.box()
            rows.append(dict(zip(fields, [frame_index, frame_index/fps, track.id,
                replay.tracker.LABELS[track.class_id], int(track.matched),
                track.score if track.matched else '', *raw, *filtered])))
        if (frame_index - start + 1) % 50 == 0:
            print(f'Processed {frame_index - start + 1}/{end-start} frames', flush=True)
finally:
    capture.release()
with output.open('w',newline='',encoding='utf-8') as handle:
    writer = csv.DictWriter(handle,fields)
    writer.writeheader()
    writer.writerows(rows)
print(f'Saved {len(rows)} track frames to {output}',flush=True)
