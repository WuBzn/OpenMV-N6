# OpenMV N6 road footage tracker replay

The source frames are from `videos/openmv_n6/1106/road_*.mjpeg` at 640×400. Each
side-by-side video shows local YOLO detections on the left and the deployed
`TrackManager` Kalman/Hungarian output on the right. The right-hand labels show
track IDs; gray `PRED` boxes are short predictions without a detection.

| Source | Frames | Approx. source time | Visible scene |
| --- | ---: | ---: | --- |
| `road_0002.mjpeg` | 320–619 | 20.52–39.75 s | Traffic, truck, cars, motorcycles |
| `road_0003.mjpeg` | 0–179 | 0–11.47 s | Pedestrians crossing, then vehicles |
| `road_0006.mjpeg` | 70–279 | 4.41–17.65 s | Close cars and motorcycles |

The `road_0002` clip includes a car tracked as ID 1 for 117 consecutive
frames, with detections in 113. In `road_0006`, motorcycle ID 34 lasts 100
frames, with detections in 91. These examples show useful continuity, but ID
changes and misses are also visible. In `road_0003`, a large truck box around
frame 72 is a false detection. In `road_0006`, a nearby scooter/rider is
mistaken for a bicycle around frame 238. These are detector errors propagated
to the tracker, so the videos are qualitative examples, not an accuracy score.

This is **offline replay of real N6 camera footage**. Detection uses
`training/model_02_256/my_model.pt` at 256×256 with confidence 0.4 and IoU 0.5.
Tracking imports the actual `TrackManager` from
`deploy/openmv_n6/my_model_02_n6.py`. The N6 `.bin` model, device Soft-NMS,
actual frame timestamps, and hardware inference speed are not replayed. Source
times use OpenCV's average FPS metadata. OpenCV seeking is unreliable for these
OpenMV MJPEG files, so the script decodes frames sequentially from the start.

To regenerate a clip, install `ultralytics`, `opencv-python`, `numpy`, and
`imageio-ffmpeg`, then run from the repository root:

```powershell
python analysis/1106_tracker_test/n6_replay/replay_n6_mjpeg.py --video videos/openmv_n6/1106/road_0002.mjpeg --start-frame 320 --frames 300 --output analysis/1106_tracker_test/n6_replay/road_0002_repeat.mp4 --h264
```

Each replay produces an MP4, a five-frame preview JPEG, a track CSV, and a
JSON summary. The delivered MP4s are H.264 and were decoded again to verify
all expected frames.

## Per-class threshold comparison

[Threshold comparison](../../threshold_review/1106/road_0002/class_thresholds/raw_previous_new.mp4) shows
frames 240–707 of `road_0002.mjpeg` (468 frames, about 30.00 seconds). Its
three columns show raw YOLO detections from score 0.2, the previous replay
tracker with 0.4 new/0.2 update gates, and the new tracker. The
new tracker uses new/update gates of 0.6/0.4 for car and motorcycle, and
0.5/0.3 for bicycle, bus, person, and truck. Both trackers receive detections
from the same local `.pt` inference with a 0.2 floor. The middle column
reproduces the earlier [raw-versus-tracker replay](../../threshold_review/1106/road_0002/baseline/raw_vs_tracker.mp4);
its track CSV was byte-identical before duplicate files were consolidated.
The right tracker is the deployed
`TrackManager` with the new class settings. The actual N6 script now uses a
0.3 model prefilter. The N6 `.bin` and its Soft-NMS are not part of this
desktop comparison.

```powershell
python analysis/1106_tracker_test/n6_replay/replay_n6_mjpeg.py --video videos/openmv_n6/1106/road_0002.mjpeg --start-frame 240 --frames 468 --conf 0.2 --output analysis/threshold_review/1106/road_0002/class_thresholds/raw_previous_new_repeat.mp4 --compare-thresholds --h264
```

The comparison produced 115 confirmed IDs under the previous replay settings
and 70 under the new settings. Confirmed car track frames changed from 2,823
to 1,695; motorcycle frames changed from 370 to 155. These are output counts, not
ground-truth accuracy measures. The [previous tracks](../../threshold_review/1106/road_0002/baseline/tracks.csv),
[new tracks](../../threshold_review/1106/road_0002/class_thresholds/new_tracks.csv),
and shared [detections](../../threshold_review/1106/road_0002/detections.csv)
allow frame-by-frame inspection.
