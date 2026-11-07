# N6 confidence-threshold review

These desktop replays use real N6 camera recordings and the local 256-pixel
`.pt` detector. Each recording has its own folder.

New straight-driving samples: [November 7 replays](1107/README.md).

## road_0002: threshold comparison

This source segment is frames 240–707 of `road_0002.mjpeg` (about
15.39–45.39 s; 468 frames, 30.00 s). Raw detections start at score 0.20. The shared
[detections.csv](1106/road_0002/detections.csv) records every raw detection used
for these replays.

| Folder | Video | Tracker settings | Data |
| --- | --- | --- | --- |
| [baseline](1106/road_0002/baseline/) | [raw vs tracker](1106/road_0002/baseline/raw_vs_tracker.mp4) | New ID 0.40, update 0.20 for all classes | [tracks.csv](1106/road_0002/baseline/tracks.csv), summary and preview |
| [class_thresholds](1106/road_0002/class_thresholds/) | [raw / previous / new](1106/road_0002/class_thresholds/raw_previous_new.mp4) | Car and motorcycle 0.60/0.40; bicycle, bus, person, truck 0.50/0.30 (new/update) | [new_tracks.csv](1106/road_0002/class_thresholds/new_tracks.csv), summary and preview |

The comparison video's middle panel reproduces the baseline tracks exactly;
the duplicate CSV was consolidated into `baseline/tracks.csv`. Gray `PRED`
boxes are short predictions without a detection in that frame. The first
visible ID requires two consecutive matched frames.

## road_0004: latest tracker

The [raw-versus-tracker video](1106/road_0004/class_thresholds/raw_vs_tracker.mp4)
covers all 934 frames of `road_0004.mjpeg` (60.01 s). Raw YOLO starts at 0.30,
matching the deployed script's model prefilter. The tracker uses car and
motorcycle new/update scores of 0.60/0.40 and the other four classes at
0.50/0.30. Inspect [detections](1106/road_0004/detections.csv),
[tracks](1106/road_0004/class_thresholds/tracks.csv),
[summary](1106/road_0004/class_thresholds/summary.json), and
[preview](1106/road_0004/class_thresholds/preview.jpg) alongside the video.

These are desktop `.pt` replays, not N6 `.bin` inference or its Soft-NMS.
