# November 7 N6 road replays

Two mostly straight-driving segments from `videos/openmv_n6/1107/` use the
current tracker. Both videos show raw YOLO on the left and confirmed tracks on
the right. Gray `PRED` boxes are tracks without a matched detection in that
frame.

| Source | Frames | Source time | Scene | Video |
| --- | ---: | ---: | --- | --- |
| `road_0012.mjpeg` | 384–844 (461) | 24.99–54.98 s | Straight tree-lined road, merging motorcycles and truck | [raw vs tracker](road_0012/raw_vs_tracker.mp4) |
| `road_0016.mjpeg` | 231–693 (463) | 14.98–45.01 s | Straight traffic under an elevated road, cars and close motorcycle | [raw vs tracker](road_0016/raw_vs_tracker.mp4) |

Each source folder also contains `detections.csv`, `tracks.csv`, `summary.json`,
and `preview.jpg`. The local 256-pixel `.pt` model uses a 0.30 confidence floor
and IoU 0.50. New/update gates are 0.60/0.40 for car and motorcycle, and
0.50/0.30 for bicycle, bus, person, and truck. These are desktop replays of
N6 footage, not N6 `.bin` inference or measured hardware speed.
