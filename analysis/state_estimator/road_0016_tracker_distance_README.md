# Tracker and exploratory distance demo

Four straight-driving examples from `videos/openmv_n6/1107` use the local
YOLO `.pt` model and the deployed N6 `TrackManager` logic offline. These are
replays, not timed runs of the N6 `.bin` model.

| Output | Approximate source interval | Frames | Main scene |
| --- | ---: | ---: | --- |
| `road_0010_1107_tracker_distance.mp4` | 12–28 s | 257 | Following an orange taxi |
| `road_0011_1107_tracker_distance.mp4` | 17–29 s | 182 | Close following behind a white SUV |
| `road_0015_1107_tracker_distance.mp4` | 24–40 s | 259 | Open straight road, then passing traffic |
| `road_0016_1107_tracker_distance.mp4` | 27–39 s | 185 | Several cars and a bus |

The video rotates each source frame 4.9 degrees counterclockwise around its
centre and crops to 560×350 with no black border. Tracker boxes are
transformed with the same geometry. Above each confirmed box are its current
YOLO score, `ID`, and approximate distance in metres. `PRED`
means the tracker predicted a missing detection; `YOLO:--` means there is no
current YOLO score. The orange horizontal line marks y=160 px, the near edge
of the excluded far region. The yellow dot is the current detection box's
bottom centre after rotation/crop, used as the approximate road contact point.

The paint-mark baseline is `429.09 / (y - 149.46)` m for ground points with
`y >= 160` in the corrected 560×350 image. It was fitted jointly to assumed
standard 4 m lane dashes in `road_0005` and `road_0016`; see
`rough_y_distance_README.md` for the measurements and source. The current
videos use a provisional `0.85` multiplier, yielding approximately
`364.73 / (y - 149.46)` m. This makes a previous 10 m estimate about 8.5 m.
The multiplier is a subjective adjustment for comparison, not a measured
calibration. `far` indicates an unsuitable ground point above the cutoff.
Distances on vehicles beside the camera are longitudinal ground distances,
not headway to a lead vehicle; the demo does not select the driving lane or
issue FCW warnings.

For each track ID, a two-state Kalman filter estimates distance and its rate
of change. The measurement comes from the current raw YOLO box, while the
drawn rectangle follows the existing tracker state. Pixel-location noise is
set to 2 px and converted to distance noise with the local slope of the
distance curve. The motion model uses 10 m/s² acceleration standard
deviation. Missing YOLO detections only predict the distance; they never
reuse an old score as a current score. To limit display lag for an
approaching object below 20 m, the displayed distance cannot exceed the
current unfiltered reading by more than `max(1 m, 10% of reading)`.
Each output's CSV contains the original paint-mark estimate
(`baseline_distance_m`), adjusted measurement (`raw_distance_m`), filtered
estimate, and displayed value. The corresponding JSON records the multiplier,
source interval, and run settings.

Smoothing removes some frame-to-frame flicker, but cannot correct scale,
camera pitch, road slope, or a box bottom that does not touch the road. The
pixel-to-metre sensitivity grows rapidly near y=160. Validate with measured
road targets at
several distances, then add lane association and a conservative FCW trigger
before using these numbers for warnings.

To render another interval with the same camera geometry, run:

```powershell
python code/laptop/render_tracker_distance_clip.py --video videos/openmv_n6/1107/road_0016.mjpeg --start 27 --seconds 12 --distance-scale 0.85 --output analysis/state_estimator/another_clip.mp4
```
