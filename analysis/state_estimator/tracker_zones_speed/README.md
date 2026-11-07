# Tracker, road zones, distance and relative speed

Four November 7 road intervals combine the existing offline YOLO and N6
`TrackManager` replay with the coloured road zones. Each H.264 video is
814 × 350. The tracker boxes are drawn with a one-pixel antialiased outline;
the original source, zone-only videos and earlier tracker-distance outputs are
unchanged.

| Video | Source interval | Frames |
| --- | ---: | ---: |
| `road_0010_1107_tracker_zones_speed.mp4` | 12–28 s | 257 |
| `road_0011_1107_tracker_zones_speed.mp4` | 17–29 s | 182 |
| `road_0015_1107_tracker_zones_speed.mp4` | 24–40 s | 259 |
| `road_0016_1107_tracker_zones_speed.mp4` | 27–39 s | 185 |

Video captions show the object class, tracker ID, approximate forward distance
and relative speed in km/h. **Positive speed means the forward gap is opening;
negative means it is closing.** `P` denotes a tracker prediction without a
current detection. `far` means the box contact point was above the y=160
cutoff. `--` means the speed is not shown for an insufficient or uncertain
measurement. The corresponding CSV retains YOLO scores, measured and smoothed
distances, the fitted speed, trend span, fit residual, and displayed speed.

The earlier version took speed directly from a high-noise Kalman distance
state. A two-pixel box-bottom change can move a far object's inferred distance
substantially, so the speed could swing even while the vehicle stayed in the
same visual zone. The current causal estimator takes a five-frame median of
the detected box-bottom y coordinate, smooths it with a 0.5 s time constant,
converts that smoothed y to distance, then fits a straight line to the latest
3 s of smoothed distances. The line's slope times 3.6 is the displayed km/h.
The former raw-distance display cap was removed because it reintroduced
frame-to-frame jumps.

A speed appears only after at least eight trend points spanning 1.8 s, on a
frame with a current ground-point measurement, when the trend's RMS residual
is at most 2 m and the absolute estimate at most 80 km/h. These are display
quality gates, not road-safety thresholds. The CSV includes the ungated trend
estimate for inspection. This smoothing deliberately delays changes in speed
by roughly one to two seconds; it should not be used as a real-time warning
trigger.

The distance scale and camera geometry are **not calibrated against measured
ground distances**. Box-bottom jitter, camera motion, lane changes and objects
beside the vehicle can all distort both distance and speed. The videos are
visual prototypes, not a measured N6 run or a collision warning system.
`road_0010_taxi_smoothing_diagnostic.png` plots the orange taxi's raw and
smoothed distances alongside its displayed relative speed for visual review.

To render again from the repository root:

```powershell
python code/laptop/render_tracker_zones_speed.py --overwrite
```
