# Raw versus smoothed distance and relative speed, 25–55 s

The 30-second excerpt `road_0009_25_55_tracker_zones_state.mp4` comes from
`road_0009_1108_15_60_tracker_zones_state.mp4`. The comparison chart and CSV
use the existing 45-second replay data for car IDs 28, 33, and 42. These three
tracks cover successive portions of the selected interval; no one car is
tracked continuously for all 30 seconds.

`road_0009_25_55_smoothing_comparison.png` has three views:

1. Raw distance from the detected box-bottom y coordinate (dots) versus the
   current distance estimate (solid line). The current estimator takes a
   five-measurement median of y, applies a 0.5-second exponential smoother,
   then converts y to metres.
2. Raw relative speed from the difference between adjacent-frame raw
   distances (dots) versus the current 3-second trend estimate (solid line).
   A raw difference is omitted when the previous detection is not in the
   adjacent frame. Fifteen raw spikes exceed the chart's ±250 km/h limit.
3. A 3-second least-squares trend from raw distances (dashed) versus the same
   trend from the current smoothed distances (solid). This isolates the effect
   of smoothing the contact y coordinate before estimating speed.

Only matched detections with contact y at or below the y=202 pixel line are
plotted. Farther points requiring tangent extrapolation are excluded from the
chart. The CSV contains the plotted source measurements and computed raw
speeds. Positive speed means the forward gap is opening; negative means it is
closing. The distance map is provisional and has no measured ground truth, so
the chart compares stability, not accuracy. Smoothing also adds response lag.

Recreate the image and comparison CSV from the existing replay CSV:

```powershell
python analysis/state_estimator/1108_review/road_0009_zone/plot_smoothing_25_55.py
```
