# Exploratory y-to-distance lookup for road_0005 (1107)

This estimate uses frame 0 of `road_0005_1107_roll_corrected.mp4` at 560×350.
Coordinates start at the top left, with y increasing downward. It applies to
points on the approximately flat road in this clip, especially near the centre
lane. It is not a calibrated FCW distance measurement.

The visible white lane dashes were read manually at y = 215, 190, 176, 170 px
(near dash near/far ends, then the next dash near/far ends). Another straight
segment in `road_0016.mjpeg` at approximately source 28 s has a lane dash at
y = 201, 184 px after the same rotation and crop. Article 182 of
Taiwan's [Road Traffic Signs, Markings, and Signals Installation Rules](https://law.moj.gov.tw/LawClass/LawAll.aspx?PCode=K0040014) specifies a 4 m
painted lane-line segment and a 6 m gap. Treating these paint marks as standard
size and fitting an approximate planar pinhole curve yields:

```text
forward_ground_distance_m ≈ 429.09 / (y_px - 149.46)
```

The paint-mark endpoint fit is within 0.7 px of the manually read positions.
As a weak cross-check, the visible crosswalk bar extends roughly from y=240 to
y=300; this curve assigns it about 1.9 m of depth. Article 185 allows bars
between 2 m and 8 m, so this is plausible near the minimum but does not verify
the actual site's dimensions.

The lookup CSV leaves y<160 blank. At y=160 the estimate is about 40 m, but it
is only 11 px below the fitted horizon and is highly sensitive to small pixel
or camera-pitch errors. The current 4.9° image roll correction, lens distortion,
paint dimensions, camera height, pitch, and ground truth have not been measured
together. Verify this table against measured road distances before using it to
trigger warnings. The `50` road marking indicates a speed limit, not the actual
camera-vehicle speed.
