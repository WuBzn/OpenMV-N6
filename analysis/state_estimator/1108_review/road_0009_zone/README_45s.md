# 1108 road_0009, 45-second zone and tracking replay

Selected source interval: **15–60 s** of `videos/openmv_n6/1108/road_0009.mp4`.
The camera passes an intersection near the beginning, then travels mainly
straight along the same road. This keeps the previously reviewed `road_0009`
zone and provisional distance map on their original recording.

Run from the repository root:

```powershell
python code/laptop/render_tracker_zones_speed.py --review-config analysis/state_estimator/1108_review/road_0009_zone/road_0009_45s_config.json --output-dir analysis/state_estimator/1108_review/road_0009_zone
```

`road_0009_1108_15_60_tracker_zones_state.mp4` is the H.264 result. The
matching `.csv` contains each confirmed track's detections and causal distance
and relative-speed estimates. The matching `.json` records the source interval,
geometry, zone, distance map, and estimator settings. The `_preview.jpg` and
`_timeline.jpg` provide still-image checks across the clip. The prior 3.5 s
review outputs remain separate.

The right information panel is 164 px wide and shows only the unit/sign key,
distance-line values, zone colours, and clip time. The road overlay is unchanged.
The full video is 804 × 400;
`road_0009_1108_tracker_zones_state_20_40s.mp4` is its 20–40 s excerpt.

The output has 485 frames at 10.782 fps (44.982 s). Distance and relative speed
are exploratory visual estimates based on lane marking dimensions, not measured
ground truth. A `P` suffix marks a predicted track; `--` means distance or
relative speed was unavailable without a current detection. Positive relative
speed means the forward gap is opening.

For this 45 s render, every matched, confirmed track gets a distance and
relative-speed value, including detections outside the coloured road corridor.
The zone grid and colours are unchanged; zone boundaries no longer gate
estimation. At `y < 202`, the inverse-perspective model would pass its horizon
and become undefined, so the renderer extends the model's tangent from `y=202`.
These distances have a `*` in the video and `distance_extrapolated=1` in the
CSV. Of 1,406 matched, confirmed track-frame records, all 1,406 have both
values; 134 distances use the extrapolation. A relative speed uses the current
and at least one earlier measurement from the same track. The track is shown
only after two hits, so every currently detected box in this output has that
history. Predicted `P` boxes retain an old distance and show no new speed.

The earlier residual and 80 km/h speed display gates are disabled for this
review. Side traffic, distant extrapolation, and box jitter can produce very
large or misleading values. These are visual estimates, not validated vehicle
speeds or collision warnings.
