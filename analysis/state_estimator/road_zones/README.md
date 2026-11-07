# Road perspective zone demos

Four 1107 road intervals have a fixed-camera perspective grid and a right-hand
legend. The output is 814 × 350 H.264 MP4, with a still preview for each video
and a two-column overview image. The original videos and tracker-distance
outputs are unchanged.

| Clip | Source interval | Frames | Scene |
| --- | ---: | ---: | --- |
| `road_0010_1107_road_zones.mp4` | 12–28 s | 257 | Orange taxi ahead |
| `road_0011_1107_road_zones.mp4` | 17–29 s | 182 | White SUV ahead |
| `road_0015_1107_road_zones.mp4` | 24–40 s | 259 | Open road and passing traffic |
| `road_0016_1107_road_zones.mp4` | 27–39 s | 185 | Several cars and a bus |

The transparent red area occupies the middle third of the estimated driving
lane. Yellow covers the two remaining thirds up to the visible lane markings,
and green covers the areas outside them. The yellow perspective rays were
adjusted separately for each clip against representative visible lane marks.
For the opening frame of `road_0016`, the measured white lane marks are around
x=139/429 at y=230 and x=38/532 at y=290. The corresponding yellow rays use
x=258/309 at y=160 and reach x=-65/635 at the frame bottom.
The red rays are calculated at one-third and two-thirds of the width between
the yellow rays at every image row. These are manually composed, fixed guides.
They do not detect or track lane markings, and they can drift away from the
actual lane on curves or when the vehicle changes lanes. The faint horizontal
lines partition the road into approximate distance bands.

The green lines use the same provisional mapping as the earlier tracker
distance demo: `distance_m = 364.73 / (y_px - 149.46)` in the roll-corrected
560 × 350 view. They appear at y=186 (10 m), 222 (5 m), 271 (3 m), and 332
(2 m). The orange line at y=160 marks the far cutoff. The scale and camera
geometry have **not** been validated against measured road distances; the
numbers are visual estimates for the approximate central road plane, not
collision-warning thresholds. See `../rough_y_distance_README.md` for the
underlying paint-mark assumptions.

To render the same four clips again after changing the design, run from the
repository root:

```powershell
python code/laptop/render_road_zones.py --overwrite
```

For a new clip with an existing `road_XXXX_1107_tracker_distance.json` interval
record, use `--clips road_XXXX`. Add `--preview-only` to render stills first.
