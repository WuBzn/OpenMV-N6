# Kalman tracker comparisons

These are historical desktop replays using the local `.pt` detector. They are
grouped by source video; the six-digit number is the source clip's time code.
The replays are not N6 `.bin` inference or hardware timing measurements.

| Folder | Source clip | Main comparisons |
| --- | --- | --- |
| [224022_road](224022_road/) | `FILE261005-224022F.TS` | 192 vs 256 input, display smoothing, raw vs tracker, 30 s assignment |
| [224924_tunnel](224924_tunnel/) | `FILE261005-224924F.TS` | Single-car raw vs Kalman replay |
| [225926_motorcycles](225926_motorcycles/) | `FILE261005-225926F.TS` | Crowded motorcycles, greedy vs Hungarian, 30 s replays |
| [230528_city](230528_city/) | `FILE261005-230528F.TS` | City traffic, input size, smoothing, 30 s replays |

Names describe what each video shows: `raw_vs_kf` or `raw_vs_hungarian` is
raw YOLO beside tracked output; `kf_192_vs_256` and `kf_256_vs_smooth` compare
two tracker views; `greedy_vs_hungarian` compares assignment methods. `8s` and
`30s` are approximate clip lengths. CSV, plot PNG, preview PNG, and
`_summary.json` files share the video's stem. Files marked `smoke` contain only
10 frames.

Analysis notes: [tracker implementation](tracker_notes.md),
[192 vs 256 input](input_size.md), and
[retired display smoothing](display_smoothing.md).

The saved videos predate the current class-specific confidence thresholds.
Their summary JSON files record the model and confidence used for each replay.
