# N6 Kalman tracking implementation

The deployable implementation is `deploy/openmv_n6/my_model_02_n6.py`. The
desktop replay checks are in `code/test_kalman_tracking.py`. The deployed
directory needs the existing model binary and this one Python script.

## Data flow

Camera snapshot → model prediction → existing YOLO pixel-box decoder and
Soft-NMS → per-class `(x, y, w, h, score)` detections in VGA pixels → track
prediction → class/geometry-gated Hungarian matching → Kalman correction → display.
Gray boxes labelled `pred` have no matching YOLO detection in the current
frame. Tentative tracks are displayed after two consecutive matches.
Every 30 frames, `StageMs` reports mean milliseconds for snapshot,
model/NMS, tracking, and drawing, in that order.

Each track uses `[u,v,s,r,du,dv,ds]`, with
`u=(x+w/2)/W`, `v=(y+h/2)/H`, `s=w*h/(W*H)`, and `r=w/h`.
Velocity is in normalized-image units per second. Bounding boxes are converted
back to pixels for matching and drawing. The filter uses measured frame
intervals, a constant-velocity transition, Joseph covariance update, and a
Cholesky solve on OpenMV builds with `ulab.scipy`. An older `ulab` build
without that solver uses a 4×4 inverse.

## Provisional parameters

These are engineering starting points, **not values calibrated on the N6**.

| Parameter | Current value | Purpose |
|---|---:|---|
| New-track score | Car/motorcycle 0.6; other classes 0.5 | Avoid starting tracks from low-score detections |
| Update score | Car/motorcycle 0.4; other classes 0.3 | Allow an existing track to use a weaker matched detection |
| Match gate | IoU ≥ 0.1 or centre distance ≤ 0.8 average box size | Reject distant pairs |
| Confirmation | 2 consecutive matches | Avoid showing one-frame false positives |
| Expiry | >3 misses or >0.6 s missing | Limit prediction-only display |
| Long frame gap | >1.0 s resets tracks | Avoid excessive extrapolation |
| Capacity | 16 tracks, 32 highest-score detections | Bound matching and KF work |
| R centre std | max(2 px, 5% of box size), divided by frame dimension | Initial detection noise |
| R area std | max(20 px², 15% of box area), divided by frame area | Initial size noise |
| R ratio std | max(0.03, 10% of ratio) | Initial aspect-ratio noise |
| Q acceleration std | 0.6, 0.6, 0.5 normalized units/s² | Initial motion noise |
| Q ratio drift | 0.05² × dt | Allow slow aspect-ratio change |

The model prefilter is 0.3 so lower-scoring update candidates can reach the
tracker. Soft-NMS settings (score threshold 0.1, sigma 0.1) are unchanged.
Earlier replay comparisons below used the previous 0.4 prefilter and 0.4/0.2
tracker thresholds. Valid pairs retain the original class, IoU, and
centre-distance gates. Hungarian assignment minimizes the total cost
`1.25 - (IoU + 0.25 / (1 + normalized centre distance))`. A dummy column per
track permits an unmatched result; its cost of 32 prioritizes the number of
valid matches before total pair quality. The pure-Python solver adds no SciPy
dependency. Same-class objects that cross or overlap can still exchange IDs
when geometry alone cannot distinguish them.

## Verification

`python -B -m unittest discover -s code/laptop -p 'test_kalman_tracking.py' -v`
passes thirteen desktop tests: class-specific birth/update gates, box
reconstruction, constant velocity, jitter
reduction, irregular intervals, short missing periods, multiple targets, track
confirmation, invalid input handling, the expected YOLO pixel geometry, and
Hungarian assignment and gating.
The `ulab.scipy` code path was checked with a compatible host stub.

The script has **not been run on an N6**. Before treating it as deployed:

1. Confirm the connected firmware exposes `ulab.numpy.dot`,
   `ulab.numpy.linalg.cholesky`, and `ulab.scipy.linalg.cho_solve` (or the
   inverse fallback), and verify the model's input/output shape and dtype.
2. Check example boxes against the live image to confirm the custom model
   output really uses model-input pixels. Compare raw detections and track
   boxes in static, moving, crossing, and temporary-occlusion scenes.
3. Record consecutive `capture_ms, class_id, score, bbox_xywh` detections
   plus selected ground-truth boxes. Estimate R from detection error and Q
   from trajectory acceleration; record their units and final values.
4. Measure snapshot, inference, matching/KF, drawing time, total FPS, and
   memory over a long run. The current defaults do not establish real-time
   performance on the board.

## Local road-video comparison

For a 256×256 local replay, both comparison scripts use `imgsz=256` and
`rect=False`. Ultralytics scales a 16:9 frame proportionally to about 256×144,
adds padding above and below it, and maps detected boxes back to the original
video coordinates before tracking. Do not stretch the video to 256×256: that
changes object shapes. The source video and comparison panels retain 16:9.
The local `.pt` replay still does not establish the preprocessing or input
shape of the N6 `.bin`; verify those on the board using the printed model shapes.

```powershell
python -B code/laptop/compare_kf_video.py --video "videos/car_capture_vedio/FILE261005-224022F.TS" --model "training/model_02_256/my_model.pt" --start 8 --max-frames 240 --imgsz 256 --conf 0.4 --output "analysis/kf_compare/224022_road/raw_vs_kf_256_8s_replay.mp4"
```

The 192-pixel example and measurements below describe the earlier replay and
are retained for reproducibility.

`code/laptop/compare_kf_video.py` runs the project's `model_02_256/my_model.pt`
checkpoint on each source-video frame, passes the resulting boxes to the same
`TrackManager` used on the N6, and writes a side-by-side video (raw YOLO on the
left, Kalman tracks on the right), a per-track CSV, a trajectory plot, and a
JSON summary. Use source-video time (`frame / FPS`) for `dt`, not desktop
inference wall time. Example:

```powershell
python -B code/laptop/compare_kf_video.py --video "videos/car_capture_vedio/FILE261005-224022F.TS" --model "training/model_02_256/my_model.pt" --start 8 --max-frames 240 --imgsz 192 --conf 0.4 --output "analysis/kf_compare/224022_road/raw_vs_kf_192_rect_8s_replay.mp4"
```

The example processed 240 frames at 29.97 source FPS. There were 146 raw
detections and 122 consecutive, matched, confirmed three-frame windows. The
RMS second difference of the box centre was 14.54 px/frame² for raw YOLO and
3.08 px/frame² for the KF estimate. The median raw/KF centre gap was 4.98 px;
the median width gap was 11.87 px. The plot shows noticeable width lag when
the car box changes size quickly. Lower second difference alone is **not**
evidence of higher localization accuracy: smoothing can also hide real motion
or add latency. Ground-truth boxes are needed to evaluate accuracy.

This is a comparison of the **local .pt model plus its own NMS** with and
without the filter. It does not exactly reproduce the N6 STAI `.bin`,
OpenMV preprocessing, or Soft-NMS. For exact N6-detector replay, record the
board's post-NMS boxes and frame timestamps for the same sequence, then feed
those records to the tracker on the desktop.

The saved comparisons below predate the current per-class score gates.
Rerunning these commands with the current tracker can produce different counts.

### Additional road clips

All three use frames 8–16 seconds, `model_02_256/my_model.pt`, `imgsz=192`,
confidence 0.4, and the then-current KF defaults. Each generated an MP4, CSV,
plot, and JSON summary in its source clip folder under `analysis/kf_compare/`.

| Source clip | Scene and confirmed tracks | Raw → KF centre roughness (px/frame²) | Finding |
|---|---:|---:|---|
| `FILE261005-224924F.TS` | Tunnel, one car track | 5.72 → 1.99 | One ID persists for 235 matched frames; clean single-object case. |
| `FILE261005-230528F.TS` | Urban street, 22 confirmed IDs | 33.44 → 8.87 | Cars and motorcycles; many short tracks and 90 prediction-only track frames indicate fragmented tracking. |
| `FILE261005-225926F.TS` | Several motorcycles, 33 confirmed IDs | 37.07 → 13.48 | Crowded/overlapping boxes; 163 prediction-only track frames and frequent new IDs. |

Roughness is computed only on consecutive matched, confirmed triplets.
Fragmentation changes which triplets qualify, so its reduction in the crowded
clips must not be interpreted as proof of stable IDs or correct localization.
Inspect the videos and ID labels, and use manually annotated identities if
ID persistence is an acceptance criterion.

### Hungarian replay

[`raw_vs_hungarian_8s.mp4`](225926_motorcycles/raw_vs_hungarian_8s.mp4) replays
the same 240 source frames and model settings as the earlier greedy
[`raw_vs_kf_192_8s.mp4`](225926_motorcycles/raw_vs_kf_192_8s.mp4). It shows raw
YOLO on the left and Hungarian/Kalman tracks on the right.
[`greedy_vs_hungarian_8s.mp4`](225926_motorcycles/greedy_vs_hungarian_8s.mp4) places
the tracked halves of those two videos side by side for direct visual review.
The Hungarian replay processed 352 detections. It is a desktop replay using
the local `.pt` model; neither video is an N6 hardware recording. Different
track counts or ID labels alone do not establish better identity accuracy.

### Longer assignment comparisons

`code/laptop/compare_assignment_video.py` runs one desktop YOLO inference per frame
and feeds identical detections and source-video timestamps to the previous
greedy selection rule and the deployed Hungarian `TrackManager`. The left panel
shows greedy/Kalman tracks; the right panel shows Hungarian/Kalman tracks.
Three 30-second clips (899 frames each, source time 8–38 s) are available:

| Output | Scene | Detections |
|---|---|---:|
| [225926 motorcycles](225926_motorcycles/greedy_vs_hungarian_30s.mp4) | Several motorcycles | 817 |
| [230528 city](230528_city/greedy_vs_hungarian_30s.mp4) | Urban car and motorcycle traffic | 1,787 |
| [224022 road](224022_road/greedy_vs_hungarian_30s.mp4) | Sparser road scene | 637 |

Matching JSON summaries sit beside each video. The first 240 frames of all
three greedy runs reproduce the previous replay's detection, track-frame, and
prediction-only counts. These are desktop `.pt` replays, not N6 recordings or
ground-truth evaluations of identity accuracy.

### Raw YOLO versus Kalman/Hungarian

The same three 30-second segments were also rendered with raw YOLO detections
on the left and Kalman/Hungarian tracks on the right:

- [225926 motorcycles](225926_motorcycles/raw_vs_hungarian_30s.mp4)
- [230528 city](230528_city/raw_vs_hungarian_30s.mp4)
- [224022 road](224022_road/raw_vs_hungarian_30s.mp4)

Each video has 899 readable frames. Its raw detection count and Hungarian
track-frame count match the corresponding greedy-versus-Hungarian replay.
