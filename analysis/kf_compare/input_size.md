# Local tracker replay: 192 vs 256

Source: `images/Car_Cam_01/car_capture_vedio/FILE261005-224022F.TS`,
source frames 240–479 (8.008–15.983 s), 240 frames at 29.97 FPS. All runs use
`training/model_02_256/my_model.pt`, confidence 0.4, NMS IoU 0.5, and the same
`TrackManager` from the N6 script. Detections and tracking remain in the
original 1920×1080 video coordinates.

| Metric | Previous 192, minimum padding | 192, square padding | Current 256, square padding |
| --- | ---: | ---: | ---: |
| Actual model tensor | 192×128 | 192×192 | 256×256 |
| Raw detections | 146 | 154 | 184 |
| Frames with a matched, confirmed car | 131 | 133 | 154 |
| Matched, confirmed track rows | 132 | 138 | 167 |
| Predicted-only confirmed track rows | 12 | 16 | 28 |
| Confirmed track IDs | 3 | 5 | 7 |
| Raw centre roughness (px/frame²) | 14.54 | 14.22 | 11.02 |
| Kalman centre roughness (px/frame²) | 3.08 | 3.10 | 2.80 |
| Median raw/Kalman centre gap (px) | 4.98 | 4.52 | 3.20 |

At 256, raw detections increase by 38 (+26%) against the previous replay and
by 30 (+19%) against the square-padded 192 control. Confirmed car frame
coverage improves by 23 frames against the previous replay. The same main car
track (#1) spans frames 241–349 in all three runs. On its matched frames,
average confidence is 0.796 / 0.805 / 0.831, and Kalman centre roughness is
3.00 / 2.95 / 2.35 px/frame² in the table's order.

The 256 run also creates more short tracks and predicted-only frames; some may
be additional objects, duplicates, or false positives. Roughness measures
smoothness, not localization accuracy. Manual object identities and ground-truth
boxes are needed to establish whether detection or tracking accuracy improved.
This is desktop `.pt` inference, not an N6 `.bin` or Soft-NMS benchmark, and
does not measure N6 FPS.

Artifacts:

- Previous 192 with minimum padding: [raw_vs_kf_192_rect_8s.mp4](224022_road/raw_vs_kf_192_rect_8s.mp4)
- Square 192 control: [raw_vs_kf_192_square_8s.mp4](224022_road/raw_vs_kf_192_square_8s.mp4)
- Square 256: [raw_vs_kf_256_8s.mp4](224022_road/raw_vs_kf_256_8s.mp4)
- Synchronized tracker view: [kf_192_vs_256_8s.mp4](224022_road/kf_192_vs_256_8s.mp4)
- Three-frame preview: [kf_192_vs_256_8s_preview.png](224022_road/kf_192_vs_256_8s_preview.png)

The raw-versus-KF videos have CSV, trajectory PNG, and JSON summary files
with the same filename stem in `224022_road/`.
