"""M6 on the OpenMV N6: the M5 tracker, scale-method TTC and CIPV plus the
forward collision warning (level 0 none, 1 caution, 2 warning) on the LED.

Install the model in ROMFS (OpenMV IDE: Tools -> ROM File System -> Edit
ROMFS on OpenMV Cam). OpenMV IDE can save this file as main.py (Tools -> Save
open script to OpenMV Cam (as main.py)) to record on power-up.
Detection, tracker, TTC and CIPV (YoloV8Detect ... CIPVSelector) are those of
code/M5 CIPV/m5_cipv_256.py, unchanged; WarningLogic reads the CIPV and its
TTC filter after CIPVSelector.step(). The blue LED is on while recording; the
red LED is on at level 1 and blinks at level 2.

Each power-up creates /sdcard/<RECORDER>_trip_NN/ (01, 02, ...):

  meta.json                 model, thresholds, tracker, TTC, CIPV and warning
                            settings, frame size
  clips.csv                 one row per clip: frame count, time span, FPS
  road_NNNN.mjpeg           camera frames before any overlay, one minute each,
                            at RECORD_WIDTH x RECORD_HEIGHT (half the camera
                            frame); the CSVs stay in camera pixels
  road_NNNN_frames.csv      one row per frame: frame, t_ms, IMU, stage timings,
                            model_max_score, horizon_v, path_u, yaw_left_dps, cipv_id,
                            cipv_state, warn_level, lambda_c
  road_NNNN_imu.csv         every IMU read: the frame's own read plus extra
                            reads between stages (at most ~50 Hz)
  road_NNNN_detections.csv  boxes after Soft-NMS, in camera pixels
  road_NNNN_tracks.csv      every track after the tracker, TTC and CIPV steps,
                            with ell, lambda, sigma_lambda, ttc_scale,
                            scale_status, ttc_ready, in_path, gap_m, range_m,
                            is_cipv

frame is the index of the frame in that clip's MJPEG, from 0. t_ms counts
milliseconds from the start of the trip (at snapshot completion) and keeps
counting across clips. The tracker takes dt from t_ms and is not reset between
clips, so code/M7 Replay/m6_warning_replay.py can replay a trip exactly.

Tracker: SORT, i.e. a Kalman filter on [u, v, area, ratio, du, dv, darea]
plus Hungarian assignment. A track matches detections of its own class group:
bicycle, motorcycle, car, bus and truck are one group (VEHICLE), so a scooter
that the model calls bicycle far away and car close up keeps its ID; person
is its own group. A track shows the class of its latest detection.

TTC (scale method, docs/FCW_TTC_design.md 5.5.1): box width w = f W / Z, so
d(ln w)/dt = -dZ/dt / Z = 1 / TTC. Each track runs an EKF on [ln w, lambda]
with lambda = 1 / TTC, fed by the raw detection width, so it needs no
distance, focal length or camera pitch. A width is skipped when the box
changed shape since the previous frame (part of the car hidden or revealed,
a turn): then it did not just change size. lambda is ready for warnings only
after the filter's warm-up (TTC_READY_SECONDS and TTC_READY_UPDATES).

CIPV (docs/FCW_TTC_design.md 5.6): on a flat road the bottom row v_b of a
box is FOCAL_PX * CAMERA_HEIGHT_M / Z below the horizon, so a pixel there is
CAMERA_HEIGHT_M / (v_b - horizon) metres wide, for any class, and at least
the class's narrowest width over the box width. A car seen from behind has
v_b = horizon + (CAMERA_HEIGHT_M / car width) w, so the horizon is the median
of v_b - 0.445 w over the first such boxes, then their running median; it
follows the mount as it sags. The path's centre column (path_u, where
the ego heads) is the running median of the focus of expansion of approached
vehicles while driving straight; it changes with the mount too. Positions
come from the latest detection box, never the Kalman prediction. A track is
in the path when its side nearest the ego path (its outer edge minus a
typical width, for a vehicle seen partly from the side) is within
CIPV_PATH_HALF_WIDTH_M plus a margin that grows with the range (path_limit()),
and in the warning zone when it is within the middle CIPV_WARN_FRACTION of
that (warn_limit()); the ego is a scooter.
While turning at yaw rate w the ego reaches, T seconds
ahead, the point at bearing w T / 2; the turn is taken to last
CIPV_TURN_SECONDS, after which the ego goes straight on (bend_bearing()). T is
the track's TTC, so the path bends without the ego speed; w is the gyro's
yaw rate averaged over YAW_TAU_SECONDS (YAW_RELEASE_TAU_SECONDS when the
reading pulls it towards zero). The CIPV is the nearest in-path track
with a detection this frame, one in the warning zone first, with hysteresis: a challenger must stay nearest for
CIPV_SWITCH_SECONDS unless it is much closer (cut-in), and a CIPV without a
detection is held for CIPV_HOLD_SECONDS, during which a new track at its place
takes over (an ID break) and keeps its TTC filter. EgoMotion is updated at the
end of each frame (its tracks, TTC filters and IMU reads) for the next one,
so the replay can feed it the same tracks and the reads of imu.csv.

Warning (docs/FCW_TTC_design.md 5.7): the M4 TTC rule, for the CIPV only.
A level rises when the conservative TTC 1 / lambda_c, lambda_c = lambda -
WARN_K sigma_lambda, is below WARN_TTC_SECONDS[level] on every measured frame
for WARN_PERSIST_SECONDS; a measured frame is one where the CIPV is in the
warning zone (M5's `inside`, the middle of the path), had a detection, its
filter used the width and its warm-up is over (design D4). Frames without a
measurement keep the level but never raise it, unless the CIPV was seen
outside the warning zone, which restarts the timers. The level falls to what
lambda_c still supports (the same thresholds, in the warning zone) once that has
held for WARN_RELEASE_SECONDS and the level is at least WARN_MIN_HOLD_SECONDS
old;
when another object becomes the CIPV (not a handover), it falls to what that
object supports at once.
Durations are in seconds, so a lower FPS does not change them.

Press the SW button to stop and close the files before removing power.
"""

import json
import math
import os

try:
    from ulab import numpy as np
except ImportError:  # The desktop replay (code/M7) runs this same file.
    import numpy as np

try:
    FLOAT = np.float
except AttributeError:  # NumPy 2 removed np.float.
    FLOAT = np.float32

MODEL_PATH = "/rom/yolo_model_256x160.bin"
RECORDER = "m6_warning_256"
LABELS = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
BUS, CAR, TRUCK = 1, 2, 5
# Bicycle pink and truck blue (red and yellow up to M5): red and yellow are
# the warning levels' colors (LEVEL_COLORS).
COLORS = (
    (255, 140, 200), (255, 128, 0), (0, 255, 255),
    (255, 0, 255), (0, 255, 0), (40, 90, 255),
)
SCORE_THRESHOLD = 0.3  # Lowest UPDATE_SCORE_BY_CLASS; lower boxes are dropped.
NMS_THRESHOLD = 0.1

SD_DIR = "/sdcard"
TRIP_PREFIX = RECORDER + "_trip_"
CLIP_MS = 60 * 1000  # One minute per clip.
SYNC_MS = 10 * 1000  # Flush to the card every 10 seconds.
REPORT_FRAMES = 30   # Print FPS and stage timings to the IDE this often.
JPEG_QUALITY = 75
# The MJPEG is written at half the camera resolution: compressing the full
# 640 x 400 frame took ~64 ms of a ~134 ms frame in the 1121 trips, and the
# time follows the pixel count, not JPEG_QUALITY. Mjpeg.write() scales a copy;
# the model still reads the full camera frame.
RECORD_WIDTH, RECORD_HEIGHT = 320, 200
DRAW_TRACKS = True   # IDE preview only (the MJPEG is saved before drawing).
# Extra IMU reads (imu.csv) wait at least this long after the previous read.
# The IMU outputs a new sample about every 19 ms (52 Hz).
IMU_MIN_INTERVAL_MS = 20

# ---- Tracker settings; per-class tuples follow LABELS -------------------------
NEW_SCORE_BY_CLASS = (0.5, 0.5, 0.6, 0.6, 0.5, 0.5)     # to start a track
UPDATE_SCORE_BY_CLASS = (0.3, 0.3, 0.4, 0.4, 0.3, 0.3)  # to update a track
VEHICLE, PERSON = 0, 1
CLASS_GROUP = (VEHICLE, VEHICLE, VEHICLE, VEHICLE, PERSON, VEHICLE)
MAX_TRACKS = 16
MAX_MISSES = 3              # A track is dropped after more misses in a row,
MAX_MISSING_SECONDS = 0.6   # or after this long without a detection.
MAX_FRAME_GAP_SECONDS = 1.0  # A longer dt clears every track.
MIN_HITS_TO_SHOW = 2        # Consecutive matches before a track is confirmed.
# A matched pair costs at most 1.25, so leaving a track unmatched (one dummy
# column per track) costs more than any 16 pairs: the most matches win first.
UNMATCHED_COST = MAX_TRACKS * 2.0
INVALID_COST = 1e6

# ---- TTC settings (provisional; docs/FCW_TTC_design.md 5.5.1) -----------------
# A box this close to a frame edge is cut off. Boxes lie on the model's 2.5 px
# grid (one 256x160 input pixel), so a cut-off box can end 2.5-5 px inside the
# frame; 8 px is three grid steps. With 2 px, parked cars cut by the edge in
# the 1121 garage tests kept their widths (lambda - sigma up to 0.32).
TTC_EDGE_PX = 8
TTC_MIN_WIDTH_PX = 16     # Narrower boxes are not used.
# R: sigma of ln(w) = max(TTC_WIDTH_SIGMA_PX / w, TTC_MIN_SIGMA_ELL); fits the
# width jitter of the 1121 m2_tracker_256 trip. Calibrate with dataset A.
TTC_WIDTH_SIGMA_PX = 2.5
TTC_MIN_SIGMA_ELL = 0.02
TTC_Q_LAMBDA = 0.1        # 1/s^3: white-noise change of lambda (braking etc.).
TTC_SIGMA_LAMBDA = 0.5    # 1/s: lambda's uncertainty when a filter starts.
TTC_GATE_SIGMA = 3.0      # A width this far off the prediction is rejected,
TTC_MAX_REJECTS = 2       # and this many rejects in a row restart the filter.
TTC_MAX_IDLE_SECONDS = 1.0  # A filter without a width for longer is dropped.
# A filter whose predicted TTC falls below this is dropped. In the 1121 garage
# tests the real approaches peaked at TTC 0.34 s (ego stopping 1 m behind a
# scooter); far shorter TTCs came from a box that grew within a few frames (a
# car passing close by), after which every frame without a width doubled
# lambda (the half-TTC step cap in predict()) up to lambda 59 and a warning.
TTC_MIN_SECONDS = 0.25
# A box whose ln(h / w) moved more than this many sigma since the previous
# frame changed shape, not just size: its width is not used. In the 1121 trip
# such widths had a median NIS of 15 against 0.4 for the others.
TTC_SHAPE_SIGMA = 3.0
# ttc_ready: lambda counts for warnings only after this long and this many
# accepted widths since the filter (re)started. In the 1121 trip the first
# ~7 widths of a filter are much noisier than its sigma says.
TTC_READY_SECONDS = 1.0
TTC_READY_UPDATES = 5
TTC_SHOW_SECONDS = 10.0   # IDE preview: label ready tracks with a TTC below this.
# scale_status in *_tracks.csv: what the filter did with this frame's width.
SCALE_PREDICTED, SCALE_UPDATED, SCALE_REJECTED, SCALE_STARTED, SCALE_SHAPE = range(5)

# ---- Camera mount and ego motion (provisional; calibrated on the 1119/1121 trips)
FOCAL_PX = 544.0  # docs/FCW_TTC_design.md 3.1
# Ego heading column (path_u): the running median of the focus of expansion of
# approached vehicles while driving straight, u - (du/dt - f w) / lambda for a
# vehicle at a constant lateral offset. It differs between mounts: ~340 in the
# 1121 m2_tracker_256 road trip, ~297 in the 1121 garage approaches (box
# centres and box-bottom corners agree within ~10 px). A fixed 310 put parked
# cars 0.6 m into the path on the road.
PATH_U0_PX = 320.0        # At power-up: the image centre.
PATH_STEP_PX = 0.5        # Per sample.
PATH_MIN_LAMBDA = 0.3     # 1/s: only vehicles clearly approached,
PATH_MAX_YAW_DPS = 3.0    # while driving straight,
PATH_MAX_OFFSET_PX = 150.0  # and samples this close to the estimate.
# Car boxes seen from behind satisfy v_b = horizon + HORIZON_CAR_RATIO w in
# the 1119 and 1121 road trips; the ratio is camera height / car width, so the
# camera is 0.78 m high with a 1.75 m car.
HORIZON_CAR_RATIO = 0.445
CAMERA_HEIGHT_M = 0.78
# Horizon: v_b - HORIZON_CAR_RATIO w of car boxes seen from behind
# (h / w >= HORIZON_MIN_ASPECT). The first HORIZON_SEED_BOXES set it to their
# median; after that it is their running median, moved by HORIZON_STEP_PX per
# box. The mount differs per trip (1121 road ~220, 1119 ~136, 1130 ~120) and
# sags during one (1119: 147 falling to 131). Stepping from a fixed start took
# 41 s of driving to come within 8 px on 1130, and a car read wrong meanwhile
# gave a false level 1 (c4 f4); the seed's median was within 8 px after 3
# boxes. The accelerometer's tilt cannot give it: on the road acc_z holds
# -0.3 g for seconds while accelerating, and the 1121 trip's 30 s average
# still wandered by 100 px.
HORIZON_V0_PX = 220.0     # Until the first car box (1121 road trip).
HORIZON_SEED_BOXES = 20
HORIZON_STEP_PX = 0.5
HORIZON_MIN_WIDTH_PX = 30
HORIZON_MIN_ASPECT = 0.65
# gyro_x > 0 turns left (the image moves right) on the 1121 mount (acc_x up).
GYRO_YAW_AXIS = 0
GYRO_YAW_BIAS_DPS = 0.5   # Median gyro_x of the 1119 and 1121 trips.
# The frame-to-frame gyro_x noise (median 1.5 deg/s) moved the 2 s path by
# ~14 px; averaging over this long keeps a turn's onset within ~1 s.
YAW_TAU_SECONDS = 1.0
# A reading that pulls the average towards zero (a turn ending) is followed
# this fast. With YAW_TAU_SECONDS the 2 s path end was still bent ~200 px
# 0.6 s after a 45 deg/s right turn had ended (1121_192 c6 f110-115; 80 px
# with 0.3 s).
YAW_RELEASE_TAU_SECONDS = 0.3

# ---- CIPV settings (provisional; docs/FCW_TTC_design.md 5.6) ------------------
# The ego is a scooter, about 0.8 m wide. A track is in the path (drawn
# green; the CIPV is chosen from it) when its side is within the half width
# plus a margin of the path centre. Close by, the margin is 0 (0.8 m looked
# too narrow in the 2026-11-28 review); a car parked at the curb whose side
# was 1.12 m from the path centre (1119 c6 f29, at the solid lane line) is
# passed. The margin grows with the range, as a pixel error of the path
# column does (10 px at f 544 is 0.018 m per metre): 0.1 m at 10 m, at most
# 0.3 m from 30 m. The CIPV leaves only CIPV_EXIT_EXTRA_M beyond.
CIPV_PATH_HALF_WIDTH_M = 0.9
CIPV_MARGIN_M = 0.0
CIPV_MARGIN_PER_M = 0.01
CIPV_MARGIN_MAX_M = 0.3
CIPV_EXIT_EXTRA_M = 0.3
# Only a track in the middle CIPV_WARN_FRACTION of the path (drawn darker;
# 0.30 m close by, inside the scooter's 0.4 m half width) may raise a warning,
# and the CIPV is chosen from it first. With the whole path, cars parked at
# its edge warned at level 2 (1121 c8 f399 #549 at 5.6 m and f404 #551 at
# 14 m: sides 0.82-0.95 m from the centre line). With 0.6 of it (0.54 m),
# cars beside the scooter and vans at the curb still did (2026-11-29 review:
# 1121_256 c2 #93, 1121_192 c1 #1, c2 #44, c5 #300, sides 0.23-0.55 m from
# the centre line); the rider passes those. The true lead-vehicle warnings
# all cover the centre line (gap <= -0.15 m).
CIPV_WARN_FRACTION = 0.33
# Narrowest likely width per LABELS class (bicycle, bus, car, motorcycle,
# person, truck): a lower bound on the distance, FOCAL_PX * width / w. The
# bound catches a box whose bottom jumped down, which the ground row alone
# reads as much closer (1121 c5 f341: a van at ~27 m read 13 m and became the
# CIPV).
CIPV_CLASS_WIDTH_M = (0.5, 2.0, 1.6, 0.6, 0.4, 2.0)
# Widest likely box per class from any side (a car seen from the side is
# ~5 m long): an upper bound on the distance, FOCAL_PX * width / w, so it
# never puts an object nearer than it is. A box around only the top of a
# lead car 2 m ahead ends near the horizon, and the ground row read it as
# 20-42 m (1121 c7 f191-202); far buses and cars with the bottom 10-25 px
# below the horizon read 9-20 m wide from a few px of horizon error.
CIPV_CLASS_MAX_WIDTH_M = (2.5, 13.0, 5.5, 2.5, 2.0, 13.0)
# Typical width per class, for the side nearer the path. A vehicle beside the
# path shows its side too, so its box reaches towards the path from a corner
# farther away; its outer edge is the near corner at the box-bottom depth, so
# the near side is the outer edge minus this width (or the box edge, if that
# is farther). Parked cars at the curb read 0.7-1.0 m from the path centre
# with the box centre (1119 c6 f32-43).
CIPV_TYPICAL_WIDTH_M = (0.6, 2.5, 1.8, 0.8, 0.6, 2.5)
CIPV_MIN_GROUND_PX = 10.0   # Box bottom this close to the horizon: use the width.
CIPV_MAX_MISSING_SECONDS = 0.3  # A candidate had a detection this recently.
# The turning path: the ego keeps the averaged yaw rate this long, then goes
# straight on (bend_bearing()), so the far end bends at most w times this.
# Against where the gyro's next 2 s took the ego on the four road trips (RMS
# in turns): w T / 2 with T up to 2 s 130 px (its far end looked twice too
# bent in the 2026-11-29 review), T capped at 1 s 136 px (a corner where the
# cap starts), this 135 px, going straight 173 px. Turning 1 s was 128 px but
# bent the far end 50-80 % more again.
CIPV_TURN_SECONDS = 0.6
CIPV_SWITCH_SECONDS = 0.3   # A challenger stays nearest this long to take over,
CIPV_CUT_IN_RATIO = 0.7     # unless it is this much closer than the CIPV.
CIPV_HOLD_SECONDS = 0.5     # A CIPV without detections is kept this long.
CIPV_HANDOVER_IOU = 0.3     # A new track this close to a held CIPV takes over.
# cipv_state in *_frames.csv.
CIPV_NONE, CIPV_MEASURED, CIPV_HELD, CIPV_HANDOVER = range(4)

# ---- Warning settings (provisional; docs/FCW_TTC_design.md 5.7) ---------------
# Level 1 is the M4 warning of the 2026-11-24 review (lambda - sigma > 1/3 s:
# 6-9 m behind braking cars, at TTC 1.7-2.1 s), level 2 the same at 2 s.
# Earlier M6 rules: k 0.5 with 4 s / 3 s warned at 11-21 m on normal city
# approaches; a braking-needed rule (3 / 5 m/s2 after a 1 s reaction) only
# warned at TTC ~1 s, after the 2026-11-24 warnings.
WARN_K = 1.0
WARN_TTC_SECONDS = (3.0, 2.0)  # Level 1, level 2.
# Three measured frames in a row at ~7.5 fps. lambda - sigma of a braking
# lead car hovers at 1/3 s and dips below it every 2-3 frames: 0.3 s moved the
# first warning from 10 m to 4 m (1119 c7 #524) and 12 m to 7 m (#484); without
# persistence single-frame jumps warned in both static garage tests.
WARN_PERSIST_SECONDS = 0.2
# A level is released when lambda_c stays below its threshold this long (and
# the level is at least WARN_MIN_HOLD_SECONDS old). Releasing on lambda with a
# 0.5 s longer TTC kept 1121 c7 #425 at level 1 for 3.9 s while the ego crept
# up behind it (lambda - sigma above 1/3 for 0.4 s, lambda TTC 2-3 s).
WARN_RELEASE_SECONDS = 0.5
WARN_MIN_HOLD_SECONDS = 1.0
WARN_BLINK_MS = 125  # Level 2: the red LED toggles this often.

# ---- Log columns --------------------------------------------------------------
STAGES = ("snapshot", "record", "model", "track", "ttc", "cipv", "warn", "draw",
          "imu_poll")
S_SNAPSHOT, S_RECORD, S_MODEL, S_TRACK, S_TTC, S_CIPV, S_WARN, S_DRAW, S_IMU_POLL = \
    range(len(STAGES))
IMU_COLUMNS = (
    "frame", "t_ms", "pitch_deg", "roll_deg",
    "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
    "acc_x_mg", "acc_y_mg", "acc_z_mg",
)
FRAME_COLUMNS = (IMU_COLUMNS + tuple("stage_ms_" + stage for stage in STAGES)
                 + ("model_max_score", "horizon_v", "path_u", "yaw_left_dps", "cipv_id",
                    "cipv_state", "warn_level", "lambda_c"))
DETECTION_COLUMNS = ("frame", "class_id", "score", "x", "y", "w", "h")
TRACK_COLUMNS = ("frame", "t_ms", "track_id", "class_id", "confirmed", "matched",
                 "kf_x", "kf_y", "kf_w", "kf_h",
                 "det_x", "det_y", "det_w", "det_h", "det_score",
                 "ell", "lambda", "sigma_lambda", "ttc_scale", "scale_status",
                 "ttc_ready", "in_path", "gap_m", "range_m", "is_cipv")
CLIP_COLUMNS = ("clip", "frames", "first_t_ms", "last_t_ms", "fps")


# ---- Detection ----------------------------------------------------------------

class YoloV8Detect:
    """predict() callback: YOLOv8 output to Soft-NMS boxes in camera pixels.

    Both yolo_model_*.bin output float [1, 4 + classes, anchors] with
    cx, cy, w, h in model-input pixels. Returns one list per class of
    ((x, y, w, h), score). max_score is the frame's best class score before
    the threshold.
    """

    def __init__(self, nms_class):
        self.nms_class = nms_class
        self.max_score = 0.0

    def __call__(self, model, inputs, outputs):
        pred = outputs[0].reshape((4 + len(LABELS), model.output_shape[0][-1]))
        scores = np.max(pred[4:, :], axis=0)
        self.max_score = float(np.max(scores))
        indices = np.nonzero(scores >= SCORE_THRESHOLD)[0]
        if not len(indices):
            return ()
        selected = np.take(pred, indices, axis=1)
        best = np.max(selected[4:, :], axis=0)
        classes = np.argmax(selected[4:, :], axis=0)
        _, in_h, in_w, _ = model.input_shape[0]
        nms = self.nms_class(in_w, in_h, inputs[0].roi)
        for i in range(len(indices)):
            cx, cy = float(selected[0, i]), float(selected[1, i])
            w, h = float(selected[2, i]), float(selected[3, i])
            nms.add_bounding_box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2,
                                 float(best[i]), int(classes[i]))
        return nms.get_bounding_boxes(threshold=NMS_THRESHOLD, sigma=0.1)


def flatten(grouped):
    """[(class_id, score, (x, y, w, h))] from the per-class lists."""
    return [(class_id, score, box) for class_id, group in enumerate(grouped)
            for box, score in group]


# ---- Tracker ------------------------------------------------------------------

def finite(value):
    return -1e30 < float(value) < 1e30  # False for NaN and +-inf.


def valid_box(box, width, height):
    x, y, w, h = box
    return (all(finite(v) for v in box) and w > 0 and h > 0
            and x < width and y < height and x + w > 0 and y + h > 0)


def clip_box(box, width, height):
    x, y, w, h = box
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    return (x1, y1, x2 - x1, y2 - y1) if x2 > x1 and y2 > y1 else None


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union > 0 else 0.0


def measurement(box, width, height):
    x, y, w, h = box
    return np.array(((x + w / 2) / width, (y + h / 2) / height,
                     (w * h) / (width * height), w / h), dtype=FLOAT)


def measurement_noise(box, width, height):
    """R: standard deviations grow with the box (provisional values)."""
    _, _, w, h = box
    area, ratio = w * h / (width * height), w / h
    deviations = (
        max(2.0 / width, 0.05 * w / width),
        max(2.0 / height, 0.05 * h / height),
        max(20.0 / (width * height), 0.15 * area),
        max(0.03, 0.10 * ratio),
    )
    result = np.zeros((4, 4), dtype=FLOAT)
    for i in range(4):
        result[i, i] = deviations[i] ** 2
    return result


IDENTITY7 = np.array([[1.0 if i == j else 0.0 for j in range(7)]
                      for i in range(7)], dtype=FLOAT)


class BoxKalmanFilter:
    """State [u, v, area, ratio, du, dv, darea] in normalized image units."""

    def __init__(self, box, width, height):
        self.width, self.height = width, height
        z = measurement(box, width, height)
        self.x = np.array((z[0], z[1], z[2], z[3], 0.0, 0.0, 0.0), dtype=FLOAT)
        self.P = np.zeros((7, 7), dtype=FLOAT)
        R = measurement_noise(box, width, height)
        for i in range(4):
            self.P[i, i] = R[i, i]
        self.P[4, 4] = self.P[5, 5] = 1.0
        self.P[6, 6] = 0.25

    def _check(self):
        if not (0 < self.x[2] <= 4 and 0 < self.x[3] <= 20):
            raise ValueError("Invalid area or aspect ratio")
        for value in self.x:
            if not finite(value):
                raise ValueError("Non-finite Kalman state")
        for i in range(7):
            if not finite(self.P[i, i]) or self.P[i, i] <= 0:
                raise ValueError("Invalid Kalman covariance")

    def predict(self, dt):
        """Constant velocity; Q from white-noise acceleration."""
        if self.x[2] + self.x[6] * dt <= 0:
            self.x[6] = 0.0
        F = IDENTITY7.copy()
        Q = np.zeros((7, 7), dtype=FLOAT)
        for position, velocity, acceleration in ((0, 4, 0.6), (1, 5, 0.6),
                                                 (2, 6, 0.5)):
            F[position, velocity] = dt
            variance = acceleration * acceleration
            Q[position, position] = variance * dt ** 4 / 4
            Q[position, velocity] = Q[velocity, position] = variance * dt ** 3 / 2
            Q[velocity, velocity] = variance * dt ** 2
        Q[3, 3] = 0.05 ** 2 * dt
        self.x = np.dot(F, self.x)
        self.P = np.dot(np.dot(F, self.P), F.T) + Q
        self._check()

    def update(self, box):
        """Kalman update with the Joseph-form covariance."""
        R = measurement_noise(box, self.width, self.height)
        innovation = measurement(box, self.width, self.height) - self.x[:4]
        K = np.dot(self.P[:, :4], np.linalg.inv(self.P[:4, :4] + R))
        self.x = self.x + np.dot(K, innovation)
        A = IDENTITY7.copy()  # I - K H, where H takes the first four states.
        for row in range(7):
            for column in range(4):
                A[row, column] -= K[row, column]
        self.P = np.dot(np.dot(A, self.P), A.T) + np.dot(np.dot(K, R), K.T)
        self.P = (self.P + self.P.T) * 0.5
        self._check()

    def box(self):
        """(x, y, w, h) in pixels."""
        area = float(self.x[2]) * self.width * self.height
        width = math.sqrt(area * float(self.x[3]))
        height = area / width
        center_x = float(self.x[0]) * self.width
        center_y = float(self.x[1]) * self.height
        return (center_x - width / 2, center_y - height / 2, width, height)


class Track:
    def __init__(self, track_id, class_id, score, box, width, height):
        self.id, self.class_id, self.score = track_id, class_id, score
        self.last_detection_box = box
        self.filter = BoxKalmanFilter(box, width, height)
        self.hit_streak, self.misses, self.missing_seconds = 1, 0, 0.0
        self.confirmed = MIN_HITS_TO_SHOW <= 1
        self.matched = True


def hungarian_assignment(cost):
    """Minimum-cost row-to-column assignment; needs columns >= rows."""
    rows = len(cost)
    if not rows:
        return []
    columns = len(cost[0])
    row_potential = [0.0] * (rows + 1)
    column_potential = [0.0] * (columns + 1)
    column_row = [0] * (columns + 1)
    previous_column = [0] * (columns + 1)
    for row in range(1, rows + 1):
        column_row[0] = row
        column = 0
        best = [1e30] * (columns + 1)
        visited = [False] * (columns + 1)
        while True:
            visited[column] = True
            current_row = column_row[column]
            change, next_column = 1e30, 0
            for candidate in range(1, columns + 1):
                if visited[candidate]:
                    continue
                reduced = (cost[current_row - 1][candidate - 1]
                           - row_potential[current_row] - column_potential[candidate])
                if reduced < best[candidate]:
                    best[candidate] = reduced
                    previous_column[candidate] = column
                if best[candidate] < change:
                    change, next_column = best[candidate], candidate
            for candidate in range(columns + 1):
                if visited[candidate]:
                    row_potential[column_row[candidate]] += change
                    column_potential[candidate] -= change
                else:
                    best[candidate] -= change
            column = next_column
            if column_row[column] == 0:
                break
        while True:
            prior = previous_column[column]
            column_row[column] = column_row[prior]
            column = prior
            if column == 0:
                break

    assignment = [-1] * rows
    for column in range(1, columns + 1):
        if column_row[column]:
            assignment[column_row[column] - 1] = column - 1
    return assignment


def pair_cost(predicted, box):
    """1.25 - (IoU + 0.25 / (1 + d)) if the pair passes the gate, else None.

    d is the center distance over the mean box side. Gate: IoU >= 0.1 or
    d <= 0.8.
    """
    overlap = box_iou(predicted, box)
    dx = predicted[0] + predicted[2] / 2 - box[0] - box[2] / 2
    dy = predicted[1] + predicted[3] / 2 - box[1] - box[3] / 2
    size = max(8.0, (predicted[2] + predicted[3] + box[2] + box[3]) / 4)
    distance = math.sqrt(dx * dx + dy * dy) / size
    if overlap < 0.1 and distance > 0.8:
        return None
    return 1.25 - (overlap + 0.25 / (1.0 + distance))


class TrackManager:
    def __init__(self, new_scores=NEW_SCORE_BY_CLASS,
                 update_scores=UPDATE_SCORE_BY_CLASS):
        self.new_scores = new_scores
        self.update_scores = update_scores
        self.tracks = []
        self.next_id = 1
        self.frame_size = None

    def step(self, detections, width, height, dt):
        """One frame. detections: [(class_id, score, (x, y, w, h))] in pixels;
        dt: seconds since the previous frame, None for the first. Returns every
        track, confirmed or not."""
        if self.frame_size != (width, height) or dt is None or \
                not 0 < dt <= MAX_FRAME_GAP_SECONDS:
            self.tracks = []
        self.frame_size = (width, height)
        usable = [(class_id, float(score), box) for class_id, score, box in detections
                  if score >= self.update_scores[class_id]
                  and valid_box(box, width, height)]
        # Best score first; ties keep input order. int8 scores often tie and
        # MicroPython's sort is not stable, so the key includes the index to
        # make the board and the desktop replay agree.
        order = sorted(range(len(usable)), key=lambda i: (-usable[i][1], i))
        usable = [usable[i] for i in order[:MAX_TRACKS * 2]]

        alive = []
        for track in self.tracks:
            try:
                track.filter.predict(dt)
            except (ValueError, OverflowError):
                continue
            track.matched = False
            track.misses += 1
            track.missing_seconds += dt
            alive.append(track)
        self.tracks = alive

        # Rows: tracks. Columns: detections, then one "unmatched" per track.
        track_count, detection_count = len(self.tracks), len(usable)
        costs = []
        for track in self.tracks:
            predicted = track.filter.box()
            group = CLASS_GROUP[track.class_id]
            row = [INVALID_COST] * detection_count + [UNMATCHED_COST] * track_count
            for di, (class_id, _, box) in enumerate(usable):
                if CLASS_GROUP[class_id] == group:
                    cost = pair_cost(predicted, box)
                    if cost is not None:
                        row[di] = cost
            costs.append(row)
        assignment = hungarian_assignment(costs) if detection_count else []

        used, failed = set(), set()
        for ti, di in enumerate(assignment):
            if di >= detection_count or costs[ti][di] == INVALID_COST:
                continue
            track = self.tracks[ti]
            class_id, score, box = usable[di]
            try:
                track.filter.update(box)
            except (ValueError, OverflowError):
                failed.add(ti)
                continue
            track.class_id, track.score = class_id, score
            track.last_detection_box = box
            track.hit_streak += 1
            if track.hit_streak >= MIN_HITS_TO_SHOW:
                track.confirmed = True
            track.misses, track.missing_seconds = 0, 0.0
            track.matched = True
            used.add(di)
        for track in self.tracks:
            if not track.matched:
                track.hit_streak = 0

        self.tracks = [track for i, track in enumerate(self.tracks)
                       if i not in failed and track.misses <= MAX_MISSES
                       and track.missing_seconds <= MAX_MISSING_SECONDS]
        for di, (class_id, score, box) in enumerate(usable):
            if di in used or score < self.new_scores[class_id] or \
                    len(self.tracks) >= MAX_TRACKS:
                continue
            group = CLASS_GROUP[class_id]
            if any(CLASS_GROUP[track.class_id] == group
                   and box_iou(track.filter.box(), box) > 0.7
                   for track in self.tracks):
                continue  # Same object as an existing track.
            self.tracks.append(Track(self.next_id, class_id, score, box, width, height))
            self.next_id += 1
        return self.tracks


def tracker_params():
    """Tracker settings for meta.json (the desktop replay compares them)."""
    return {
        "new_score_by_class": NEW_SCORE_BY_CLASS,
        "update_score_by_class": UPDATE_SCORE_BY_CLASS,
        "class_group": CLASS_GROUP,
        "max_tracks": MAX_TRACKS,
        "max_misses": MAX_MISSES,
        "max_missing_seconds": MAX_MISSING_SECONDS,
        "max_frame_gap_seconds": MAX_FRAME_GAP_SECONDS,
        "min_hits_to_show": MIN_HITS_TO_SHOW,
    }


# ---- TTC: scale method ----------------------------------------------------------

def scale_sigma(width_px):
    """Standard deviation of ln(w) for a detection w pixels wide."""
    return max(TTC_WIDTH_SIGMA_PX / width_px, TTC_MIN_SIGMA_ELL)


class ScaleTTCFilter:
    """EKF on [ell, lam]: ell = ln(box width), lam = d(ell)/dt = 1 / TTC.

    Prediction assumes a constant closing speed, so the TTC drops by dt:
    lam' = lam / (1 - lam dt) and ell' = ell - ln(1 - lam dt). This is the
    exact solution of lam' = lam^2; for a small lam dt it is the linear
    model. Contact within a step (lam dt >= 1) has no solution, so a step
    longer than half the TTC is cut to half the TTC (g >= 0.5); that doubles
    lam, so TTCManager drops a filter below TTC_MIN_SECONDS.
    P is [[p00, p01], [p01, p11]].
    """

    def __init__(self, width_px):
        self.ell = math.log(width_px)
        self.lam = 0.0
        self.p00 = scale_sigma(width_px) ** 2
        self.p01 = 0.0
        self.p11 = TTC_SIGMA_LAMBDA ** 2
        self.rejects = 0  # Rejected widths in a row.
        self.idle_seconds = 0.0  # Since the last accepted width.
        self.age_seconds = 0.0
        self.updates = 0  # Accepted widths.
        self.aspect = None  # box_aspect() of the previous frame's box.

    def predict(self, dt):
        self.idle_seconds += dt
        self.age_seconds += dt
        g = 1.0 - min(self.lam * dt, 0.5)
        a, b = dt / g, 1.0 / (g * g)  # Jacobian F = [[1, a], [0, b]].
        q = TTC_Q_LAMBDA
        p00 = self.p00 + 2.0 * a * self.p01 + a * a * self.p11 + q * dt ** 3 / 3.0
        p01 = b * (self.p01 + a * self.p11) + q * dt * dt / 2.0
        self.p11 = b * b * self.p11 + q * dt
        self.p00, self.p01 = p00, p01
        self.ell -= math.log(g)
        self.lam /= g

    def update(self, width_px):
        """Kalman update with ln(width_px). False (and no update) when the
        width is more than TTC_GATE_SIGMA off the prediction."""
        s = self.p00 + scale_sigma(width_px) ** 2
        innovation = math.log(width_px) - self.ell
        if innovation * innovation > TTC_GATE_SIGMA * TTC_GATE_SIGMA * s:
            self.rejects += 1
            return False
        k0, k1 = self.p00 / s, self.p01 / s
        self.ell += k0 * innovation
        self.lam += k1 * innovation
        self.p11 -= k1 * self.p01
        self.p01 -= k0 * self.p01
        self.p00 -= k0 * self.p00
        self.rejects = 0
        self.idle_seconds = 0.0
        self.updates += 1
        return True

    def shape_changed(self, aspect):
        """True when ln(h / w) moved more than TTC_SHAPE_SIGMA since the
        previous frame's box (both from box_aspect())."""
        if aspect is None or self.aspect is None:
            return False
        change = aspect[0] - self.aspect[0]
        return change * change > TTC_SHAPE_SIGMA * TTC_SHAPE_SIGMA * (aspect[1] + self.aspect[1])

    def ready(self):
        """True once lambda counts for warnings (warm-up over)."""
        return self.updates >= TTC_READY_UPDATES and self.age_seconds >= TTC_READY_SECONDS

    def sigma_lambda(self):
        return math.sqrt(self.p11)

    def ttc(self):
        """Seconds to contact, or None when not closing in (lam <= 0)."""
        return 1.0 / self.lam if self.lam > 0 else None


def scale_width(track, frame_width):
    """The width of the track's detection this frame, or None if it has none
    or the box is too narrow or cut off by the left or right edge."""
    if not track.matched:
        return None
    x, _, w, _ = track.last_detection_box
    if w < TTC_MIN_WIDTH_PX or x < TTC_EDGE_PX or x + w > frame_width - TTC_EDGE_PX:
        return None
    return w


def box_aspect(box, frame_height):
    """(ln(h / w), its variance) of a detection box, or None when its top or
    bottom is cut by the frame edge (the height is then not the object's)."""
    _, y, w, h = box
    if y < TTC_EDGE_PX or y + h > frame_height - TTC_EDGE_PX:
        return None
    return math.log(h / w), scale_sigma(w) ** 2 + scale_sigma(h) ** 2


class TTCManager:
    """One ScaleTTCFilter per track id. step() runs after TrackManager.step()
    with the same dt. A filter is dropped with its track, or after
    TTC_MAX_IDLE_SECONDS without a width (e.g. a box cut by the frame edge):
    its lambda is stale by then, and predicting alone would run into contact.
    It is also dropped when its predicted TTC falls below TTC_MIN_SECONDS;
    the next width starts a new filter (with a new warm-up).
    A width whose box changed shape since the previous frame is skipped
    (SCALE_SHAPE); the shape is compared between consecutive frames only."""

    def __init__(self):
        self.filters = {}  # track id -> ScaleTTCFilter
        self.status = {}   # track id -> SCALE_* for the latest frame

    def step(self, tracks, dt, frame_width, frame_height):
        filters, status = {}, {}
        for track in tracks:
            scale = self.filters.get(track.id)
            width = scale_width(track, frame_width)
            aspect = None if width is None else box_aspect(track.last_detection_box, frame_height)
            if scale is not None:
                scale.predict(dt)
                if (scale.idle_seconds > TTC_MAX_IDLE_SECONDS
                        or scale.lam * TTC_MIN_SECONDS > 1.0):
                    scale = None
            if width is None:
                state = SCALE_PREDICTED
            elif scale is not None and scale.shape_changed(aspect):
                state = SCALE_SHAPE
            elif scale is not None and scale.update(width):
                state = SCALE_UPDATED
            elif scale is not None and scale.rejects < TTC_MAX_REJECTS:
                state = SCALE_REJECTED
            else:  # A new track, or the width kept failing the gate.
                scale, state = ScaleTTCFilter(width), SCALE_STARTED
            if scale is not None:
                scale.aspect = aspect
                filters[track.id] = scale
            status[track.id] = state
        self.filters, self.status = filters, status


def ttc_params():
    """TTC settings for meta.json (the desktop replay compares them)."""
    return {
        "edge_px": TTC_EDGE_PX,
        "min_width_px": TTC_MIN_WIDTH_PX,
        "width_sigma_px": TTC_WIDTH_SIGMA_PX,
        "min_sigma_ell": TTC_MIN_SIGMA_ELL,
        "q_lambda": TTC_Q_LAMBDA,
        "sigma_lambda": TTC_SIGMA_LAMBDA,
        "gate_sigma": TTC_GATE_SIGMA,
        "max_rejects": TTC_MAX_REJECTS,
        "max_idle_seconds": TTC_MAX_IDLE_SECONDS,
        "min_seconds": TTC_MIN_SECONDS,
        "shape_sigma": TTC_SHAPE_SIGMA,
        "ready_seconds": TTC_READY_SECONDS,
        "ready_updates": TTC_READY_UPDATES,
    }


# ---- Ego motion (the IMU part of M3 that M5 needs) ----------------------------

def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


class EgoMotion:
    """The horizon row (from car boxes), the heading column path_u (from
    approached vehicles) and the yaw rate (from the gyro).

    step() runs at the end of a frame with its tracks, TTC filters and IMU
    reads [(t_ms, (pitch, roll, gyro, acc))]; the next frame uses the result.
    The replay feeds the reads of *_imu.csv the same way."""

    def __init__(self):
        self.horizon = HORIZON_V0_PX
        self.horizon_seed = []  # The first HORIZON_SEED_BOXES samples.
        self.path_u = PATH_U0_PX
        self.yaw_left = 0.0  # rad/s, averaged (see step())
        self.yaw_t_ms = None

    def step(self, tracks, ttc, samples, frame_width, frame_height):
        ratio = HORIZON_CAR_RATIO
        straight = abs(math.degrees(self.yaw_left)) <= PATH_MAX_YAW_DPS
        for track in tracks:
            if not (track.confirmed and track.matched and track.class_id in (BUS, CAR, TRUCK)):
                continue
            x, y, w, h = track.last_detection_box
            if x < TTC_EDGE_PX or x + w > frame_width - TTC_EDGE_PX:
                continue
            scale = ttc.filters.get(track.id)
            if straight and scale is not None and scale.ready() and \
                    ttc.status[track.id] == SCALE_UPDATED and scale.lam >= PATH_MIN_LAMBDA:
                # A vehicle at a constant lateral offset moves away from the
                # heading column as u - u_heading = (du/dt - f w) / lambda.
                u = float(track.filter.x[0]) * frame_width
                du = float(track.filter.x[4]) * frame_width
                heading = u - (du - FOCAL_PX * self.yaw_left) / scale.lam
                if abs(heading - self.path_u) <= PATH_MAX_OFFSET_PX:
                    self.path_u += PATH_STEP_PX if heading > self.path_u else -PATH_STEP_PX
            if track.class_id != CAR or w < HORIZON_MIN_WIDTH_PX or h < HORIZON_MIN_ASPECT * w \
                    or y + h > frame_height - TTC_EDGE_PX:
                continue
            sample = y + h - ratio * w
            if len(self.horizon_seed) < HORIZON_SEED_BOXES:
                self.horizon_seed.append(sample)
                self.horizon = median(self.horizon_seed)
            elif sample > self.horizon:
                self.horizon += HORIZON_STEP_PX
            else:
                self.horizon -= HORIZON_STEP_PX
        rates = [gyro[GYRO_YAW_AXIS] - GYRO_YAW_BIAS_DPS
                 for _, (_, _, gyro, _) in samples if gyro is not None]
        if not rates:
            return
        rate, t_ms = math.radians(sum(rates) / len(rates)), samples[-1][0]
        if self.yaw_t_ms is None:
            self.yaw_left = rate
        else:
            towards_zero = rate * self.yaw_left < self.yaw_left * self.yaw_left
            tau = YAW_RELEASE_TAU_SECONDS if towards_zero else YAW_TAU_SECONDS
            weight = min(1.0, (t_ms - self.yaw_t_ms) / (1000.0 * tau))
            self.yaw_left += weight * (rate - self.yaw_left)
        self.yaw_t_ms = t_ms

    def snapshot(self):
        """(horizon, path_u, yaw_left) for the log."""
        return self.horizon, self.path_u, self.yaw_left


# ---- CIPV ---------------------------------------------------------------------

def path_limit(range_m, extra=0.0):
    """Largest gap_m of a track in the path at range_m (extra: the exit)."""
    return (CIPV_PATH_HALF_WIDTH_M + extra
            + min(CIPV_MARGIN_M + CIPV_MARGIN_PER_M * range_m, CIPV_MARGIN_MAX_M))


def warn_limit(range_m):
    """Largest gap_m of a track in the warning zone at range_m."""
    return CIPV_WARN_FRACTION * path_limit(range_m)


def bend_bearing(yaw_left, seconds):
    """Bearing (rad, left positive) of the point the ego reaches in `seconds`
    (None: never) turning at yaw_left for CIPV_TURN_SECONDS, then straight
    on: w T / 2 during the turn, then along its tangent towards
    w CIPV_TURN_SECONDS, so the path's edges have no corner."""
    turn = CIPV_TURN_SECONDS
    if seconds is None:
        return yaw_left * turn
    if seconds <= turn:
        return yaw_left * seconds / 2
    return yaw_left * turn * (1.0 - turn / (2.0 * seconds))


def path_geometry(track, scale, ego, frame_height):
    """(gap_m, range_m): how far the track's side nearer the ego path is from
    the path's centre line (negative: the track covers it), and its distance.

    The latest detection box gives the position, not the Kalman box: after a
    miss the prediction can slide and shrink (1121 c5 f342-344). A pixel at
    the box bottom is CAMERA_HEIGHT_M / (v_b - horizon) metres wide, but never
    narrower than the class width over the box width (the object is at least
    that far) and never wider than the class's widest box (at most that far);
    with the bottom cut off or near the horizon only the width counts. The near side is the outer edge minus CIPV_TYPICAL_WIDTH_M, or
    the inner edge if that is farther. The path turns by ego.yaw_left: the
    ego reaches the point at bend_bearing() after T seconds, T = the TTC
    (never, when not closing in)."""
    x, y, w, h = track.last_detection_box
    metres_per_px = CIPV_CLASS_WIDTH_M[track.class_id] / w
    ground = y + h - ego.horizon
    if y + h <= frame_height - TTC_EDGE_PX and ground >= CIPV_MIN_GROUND_PX:
        metres_per_px = max(metres_per_px, CAMERA_HEIGHT_M / ground)
    metres_per_px = min(metres_per_px, CIPV_CLASS_MAX_WIDTH_M[track.class_id] / w)
    ahead = 1.0 / scale.lam if scale is not None and scale.lam > 0 else None
    path_u = ego.path_u - FOCAL_PX * bend_bearing(ego.yaw_left, ahead)
    left = (x - path_u) * metres_per_px
    right = (x + w - path_u) * metres_per_px
    width_m = CIPV_TYPICAL_WIDTH_M[track.class_id]
    if left >= 0:      # Right of the path; its right edge is the near corner.
        gap = max(left, right - width_m)
    elif right <= 0:   # Left of the path.
        gap = max(-right, -left - width_m)
    else:              # Covers the centre line.
        gap = max(left, -right)
    return gap, FOCAL_PX * metres_per_px


def measured(track, frame_width):
    """True when the track had a detection within CIPV_MAX_MISSING_SECONDS,
    wide enough and not cut by the left or right edge (a cut box's width and
    centre are not the object's)."""
    x, _, w, _ = track.last_detection_box
    return (track.missing_seconds <= CIPV_MAX_MISSING_SECONDS and w >= TTC_MIN_WIDTH_PX
            and x >= TTC_EDGE_PX and x + w <= frame_width - TTC_EDGE_PX)


class CIPVSelector:
    """Chooses the CIPV each frame, after TTCManager.step().

    Candidates: confirmed, measured() and in the path (gap_m within
    path_limit() at their range; CIPV_EXIT_EXTRA_M more for the CIPV itself).
    `inside` holds the measured tracks in the warning zone (warn_limit()),
    the ones M6 may warn for. Only a candidate with a detection this frame can
    become the CIPV, so a predicted box never takes over. The best candidate,
    one inside first and then the nearest, becomes the CIPV at once when there
    is none; a challenger must stay nearest for
    CIPV_SWITCH_SECONDS, unless it is nearer than CIPV_CUT_IN_RATIO times the
    CIPV's range. A CIPV that leaves the path is dropped at once; one that is
    not measured (missed, gone, cut by the edge) is held for
    CIPV_HOLD_SECONDS. While held, a newer track (matched, measured, in the
    path) whose detection overlaps the CIPV's last one by CIPV_HANDOVER_IOU
    takes over, of any class group, and gets the CIPV's TTC filter when its
    width passes that filter's gate (no new warm-up). A track at the path's
    edge therefore never displaces one in the warning zone."""

    def __init__(self):
        self.id = None
        self.state = CIPV_NONE
        self.geometry = {}    # track id -> (gap_m, range_m), every track
        self.in_path = set()  # ids of this frame's candidates
        self.inside = set()   # ids of measured tracks within warn_limit()
        self.box = None       # the CIPV's detection box when last measured
        self.range_m = None   # and its range then
        self.newest_id = 0    # highest track id when the CIPV was last measured
        self.filter = None    # the CIPV's TTC filter
        self.held_seconds = 0.0
        self.challenger, self.challenger_seconds = None, 0.0

    def _take(self, track, ttc, state):
        self.id, self.state = track.id, state
        self.box, self.range_m = track.last_detection_box, self.geometry[track.id][1]
        self.newest_id = max(self.newest_id, track.id)
        self.filter = ttc.filters.get(track.id)
        self.held_seconds = 0.0
        self.challenger, self.challenger_seconds = None, 0.0

    def _drop(self):
        self.id, self.state, self.box, self.range_m, self.filter = None, CIPV_NONE, None, None, None
        self.held_seconds = 0.0
        self.challenger, self.challenger_seconds = None, 0.0

    def step(self, tracks, ttc, ego, dt, frame_width, frame_height):
        if dt is None:  # First frame or a reset tracker.
            self._drop()
            dt = 0.0
        self.geometry, self.in_path, self.inside = {}, set(), set()
        current = best = None
        for track in tracks:
            geometry = path_geometry(track, ttc.filters.get(track.id), ego, frame_height)
            self.geometry[track.id] = geometry
            if track.id == self.id:
                current = track
            if not ((track.confirmed or track.id == self.id) and measured(track, frame_width)):
                continue
            if geometry[0] <= warn_limit(geometry[1]):
                self.inside.add(track.id)
            if geometry[0] <= path_limit(geometry[1], CIPV_EXIT_EXTRA_M if track.id == self.id
                                         else 0.0):
                self.in_path.add(track.id)
                if (track.matched or track.id == self.id) and \
                        (best is None or self._rank(track.id) < self._rank(best.id)):
                    best = track

        if current is not None and current.id in self.in_path:
            self.box, self.range_m = current.last_detection_box, self.geometry[current.id][1]
            self.filter = ttc.filters.get(current.id)
            if current.matched:  # Tracks started while it is missed may be it.
                self.newest_id = max(track.id for track in tracks)
            self.held_seconds, self.state = 0.0, CIPV_MEASURED
            if best is current:
                self.challenger, self.challenger_seconds = None, 0.0
            elif self.geometry[best.id][1] < CIPV_CUT_IN_RATIO * self.range_m:
                self._take(best, ttc, CIPV_MEASURED)
            elif self.challenger == best.id:
                self.challenger_seconds += dt
                if self.challenger_seconds >= CIPV_SWITCH_SECONDS:
                    self._take(best, ttc, CIPV_MEASURED)
            else:
                self.challenger, self.challenger_seconds = best.id, 0.0
            return

        if self.id is not None and (current is None or not measured(current, frame_width)) \
                and self.held_seconds + dt <= CIPV_HOLD_SECONDS:
            self.held_seconds += dt
            if current is not None:
                self.filter = ttc.filters.get(current.id)
            elif self.filter is not None:
                self.filter.predict(dt)  # TTCManager dropped it with the track.
            if best is not None and self.geometry[best.id][1] < CIPV_CUT_IN_RATIO * self.range_m:
                self._take(best, ttc, CIPV_MEASURED)
                return
            new = self._handover(tracks, frame_width)
            if new is None:
                self.state = CIPV_HELD
                return
            self._give_filter(new, ttc, frame_width, frame_height)
            self._take(new, ttc, CIPV_HANDOVER)
            return

        if best is not None:  # No CIPV, it left the path, or the hold is over.
            self._take(best, ttc, CIPV_MEASURED)
        else:
            self._drop()

    def _rank(self, track_id):
        """Candidates in the warning zone first, then the nearest."""
        return track_id not in self.inside, self.geometry[track_id][1]

    def _handover(self, tracks, frame_width):
        new, best_iou = None, CIPV_HANDOVER_IOU
        for track in tracks:
            gap, distance = self.geometry[track.id]
            if track.id <= self.newest_id or not track.matched \
                    or not measured(track, frame_width) \
                    or gap > path_limit(distance, CIPV_EXIT_EXTRA_M):
                continue
            overlap = box_iou(self.box, track.last_detection_box)
            if overlap >= best_iou:
                new, best_iou = track, overlap
        return new

    def _give_filter(self, track, ttc, frame_width, frame_height):
        """The held CIPV's TTC filter continues on the track that took over,
        if it is still usable by TTCManager's rules and the track's width
        passes its gate."""
        scale, width = self.filter, scale_width(track, frame_width)
        if scale is None or width is None or scale.idle_seconds > TTC_MAX_IDLE_SECONDS \
                or scale.lam * TTC_MIN_SECONDS > 1.0 or not scale.update(width):
            return
        scale.aspect = box_aspect(track.last_detection_box, frame_height)
        ttc.filters[track.id] = scale
        ttc.status[track.id] = SCALE_UPDATED


def cipv_params():
    """Mount, ego-motion and CIPV settings for meta.json."""
    return {
        "focal_px": FOCAL_PX,
        "path_u0_px": PATH_U0_PX,
        "path_step_px": PATH_STEP_PX,
        "path_min_lambda": PATH_MIN_LAMBDA,
        "path_max_yaw_dps": PATH_MAX_YAW_DPS,
        "path_max_offset_px": PATH_MAX_OFFSET_PX,
        "camera_height_m": CAMERA_HEIGHT_M,
        "horizon_car_ratio": HORIZON_CAR_RATIO,
        "horizon_v0_px": HORIZON_V0_PX,
        "horizon_seed_boxes": HORIZON_SEED_BOXES,
        "horizon_step_px": HORIZON_STEP_PX,
        "horizon_min_width_px": HORIZON_MIN_WIDTH_PX,
        "horizon_min_aspect": HORIZON_MIN_ASPECT,
        "gyro_yaw_axis": GYRO_YAW_AXIS,
        "gyro_yaw_bias_dps": GYRO_YAW_BIAS_DPS,
        "yaw_tau_seconds": YAW_TAU_SECONDS,
        "yaw_release_tau_seconds": YAW_RELEASE_TAU_SECONDS,
        "path_half_width_m": CIPV_PATH_HALF_WIDTH_M,
        "warn_fraction": CIPV_WARN_FRACTION,
        "margin_m": CIPV_MARGIN_M,
        "margin_per_m": CIPV_MARGIN_PER_M,
        "margin_max_m": CIPV_MARGIN_MAX_M,
        "exit_extra_m": CIPV_EXIT_EXTRA_M,
        "class_width_m": CIPV_CLASS_WIDTH_M,
        "class_max_width_m": CIPV_CLASS_MAX_WIDTH_M,
        "typical_width_m": CIPV_TYPICAL_WIDTH_M,
        "min_ground_px": CIPV_MIN_GROUND_PX,
        "max_missing_seconds": CIPV_MAX_MISSING_SECONDS,
        "turn_seconds": CIPV_TURN_SECONDS,
        "switch_seconds": CIPV_SWITCH_SECONDS,
        "cut_in_ratio": CIPV_CUT_IN_RATIO,
        "hold_seconds": CIPV_HOLD_SECONDS,
        "handover_iou": CIPV_HANDOVER_IOU,
    }


# ---- Warning ------------------------------------------------------------------

class WarningLogic:
    """The warning level from the CIPV's TTC filter, after
    CIPVSelector.step(). The settings are arguments so the replay can compare
    several at once."""

    def __init__(self, k=WARN_K, ttc_seconds=WARN_TTC_SECONDS,
                 persist_seconds=WARN_PERSIST_SECONDS,
                 release_seconds=WARN_RELEASE_SECONDS, min_hold_seconds=WARN_MIN_HOLD_SECONDS):
        self.k, self.ttc_seconds, self.persist_seconds = k, ttc_seconds, persist_seconds
        self.release_seconds, self.min_hold_seconds = release_seconds, min_hold_seconds
        self.level = 0
        self.lambda_c = None  # lambda - k sigma of the CIPV's ready filter
        self.target = None    # the CIPV the timers belong to
        self.last_cipv = None  # the latest CIPV that was not none
        self.since = [None] * len(ttc_seconds)  # how long each level's condition held
        self.held_seconds = 0.0         # at the current level
        self.releasing_seconds = None   # below the current level's support

    def step(self, cipv, ttc, dt):
        if dt is None:  # First frame or a reset tracker.
            self.__init__(self.k, self.ttc_seconds, self.persist_seconds,
                          self.release_seconds, self.min_hold_seconds)
            dt = 0.0
        if cipv.id != self.target and cipv.state != CIPV_HANDOVER:
            self.since = [None] * len(self.ttc_seconds)  # Another object.
        self.target = cipv.id
        # The level belongs to the latest CIPV: once another object takes its
        # place, directly or after a gap without a CIPV, only that object's
        # lambda keeps it (1121 c5 f398-407: a passed SUV's level 2 stayed on
        # a receding car; 1119 c7 f82: an alley SUV's on a far car). Losing
        # the CIPV (none) still releases slowly: a lead car that fills the
        # frame just before contact is cut by the edges and dropped.
        switched = cipv.id is not None and self.last_cipv is not None and \
            cipv.id != self.last_cipv and cipv.state != CIPV_HANDOVER
        if cipv.id is not None:
            self.last_cipv = cipv.id
        scale = None if cipv.id is None else ttc.filters.get(cipv.id)
        ready = scale is not None and scale.ready()
        inside = cipv.id in cipv.inside
        self.lambda_c = scale.lam - self.k * scale.sigma_lambda() if ready else None
        measured = ready and inside and cipv.state != CIPV_HELD and \
            ttc.status[cipv.id] == SCALE_UPDATED
        # Seen outside the warning zone, the CIPV starts over: two frames
        # inside around one outside gave level 2 (1121 c8 f397-399 #549).
        outside = cipv.state == CIPV_MEASURED and not inside

        wanted = 0
        for i, seconds in enumerate(self.ttc_seconds):
            if self.since[i] is not None:
                self.since[i] += dt
            if not ready or outside:
                self.since[i] = None
            elif measured:
                if self.lambda_c * seconds <= 1.0:  # Conservative TTC >= threshold.
                    self.since[i] = None
                elif self.since[i] is None:
                    self.since[i] = 0.0
                if self.since[i] is not None and self.since[i] >= self.persist_seconds - 1e-6:
                    wanted = i + 1
        self.held_seconds += dt
        if wanted > self.level:
            self.level, self.held_seconds, self.releasing_seconds = wanted, 0.0, None
            return

        support = 0
        if scale is not None and inside:
            lambda_c = scale.lam - self.k * scale.sigma_lambda()  # Also while warming up.
            for i, seconds in enumerate(self.ttc_seconds):
                if lambda_c * seconds > 1.0:
                    support = i + 1
        if support >= self.level:
            self.releasing_seconds = None
            return
        if switched:
            self.level, self.held_seconds, self.releasing_seconds = support, 0.0, None
            return
        self.releasing_seconds = 0.0 if self.releasing_seconds is None \
            else self.releasing_seconds + dt
        if self.releasing_seconds >= self.release_seconds - 1e-6 and \
                self.held_seconds >= self.min_hold_seconds - 1e-6:
            self.level, self.held_seconds, self.releasing_seconds = support, 0.0, None


def warning_params():
    """Warning settings for meta.json."""
    return {
        "k": WARN_K,
        "ttc_seconds": WARN_TTC_SECONDS,
        "persist_seconds": WARN_PERSIST_SECONDS,
        "release_seconds": WARN_RELEASE_SECONDS,
        "min_hold_seconds": WARN_MIN_HOLD_SECONDS,
    }


LEVEL_COLORS = ((255, 255, 255), (255, 255, 0), (255, 0, 0))  # Level 0, 1, 2.


def draw_tracks(image, tracks, ttc, cipv, warning, draw_predictions):
    """Confirmed tracks: the CIPV in its warning level's color (white, yellow,
    red) with "CIPV" and its ready TTC (below TTC_SHOW_SECONDS), other in-path
    tracks in their class color, the rest and tracks without a detection this
    frame ("pred") gray."""
    boxes, labels, colors = [], [], []
    for track in tracks:
        box = clip_box(track.filter.box(), image.width(), image.height())
        if not (track.confirmed or track.id == cipv.id) or box is None:
            continue
        # draw_predictions needs integer pixels (TypeError on firmware v5.0.1).
        x1, y1 = round(box[0]), round(box[1])
        x2, y2 = round(box[0] + box[2]), round(box[1] + box[3])
        if x2 <= x1 or y2 <= y1:
            continue
        label = "%s #%d%s" % (LABELS[track.class_id], track.id, "" if track.matched else " pred")
        if track.id == cipv.id:
            scale = ttc.filters.get(track.id)
            seconds = scale.ttc() if scale is not None and scale.ready() else None
            if seconds is not None and seconds < TTC_SHOW_SECONDS:
                label += " %.1fs" % seconds
            label, color = "CIPV " + label, LEVEL_COLORS[warning.level]
        elif track.matched and track.id in cipv.in_path:
            color = COLORS[track.class_id]
        else:
            color = (128, 128, 128)
        boxes.append((x1, y1, x2 - x1, y2 - y1))
        labels.append(label)
        colors.append(color)
    if boxes:
        draw_predictions(image, boxes, labels, colors, format=None)


# ---- Logs ---------------------------------------------------------------------

def _value(value, pattern):
    return "" if value is None else pattern % value


def _coord(value):
    # NMS boxes are integer pixels; writing them as integers keeps them exact.
    return "%d" % value if isinstance(value, int) else "%.3f" % value


def _imu_fields(frame, t_ms, imu_values):
    pitch, roll, gyro, acc = imu_values
    fields = ["%d" % frame, "%d" % t_ms, "%.2f" % pitch, "%.2f" % roll]
    fields.extend(_value(v, "%.2f") for v in (gyro or (None, None, None)))
    fields.extend(_value(v, "%.1f") for v in (acc or (None, None, None)))
    return fields


def frame_row(frame, t_ms, imu_values, stage_ms, max_score, ego, cipv, warning):
    """ego: EgoMotion.snapshot() that cipv used this frame."""
    horizon, path_u, yaw_left = ego
    fields = _imu_fields(frame, t_ms, imu_values)
    fields.extend(_value(v, "%.2f") for v in stage_ms)
    fields.extend(("%.4f" % max_score, "%.2f" % horizon, "%.2f" % path_u,
                   "%.3f" % math.degrees(yaw_left),
                   _value(cipv.id, "%d"), "%d" % cipv.state, "%d" % warning.level,
                   _value(warning.lambda_c, "%.6f")))
    return ",".join(fields) + "\n"


def imu_rows(frame, samples):
    return "".join(",".join(_imu_fields(frame, t_ms, values)) + "\n"
                   for t_ms, values in samples)


def detection_rows(frame, detections):
    return "".join("%d,%d,%.6f,%s\n" % (frame, class_id, score,
                                         ",".join(_coord(v) for v in box))
                   for class_id, score, box in detections)


def track_rows(frame, t_ms, tracks, ttc, cipv):
    rows = []
    for track in tracks:
        kf = ",".join("%.3f" % v for v in track.filter.box())
        det = (",".join(_coord(v) for v in track.last_detection_box)
               + ",%.6f" % track.score) if track.matched else ",,,,"
        scale = ttc.filters.get(track.id)
        if scale is None:
            scale_fields, ready = ",,,", ""
        else:
            scale_fields = "%.5f,%.6f,%.6f,%s" % (
                scale.ell, scale.lam, scale.sigma_lambda(), _value(scale.ttc(), "%.3f"))
            ready = "1" if scale.ready() else "0"
        gap, distance = cipv.geometry[track.id]
        rows.append("%d,%d,%d,%d,%d,%d,%s,%s,%s,%d,%s,%d,%.3f,%.3f,%d\n" % (
            frame, t_ms, track.id, track.class_id, 1 if track.confirmed else 0,
            1 if track.matched else 0, kf, det, scale_fields, ttc.status[track.id], ready,
            1 if track.id in cipv.in_path else 0, gap, distance,
            1 if track.id == cipv.id else 0))
    return "".join(rows)


class ImuSampler:
    """read() is the frame's own read; poll() reads again between stages when
    IMU_MIN_INTERVAL_MS has passed. take() returns the reads since the last
    take()."""

    def __init__(self, read):
        self._read = read
        self.last_t_ms = None
        self.samples = []  # (t_ms, imu_values)

    def read(self, t_ms):
        values = self._read()
        self.samples.append((t_ms, values))
        self.last_t_ms = t_ms
        return values

    def poll(self, t_ms):
        if self.last_t_ms is None or t_ms - self.last_t_ms >= IMU_MIN_INTERVAL_MS:
            self.read(t_ms)

    def take(self):
        samples, self.samples = self.samples, []
        return samples


class StageTimer:
    """Microseconds per stage for one frame; a stage can be charged twice."""

    def __init__(self, ticks_us, ticks_diff):
        self._ticks_us, self._ticks_diff = ticks_us, ticks_diff
        self.us = [None] * len(STAGES)
        self._t = None

    def start(self):
        self.us = [None] * len(STAGES)
        self._t = self._ticks_us()

    def lap(self, stage):
        now = self._ticks_us()
        elapsed = self._ticks_diff(now, self._t)
        self.us[stage] = elapsed if self.us[stage] is None else self.us[stage] + elapsed
        self._t = now


class ClipLog:
    """The CSV files of one clip. The frame row is written (and flushed) last,
    so every frame in *_frames.csv also has its other rows on the card."""

    def __init__(self, prefix):
        self.files = []
        for suffix, columns in (("_detections.csv", DETECTION_COLUMNS),
                                ("_tracks.csv", TRACK_COLUMNS),
                                ("_imu.csv", IMU_COLUMNS),
                                ("_frames.csv", FRAME_COLUMNS)):
            log_file = open(prefix + suffix, "w")
            self.files.append(log_file)
            log_file.write(",".join(columns) + "\n")
        self.frames = 0  # Also the index of the next frame in the clip's MJPEG.
        self.first_t_ms = self.last_t_ms = None

    def write(self, t_ms, imu_values, imu_samples, stage_ms, detections, tracks,
              ttc, cipv, warning, ego, max_score):
        frame = self.frames
        self.files[0].write(detection_rows(frame, detections))
        self.files[1].write(track_rows(frame, t_ms, tracks, ttc, cipv))
        self.files[2].write(imu_rows(frame, imu_samples))
        self.files[3].write(frame_row(frame, t_ms, imu_values, stage_ms, max_score, ego,
                                      cipv, warning))
        if self.first_t_ms is None:
            self.first_t_ms = t_ms
        self.last_t_ms = t_ms
        self.frames += 1

    def fps(self):
        span = self.last_t_ms - self.first_t_ms if self.frames > 1 else 0
        return (self.frames - 1) * 1000.0 / span if span > 0 else None

    def summary_row(self, clip):
        return "%d,%d,%s,%s,%s\n" % (
            clip, self.frames, _value(self.first_t_ms, "%d"),
            _value(self.last_t_ms, "%d"), _value(self.fps(), "%.2f"))

    def sync(self):
        for log_file in self.files:
            log_file.flush()

    def close(self):
        for log_file in self.files:
            log_file.close()


def write_text(path, text, mode="w"):
    with open(path, mode) as text_file:
        text_file.write(text)


def make_trip_dir():
    # Raise instead of silently recording to internal flash without a card.
    try:
        entries = os.listdir(SD_DIR)
    except OSError:
        raise RuntimeError("microSD not found; insert the card and restart")
    trip = 1
    while "%s%02d" % (TRIP_PREFIX, trip) in entries:
        trip += 1
    folder = "%s/%s%02d" % (SD_DIR, TRIP_PREFIX, trip)
    os.mkdir(folder)
    return folder


def read_imu(imu, has_gyro, has_acc):
    """Pitch/roll in degrees (rotated to the camera by the firmware; pitch is
    positive down near level), gyro in deg/s, acceleration in mg (raw axes).
    Gyro and acceleration are rounded as in the log, so EgoMotion gets the
    same values on the board and in the replay."""
    pitch, roll = imu.pitch(), imu.roll()
    if pitch > 180:
        pitch -= 360
    if roll > 180:
        roll -= 360
    gyro = tuple(round(v / 1000.0, 2) for v in imu.angular_rate_mdps()) if has_gyro else None
    acc = tuple(round(v, 1) for v in imu.acceleration_mg()) if has_acc else None
    return pitch, roll, gyro, acc


def main():
    import csi
    import imu
    import machine
    import mjpeg
    import ml
    import time
    from image import AREA
    from ml.utils import NMS, draw_predictions

    model = ml.Model(MODEL_PATH)
    print(model)  # Shapes, dtypes, scales and zero points.
    postprocess = YoloV8Detect(NMS)
    manager = TrackManager()
    ttc = TTCManager()
    ego = EgoMotion()
    cipv = CIPVSelector()
    warning = WarningLogic()

    camera = csi.CSI()
    camera.reset()
    camera.pixformat(csi.RGB565)
    camera.framesize(csi.VGA)  # PAG7936: 640 x 400.
    camera.snapshot(time=2000)  # Let exposure and white balance settle.
    first = camera.snapshot()
    width, height = first.width(), first.height()

    has_gyro = hasattr(imu, "angular_rate_mdps")
    has_acc = hasattr(imu, "acceleration_mg")
    print("IMU gyro:", has_gyro, "acceleration:", has_acc)

    folder = make_trip_dir()
    write_text(folder + "/meta.json", json.dumps({
        "recorder": RECORDER, "model": MODEL_PATH,
        "input_shape": model.input_shape, "output_shape": model.output_shape,
        "labels": list(LABELS), "score_threshold": SCORE_THRESHOLD,
        "nms_threshold": NMS_THRESHOLD, "tracker": tracker_params(),
        "ttc": ttc_params(), "cipv": cipv_params(), "warning": warning_params(),
        "frame_width": width, "frame_height": height,
        "jpeg_quality": JPEG_QUALITY, "clip_ms": CLIP_MS,
        "record_width": RECORD_WIDTH, "record_height": RECORD_HEIGHT,
        "imu_gyro": has_gyro, "imu_acceleration": has_acc,
        "imu_min_interval_ms": IMU_MIN_INTERVAL_MS,
        "firmware": os.uname().release,
        # The board's clock at the start; it reads 2015 unless the RTC was set.
        "board_clock_start": time.localtime(),
    }))
    write_text(folder + "/clips.csv", ",".join(CLIP_COLUMNS) + "\n")

    led = machine.LED("LED_BLUE")  # Recording.
    warn_led = machine.LED("LED_RED")
    stop_button = machine.Pin("SW", machine.Pin.IN)
    clock = time.clock()
    timer = StageTimer(time.ticks_us, time.ticks_diff)
    sampler = ImuSampler(lambda: read_imu(imu, has_gyro, has_acc))
    report_frames, report_us = 0, [0] * len(STAGES)
    trip_start = time.ticks_ms()
    last_t_ms = None
    clip = 1

    def trip_ms():
        return time.ticks_diff(time.ticks_ms(), trip_start)

    def poll_imu():
        sampler.poll(trip_ms())
        timer.lap(S_IMU_POLL)

    while True:
        prefix = "%s/road_%04d" % (folder, clip)
        video = mjpeg.Mjpeg(prefix + ".mjpeg", width=RECORD_WIDTH, height=RECORD_HEIGHT)
        log = ClipLog(prefix)
        clip_start = last_sync = time.ticks_ms()
        stop_requested = False
        print("Recording:", prefix)
        led.on()
        try:
            while time.ticks_diff(time.ticks_ms(), clip_start) < CLIP_MS:
                if stop_button.value() == 0:
                    stop_requested = True
                    break

                clock.tick()
                timer.start()
                image = camera.snapshot()
                timer.lap(S_SNAPSHOT)
                t_ms = trip_ms()
                imu_values = sampler.read(t_ms)
                video.write(image, hint=AREA, quality=JPEG_QUALITY)
                timer.lap(S_RECORD)
                poll_imu()
                detections = flatten(model.predict([image], callback=postprocess))
                timer.lap(S_MODEL)
                poll_imu()
                dt = None if last_t_ms is None else (t_ms - last_t_ms) / 1000.0
                last_t_ms = t_ms
                tracks = manager.step(detections, width, height, dt)
                timer.lap(S_TRACK)
                ttc.step(tracks, dt, width, height)
                timer.lap(S_TTC)
                ego_used = ego.snapshot()
                cipv.step(tracks, ttc, ego, dt, width, height)
                timer.lap(S_CIPV)
                warning.step(cipv, ttc, dt)
                if warning.level == 0 or (warning.level == 2 and (t_ms // WARN_BLINK_MS) % 2):
                    warn_led.off()
                else:
                    warn_led.on()
                timer.lap(S_WARN)
                poll_imu()
                if DRAW_TRACKS:
                    draw_tracks(image, tracks, ttc, cipv, warning, draw_predictions)
                timer.lap(S_DRAW)
                poll_imu()

                stage_us = timer.us
                imu_samples = sampler.take()
                log.write(t_ms, imu_values, imu_samples,
                          [None if us is None else us / 1000.0 for us in stage_us],
                          detections, tracks, ttc, cipv, warning, ego_used,
                          postprocess.max_score)
                ego.step(tracks, ttc, imu_samples, width, height)  # For the next frame.

                report_frames += 1
                report_us = [total + (us or 0) for total, us in zip(report_us, stage_us)]
                if report_frames == REPORT_FRAMES:
                    print("FPS:", round(clock.fps(), 1), "Frames:", log.frames,
                          "Detections:", len(detections), "Tracks:", len(tracks),
                          "MaxScore: %.3f" % postprocess.max_score,
                          "StageMs:", tuple(round(us / (1000 * report_frames), 1)
                                            for us in report_us))
                    report_frames, report_us = 0, [0] * len(STAGES)

                now = time.ticks_ms()
                if time.ticks_diff(now, last_sync) >= SYNC_MS:
                    video.sync()
                    log.sync()
                    last_sync = now
        finally:
            # MJPEG needs close() to make the clip playable.
            try:
                video.close()
            finally:
                try:
                    log.close()
                    write_text(folder + "/clips.csv", log.summary_row(clip), "a")
                finally:
                    led.off()
                    warn_led.off()

        print("Saved:", prefix, "frames:", log.frames, "fps:", log.fps())
        if stop_requested:
            print("Stopped by SW button. It is now safe to remove power.")
            return
        clip += 1


if __name__ == "__main__":
    main()
