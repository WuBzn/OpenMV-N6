"""M2 on the OpenMV N6: YOLO + Kalman tracker, with the M1 logs plus tracks.

Install the model in ROMFS (OpenMV IDE: Tools -> ROM File System -> Edit
ROMFS on OpenMV Cam). OpenMV IDE can save this file as main.py (Tools -> Save
open script to OpenMV Cam (as main.py)) to record on power-up.
m2_tracker_192.py and m2_tracker_256.py differ only in MODEL_PATH and RECORDER.

Each power-up creates /sdcard/<RECORDER>_trip_NN/ (01, 02, ...):

  meta.json                 model, thresholds, tracker settings, frame size
  clips.csv                 one row per clip: frame count, time span, FPS
  road_NNNN.mjpeg           camera frames before any overlay, one minute each
  road_NNNN_frames.csv      one row per frame: frame, t_ms, IMU, stage timings,
                            model_max_score
  road_NNNN_imu.csv         every IMU read: the frame's own read plus extra
                            reads between stages (at most ~50 Hz)
  road_NNNN_detections.csv  boxes after Soft-NMS, in camera pixels
  road_NNNN_tracks.csv      every track after the tracker step, confirmed or not

frame is the index of the frame in that clip's MJPEG, from 0. t_ms counts
milliseconds from the start of the trip (at snapshot completion) and keeps
counting across clips. The tracker takes dt from t_ms and is not reset between
clips, so code/M7 Replay/m2_tracker_replay.py can replay a trip exactly.

Tracker: SORT, i.e. a Kalman filter on [u, v, area, ratio, du, dv, darea]
plus Hungarian assignment. A track matches detections of its own class group:
bicycle, motorcycle, car, bus and truck are one group (VEHICLE), so a scooter
that the model calls bicycle far away and car close up keeps its ID; person
is its own group. A track shows the class of its latest detection.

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

MODEL_PATH = "/rom/yolo_model_192x192.bin"
RECORDER = "m2_tracker_192"
LABELS = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
COLORS = (
    (255, 0, 0), (255, 128, 0), (0, 255, 255),
    (255, 0, 255), (0, 255, 0), (255, 255, 0),
)
SCORE_THRESHOLD = 0.3  # Lowest UPDATE_SCORE_BY_CLASS; lower boxes are dropped.
NMS_THRESHOLD = 0.1

SD_DIR = "/sdcard"
TRIP_PREFIX = RECORDER + "_trip_"
CLIP_MS = 60 * 1000  # One minute per clip.
SYNC_MS = 10 * 1000  # Flush to the card every 10 seconds.
REPORT_FRAMES = 30   # Print FPS and stage timings to the IDE this often.
JPEG_QUALITY = 75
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

# ---- Log columns --------------------------------------------------------------
STAGES = ("snapshot", "record", "model", "track", "draw", "imu_poll")
S_SNAPSHOT, S_RECORD, S_MODEL, S_TRACK, S_DRAW, S_IMU_POLL = range(len(STAGES))
IMU_COLUMNS = (
    "frame", "t_ms", "pitch_deg", "roll_deg",
    "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
    "acc_x_mg", "acc_y_mg", "acc_z_mg",
)
FRAME_COLUMNS = (IMU_COLUMNS + tuple("stage_ms_" + stage for stage in STAGES)
                 + ("model_max_score",))
DETECTION_COLUMNS = ("frame", "class_id", "score", "x", "y", "w", "h")
TRACK_COLUMNS = ("frame", "t_ms", "track_id", "class_id", "confirmed", "matched",
                 "kf_x", "kf_y", "kf_w", "kf_h",
                 "det_x", "det_y", "det_w", "det_h", "det_score")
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


def draw_tracks(image, tracks, draw_predictions):
    """Confirmed tracks; gray and "pred" when there was no detection this frame."""
    boxes, labels, colors = [], [], []
    for track in tracks:
        box = clip_box(track.filter.box(), image.width(), image.height())
        if not track.confirmed or box is None:
            continue
        # draw_predictions needs integer pixels (TypeError on firmware v5.0.1).
        x1, y1 = round(box[0]), round(box[1])
        x2, y2 = round(box[0] + box[2]), round(box[1] + box[3])
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append((x1, y1, x2 - x1, y2 - y1))
        labels.append("%s #%d%s" % (LABELS[track.class_id], track.id,
                                    "" if track.matched else " pred"))
        colors.append(COLORS[track.class_id] if track.matched else (128, 128, 128))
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


def frame_row(frame, t_ms, imu_values, stage_ms, max_score):
    fields = _imu_fields(frame, t_ms, imu_values)
    fields.extend(_value(v, "%.2f") for v in stage_ms)
    fields.append("%.4f" % max_score)
    return ",".join(fields) + "\n"


def imu_rows(frame, samples):
    return "".join(",".join(_imu_fields(frame, t_ms, values)) + "\n"
                   for t_ms, values in samples)


def detection_rows(frame, detections):
    return "".join("%d,%d,%.6f,%s\n" % (frame, class_id, score,
                                         ",".join(_coord(v) for v in box))
                   for class_id, score, box in detections)


def track_rows(frame, t_ms, tracks):
    rows = []
    for track in tracks:
        kf = ",".join("%.3f" % v for v in track.filter.box())
        det = (",".join(_coord(v) for v in track.last_detection_box)
               + ",%.6f" % track.score) if track.matched else ",,,,"
        rows.append("%d,%d,%d,%d,%d,%d,%s,%s\n" % (
            frame, t_ms, track.id, track.class_id, 1 if track.confirmed else 0,
            1 if track.matched else 0, kf, det))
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
              max_score):
        frame = self.frames
        self.files[0].write(detection_rows(frame, detections))
        self.files[1].write(track_rows(frame, t_ms, tracks))
        self.files[2].write(imu_rows(frame, imu_samples))
        self.files[3].write(frame_row(frame, t_ms, imu_values, stage_ms, max_score))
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
    positive down near level), gyro in deg/s, acceleration in mg (raw axes)."""
    pitch, roll = imu.pitch(), imu.roll()
    if pitch > 180:
        pitch -= 360
    if roll > 180:
        roll -= 360
    gyro = tuple(v / 1000.0 for v in imu.angular_rate_mdps()) if has_gyro else None
    acc = tuple(imu.acceleration_mg()) if has_acc else None
    return pitch, roll, gyro, acc


def main():
    import csi
    import imu
    import machine
    import mjpeg
    import ml
    import time
    from ml.utils import NMS, draw_predictions

    model = ml.Model(MODEL_PATH)
    print(model)  # Shapes, dtypes, scales and zero points.
    postprocess = YoloV8Detect(NMS)
    manager = TrackManager()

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
        "frame_width": width, "frame_height": height,
        "jpeg_quality": JPEG_QUALITY, "clip_ms": CLIP_MS,
        "imu_gyro": has_gyro, "imu_acceleration": has_acc,
        "imu_min_interval_ms": IMU_MIN_INTERVAL_MS,
        "firmware": os.uname().release,
        # The board's clock at the start; it reads 2015 unless the RTC was set.
        "board_clock_start": time.localtime(),
    }))
    write_text(folder + "/clips.csv", ",".join(CLIP_COLUMNS) + "\n")

    led = machine.LED("LED_RED")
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
        video = mjpeg.Mjpeg(prefix + ".mjpeg")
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
                video.write(image, quality=JPEG_QUALITY)
                timer.lap(S_RECORD)
                poll_imu()
                detections = flatten(model.predict([image], callback=postprocess))
                timer.lap(S_MODEL)
                poll_imu()
                dt = None if last_t_ms is None else (t_ms - last_t_ms) / 1000.0
                last_t_ms = t_ms
                tracks = manager.step(detections, width, height, dt)
                timer.lap(S_TRACK)
                poll_imu()
                if DRAW_TRACKS:
                    draw_tracks(image, tracks, draw_predictions)
                timer.lap(S_DRAW)
                poll_imu()

                stage_us = timer.us
                log.write(t_ms, imu_values, sampler.take(),
                          [None if us is None else us / 1000.0 for us in stage_us],
                          detections, tracks, postprocess.max_score)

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

        print("Saved:", prefix, "frames:", log.frames, "fps:", log.fps())
        if stop_requested:
            print("Stopped by SW button. It is now safe to remove power.")
            return
        clip += 1


if __name__ == "__main__":
    main()
