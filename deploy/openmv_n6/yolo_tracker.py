"""YOLOv8 six-class detection with per-object Kalman tracking on OpenMV N6.

Install yolo_model_256x160.bin in ROMFS as MODEL_PATH. Its input is
int8 [1, 160, 256, 3], so a 640x400 frame is scaled 2.5x with no padding
(yolo_model_192x192.bin is 192x192). The output is expected to be
float32 [1, 10, N], with box coordinates in model-input pixels. Tracking
noise values are provisional until calibrated from consecutive, timestamped
N6 frames.
"""

import math

try:
    from ulab import numpy as np
    IS_ULAB = True
except ImportError:  # Desktop replay uses the same tracking implementation.
    import numpy as np
    IS_ULAB = False

try:
    from ulab import scipy as sp
except ImportError:
    sp = None

try:
    FLOAT = np.float
except AttributeError:  # NumPy 2 removed np.float.
    FLOAT = np.float32

LABELS = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
# See training/model_02_256/export_256x160/README.md for how it was made.
MODEL_PATH = "/rom/yolo_model_256x160.bin"
COLORS = (
    (255, 0, 0), (255, 128, 0), (0, 255, 255),
    (255, 0, 255), (0, 255, 0), (255, 255, 0),
)

# Order follows LABELS: bicycle, bus, car, motorcycle, person, truck.
NEW_SCORE_BY_CLASS = (0.5, 0.5, 0.6, 0.6, 0.5, 0.5)
UPDATE_SCORE_BY_CLASS = (0.3, 0.3, 0.4, 0.4, 0.3, 0.3)
MAX_TRACKS = 16
MAX_MISSES = 3
MAX_MISSING_SECONDS = 0.6
MAX_FRAME_GAP_SECONDS = 1.0
MIN_HITS_TO_SHOW = 2
# Valid pair costs are at most 1.25, so this prioritizes match count at 16 tracks.
ASSIGNMENT_UNMATCHED_COST = MAX_TRACKS * 2.0
ASSIGNMENT_INVALID_COST = 1e6


def finite(value):
    return -1e30 < float(value) < 1e30


def valid_box(box, width, height):
    if len(box) != 4 or not all(finite(v) for v in box):
        return False
    x, y, w, h = box
    return w > 0 and h > 0 and x < width and y < height and x + w > 0 and y + h > 0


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
    """Initial R model. Replace constants with measured N6 detection errors."""
    _, _, w, h = box
    area, ratio = w * h / (width * height), w / h
    standard_deviation = (
        max(2.0 / width, 0.05 * w / width),
        max(2.0 / height, 0.05 * h / height),
        max(20.0 / (width * height), 0.15 * area),
        max(0.03, 0.10 * ratio),
    )
    result = np.zeros((4, 4), dtype=FLOAT)
    for i in range(4):
        result[i, i] = standard_deviation[i] ** 2
    return result


IDENTITY7 = np.array([[1.0 if i == j else 0.0 for j in range(7)]
                      for i in range(7)], dtype=FLOAT)


class BoxKalmanFilter:
    """SORT state [u,v,area,ratio,du,dv,darea] in normalized image units."""

    def __init__(self, box, width, height):
        if not valid_box(box, width, height):
            raise ValueError("Invalid initial box")
        self.width, self.height = width, height
        z = measurement(box, width, height)
        self.x = np.array((z[0], z[1], z[2], z[3], 0.0, 0.0, 0.0), dtype=FLOAT)
        self.P = np.zeros((7, 7), dtype=FLOAT)
        R = measurement_noise(box, width, height)
        for i in range(4):
            self.P[i, i] = R[i, i]
        self.P[4, 4] = 1.0
        self.P[5, 5] = 1.0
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
        if not finite(dt) or dt <= 0 or dt > MAX_FRAME_GAP_SECONDS:
            raise ValueError("Invalid frame interval")
        if self.x[2] + self.x[6] * dt <= 0:
            self.x[6] = 0.0
        F = IDENTITY7.copy()
        for position, velocity in ((0, 4), (1, 5), (2, 6)):
            F[position, velocity] = dt
        Q = np.zeros((7, 7), dtype=FLOAT)
        for position, velocity, acceleration in ((0, 4, 0.6),
                                                 (1, 5, 0.6),
                                                 (2, 6, 0.5)):
            variance = acceleration * acceleration
            Q[position, position] = variance * dt ** 4 / 4
            Q[position, velocity] = variance * dt ** 3 / 2
            Q[velocity, position] = Q[position, velocity]
            Q[velocity, velocity] = variance * dt ** 2
        Q[3, 3] = 0.05 ** 2 * dt
        self.x = np.dot(F, self.x)
        self.P = np.dot(np.dot(F, self.P), F.T) + Q
        self._check()

    def update(self, box):
        if not valid_box(box, self.width, self.height):
            raise ValueError("Invalid measurement box")
        z = measurement(box, self.width, self.height)
        R = measurement_noise(box, self.width, self.height)
        innovation = z - self.x[:4]
        S = self.P[:4, :4] + R
        S = (S + S.T) * 0.5
        # Solve S * K.T = P[:, :4].T without explicit matrix inversion.
        if not IS_ULAB:
            K = np.linalg.solve(S, self.P[:, :4].T).T
        elif sp is not None:
            lower = np.linalg.cholesky(S)
            right = self.P[:, :4].T
            solved = np.zeros((4, 7), dtype=FLOAT)
            for column in range(7):
                rhs = np.array([right[row, column] for row in range(4)], dtype=FLOAT)
                answer = sp.linalg.cho_solve(lower, rhs)
                for row in range(4):
                    solved[row, column] = answer[row]
            K = solved.T
        else:  # Older ulab builds may omit scipy's Cholesky solver.
            K = np.dot(self.P[:, :4], np.linalg.inv(S))
        self.x = self.x + np.dot(K, innovation)
        A = IDENTITY7.copy()
        for row in range(7):
            for column in range(4):
                A[row, column] -= K[row, column]
        self.P = np.dot(np.dot(A, self.P), A.T) + np.dot(np.dot(K, R), K.T)
        self.P = (self.P + self.P.T) * 0.5
        self._check()

    def box(self):
        self._check()
        area = float(self.x[2]) * self.width * self.height
        width = math.sqrt(area * float(self.x[3]))
        height = area / width
        center_x, center_y = float(self.x[0]) * self.width, float(self.x[1]) * self.height
        return (center_x - width / 2, center_y - height / 2, width, height)


class Track:
    def __init__(self, track_id, class_id, score, box, width, height):
        self.id, self.class_id, self.score = track_id, class_id, score
        self.last_detection_box = box
        self.filter = BoxKalmanFilter(box, width, height)
        self.hits, self.hit_streak, self.misses = 1, 1, 0
        self.confirmed = MIN_HITS_TO_SHOW <= 1
        self.missing_seconds = 0.0
        self.matched = True


def hungarian_assignment(cost):
    """Minimum-cost row-to-column assignment for a rectangular matrix."""
    rows = len(cost)
    if not rows:
        return []
    columns = len(cost[0])
    if columns < rows:
        raise ValueError("Assignment needs at least as many columns as rows")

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


class TrackManager:
    """Class-gated Hungarian association and short-gap prediction."""

    def __init__(self, new_scores=NEW_SCORE_BY_CLASS,
                 update_scores=UPDATE_SCORE_BY_CLASS):
        if len(new_scores) != len(LABELS) or len(update_scores) != len(LABELS) or \
                any(not (0 <= update <= new <= 1)
                    for new, update in zip(new_scores, update_scores)):
            raise ValueError("Invalid per-class tracking thresholds")
        self.new_scores = new_scores
        self.update_scores = update_scores
        self.tracks = []
        self.next_id = 1
        self.frame_size = None

    def step(self, detections, width, height, dt):
        if width <= 0 or height <= 0:
            raise ValueError("Invalid frame size")
        if self.frame_size != (width, height) or dt is None or not finite(dt) or \
                dt <= 0 or dt > MAX_FRAME_GAP_SECONDS:
            self.tracks = []
        self.frame_size = (width, height)
        usable = [(cls, float(score), box) for cls, score, box in detections
                  if 0 <= cls < len(LABELS) and finite(score)
                  and self.update_scores[cls] <= score <= 1.0
                  and valid_box(box, width, height)]
        # Break score ties by input order. int8 model scores often tie, and
        # MicroPython's sort is not stable, so the board and desktop replay
        # could otherwise process tied boxes in different orders.
        ranked = sorted(range(len(usable)), key=lambda i: (-usable[i][1], i))
        usable = [usable[i] for i in ranked[:MAX_TRACKS * 2]]

        alive = []
        for track in self.tracks:
            try:
                track.filter.predict(dt)
                track.matched = False
                track.misses += 1
                track.missing_seconds += dt
                alive.append(track)
            except (ValueError, OverflowError):
                pass
        self.tracks = alive

        track_count, detection_count = len(self.tracks), len(usable)
        costs = []
        for track in self.tracks:
            predicted = track.filter.box()
            # One dummy column per track permits any number of unmatched tracks.
            row = ([ASSIGNMENT_INVALID_COST] * detection_count
                   + [ASSIGNMENT_UNMATCHED_COST] * track_count)
            for di, (class_id, score, box) in enumerate(usable):
                if class_id != track.class_id:
                    continue
                overlap = box_iou(predicted, box)
                dx = predicted[0] + predicted[2] / 2 - box[0] - box[2] / 2
                dy = predicted[1] + predicted[3] / 2 - box[1] - box[3] / 2
                size = max(8.0, (predicted[2] + predicted[3] + box[2] + box[3]) / 4)
                distance = math.sqrt(dx * dx + dy * dy) / size
                if overlap >= 0.1 or distance <= 0.8:
                    quality = overlap + 0.25 / (1.0 + distance)
                    row[di] = 1.25 - quality
            costs.append(row)
        assignment = hungarian_assignment(costs) if detection_count else []
        used_detections, failed_tracks = set(), set()
        for ti, di in enumerate(assignment):
            if di >= detection_count or costs[ti][di] == ASSIGNMENT_INVALID_COST:
                continue
            track = self.tracks[ti]
            try:
                track.filter.update(usable[di][2])
            except (ValueError, OverflowError):
                failed_tracks.add(ti)
                continue
            track.score = usable[di][1]
            track.last_detection_box = usable[di][2]
            track.hits += 1
            track.hit_streak += 1
            if track.hit_streak >= MIN_HITS_TO_SHOW:
                track.confirmed = True
            track.misses = 0
            track.missing_seconds = 0.0
            track.matched = True
            used_detections.add(di)

        for track in self.tracks:
            if not track.matched:
                track.hit_streak = 0

        self.tracks = [track for i, track in enumerate(self.tracks)
                       if i not in failed_tracks and track.misses <= MAX_MISSES
                       and track.missing_seconds <= MAX_MISSING_SECONDS]
        for di, (class_id, score, box) in enumerate(usable):
            if di in used_detections or score < self.new_scores[class_id] or \
                    len(self.tracks) >= MAX_TRACKS:
                continue
            if any(track.class_id == class_id and box_iou(track.filter.box(), box) > 0.7
                   for track in self.tracks):
                continue
            self.tracks.append(Track(self.next_id, class_id, score, box, width, height))
            self.next_id += 1
        return self.tracks


def draw_tracks(image, tracks, draw_predictions):
    """Draw confirmed tracks; tracks without a detection this frame are gray."""
    for track in tracks:
        if not track.confirmed:
            continue
        box = clip_box(track.filter.box(), image.width(), image.height())
        if box is None:
            continue
        # draw_predictions needs integer pixels (TypeError on firmware v5.0.1).
        x1, y1 = round(box[0]), round(box[1])
        x2, y2 = round(box[0] + box[2]), round(box[1] + box[3])
        if x2 <= x1 or y2 <= y1:
            continue
        label = "{} #{}".format(LABELS[track.class_id], track.id)
        if not track.matched:
            label += " pred"
        color = COLORS[track.class_id] if track.matched else (128, 128, 128)
        draw_predictions(image, [(x1, y1, x2 - x1, y2 - y1)], [label], [color],
                         format=None)


def flatten_detections(grouped):
    return [(class_id, score, box) for class_id, group in enumerate(grouped)
            for box, score in group]


class YoloV8PixelBoxes:
    def __init__(self, nms_class, score_threshold=min(UPDATE_SCORE_BY_CLASS),
                 nms_threshold=0.1):
        self.nms_class = nms_class
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.last_max_score = 0.0

    def __call__(self, model, inputs, outputs):
        batch, channels, anchors = model.output_shape[0]
        if batch != 1 or channels != len(LABELS) + 4:
            raise ValueError("Unexpected YOLO output shape: %s" % (model.output_shape,))
        predictions = outputs[0].reshape((channels, anchors))
        max_scores = np.max(predictions[4:, :], axis=0)
        self.last_max_score = float(np.max(max_scores))
        indices = np.nonzero(max_scores >= self.score_threshold)[0]
        if not len(indices):
            return ()

        selected = np.take(predictions, indices, axis=1)
        scores = np.max(selected[4:, :], axis=0)
        classes = np.argmax(selected[4:, :], axis=0)
        _, height, width, _ = model.input_shape[0]
        nms = self.nms_class(width, height, inputs[0].roi)
        for i in range(selected.shape[1]):
            cx, cy, box_w, box_h = selected[0, i], selected[1, i], selected[2, i], selected[3, i]
            nms.add_bounding_box(cx - box_w / 2, cy - box_h / 2,
                                 cx + box_w / 2, cy + box_h / 2,
                                 scores[i], classes[i])
        return nms.get_bounding_boxes(threshold=self.nms_threshold, sigma=0.1)


# Raw-head model (training/model_02_256/export_256x160/make_raw_head.py): the
# six int8 head convs are the outputs and the float tail is decoded here.
RAW_HEAD_STRIDES = (8, 16, 32)
DFL_BINS = 16


def _logit(p):
    return math.log(p / (1.0 - p))


def _anchor_rows(array, channels):
    """[1, H, W, C] (or [1, C, H, W]) output as an (H*W, C) array, plus W."""
    shape = array.shape
    if shape[-1] == channels:
        return array.reshape((shape[1] * shape[2], channels)), shape[2]
    rows = array.reshape((channels, shape[2] * shape[3]))
    return rows.transpose(), shape[3]


def decode_raw_head(layers, score_threshold):
    """Decode the raw head the way the full model's float tail does.

    layers: (box, scale, zero_point), (cls, scale, zero_point) per stride
    8, 16, 32; box has 4 * 16 DFL channels, cls one channel per class, and
    the arrays hold the int8 values. Only anchors whose best class score is
    >= score_threshold are decoded (sigmoid is monotonic, so the test runs
    on the raw values). Returns (anchor indices, columns, max score), each
    column [cx, cy, w, h, score per class] in model-input pixels, in the
    anchor order of the full model's output0.
    """
    bins = np.array(list(range(DFL_BINS)), dtype=FLOAT)
    indices, columns, best_score = [], [], 0.0
    base = 0
    for level, stride in enumerate(RAW_HEAD_STRIDES):
        box, box_scale, box_zero = layers[2 * level]
        cls, cls_scale, cls_zero = layers[2 * level + 1]
        cls_rows, width = _anchor_rows(cls, len(LABELS))
        box_rows, _ = _anchor_rows(box, 4 * DFL_BINS)
        best = np.max(cls_rows, axis=1)
        top = (float(np.max(best)) - cls_zero) * cls_scale
        best_score = max(best_score, 1.0 / (1.0 + math.exp(-top)))
        if score_threshold > 0.0:
            keep = np.nonzero(best >= _logit(score_threshold) / cls_scale + cls_zero)[0]
        else:
            keep = range(len(best))
        for anchor in keep:
            anchor = int(anchor)
            logits = (np.array(cls_rows[anchor, :], dtype=FLOAT) - cls_zero) * cls_scale
            scores = 1.0 / (1.0 + np.exp(-logits))
            dist = (np.array(box_rows[anchor, :], dtype=FLOAT) - box_zero) * box_scale
            sides = []
            for side in range(4):  # DFL: softmax over 16 bins, then its mean.
                d = dist[side * DFL_BINS:(side + 1) * DFL_BINS]
                e = np.exp(d - np.max(d))
                sides.append(float(np.sum(e * bins)) / float(np.sum(e)))
            ax, ay = anchor % width + 0.5, anchor // width + 0.5
            x1, y1 = ax - sides[0], ay - sides[1]
            x2, y2 = ax + sides[2], ay + sides[3]
            columns.append([(x1 + x2) / 2 * stride, (y1 + y2) / 2 * stride,
                            (x2 - x1) * stride, (y2 - y1) * stride]
                           + [float(s) for s in scores])
            indices.append(base + anchor)
        base += len(best)
    return indices, columns, best_score


class YoloV8RawHead:
    """Postprocess for the raw-head model; same output as YoloV8PixelBoxes."""

    def __init__(self, nms_class, score_threshold=min(UPDATE_SCORE_BY_CLASS),
                 nms_threshold=0.1):
        self.nms_class = nms_class
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.last_max_score = 0.0

    def layers(self, model, outputs):
        """(array, scale, zero_point) per output, ordered box/cls by stride."""
        found = {}
        for i, out in enumerate(outputs):
            shape = model.output_shape[i]
            channels = shape[-1] if shape[-1] in (len(LABELS), 4 * DFL_BINS) else shape[1]
            cells = 1
            for dim in shape:
                cells *= dim
            cells //= channels
            kind = 0 if channels == 4 * DFL_BINS else 1
            found[(-cells, kind)] = (out, model.output_scale[i], model.output_zero_point[i])
        if len(found) != 2 * len(RAW_HEAD_STRIDES):
            raise ValueError("Unexpected raw head outputs: %s" % (model.output_shape,))
        return [found[key] for key in sorted(found)]

    def __call__(self, model, inputs, outputs):
        _, columns, self.last_max_score = decode_raw_head(
            self.layers(model, outputs), self.score_threshold)
        if not columns:
            return ()
        _, height, width, _ = model.input_shape[0]
        nms = self.nms_class(width, height, inputs[0].roi)
        for column in columns:
            cx, cy, box_w, box_h = column[:4]
            scores = column[4:]
            class_id = max(range(len(scores)), key=lambda i: scores[i])
            nms.add_bounding_box(cx - box_w / 2, cy - box_h / 2,
                                 cx + box_w / 2, cy + box_h / 2,
                                 scores[class_id], class_id)
        return nms.get_bounding_boxes(threshold=self.nms_threshold, sigma=0.1)


def make_postprocess(model, nms_class):
    """YoloV8RawHead for the raw-head model (six outputs), else YoloV8PixelBoxes."""
    if len(model.output_shape) == 2 * len(RAW_HEAD_STRIDES):
        return YoloV8RawHead(nms_class)
    return YoloV8PixelBoxes(nms_class)


def main():
    import time
    import csi
    import ml
    from ml.utils import NMS, draw_predictions

    model = ml.Model(MODEL_PATH)
    postprocess = make_postprocess(model, NMS)
    print("Input:", model.input_shape, "Output:", model.output_shape)

    camera = csi.CSI()
    camera.reset()
    camera.pixformat(csi.RGB565)
    camera.framesize(csi.VGA)
    camera.snapshot(time=2000)

    manager = TrackManager()
    last_frame_ms = None
    clock = time.clock()
    report_frames = 0
    stage_us = [0, 0, 0, 0]  # Snapshot, model/NMS, tracking, drawing.
    while True:
        clock.tick()
        stage_start = time.ticks_us()
        image = camera.snapshot()
        stage_us[0] += time.ticks_diff(time.ticks_us(), stage_start)
        frame_ms = time.ticks_ms()  # Snapshot completion, not exact exposure time.
        dt = None if last_frame_ms is None else time.ticks_diff(frame_ms, last_frame_ms) / 1000.0
        last_frame_ms = frame_ms
        stage_start = time.ticks_us()
        detections = flatten_detections(model.predict([image], callback=postprocess))
        stage_us[1] += time.ticks_diff(time.ticks_us(), stage_start)
        stage_start = time.ticks_us()
        tracks = manager.step(detections, image.width(), image.height(), dt)
        stage_us[2] += time.ticks_diff(time.ticks_us(), stage_start)
        stage_start = time.ticks_us()
        draw_tracks(image, tracks, draw_predictions)
        stage_us[3] += time.ticks_diff(time.ticks_us(), stage_start)
        report_frames += 1
        if report_frames == 30:
            print("Detections:", len(detections), "Tracks:", len(tracks),
                  "MaxScore:", round(postprocess.last_max_score, 3),
                  "FPS:", clock.fps(), "StageMs:",
                  tuple(round(value / (1000 * report_frames), 2) for value in stage_us))
            report_frames = 0
            stage_us = [0, 0, 0, 0]


if __name__ == "__main__":
    main()
