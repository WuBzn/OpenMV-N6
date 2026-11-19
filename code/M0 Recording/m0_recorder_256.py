"""M0 recorder with the 256x160 YOLO model: video, time, frame index, IMU, boxes.

Same as m0_recorder_192.py (one file, no tracker, same logs), with the
256x160 model. OpenMV IDE can save it as main.py (Tools -> Save open script
to OpenMV Cam (as main.py)) to record on power-up.

Model: install yolo_model_256x160.bin in ROMFS (the first of MODEL_PATHS);
it then runs in place from flash. The copy in /sdcard/model/ is the backup.
Before recording, the model runs once on the first camera frame. If the
ROMFS model is missing, fails to load or outputs NaN (the first 256x160
export did, from ROMFS only), the card copy is used. Both run on the NPU.
meta.json records the model used ("model") and the check ("model_check").

Each power-up creates /sdcard/fcw_trip_NNN/ in the same format as
m0_recorder.py, without *_tracks.csv:

  meta.json                 model, input/output shape, thresholds, labels,
                            frame size, IMU capabilities, firmware
  clips.csv                 one row per clip: frame count, time span, FPS
  road_NNNN.mjpeg           camera frames before any overlay, one minute each
  road_NNNN_frames.csv      one row per frame: frame, t_ms, IMU, stage timings,
                            model_max_score
  road_NNNN_imu.csv         one row per IMU read: the frame's own read plus
                            extra reads between stages (at most ~50 Hz)
  road_NNNN_detections.csv  boxes after Soft-NMS: frame, class_id, score and
                            x, y, w, h in camera pixels

frame is the index of the frame in that clip's MJPEG, from 0, so frame N of
road_NNNN.mjpeg goes with every row whose frame is N. t_ms counts milliseconds
from the start of the trip (at snapshot completion) and keeps counting across
clips. model_max_score is the best class score of any anchor before the
threshold, or nan when the model output had NaN.

Press the SW button to stop and close the files before removing power.
On the desktop:
  python code/M7/render_trip_video.py <fcw_trip folder>   video with the boxes
  python code/M7/check_log_replay.py <fcw_trip folder>    FPS, IMU, detections
"""

import json
import os

try:
    from ulab import numpy as np
except ImportError:  # Desktop tests with NumPy.
    import numpy as np

try:
    FLOAT = np.float
except AttributeError:  # NumPy 2 removed np.float.
    FLOAT = np.float32


SD_DIR = "/sdcard"
TRIP_PREFIX = "fcw_trip_"
# Tried in order at start; the first that loads and gives no NaN is used.
MODEL_PATHS = ("/rom/yolo_model_256x160.bin",           # ROMFS, runs in place
               "/sdcard/model/yolo_model_256x160.bin")  # backup copy on the card
LABELS = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
COLORS = (
    (255, 0, 0), (255, 128, 0), (0, 255, 255),
    (255, 0, 255), (0, 255, 0), (255, 255, 0),
)
SCORE_THRESHOLD = 0.3  # Boxes scoring lower are not logged.
NMS_THRESHOLD = 0.1
CLIP_MS = 60 * 1000  # One minute per clip.
SYNC_MS = 10 * 1000  # Flush to the card every 10 seconds.
REPORT_FRAMES = 30   # Print FPS and stage timings to the IDE this often.
JPEG_QUALITY = 75
DRAW_BOXES = True    # IDE preview only (the MJPEG is saved before drawing).
# Extra IMU reads (imu.csv) wait at least this long after the previous read.
# The IMU outputs a new sample about every 19 ms (52 Hz).
IMU_MIN_INTERVAL_MS = 20

# Same columns as m0_recorder.py, so code/M7 reads both; "track" stays blank.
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
CLIP_COLUMNS = ("clip", "frames", "first_t_ms", "last_t_ms", "fps")


# ---- Detection --------------------------------------------------------------

def finite(value):
    return -1e30 < value < 1e30  # False for NaN and +-inf.


def is_integer(array):
    try:
        return array.dtype in (np.int8, np.uint8, np.int16)
    except Exception:
        return False


class YoloV8Detect:
    """predict() callback: YOLOv8 [4 + classes, anchors] output to boxes.

    Returns one list per class of ((x, y, w, h), score) in camera pixels.
    Boxes in model-input pixels (yolo_model_256x160.bin) or normalized to 0..1,
    either layout ([1, 10, N] or [1, N, 10]) and int8 or float outputs are
    accepted. max_score is the best class score of the last frame before the
    threshold (nan if the output had NaN).
    """

    def __init__(self, nms_class, threshold=SCORE_THRESHOLD,
                 nms_threshold=NMS_THRESHOLD):
        self.nms_class = nms_class
        self.threshold = threshold
        self.nms_threshold = nms_threshold
        self.max_score = 0.0
        self.has_nan = False

    def predictions(self, model, outputs):
        out = outputs[0]
        if is_integer(out):
            scale, zero = model.output_scale[0], model.output_zero_point[0]
            out = (np.array(out, dtype=FLOAT) - zero) * scale
        shape = model.output_shape[0]
        channels = 4 + len(LABELS)
        if shape[-2] == channels:
            return out.reshape((channels, shape[-1]))
        if shape[-1] == channels:
            return out.reshape((shape[-2], channels)).transpose()
        raise ValueError("Unexpected YOLO output shape: %s" % (model.output_shape,))

    def __call__(self, model, inputs, outputs):
        pred = self.predictions(model, outputs)
        self.has_nan = not finite(float(np.sum(pred)))
        if self.has_nan:
            self.max_score = float("nan")
            return ()
        scores = np.max(pred[4:, :], axis=0)
        self.max_score = float(np.max(scores))
        indices = np.nonzero(scores >= self.threshold)[0]
        if not len(indices):
            return ()

        _, in_h, in_w, _ = model.input_shape[0]
        normalized = float(np.max(pred[:4, :])) <= 2.0
        sx, sy = (in_w, in_h) if normalized else (1.0, 1.0)
        selected = np.take(pred, indices, axis=1)
        best = np.max(selected[4:, :], axis=0)
        classes = np.argmax(selected[4:, :], axis=0)
        nms = self.nms_class(in_w, in_h, inputs[0].roi)
        for i in range(len(indices)):
            cx, cy = float(selected[0, i]) * sx, float(selected[1, i]) * sy
            w, h = float(selected[2, i]) * sx, float(selected[3, i]) * sy
            nms.add_bounding_box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2,
                                 float(best[i]), int(classes[i]))
        return nms.get_bounding_boxes(threshold=self.nms_threshold, sigma=0.1)


def flatten(grouped):
    """[(class_id, score, (x, y, w, h))] from the per-class lists."""
    return [(class_id, score, box) for class_id, group in enumerate(grouped)
            for box, score in group]


def draw_boxes(image, detections, draw_predictions):
    # Firmware v5.0.1 rejects image.draw_rectangle(x, y, w, h);
    # ml.utils.draw_predictions with integer boxes works.
    boxes = [tuple(int(v) for v in box) for _, _, box in detections]
    labels = ["%s %.2f" % (LABELS[c], s) for c, s, _ in detections]
    colors = [COLORS[c] for c, _, _ in detections]
    draw_predictions(image, boxes, labels, colors, format=None)


# ---- Logs (same format as m0_recorder.py) ------------------------------------

def _value(value, pattern):
    return "" if value is None else pattern % value


def _coord(value):
    # NMS boxes are integer pixels; writing them as integers keeps them exact.
    return "%d" % value if isinstance(value, int) else "%.3f" % value


def _imu_fields(frame, t_ms, imu_values):
    pitch, roll, gyro, acc = imu_values
    fields = ["%d" % frame, "%d" % t_ms,
              _value(pitch, "%.2f"), _value(roll, "%.2f")]
    fields.extend(_value(v, "%.2f") for v in (gyro or (None, None, None)))
    fields.extend(_value(v, "%.1f") for v in (acc or (None, None, None)))
    return fields


def frame_row(frame, t_ms, imu_values, stages, max_score=None):
    fields = _imu_fields(frame, t_ms, imu_values)
    fields.extend(_value(v, "%.2f") for v in stages)
    fields.append(_value(max_score, "%.4f"))
    return ",".join(fields) + "\n"


def imu_rows(frame, samples):
    """imu.csv rows for (t_ms, imu_values) samples read while handling frame."""
    return "".join(",".join(_imu_fields(frame, t_ms, values)) + "\n"
                   for t_ms, values in samples)


def detection_rows(frame, detections):
    return "".join("%d,%d,%.6f,%s\n" % (frame, class_id, score,
                                         ",".join(_coord(v) for v in box))
                   for class_id, score, box in detections)


class ImuSampler:
    """Every IMU read, kept until the frame's rows are written.

    read() is the frame's own read, right after the snapshot. poll() reads
    again between stages, but only IMU_MIN_INTERVAL_MS or more after the
    previous read. take() returns the reads since the last take().
    """

    def __init__(self, read, min_interval_ms=IMU_MIN_INTERVAL_MS):
        self._read = read
        self.min_interval_ms = min_interval_ms
        self.last_t_ms = None
        self.samples = []  # (t_ms, imu_values)

    def read(self, t_ms):
        values = self._read()
        self.samples.append((t_ms, values))
        self.last_t_ms = t_ms
        return values

    def poll(self, t_ms):
        if self.last_t_ms is None or t_ms - self.last_t_ms >= self.min_interval_ms:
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
        total = self.us[stage]
        self.us[stage] = elapsed if total is None else total + elapsed
        self._t = now


class ClipLog:
    """The CSV files of one clip, plus its frame count.

    write() adds the frame row last and sync() flushes *_frames.csv last, so
    every frame listed in *_frames.csv also has its detection and IMU rows on
    the card, even after a power cut.
    """

    def __init__(self, prefix):
        self.files = []
        try:
            for suffix, columns in (("_detections.csv", DETECTION_COLUMNS),
                                    ("_imu.csv", IMU_COLUMNS),
                                    ("_frames.csv", FRAME_COLUMNS)):
                log_file = open(prefix + suffix, "w")
                self.files.append(log_file)
                log_file.write(",".join(columns) + "\n")
        except Exception:
            self.close()
            raise
        self.frames = 0  # Also the index of the next frame in the clip's MJPEG.
        self.first_t_ms = self.last_t_ms = None

    def write(self, t_ms, imu_values, imu_samples, stages, detections, max_score):
        frame = self.frames
        self.files[0].write(detection_rows(frame, detections))
        self.files[1].write(imu_rows(frame, imu_samples))
        self.files[2].write(frame_row(frame, t_ms, imu_values, stages, max_score))
        if self.first_t_ms is None:
            self.first_t_ms = t_ms
        self.last_t_ms = t_ms
        self.frames += 1

    def fps(self):
        span = (self.last_t_ms - self.first_t_ms) if self.frames > 1 else 0
        return (self.frames - 1) * 1000.0 / span if span > 0 else None

    def summary_row(self, clip):
        return "%d,%d,%s,%s,%s\n" % (
            clip, self.frames, _value(self.first_t_ms, "%d"),
            _value(self.last_t_ms, "%d"), _value(self.fps(), "%.2f"))

    def sync(self):
        for log_file in self.files:
            log_file.flush()

    def close(self):
        files, self.files = self.files, []
        error = None
        for log_file in files:
            try:
                log_file.close()
            except OSError as close_error:
                error = error or close_error
        if error is not None:
            raise error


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
    while "%s%03d" % (TRIP_PREFIX, trip) in entries:
        trip += 1
    folder = "%s/%s%03d" % (SD_DIR, TRIP_PREFIX, trip)
    os.mkdir(folder)
    return folder


def read_imu(imu, has_gyro, has_acc):
    """Pitch/roll in degrees, gyro in deg/s, acceleration in mg.

    Pitch and roll are rotated to the camera by the firmware; near level,
    pitch is positive down. Gyro and acceleration are raw sensor axes.
    """
    pitch, roll = imu.pitch(), imu.roll()
    if pitch > 180:
        pitch -= 360
    if roll > 180:
        roll -= 360
    gyro = tuple(v / 1000.0 for v in imu.angular_rate_mdps()) if has_gyro else None
    acc = tuple(imu.acceleration_mg()) if has_acc else None
    return pitch, roll, gyro, acc


def mean_ms(total_us, count):
    return None if total_us is None else round(total_us / (1000 * count), 1)


def flush_dcache():
    # A model read from the card passes through the CPU's data cache, and the
    # NPU reads the weights from memory. Writing 256 KB elsewhere evicts every
    # dirty line.
    scratch = bytearray(256 * 1024)
    for i in range(0, len(scratch), 32):
        scratch[i] = 1
    del scratch


def exists(path):
    try:
        os.stat(path)
        return True
    except OSError:
        return False


def choose_model(load, image, postprocess, paths=MODEL_PATHS, exists=exists):
    """Load the first model in paths that runs on image without NaN.

    load(path) returns an ml.Model. Returns (model, path, check), where check
    lists [path, "ok" | "nan" | "missing" | "error: ..."] for every path
    tried. If every model that loads gives NaN, the last one is kept, so the
    trip still records video and IMU (model_max_score then reads nan).
    """
    check, fallback = [], None
    for path in paths:
        if not exists(path):
            check.append([path, "missing"])
            continue
        try:
            model = load(path)
            model.predict([image], callback=postprocess)
        except Exception as error:
            check.append([path, "error: %r" % (error,)])
            continue
        if not postprocess.has_nan:
            check.append([path, "ok"])
            return model, path, check
        check.append([path, "nan"])
        fallback = (model, path)
    if fallback is None:
        raise RuntimeError("No model could be loaded: %r" % (check,))
    print("WARNING: every model gave NaN; recording video and IMU anyway.")
    return fallback[0], fallback[1], check


def main():
    import csi
    import imu
    import machine
    import mjpeg
    import ml
    import sys
    import time
    from ml.utils import NMS, draw_predictions

    postprocess = YoloV8Detect(NMS)
    camera = csi.CSI()
    camera.reset()
    camera.pixformat(csi.RGB565)
    camera.framesize(csi.VGA)  # PAG7936: 640 x 400.
    camera.snapshot(time=2000)  # Let exposure and white balance settle.
    first = camera.snapshot()
    width, height = first.width(), first.height()

    def load(path):
        model = ml.Model(path)
        if not path.startswith("/rom/"):
            flush_dcache()
        return model

    model, model_path, model_check = choose_model(load, first, postprocess)
    print("Model:", model_path, "check:", model_check)
    print(model)  # Shapes, dtypes, scales and zero points.

    has_gyro = hasattr(imu, "angular_rate_mdps")
    has_acc = hasattr(imu, "acceleration_mg")
    print("IMU gyro:", has_gyro, "acceleration:", has_acc)
    try:
        firmware = os.uname().release
    except AttributeError:
        firmware = None

    folder = make_trip_dir()
    meta = {
        "recorder": "m0_recorder_256", "run_model": True, "run_tracker": False,
        "model": model_path, "model_check": model_check,
        "input_shape": model.input_shape,
        "output_shape": model.output_shape, "labels": list(LABELS),
        "score_threshold": SCORE_THRESHOLD, "nms_threshold": NMS_THRESHOLD,
        "model_roi": (0, 0, width, height),
        "frame_width": width, "frame_height": height,
        "jpeg_quality": JPEG_QUALITY, "clip_ms": CLIP_MS,
        "imu_gyro": has_gyro, "imu_acceleration": has_acc,
        "imu_min_interval_ms": IMU_MIN_INTERVAL_MS, "firmware": firmware,
        # The board's clock at the start; it reads 2015 unless the RTC was set.
        "board_clock_start": time.localtime(),
    }
    for name in ("input_dtype", "input_scale", "input_zero_point",
                 "output_dtype", "output_scale", "output_zero_point"):
        meta[name] = getattr(model, name, None)
    write_text(folder + "/meta.json", json.dumps(meta))
    write_text(folder + "/clips.csv", ",".join(CLIP_COLUMNS) + "\n")

    led = machine.LED("LED_RED")
    stop_button = machine.Pin("SW", machine.Pin.IN)
    clock = time.clock()
    timer = StageTimer(time.ticks_us, time.ticks_diff)
    sampler = ImuSampler(lambda: read_imu(imu, has_gyro, has_acc))
    report_frames, report_us = 0, [0] * len(STAGES)
    trip_start = time.ticks_ms()
    drawing = DRAW_BOXES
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
        try:
            led.on()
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
                if drawing and detections:
                    try:
                        draw_boxes(image, detections, draw_predictions)
                    except Exception as error:  # Keep recording without boxes.
                        print("Drawing failed; boxes are no longer drawn:")
                        sys.print_exception(error)
                        drawing = False
                timer.lap(S_DRAW)
                poll_imu()

                stage_us = timer.us  # "track" is never lapped, so it stays None.
                log.write(t_ms, imu_values, sampler.take(),
                          [None if us is None else us / 1000.0 for us in stage_us],
                          detections, postprocess.max_score)

                report_frames += 1
                report_us = [None if us is None else total + us
                             for total, us in zip(report_us, stage_us)]
                if report_frames == REPORT_FRAMES:
                    print("FPS:", round(clock.fps(), 1), "Frames:", log.frames,
                          "Detections:", len(detections),
                          "MaxScore: %.3f" % postprocess.max_score,
                          "StageMs:", tuple(mean_ms(us, report_frames)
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
