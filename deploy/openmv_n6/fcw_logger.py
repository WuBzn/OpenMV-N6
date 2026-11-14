"""M0 recorder: video, IMU, detections and tracks for every frame on the N6.

Copy this file and my_model_02_n6.py to the microSD root and install the model
in ROMFS as MODEL_PATH. Run from OpenMV IDE, or rename this file to main.py to
start on power-up. Each run creates /sdcard/fcw_trip_NNN/ containing meta.json
and, for every one-minute clip:

  road_NNNN.mjpeg            camera frames, written before any overlay
  road_NNNN_frames.csv       one row per frame: time, IMU, stage timings
  road_NNNN_detections.csv   Soft-NMS output passed to the tracker
  road_NNNN_tracks.csv       every track after TrackManager.step

frame is the frame index within that clip's MJPEG. t_ms counts milliseconds
from the start of the trip (at snapshot completion) and keeps counting across
clips. The tracker is not reset between clips, and its dt is computed from the
logged t_ms, so a desktop replay uses exactly the same dt as the board.

Press the SW button to stop and close the files before removing power.
Desktop check: python code/M0/check_log_replay.py <fcw_trip folder>
"""

import json
import os
import sys

if sys.implementation.name == "micropython":
    for _path in ("/sdcard", "/sdcard/lib"):  # Deploy files live on the microSD.
        if _path not in sys.path:
            sys.path.append(_path)

import my_model_02_n6 as tracker


SD_DIR = "/sdcard"
TRIP_PREFIX = "fcw_trip_"
MODEL_PATH = "/rom/my_model_02_n6.bin"
# Camera pixels (x, y, w, h) passed to the model, or None for the full frame.
# OpenMV stretches the ROI to the model input without keeping the aspect ratio.
MODEL_ROI = None
CLIP_MS = 60 * 1000  # One minute per clip.
SYNC_MS = 10 * 1000  # Flush to the card every 10 seconds.
REPORT_FRAMES = 30   # Print FPS and stage timings to the IDE this often.
JPEG_QUALITY = 75
DRAW_TRACKS = True   # IDE preview only; set False for in-car runs to save time.

FRAME_COLUMNS = (
    "frame", "t_ms", "pitch_deg", "roll_deg",
    "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
    "acc_x_mg", "acc_y_mg", "acc_z_mg",
    "stage_ms_snapshot", "stage_ms_record", "stage_ms_model",
    "stage_ms_track", "stage_ms_draw",
)
DETECTION_COLUMNS = ("frame", "class_id", "score", "x", "y", "w", "h")
TRACK_COLUMNS = (
    "frame", "t_ms", "track_id", "class_id", "confirmed", "matched",
    "kf_x", "kf_y", "kf_w", "kf_h",
    "det_x", "det_y", "det_w", "det_h", "det_score",
)
STAGES = ("snapshot", "record", "model", "track", "draw")


def frame_dt(t_ms, last_t_ms):
    """Tracker dt in seconds from logged times; board and replay share this."""
    return None if last_t_ms is None else (t_ms - last_t_ms) / 1000.0


def tracker_params():
    """Tracker settings that must match for a replay to reproduce the board."""
    return {
        "labels": list(tracker.LABELS),
        "new_score_by_class": list(tracker.NEW_SCORE_BY_CLASS),
        "update_score_by_class": list(tracker.UPDATE_SCORE_BY_CLASS),
        "max_tracks": tracker.MAX_TRACKS,
        "max_misses": tracker.MAX_MISSES,
        "max_missing_seconds": tracker.MAX_MISSING_SECONDS,
        "max_frame_gap_seconds": tracker.MAX_FRAME_GAP_SECONDS,
        "min_hits_to_show": tracker.MIN_HITS_TO_SHOW,
    }


def _value(value, pattern):
    return "" if value is None else pattern % value


def _coord(value):
    # NMS boxes are integer pixels; writing them as integers keeps them exact.
    return "%d" % value if isinstance(value, int) else "%.3f" % value


def frame_row(frame, t_ms, imu_values, stages):
    pitch, roll, gyro, acc = imu_values
    fields = ["%d" % frame, "%d" % t_ms,
              _value(pitch, "%.2f"), _value(roll, "%.2f")]
    fields.extend(_value(v, "%.2f") for v in (gyro or (None, None, None)))
    fields.extend(_value(v, "%.1f") for v in (acc or (None, None, None)))
    fields.extend("%.2f" % v for v in stages)
    return ",".join(fields) + "\n"


def detection_rows(frame, detections):
    lines = []
    for class_id, score, box in detections:
        lines.append("%d,%d,%.6f,%s\n" % (
            frame, class_id, score, ",".join(_coord(v) for v in box)))
    return "".join(lines)


def track_rows(frame, t_ms, tracks):
    lines = []
    for track in tracks:
        x, y, w, h = track.filter.box()
        line = "%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f," % (
            frame, t_ms, track.id, track.class_id,
            int(track.confirmed), int(track.matched), x, y, w, h)
        if track.matched:  # The detection box and score are from this frame.
            line += "%s,%.6f" % (
                ",".join(_coord(v) for v in track.last_detection_box), track.score)
        else:
            line += ",,,,"
        lines.append(line + "\n")
    return "".join(lines)


class ClipLog:
    """The three per-frame CSV files of one clip.

    write() adds the frame row last and sync() flushes *_frames.csv last, so
    every frame listed in *_frames.csv also has its detection and track rows
    on the card, even after a power cut.
    """

    def __init__(self, prefix):
        self.files = []
        try:
            for suffix, columns in (("_detections.csv", DETECTION_COLUMNS),
                                    ("_tracks.csv", TRACK_COLUMNS),
                                    ("_frames.csv", FRAME_COLUMNS)):
                log_file = open(prefix + suffix, "w")
                self.files.append(log_file)
                log_file.write(",".join(columns) + "\n")
        except Exception:
            self.close()
            raise
        self.detections, self.tracks, self.frames = self.files

    def write(self, frame, t_ms, imu_values, detections, tracks, stages):
        self.detections.write(detection_rows(frame, detections))
        self.tracks.write(track_rows(frame, t_ms, tracks))
        self.frames.write(frame_row(frame, t_ms, imu_values, stages))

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


def write_meta(folder, meta):
    with open(folder + "/meta.json", "w") as meta_file:
        meta_file.write(json.dumps(meta))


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

    Pitch and roll are rotated to the camera by the firmware. Gyro and
    acceleration are raw sensor axes; map them to the camera by experiment.
    """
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
    import ml
    import mjpeg
    import time
    from ml.utils import NMS, draw_predictions

    folder = make_trip_dir()
    postprocess = tracker.YoloV8PixelBoxes(NMS)
    model = ml.Model(MODEL_PATH, postprocess=postprocess)
    normalize = None
    if MODEL_ROI is not None:
        from ml.preprocessing import Normalization
        normalize = Normalization(roi=MODEL_ROI)
    print("Model input:", model.input_shape, "output:", model.output_shape)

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
    try:
        firmware = os.uname().release
    except AttributeError:
        firmware = None
    write_meta(folder, {
        "model": MODEL_PATH,
        "input_shape": model.input_shape,
        "output_shape": model.output_shape,
        "model_roi": MODEL_ROI or (0, 0, width, height),
        "frame_width": width,
        "frame_height": height,
        "jpeg_quality": JPEG_QUALITY,
        "clip_ms": CLIP_MS,
        "imu_gyro": has_gyro,
        "imu_acceleration": has_acc,
        "firmware": firmware,
        "tracker": tracker_params(),
    })

    manager = tracker.TrackManager()
    led = machine.LED("LED_RED")
    stop_button = machine.Pin("SW", machine.Pin.IN)
    clock = time.clock()
    report_frames, report_us = 0, [0] * len(STAGES)
    trip_start = time.ticks_ms()
    last_t_ms = None
    clip = 1

    while True:
        prefix = "%s/road_%04d" % (folder, clip)
        video = mjpeg.Mjpeg(prefix + ".mjpeg")
        log = ClipLog(prefix)
        clip_start = last_sync = time.ticks_ms()
        frame = 0
        stop_requested = False
        print("Recording:", prefix)
        try:
            led.on()
            while time.ticks_diff(time.ticks_ms(), clip_start) < CLIP_MS:
                if stop_button.value() == 0:
                    stop_requested = True
                    break

                clock.tick()
                marks = [time.ticks_us()]
                image = camera.snapshot()
                marks.append(time.ticks_us())
                t_ms = time.ticks_diff(time.ticks_ms(), trip_start)
                imu_values = read_imu(imu, has_gyro, has_acc)
                video.write(image, quality=JPEG_QUALITY)
                marks.append(time.ticks_us())
                inputs = [normalize(image)] if normalize else [image]
                detections = tracker.flatten_detections(model.predict(inputs))
                marks.append(time.ticks_us())
                dt = frame_dt(t_ms, last_t_ms)
                last_t_ms = t_ms
                tracks = manager.step(detections, width, height, dt)
                marks.append(time.ticks_us())
                if DRAW_TRACKS:
                    tracker.draw_tracks(image, tracks, draw_predictions)
                marks.append(time.ticks_us())

                stage_us = [time.ticks_diff(marks[i + 1], marks[i])
                            for i in range(len(STAGES))]
                log.write(frame, t_ms, imu_values, detections, tracks,
                          [us / 1000.0 for us in stage_us])
                frame += 1

                report_frames += 1
                for i in range(len(STAGES)):
                    report_us[i] += stage_us[i]
                if report_frames == REPORT_FRAMES:
                    print("FPS:", round(clock.fps(), 1),
                          "Detections:", len(detections), "Tracks:", len(tracks),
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
                finally:
                    led.off()

        print("Saved:", prefix, "frames:", frame)
        if stop_requested:
            print("Stopped by SW button. It is now safe to remove power.")
            return
        clip += 1


if __name__ == "__main__":
    main()
