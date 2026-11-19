"""M0 recorder: video, time, frame index and IMU. No model.

OpenMV IDE can save it as main.py (Tools -> Save open script to OpenMV Cam
(as main.py)) to record on power-up. Each power-up creates
/sdcard/m0_recorder_trip_NN/ (01, 02, ...):

  meta.json             frame size, JPEG quality, IMU capabilities, firmware
  clips.csv             one row per clip: frame count, time span, FPS
  road_NNNN.mjpeg       camera frames, one minute each
  road_NNNN_frames.csv  one row per frame: frame, t_ms, IMU, stage timings

frame is the index of the frame in that clip's MJPEG, from 0. t_ms counts
milliseconds from the start of the trip (at snapshot completion) and keeps
counting across clips. Pitch/roll are in degrees (rotated to the camera by the
firmware), gyro in deg/s and acceleration in mg (raw sensor axes); gyro and
acceleration are blank when the firmware cannot read them.

Press the SW button to stop and close the files before removing power.
"""

import json
import os

SD_DIR = "/sdcard"
RECORDER = "m0_recorder"
TRIP_PREFIX = RECORDER + "_trip_"  # Trip folders: m0_recorder_trip_01, ...
CLIP_MS = 60 * 1000  # One minute per clip.
SYNC_MS = 10 * 1000  # Flush to the card every 10 seconds.
REPORT_FRAMES = 30   # Print FPS to the IDE this often.
JPEG_QUALITY = 75

FRAME_COLUMNS = (
    "frame", "t_ms", "pitch_deg", "roll_deg",
    "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
    "acc_x_mg", "acc_y_mg", "acc_z_mg",
    "stage_ms_snapshot", "stage_ms_record",
)
CLIP_COLUMNS = ("clip", "frames", "first_t_ms", "last_t_ms", "fps")


def _value(value, pattern):
    return "" if value is None else pattern % value


def frame_row(frame, t_ms, imu_values, snapshot_ms, record_ms):
    pitch, roll, gyro, acc = imu_values
    fields = ["%d" % frame, "%d" % t_ms, "%.2f" % pitch, "%.2f" % roll]
    fields.extend(_value(v, "%.2f") for v in (gyro or (None, None, None)))
    fields.extend(_value(v, "%.1f") for v in (acc or (None, None, None)))
    fields.extend(("%.2f" % snapshot_ms, "%.2f" % record_ms))
    return ",".join(fields) + "\n"


def clip_row(clip, frames, first_t_ms, last_t_ms):
    span = last_t_ms - first_t_ms if frames > 1 else 0
    fps = (frames - 1) * 1000.0 / span if span > 0 else None
    return "%d,%d,%s,%s,%s\n" % (clip, frames, _value(first_t_ms, "%d"),
                                 _value(last_t_ms, "%d"), _value(fps, "%.2f"))


def read_imu(imu, has_gyro, has_acc):
    pitch, roll = imu.pitch(), imu.roll()
    if pitch > 180:
        pitch -= 360
    if roll > 180:
        roll -= 360
    gyro = tuple(v / 1000.0 for v in imu.angular_rate_mdps()) if has_gyro else None
    acc = tuple(imu.acceleration_mg()) if has_acc else None
    return pitch, roll, gyro, acc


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


def main():
    import csi
    import imu
    import machine
    import mjpeg
    import time

    camera = csi.CSI()
    camera.reset()
    camera.pixformat(csi.RGB565)
    camera.framesize(csi.VGA)  # PAG7936: 640 x 400.
    camera.snapshot(time=2000)  # Let exposure and white balance settle.
    first = camera.snapshot()

    has_gyro = hasattr(imu, "angular_rate_mdps")
    has_acc = hasattr(imu, "acceleration_mg")
    print("IMU gyro:", has_gyro, "acceleration:", has_acc)

    folder = make_trip_dir()
    write_text(folder + "/meta.json", json.dumps({
        "recorder": RECORDER,
        "frame_width": first.width(), "frame_height": first.height(),
        "jpeg_quality": JPEG_QUALITY, "clip_ms": CLIP_MS,
        "imu_gyro": has_gyro, "imu_acceleration": has_acc,
        "firmware": os.uname().release,
        # The board's clock at the start; it reads 2015 unless the RTC was set.
        "board_clock_start": time.localtime(),
    }))
    write_text(folder + "/clips.csv", ",".join(CLIP_COLUMNS) + "\n")

    led = machine.LED("LED_RED")
    stop_button = machine.Pin("SW", machine.Pin.IN)
    clock = time.clock()
    trip_start = time.ticks_ms()
    clip = 1
    while True:
        prefix = "%s/road_%04d" % (folder, clip)
        video = mjpeg.Mjpeg(prefix + ".mjpeg")
        log = open(prefix + "_frames.csv", "w")
        log.write(",".join(FRAME_COLUMNS) + "\n")
        frames, first_t_ms, t_ms = 0, None, None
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
                start_us = time.ticks_us()
                image = camera.snapshot()
                snapshot_us = time.ticks_diff(time.ticks_us(), start_us)
                t_ms = time.ticks_diff(time.ticks_ms(), trip_start)
                imu_values = read_imu(imu, has_gyro, has_acc)
                video.write(image, quality=JPEG_QUALITY)
                record_us = time.ticks_diff(time.ticks_us(), start_us) - snapshot_us
                log.write(frame_row(frames, t_ms, imu_values,
                                    snapshot_us / 1000.0, record_us / 1000.0))
                if first_t_ms is None:
                    first_t_ms = t_ms
                frames += 1
                if frames % REPORT_FRAMES == 0:
                    print("FPS:", round(clock.fps(), 1), "Frames:", frames)
                now = time.ticks_ms()
                if time.ticks_diff(now, last_sync) >= SYNC_MS:
                    video.sync()
                    log.flush()
                    last_sync = now
        finally:
            # MJPEG needs close() to make the clip playable.
            try:
                video.close()
            finally:
                try:
                    log.close()
                    write_text(folder + "/clips.csv",
                               clip_row(clip, frames, first_t_ms, t_ms), "a")
                finally:
                    led.off()

        print("Saved:", prefix, "frames:", frames)
        if stop_requested:
            print("Stopped by SW button. It is now safe to remove power.")
            return
        clip += 1


if __name__ == "__main__":
    main()
