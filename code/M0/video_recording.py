"""Record road video and per-frame camera tilt on an OpenMV N6.

Run from OpenMV IDE to test. For recording on power-up, copy this file to the
microSD card root as main.py. Each power-up creates a new trip directory.
Press the N6's SW button after parking to close the current file before
removing power.

Each clip has a matching *_imu.csv file. Frame numbers start at 0, t_ms is
relative to the clip start, and near level pitch is positive down/negative up.
Record a few seconds while parked to measure the mounting angle without
vehicle acceleration affecting the IMU reading.
"""

import csi
import imu
import machine
import mjpeg
import os
import time


SD_DIR = "/sdcard"
CLIP_MS = 60 * 1000  # One minute per file.
SYNC_MS = 10 * 1000  # Flush data to the card every 10 seconds.
JPEG_QUALITY = 75


def make_trip_dir():
    # This raises an error instead of silently recording to internal flash
    # when the microSD card is unavailable.
    try:
        entries = os.listdir(SD_DIR)
    except OSError:
        raise RuntimeError("microSD not found; insert the card and restart")

    trip = 1
    while "road_trip_%03d" % trip in entries:
        trip += 1

    folder = "%s/road_trip_%03d" % (SD_DIR, trip)
    os.mkdir(folder)
    return folder


def main():
    folder = make_trip_dir()

    camera = csi.CSI()
    camera.reset()
    camera.pixformat(csi.RGB565)
    camera.framesize(csi.VGA)  # PAG7936 records 640 x 400; use QVGA if too slow.
    camera.snapshot(time=2000)  # Let exposure and white balance settle.

    led = machine.LED("LED_RED")
    stop_button = machine.Pin("SW", machine.Pin.IN)
    clip = 1

    while True:
        path = "%s/road_%04d.mjpeg" % (folder, clip)
        tilt_path = "%s/road_%04d_imu.csv" % (folder, clip)
        with open(tilt_path, "w") as tilt_log:
            tilt_log.write("frame,t_ms,pitch_deg,roll_deg\n")
            video = mjpeg.Mjpeg(path)
            started = time.ticks_ms()
            last_sync = started
            frames = 0
            stop_requested = False
            print("Recording:", path)
            print("Camera tilt:", tilt_path)

            try:
                led.on()
                while time.ticks_diff(time.ticks_ms(), started) < CLIP_MS:
                    if stop_button.value() == 0:
                        stop_requested = True
                        break

                    frame = camera.snapshot()
                    t_ms = time.ticks_diff(time.ticks_ms(), started)
                    pitch = imu.pitch()
                    roll = imu.roll()
                    if pitch > 180:
                        pitch -= 360
                    if roll > 180:
                        roll -= 360

                    video.write(frame, quality=JPEG_QUALITY)
                    tilt_log.write("%d,%d,%.2f,%.2f\n" %
                                   (frames, t_ms, pitch, roll))
                    frames += 1

                    now = time.ticks_ms()
                    if time.ticks_diff(now, last_sync) >= SYNC_MS:
                        video.sync()
                        tilt_log.flush()
                        last_sync = now
            finally:
                # MJPEG needs close() to make the completed clip playable.
                try:
                    video.close()
                finally:
                    led.off()

        print("Saved:", path, "frames:", frames)
        if stop_requested:
            print("Stopped by SW button. It is now safe to remove power.")
            return
        clip += 1


if __name__ == "__main__":
    main()
