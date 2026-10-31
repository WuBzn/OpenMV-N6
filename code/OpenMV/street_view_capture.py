# OpenMV Cam N6：行車路況訓練照片收集器
# 30 分鐘拍 300 張：每 6 秒拍一張，以 JPEG 品質 85 寫入 microSD。
import os
import sys
import time
import csi

TOTAL_PHOTOS = 300
INTERVAL_MS = 6000
START_DELAY_SECONDS = 10
JPEG_QUALITY = 85
STATUS_FILE = "/sdcard/capture_status.txt"


def write_status(message):
    """同時寫到終端與 SD 卡。

    使用行充時看不到 IDE 終端，事後仍可從
    /sdcard/capture_status.txt 判斷程式停在哪一步。
    """
    print(message)
    try:
        status = open(STATUS_FILE, "a")
        status.write(message + "\n")
        status.close()
    except OSError:
        pass

# 確認已插入 microSD，並為這次拍攝建立新資料夾
try:
    entries = os.listdir("/sdcard")
except OSError:
    raise RuntimeError("找不到 microSD，請插卡後重新上電")

write_status("=== OpenMV N6 cold boot ===")
write_status("01 microSD mounted")

try:
    trip = 1
    while ("trip_%03d" % trip) in entries:
        trip += 1

    folder = "/sdcard/trip_%03d" % trip
    os.mkdir(folder)
    write_status("02 folder created: " + folder)

    # 使用 N6 官方最精簡的初始化順序。感光元件預設已啟用
    # 自動曝光、自動增益與自動白平衡，不再額外呼叫可能有版本差異的 API。
    cam = csi.CSI()
    cam.reset()
    cam.pixformat(csi.RGB565)
    cam.framesize(csi.HD)      # 1280 × 800
    write_status("03 camera configured")

    cam.snapshot(time=3000)    # 讓自動曝光與白平衡穩定
    write_status("04 camera warm-up completed")

    write_status("05 capture starts in %d seconds" % START_DELAY_SECONDS)
    time.sleep(START_DELAY_SECONDS)

    for index in range(TOTAL_PHOTOS):
        cycle_start = time.ticks_ms()
        number = index + 1
        path = "%s/image_%06d.jpg" % (folder, number)

        img = cam.snapshot()

        # SD 卡偶發忙碌時再試一次；第二次仍失敗會進入下方的錯誤記錄。
        try:
            img.save(path, quality=JPEG_QUALITY)
        except OSError as error:
            write_status("SD write failed once, retrying: %r" % error)
            time.sleep_ms(500)
            img.save(path, quality=JPEG_QUALITY)

        write_status("[%03d/%03d] saved: %s" %
                     (number, TOTAL_PHOTOS, path))

        # 把拍攝及存檔時間算在 6 秒間隔內，避免時間持續漂移。
        elapsed_ms = time.ticks_diff(time.ticks_ms(), cycle_start)
        remaining_ms = INTERVAL_MS - elapsed_ms
        if remaining_ms > 0:
            time.sleep_ms(remaining_ms)

    write_status("DONE: 300 photos saved in " + folder)

except Exception as error:
    write_status("ERROR: %r" % error)

    # MicroPython 可將完整 traceback 寫進檔案，方便精確判斷故障行數。
    try:
        error_file = open("/sdcard/capture_error.txt", "w")
        sys.print_exception(error, error_file)
        error_file.close()
    except Exception:
        pass

    # 保留錯誤狀態，不讓 main.py 結束後的行為干擾診斷。
    while True:
        time.sleep(1)
