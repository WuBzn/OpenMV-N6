# M0 擷取與紀錄

**責任：** 取得影像、時間戳和 IMU 資料，並留下每幀紀錄，讓桌機可以重現板上的結果。設計文件：[5.1 節](../../docs/FCW_TTC_design.md#51-m0-擷取與紀錄)。

| 檔案 | 在哪裡執行 | 說明 |
|---|---|---|
| [video_recording.py](video_recording.py) | OpenMV N6 | 錄 640×400 MJPEG 影片，每段 1 分鐘，並把每幀的 pitch/roll 寫進 `*_imu.csv` |
| [street_view_capture.py](street_view_capture.py) | OpenMV N6 | 收集訓練照片，每 6 秒拍一張，共 300 張 |
| [convert_videos_to_mp4.py](convert_videos_to_mp4.py) | 桌機 | 把 `videos/` 底下的原始錄影轉成瀏覽器可以播放的 MP4 |

## 待做（見設計文件第 7 節）

- [ ] 每幀紀錄偵測結果（`*_detections.csv`）和 track 輸出（`*_tracks.csv`）。
- [ ] 確認 `imu` 模組能不能讀到角速度，能的話寫進 `*_frames.csv`。
- [ ] 記錄各階段耗時（`StageMs`）和實際 FPS。
