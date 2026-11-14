# M0 擷取與紀錄

**責任：** 取得影像、時間戳和 IMU 資料，並留下每幀紀錄，讓桌機可以重現板上的結果。設計文件：[5.1 節](../../docs/FCW_TTC_design.md#51-m0-擷取與紀錄)。

| 檔案 | 在哪裡執行 | 說明 |
|---|---|---|
| [deploy/openmv_n6/fcw_logger.py](../../deploy/openmv_n6/fcw_logger.py) | OpenMV N6 | **每幀紀錄**：錄 640×400 MJPEG，同時跑偵測和 tracker，每幀寫入 IMU、各階段耗時、偵測框和 track（見下方） |
| [check_log_replay.py](check_log_replay.py) | 桌機 | M0 驗收：讀取 `fcw_trip_NNN/` 的 CSV，用桌機的 `TrackManager` 回放，逐幀比對板上的 track，並列出每段的 FPS 和各階段耗時 |
| [test_fcw_logger.py](test_fcw_logger.py) | 桌機 | 單元測試：用板上同一份程式寫出模擬紀錄，回放必須完全一致；也測試斷電截斷、參數不符警告、分數平手的順序 |
| [video_recording.py](video_recording.py) | OpenMV N6 | 只錄影：640×400 MJPEG，每段 1 分鐘，每幀的 pitch/roll 寫進 `*_imu.csv`。不跑模型，FPS 比較高 |
| [street_view_capture.py](street_view_capture.py) | OpenMV N6 | 收集訓練照片，每 6 秒拍一張，共 300 張 |
| [convert_videos_to_mp4.py](convert_videos_to_mp4.py) | 桌機 | 把 `videos/` 底下的原始錄影轉成瀏覽器可以播放的 MP4 |

## 每幀紀錄怎麼用

1. 把 `deploy/openmv_n6/` 的 `my_model_02_n6.py` 和 `fcw_logger.py` 複製到 microSD 根目錄，模型 `.bin` 放進 ROMFS（`/rom/my_model_02_n6.bin`）。
2. 用 OpenMV IDE 執行 `fcw_logger.py`。要開機自動錄的話，就改名成 `main.py`。車上錄影時可以把 `DRAW_TRACKS` 設成 `False`，省下畫框的時間。
3. 停車後按 SW 鍵，等紅燈熄滅再斷電。
4. 把 `fcw_trip_NNN/` 複製到電腦，執行：

   ```bash
   python code/M0/check_log_replay.py path/to/fcw_trip_001
   ```

   每段會印出 FPS 和各階段平均耗時，最後一行是 `PASS` 或 `FAIL`。

**輸出（每次上電一個 `fcw_trip_NNN/`）：**

| 檔案 | 內容 |
|---|---|
| `meta.json` | 模型路徑、`input_shape`／`output_shape`、模型 ROI、畫面尺寸、tracker 參數、是否讀得到角速度 |
| `road_NNNN.mjpeg` | 畫框之前的原始畫面，每段 1 分鐘 |
| `road_NNNN_frames.csv` | 每幀一列：`t_ms`、pitch/roll、角速度（°/s）、加速度（mg）、各階段耗時（ms） |
| `road_NNNN_detections.csv` | Soft-NMS 之後、tracker 之前的偵測框 |
| `road_NNNN_tracks.csv` | 每幀所有 track（含未確認的）：Kalman 框、這一幀配到的偵測框和分數 |

- `frame` 是該段 MJPEG 裡的幀編號，`t_ms` 是從這次錄影開始算的毫秒數，換段時會繼續累加。tracker 換段時不重設，所以回放要從第一段依序跑，`check_log_replay.py` 會自動依序處理。
- 角速度和加速度是 IMU 晶片本身的軸向，還沒有轉到相機座標（pitch/roll 有轉）。讀不到時欄位留空。

## 待做（見設計文件第 7 節）

- [ ] 在 N6 上用 `fcw_logger.py` 錄一段 ≥ 1 分鐘的紀錄，`check_log_replay.py` 要回報 `PASS`。
- [ ] 從 `meta.json` 確認板上模型的實際輸入尺寸（輸出 `[1, 10, 756]` 推算是 192×192，不是 256）。
- [ ] 確認板上讀得到角速度（啟動時會印 `IMU gyro: True/False`），並用實驗找出晶片軸向和相機 pitch/yaw 的對應。
- [ ] 把實測的 FPS 和各階段耗時寫進設計文件第 3.6 節。
