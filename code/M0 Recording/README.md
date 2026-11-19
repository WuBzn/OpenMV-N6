# M0 擷取與紀錄

**責任：** 錄影、時間戳、幀數、IMU，不跑模型。設計文件：[5.1 節](../../docs/FCW_TTC_design.md#51-m0-擷取與紀錄)。

| 檔案 | 在哪裡執行 | 說明 |
|---|---|---|
| [m0_recorder.py](m0_recorder.py) | N6 | 錄 640×400 MJPEG，每段 1 分鐘；每幀記錄時間、IMU 和各階段耗時 |

回放：[M7 Replay/m0_recorder_replay.py](../M7%20Replay/m0_recorder_replay.py)。

## 部署

1. 用 OpenMV IDE 打開 `m0_recorder.py`，先按停止，再用 Tools → Save open script to OpenMV Cam (as main.py) 存成 `main.py`，重開板子後就會開始錄。直接從 IDE 執行也可以，每 30 幀會印出 FPS。
2. 停車後按 SW 鍵，等紅燈熄滅再斷電。
3. 把 `m0_recorder_trip_NN/` 複製到電腦，在 repo 根目錄執行：

   ```bash
   python "code/M7 Replay/m0_recorder_replay.py" path/to/m0_recorder_trip_01
   ```

   會印出每段的幀數、FPS 和各階段耗時，並輸出 `render/road_NNNN.mp4`。

## 輸出

每次上電建立一個 `m0_recorder_trip_NN/`（01、02…）：

| 檔案 | 內容 |
|---|---|
| `meta.json` | 畫面尺寸、JPEG 品質、每段長度、讀不讀得到角速度和加速度、韌體版本 |
| `clips.csv` | 每段一列：`clip, frames, first_t_ms, last_t_ms, fps` |
| `road_NNNN.mjpeg` | 原始畫面 |
| `road_NNNN_frames.csv` | 每幀一列：`frame, t_ms, pitch_deg, roll_deg, gyro_*_dps, acc_*_mg, stage_ms_snapshot, stage_ms_record` |

- `frame` 是該段 MJPEG 裡的幀編號，從 0 開始。`t_ms` 是 snapshot 完成的時間，從這次上電開始算，換段時繼續累加。
- IMU 每幀讀一次，頻率等於 FPS。pitch/roll 已由韌體轉到相機座標；角速度和加速度是晶片本身的軸向，讀不到時欄位留空。
- 每 10 秒寫一次卡。斷電時，最後一段不會寫進 `clips.csv`，但 CSV 會保留到最後一次寫卡，回放程式也能讀沒關好的 MJPEG。

**設定**（檔案最上方）：`CLIP_MS`（每段長度，60 s）、`JPEG_QUALITY`（75）、`SYNC_MS`（寫卡間隔，10 s）。

## 待做

- [ ] 在板上錄一段，記下只錄影時的 FPS。
- [ ] 確認板上讀得到角速度（啟動時會印 `IMU gyro: True/False`），並用實驗找出晶片軸向和相機 pitch/yaw 的對應（M3）。
