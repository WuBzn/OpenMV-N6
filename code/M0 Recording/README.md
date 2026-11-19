# M0 擷取與紀錄

**責任：** 錄影、時間戳、IMU、每幀紀錄（含幀數與 FPS），讓桌機可以重現板上的結果。設計文件：[5.1 節](../../docs/FCW_TTC_design.md#51-m0-擷取與紀錄)。

這個資料夾只放部署在 OpenMV N6 上的程式：

| 檔案 | 說明 |
|---|---|
| [m0_recorder.py](m0_recorder.py) | 錄 640×400 MJPEG，每段 1 分鐘；每幀記錄時間戳、IMU（pitch/roll、角速度、加速度）和各階段耗時；另外在各階段之間多讀 IMU，存成頻率較高的 `imu.csv`；每段記錄幀數和平均 FPS。`RUN_MODEL = True` 時同時跑偵測和 tracker，並記錄偵測框和 track |
| [m0_recorder_192.py](m0_recorder_192.py) | 同樣的錄影和紀錄格式，但用 192×192 模型（`/rom/yolo_model_192x192.bin`）只做偵測，沒有 tracker、不產生 `*_tracks.csv`。單一檔案，不用另外放 `yolo_tracker.py`，可以直接從 IDE 存成 `main.py`。見下方「只有偵測的錄影」 |
| [m0_recorder_256.py](m0_recorder_256.py) | 和 `m0_recorder_192.py` 相同，但用 256×160 模型（`/rom/yolo_model_256x160.bin`）。ROMFS 的模型不能用時，自動改用卡上 `/sdcard/model/` 的備份。見下方「只有偵測的錄影」 |

桌機端的工具在 [M7](../M7/README.md)：`check_log_replay.py`（回放檢查和 FPS 摘要）、`test_m0_recorder.py`（單元測試）、`convert_videos_to_mp4.py`（轉成 MP4）。

## 部署

1. 把 `m0_recorder.py` 複製到 microSD 根目錄。`RUN_MODEL = True`（預設）時，還要一併複製 [deploy/openmv_n6/yolo_tracker.py](../../deploy/openmv_n6/yolo_tracker.py)，並用 OpenMV IDE 的 Tools → ROM File System → Edit ROMFS on OpenMV Cam，把 [deploy/openmv_n6/yolo_model_256x160.bin](../../deploy/openmv_n6/yolo_model_256x160.bin) 加進 ROMFS（`/rom/yolo_model_256x160.bin`，也就是 `MODEL_PATH`）。
2. 用 OpenMV IDE 執行 `m0_recorder.py`，確認每 30 幀印出的 `Detections` 對著車輛時不是 0、`MaxScore` 會超過 0.5。要開機自動錄的話，就改名成 `main.py`。
3. 停車後按 SW 鍵，等紅燈熄滅再斷電。
4. 把 `fcw_trip_NNN/` 複製到電腦，在 repo 根目錄執行：

   ```bash
   python code/M7/check_log_replay.py path/to/fcw_trip_001
   ```

   每段會印出幀數、FPS、各階段平均耗時、IMU 的實際讀取頻率和最長間隔，以及偵測框數和 `model_max_score`。有跑模型的話，最後一行是 `PASS` 或 `FAIL`；模型跑了 300 幀以上卻沒有任何偵測框，也算 `FAIL`。

**常用設定**（檔案最上方）：

| 設定 | 預設 | 說明 |
|---|---|---|
| `RUN_MODEL` | `True` | `False` 時只錄影和 IMU，不需要模型檔，FPS 比較高 |
| `DRAW_TRACKS` | `True` | 只影響 IDE 預覽畫面，錄下的影片不會有框。車上錄影時建議設成 `False` |
| `MODEL_ROI` | `None` | 送進模型的畫面範圍，`None` 是整張畫面 |
| `CLIP_MS`、`JPEG_QUALITY` | 60 s、75 | 每段長度、MJPEG 品質 |
| `IMU_MIN_INTERVAL_MS` | 20 | 額外讀 IMU 時，距離上一次讀取至少要隔多久。IMU 約每 19 ms（52 Hz）才有新的取樣，讀得更密只會重複讀到同一筆 |

### 只有偵測的錄影（192、256）

`m0_recorder_192.py` 和 `m0_recorder_256.py` 只差在模型，紀錄格式相同。2026-11-09 上路用的是 192 版（`videos/openmv_n6/1109_fcw_trip_192yolo`）。

| | `m0_recorder_192.py` | `m0_recorder_256.py` |
|---|---|---|
| 模型 | `/rom/yolo_model_192x192.bin` | `/rom/yolo_model_256x160.bin`，備案是卡上的 `/sdcard/model/yolo_model_256x160.bin` |
| 板上狀態 | 上路確認可以偵測 | 還沒在板上跑過（重新匯出的 v2，見 [export_256x160](../../training/model_02_256/export_256x160/README.md)） |

1. 用 OpenMV IDE 的 Tools → ROM File System → Edit ROMFS on OpenMV Cam，把 [deploy/openmv_n6](../../deploy/openmv_n6/) 裡的模型加進 ROMFS，檔名不要改。ROMFS 的模型直接在 flash 上執行，不用先載入 RAM；從卡上載入的模型會先複製到 RAM。兩種都是用 NPU 推論。
2. 在 OpenMV IDE 打開錄影程式，先按停止，再用 Tools → Save open script to OpenMV Cam (as main.py) 存成 `main.py`，然後重開板子。從 IDE 直接執行也可以，會印出模型資訊和每 30 幀的 FPS、偵測框數、`MaxScore`、各階段耗時。
3. 停車後按 SW 鍵，等紅燈熄滅再斷電。
4. 把 `fcw_trip_NNN/` 複製到電腦，在 repo 根目錄執行：

   ```bash
   python code/M7/render_trip_video.py path/to/fcw_trip_NNN
   python code/M7/check_log_replay.py path/to/fcw_trip_NNN
   ```

   第一個把板上記錄的偵測框畫回影片，輸出 `fcw_trip_NNN/render/road_NNNN_boxes.mp4`；第二個印出每段的 FPS、IMU 頻率、各階段耗時、偵測框數和 `model_max_score`。整趟跑了 300 幀以上卻沒有任何偵測框時判定 `FAIL`。

**256 版的模型備案：** 開始錄影前，先拿第一張鏡頭畫面跑一次 ROMFS 的模型。ROMFS 裡沒有這個檔、載入失敗或輸出 NaN 時，自動改用卡上的備份。用的是哪一個、每個的檢查結果，會印在 IDE（`Model: ... check: ...`），也記在 `meta.json` 的 `model` 和 `model_check`。兩個都 NaN 時仍然會錄影和記錄 IMU，只是 `model_max_score` 都是 `nan`、沒有偵測框。第一版 256×160 就是從 ROMFS 載入全部 NaN、從卡上載入正常（2026-11-19），原因見 [export_256x160 的「v2」](../../training/model_02_256/export_256x160/README.md)。

紀錄格式和 `m0_recorder.py` 相同（`meta.json` 多了 `recorder`、`run_tracker: false`、`labels`、門檻值），只是沒有 `*_tracks.csv`、`stage_ms_track` 欄位留空。模型輸出有 NaN 時，`model_max_score` 會寫成 `nan`，這一幀不會有偵測框。

## 輸出

每次上電建立一個 `fcw_trip_NNN/`：

| 檔案 | 內容 |
|---|---|
| `meta.json` | 是否跑模型、模型路徑、`input_shape`／`output_shape`、輸入輸出的 dtype／scale／zero point、模型 ROI、畫面尺寸、tracker 參數、是否讀得到角速度和加速度、`IMU_MIN_INTERVAL_MS` |
| `clips.csv` | 每段一列：`clip, frames, first_t_ms, last_t_ms, fps`（幀數和平均 FPS） |
| `road_NNNN.mjpeg` | 畫框之前的原始畫面 |
| `road_NNNN_frames.csv` | 每幀一列：`frame`、`t_ms`、pitch/roll（°）、角速度（°/s）、加速度（mg）、各階段耗時（ms）、`model_max_score`（所有 anchor 在門檻和 NMS 之前的最高類別分數，沒跑模型時留空；2026-11-18 之前的紀錄沒有這一欄） |
| `road_NNNN_imu.csv` | 每次讀 IMU 一列：`frame`、`t_ms`、pitch/roll、角速度、加速度（欄位和單位同 `*_frames.csv`） |
| `road_NNNN_detections.csv` | 只在 `RUN_MODEL = True` 時產生：Soft-NMS 之後、tracker 之前的偵測框 |
| `road_NNNN_tracks.csv` | 只在 `RUN_MODEL = True` 時產生：每幀所有 track（含未確認的） |

- `frame` 是該段 MJPEG 裡的幀編號，從 0 開始，和影片的幀一一對應。
- `t_ms` 是從這次上電開始算的毫秒數，換段時會繼續累加。tracker 換段時不重設，回放時要從第一段依序跑，`check_log_replay.py` 會自動處理。
- 角速度和加速度是 IMU 晶片本身的軸向，還沒有轉到相機座標（pitch/roll 有轉）。讀不到時欄位留空。
- `*_frames.csv` 每幀只讀一次 IMU，頻率等於 FPS。`*_imu.csv` 另外在寫完 MJPEG、推論完、畫完框之後再讀，給 M3 積分角速度用：
  - 每幀的第一列就是 `*_frames.csv` 那一次讀取（`t_ms` 相同），之後的列是額外讀取，各有自己的 `t_ms`；`frame` 是讀取當下正在處理的幀。
  - 距離上一次讀取不到 `IMU_MIN_INTERVAL_MS` 時不讀，所以最多約 50 Hz。實際頻率看 `check_log_replay.py` 的輸出。
  - 推論中途沒辦法讀。每 10 秒寫卡時也會停一下，最長間隔會出現在那裡。
- 額外讀 IMU 的耗時記在 `stage_ms_imu_poll`，不算進其他階段。每幀第一次讀 IMU 仍然算在 `stage_ms_record`。
- 沒跑模型時，`stage_ms_model`、`stage_ms_track`、`stage_ms_draw` 欄位留空。
- 斷電時，最後一段不會寫進 `clips.csv`，MJPEG 也可能無法播放，但 CSV 會保留到最後一次 flush（每 10 秒一次）。

## 待做（見設計文件第 7 節）

- [ ] 在 N6 上錄一段 ≥ 1 分鐘的紀錄，`check_log_replay.py` 要回報 `PASS`。
- [x] 確認板上模型的實際輸入尺寸：`yolo_model_192x192.bin`（原名 `my_model_02_n6.bin`）是 192×192（2026-11-18 板上印出 `(1, 192, 192, 3)`）。已改成 256×160 的 `yolo_model_256x160.bin`。
- [ ] 在板上確認新模型：2026-11-18 上路測試（`fcw_trip_004`，11,577 幀）的偵測框是 0，但同一個 int8 ONNX 在桌機上對同樣的畫面有 70–100% 的幀偵測得到。2026-11-19 的自我檢查顯示第一版從 ROMFS 載入輸出全部是 NaN、從 SD 卡載入分數最高只有 0.5；重新匯出的 `yolo_model_256x160.bin` 待測。啟動時印出的模型資訊要是 input `(1, 160, 256, 3)` int8、output `(1, 10, 840)` float；IDE 預覽的框要對準車輛，並記下 `stage_ms_model`。
- [ ] 確認板上讀得到角速度（啟動時會印 `IMU gyro: True/False`），並用實驗找出晶片軸向和相機 pitch/yaw 的對應。
- [ ] 從 `check_log_replay.py` 的輸出記下 `imu.csv` 的實際頻率、最長間隔和 `stage_ms_imu_poll`，寫進設計文件第 5.4 節。
- [ ] 把實測的 FPS 和各階段耗時寫進設計文件第 3.6 節。
