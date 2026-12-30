# code/：依 FCW 模組分類的程式

資料夾和[設計文件](../docs/FCW_TTC_design.md)第 2.2 節的模組表一一對應。每個資料夾裡的 README 說明這個模組負責什麼、有哪些程式、目前進度。

| 資料夾 | 模組 | 板上程式 | 現況 |
|---|---|---|---|
| [M0 Recording](M0%20Recording/) | 擷取與紀錄 | `m0_recorder.py`：只錄影、時間、IMU | 程式完成，待板上實錄 |
| [M1 Detection](M1%20Detection/) | 偵測 | `m1_recorder_192.py`、`m1_recorder_256.py`：M0 加上 YOLO | 已完成，兩版都上路實測過 |
| [M2 Tracking](M2%20Tracking/) | Tracker | `m2_tracker_192.py`、`m2_tracker_256.py`：M1 加上 tracker | 已完成，兩版都上路實測過（2026-11-21） |
| [M3 IMU](M3%20IMU/) | 自車運動 | —（yaw 和地平線先放在 M5 的 `EgoMotion`） | 沒有自己的程式 |
| [M4 TTC](M4%20TTC/) | TTC 估計 | `m4_ttc_256.py`：M2（256）加上尺度法 TTC，錄影改成 320×200 | 尺度法完成；板上停車場測試（2026-11-21，靜止和接近）：TTC 比參考值慢約 0.2 s，靜止目標不誤報；λ 爆掉和貼邊邊界已修（2026-11-22），隨 M6 上路實測過（2026-11-30）。距離法未做 |
| [M5 CIPV](M5%20CIPV/) | CIPV 選擇 | `m5_cipv_256.py`：M4 加上地平線、yaw 和 CIPV 選擇 | 已完成，隨 M6 上路實測過（2026-11-30） |
| [M6 Warning](M6%20Warning/) | 警示邏輯 | `m6_warning_256.py`：M5 加上警示等級和 LED | 已完成，上路實測過（2026-11-30） |
| [M7 Replay](M7%20Replay/) | 回放與評估 | 每個板上程式一個回放程式：`m0_recorder_replay.py`、`m1_recorder_replay.py`、`m2_tracker_replay.py`、`m4_ttc_replay.py`、`m5_cipv_replay.py`、`m6_warning_replay.py` | M0–M4、M6 的板上紀錄回放已完成（M5 的部分包含在 M6 裡） |

## 使用方式

- **板上程式**：每個都是單一檔案。用 OpenMV IDE 打開後存成 `main.py`（Tools → Save open script to OpenMV Cam (as main.py)），開機就會開始錄。模型要先放進 ROMFS（見 [M1](M1%20Detection/README.md)）。
- **紀錄資料夾**：以程式名稱命名，每次上電一個，例如 `m0_recorder_trip_01/`、`m1_recorder_256_trip_01/`、`m2_tracker_256_trip_01/`、`m4_ttc_256_trip_01/`、`m6_warning_256_trip_01/`。
- **回放**：在 repo 根目錄執行對應的回放程式，例如 `python "code/M7 Replay/m1_recorder_replay.py" path/to/m1_recorder_256_trip_01`。
- **資料夾名稱有空格**：在命令列使用這些路徑時要加引號。
- **單元測試**（tracker、TTC、CIPV、警示）：

  ```bash
  python -B -m unittest discover -s "code/M2 Tracking" -p test_kalman_tracking.py -v
  python -B -m unittest discover -s "code/M4 TTC" -p test_scale_ttc.py -v
  python -B -m unittest discover -s "code/M5 CIPV" -p test_cipv.py -v
  python -B -m unittest discover -s "code/M6 Warning" -p test_warning.py -v
  ```

## 注意事項

- **模型檔在 [deploy/openmv_n6/](../deploy/openmv_n6/)**，不在 `code/` 裡。
- **板上和桌機用同一份程式。** `m2_tracker_replay.py` 直接載入 `code/M2 Tracking/m2_tracker_*.py`，`m4_ttc_replay.py`、`m5_cipv_replay.py`、`m6_warning_replay.py` 也分別直接載入 M4、M5、M6 的板上程式，所以資料夾改名時，名稱開頭要保持 `M2`、`M4`、`M5`、`M6`。
- **後一階段的板上程式包含前一階段的複本。** `m4_ttc_256.py` 的偵測和 tracker 來自 `m2_tracker_256.py`，`m5_cipv_256.py` 的 M4 部分來自 `m4_ttc_256.py`，`m6_warning_256.py` 的 M5 部分來自 `m5_cipv_256.py`。改其中一段時，後面的檔案要一起改；用後一階段的回放程式讀前一階段的紀錄並回報 PASS，就代表兩份一致。
- **每一階段的紀錄格式都包含前一階段的。** 例如 M1 的紀錄也能用 `m0_recorder_replay.py` 讀，M2 的紀錄也能用 `m1_recorder_replay.py` 讀；M4、M5、M6 的紀錄也都能用 `m2_tracker_replay.py` 讀。
