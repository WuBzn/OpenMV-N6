# code/：依 FCW 模組分類的程式

資料夾和[設計文件](../docs/FCW_TTC_design.md)第 2.2 節的模組表一一對應。每個資料夾裡的 README 說明這個模組負責什麼、有哪些程式、目前進度。

| 資料夾 | 模組 | 板上程式 | 現況 |
|---|---|---|---|
| [M0 Recording](M0%20Recording/) | 擷取與紀錄 | `m0_recorder.py`：只錄影、時間、IMU | 程式完成，待板上實錄 |
| [M1 Detection](M1%20Detection/) | 偵測 | `m1_recorder_192.py`、`m1_recorder_256.py`：M0 加上 YOLO | 已完成，兩版都上路實測過 |
| [M2 Tracking](M2%20Tracking/) | Tracker | `m2_tracker_192.py`、`m2_tracker_256.py`：M1 加上 tracker | 已完成，兩版都上路實測過（2026-11-21） |
| [M3 IMU](M3%20IMU/) | 自車運動 | — | 目前只有 README |
| [M4 TTC](M4%20TTC/) | TTC 估計 | `m4_ttc_256.py`：M2（256）加上尺度法 TTC，錄影改成 320×200 | 尺度法完成；板上停車場測試（2026-11-21，靜止和接近）：TTC 比參考值慢約 0.2 s，靜止目標不誤報；λ 爆掉和貼邊邊界已修（2026-11-22，待板上重測），待上路。距離法未做 |
| [M5 CIPV](M5%20CIPV/) | CIPV 選擇 | — | 目前只有 README |
| [M6 Warning](M6%20Warning/) | 警示邏輯 | — | 目前只有 README |
| [M7 Replay](M7%20Replay/) | 回放與評估 | 每個板上程式一個回放程式：`m0_recorder_replay.py`、`m1_recorder_replay.py`、`m2_tracker_replay.py`、`m4_ttc_replay.py` | 板上紀錄的回放已完成 |

## 使用方式

- **板上程式**：每個都是單一檔案。用 OpenMV IDE 打開後存成 `main.py`（Tools → Save open script to OpenMV Cam (as main.py)），開機就會開始錄。模型要先放進 ROMFS（見 [M1](M1%20Detection/README.md)）。
- **紀錄資料夾**：以程式名稱命名，每次上電一個，例如 `m0_recorder_trip_01/`、`m1_recorder_256_trip_01/`、`m2_tracker_256_trip_01/`、`m4_ttc_256_trip_01/`。
- **回放**：在 repo 根目錄執行對應的回放程式，例如 `python "code/M7 Replay/m1_recorder_replay.py" path/to/m1_recorder_256_trip_01`。
- **資料夾名稱有空格**：在命令列使用這些路徑時要加引號。
- **單元測試**（tracker、TTC）：

  ```bash
  python -B -m unittest discover -s "code/M2 Tracking" -p test_kalman_tracking.py -v
  python -B -m unittest discover -s "code/M4 TTC" -p test_scale_ttc.py -v
  ```

## 注意事項

- **模型檔在 [deploy/openmv_n6/](../deploy/openmv_n6/)**，不在 `code/` 裡。
- **板上和桌機用同一份程式。** `m2_tracker_replay.py` 直接載入 `code/M2 Tracking/m2_tracker_*.py`，`m4_ttc_replay.py` 直接載入 `code/M4 TTC/m4_ttc_256.py`，所以資料夾改名時，名稱開頭要保持 `M2`、`M4`。
- **`m4_ttc_256.py` 裡的偵測和 tracker 是 `m2_tracker_256.py` 的複本。** 改 tracker 時兩個檔案要一起改；`m4_ttc_replay.py` 對 M2 紀錄回報 PASS 就代表兩份一致。
- **每一階段的紀錄格式都包含前一階段的。** M1 的紀錄也能用 `m0_recorder_replay.py` 讀，M2 的紀錄也能用 `m1_recorder_replay.py` 讀，M4 的紀錄也能用 `m2_tracker_replay.py` 讀。
