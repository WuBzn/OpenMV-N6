# code/：依 FCW 模組分類的程式

資料夾和[設計文件](../docs/FCW_TTC_design.md)第 2.2 節的模組表一一對應。每個資料夾裡的 README 會說明這個模組負責什麼、有哪些程式、目前進度到哪裡。

| 資料夾 | 模組 | 目前的程式 | 現況 |
|---|---|---|---|
| [M0 Recording](M0%20Recording/) | 擷取與紀錄 | 板上錄影程式 `m0_recorder.py`：錄影、時間戳、IMU、幀數／FPS、每幀紀錄（可選擇是否跑偵測和 tracker） | 程式完成，待板上驗收 |
| [M1 Detection](M1%20Detection/) | 偵測 | 實作在 [deploy/openmv_n6/yolo_tracker.py](../deploy/openmv_n6/yolo_tracker.py) | 已完成 |
| [M2](M2/) | Tracker | `TrackManager` 單元測試，本體在 deploy 腳本 | 需修改 |
| [M3](M3/) | 自車運動 | 影片 roll 校正 | IMU 補償未開始 |
| [M4](M4/) | TTC 估計 | 距離標定擬合、距離與相對速度原型 | 部分完成 |
| [M5](M5/) | CIPV 選擇 | 自車路徑區域（走廊）繪製 | 未開始，目前只有顯示用的區域 |
| [M6](M6/) | 警示邏輯 | — | 未開始 |
| [M7](M7/) | 回放與評估 | M0 紀錄的回放檢查、影片轉檔、raw 與 tracker 的比較影片 | 部分完成 |

## 使用方式

- **桌機程式**：在 repo 根目錄執行，例如 `python code/M7/compare_kf_video.py --help`。程式會用 `Path(__file__).parents[2]` 找到 repo 根目錄，所以從其他目錄執行也可以。
- **板上程式**（M0 的 `m0_recorder.py`）：複製到 microSD 根目錄，用 OpenMV IDE 執行，或改名為 `main.py` 讓它開機自動執行。跑模型時要和 `deploy/openmv_n6/yolo_tracker.py` 一起複製（見 [M0](M0%20Recording/README.md)）。
- **資料夾名稱有空格**（`M0 Recording`、`M1 Detection`）：在命令列使用這些路徑時要加引號。
- **單元測試**：

  ```bash
  python -B -m unittest discover -s code/M7 -p "test_*.py" -v
  python -B -m unittest discover -s code/M2 -p test_kalman_tracking.py -v
  ```

## 注意事項

- **`deploy/openmv_n6/` 不在 `code/` 裡。** 它是要整包放上板子的部署資料夾（`.py` 加上 `.bin` 模型），M1 偵測和 M2 tracker 的實作都在這裡。桌機程式會直接載入同一份檔案，確保板上和桌機的行為一致。
- **有些程式會跨資料夾 import。** M4 的程式會從 M5 和 M7 載入共用的函式（在檔案開頭用 `sys.path.insert` 加入路徑），所以改資料夾名稱時要一起修改。M7 的 `check_log_replay.py` 會載入 M0 的 `m0_recorder.py`，它用「名稱開頭是 M0」來找資料夾，所以 M0 資料夾改名不影響。
- **部分程式需要的輸入資料已經不在工作目錄。** 詳見 [M4](M4/README.md) 和 [M5](M5/README.md) 的說明。
