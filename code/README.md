# code/：依 FCW 模組分類的程式

資料夾和[設計文件](../docs/FCW_TTC_design.md)第 2.2 節的模組表一一對應。每個資料夾裡的 README 會說明這個模組負責什麼、有哪些程式、目前進度到哪裡。

| 資料夾 | 模組 | 目前的程式 | 現況 |
|---|---|---|---|
| [M0](M0/) | 擷取與紀錄 | 每幀紀錄（錄影 + IMU + 偵測 + track）與桌機回放檢查、純錄影、板上拍照、影片轉檔 | 程式完成，待板上驗收 |
| [M1](M1/) | 偵測 | 實作在 [deploy/openmv_n6/my_model_02_n6.py](../deploy/openmv_n6/my_model_02_n6.py) | 已完成 |
| [M2](M2/) | Tracker | `TrackManager` 單元測試，本體在 deploy 腳本 | 需修改 |
| [M3](M3/) | 自車運動 | 影片 roll 校正 | IMU 補償未開始 |
| [M4](M4/) | TTC 估計 | 距離標定擬合、距離與相對速度原型 | 部分完成 |
| [M5](M5/) | CIPV 選擇 | 自車路徑區域（走廊）繪製 | 未開始，目前只有顯示用的區域 |
| [M6](M6/) | 警示邏輯 | — | 未開始 |
| [M7](M7/) | 回放與評估 | 桌機回放、raw 與 tracker 的比較影片 | 部分完成 |

## 使用方式

- **桌機程式**：在 repo 根目錄執行，例如 `python code/M7/compare_kf_video.py --help`。程式會用 `Path(__file__).parents[2]` 找到 repo 根目錄，所以從其他目錄執行也可以。
- **板上程式**（M0 的 `video_recording.py`、`street_view_capture.py`）：用 OpenMV IDE 執行，或複製到 microSD 根目錄並改名為 `main.py`。每幀紀錄的 [deploy/openmv_n6/fcw_logger.py](../deploy/openmv_n6/fcw_logger.py) 會 import 部署腳本，所以要和 `my_model_02_n6.py` 一起複製到 microSD 根目錄（見 [M0](M0/README.md)）。
- **單元測試**：

  ```bash
  python -B -m unittest discover -s code/M0 -p "test_*.py" -v
  python -B -m unittest discover -s code/M2 -p test_kalman_tracking.py -v
  ```

## 注意事項

- **`deploy/openmv_n6/` 不在 `code/` 裡。** 它是要整包放上板子的部署資料夾（`.py` 加上 `.bin` 模型），M1 偵測和 M2 tracker 的實作都在這裡。桌機程式會直接載入同一份檔案，確保板上和桌機的行為一致。
- **有些程式會跨資料夾 import。** M4 的程式會從 M5 和 M7 載入共用的函式（在檔案開頭用 `sys.path.insert` 加入路徑），所以改資料夾名稱時要一起修改。
- **部分程式需要的輸入資料已經不在工作目錄。** 詳見 [M4](M4/README.md) 和 [M5](M5/README.md) 的說明。
