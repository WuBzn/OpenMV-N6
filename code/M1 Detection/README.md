# M1 偵測

**責任：** YOLOv8 六類偵測（bicycle、bus、car、motorcycle、person、truck）加上 Soft-NMS，輸出每個框的 `(class, score, box)`，同時做 M0 的錄影和紀錄。設計文件：[5.2 節](../../docs/FCW_TTC_design.md#52-m1-偵測沿用)。

| 檔案 | 在哪裡執行 | 模型（ROMFS） |
|---|---|---|
| [m1_recorder_192.py](m1_recorder_192.py) | N6 | `/rom/yolo_model_192x192.bin`：畫面縮小 3.33 倍，上下補黑邊 |
| [m1_recorder_256.py](m1_recorder_256.py) | N6 | `/rom/yolo_model_256x160.bin`：畫面縮小 2.5 倍，不補黑邊。目前是 model_04（2026-12-05，見 [export_256x160](../../training/model_04/export_256x160/README.md)），匯出方式沿用 [model_02 的 v2](../../training/model_02_256/export_256x160/README.md) |

兩個檔案只差在模型。模型檔在 [deploy/openmv_n6/](../../deploy/openmv_n6/)，兩個模型的輸出都是 float `[1, 10, N]`，框是模型輸入的像素座標（192 版 N = 756，256 版 N = 840）。預過濾門檻 0.3，Soft-NMS 門檻 0.1。

回放：[M7 Replay/m1_recorder_replay.py](../M7%20Replay/m1_recorder_replay.py)。

## 部署

1. 用 OpenMV IDE 的 Tools → ROM File System → Edit ROMFS on OpenMV Cam，把模型加進 ROMFS，檔名不要改。
2. 打開錄影程式，先按停止，再用 Tools → Save open script to OpenMV Cam (as main.py) 存成 `main.py`，然後重開板子。從 IDE 直接執行時，每 30 幀會印出 FPS、偵測框數、`MaxScore` 和各階段耗時。
3. 停車後按 SW 鍵，等紅燈熄滅再斷電。
4. 把 `m1_recorder_192_trip_NN/` 或 `m1_recorder_256_trip_NN/` 複製到電腦，在 repo 根目錄執行：

   ```bash
   python "code/M7 Replay/m1_recorder_replay.py" path/to/m1_recorder_256_trip_01
   ```

   會印出每段的 FPS、各階段耗時、IMU 頻率、偵測框數和 `model_max_score`，並把板上的框畫回影片（`render/road_NNNN_boxes.mp4`）。模型跑了 300 幀以上卻沒有任何框時判定 `FAIL`。

## 輸出

M0 的檔案（`meta.json` 多了模型和門檻），再加上：

| 檔案 | 內容 |
|---|---|
| `road_NNNN_frames.csv` | M0 的欄位，再加上 `stage_ms_model`、`stage_ms_draw`、`stage_ms_imu_poll`（`stage_ms_track` 留空）和 `model_max_score`（門檻和 NMS 之前的最高類別分數） |
| `road_NNNN_imu.csv` | 每次讀 IMU 一列：每幀自己那一次，加上各階段之間多讀的（最多約 50 Hz） |
| `road_NNNN_detections.csv` | Soft-NMS 之後的框：`frame, class_id, score, x, y, w, h`（640×400 畫面像素） |

## 實測（2026-11-19 上路）

| | 192 版 | 256 版 |
|---|---|---|
| FPS | 7–10，卡在錄影 | 約 7–8；每幀錄影約 70 ms、模型約 30 ms |
| 偵測 | 板上偵測得到，但比桌機 `.pt` 少約 1/3 | 和桌機 ONNX + Soft-NMS 相當 |
| 已知問題 | 縮小比較多，機車常被判成 bicycle | 近距離機車會被判成 car；前車靠近時框會往上跳 |

紀錄在 `videos/openmv_n6/1119_m0_recorder_192/`、`1119_m0_recorder_256/`（錄的時候程式還叫 `m0_recorder_192/256`）。

## 待做

- [ ] **遠處機車。** 1121 停車場接近測試（256 版）：
  - 機車背面要到 9–16 m（框 17–30 px）才偵測到，尾燈明明看得到。
  - 30–40 km/h 時，TTC 3 s 對應 25–33 m，框只有 8–11 px。
  - 可以試：路徑中央裁一塊用較高解析度偵測、加大輸入尺寸，或補暗處機車背面的訓練資料。
  - 詳見 [M4 README](../M4%20TTC/README.md#1121-停車場測試板上2026-11-21)。
- [ ] **框座標的單位是 2.5 px**（256 版模型輸入的 1 個像素）。框寬每跳一格，165 px 的車變 1.5%、38 px 的機車變 6.6%。
