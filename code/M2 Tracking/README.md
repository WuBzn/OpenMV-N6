# M2 Tracker

**責任：** 跨幀配對偵測框、維持穩定的 track ID、管理 track 的生命週期（確認、預測、刪除）。設計文件：[5.3 節](../../docs/FCW_TTC_design.md#53-m2-tracker)。

| 檔案 | 在哪裡執行 | 說明 |
|---|---|---|
| [m2_tracker_192.py](m2_tracker_192.py)、[m2_tracker_256.py](m2_tracker_256.py) | N6 | M1 的錄影和偵測，再加上 tracker，多記錄 `*_tracks.csv`。兩個檔案只差在 `MODEL_PATH` 和 `RECORDER` |
| [test_kalman_tracking.py](test_kalman_tracking.py) | 桌機 | tracker 的單元測試（13 個） |

回放與板上比對：[M7 Replay/m2_tracker_replay.py](../M7%20Replay/m2_tracker_replay.py)。它載入同一份 `m2_tracker_*.py`，所以桌機和板上跑的是同一份 tracker。

## Tracker 設計

SORT：每個 track 一個 Kalman filter，每幀用 Hungarian 配對。

1. **過濾偵測框**：分數 ≥ 該類別的 UPDATE 門檻，依分數排序（分數相同時依輸入順序，讓板上和桌機一致），最多 32 個。
2. **預測**：狀態 `[u, v, s, r, u̇, v̇, ṡ]`（中心點、面積、寬高比，都除以畫面尺寸），等速度模型，用實際的 dt（由 `t_ms` 算出）。dt 不合理或超過 1 s 時清空所有 track。
3. **配對**：只配同一類別群組。Gate：IoU ≥ 0.1 或中心距離 ≤ 0.8 倍平均邊長。Cost = `1.25 − (IoU + 0.25/(1+d))`；每個 track 另有一個「不配對」欄（cost 32），讓配對數最多。
4. **更新**：配到的 track 做 KF 更新（Joseph form），類別改成這次偵測框的類別。連續配到 2 次就 confirmed。
5. **刪除**：連續 miss 超過 3 幀，或超過 0.6 s 沒有配到。
6. **開新 track**：沒配到的框，分數 ≥ NEW 門檻，而且和同群組既有 track 的 IoU ≤ 0.7。最多 16 個 track。

**類別群組**（`CLASS_GROUP`）：

| 群組 | 類別 |
|---|---|
| VEHICLE | bicycle、motorcycle、car、bus、truck |
| PERSON | person |

二輪和四輪之間可以跳類別。例如機車在遠處被判成 bicycle、近處被判成 car，還是同一個 ID。畫面和 `*_tracks.csv` 的類別是最近一次配到的偵測框的類別。

**門檻**（檔案最上方，順序同 LABELS）：

| | bicycle | bus | car | motorcycle | person | truck |
|---|---|---|---|---|---|---|
| NEW（開新 track） | 0.5 | 0.5 | 0.6 | 0.6 | 0.5 | 0.5 |
| UPDATE（更新既有 track） | 0.3 | 0.3 | 0.4 | 0.4 | 0.3 | 0.3 |

Q、R 的數值是暫定的，還沒用 N6 實際的偵測抖動校正。

## 部署

1. 模型放進 ROMFS（同 [M1](../M1%20Detection/README.md)）。
2. 打開 `m2_tracker_256.py` 或 `m2_tracker_192.py`，存成 `main.py`，重開板子。IDE 預覽畫面只畫 confirmed 的 track，沒配到偵測框的畫灰色並標 `pred`；錄下的影片沒有框。
3. 停車後按 SW 鍵，等紅燈熄滅再斷電。
4. 把 `m2_tracker_256_trip_NN/` 複製到電腦，在 repo 根目錄執行：

   ```bash
   python "code/M7 Replay/m2_tracker_replay.py" path/to/m2_tracker_256_trip_01
   ```

   會在桌機重跑 tracker，逐幀比對板上的 track，回報 `PASS` 或 `FAIL`，並輸出 `render/road_NNNN_tracks.mp4`。

## 輸出

M1 的檔案（`meta.json` 多了 tracker 參數），再加上：

| 檔案 | 內容 |
|---|---|
| `road_NNNN_tracks.csv` | 每幀所有 track（含未確認的）：`frame, t_ms, track_id, class_id, confirmed, matched, kf_x, kf_y, kf_w, kf_h, det_x, det_y, det_w, det_h, det_score`。`det_*` 只在這一幀有配到時才填 |

`stage_ms_track` 是 tracker 每幀的耗時。

## 桌機驗證（2026-11-19）

用 1119 上路的 M1 紀錄（板上的偵測框）在桌機跑 tracker：

| 紀錄 | 只配同類別：confirmed ID 數 | 類別群組：confirmed ID 數 | 中途換過類別、ID 沒斷的 track |
|---|---:|---:|---:|
| `1119_m0_recorder_192` | 553 | 456 | 148 |
| `1119_m0_recorder_256` | 525 | 477 | 113 |

另外用 `m2_tracker_256.py` 的紀錄函式寫出一趟模擬紀錄，`m2_tracker_replay.py` 回報 PASS；改掉一個 Kalman 框後回報 FAIL。

## 待做

- [ ] 板上實測：記下 `stage_ms_track` 和 FPS，`m2_tracker_replay.py` 要回報 PASS（板上用 float32，Kalman 框容許 0.05 px）。
- [ ] 設計文件 5.3 的兩段配對、自車運動補償、CIPV 較長的保留時間（之後再做）。
