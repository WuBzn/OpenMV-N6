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

## 板上實測（2026-11-21）

紀錄：`videos/openmv_n6/1121_m2_tracker_192`（`m2_tracker_192.py`，白天台北市區，9 段、3653 幀）。

- `m2_tracker_replay.py` 回報 **PASS**：3653 幀的 track 都和板上一致。
- FPS 6.8–8.3。每幀耗時中位數：record 約 65 ms、model 約 26 ms、track 每段 2–6 ms。track 的耗時和 track 數成正比，每個約 1.8 ms（9 個 track 約 17 ms）。
- record 偶爾會卡到 437 ms（SD 卡寫入），每段有 5–12 幀的 dt 超過 200 ms。

| 項目 | 結果 |
|---|---|
| track ID | 479 個，其中 418 個 confirmed |
| confirmed 存活時間 | 中位數 1.9 s；≥ 3 s 的有 118 個，≥ 10 s 的有 15 個，最長 33.7 s |
| 中途換過類別、ID 沒斷 | 105 個，以 car↔motorcycle、motorcycle↔bicycle 最多 |
| 畫出的框是預測框（`pred`） | 約 21%。沒配到之後有 46% 再配回來（大多只斷 1 幀），其餘連續 miss 3 次後刪除 |
| 同一個物體 1 秒內換成新 ID | 約 31 次，一半是斑馬線上的行人 |
| Kalman 平滑 | 框中心逐幀的抖動（二次差分中位數）3.8 px，偵測框是 5.0 px |

跟車片段 207–256 s（第 4 段 frame 201 到第 5 段 frame 103）：同一台前車先是 #253（15.8 s），後來是 #266（27.5 s）。#266 跨過第 4→5 段 ID 沒變。中間換 ID 是因為自車左轉（gyro 約 −20 到 −33 °/s），前車出畫面約 1.5 s，超過 `MAX_MISSING_SECONDS`。

## 待做

- [x] 板上實測：記下 `stage_ms_track` 和 FPS，`m2_tracker_replay.py` 要回報 PASS（2026-11-21，見上一節）。
- [ ] gate 的比較加 epsilon。框座標以 2.5 px 為單位，中心距離可能剛好等於門檻（20 / 25 = 0.8），板上 float32 和桌機的判斷就會不同（1121 停車場 `motorbike_approach` 第 3 段 f163，回放之後 ID 全部錯開）。`m4_ttc_256.py` 裡的複本要一起改。
- [ ] 設計文件 5.3 的兩段配對、自車運動補償、CIPV 較長的保留時間（之後再做）。1121 跟車片段的前車在左轉時換了 ID，就是自車運動補償要處理的情況。
