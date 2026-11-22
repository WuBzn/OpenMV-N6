# 前方碰撞警示（FCW）與 TTC 設計文件

| 項目 | 內容 |
|---|---|
| 狀態 | 草稿 v0.1（2026-11-14） |
| 分支 | `claude/FCW-TTC` |
| 平台 | OpenMV N6、單一前向相機（PAG7936，640×400）、板載 IMU |
| 最終目標 | 對自車路徑上最近的目標估計 TTC（time to collision），在危險時發出警示 |

這份文件是實作時的對照表。第 1–4 節說明「要做什麼、為什麼這樣做」，第 5 節是各模組的規格，第 7 節是可以逐項勾選的實作清單。文件中的參數除非標明「已校正」，否則都是**暫定起始值**，需要用第 5.8 節的資料校正。

---

## 0. 一頁摘要

**核心觀念：** FCW 的 tracker 不需要把畫面上每個物體都追好，它只有一個任務：

> 對自車路徑上最近的目標（CIPV，closest in-path vehicle），盡快給出穩定、可信的 TTC。

**主要設計決定：**

1. **Tracker 沿用 SORT 骨架**（Kalman filter + Hungarian），改成 ByteTrack 式兩段配對，不使用 DeepSORT 的外觀特徵（ReID）。
2. **TTC 以框的尺度變化為主**：對 `ln(框寬)` 做 Kalman filter，它的變化率剛好等於 `1/TTC`。這個方法不需要知道距離、相機高度或 pitch。
3. **接地點距離法是輔助**：用來排序哪台車比較近、判斷在不在自車路徑上，並和尺度法交叉檢查。它對 pitch 極度敏感，所以必須搭配 IMU 補償。
4. **配對時使用類別群組**：car/bus/truck 視為同一群，避免 YOLO 跳類別時 track 斷掉。
5. **只有「有量測」的幀可以升級警示**，只有預測的幀最多只能維持目前的警示等級。

**第一版範圍：** 白天、乾燥路面、市區直路，相對接近速度 ≤ 30 km/h 的同車道車輛（理由見第 3 節）。

**最優先的下一步：** 先完成第 7 節的「M0 基礎量測」和「M1 最小可行 FCW」。

---

## 1. 目標與範圍

### 1.1 系統要做到的事

- 在 OpenMV N6 板上即時運作。
- 每一幀輸出：目前的 CIPV、它的 TTC 與不確定度、警示等級（0 無／1 注意／2 警告）。
- 每一幀都留下紀錄，讓桌機可以用**完全相同的程式碼**回放與評估。

### 1.2 第一版範圍內

- 白天、乾燥路面、市區直路或緩彎。
- 目標類別：car、bus、truck、motorcycle。bicycle 和 person 會照常追蹤，但第一版不保證它們的警示效能。
- 相對接近速度 ≤ 30 km/h。

### 1.3 不在範圍內

- 自動煞車或任何車輛控制。
- 夜間、雨天、逆光等低能見度情境（之後再擴充）。
- 依彎道曲率預測自車路徑（第 3 階段才做）。
- 車頭時距 THW（headway）：需要自車速度，目前沒有速度感測器。
- 多目標追蹤 benchmark 指標（MOTA、IDF1）。

---

## 2. 系統全貌

### 2.1 資料流

```
【OpenMV N6，每一幀】

M0 擷取與紀錄：影像 640×400 + 時間戳 + IMU（pitch/roll，角速度若可取得）
 │
 ▼
M1 偵測：YOLOv8 六類（256×160 輸入）+ Soft-NMS → (class, score, box)
 │
 ▼
M2 Tracker：KF 預測 → 兩段 Hungarian 配對 → KF 更新 → 生命週期
 │                ▲
 │                │ 自車 pitch / yaw 造成的畫面位移
 │            M3 自車運動（IMU）
 │                │ 校正後的地平線
 ▼                ▼
M4 每個 track 的 TTC
 │   • 尺度法：KF[ln w, λ]，λ = 1/TTC（主要）
 │   • 距離法：接地點 → Z → KF[Z, Ż]（輔助）
 ▼
M5 CIPV 選擇：在自車路徑走廊內、最近、已確認的 track（含遲滯）
 │
 ▼
M6 警示邏輯：TTC 門檻 + 持續時間 + 遲滯 → 警示等級 → 畫面／LED／蜂鳴器

【桌機】

M7 回放與評估：讀取 M0 的每幀紀錄，跑同一份 TrackManager / TTC / CIPV / 警示程式碼
               → CSV、疊圖影片、指標
```

### 2.2 模組現況

| 模組 | 責任 | 程式位置 | 現況 |
|---|---|---|---|
| M0 擷取與紀錄 | 影像、時間戳、IMU、幀數／FPS、每幀輸出 | [code/M0 Recording](../code/M0%20Recording/)：`m0_recorder.py`（板上，只錄影）；回放 [code/M7 Replay](../code/M7%20Replay/)：`m0_recorder_replay.py` | **程式完成，待板上實錄** |
| M1 偵測 | YOLOv8 六類 + Soft-NMS | [code/M1 Detection](../code/M1%20Detection/)：`m1_recorder_192.py`、`m1_recorder_256.py`（板上，錄影 + 偵測）；回放 `m1_recorder_replay.py` | **已完成**：兩版都已上路實測（2026-11-19） |
| M2 Tracker | 跨幀配對、ID、生命週期 | [code/M2 Tracking](../code/M2%20Tracking/)：`m2_tracker_192.py`、`m2_tracker_256.py`（板上，錄影 + 偵測 + tracker）；回放與板上比對 `m2_tracker_replay.py` | **已完成**：SORT + 類別群組（二輪、四輪同一群），兩版都已上路實測（2026-11-21，回放 PASS）；兩段配對與 M3 補償之後再做 |
| M3 自車運動 | 由 IMU 算出 pitch/yaw 造成的畫面位移與地平線 | [code/M3](../code/M3%20IMU/)：`rotate_video_about_center.py` | **未開始**：只有離線、固定角度的 roll 校正，IMU 補償還沒做 |
| M4 TTC 估計 | 尺度法 + 距離法 | [code/M4 TTC](../code/M4%20TTC/)：`m4_ttc_256.py`（板上，M2 + 尺度法 TTC）、`test_scale_ttc.py`；回放與板上比對 `m4_ttc_replay.py`。舊的距離標定擬合和 `CausalGroundMotion` 已移除，可從 commit `d7acfa7` 的 `code/M4/` 取回 | **尺度法完成，待板上實測**：已用 1121 紀錄在桌機回放（5.5.1 節）。距離法還沒做 |
| M5 CIPV 選擇 | 判斷誰在自車路徑上、誰最近 | [code/M5](../code/M5%20CIPV/)：`render_road_zones.py`（手動畫的區域，只用於顯示） | **未開始** |
| M6 警示邏輯 | 門檻、持續時間、遲滯 | [code/M6](../code/M6%20Warning/)（目前只有 README） | **未開始** |
| M7 回放與評估 | 用桌機重現板上結果、計算指標 | [code/M7 Replay](../code/M7%20Replay/)：每個板上程式一個回放程式（`m0_recorder_replay.py`、`m1_recorder_replay.py`、`m2_tracker_replay.py`） | **部分完成**：板上紀錄的回放已完成，還沒有 FCW 指標 |

各資料夾的程式說明見 [code/README.md](../code/README.md)。先前放在 `analysis/` 的分析筆記與結果（tracker 筆記、state estimator README、比較影片的 CSV 與摘要等）已從工作目錄移除，需要時可從 commit `801fa9e` 取回。

---

## 3. 設計依據：數字預算

這一節用現有的標定數字，估算系統需要看多遠、訊號有多大。結論決定了第 0 節的設計方向和第一版範圍。

### 3.1 相機與幾何（來自 road_0002 標定）

資料來源：`analysis/camera_calibration/road_0002_distance_fit.json`，由 [code/M4/fit_road_0002_distance.py](../code/M4%20TTC/fit_road_0002_distance.py) 產生。這個檔案已從工作目錄移除，可以從 commit `801fa9e` 取回，或重新執行擬合程式產生。

| 量 | 數值 | 可信度 |
|---|---|---|
| 影像尺寸 | 640×400（`csi.VGA`，PAG7936） | 已確認 |
| 焦距 f | ≈ 544 px（水平 FOV ≈ 61°） | 推算值：假設光心在中間列、IMU pitch 等於光軸 pitch |
| 相機 pitch | ≈ 12.3° 向下 | IMU 讀值，需靜態量測確認（第 7 節 M0） |
| 相機高度 | 0.8–1.05 m | 依假設不同而變，需實測（第 7 節 M0） |
| 距離模型（影像座標，y 向下為正） | `Z = 532.886 / (y_top − 86.829)` 公尺 | 已用 2.61 m、7.76 m 兩條線擬合；12.6 m 留作驗證點（假設值 12.96 m） |
| 可信距離範圍 | 約 2.5–13 m | 超過 13 m 沒有量測點 |

`y_top` 是框底（接地點）在一般影像座標中的列數（最上方為 0）。

### 3.2 需要看多遠

警示要在 TTC ≈ 2.4 秒前發出（見 5.7 節）。加上約 1 秒的處理延遲（3.6 節），目標必須在 TTC ≈ 3.4 秒之前就已經被穩定追蹤：

| 相對接近速度 | TTC 2.4 s 時的距離 | TTC 3.4 s 時的距離（需開始追蹤） |
|---:|---:|---:|
| 20 km/h | 13 m | 19 m |
| 30 km/h | 20 m | 28 m |
| 40 km/h | 27 m | 38 m |
| 50 km/h | 33 m | 47 m |
| 60 km/h | 40 m | 57 m |

### 3.3 目標在畫面上有多大

框寬 `w = f · W / Z`，f ≈ 544 px：

| 距離 | 汽車（寬 1.8 m） | 機車（寬 0.7 m） | 行人（肩寬 0.5 m） |
|---:|---:|---:|---:|
| 10 m | 98 px | 38 px | 27 px |
| 20 m | 49 px | 19 px | 14 px |
| 30 m | 33 px | 13 px | 9 px |
| 40 m | 25 px | 10 px | 7 px |

模型輸入是寬 256、高 160，640×400 的畫面等比例縮小 2.5 倍，所以框邊在 640 畫面上的精度大約只有 **2 px** 的等級。（2026-11-18 之前板上用的是 192×192 的匯出版，縮小 3.33 倍，上下還要補黑邊。訓練是用 256，所以改成 256×160，見 5.2 節。）

### 3.4 為什麼距離法不能當主要的 TTC

距離對接地點 y 的敏感度是 `dZ/dy = Z² / 532.9`：

| 距離 | 每 1 px 誤差造成的距離誤差 | pitch 偏 1°（≈ 9.5 px）造成的距離誤差 |
|---:|---:|---:|
| 10 m | 0.19 m | −1.5 / +2.2 m |
| 20 m | 0.75 m | −5.3 / +11.1 m |
| 30 m | 1.69 m | 模型失效 |

車輛顛簸時，pitch 變化 0.5–1° 很常見。用距離微分算出的 Ż 會被這些變化淹沒，所以距離法只能當輔助。此外，IMU 的 pitch 讀值會受車輛加減速影響（錄影腳本的註解有寫到），而煞車正好是 FCW 最需要準確的時候。

### 3.5 尺度法的訊號有多大

框寬 w ∝ 1/Z，所以 `d(ln w)/dt = −Ż/Z = 1/TTC`。TTC = 2.4 s 時：

- 每秒框寬約增加 `1/2.4 ≈ 42%`（取 log）。
- 10 fps 時，每幀約增加 4.2%：30 m 的汽車（33 px）約多 1.4 px，跟 YOLO 本身約 2 px 的抖動同一個量級。
- **單幀看不出來，但累積起來很明顯。** 假設每幀有 2 px 的隨機誤差，用線性擬合估斜率：

| 目標 | 0.4 s（5 幀）的 TTC 誤差 | 1.0 s（10 幀）的 TTC 誤差 |
|---|---:|---:|
| 30 m 的汽車（33 px） | 約 ±45% | 約 ±16% |
| 20 m 的汽車（49 px） | 約 ±30% | 約 ±11% |

結論：尺度法大約需要 **0.5–1 秒**的資料才能收斂。這段時間要算進延遲預算，而且 track 不能中斷，否則要重新累積。

### 3.6 延遲預算（以 10 fps 計）

| 步驟 | 時間 | 說明 |
|---|---:|---|
| 擷取 + 推論 | ≈ 0.1 s | 1 幀，需在 N6 上實測 |
| 新 track 確認 | 0.1–0.2 s | 只有新出現的目標需要（例如前車閃開後露出的靜止車輛） |
| TTC 濾波收斂 | 0.5–1.0 s | 見 3.5 節 |
| 警示持續判斷 | 0.3 s | 見 5.7 節 |
| **合計** | **≈ 1.0–1.6 s** | |

**第一版範圍的由來：** 接近速度 30 km/h 時需要穩定追蹤到約 28 m，汽車在那裡約 35 px 寬，還做得到。40–50 km/h 需要 40–50 m（20–25 px），已經接近 256 輸入模型的極限；機車又窄 2.5 倍。所以第一版先鎖定 ≤ 30 km/h，等量測過實際的抖動與 FPS 再往上推。

---

## 4. 設計決定紀錄

| # | 決定 | 理由 | 何時重新評估 |
|---|---|---|---|
| D1 | Tracker 用 SORT 骨架 + ByteTrack 兩段配對，不用 DeepSORT | N6 算力有限，每個框多跑一次 ReID 網路會直接降低 FPS；前車在畫面上位置穩定，很少跟同類物體交錯；公開的 ReID 模型多半是針對行人訓練的 | 評估顯示 CIPV 的 ID 中斷主要來自擁擠機車群的交錯時 |
| D2 | TTC 以尺度法為主，距離法為輔 | 尺度法不需要距離標定，也不受 pitch 影響（3.4、3.5 節） | 距離標定延伸到 30 m，且 pitch 補償驗證有效時，可以改成兩者融合 |
| D3 | 配對時用類別群組 | YOLO 常在 car/bus/truck 之間跳類別，機車也會在遠處被判成 bicycle、近處被判成 car；只配同一類別的話，一跳類別 track 就斷。已實作：二輪、四輪同一群（VEHICLE），person 自成一群 | — |
| D4 | 只有「有量測」的幀可以升級警示 | 純預測的框會隨時間偏離；拿它升級警示容易誤報 | — |
| D5 | CIPV 用世界座標走廊判斷 | 手畫的影像區域在換車道、轉彎時會偏；有距離就能算出橫向距離 X | 距離不可信的遠處，暫時退回影像走廊 |
| D6 | 板上和桌機用同一份程式碼 | 目前 `TrackManager` 已經這樣做；FCW 的新模組也要遵守，評估結果才能代表板上行為 | — |

---

## 5. 模組設計

每個模組的格式：目的 → 輸入／輸出 → 做法 → 起始參數 → 驗收條件。

### 5.1 M0 擷取與紀錄

**目的：** 讓桌機能完全重現板上的偵測結果，並為評估提供時間對齊的資料。

**程式：** 每個階段的板上程式都會錄影和記錄，後一個階段多記錄自己的輸出：[m0_recorder.py](../code/M0%20Recording/m0_recorder.py)（只錄影、時間、IMU）、[m1_recorder_*.py](../code/M1%20Detection/)（加上 `*_detections.csv`、`*_imu.csv`）、[m2_tracker_*.py](../code/M2%20Tracking/)（再加上 `*_tracks.csv`）。下表是 M2 的完整格式。桌機回放在 [code/M7 Replay](../code/M7%20Replay/README.md)。

**每幀紀錄（每次上電一個 `<程式名>_trip_NN/`，例如 `m2_tracker_256_trip_01/`；每段影片一組 CSV）：**

| 檔案 | 欄位 |
|---|---|
| `meta.json` | 是否跑模型、模型路徑、`input_shape`／`output_shape`、模型 ROI、畫面尺寸、JPEG 品質、tracker 參數、是否讀得到角速度與加速度、IMU 額外讀取的最短間隔 |
| `clips.csv` | `clip, frames, first_t_ms, last_t_ms, fps`：每段的幀數和平均 FPS，在該段關檔時寫入 |
| `road_NNNN.mjpeg` | 畫框之前的原始畫面 |
| `*_frames.csv` | `frame, t_ms, pitch_deg, roll_deg, gyro_x_dps, gyro_y_dps, gyro_z_dps, acc_x_mg, acc_y_mg, acc_z_mg, stage_ms_snapshot, stage_ms_record, stage_ms_model, stage_ms_track, stage_ms_draw, stage_ms_imu_poll`（沒跑模型時，model、track、draw 的耗時留空） |
| `*_imu.csv` | `frame, t_ms, pitch_deg, roll_deg, gyro_*, acc_*`：每次讀 IMU 一列。每幀的第一列就是 `*_frames.csv` 那一次讀取（`t_ms` 相同），之後是在各階段之間額外讀的，最多約 50 Hz（見 5.4 節） |
| `*_detections.csv` | `frame, class_id, score, x, y, w, h`（Soft-NMS 之後、tracker 之前；只在跑模型時產生） |
| `*_tracks.csv` | 第 6.2 節中 M2 已有的欄位：`frame, t_ms, track_id, class_id, confirmed, matched, kf_x, kf_y, kf_w, kf_h, det_x, det_y, det_w, det_h, det_score`。每幀寫入所有 track（含未確認的）；`det_*` 只在這一幀有配到偵測時才填。M4（`m4_ttc_256.py`）再加上 `ell, lambda, sigma_lambda, ttc_scale, scale_status, ttc_ready`（5.5.1 節），`*_frames.csv` 多一個 `stage_ms_ttc`。M5–M6 完成後再往後加欄位 |

- `frame` 是該段 MJPEG 裡的幀編號（從 0 開始）。`t_ms` 是 snapshot 完成的時間，從這次上電開始算，換段時繼續累加。
- Tracker 換段時不重設，而且 dt 直接由紀錄的 `t_ms` 相減得到，所以桌機回放用的 dt 和板上完全相同。回放要從第一段依序跑。
- `gyro_*` 是 `imu.angular_rate_mdps()` 換算成 °/s，`acc_*` 是 `imu.acceleration_mg()`。兩者都是 IMU 晶片本身的軸向，韌體只有把 pitch/roll 轉到相機座標。讀不到時欄位留空。加速度可以用來判斷煞車時 pitch 是否可信（5.4 節）。
- `stage_ms_record` 包含每幀第一次讀 IMU 和寫 MJPEG。額外讀 IMU 的耗時記在 `stage_ms_imu_poll`，不算進其他階段。
- 寫 SD 卡是批次的：每 10 秒 flush 一次。每幀依序寫 detections → tracks → imu → frames，flush 也是同樣順序，所以只要某幀出現在 `*_frames.csv`，它的偵測、track 和 IMU 紀錄也已經寫進卡片。斷電時，回放只處理 `*_frames.csv` 裡有的幀。
- Tracker 排序偵測框時，分數相同就依輸入順序排。int8 模型的分數常常相同，而 MicroPython 的排序不穩定，沒有這條規則的話，板上和桌機處理偵測框的順序可能不同。

**驗收：** `python "code/M7 Replay/m2_tracker_replay.py" <m2_tracker_*_trip 資料夾>` 對板上的紀錄回報 PASS：track id、類別、confirmed、matched 完全一致，偵測框與分數完全一致，Kalman 框誤差 ≤ 0.05 px（板上用 float32 計算）。

### 5.2 M1 偵測（沿用）

- 沿用 `model_02_256` 和 Soft-NMS。預過濾門檻 0.3，讓低分框能進到 tracker 的第二段配對。
- 板上模型改成 256×160 int8（[yolo_model_256x160.bin](../deploy/openmv_n6/yolo_model_256x160.bin)）。原本的 192×192 匯出版把畫面縮得比訓練時小，遠處車輛更難偵測。改了之後，在訓練圖上（設定 conf ≥ 0.3、IoU ≥ 0.5）recall 從 0.43（`.pt` 192）升到 0.51（int8 256×160，2026-11-19 重新匯出的 v2），640 寬時窄於 60 px 的小目標 recall 從 0.29 升到 0.39。匯出、量化和驗證的細節見 [training/model_02_256/export_256x160](../training/model_02_256/export_256x160/README.md)。板上的推論時間還沒量。
- 已知問題（11/10 簡報）：car 和 motorcycle 以外的類別比較容易誤判。第一版靠 D3 的類別群組吸收這個問題。

### 5.3 M2 Tracker

**目的：** 讓 CIPV 的 ID 盡量不中斷，並讓新出現的目標盡快被確認。

#### 5.3.1 狀態

沿用目前的 7 維 KF `[u, v, s, r, u̇, v̇, ṡ]`（正規化座標、實際 dt），它負責配對用的位置預測。TTC 不從這個 KF 讀取，改由 M4 的專用濾波器處理（D2）。原因是這個 KF 的 Q 是為了配對穩定調的，`ṡ` 有平滑造成的延遲。

#### 5.3.2 兩段配對（ByteTrack 式）

| 階段 | 偵測框 | track | Gate |
|---|---|---|---|
| 1 | 高分：`score ≥ NEW_SCORE_BY_CLASS` | 全部 | 同類別群組，且 IoU ≥ 0.1 或中心距離 ≤ 0.8（同目前） |
| 2 | 低分：`UPDATE ≤ score < NEW` | 第 1 段沒配到的 | 同類別群組，且 IoU ≥ 0.3（比較嚴格，因為低分框比較不可靠） |

- 兩段都用目前的 cost（`1.25 − (IoU + 0.25/(1+d))`）和 dummy 欄 Hungarian。
- 只有第 1 段沒配到的高分框可以開新 track。

這修正了目前的問題：現在所有框都放在同一次 Hungarian，cost 沒有考慮分數，低分框可能因為幾何位置稍好，就搶走高分框的配對。

#### 5.3.3 類別群組與類別投票

| 群組 | 類別 |
|---|---|
| VEHICLE | car、bus、truck |
| TWO_WHEELER | motorcycle、bicycle |
| PERSON | person |

- Gate 改成比較群組，不比較單一類別。
- 顯示的類別用最近 10 次配對的分數加權投票決定。

#### 5.3.4 自車運動補償

KF 預測之後、配對之前，用 M3 算出的畫面位移修正預測框的中心：

```
Δv_px ≈ f · tan(Δpitch)      # 垂直位移
Δu_px ≈ f · tan(Δyaw)        # 水平位移（轉彎）
```

位移方向需要用實驗確認（見 5.4 節）。

#### 5.3.5 生命週期

| 規則 | 一般 track | CIPV |
|---|---|---|
| 確認 | 連續 2 次配對（同目前） | 同左 |
| 刪除 | 連續 miss > 3 幀或 > 0.6 s（同目前） | miss > 1.0 s |
| 重複抑制 | 跟同群組 track 的 IoU > 0.7 時不開新 track（同目前） | 同左 |

CIPV 可以保留比較久，但依 D4，只有預測的幀不能升級警示。

**驗收：**
- 在評估片段上，CIPV 的 ID 中斷次數比目前版本少（目標值在取得基準後再訂）。
- 新目標從出現到確認 ≤ 0.3 s。
- [test_kalman_tracking.py](../code/M2%20Tracking/test_kalman_tracking.py) 全部通過（類別群組的測試已加入），並新增兩段配對的測試。

### 5.4 M3 自車運動

**目的：** 提供每幀的地平線位置給 M4 距離法使用，並提供畫面位移給 M2 預測使用。

**做法：**

1. **靜態基準**：停車時錄幾秒，取 pitch 的平均值當 `pitch_ref`（第 7 節 M0），並用標定點確認 `horizon_ref`。
2. **動態 pitch**：`Δθ = pitch(t) − pitch_ref`，地平線 `horizon_top(t) = horizon_top_ref − f · tan(Δθ)`。
   - 目前錄影腳本的定義是 pitch 向下為正。相機向下傾時，遠方景物在畫面上會往上移，所以上式是減號。**請在第一次實驗時用一個固定目標確認方向。**
3. **加減速的干擾**：加速度計算出的 pitch 在煞車時會偏掉。如果能讀到角速度，就用互補濾波：短時間用角速度積分，長時間用加速度計拉回。
   - OpenMV 韌體原始碼（`modules/py_imu.c`）有 `imu.angular_rate_mdps()`，回傳晶片 x、y、z 軸的角速度，單位是 mdps（量程 ±2000 °/s，取樣率 52 Hz）。這個值沒有像 pitch/roll 一樣轉到相機座標，哪一軸對應相機的 pitch、yaw 要用實驗確認。M0 的 `m0_recorder.py` 已經把它記錄成 `gyro_*_dps`，還需要在板上確認讀得到。
   - `*_frames.csv` 每幀只讀一次，頻率等於 FPS（跑模型時預計約 10 Hz），拿來積分角速度太粗。所以 M0 另外在寫完 MJPEG、推論完、畫完框之後多讀幾次，存成 `*_imu.csv`，兩次讀取至少間隔 20 ms（IMU 本身是 52 Hz）。M3 積分時用 `*_imu.csv`，依 `t_ms` 對齊到畫面。推論中途讀不到，所以實際頻率和最長間隔要看板上紀錄。
4. **Yaw**：如果能讀到 z 軸角速度，就用它算水平位移給 M2，並在轉彎時標記 `turning`，讓 M5 放寬或暫停走廊判斷。
5. **沒有可信的 pitch 時**：M4 只用尺度法，距離只用來排序遠近，不算 Ż。

**驗收：**
- 停車時，地平線的抖動 < 1 px。
- 在顛簸路段，同一台穩定跟車的前車，距離抖動比沒補償時明顯變小。

### 5.5 M4 TTC 估計

**目的：** 對每個已確認的 track 估計 TTC 和它的不確定度。

**範圍：** 所有在走廊內或附近的已確認 track 都要跑，不只 CIPV。這樣前車閃開、露出後面的車時，後面那台車已經有歷史資料，不必從零開始。

#### 5.5.1 尺度法（主要）

**量測：** `ℓ = ln(w_px)`，w 是這一幀**原始偵測框**的寬度，不是 KF 平滑後的框，避免重複濾波造成延遲。

只有同時符合以下條件時才更新：
- 這一幀有配對到偵測框。
- 框的左右邊不在畫面邊緣（各留 2 px）。
- `w ≥ 16 px`（暫定）。
- 框的形狀沒有突然改變：`ln(h/w)` 和上一幀相比的變化不超過 3σ（σ² 用兩個框各自的 `σ_ℓ(w)² + σ_ℓ(h)²` 相加）。單純變近或變遠時長寬比不變；長寬比突然改變，代表框只框到車的一部分（車從遮蔽物後面露出、被遮住一半、轉彎中），這時寬度的變化不是距離造成的。框的上緣或下緣貼著畫面邊緣時，高度被切到，不做這項檢查。

用寬度不用面積或高度，是因為框底常被引擎蓋或畫面下緣切掉，高度會跟著變，寬度比較穩定。高度只用來檢查形狀。

不另外設定「框太小就不算 TTC」的門檻：框越小，R 越大，σ_λ 也越大，警示條件 `λ − k·σ_λ` 自然比較難成立。1121 回放中，16–48 px 小框的 NIS 中位數是 0.46–0.49（理想值 0.45），代表 σ 對小框是準的。而且 FCW 需要小框：f = 544 px、車寬 1.8 m 時，以 50 km/h 接近靜止車，TTC 3 s 時的距離是 42 m，框只有約 23 px 寬；30 km/h 時約 39 px。

**狀態與模型：** `x = [ℓ, λ]`，`λ = dℓ/dt = 1/TTC`。

| 版本 | 預測 | 說明 |
|---|---|---|
| 線性（原本的第一版，未採用） | `ℓ ← ℓ + λ·dt`，`λ ← λ` | 接近時 λ 一直變大，常數模型跟不上：模擬（7 fps、2 px 雜訊、20 km/h）中 TTC 2–2.5 s 時中位數晚 0.25 s |
| **已實作**（`m4_ttc_256.py`） | `λ ← λ / (1 − λ·dt)`，`ℓ ← ℓ − ln(1 − λ·dt)` | `λ̇ = λ²` 的精確解（等速接近，TTC 每秒減少 1 秒），EKF，`F = [[1, dt/g], [0, 1/g²]]`，`g = 1 − λ·dt`。同樣的模擬只晚 0.02 s。λ·dt 很小時等於線性版；原本寫的一階近似 `λ + λ²·dt` 在 λ·dt < −1 時會變號，所以改用精確解。一步就會撞上時，這一步最多只走 TTC 的一半（`g ≥ 0.5`） |

**參數（暫定）：**

| 參數 | 值 | 說明 |
|---|---|---|
| R（ℓ 的量測雜訊） | `σ_ℓ = max(2.5 px / w, 0.02)` | 1121 `m2_tracker_256` 路測的框寬抖動（相鄰三幀二次差分）：16–32 px 0.074、32–64 px 0.054、64–128 px 0.030、≥128 px 0.021。192 版大 1.2–2.3 倍，所以只做 256 版。之後用 5.8 節資料集 A 校正 |
| Q（λ 的過程雜訊） | `q_λ = 0.1 s⁻³`，λ̇ 上的連續白雜訊：`Q = q_λ·[[dt³/3, dt²/2], [dt²/2, dt]]` | 允許前車煞車等變化 |
| 初始 λ | 0，`σ_λ = 0.5 s⁻¹` | 濾波器新建或重新開始時 |
| Gate | 量測和預測差超過 3σ 就不更新；連續 2 次被擋就從這次的寬度重新開始 | 擋掉 ID 換到別的物體、框被遮住等離群值。1121 回放中 14% 的量測被擋（多半在短命的 track），長時間跟的前車很少：#66 0 次、#425 255 幀中 3 次 |
| 閒置 | 超過 1.0 s 沒有可用的寬度就丟掉濾波器 | 例如框一直貼著畫面邊緣；λ 已過時，而且一直預測最後一定會「撞上」 |
| 形狀檢查 | `ln(h/w)` 相鄰兩幀的變化超過 3σ 就不用這一幀的寬度 | 1121 回放：被跳過的寬度 NIS 中位數約 15，其餘約 0.4；共跳過 12.9% 的寬度，長時間跟的前車只跳過 1–4% |
| 暖機 | 濾波器建立或重新開始後滿 1.0 s **而且**用了 5 個寬度，`ttc_ready` 才變成 1 | 1121 回放：濾波器前約 7 個寬度的 NIS 中位數 1.0–1.95（理想值 0.45），超過 3σ 的比例 13–25%。剛出現的車，λ 主要由前兩三個框決定，σ_λ 會低估不確定度（例如 #425 剛出現時 λ = 1.36 ± 0.25） |

**輸出：** `λ`、`σ_λ`、`ttc_scale = 1/λ`（λ ≤ 0 時代表沒有在接近，TTC 為無限大）、`scale_status`（0 只預測、1 已更新、2 被 gate 擋掉、3 重新開始、4 形狀改變所以沒用這一幀的寬度），以及 `ttc_ready`。M6 依 D4，只在 `scale_status = 1` **而且** `ttc_ready = 1` 的幀升級警示。

**1121 回放結果（桌機，`m4_ttc_replay.py`）：**
- 穩定跟車時（car #66）λ 在 −0.14 到 +0.10 之間，`σ_λ ≈ 0.13`，換算成 TTC 會在 6 s 到無限大之間跳，所以警示一定要看 `λ − k·σ_λ`。
- `λ − σ_λ > 1/3`（TTC < 3 s 的保守條件）原本出現在 20.4% 的幀。加入形狀檢查和暖機後降到 10.3%，少掉的主要是 track 剛出現時的假警示。前車真的接近時的警示保留（#425、#253 各 6 幀）。剩下的大多是對向來車（TTC 0.5–1.4 s）和路邊停的車：尺度法量到的接近速度是對的，但不在自車路徑上的車也會觸發，所以警示一定要先經過 M5。

#### 5.5.2 距離法（輔助）

**量測：** 接地點 `y_top` 用原始偵測框的下緣。只有以下條件都成立時才有效：
- 框的下緣不在畫面底部（留 2 px）。
- 換算出的 Z 落在可信範圍內（目前 2.5–13 m；完成第 7 節 M0 的 2–20 m 地面標定後延伸到 20 m）。

**換算：** `Z = 532.886 / (y_top − horizon_top(t))`，`horizon_top(t)` 來自 M3。

**濾波：** KF `[Z, Ż]`，等速模型。`σ_Z = (Z² / 532.9) · σ_y`，其中 `σ_y ≈ 2 px` 再加上 pitch 不確定度造成的 `f · σ_θ`。

**輸出：**
- `Z`、`Ż`
- `λ_dist = −Ż / Z`
- 橫向距離 `X = (u_c − c_x) · Z / f`，`u_c` 是框底中點，`c_x` 是光心，暫用 320。

#### 5.5.3 融合

| 版本 | 做法 |
|---|---|
| 第一版 | 警示只看尺度法的 λ。距離法只用來排序遠近和判斷是否在走廊內 |
| 改進版 | 兩者都有效時，用變異數倒數加權平均 λ。兩者差超過 3σ 時標記 `inconsistent`，這時只採用尺度法，而且不升級到等級 2 |

目前 `CausalGroundMotion` 的相對速度（中位數 + EMA + 3 秒線性擬合）保留給畫面顯示，**不作為警示依據**。

**驗收（暫定）：**
- 在資料集 B 的接近測試中，TTC 介於 1.5–4 s 時，`|TTC_est − TTC_true| ≤ 0.5 s`。
- 目標成為 CIPV 後 1 秒內收斂到這個誤差範圍。

### 5.6 M5 CIPV 選擇

**候選：** 已確認、屬於 VEHICLE／TWO_WHEELER／PERSON 群組、而且最近 0.3 s 內有量測的 track。

**判斷是否在自車路徑上：**

| 條件 | 判斷方式 |
|---|---|
| 距離有效 | `|X| ≤ EGO_HALF_WIDTH_M + MARGIN_M`，暫定 0.9 m + 0.3 m |
| 距離無效（太遠或被切到） | 退回影像走廊：框底中點落在目前手動畫的走廊射線之間（[render_road_zones.py](../code/M5%20CIPV/render_road_zones.py) 的幾何） |
| 轉彎中（M3 `turning`） | 走廊依 yaw 方向偏移，或暫停新的 CIPV 切換（第 3 階段實作） |

**排序：** 距離有效時按 Z 排序，否則按接地點 `y_top` 排序（越下面越近）。

**遲滯（避免 CIPV 一直跳）：**
- 新候選要連續 3 幀都排第一才切換。但如果新候選比目前的 CIPV 近 30% 以上（例如有車切入），就立即切換。
- 目前的 CIPV 被遮擋 ≤ 0.5 s 時保留，不切換。

**驗收（暫定）：** 在人工標記的評估片段中，CIPV 選擇正確的幀數比例 ≥ 95%。

### 5.7 M6 警示邏輯

**等級與門檻（暫定）：**

| 等級 | 條件 | 輸出 |
|---|---|---|
| 0 無 | — | — |
| 1 注意 | CIPV 的 TTC < 3.0 s | 畫面框變黃、LED |
| 2 警告 | CIPV 的 TTC < 2.0 s | 畫面框變紅、LED 閃爍、蜂鳴器 |

參考：NHTSA NCAP 的 FCW 確認測試依情境（前車靜止、減速、慢速行駛），要求在 TTC 約 2.0–2.4 秒之前發出警示（數值請以原文為準）。第一版先用上表，用資料集 C 調整誤報率後再定案。

**觸發與解除：**

| 規則 | 起始值 |
|---|---|
| 觸發 | 保守估計 `λ − k·σ_λ > 1/T` 連續成立 0.3 s，k = 1 |
| 解除 | `λ < 1/(T + 0.5 s)` 連續 1.0 s |
| 最短保持 | 1.0 s |
| 只有預測的幀 | 可以維持目前等級，但不能升級（D4） |
| 暖機中（`ttc_ready = 0`） | 不能升級（5.5.1 節） |
| λ ≤ 0（沒有在接近） | 開始走解除流程 |
| 近距離提醒（選配） | Z < 2.5 m 且 λ > 0 → 等級 1 |

持續時間用「秒」定義，不用「幀數」，這樣 FPS 改變時行為不會跟著變。

**驗收（暫定）：**
- 資料集 B 的接近測試中，≥ 90% 的試次在 TTC ≥ 2.0 s 時發出等級 2 警示。
- 資料集 C 的一般行車中，每小時誤報次數低於目標值（取得基準後訂定）。

### 5.8 M7 評估與工具

#### 資料集

| 代號 | 內容 | 用途 |
|---|---|---|
| A 靜態 | 停車狀態下錄前車或靜止目標，不同距離各 10 秒 | 量測 `ℓ` 和接地點 y 的抖動，作為 R 的依據 |
| B 控制接近 | 在封閉安全場地，以低速、固定速度接近**靜止目標**（停好的車或紙箱）；地上每 1 m 貼標記（2–20 m），用經過標記的時間推算真實 Z(t) 與 TTC | TTC 準確度、收斂時間、警示時機 |
| C 一般行車 | 既有的 1106／1107／1108 錄影，加上新錄、帶完整 M0 紀錄的片段 | 誤報率、CIPV 選擇、ID 中斷 |
| D 關鍵情境 | 切入（cut-in）、前車閃開露出靜止車輛（cut-out）、走走停停、顛簸、轉彎 | 針對性回歸測試 |

**安全提醒：** 資料集 B 只能用靜止目標、低速，在封閉場地進行，不要在真實車流中製造危險情境。

#### 指標

| 指標 | 定義 | 對應模組 |
|---|---|---|
| CIPV ID 中斷 | 每分鐘 CIPV 的 track ID 改變，但人工標記仍是同一台車的次數 | M2 |
| 確認延遲 | 目標第一次被偵測到 → track 確認的時間 | M2 |
| TTC 誤差 | 資料集 B 中 `|TTC_est − TTC_true|` 的中位數與 90 百分位 | M4 |
| CIPV 正確率 | 選出的 CIPV 與人工標記一致的幀數比例 | M5 |
| 警示時機 | 資料集 B 中，第一次等級 2 警示時的真實 TTC | M6 |
| 誤報率 | 資料集 C 中，每小時沒有真實危險卻發出等級 2 警示的次數 | M6 |
| 板上效能 | 各階段 ms、總 FPS、記憶體 | 全部 |

#### 工具

- **N6 紀錄回放腳本**：讀取 M0 的 CSV → 跑 `TrackManager` + M4/M5/M6 → 輸出 CSV 與疊圖影片（CIPV 標示、TTC、警示等級）。
- **單元測試**：擴充 [test_kalman_tracking.py](../code/M2%20Tracking/test_kalman_tracking.py)，加入尺度濾波器、兩段配對、類別群組、CIPV 遲滯、警示遲滯的測試。

---

## 6. 介面與資料結構

### 6.1 Track 欄位

| 欄位 | 型別 | 來源 | 說明 |
|---|---|---|---|
| `id` | int | M2 | |
| `group` | int | M2 | VEHICLE／TWO_WHEELER／PERSON |
| `class_id` | int | M2 | 投票結果 |
| `filter` | BoxKalmanFilter | M2 | 現有的 7 維 KF |
| `last_detection_box` | tuple | M2 | 原始偵測框（已存在） |
| `matched`、`hits`、`hit_streak`、`misses`、`missing_seconds`、`confirmed` | | M2 | 已存在 |
| `scale_filter` | ScaleTTCFilter | M4 | `[ℓ, λ]` 與 2×2 covariance。實作上放在 `TTCManager.filters[track.id]`，不放進 `Track`，這樣 M2 的 tracker 不用改 |
| `ground_filter` | GroundRangeFilter | M4 | `[Z, Ż]` 與 2×2 covariance，量測無效時為 None |
| `lateral_m` | float 或 None | M4 | 橫向距離 X |
| `in_path` | bool | M5 | |

### 6.2 `*_tracks.csv` 欄位

```
frame, t_ms, track_id, group, class_id, confirmed, matched,
kf_x, kf_y, kf_w, kf_h, det_x, det_y, det_w, det_h, det_score,
ell, lambda, sigma_lambda, ttc_scale, scale_status, ttc_ready,
z_m, zdot_mps, lambda_dist, lateral_m,
in_path, is_cipv, warn_level
```

目前 `m4_ttc_256.py` 寫到 `ttc_ready` 為止，沒有 `group`（可由 `class_id` 查表得到）。

### 6.3 參數集中管理

所有參數集中在各板上程式（例如 [m2_tracker_256.py](../code/M2%20Tracking/m2_tracker_256.py)）最上方的常數區，或之後拆出的 `fcw_config.py`。每個參數都要註明單位和狀態（暫定／已校正），並在本文件第 5 節更新數值與資料來源。

---

## 7. 實作路線圖

每一項完成後打勾，並在後面註明 commit 或結果檔案。

### M0 基礎量測（前置作業）

- [ ] 在 N6 上執行 `m2_tracker_256.py`，記錄 `StageMs` 和總 FPS。完成定義：有一段 ≥ 1 分鐘的實測數據，寫進第 3.6 節。（`clips.csv` 有每段的幀數和 FPS，`m2_tracker_replay.py` 會印出各階段耗時；M1 的 256 版實測約 7–8 fps，其中錄影約 70 ms、模型約 30 ms）
- [ ] 靜態 pitch：車輛停在平坦路面且靜止時，連續讀取 `imu.pitch()`，確認穩定值與角度方向。完成定義：`pitch_ref` 寫進第 3.1 節。
- [ ] 相機高度：量測地面到鏡頭中心的垂直高度，確認先前約 78 cm 的估計（擬合推估為 0.8–1.05 m）。完成定義：實測值寫進第 3.1 節。
- [ ] 地面標定點：從相機正下方往前量出 2、3、5、8、10、15、20 m，在固定拍攝設定下記錄每個標記在原始畫面中的 y 座標。完成定義：用 [code/M4](../code/M4%20TTC/) 的擬合程式更新距離模型，可信範圍延伸到 20 m。
- [ ] 確認 N6 的 `imu` 模組能不能讀到角速度，記下 API 名稱與單位。完成定義：寫進第 5.4 節。（韌體原始碼有 `imu.angular_rate_mdps()`，已寫進 5.4 節；還要在板上確認，每個錄影程式啟動時都會印出 `IMU gyro: True/False`）
- [ ] 每幀紀錄與回放。完成定義：桌機回放結果和板上一致。（程式已完成：M0–M2 的板上程式和 M7 的對應回放；待用 `m2_tracker_*.py` 在板上錄一段，`m2_tracker_replay.py` 回報 PASS）
- [ ] 錄資料集 A（靜態）。完成定義：算出 `σ_ℓ` 與 `σ_y`，更新 5.5 節的 R。

### M1 最小可行 FCW（P0）

- [x] M4 尺度法 `ScaleTTCFilter`，在桌機完成並加上單元測試。（2026-11-21：直接做 `λ̇ = λ²` 的 EKF，見 5.5.1 節；[m4_ttc_256.py](../code/M4%20TTC/m4_ttc_256.py)、`test_scale_ttc.py` 12 個測試、`m4_ttc_replay.py`。待板上實測）
- [ ] M2 類別群組與類別投票。
- [ ] M5 CIPV 選擇（先用影像走廊版）。
- [ ] M6 警示邏輯（觸發、解除、保持、只有預測時不升級）。
- [ ] 回放影片疊圖：CIPV 標示、TTC、警示等級。
- [ ] 錄資料集 B，產出第一份評估報告（TTC 誤差、警示時機）。

### M2 強化（P1）

- [ ] M2 ByteTrack 兩段配對。
- [ ] M3 pitch 補償 → M4 距離法 → 和尺度法融合。
- [ ] M5 改用世界座標走廊。
- [ ] 移植到 N6：量測加入 FCW 後的 FPS，接上 LED／蜂鳴器輸出。
- [ ] 用資料集 C 量測誤報率，調整門檻。

### M3 進階（P2）

- [ ] M3 yaw 補償，走廊隨轉彎偏移。
- [x] 尺度法改用 `λ̇ = λ²` 的 EKF。（已在 M1 階段直接實作）
- [ ] 車道線偵測取代固定走廊。
- [ ] 資料集 D 回歸測試。
- [ ] 只有在 CIPV 的 ID 中斷仍然主要來自擁擠機車群時，才重新考慮 ReID。

---

## 8. 風險與已知限制

| 風險 | 影響 | 對策 |
|---|---|---|
| 遠處目標太小（30 m 機車只有 13 px） | 尺度法雜訊大，收斂慢 | 第一版限定 ≤ 30 km/h；考慮提高模型輸入解析度 |
| 煞車時加速度計的 pitch 偏掉 | 距離法在最需要的時候失準 | 尺度法為主（D2）；能讀角速度就用互補濾波 |
| 路面不平、上下坡 | 平面路面假設不成立 | 距離只用來排序與判斷走廊，不單獨觸發警示 |
| 框沒有貼合車身（含陰影、側面） | 框寬不是真實車寬的固定比例；前車轉向時寬度會變 | 尺度法看的是比例變化，固定偏差影響不大；轉向時用長寬比變化標記為不可信 |
| YOLO 類別跳動 | track 中斷 | 類別群組（D3） |
| 夜間、雨天、逆光 | 漏偵測、框抖動 | 不在第一版範圍 |
| 沒有自車速度 | 無法算 THW，也無法分辨前車靜止或在移動 | 第一版只用 TTC；之後可考慮 GPS |
| N6 算力未實測 | FPS 可能低於 10 | M0 先量測；FCW 模組的計算量要很小（每個 track 只是 2×2 的 KF） |
| 距離標定只到約 13 m | 距離法的可用範圍小 | 第 7 節 M0 的地面標定，延伸到 20 m |

---

## 9. 參考資料

**多目標追蹤**
- A. Bewley et al., "Simple Online and Realtime Tracking" (SORT), ICIP 2016. arXiv:1602.00763
- N. Wojke, A. Bewley, D. Paulus, "Simple Online and Realtime Tracking with a Deep Association Metric" (DeepSORT), ICIP 2017. arXiv:1703.07402
- Y. Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022. arXiv:2110.06864
- J. Cao et al., "Observation-Centric SORT" (OC-SORT), CVPR 2023. arXiv:2203.14360
- N. Aharon, R. Orfaig, B. Bobrovsky, "BoT-SORT: Robust Associations Multi-Pedestrian Tracking", 2022. arXiv:2206.14651

**單眼 FCW 與標準**
- E. Dagan, O. Mano, G. P. Stein, A. Shashua, "Forward Collision Warning with a Single Camera", IEEE Intelligent Vehicles Symposium, 2004.
- NHTSA, "Forward Collision Warning System Confirmation Test" (NCAP test procedure).
- ISO 15623, Intelligent transport systems — Forward vehicle collision warning systems — Performance requirements and test procedures.

**專案內部**
- [code/README.md](../code/README.md)：M0–M7 各模組的程式與說明
- [code/M2 Tracking/m2_tracker_256.py](../code/M2%20Tracking/m2_tracker_256.py)：目前的偵測與 tracker 實作與參數
- [code/M4/fit_road_0002_distance.py](../code/M4%20TTC/fit_road_0002_distance.py)：距離標定擬合
- 先前的分析筆記與結果（`analysis/`，包括 tracker 筆記、state estimator README、標定輸出）已從工作目錄移除，可從 commit `801fa9e` 取回
