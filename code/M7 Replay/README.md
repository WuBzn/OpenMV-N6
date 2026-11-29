# M7 回放與評估

**責任：** 在桌機重現板上的結果，產生影片和評估指標。設計文件：[5.8 節](../../docs/FCW_TTC_design.md#58-m7-評估與工具)。

每個板上程式都有一個對應的回放程式。回放程式在桌機執行，讀取從 microSD 複製來的 trip 資料夾，影片輸出到 `<trip>/render/`：

| 板上程式 | 回放程式 | 印出 | 影片 |
|---|---|---|---|
| [m0_recorder.py](../M0%20Recording/m0_recorder.py) | [m0_recorder_replay.py](m0_recorder_replay.py) | 每段的幀數、FPS、各階段耗時、IMU | `road_NNNN.mp4`：FPS、幀號、pitch/roll |
| [m1_recorder_192/256.py](../M1%20Detection/) | [m1_recorder_replay.py](m1_recorder_replay.py) | 再加上偵測框數、`model_max_score`；模型跑了 300 幀以上卻沒有任何框時 `FAIL` | `road_NNNN_boxes.mp4`：板上記錄的框 |
| [m2_tracker_192/256.py](../M2%20Tracking/) | [m2_tracker_replay.py](m2_tracker_replay.py) | 用同一份 `m2_tracker_*.py` 在桌機重跑 tracker，逐幀比對 `*_tracks.csv`，回報 `PASS` / `FAIL` | `road_NNNN_tracks.mp4`：confirmed 的 track |
| [m4_ttc_256.py](../M4%20TTC/m4_ttc_256.py) | [m4_ttc_replay.py](m4_ttc_replay.py) | 用同一份 `m4_ttc_256.py` 重跑 tracker 和 TTC，逐幀比對 track 和 TTC 欄位（含 `scale_status`、`ttc_ready`），回報 `PASS` / `FAIL`；每段印出暖機結束、`λ − σ_λ > 1/3`（TTC < 3 s）的幀數和 track | `road_NNNN_ttc.mp4`：confirmed 的 track，暖機結束而且 TTC < 10 s 時標上秒數 |
| [m5_cipv_256.py](../M5%20CIPV/m5_cipv_256.py) | [m5_cipv_replay.py](m5_cipv_replay.py) | 用同一份 `m5_cipv_256.py` 重跑 tracker、TTC、CIPV 和 `EgoMotion`（IMU 讀值來自 `*_imu.csv`），再比對 `in_path`、`is_cipv`、`gap_m`、`range_m`，以及每幀的 `horizon_v`、`path_u`、`yaw_left_dps`、`cipv_id`、`cipv_state`；每段印出有 CIPV 的幀數、切換、接手次數，以及 `λ − σ_λ > 1/3` 在所有 track 上和只在 CIPV 上的幀數；有標記時印出 CIPV 正確率 | `road_NNNN_cipv.mp4`：淺綠色半透明的路徑（越遠越透明，寬度是 `path_limit`，轉彎時以假設 30 km/h 畫成彎曲），CIPV 白色，其他在路徑上的 track 用類別顏色，其餘灰色 |
| [m6_warning_256.py](../M6%20Warning/m6_warning_256.py) | [m6_warning_replay.py](m6_warning_replay.py) | 用同一份 `m6_warning_256.py` 重跑，再比對 `warn_level`、`lambda_c`；列出每次升級（CIPV、濾波器 TTC、保守 TTC、參考 TTC、距離、接近速度）；`--sweep` 同時跑 18 組 k、等級 1 的 TTC 門檻（等級 2 少 1 s）、持續時間，印出各組警示（等級 1 以上）的次數和參考 TTC | `road_NNNN_warning.mp4`：同 M5，CIPV 依等級白、黃、紅，等級 2 時畫面加紅框 |

```bash
python "code/M7 Replay/m4_ttc_replay.py" path/to/m4_ttc_256_trip_01
```

- 共同參數：`--clips 1 2` 只處理某幾段，`--no-video` 只印摘要。
- 後一個建立在前一個之上：`m1_recorder_replay.py` 載入 `m0_recorder_replay.py`，`m2_tracker_replay.py` 再載入兩者，`m4_ttc_replay.py` 再載入 `m2_tracker_replay.py`，`m5_cipv_replay.py` 再載入 `m4_ttc_replay.py`，`m6_warning_replay.py` 再載入 `m5_cipv_replay.py`。
- 前一階段的回放程式也能讀後一階段的紀錄，例如用 `m1_recorder_replay.py` 畫 M2 紀錄裡的偵測框。
- `m2_tracker_replay.py` 也能讀 M1 的紀錄：拿板上的偵測框在桌機跑 tracker（沒有板上的 track 可以比對，所以只畫影片）。這可以用來在上路前，先用舊紀錄調 tracker。
- `m4_ttc_replay.py` 也能讀 M1、M2 的紀錄。M2 紀錄的 tracker 部分照樣逐幀比對（M4 用的是同一份 tracker），TTC 只在桌機算，寫成和板上同格式的 `render/road_NNNN_ttc_tracks.csv`。
- `m5_cipv_replay.py`、`m6_warning_replay.py` 也能讀 M1、M2、M4（以及有跑模型的 M0）的紀錄，tracker 部分照樣比對。M4 紀錄的 TTC 不比對，因為 M5 的接手會把濾波器交給新 track。`m5_cipv_replay.py` 會把桌機算的結果寫成 `render/road_NNNN_cipv_tracks.csv`。
- **CIPV 標記**（選用）：`<trip>/cipv_labels.csv`，欄位 `clip,first_frame,last_frame,cipv_ids,note`。`cipv_ids` 是回放中這段時間正確的 CIPV track id，ID 斷掉時可以有好幾個，用空白分隔；留空代表這段時間不該有 CIPV。幀號看回放影片左上角的 `frame`。有這個檔案時，`m5_cipv_replay.py` 會印出標記範圍內 CIPV 正確的幀數比例。
- **參考 TTC**（`m6_warning_replay.py`）：在升級的那一刻，對 CIPV 前後 ±0.35 s 的偵測寬度做 ln w 擬合，斜率取倒數。這和 2026-11-22 檢視用的方法相同，本身約有 ±0.25 s 的雜訊。
- tracker 換段時不重設，所以 `--clips` 只影響要輸出哪幾段影片，tracker 還是從第一段依序跑。
- MJPEG 直接讀 AVI chunk，斷電沒關好的檔案也能畫到最後一個完整的幀。
- 影片比相機畫面小時（M4 錄 320×200），會先放大回 `meta.json` 的 `frame_width`×`frame_height` 再疊圖，所以框的座標不用換算，輸出影片也是相機的尺寸。
- 需要的套件：`opencv-python`、`imageio-ffmpeg`、`numpy`。

## 待做

- [x] 在板上錄一段 M2，`m2_tracker_replay.py` 要回報 PASS（2026-11-21，`1121_m2_tracker_192`，3653 幀）。
- [x] M4 回放：`m4_ttc_replay.py`（2026-11-21；1121 兩趟 M2 紀錄的 tracker 部分 PASS，模擬的 M4 紀錄 PASS）。
- [x] 在板上錄一段 M4，`m4_ttc_replay.py` 要回報 PASS（tracks 和 TTC）。（2026-11-21，`1121_m4_ttc_256`，室內 303 幀）
- [x] M5、M6 的回放程式（2026-11-27）：用板上程式的 `ClipLog` 模擬寫出的紀錄（停車場 car_approach、1121、1119），全部欄位 PASS。還沒有真的板上紀錄。
- [ ] `m4_ttc_replay.py` 的 TTC 容許值改成相對誤差。1121 停車場的 4 組紀錄回報 FAIL，不一致的 TTC 都在 |λ| > 20 的濾波器上，是 float32 的誤差（見 [M4「λ 爆掉」](../M4%20TTC/README.md#λ-爆掉)）。M4 修正後 λ 不會超過約 5，新紀錄應該不會再遇到；舊紀錄還是會。
- 1121 的 M4 紀錄是修正 λ 爆掉之前錄的。用現在的 `m4_ttc_256.py` 回放會印 `WARNING: the board's ttc settings differ`，並在新規則丟掉濾波器的幾幀回報 FAIL，這是預期的。
- [ ] tracker 的 gate 剛好等於門檻時，板上和桌機的判斷不同。`motorbike_approach` 第 3 段 f163：框座標以 2.5 px 為單位，20 / 25 = 0.8，之後 ID 全部錯開。要在 M2 的比較加 epsilon。
- [ ] 紀錄的 MJPEG 不能改名，例如 `road_0003(20kmh).mjpeg` 讀不到；速度等說明另外記。
- [ ] FCW 指標：CIPV ID 中斷次數、確認延遲、TTC 誤差、誤報率。CIPV 正確率（要有標記）和警示時機（參考 TTC）已在 M5、M6 回放中。
