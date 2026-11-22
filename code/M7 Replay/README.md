# M7 回放與評估

**責任：** 在桌機重現板上的結果，產生影片和評估指標。設計文件：[5.8 節](../../docs/FCW_TTC_design.md#58-m7-評估與工具)。

每個板上程式都有一個對應的回放程式。回放程式在桌機執行，讀取從 microSD 複製來的 trip 資料夾，影片輸出到 `<trip>/render/`：

| 板上程式 | 回放程式 | 印出 | 影片 |
|---|---|---|---|
| [m0_recorder.py](../M0%20Recording/m0_recorder.py) | [m0_recorder_replay.py](m0_recorder_replay.py) | 每段的幀數、FPS、各階段耗時、IMU | `road_NNNN.mp4`：FPS、幀號、pitch/roll |
| [m1_recorder_192/256.py](../M1%20Detection/) | [m1_recorder_replay.py](m1_recorder_replay.py) | 再加上偵測框數、`model_max_score`；模型跑了 300 幀以上卻沒有任何框時 `FAIL` | `road_NNNN_boxes.mp4`：板上記錄的框 |
| [m2_tracker_192/256.py](../M2%20Tracking/) | [m2_tracker_replay.py](m2_tracker_replay.py) | 用同一份 `m2_tracker_*.py` 在桌機重跑 tracker，逐幀比對 `*_tracks.csv`，回報 `PASS` / `FAIL` | `road_NNNN_tracks.mp4`：confirmed 的 track |
| [m4_ttc_256.py](../M4%20TTC/m4_ttc_256.py) | [m4_ttc_replay.py](m4_ttc_replay.py) | 用同一份 `m4_ttc_256.py` 重跑 tracker 和 TTC，逐幀比對 track 和 TTC 欄位（含 `scale_status`、`ttc_ready`），回報 `PASS` / `FAIL`；每段印出暖機結束、`λ − σ_λ > 1/3`（TTC < 3 s）的幀數和 track | `road_NNNN_ttc.mp4`：confirmed 的 track，暖機結束而且 TTC < 10 s 時標上秒數 |

```bash
python "code/M7 Replay/m4_ttc_replay.py" path/to/m4_ttc_256_trip_01
```

- 共同參數：`--clips 1 2` 只處理某幾段，`--no-video` 只印摘要。
- 後一個建立在前一個之上：`m1_recorder_replay.py` 載入 `m0_recorder_replay.py`，`m2_tracker_replay.py` 再載入兩者，`m4_ttc_replay.py` 再載入 `m2_tracker_replay.py`。
- 前一階段的回放程式也能讀後一階段的紀錄，例如用 `m1_recorder_replay.py` 畫 M2 紀錄裡的偵測框。
- `m2_tracker_replay.py` 也能讀 M1 的紀錄：拿板上的偵測框在桌機跑 tracker（沒有板上的 track 可以比對，所以只畫影片）。這可以用來在上路前，先用舊紀錄調 tracker。
- `m4_ttc_replay.py` 也能讀 M1、M2 的紀錄。M2 紀錄的 tracker 部分照樣逐幀比對（M4 用的是同一份 tracker），TTC 只在桌機算，寫成和板上同格式的 `render/road_NNNN_ttc_tracks.csv`。
- tracker 換段時不重設，所以 `--clips` 只影響要輸出哪幾段影片，tracker 還是從第一段依序跑。
- MJPEG 直接讀 AVI chunk，斷電沒關好的檔案也能畫到最後一個完整的幀。
- 影片比相機畫面小時（M4 錄 320×200），會先放大回 `meta.json` 的 `frame_width`×`frame_height` 再疊圖，所以框的座標不用換算，輸出影片也是相機的尺寸。
- 需要的套件：`opencv-python`、`imageio-ffmpeg`、`numpy`。

## 待做

- [x] 在板上錄一段 M2，`m2_tracker_replay.py` 要回報 PASS（2026-11-21，`1121_m2_tracker_192`，3653 幀）。
- [x] M4 回放：`m4_ttc_replay.py`（2026-11-21；1121 兩趟 M2 紀錄的 tracker 部分 PASS，模擬的 M4 紀錄 PASS）。
- [x] 在板上錄一段 M4，`m4_ttc_replay.py` 要回報 PASS（tracks 和 TTC）。（2026-11-21，`1121_m4_ttc_256`，室內 303 幀）
- [ ] M5、M6 完成後，各自加上對應的回放程式（CIPV、警示等級的疊圖）。
- [ ] `m4_ttc_replay.py` 的 TTC 容許值改成相對誤差。1121 停車場的 4 組紀錄回報 FAIL，不一致的 TTC 都在 |λ| > 20 的濾波器上，是 float32 的誤差（見 [M4「λ 爆掉」](../M4%20TTC/README.md#λ-爆掉)）。M4 修正後 λ 不會超過約 5，新紀錄應該不會再遇到；舊紀錄還是會。
- 1121 的 M4 紀錄是修正 λ 爆掉之前錄的。用現在的 `m4_ttc_256.py` 回放會印 `WARNING: the board's ttc settings differ`，並在新規則丟掉濾波器的幾幀回報 FAIL，這是預期的。
- [ ] tracker 的 gate 剛好等於門檻時，板上和桌機的判斷不同。`motorbike_approach` 第 3 段 f163：框座標以 2.5 px 為單位，20 / 25 = 0.8，之後 ID 全部錯開。要在 M2 的比較加 epsilon。
- [ ] 紀錄的 MJPEG 不能改名，例如 `road_0003(20kmh).mjpeg` 讀不到；速度等說明另外記。
- [ ] FCW 指標：CIPV ID 中斷次數、確認延遲、TTC 誤差、CIPV 正確率、警示時機、誤報率。
