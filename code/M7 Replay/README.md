# M7 回放與評估

**責任：** 在桌機重現板上的結果，產生影片和評估指標。設計文件：[5.8 節](../../docs/FCW_TTC_design.md#58-m7-評估與工具)。

每個板上程式都有一個對應的回放程式。回放程式在桌機執行，讀取從 microSD 複製來的 trip 資料夾，影片輸出到 `<trip>/render/`：

| 板上程式 | 回放程式 | 印出 | 影片 |
|---|---|---|---|
| [m0_recorder.py](../M0%20Recording/m0_recorder.py) | [m0_recorder_replay.py](m0_recorder_replay.py) | 每段的幀數、FPS、各階段耗時、IMU | `road_NNNN.mp4`：FPS、幀號、pitch/roll |
| [m1_recorder_192/256.py](../M1%20Detection/) | [m1_recorder_replay.py](m1_recorder_replay.py) | 再加上偵測框數、`model_max_score`；模型跑了 300 幀以上卻沒有任何框時 `FAIL` | `road_NNNN_boxes.mp4`：板上記錄的框 |
| [m2_tracker_192/256.py](../M2%20Tracking/) | [m2_tracker_replay.py](m2_tracker_replay.py) | 用同一份 `m2_tracker_*.py` 在桌機重跑 tracker，逐幀比對 `*_tracks.csv`，回報 `PASS` / `FAIL` | `road_NNNN_tracks.mp4`：confirmed 的 track |

```bash
python "code/M7 Replay/m2_tracker_replay.py" path/to/m2_tracker_256_trip_01
```

- 共同參數：`--clips 1 2` 只處理某幾段，`--no-video` 只印摘要。
- 後一個建立在前一個之上：`m1_recorder_replay.py` 載入 `m0_recorder_replay.py`，`m2_tracker_replay.py` 再載入兩者。
- 前一階段的回放程式也能讀後一階段的紀錄，例如用 `m1_recorder_replay.py` 畫 M2 紀錄裡的偵測框。
- `m2_tracker_replay.py` 也能讀 M1 的紀錄：拿板上的偵測框在桌機跑 tracker（沒有板上的 track 可以比對，所以只畫影片）。這可以用來在上路前，先用舊紀錄調 tracker。
- tracker 換段時不重設，所以 `--clips` 只影響要輸出哪幾段影片，tracker 還是從第一段依序跑。
- MJPEG 直接讀 AVI chunk，斷電沒關好的檔案也能畫到最後一個完整的幀。
- 需要的套件：`opencv-python`、`imageio-ffmpeg`、`numpy`。

## 待做

- [x] 在板上錄一段 M2，`m2_tracker_replay.py` 要回報 PASS（2026-11-21，`1121_m2_tracker_192`，3653 幀）。
- [ ] M4–M6 完成後，各自加上對應的回放程式（TTC、CIPV、警示等級的疊圖）。
- [ ] FCW 指標：CIPV ID 中斷次數、確認延遲、TTC 誤差、CIPV 正確率、警示時機、誤報率。
