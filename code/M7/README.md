# M7 回放與評估

**責任：** 在桌機重現板上的行為，產生比較影片、CSV 和評估指標。設計文件：[5.8 節](../../docs/FCW_TTC_design.md#58-m7-評估與工具)。

| 檔案 | 在哪裡執行 | 說明 |
|---|---|---|
| [check_log_replay.py](check_log_replay.py) | 桌機 | 讀取 [M0 錄影程式](../M0%20Recording/README.md)的 `fcw_trip_NNN/`：印出每段的幀數、FPS、各階段耗時、偵測框數和 `model_max_score`；有 track 紀錄時，用桌機的 `TrackManager` 逐幀回放，比對板上的 track（M0 驗收）。`m0_recorder_192.py` 的紀錄沒有 track，只印摘要。模型跑了 300 幀以上卻沒有任何偵測框時，判定為 `FAIL`，因為空的紀錄回放起來一定會一致 |
| [render_trip_video.py](render_trip_video.py) | 桌機 | 把 `fcw_trip_NNN/` 裡板上記錄的偵測框畫回每段 MJPEG，輸出 `render/road_NNNN_boxes.mp4`（H.264）。上方一行顯示這一幀板上的 FPS（由和前一幀的 `t_ms` 差算出）、幀號／總幀數、`model_max_score` 和框數。直接讀 AVI 的 chunk，斷電沒關好的 MJPEG 也能畫到最後一個完整的幀。`--min-score` 只畫分數夠高的框，`--clips` 選段 |
| [test_m0_recorder_192.py](test_m0_recorder_192.py) | 桌機 | 單元測試：192 版錄影程式的解碼（像素／正規化座標、兩種輸出排列、NaN）、紀錄欄位和 `m0_recorder.py` 相同、`check_log_replay.py` 的摘要和沒有偵測框時的 `FAIL`、MJPEG chunk 讀取（含斷電截斷）、框畫在正確的幀上 |
| [test_m0_recorder_256.py](test_m0_recorder_256.py) | 桌機 | 單元測試：256 版錄影程式解碼 `[1, 10, 840]`、紀錄欄位和 `m0_recorder.py` 相同，以及模型備案的每種情況（ROMFS 正常、NaN、不存在、載入錯誤，兩個都 NaN 時仍保留模型繼續錄影） |
| [test_raw_head.py](test_raw_head.py) | 桌機 | 單元測試：`decode_raw_head` 和另外寫的 NumPy 版 YOLOv8 尾段（anchor、DFL、dist2bbox）結果一致；`YoloV8RawHead` 交給 NMS 的框和 `YoloV8PixelBoxes` 相同 |
| [test_m0_recorder.py](test_m0_recorder.py) | 桌機 | 單元測試：用 M0 錄影程式同一份紀錄格式寫出模擬資料，回放必須完全一致；也測試 `clips.csv`、只錄影模式、斷電截斷、參數不符警告、分數平手的順序、沒有 `model_max_score` 欄位的舊紀錄、整趟沒有偵測框時要判定 `FAIL` |
| [convert_videos_to_mp4.py](convert_videos_to_mp4.py) | 桌機 | 把 `videos/` 底下的原始錄影（MJPEG、行車記錄器 TS）轉成瀏覽器可以播放的 MP4 |
| [compare_kf_video.py](compare_kf_video.py) | 桌機 | 左邊是 raw YOLO，右邊是 Kalman tracker 的並排影片，另外輸出 CSV、軌跡圖和 JSON 摘要 |
| [compare_assignment_video.py](compare_assignment_video.py) | 桌機 | 同一份偵測結果分別用 greedy 和 Hungarian 配對，產生並排影片。會載入同資料夾的 `compare_kf_video` |
| [render_n6_tracker_videos.py](render_n6_tracker_videos.py) | 桌機 | 用目前的 tracker 回放完整的 N6 MJPEG 錄影。M4 的程式也會載入它 |
| [replay_n6_mjpeg.py](replay_n6_mjpeg.py) | 桌機 | 回放 N6 MJPEG 錄影中的一段幀區間（本機 `.pt` 偵測 + 部署腳本的 `TrackManager`），供 `render_n6_tracker_videos.py` 使用。原本放在 `analysis/1106_tracker_test/n6_replay/` |

`check_log_replay.py` 用的是板上記錄下來的偵測框，所以結果應該和板上一致。其他回放程式都用本機的 `.pt` 模型做偵測，只是近似板上的 `.bin` 推論和 Soft-NMS，不能完全代表板上結果。

執行測試：

```bash
python -B -m unittest discover -s code/M7 -p "test_*.py" -v
```

## 現況與待做

- [ ] N6 紀錄回放：讀取 M0 的 `*_detections.csv`，跑 tracker、M4、M5、M6，結果要和板上一致。（tracker 部分已由 `check_log_replay.py` 完成，M4–M6 完成後再加入）
- [ ] 疊圖影片：標示 CIPV、TTC 和警示等級。
- [ ] FCW 指標：CIPV ID 中斷次數、確認延遲、TTC 誤差、CIPV 正確率、警示時機、誤報率。
