# M7 回放與評估

**責任：** 在桌機重現板上的行為，產生比較影片、CSV 和評估指標。設計文件：[5.8 節](../../docs/FCW_TTC_design.md#58-m7-評估與工具)。

| 檔案 | 在哪裡執行 | 說明 |
|---|---|---|
| [compare_kf_video.py](compare_kf_video.py) | 桌機 | 左邊是 raw YOLO，右邊是 Kalman tracker 的並排影片，另外輸出 CSV、軌跡圖和 JSON 摘要 |
| [compare_assignment_video.py](compare_assignment_video.py) | 桌機 | 同一份偵測結果分別用 greedy 和 Hungarian 配對，產生並排影片。會載入同資料夾的 `compare_kf_video` |
| [render_n6_tracker_videos.py](render_n6_tracker_videos.py) | 桌機 | 用目前的 tracker 回放完整的 N6 MJPEG 錄影。M4 的程式也會載入它 |
| [replay_n6_mjpeg.py](replay_n6_mjpeg.py) | 桌機 | 回放 N6 MJPEG 錄影中的一段幀區間（本機 `.pt` 偵測 + 部署腳本的 `TrackManager`），供 `render_n6_tracker_videos.py` 使用。原本放在 `analysis/1106_tracker_test/n6_replay/` |

以上回放都用本機的 `.pt` 模型做偵測，只是近似板上的 `.bin` 推論和 Soft-NMS，不能完全代表板上結果。

## 現況與待做

- [ ] N6 紀錄回放：讀取 M0 的 `*_detections.csv`，跑 tracker、M4、M5、M6，結果要和板上一致。
- [ ] 疊圖影片：標示 CIPV、TTC 和警示等級。
- [ ] FCW 指標：CIPV ID 中斷次數、確認延遲、TTC 誤差、CIPV 正確率、警示時機、誤報率。
