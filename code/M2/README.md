# M2 Tracker

**責任：** 跨幀配對偵測框、維持穩定的 track ID、管理 track 的生命週期（確認、預測、刪除）。設計文件：[5.3 節](../../docs/FCW_TTC_design.md#53-m2-tracker)。

| 檔案 | 在哪裡執行 | 說明 |
|---|---|---|
| [test_kalman_tracking.py](test_kalman_tracking.py) | 桌機 | 13 個單元測試，直接載入部署腳本裡的 `TrackManager` |

**Tracker 本體**在 [deploy/openmv_n6/my_model_02_n6.py](../../deploy/openmv_n6/my_model_02_n6.py)：`BoxKalmanFilter`、`hungarian_assignment`、`TrackManager`。板上和桌機用的是同一份檔案。

執行測試：

```bash
python -B -m unittest discover -s code/M2 -p test_kalman_tracking.py -v
```

## 現況與待做

目前是 SORT（7 維 KF + Hungarian）加上類別 gating。待做：

- [ ] 改用類別群組配對（car/bus/truck 視為同一群），並以投票決定顯示的類別。
- [ ] ByteTrack 式兩段配對（高分框先配，剩下的 track 再配低分框）。
- [ ] 在預測步驟加入 M3 的自車運動補償。
- [ ] CIPV 可以維持較長的預測時間（1.0 s）。
