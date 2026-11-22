# M3 自車運動

**責任：** 從 IMU 算出相機 pitch、roll、yaw 的變化，提供每幀的地平線位置給 M4 的距離法，並提供畫面位移給 M2 的預測。設計文件：[5.4 節](../../docs/FCW_TTC_design.md#54-m3-自車運動)。

| 檔案 | 在哪裡執行 | 說明 |
|---|---|---|
| [rotate_video_about_center.py](rotate_video_about_center.py) | 桌機 | 用固定角度對錄影做 roll 校正（以影像中心旋轉，不縮放），並輸出 metadata JSON |

## 現況與待做

目前只有離線、固定角度的 roll 校正，IMU 補償還沒開始。

- [ ] 靜態量測：停車時讀取 `imu.pitch()`，取得 `pitch_ref` 和地平線基準。
- [ ] 動態 pitch → 每幀的地平線位置（先用固定目標確認方向）。
- [ ] 能讀到角速度的話，用互補濾波降低加減速對 pitch 的影響。
- [ ] 用 yaw 算水平位移給 M2，並在轉彎時標記 `turning`。
- [ ] 車身晃動旗標給 M4、M6：開關門、上下車時 gyro 尖峰 60–95 dps，框跳 15–20 px（1121 停車場測試）。

1121 停車場測試的板子方向：x 軸垂直（acc_x ≈ 1 g），所以 gyro_x 是 yaw、gyro_y 是 pitch。acc_z 在加速時為負、煞車時為正。怠速震動在 pitch 方向約 3–6 dps，對框沒有可量測的影響。詳見 [M4 README](../M4%20TTC/README.md#1121-停車場測試板上2026-11-21)。
