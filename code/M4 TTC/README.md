# M4 TTC 估計

**責任：** 對每個已確認的 track 估計 TTC 和它的不確定度。尺度法是主要方法，接地點距離法是輔助。設計文件：[5.5 節](../../docs/FCW_TTC_design.md#55-m4-ttc-估計)。

| 檔案 | 在哪裡執行 | 說明 |
|---|---|---|
| [fit_road_0002_distance.py](fit_road_0002_distance.py) | 桌機 | 用 road_0002 實地量測的兩條線擬合 `y → 距離`，並推估焦距與相機高度，輸出到 `analysis/camera_calibration/` |
| [fit_1108_road_0009_distance.py](fit_1108_road_0009_distance.py) | 桌機 | 用 1108 road_0009 的車道虛線端點擬合暫定的 `y → 距離` |
| [render_tracker_distance_clip.py](render_tracker_distance_clip.py) | 桌機 | tracker 回放影片，標上接地點換算的距離 |
| [render_tracker_zones_speed.py](render_tracker_zones_speed.py) | 桌機 | tracker 回放加上路面區域、距離和相對速度。`CausalGroundMotion` 是目前的相對速度估計器（中位數 + EMA + 3 秒線性擬合，延遲 1–2 秒，只能用於顯示） |

**跨資料夾 import：** `render_tracker_distance_clip.py` 會從 [M7](../M7/) 載入 `render_n6_tracker_videos`；`render_tracker_zones_speed.py` 會從 [M5](../M5/) 載入 `render_road_zones`。

## 輸入資料

兩支 render 程式的預設輸入 JSON 已經不在工作目錄裡：

| 檔案 | 從哪個 commit 取回 |
|---|---|
| `analysis/state_estimator/road_0005_1107_roll_corrected.json` | `761b11c` |
| `analysis/state_estimator/road_0005_1107_y_distance_rough.json` | `761b11c` |
| `analysis/state_estimator/road_00{10,11,15,16}_1107_tracker_distance.json` | `761b11c` |
| `analysis/state_estimator/1108_review/road_0009_zone/*.json`（`--review-config` 用） | `801fa9e` |

需要時用 `git restore` 只放回工作目錄（不會加入 commit）：

```bash
git restore --source=761b11c -- analysis/state_estimator/road_0005_1107_roll_corrected.json analysis/state_estimator/road_0005_1107_y_distance_rough.json
```

## 現況與待做

距離換算已經有了，尺度法還沒做。

- [ ] 尺度法 `ScaleTTCFilter`：KF `[ln w, λ]`，`λ = 1/TTC`，先做線性版並寫單元測試。
- [ ] 距離法 KF `[Z, Ż]`，使用 M3 校正後的地平線。
- [ ] 兩種方法融合，並在結果不一致時標記。
- [ ] 完成 2–20 m 的地面標定，延伸距離法的可信範圍。
