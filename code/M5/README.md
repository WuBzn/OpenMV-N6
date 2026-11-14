# M5 CIPV 選擇

**責任：** 判斷哪些 track 在自車路徑上，並選出最近的那一個（CIPV，closest in-path vehicle），加上遲滯避免頻繁切換。設計文件：[5.6 節](../../docs/FCW_TTC_design.md#56-m5-cipv-選擇)。

| 檔案 | 在哪裡執行 | 說明 |
|---|---|---|
| [render_road_zones.py](render_road_zones.py) | 桌機 | 在 1107 路測影片上畫透視走廊與距離帶（紅色：自車道中間 1/3；黃色：自車道其餘部分；綠色：車道外）。其他程式也會載入它的共用函式與常數 |
| [render_1108_road_0009_zone.py](render_1108_road_0009_zone.py) | 桌機 | 為 1108 road_0009 畫對稱的走廊和暫定的距離帶 |

## 輸入資料

兩支程式的預設輸入已經不在工作目錄裡：

- `render_road_zones.py` 需要 `analysis/state_estimator/` 底下的 `road_0005_1107_*.json` 和 `road_00XX_1107_tracker_distance.json`，可以從 commit `761b11c` 取回。
- `render_1108_road_0009_zone.py` 需要 `analysis/state_estimator/1108_review/road_0009_zone/road_0009_config.json`，以及它引用的距離檔，可以從 commit `801fa9e` 取回。

取回方式見 [M4 README](../M4/README.md#輸入資料)。

## 現況與待做

目前的走廊是針對每段影片手動畫的，只用於顯示，還沒有選擇 CIPV 的邏輯。

- [ ] 影像走廊版的 CIPV 選擇：框底中點落在走廊內、最近、已確認。
- [ ] 遲滯：新候選連續 3 幀排第一才切換；有車切入（近 30% 以上）時立即切換。
- [ ] 世界座標走廊：用接地點算出橫向距離 X，`|X| ≤ 半車寬 + 餘裕`。
