# M1 偵測

**責任：** YOLOv8 六類偵測（bicycle、bus、car、motorcycle、person、truck）加上 Soft-NMS，輸出每個框的 `(class, score, box)`。設計文件：[5.2 節](../../docs/FCW_TTC_design.md#52-m1-偵測沿用)。

## 程式位置

這個資料夾沒有程式。偵測的實作在部署腳本裡，跟模型檔放在一起：

| 檔案 | 內容 |
|---|---|
| [deploy/openmv_n6/yolo_tracker.py](../../deploy/openmv_n6/yolo_tracker.py) | `YoloV8PixelBoxes`（解碼 + Soft-NMS）、`main()` 的擷取與推論迴圈 |
| [deploy/openmv_n6/yolo_model_256x160.bin](../../deploy/openmv_n6/yolo_model_256x160.bin) | N6 NPU 模型，輸入寬 256、高 160（int8），640×400 的畫面等比例縮小 2.5 倍、不用補黑邊。這是 2026-11-19 重新匯出的 v2：照 192 版的方式量化，class 合併維持 int8，避開第一版分數被截在 0.5 的問題；activation 只用 AXISRAM5，float 輸出放在可重定位的 hyperRAM。**還沒在板上測試**。原因、匯出方式和驗證結果見 [export_256x160](../../training/model_02_256/export_256x160/README.md) |
| [deploy/openmv_n6/yolo_model_192x192.bin](../../deploy/openmv_n6/yolo_model_192x192.bin) | 192×192 的 N6 模型（原名 `my_model_02_n6.bin`），2026-11-09 上路確認在板上可以偵測。畫面縮小 3.33 倍、上下補黑邊 |

桌機回放使用的 `.pt` 模型在 `training/model_02_256/my_model.pt`。

## 現況

已完成，FCW 第一版沿用不改。預過濾門檻是 0.3，讓低分框也能進到 tracker。
