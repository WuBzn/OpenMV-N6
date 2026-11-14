# M1 偵測

**責任：** YOLOv8 六類偵測（bicycle、bus、car、motorcycle、person、truck）加上 Soft-NMS，輸出每個框的 `(class, score, box)`。設計文件：[5.2 節](../../docs/FCW_TTC_design.md#52-m1-偵測沿用)。

## 程式位置

這個資料夾沒有程式。偵測的實作在部署腳本裡，跟模型檔放在一起：

| 檔案 | 內容 |
|---|---|
| [deploy/openmv_n6/my_model_02_n6.py](../../deploy/openmv_n6/my_model_02_n6.py) | `YoloV8PixelBoxes`（解碼 + Soft-NMS）、`main()` 的擷取與推論迴圈 |
| [deploy/openmv_n6/my_model_02_n6.bin](../../deploy/openmv_n6/my_model_02_n6.bin) | N6 NPU 模型（256 輸入） |

桌機回放使用的 `.pt` 模型在 `training/model_02_256/my_model.pt`。

## 現況

已完成，FCW 第一版沿用不改。預過濾門檻是 0.3，讓低分框也能進到 tracker。
