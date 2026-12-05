# model_03 匯出成 256×160 int8（N6 NPU）

把 `../my_model_03.pt` 匯出成給 OpenMV N6 用的 int8 模型。`my_model_03.pt` 是工作站上 `runs/detect/v8n_256/weights/best.pt`，2026-12-04 訓練，YOLOv8n、imgsz 256、150 epochs。匯出的做法和 model_02 的 v2 完全相同（見 [model_02 匯出說明](../../model_02_256/export_256x160/README.md) 的「v2」）。轉好的檔案曾經取代 [deploy/openmv_n6/yolo_model_256x160.bin](../../../deploy/openmv_n6/yolo_model_256x160.bin)，2026-12-05 再被 [model_04](../../model_04/export_256x160/README.md) 取代，model_03 的版本在 commit `1e301d0`。檔名沒變，所以 M1–M6 的板上程式都不用改，只要重新寫入 ROMFS。舊的 model_02 v2 可以從 git 取回（commit `d7acfa7`）。

## 檔案

| 檔案 | 說明 |
|---|---|
| `quantize.py` | `.pt` → FP32 ONNX（160×256）→ int8 QDQ。只有 DFL softmax 之後的框解碼和 class sigmoid 保留 float；class logit 固定用範圍 [−16, 8]。校正用的是 model_03 訓練集裡新的 N6 畫面，每 4 張取 1 張，共 978 張（白天、晚上、停車場），不含舊的 548 張和測試集 |
| `my_model_03_256x160_int8.onnx` | int8 ONNX，ST Edge AI 的輸入；桌機也可以用 onnxruntime 跑 |
| `validate.py`、`validation.json` | 在人工修過的測試集上評分 |
| `neuralart.json`、`stm32n6_npuram5.mpool`、`stedgeai_report.txt` | 和 model_02 v2 相同的轉換設定（記憶體池只有 npuRAM5、hyperRAM、octoFlash）與轉換報告 |

## 測試集結果（`validation.json`）

測試集是人工修過的 361 張、1,287 個框（1121_m2_tracker_256、1130、1204 第 17–20 段，整趟都沒拿來訓練）。畫面縮成 256×160，和板上一樣。

| 模型 | mAP50 | mAP50-95 | 分數 ≥ 0.3 時的 Precision | 分數 ≥ 0.3 時的 Recall |
|---|---:|---:|---:|---:|
| model_03 FP32 | 0.534 | 0.361 | 0.633 | 0.657 |
| **model_03 int8（新的 .bin）** | **0.519** | **0.346** | **0.595** | **0.654** |
| model_02 v2 int8（原本板上的） | 0.351 | 0.205 | 0.562 | 0.490 |

各類別 mAP50（新 int8 ／ 舊 int8）：

| bicycle | bus | car | motorcycle | person | truck |
|---:|---:|---:|---:|---:|---:|
| 0.337 ／ 0.127 | 0.523 ／ 0.437 | 0.745 ／ 0.622 | 0.666 ／ 0.563 | 0.398 ／ 0.222 | 0.447 ／ 0.132 |

- int8 和 FP32 相比，mAP50 少 0.015，recall 幾乎一樣，precision 少 0.04。
- 工作站上 `yolo val rect=True` 的 mAP50 是 0.596。差距大部分來自輸入大小：Ultralytics 驗證時會把 256×160 上下各補 16 px 灰邊，變成 256×192。用同樣補邊的 256×192 ONNX 評分是 0.573（truck 0.56、bus 0.64）。也就是說，這個模型在沒有補邊的 160 高畫面上，truck 和 bus 掉比較多。model_02 沒有這個現象（0.351 對 0.347）。
- 板上只能用 256×160：改成 192 高的話，activation 會超出 npuRAM5。下一輪訓練可以考慮用 `rect=True` 微調，讓模型習慣 160 高、沒有補邊的畫面，並一起換成去掉重複框的標註。
- 這個模型訓練時用的是舊標註，也就是同一台車同時有 car + truck／bus 兩個框的那版（val 3,119 框，修正後是 3,056）。板上每個 anchor 只取一個類別，所以不會出現兩個框，但 car 和 truck／bus 之間可能會跳。

## 轉換報告

和 model_02 v2 相同：activation 421 KB 全部在 npuRAM5（94%），33,600 B 的 float 輸出在可重定位的 hyperRAM，3 MB 權重在 octoFlash；105 個 epoch，其中 11 個 SW（dequantize、sigmoid、DFL softmax、框解碼）。

## 重新產生

```bash
python quantize.py   # 約 40 秒
python validate.py   # 約 45 秒
```

ST Edge AI 不能在路徑含「桌面」的資料夾裡跑（atonn 的輸出用 cp950 解碼會失敗），所以要先把 `my_model_03_256x160_int8.onnx`、`neuralart.json`、`stm32n6_npuram5.mpool` 複製到只有英文字元的資料夾，再執行（約 1 分鐘）：

```powershell
$env:PATH = 'C:\Program Files\OpenMV IDE\share\qtcreator\arm\bin;' + $env:PATH
& 'C:\Program Files\OpenMV IDE\share\qtcreator\stedgeai\Utilities\windows\stedgeai.exe' generate --model my_model_03_256x160_int8.onnx --target stm32n6 --st-neural-art default@neuralart.json --relocatable --inputs-ch-position chlast
```

把 `st_ai_output/network_rel.bin` 複製成 `deploy/openmv_n6/yolo_model_256x160.bin`。
