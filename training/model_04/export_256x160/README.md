# model_04 匯出成 256×160 int8（N6 NPU）

把 `../my_model_04.pt`（工作站 `runs/detect/v8n_256/weights/best.pt`，2026-12-05，從 COCO `yolov8n.pt` 訓練 150 epochs）轉成板子用的 int8 模型。做法和 [model_03](../../model_03/export_256x160/README.md) 完全一樣。唯一的差別是校正圖：取 model_04 訓練集裡所有新的 N6 畫面，每 4 張取 1 張，共 1,497 張，其中包含 1205。

轉好的檔案在 2026-12-05 取代了 [deploy/openmv_n6/yolo_model_256x160.bin](../../../deploy/openmv_n6/yolo_model_256x160.bin)（md5 `a6164cc9…`，3,389,712 bytes）。檔名沒有變，所以 M1–M6 的板上程式不用改，只要重新寫入 ROMFS。舊的 model_03 可以從 git 取回（commit `1e301d0`，md5 `e5d97aa5…`，3,390,272 bytes）。

## 檔案

| 檔案 | 說明 |
|---|---|
| `quantize.py` | `.pt` → FP32 ONNX（160×256）→ int8 QDQ，約 40 秒 |
| `my_model_04_256x160_int8.onnx` | int8 ONNX，ST Edge AI 的輸入；桌機上可以用 onnxruntime 跑 |
| `validate.py`、`validation.json` | model_04 和 model_03 的 FP32 與 int8 在 256×160 上的評分，約 2 分鐘 |
| `neuralart.json`、`stm32n6_npuram5.mpool`、`stedgeai_report.txt` | 轉換設定與報告 |

## 評分（`validation.json`）

畫面直接縮成 256×160，和板子上一樣。mAP 的算法和 Ultralytics 相同。P／R 是在板子的最低分數 0.3 下計算：每個 anchor 只取一個類別，類別要對，IoU ≥ 0.5。

| 圖組 | 張數 | 框數 | model_04 int8 mAP50 | model_03 int8 mAP50 | model_04 P／R | model_03 P／R |
|---|---:|---:|---:|---:|---:|---:|
| **測試集（人工修過）** | 361 | 1,287 | **0.528** | 0.519 | **0.639** ／ 0.651 | 0.595 ／ 0.654 |
| 1121 白天 | 146 | 713 | 0.485 | 0.502 | 0.725 ／ 0.640 | 0.703 ／ 0.648 |
| 1130 白天 320×200 | 161 | 477 | 0.516 | 0.522 | 0.539 ／ 0.702 | 0.476 ／ 0.706 |
| 1204 晚上 | 54 | 97 | 0.588 | 0.547 | 0.783 ／ 0.485 | 0.843 ／ 0.443 |
| 1205 val 晚上（教師標註） | 226 | 749 | 0.521 | 0.322 | 0.727 ／ 0.714 | 0.677 ／ 0.533 |
| 1205 val 白天（教師標註） | 113 | 619 | 0.554 | 0.508 | 0.784 ／ 0.700 | 0.738 ／ 0.701 |

FCW 最重要的兩類，測試集上分數 0.3 時的 P／R：

| 類別 | 框數 | model_04 | model_03 |
|---|---:|---:|---:|
| car | 658 | 0.721 ／ 0.739 | 0.684 ／ 0.734 |
| motorcycle | 285 | 0.589 ／ 0.723 | 0.572 ／ 0.751 |

- **工作站上 `yolo val` 顯示 model_04 比較差（0.565 對 0.596），但在板子的輸入上並沒有。** `yolo val rect=True` 會把畫面補成 256×192。model_03 拿掉補邊後掉 0.06，model_04 只掉 0.03。此外 model_03 是用有重複框的標註訓練的，multi-label 的評分方式對它比較有利。所以模型要在 256×160 上比，不能只看工作站的數字。
- **測試集（85% 是白天）上兩個模型差不多。** model_04 在分數 0.3 時的錯框比較少，precision 0.595 → 0.639。代價是機車少找到 8 個：recall 0.751 → 0.723，其中 5 個在 1121。
- **晚上 model_04 比較好。** 1204 晚上的人工標註只有 97 個框，mAP50 0.547 → 0.588。1205 val 晚上差距很大（0.322 → 0.521），但那是教師標註，正好是 model_04 訓練時用的那種標註，所以會偏向 model_04，只能當參考。
- 量化損失：測試集 FP32 0.533 → int8 0.528（model_03 是 0.534 → 0.519）。
- 兩個模型在 stride 32 的最高分數都是 0：這個大小的輸入，大物體都由 stride 16 偵測。

## 轉換報告

和 model_03 一樣：activation 421 KB 全部放在 npuRAM5（94%），33,600 B 的 float 輸出放在 hyperRAM，3 MB 權重放在 octoFlash。差別是 epoch 從 105 變成 106（hybrid 多 1 個）、epoch controller blob 從 11 變成 12，速度應該差不多，上板時看 FPS 確認。

## 重新產生

```bash
python quantize.py
python validate.py
```

ST Edge AI 不能在含「桌面」的路徑裡跑。先把 `my_model_04_256x160_int8.onnx`、`neuralart.json`、`stm32n6_npuram5.mpool` 複製到只有英文字元的資料夾，再執行（約 2 分鐘）：

```powershell
$env:PATH = 'C:\Program Files\OpenMV IDE\share\qtcreator\arm\bin;' + $env:PATH
& 'C:\Program Files\OpenMV IDE\share\qtcreator\stedgeai\Utilities\windows\stedgeai.exe' generate --model my_model_04_256x160_int8.onnx --target stm32n6 --st-neural-art default@neuralart.json --relocatable --inputs-ch-position chlast
```

把 `st_ai_output/network_rel.bin` 複製成 `deploy/openmv_n6/yolo_model_256x160.bin`。
