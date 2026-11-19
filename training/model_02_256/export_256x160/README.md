# model_02 匯出成 256×160 int8（N6 NPU）

把 `../my_model.pt`（imgsz 256 訓練的 YOLOv8n，六類）匯出成寬 256、高 160 的 int8 模型，給 OpenMV N6 使用。640×400 的畫面等比例縮小 2.5 倍後剛好是 256×160，所以不用補黑邊。之前板上用的 `my_model_02_n6.bin` 是 192×192，畫面縮小 3.33 倍，上下還要補黑邊。

## 檔案

| 檔案 | 說明 |
|---|---|
| `my_model_02_256x160_int8.onnx` | int8 QDQ ONNX，`stedgeai` 的輸入；桌機也可以用 onnxruntime 跑同一個量化模型 |
| `quantize.py` | 匯出 FP32 ONNX → int8 量化（校正：N6 錄影偶數段每 12 幀 + 訓練圖 120 張） |
| `validate.py` | 和 FP32、`.pt` 192／256 比較，結果在 `validation.json` |
| `neuralart.json`、`stedgeai_report.txt` | 轉換設定（OpenMV IDE 的 N6 profile，`%` 換成 `--optimization 3`）與轉換報告 |
| （已刪除）`my_model_02_256x160_n6.bin` | 第一版轉好的 N6 模型。板上不能用（見下方「v2」），2026-11-19 刪除；要的話可以用下面的指令從 `my_model_02_256x160_int8.onnx` 重新轉 |
| `quantize_v2.py`、`my_model_02_256x160_v2_int8.onnx`、`neuralart_v2.json`、`stm32n6_npuram5.mpool`、`stedgeai_report_v2.txt`、`validate_v2.py`、`validation_v2.json` | **v2**：照能在板上跑的 192 版重新量化和轉換，見下方「v2」。轉好的檔案是 [deploy/openmv_n6/yolo_model_256x160.bin](../../../deploy/openmv_n6/yolo_model_256x160.bin) |
| `make_raw_head.py`、`my_model_02_256x160_int8_rawhead.onnx`、`stedgeai_report_rawhead.txt` | raw-head 版本：在最後六個 head conv 切斷，輸出 int8（channel-last），float 尾段（sigmoid、DFL、框解碼）改在板上由 `yolo_tracker.YoloV8RawHead` 計算，而且只算過門檻的 anchor。轉換報告裡沒有任何 SW epoch，activation 只用 AXISRAM5。轉好的 `.bin` 在板上沒跑完過（2026-11-19 測試中斷），已刪除 |

## 模型介面

- 輸入：`int8 [1, 160, 256, 3]`（channel-last），scale 1/255、zero point −128，也就是像素值減 128。OpenMV 的 `Normalization` 會自動處理。
- 輸出：`float32 [1, 10, 840]`，前 4 列是框的 `cx, cy, w, h`（模型輸入的像素座標），後 6 列是類別分數。和 192 版的格式相同（192 版是 756 個 anchor），所以 `YoloV8PixelBoxes` 不用改。
- 骨幹和 head 的卷積是 int8，在 NPU 上跑；最後的框解碼（DFL softmax、dist2bbox）和類別 sigmoid 保留 float，在 CPU 上跑（`stedgeai_report.txt`：104 個 epoch，11 個純 SW）。
- 記憶體：activation 全部放在 NPU RAM（npuRAM5 用了 94%），權重 3 MB 放在 octoFlash，沒有用到 hyperRAM。

## 驗證結果（`validation.json`）

標記資料是訓練集的圖（模型看過），絕對數字偏高，只拿來比較不同設定。條件：conf ≥ 0.3、同類別 IoU ≥ 0.5。

| 設定 | Precision | Recall | 小目標 Recall（640 寬時 < 60 px） |
|---|---:|---:|---:|
| `.pt` 192×192 FP32（接近原本板上的解析度） | 0.785 | 0.426 | 0.285 |
| `.pt` 256×256 FP32（訓練尺寸） | 0.777 | 0.529 | 0.411 |
| ONNX 256×160 FP32 | 0.782 | 0.526 | 0.406 |
| **ONNX 256×160 int8（新的 .bin）** | 0.793 | 0.506 | 0.381 |

N6 錄影奇數段（沒用來校正）每 10 幀 1739 張：int8 對到 FP32 偵測框的 90%（6730／7516），IoU 中位數 0.94（p10 0.84），框寬比例 p10–p90 為 0.947–1.055，分數差 p10–p90 為 −0.07～+0.07。

## 重新產生

在這個資料夾執行（需要 ultralytics、onnx、onnxruntime、opencv、torchvision）：

```bash
python quantize.py
python validate.py
```

轉成 N6 模型（OpenMV IDE 內附的 ST Edge AI 4.0 和 ARM GCC；輸入改成 channel-last）：

```powershell
$env:PATH = 'C:\Program Files\OpenMV IDE\share\qtcreator\arm\bin;' + $env:PATH
Copy-Item 'C:\Program Files\OpenMV IDE\share\qtcreator\firmware\OPENMV_N6\stm32n6.mpool' .
& 'C:\Program Files\OpenMV IDE\share\qtcreator\stedgeai\Utilities\windows\stedgeai.exe' generate --model my_model_02_256x160_int8.onnx --target stm32n6 --st-neural-art default@neuralart.json --relocatable --inputs-ch-position chlast
```

輸出在 `st_ai_output/network_rel.bin`，當時改名成 `my_model_02_256x160_n6.bin`（第一版，已不使用）。`my_model_02.onnx`（FP32）、`my_model_02_pre.onnx`、`st_ai_output/`、`st_ai_ws/` 都是中間檔，不用提交。

## v2：照 192 版重新匯出（2026-11-19）

### 192 版能跑、第一版 256×160 不能跑的原因

兩個 `.bin` 用的是同一版 ST Edge AI 執行環境（`STAI-3.0.0-254`），也都是從 ONNX QDQ 轉出來的。從 `.bin` 裡的層名稱和轉換報告比對，差別有兩個：

| | 192 版 `yolo_model_192x192.bin`（原名 `my_model_02_n6.bin`） | 第一版 256×160 |
|---|---|---|
| head 的 Reshape、Concat | int8。三個尺度的 class logit 合併成一個 int8 張量，用的是一起校正的 scale，接著做 float sigmoid | float（`quantize.py` 把六個 head conv 之後全部排除在量化外）。ST Edge AI 只好自己把 Concat 量化回 int8，直接沿用 stride 32 那層的參數（zero point 127），所以 logit 最大只到 0、分數最高只有 0.5 |
| 固定位址的 activation | 只用 AXISRAM5 | AXISRAM5 加上 AXISRAM4 的 32.8 KB，剛好是 float 輸出 `[10, 840]` 的大小 |

韌體 v5 把 AXISRAM3–6 也當成自己的 UMA 記憶體池（`OMV_UMA_BLOCK3`，`UMA_TRANSIENT`）。輸出放在 AXISRAM4，等於放在韌體也會拿來用的地方。板上的結果：從 ROMFS 載入全部是 NaN，同一個檔案從 SD 卡載入沒有 NaN，但分數最高只有 0.5。NaN 的原因板上還沒確認；ROMFS 只對齊 32 byte 不太像是原因，因為官方 ROMFS 裡的 `yolov8n_192` 也放在 mod 64 = 32 的位置。

192 版的原始量化檔沒有留下來。`Downloads/my_model_int8.tflite`、`my_model_full_integer_quant.tflite`（192，10/12）轉出來的 `.bin` 結構和它不同，所以不是從這兩個檔轉的。

### v2 的做法

- `quantize_v2.py`：只有 DFL softmax 之後的框解碼和最後的 class sigmoid 保留 float，head 的 Reshape、Concat、Transpose 都量化，和 192 版相同。另外三層 class logit、它們的 Reshape 和 Concat 都固定用同一個範圍 [−16, 8]（`TensorQuantOverrides`）。原本 MinMax 校正從沒看到 stride 32 的正 logit，所以這層的 zero point 是 127，大目標的分數最高只到 0.5，這樣就一起修正了。
- `stm32n6_npuram5.mpool` + `neuralart_v2.json`：記憶體池只留 npuRAM5、hyperRAM、octoFlash，其他設定和 `neuralart.json` 相同。結果固定位址的 activation 只用 AXISRAM5（421 KB），放不下的 float 輸出（33,600 B）放在可重定位的 hyperRAM，由執行環境載入模型時另外配置，不會和韌體共用。官方 ROMFS 的 `hand_landmarks_full_224` 也用到可重定位的 hyperRAM。
- 轉換報告 `stedgeai_report_v2.txt`：104 個 epoch，11 個 SW（dequantize、sigmoid、DFL softmax、框解碼），和 192 版的結構相同。

### 驗證（`validation_v2.json`）

條件和 `validate.py` 相同（訓練集的標記圖，conf ≥ 0.3、同類別 IoU ≥ 0.5）。

| 設定 | Precision | Recall | 小目標 Recall |
|---|---:|---:|---:|
| ONNX 256×160 FP32 | 0.782 | 0.526 | 0.406 |
| 第一版 int8，桌機（onnxruntime 的 Concat 是 float，看不到 0.5 上限） | 0.793 | 0.506 | 0.381 |
| 第一版 int8，模擬板上（分數 ≤ 0.5） | 0.792 | 0.506 | 0.382 |
| **v2 int8** | 0.770 | 0.514 | 0.391 |

- 第一版在 conf 0.3 的門檻下，被截在 0.5 幾乎不影響 recall，但車和機車要 0.6 分才會建立 track，所以板上永遠追不到。
- v2 的 class Concat 本身就是 int8、三層共用一組參數，onnxruntime 算出來的應該就是板上的結果；第一版在桌機上看不到這個差異。
- N6 錄影奇數段（沒用來校正）每 10 幀 2169 張：FP32 的 8855 個框有 91%（8065）在 v2 找得到，IoU 中位數 0.94（p10 0.82），分數差 p10–p90 為 −0.08～+0.07。
- FP32 在這些畫面上 stride 32 的最高分是 0.000，所以 stride 32 的 0.5 上限在路上影響不大，[−16, 8] 只是避免之後遇到近距離大目標時又被截掉。
- 之前自我檢查用的測試圖（fcw_trip_004 road_0005 第 30 幀）：FP32 是 car 0.94、0.74、0.42；v2 是 car 0.93 (451,23,161,120)、0.76 (401,48,62,44)、0.55 (245,51,26,18)。

### 重新產生

```bash
python quantize_v2.py     # 需要 my_model_02.onnx；沒有的話會從 ../my_model.pt 匯出
python validate_v2.py
```

```powershell
$env:PATH = 'C:\Program Files\OpenMV IDE\share\qtcreator\arm\bin;' + $env:PATH
& 'C:\Program Files\OpenMV IDE\share\qtcreator\stedgeai\Utilities\windows\stedgeai.exe' generate --model my_model_02_256x160_v2_int8.onnx --target stm32n6 --st-neural-art default@neuralart_v2.json --relocatable --inputs-ch-position chlast
```

`st_ai_output/network_rel.bin` 改名成 `yolo_model_256x160.bin`，放到 `deploy/openmv_n6/`。`quantize_v2.py` 直接把 `ModelProto` 傳給 onnxruntime，因為 onnxruntime 對路徑做 shape inference 時，開不了含「桌面」這種非 ASCII 字元的資料夾。

## 板上輸出 NaN（2026-11-19）

第一版 `my_model_02_256x160_n6.bin` 在板上（ROMFS）的輸出全部是 NaN，桌機的 ONNX 正常。完整模型的最後一段（epoch 109–124：dequantize、sigmoid、DFL softmax、框解碼）是在 CPU 上跑的 float SW epoch，輸出放在 AXISRAM4。原因還在比對，見 [code/M0 Recording/README.md](../../../code/M0%20Recording/README.md) 的「模型自我檢查」。同一天第二次自我檢查：同一個 `.bin` 從 SD 卡載入沒有 NaN，但分數最高只有 0.500（桌機 0.935），原因見上面的「v2」。

raw-head 版本：

```powershell
python make_raw_head.py
& 'C:\Program Files\OpenMV IDE\share\qtcreator\stedgeai\Utilities\windows\stedgeai.exe' generate --model my_model_02_256x160_int8_rawhead.onnx --target stm32n6 --st-neural-art default@neuralart.json --relocatable --inputs-ch-position chlast --outputs-ch-position chlast --output-data-type int8
```

- 每個 head conv 後面的 QuantizeLinear → DequantizeLinear 都要保留，切在 DequantizeLinear 之後，再加 `--output-data-type int8`。如果只切在 QuantizeLinear，ST Edge AI 會把這六個 conv 當成 float，在 CPU 上跑。
- `cls_p5`（stride 32，大目標）的 zero point 是 127，class logit 最大只能到 0，所以這一層的分數最高只有 0.5。完整模型也一樣（量化參數相同），之後重新校正量化時再處理。
