# model_03：用 N6 實拍資料重新訓練 YOLO

目標：讓板上的偵測更準確、更穩定，也就是漏框少、類別不跳、框不抖。model_02 只用了 548 張圖，其中沒有一張是現在這個 640×400 機車架設拍的；連訓練圖本身的 recall 都只有 0.51（小目標 0.39）。所以這一輪先補資料，模型維持不變。

## 資料夾

| 位置 | 內容 |
|---|---|
| `my_model_03.pt` | 部署用的模型，也就是工作站上的 `runs/detect/v8n_256/weights/best.pt` |
| `train/` | 工作站上的訓練紀錄 `runs/detect/v8n_256`（不含 weights），包括 `results.png`（loss 和 mAP 曲線）、`labels.jpg`（類別分布）。這裡的混淆矩陣和 PR 曲線是拿 val 集的教師標註評分的 |
| `test_model03/`、`test_model02/` | 新舊模型在人工修過的測試集上的 `yolo val` 結果（`.pt`，256×192 補邊）：混淆矩陣、PR 曲線、`val_batch*_pred.jpg`。兩個資料夾的 `val_batch` 是同一批圖，可以直接並排比較 |
| `export_256x160/` | int8 匯出、板上條件（256×160）下的測試集評分，以及轉換報告，見[說明](export_256x160/README.md) |
| `select_frames.py`、`autolabel.py`、`label_studio.py`、`start_label_studio.ps1`、`labeling_rules.md` | 選畫面、教師模型自動標註、Label Studio 匯入／寫回、標註規則 |
| `dataset/` | 圖片、標註、`manifest.csv`、`data.yaml`，約 260 MB，git 不追蹤 |

## 模型：這一輪維持 YOLOv8n、輸入 256×160

- **N6 記憶體：** 256×160 的 v8n，activation 已經用掉 AXISRAM5 的 421 KB（npuRAM5 的 94%）。320×200 大約要多 1.5 倍，v8s 大約要多 2 倍，都放不進 npuRAM5，只能用 hyperRAM 或韌體也在用的 AXISRAM。上一次 256×160 第一版就是壞在這裡，見 [export_256x160](../model_02_256/export_256x160/README.md)。
- **速度：** 現在每幀大約是錄影 60 ms、模型 28 ms。模型時間大致和「像素數 × 通道寬度」成正比：320×200 大約 40 ms 以上，v8s 大約 60–80 ms。之後如果不是每幀都錄影，模型就會變成主要的成本。
- **先在 GPU 上比較：** 用同一份資料多訓練 v8n@320、v8s@256 兩個版本，在測試集上和 v8n@256 比。如果遠處機車的偵測明顯變好，再另外處理 N6 的匯出。

## 資料（`select_frames.py`，`dataset/manifest.csv`）

每秒抽一張畫面，和前一張幾乎一樣的就跳過（停紅燈、靜止測試只會留下幾張）。測試集每 3 秒抽一張。

| 用途 | 來源 | 張數 |
|---|---|---:|
| train | 1106–1108（白天，架設角度不同） | 1,792 |
| train | 1119 兩趟、1121_m2_tracker_192（白天） | 1,135 |
| train | 1204 第 1–16 段（晚上），排除第 8、15 段 | 509 |
| train | 停車場測試、1121_m4（320×200） | 475 |
| train | 舊的 548 張（人工標註） | 548 |
| val | 訓練池裡每 7 段 clip 取 1 段整段 | 591 |
| **test** | **1121_m2_tracker_256（白天）、1130（白天，320×200）、1204 第 17–20 段（晚上），整趟不拿來訓練** | **361** |

標註規則見 [labeling_rules.md](labeling_rules.md)。

## 流程

1. **選畫面**（已完成，在這台電腦上跑）：`python -B select_frames.py`，輸出 `dataset/`，約 260 MB，git 不追蹤。
2. **自動標註**（在工作站的 4070 Ti 上跑，大約 10–20 分鐘；CPU 跑不動）：
   ```
   pip install ultralytics
   python autolabel.py --device 0
   ```
   第一次執行時，Ultralytics 會自動下載 `yolo11x.pt`（約 110 MB）。輸出 `dataset/teacher/`（所有框和分數）、`dataset/labels/`（分數 ≥ 0.4 的框，只寫給新畫面，已經存在的檔案不會被覆蓋）、`dataset/review.csv`（要人工檢查的順序）。最後會印出教師模型和舊 548 張人工標註的 precision、recall。

   2026-12-04 在工作站跑完（約 20 分鐘）。和舊 548 張比，分數 ≥ 0.4 時 precision 0.67、recall 0.65，但大部分差異是舊標註的習慣和漏標（一整排停放機車逐台標、遠處小車沒標），不是教師標錯，見 [labeling_rules.md](labeling_rules.md) 的「修正時要特別注意的地方」。同一台車有兩個不同類別的框（例如 car + truck、bus + truck）的情況，train 有 367 張、test 有 55 張，所以後來加了「一個物體只留一個類別」的規則。新畫面得到的標註：train 18,538 個框、val 3,056 個、test 1,242 個。規則改過之後，不用再跑 GPU，執行 `python -B autolabel.py --relabel` 就能從 `dataset/teacher/` 重建標註，已修過的畫面（`dataset/reviewed.txt`）不會被動到。
3. **人工修正**（Label Studio）：
   - 測試集 361 張全部要修，它是評分的標準。
   - 時間夠的話，再修 `review.csv` 排在前面的訓練圖。
   - `python -B label_studio.py tasks test` 會產生匯入檔 `dataset/ls_test_tasks.json`（教師的框當成預標註，圖片上方用一行「待確認」列出教師沒把握的框；測試集 361 張裡有 204 張有提示），並印出專案要用的 labeling config。Label Studio 要開啟本機檔案存取（見 `label_studio.py` 開頭的說明）。
   - 修完後選 Export → JSON，再執行 `python -B label_studio.py apply <匯出的 json> test` 寫回 `dataset/labels/test/`。
   - 2026-12-04 測試集修完：361 張都有送出，其中 91 張有改，補了 105 個框、刪了 9 個、改了 12 個類別。這一版任務是在「一個物體只留一個類別」規則加入前做的，所以修完後還留著 51 組重複框。這些依教師分數自動留一個，再人工看過，改正了 13 個類別（計程車、休旅車、廂型車改成 car，中巴改成 bus，工程車改成 truck）。最後 1,287 個框。還有 199 張圖上有教師沒把握、也沒被補上的框，可以再看一輪。
   - 最新的 `dataset/labels/`（train、val 是教師標註，test 是人工修過的）連同 `reviewed.txt` 打包在 `dataset/labels_1204.zip`，用來帶到工作站。
4. **訓練**（工作站）：
   ```
   yolo detect train data=dataset/data.yaml model=yolov8n.pt imgsz=256 epochs=150 patience=40 batch=64 name=v8n_256
   yolo detect train data=dataset/data.yaml model=yolov8n.pt imgsz=320 epochs=150 patience=40 batch=64 name=v8n_320
   yolo detect train data=dataset/data.yaml model=yolov8s.pt imgsz=256 epochs=150 patience=40 batch=64 name=v8s_256
   ```
   第一個是要部署的版本，後兩個只用來比較。

   2026-12-04 在工作站訓練了 `v8n_256`（150 epochs，0.33 小時），結果就是 `my_model_03.pt`。這次用的還是舊標註，也就是有重複框的那版，決定不重新訓練，直接部署。
5. **評估：** 先在測試集上比較新舊模型：
   ```
   yolo detect val model=runs/detect/v8n_256/weights/best.pt data=dataset/data.yaml split=test imgsz=256 rect=True
   yolo detect val model=../model_02_256/my_model.pt data=dataset/data.yaml split=test imgsz=256 rect=True
   ```
   2026-12-04 結果（.pt，256×192 補邊）：model_03 的 mAP50 是 0.596、mAP50-95 是 0.420；model_02 是 0.347、0.206。接下來要用板上錄的影片整段跑，比較漏框、類別跳動和框抖動，最後用 `yolo_compare_1129` 比較 FCW 的警示。
6. **匯出到 N6：** 見 [export_256x160](export_256x160/README.md)，已轉好並取代 `deploy/openmv_n6/yolo_model_256x160.bin`。在 256×160 的 int8 上，mAP50 是 0.519，原本板上的是 0.351。寫入 ROMFS 後，用 `m1_recorder_256` 上路驗證。
