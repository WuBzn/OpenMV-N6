# model_04：加入 1205 實拍資料重新訓練

model_03 再加上 1205 的兩趟（一趟晚上、一趟白天），用同樣的方法再訓練一次。模型一樣是 YOLOv8n、輸入 256×160，原因見 [model_03](../model_03/README.md)。

## 從哪個模型開始：從 COCO 的 `yolov8n.pt` 重新訓練，不接著 model_03 訓練

- **4070 Ti 很快：** model_03 跑 150 epochs 只花了 0.33 小時。這次訓練圖多了 47%，大約 0.5 小時，從 model_03 接著訓練省不了多少時間。
- **比較才公平：** model_04 和 model_03 只差在資料，測試集上的差異就是新資料帶來的效果。如果從 model_03 接著訓練，結果會混進兩輪訓練的影響，之後也很難重現。
- **model_03 是用有重複框的舊標註訓練的**（同一台車同時有 car 和 truck 兩個框，見 model_03 README）。從 `yolov8n.pt` 重新訓練，就完全沒有這個問題。
- **不要只拿新資料接著訓練 model_03：** 模型會偏向 1205 的畫面，忘掉白天、其他架設角度和 320×200 的舊資料。

如果想確認，可以另外跑一個從 model_03 開始的對照組（第 4 步），用測試集來決定。

## 資料

| 用途 | 來源 | 張數 |
|---|---|---:|
| train | model_03 的 train（含舊的 548 張） | 4,459 |
| train | 1205 晚上（第 1–41 段） | 1,515 |
| train | 1205 白天（第 42–55 段） | 559 |
| val | model_03 的 val | 591 |
| val | 1205 每 7 段取 1 段（第 7、14、23、30、37、44、51 段） | 339 |
| **test** | **和 model_03 完全一樣（361 張，已人工修過）** | **361** |

- 錄影在 `videos/openmv_n6/1205_m1_recorder_256/`：SD 卡上的 `m1_recorder_256_trip_01`（晚上，41 段）是第 1–41 段，`trip_02`（白天，14 段）是第 42–55 段，對應關係在 `sources.csv`。白天那趟的 `t_ms` 加了 2,500,000，所以串接回放時時間會一直往前走。
- 這兩趟板子跑的是 model_03（ROMFS）：和桌面上的 model_03 int8 比對，約 55% 的框逐框吻合，分數只差 0.02；和 model_02 只有約 10% 吻合。
- 第 19、20 段沒有拿來抽圖：那兩分鐘鏡頭往下垂，你停車在調整鏡頭。
- 抽圖方法和 model_03 一樣：每秒一張，和上一張幾乎一樣的跳過，見 `select_frames.py`。
- 新圖先在工作站上用教師模型標（第 2 步）。白天的標註直接用；晚上的 1,741 張（第 1–41 段）在筆電上逐框檢查過再修正（第 3 步）。測試集沒有變，不需要再人工修。

## 工作站上的步驟

`to_workstation.zip`（約 85 MB）裡有 2,413 張新圖、整個 dataset 的文字檔（`labels/`、`teacher/`、`reviewed.txt`、`manifest.csv`、`data.yaml`）和腳本。舊圖工作站上已經有了（`~/b12901142/model_03/dataset/images`），所以沒有放進去。以下都用跑 model_03 時的同一個 Python 環境。

1. **組出 dataset：**
   ```bash
   cd ~/b12901142                      # to_workstation.zip 放在這裡
   mkdir -p model_04/dataset
   cp -r model_03/dataset/images model_04/dataset/
   unzip -o to_workstation.zip -d model_04
   cd model_04
   ls dataset/images/train | wc -l   # 6533
   ls dataset/images/val | wc -l     # 930
   ls dataset/images/test | wc -l    # 361
   ```

2. **教師模型自動標註（大約 10 分鐘）：**
   ```bash
   python autolabel.py --device 0
   ```
   - 只會標還沒有 `dataset/teacher/` 檔案的圖，所以應該印出 `train 2074 images to predict`、`val 339`、`test 0`。如果是 `train 6533`，代表 zip 裡的 `teacher/` 沒有解開，先停下來檢查。
   - 最後會重建所有圖的標註和 `review.csv`，並印出教師模型和舊 548 張人工標註的比較。分數 ≥ 0.40 那一行應該是 precision 0.678、recall 0.647，和 model_03 一樣。
   - 輸出 `half is deprecated` 的警告可以不用理會。

3. **修正晚上的教師標註（已在筆電上做完，把 `night_fix.zip` 帶上去）：**
   - **為什麼要修：** 拿人工修過的測試集來比（`python -B label_studio.py compare test`），白天的教師標註幾乎沒錯：1121 的 precision 0.994、recall 0.993；1130（320×200）是 0.961、0.941。晚上就差很多：1204 第 17–20 段 recall 只有 0.526，97 個框漏了 40 個，幾乎都是機車，大多是前方只看得到尾燈的機車和畫面邊緣切到的機車，正好是 FCW 最需要的目標。漏標的機車在訓練時會被當成背景，所以晚上的教師標註不能直接用。
   - **教師在晚上常犯的錯：** 騎士標成 person（沒有找到下面的機車）；只看得到尾燈的機車車尾標成 car；畫面邊緣的雜框；海報上的人標成 person；機車只有 0.2–0.4 的低分框，或完全沒有框。
   - **怎麼修的：** `python -B night_review.py build night` 從教師標註列出五種可疑的框，裁成小圖逐一判斷，照[標註規則](../model_03/labeling_rules.md)：騎士和機車合成一個 motorcycle 框；停著的機車至少一半看得到才標；晚上看得到車身才標，遠處只有一對燈的不標。判斷記在 `dataset/night_review/night/decisions.txt`（864 個框，只記有改的），`python -B fix_night.py night` 把它們套到教師標註上，寫進 `dataset/labels/`、`reviewed.txt`，並打包 `night_fix.zip`。

     | 可疑的框 | 數量 | 看了幾個 | 改了什麼 |
     |---|---:|---:|---|
     | person | 943 | 全部 | 93 個騎士和下面的機車合成 motorcycle，23 個改 motorcycle，50 個刪掉 |
     | bus / truck / bicycle | 434 | 全部 | 77 個改 car，19 個改 motorcycle，16 個騎士合成 motorcycle，29 個刪掉，13 個改成其他類別 |
     | 0.2–0.4 的低分框 | 3,170 | 高度 ≥ 60 px 的 955 個 | 補上 290 個（motorcycle 239、car 44、truck 4、bus 3） |
     | 瘦高、低分的 car（寬/高 < 0.95，分數 < 0.65） | 499 | 全部 | 182 個改 motorcycle，67 個刪掉 |
     | 其他可能是機車的 car | 665 | 隨機 30 個 | 3 個改 motorcycle，2 個刪掉；錯得不多，沒有繼續看 |

     另外，教師常把同一台車框兩次（騎士加機車一個框、車尾又一個框；整台車一個框、亮的車尾又一個框）。同類的小框有 70% 在大框裡、而且底邊對齊（踩在同一個地面位置）的，就合成一個框：機車 53 對、汽車 54 對。底邊不對齊的大多是後面另一台車，保留。
   - **結果：** 晚上 1,741 張裡有 705 張的標註改了，框從 6,947 個變成 6,803 個：motorcycle 2,341 → 2,719、car 3,229 → 3,013、person 943 → 782、bus 242 → 178、truck 106 → 64、bicycle 86 → 47。同樣的做法（前三種）先在 1204 的測試圖上試過，對人工標註算出 precision 0.810 → 0.753、recall 0.526 → 0.598。
   - **還沒有解決的：** 教師完全沒有框到的機車還是漏標（例如 c08_f0231 右邊那台）。沒看的框：低於 60 px 的低分框、寬/高 ≥ 1.1 的 car、「其他可能是機車的 car」剩下的 635 個，裡面大概還有一成是機車。所以晚上的標註比教師好，但還不是逐張人工標的水準。想再補的話：`python -B label_studio.py tasks train 1205_` 依優先順序列出圖，在 Label Studio 修完再 `apply`，修過的圖一樣會記在 `reviewed.txt`。
   - **在工作站上：** 用 MobaXterm 左邊的檔案面板把 `night_fix.zip` 上傳到 `~/b12901142/model_04/`，然後：
     ```bash
     cd ~/b12901142/model_04
     unzip -o night_fix.zip            # 覆蓋晚上 1,741 張的標註和 reviewed.txt，加上新腳本
     rm -f dataset/labels/*.cache      # 舊的快取還是教師標註，一定要刪
     wc -l < dataset/reviewed.txt      # 2102 = 測試集 361 + 晚上 1,741
     ```
     不需要重跑 `autolabel.py`。就算重跑，`reviewed.txt` 裡的圖也不會被覆蓋。

4. **訓練（大約 0.5 小時）：**
   ```bash
   yolo detect train data=dataset/data.yaml model=yolov8n.pt imgsz=256 epochs=150 patience=40 batch=64 name=v8n_256
   ```
   想比較「從 model_03 接著訓練」的話，再跑這個對照組（可以不跑）：
   ```bash
   yolo detect train data=dataset/data.yaml model=../model_03/runs/detect/v8n_256/weights/best.pt imgsz=256 epochs=60 patience=20 batch=64 name=v8n_256_from03
   ```
   訓練時顯示的 val mAP 不能和 model_03 的 0.609 比，因為 val 多了 1205 的圖，而且 1205 的 val 是教師標註（晚上的修過，但還有漏標）。要比就用第 5 步的測試集。

5. **在測試集上比較：**
   ```bash
   yolo detect val model=runs/detect/v8n_256/weights/best.pt data=dataset/data.yaml split=test imgsz=256 rect=True name=test_m04
   yolo detect val model=../model_03/runs/detect/v8n_256/weights/best.pt data=dataset/data.yaml split=test imgsz=256 rect=True name=test_m03
   ```
   - model_03 應該重現 mAP50 0.596、mAP50-95 0.420。如果數字不同，代表測試集或標註不一樣，先檢查。
   - 有跑對照組的話，也用同樣的指令測 `runs/detect/v8n_256_from03/weights/best.pt`。

6. **帶回筆電：**
   ```bash
   zip -r from_workstation.zip runs/detect dataset/teacher dataset/labels dataset/review.csv dataset/reviewed.txt -x "*.cache"
   ```
   這包要留著：1205 的教師標註以後不用再跑。

## 回到筆電之後

1. `best.pt` 改名為 `my_model_04.pt`，訓練紀錄放進 `train/`，測試集結果放進 `test_model04/`。
2. int8 匯出：照 [model_03 的 export_256x160](../model_03/export_256x160/README.md) 的做法，校正圖加入 1205 的訓練圖。在 256×160 的 int8 上評分，和 model_03 的 0.519 比較。ST Edge AI 要在純英文路徑下執行。
3. 寫入 ROMFS，用 `m1_recorder_256` 上路，再用 `yolo_compare_1129` 比較 FCW 警示。

## 結果（2026-12-05）

第 1、2 步已完成，第 3 步的 deploy 已換好，還沒上路。細節見 [export_256x160/README.md](export_256x160/README.md)。

- **訓練：** 150 epochs，0.48 小時，最好的是第 129 個 epoch。val mAP50 0.604、mAP50-95 0.412，這組 val 含 1205，所以不能和 model_03 比。對照組（從 model_03 接著訓練）沒有跑。
- **工作站 `yolo val`（測試集，補成 256×192）：** model_04 的 mAP50 是 0.565、mAP50-95 是 0.378；model_03 是 0.596、0.420，和之前的結果一樣。
- **板子的輸入（256×160 int8）：** model_04 是 0.528，model_03 是 0.519。分數 0.3 時 P／R 為 0.639／0.651，model_03 是 0.595／0.654。白天兩個模型差不多，晚上 model_04 比較好；測試集上機車的 recall 少 0.03。
- 記憶體用量和 model_03 相同。2026-12-05 已經取代 `deploy/openmv_n6/yolo_model_256x160.bin`，接下來寫入 ROMFS 上路。

## 檔案

| 檔案 | 內容 |
|---|---|
| `select_frames.py` | 複製 model_03 的 dataset，加入 1205 抽出的圖，並打包 `to_workstation.zip`（`--zip`：只重新打包） |
| `autolabel.py` | 和 model_03 相同的教師模型和規則，但只預測還沒有教師標註的圖；`--relabel` 只從 `dataset/teacher/` 重建標註 |
| `label_studio.py` | 和 model_03 相同，另外 `tasks` 可以指定檔名前綴和隨機抽幾張（沒抽的話依 `review.csv` 的優先順序排列）；`compare` 計算教師標註和人工修正的差異 |
| `start_label_studio.ps1` | 在筆電上啟動 Label Studio，讀取這個資料夾的 `dataset/` |
| `night_review.py` | 列出 1205 晚上可疑的教師框（`build`），裁成小圖逐一判斷（`grid`、`zoom`） |
| `fix_night.py` | 把 `decisions.txt` 套到教師標註上，寫出晚上的標註並打包 `night_fix.zip`；`test` 用 1204 測試圖對答案 |
| `dataset/`、`to_workstation.zip`、`night_fix.zip` | 約 360 MB、85 MB 和不到 1 MB，git 不追蹤；晚上的判斷在 `dataset/night_review/`，修正前的教師標註備份在 `dataset/night_review/night/labels_teacher/` |
