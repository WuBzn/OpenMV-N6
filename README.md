# 機車前方碰撞警示系統（OpenMV N6）

裝在機車上的前方碰撞警示（FCW）系統。一塊 OpenMV N6 相機板用單鏡頭偵測前方車輛，估計碰撞時間（TTC），快要撞上時用 LED 發出兩級警示。偵測、追蹤、TTC 估計和警示全部在板上即時執行，不需要手機或電腦，白天和夜間用同一套方法。

這是臺大電機系的專題研究，完整說明見[報告 PDF](report/A_Forward_Collision_Warning_System_for_Motorcycles_on_the_OpenMV_N6.pdf)。

![白天和夜間的警示範例](report/figures/examples.jpg)

*綠色是行車路徑，深綠色是警示區；黃框是等級 1，紅框是等級 2。*

## 運作方式

相機 → YOLOv8n 偵測 → SORT 追蹤 → TTC 估計 → 選出前車（CIPV）→ 警示

1. **偵測：** int8 量化的 YOLOv8n，輸入 256×160，辨識汽車、機車、公車、卡車、自行車和行人。
2. **追蹤：** 以 SORT 為基礎，讓同一台車在連續畫面中保持同一個 ID。
3. **TTC 估計：** 用卡爾曼濾波器從偵測框變寬的速度直接算出 TTC，不需要知道距離或車寬。
4. **選出前車：** 找出行車路徑內最近的物體，相機角度在騎乘中自動估計。
5. **警示：** 保守估計的 TTC 小於 3 秒是等級 1（注意），小於 2 秒是等級 2（警告），條件要持續 0.2 秒。

## 主要結果

| 項目 | 結果 |
|---|---|
| 板上速度（含錄影） | 每秒 6.9–8.0 幀 |
| 偵測 mAP50（測試集） | 0.351 → 0.528，夜間 0.279 → 0.588（重新訓練前後） |
| 停車場接近汽車 | 6 趟都有警示，也都到等級 2 |
| 路測 125 分鐘（其中夜間 58 分鐘） | 78 個警示，52 個是正在接近的前車 |

**已知限制：** 最終模型在停車場測試中沒有對機車發出警示；路測時，從旁邊經過的車和橫越的車也可能觸發警示。詳細討論見報告。這是研究用的原型，不能取代騎士自己的判斷。

## 資料夾

| 資料夾 | 內容 |
|---|---|
| [code/](code/README.md) | 板上程式和桌機回放程式，依 M0–M7 模組分類 |
| [deploy/openmv_n6/](deploy/openmv_n6/) | 放進板子的模型檔 |
| [training/](training/) | 各版 YOLO 的訓練、量化和評分，最新的是 [model_04](training/model_04/README.md) |
| [videos/](videos/) | 路測和停車場測試的紀錄（原始錄影太大，不在 git 裡） |
| [report/](report/README.md) | 專題報告：PDF、LaTeX 原始檔、畫圖程式、警示分類 |
| [docs/](docs/FCW_TTC_design.md) | 設計文件：系統全貌、各模組規格 |
| [images/](images/) | 早期拍攝和標註的圖片 |
| [slides/](slides/)、[paper/](paper/) | 會議簡報和參考論文 |

## 使用方式

**下載：** 部分大檔案放在 Git LFS，clone 之前先安裝 [Git LFS](https://git-lfs.com/)。

**在板子上執行：**

1. 用 OpenMV IDE 的 Tools → ROM File System，把 [yolo_model_256x160.bin](deploy/openmv_n6/yolo_model_256x160.bin) 加進 ROMFS，檔名不要改。
2. 打開 [m6_warning_256.py](code/M6%20Warning/m6_warning_256.py)，用 Tools → Save open script to OpenMV Cam (as main.py) 存到板子上。
3. 插入 microSD 卡，重新上電就會開始執行，並把錄影和紀錄存到卡片。

**在電腦上回放：** 用和板子相同的程式重跑紀錄，列出每次警示。在 repo 根目錄執行：

```bash
pip install opencv-python imageio-ffmpeg numpy
python "code/M7 Replay/m6_warning_replay.py" videos/openmv_n6/1121_m2_tracker_256 --no-video
```

拿掉 `--no-video` 會輸出疊圖影片，需要原始錄影。各模組的細節和單元測試見 [code/README.md](code/README.md)。

## 參考連結

- [OpenMV](https://openmv.io/)、[OpenMV 韌體](https://github.com/openmv/openmv/blob/master/README.md)
- [OpenMV N6 介紹（ST Blog）](https://blog.st.com/openmv-n6/)
- [STM32N657L0 產品頁](https://www.st.com/en/microcontrollers-microprocessors/stm32n657l0.html)
