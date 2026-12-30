# 專題報告

| 位置 | 內容 |
|---|---|
| `A_Forward_..._N6.pdf` | Overleaf 編譯好的報告 |
| `main.tex`、`refs.bib`、`figures/` | 報告原始檔，用 pdfLaTeX 編譯 |
| `scripts/` | 產生 `figures/` 兩張圖的程式 |
| `warning_review/` | 78 個路測警示的原因分類（`warning_review.csv`）和截圖，編號互相對應。截圖沒有模糊車牌，不要公開 |
| `old/` | 舊的大綱和已經不用的圖 |

圖和路測數字用的是 model_04 的偵測結果，放在 `videos/openmv_n6/yolo_compare_1129/m04_256/`。在 repo 根目錄重畫（需要 `videos/` 裡的 `.mjpeg` 錄影，git 不追蹤）：

```powershell
python -B report/scripts/plot_ttc_approach.py
python -B report/scripts/make_examples.py
```
