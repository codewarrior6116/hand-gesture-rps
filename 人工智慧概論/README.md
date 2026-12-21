# 手勢辨識 AI：數手指 + 猜拳遊戲

人工智慧概論 期末實作

用 Google MediaPipe 的手勢辨識模型，從鏡頭畫面找出手的 21 個關鍵點，辨識 7 種手勢；
我在這之上加了「數手指」和「跟電腦猜拳」兩個功能。

## 原始程式碼來源與授權

- GitHub：google-ai-edge/mediapipe-samples
  `examples/gesture_recognizer/raspberry_pi/recognize.py`
- 授權：Apache License 2.0（原檔和授權書放在 `original_github/`）
- 模型：MediaPipe `gesture_recognizer.task`（Google 官方預訓練模型，第一次執行時自動下載）
- 本專案沿用 Apache License 2.0，見 repo 根目錄的 `LICENSE` 和 `NOTICE`

## 我改了哪些地方

| # | 原本 | 修改後 |
|---|------|--------|
| 1 | 用 `mp.solutions` 畫骨架，新版 MediaPipe（例如 1.4.0）已經沒有，**原程式直接跑會出錯** | 改用 OpenCV 自己畫手部骨架，新版也能跑 |
| 2 | LIVE_STREAM 非同步模式，結果慢一格，不能讀影片檔 | 改成 VIDEO 同步模式，鏡頭、影片檔、手機鏡頭都能用 |
| 3 | 只有模型的 7 種手勢 | **新增數手指**：用關節角度判斷每根手指有沒有伸直，兩隻手最多算到 10 |
| 4 | 沒有 | **新增猜拳遊戲**：倒數 3、2、1 出拳，電腦隨機出，自動判輸贏、記比分 |
| 5 | 英文標籤 | 畫面改成中文（手勢名稱、左右手、哪幾根手指） |
| 6 | 模型要自己下載 | 第一次執行自動下載模型 |
| 7 | 沒有 | 加上 `--save` 把畫面直接存成影片，方便錄報告影片 |
| 8 | 沒有 | 加上 `test_images.py`，沒有鏡頭也能用照片測試 |

## 檔案

```
main.py            主程式（三種模式）
gesture_app.py     核心功能：建立模型、數手指、判斷猜拳、畫圖
test_images.py     用照片測試
models/            手勢模型（第一次執行自動下載，不放在 repo 裡）
test_images/       放測試用的手部照片（自己準備幾張 .jpg）
results/           test_images.py 畫好的結果（執行後產生）
original_github/   原始範例程式和授權
（授權：repo 根目錄的 LICENSE 和 NOTICE）
*.bat              Windows 雙擊就能執行
mac_*.command      Mac 雙擊就能執行
```

## 在 Windows 上執行

1. 安裝 Python 3（python.org 下載，安裝時勾選 **Add python.exe to PATH**）
2. 雙擊 `1_安裝套件.bat`（第一次要等幾分鐘）
3. 在 `test_images/` 放幾張手的照片，雙擊 `2_用照片測試.bat`：看得到結果表格就代表環境 OK
4. 雙擊 `3_開始手勢辨識.bat`，輸入鏡頭編號

也可以用命令列：

```
python main.py                       手勢辨識（鏡頭 0）
python main.py --mode count          數手指
python main.py --mode rps            猜拳遊戲
python main.py --source 1            換鏡頭
python main.py --source 我的影片.mp4  讀影片檔
python main.py --mode rps --save demo.mp4   邊玩邊存影片
```

執行中的按鍵：`1` 手勢、`2` 數手指、`3` 猜拳、`空白鍵` 開始一局猜拳、`R` 比分歸零、`ESC` 離開。

## 在 Mac 上執行

1. 解壓縮後，雙擊 `mac_1_開始手勢辨識.command`。第一次會自動建立虛擬環境、安裝套件，並用照片測試一次。
2. 如果 Mac 說「無法打開，因為來自未識別的開發者」，就在檔案上按右鍵 →「打開」→「打開」。
3. 跳出「終端機想取用相機」時按允許。按 1／2／3 切換模式，空白鍵猜拳，q 或 ESC 結束。
4. 要錄下猜拳畫面，雙擊 `mac_2_猜拳並錄下畫面.command`，影片會存成 `demo_record.mp4`。
5. 找不到 Python 時，到 python.org 下載 macOS 版安裝後再試一次。

## 沒有視訊鏡頭：用手機當鏡頭

在手機和電腦都裝 **Iriun Webcam** 或 **DroidCam**（iPhone、Android 都有），兩邊連同一個家裡網路
（電腦用網路線也可以，只要接同一台分享器），或用 USB 線連接。
打開後電腦會多一個鏡頭，通常是編號 `1` 或 `2`。
DroidCam 也可以直接用網址：`python main.py --source http://手機IP:4747/video`

## 原理（報告用）

1. **手掌偵測**：先找出畫面中手的位置
2. **手部關鍵點**：在手的範圍內找出 21 個點（手腕、每根手指 4 個關節）
3. **手勢分類**：把 21 個點的座標丟進一個小型神經網路，分成 7 種手勢
4. **數手指（我加的）**：算每根手指關節的夾角，越接近 180 度代表越直；
   用角度而不是「指尖比關節高」，手斜著、倒著也能判斷
5. **猜拳（我加的）**：模型有把握時用模型的握拳／張開手掌／比 YA，
   沒把握時改用數手指的結果；出拳後收集 0.6 秒的判斷取多數，避免單一格誤判
