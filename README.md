# Ultralytics Pro

繁體中文 · [English](README_en.md) · [Model index](ultralytics/cfg/models/README.md) · [Ultra → Pro](ultralytics/cfg/models/PORTS.md)

Windows 版提供 1,767 份模型架構設定。先依標註格式選任務，再用同一份驗證資料比較候選模型。YAML 用來建立網路，實際辨識需要訓練好的權重。

## 依標註與需求選模型

| 任務 | YAML 數 | 需求與標註 | 起點 | 驗證重點 |
|---|---:|---|---|---|
| Classify | 50 | 每張照片只有一個品項或瑕疵等級，依類別分資料夾 | [yolo11-cls](ultralytics/cfg/models/11/Classify/yolo11-cls.yaml) | 各類召回率、易混淆類別 |
| Detect | 718 | 貨架盤點、車輛計數，每個物件標水平框 | [yolo11](ultralytics/cfg/models/11/Detect/yolo11.yaml) | 漏檢率、重複框、單張延遲 |
| OBB | 283 | 空拍船舶、傾斜零件，每個框標四個角點 | [yolo11-obb](ultralytics/cfg/models/11/OBB/yolo11-obb.yaml) | 旋轉框 mAP、密集區誤配 |
| Pose | 372 | 動作分析或零件定位，框加固定順序的關鍵點 | [yolo11-pose](ultralytics/cfg/models/11/Pose/yolo11-pose.yaml) | 關鍵點 mAP、遮擋與左右順序 |
| Segment | 344 | 估算個別物件面積，每個實例標一組多邊形 | [yolo11-seg](ultralytics/cfg/models/11/Segment/yolo11-seg.yaml) | 遮罩 mAP、邊界與相鄰物件 |

## 何時換架構
- [yolo26](ultralytics/cfg/models/26/Detect/yolo26.yaml) — 一般偵測先與 YOLO11 比較。固定資料切分與訓練預算，記錄每張圖從前處理到輸出的時間。
- [yolov8-p2](ultralytics/cfg/models/v8/Detect/yolov8-p2.yaml) — 小瑕疵或遠距目標可測試 P2 高解析度特徵層。按目標大小統計召回率，同時記錄記憶體峰值。
- [yolov11-CPUBone_AttnRes](ultralytics/cfg/models/v11/Detect/yolov11-CPUBone_AttnRes.yaml) — CPU 部署候選。用實際相機解析度及 batch=1 比較暖機後的第 95 百分位延遲。
- [rtdetrv4-s](ultralytics/cfg/models/rt-detr/Detect/rtdetrv4-s.yaml) — 密集場景可與 [rtdetr-l](ultralytics/cfg/models/rt-detr/Detect/rtdetr-l.yaml) 比較，檢查查詢數、最大輸出數及漏檢數。
- [loopdvr-riov2-s-obb](ultralytics/cfg/models/loopdvr/OBB/loopdvr-riov2-s-obb.yaml) — 長條目標密集排列時，與 YOLO11-OBB 比較角度、重疊與耗時。
- [yolo26-rtmopose](ultralytics/cfg/models/26/Pose/yolo26-rtmopose.yaml) — 人體關鍵點可再測 [yolo26-rlepose](ultralytics/cfg/models/26/Pose/yolo26-rlepose.yaml)。自訂骨架需核對 kpt_shape 與 flip_idx。
- [yolov8-world](ultralytics/cfg/models/yolo-world/Detect/yolov8-world.yaml) — 類別會隨提示詞改變時，可與 [yoloe-11](ultralytics/cfg/models/11/Detect/yoloe-11.yaml) 一起評估。需準備相容的文字編碼器、提示詞及權重。

## Windows 安裝

在專案根目錄用 PowerShell 執行。套件名稱是 `ultralytics-pro`，匯入名稱和指令與官方 `ultralytics` 相同，請使用獨立環境。若需要 CUDA，先在該環境安裝配對的 PyTorch 與 TorchVision。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -c "import ultralytics; print(ultralytics.__file__)"
```

安裝會讀取 [requirements.txt](requirements.txt)。使用 `pip install .` 可做一般安裝。原始碼中的 `setup.py` 供舊工具使用，套件資訊集中在 [pyproject.toml](pyproject.toml)。

## 先確認模型能跑

```python
import torch
from ultralytics import YOLO
from ultralytics.utils import ROOT

cfg = ROOT / "cfg/models/11/Detect/yolo11.yaml"
model = YOLO(cfg)
result = model.predict(torch.rand(1, 3, 256, 256), imgsz=256, device="cpu", verbose=False)[0]
print(model.task, result.boxes.shape)
```

隨機輸入與初始化權重可能產生零個框。要偵測自己的照片，請改用 `YOLO("best.pt").predict("image.jpg")`，並提供相容的權重與影像。

## 用自己的資料訓練

從專案根目錄執行下列腳本。先將 `data.yaml` 指向你的偵測資料集，確認 train、val 和類別名稱。Windows 可先用單一程序確認標註能讀取。

```python
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("ultralytics/cfg/models/11/Detect/yolo11.yaml")
    model.train(data="data.yaml", epochs=10, imgsz=640, batch=2, workers=0, device="cpu")
```

## 路徑與相容性
- 依模型系列與輸出任務分層。例如 `11/Detect`、`Master/v0/Pose`。遇到同名版本請指定完整路徑，`upstream/` 保留原上游版本。少數歷史檔名和任務不一致，以資料夾及輸出頭為準。
- GCViT、RandFormer、StripMLPNet、TransNeXt 四份固定尺寸設定使用 224 × 224。RGBIR 需將對齊的 RGB 與三通道紅外線影像沿通道串接，輸入形狀為 `[B, 6, H, W]`，訓練需自訂配對讀取。
- 兩份 ResNet18 分類和兩份 ConvNeXt RTMO 設定指定 TorchVision 的 `DEFAULT` 權重，第一次執行需下載或先填入快取。
- 部分實驗設定缺少原始實作。FloraNet 改用 FocalNet Tiny SRF，AirNet 使用簡化的 RestorationStem，EfficientViM 使用 M4。DSAN、GSPN 與 [相容模組](ultralytics/nn/modules/catalog.py) 採用本機實作。請重新核對舊權重的層名和形狀，避免直接沿用論文指標。

## 重跑目錄測試

```powershell
.\.venv\Scripts\python.exe -m tools.check_models '11/**/*.yaml' --predict
.\.venv\Scripts\python.exe -m tools.check_models --predict --report models.jsonl
```

從原始碼目錄執行。Windows CPU 測試使用 Python 3.11、PyTorch 2.14、TorchVision 0.29。每份 YAML 測預設尺度、單張合成張量、任務匹配、有限數值與預測結果欄位。預設邊長 256，固定尺寸例外。這項檢查不涵蓋所有尺度、完整訓練、精度、GPU 或模型匯出。

可搭配 [YOLO_tools](https://github.com/Chriz122/YOLO_tools) 管理標註和評估。散布前請查看 [專案授權](LICENSE) 和 [第三方來源與限制](THIRD_PARTY_LICENSES.md)。
