# Third-Party Licenses

本專案整合了多個 YOLO 模型變體及第三方模組，以下為各模型、模組的來源與授權資訊。

> [!IMPORTANT]
> - 部分模型參考原始論文或開源專案重新實作，程式碼及預訓練權重的授權請分別確認。
> - `FasterViT.py`、`FasterViT_AttnRes.py`、`GCViT.py`、`GSPN.py` 的檔頭列有 NVIDIA 使用、複製與散布限制，請一併查看各檔案的授權聲明。
> - 標示「待確認」的項目仍需核對原始版本及授權條款，請保留原作者的著作權聲明、LICENSE 及 NOTICE。

---

## 基礎框架

### Ultralytics YOLOv8/YOLO11/YOLO26
- **來源**: https://github.com/ultralytics/ultralytics
- **授權**: AGPL-3.0
- **基礎版本**: 8.4.6
- **用途**: 核心框架與 YOLOv8、YOLO11、YOLO26 模型

```
Ultralytics YOLO 🚀, AGPL-3.0 license
Copyright (C) 2023 Ultralytics Inc.
```

---

## 整合的 YOLO 模型變體

### YOLOv3
- **來源**: https://github.com/ultralytics/yolov3
- **授權**: AGPL-3.0（連結所指的 Ultralytics 實作）
- **論文**: YOLOv3: An Incremental Improvement (Joseph Redmon, 2018)

### YOLOv4
- **來源**: https://github.com/AlexeyAB/darknet
- **授權**: 請核對 [Darknet LICENSE](https://github.com/AlexeyAB/darknet/blob/master/LICENSE) 與各來源檔案
- **論文**: YOLOv4: Optimal Speed and Accuracy (Alexey Bochkovskiy, 2020)

### YOLOv5
- **來源**: https://github.com/ultralytics/yolov5
- **授權**: AGPL-3.0
- **作者**: Ultralytics

### YOLOv6
- **來源**: https://github.com/meituan/YOLOv6
- **授權**: GPL-3.0
- **作者**: Meituan

### YOLOv7
- **來源**: https://github.com/WongKinYiu/yolov7
- **授權**: GPL-3.0
- **論文**: YOLOv7: Trainable bag-of-freebies (Chien-Yao Wang, 2022)

### YOLOv9
- **來源**: https://github.com/WongKinYiu/yolov9
- **授權**: GPL-3.0
- **論文**: YOLOv9: Learning What You Want to Learn (2024)

### YOLOv10
- **來源**: https://github.com/THU-MIG/yolov10
- **授權**: AGPL-3.0
- **論文**: YOLOv10: Real-Time End-to-End Object Detection (Tsinghua University, 2024)

### YOLOX
- **來源**: https://github.com/Megvii-BaseDetection/YOLOX
- **授權**: Apache-2.0
- **作者**: Megvii Technology
- **論文**: YOLOX: Exceeding YOLO Series in 2021

### YOLOR
- **來源**: https://github.com/WongKinYiu/yolor
- **授權**: GPL-3.0
- **論文**: You Only Learn One Representation (2021)

### RT-DETR
- **來源**: https://github.com/PaddlePaddle/PaddleDetection
- **授權**: Apache-2.0
- **作者**: Baidu PaddlePaddle
- **論文**: DETRs Beat YOLOs on Real-time Object Detection (2023)

### RTMDet
- **來源**: https://github.com/open-mmlab/mmdetection
- **授權**: Apache-2.0
- **作者**: OpenMMLab
- **論文**: RTMDet: An Empirical Study of Designing Real-Time Object Detectors (2022)

### YOLACT
- **來源**: https://github.com/dbolya/yolact
- **授權**: MIT
- **論文**: YOLACT: Real-time Instance Segmentation (2019)

### YOLO-World
- **來源**: https://github.com/AILab-CVC/YOLO-World
- **授權**: GPL-3.0
- **論文**: YOLO-World: Real-Time Open-Vocabulary Object Detection (Tencent, 2024)

### PicoDet
- **來源**: https://github.com/PaddlePaddle/PaddleDetection
- **授權**: Apache-2.0
- **作者**: Baidu PaddlePaddle

### PPYOLOv2/PPYOLOe
- **來源**: https://github.com/PaddlePaddle/PaddleDetection
- **授權**: Apache-2.0
- **作者**: Baidu PaddlePaddle

### Gold-YOLO
- **來源**: https://github.com/huawei-noah/Efficient-Computing
- **授權**: Apache-2.0
- **論文**: Gold-YOLO: Efficient Object Detector via Gather-and-Distribute Mechanism (Huawei, 2023)

### DAMO-YOLO
- **來源**: https://github.com/tinyvision/DAMO-YOLO
- **授權**: Apache-2.0
- **作者**: Alibaba DAMO Academy
- **論文**: DAMO-YOLO: A Report on Real-Time Object Detection Design (2022)

### LeYOLO
- **來源**: https://github.com/LilianHollard/LeYOLO
- **授權**: AGPL-3.0
- **作者**: Lilian Hollard (Université de Reims Champagne-Ardenne)
- **論文**: LeYOLO: New Scalable and Efficient CNN for Object Detection (arXiv:2406.14239, 2024)
- **說明**: 基於 Ultralytics 框架的高效輕量級 YOLO 變體

### MAF-YOLO
- **來源**: https://github.com/yang-0201/MAF-YOLO
- **授權**: GPL-3.0
- **作者**: Zhiqiang Yang et al.
- **論文**: Multi-Branch Auxiliary Fusion YOLO with Re-parameterization Heterogeneous Convolutional (PRCV 2024 Oral)
- **說明**: 使用多分支輔助融合與異質卷積的 YOLO 改進版本

### BGF-YOLO
- **來源**: https://github.com/mkang315/BGF-YOLO
- **授權**: AGPL-3.0
- **作者**: Ming Kang et al.
- **論文**: BGF-YOLO: Enhanced YOLOv8 with Multiscale Attentional Feature Fusion for Brain Tumor Detection (MICCAI 2024)
- **說明**: 專注於醫學影像的 YOLOv8 改進版本,用於腦腫瘤檢測

### Hyper-YOLO
- **來源**: https://github.com/iMoonLab/Hyper-YOLO
- **授權**: AGPL-3.0
- **作者**: Yifan Feng et al. (Tsinghua University, iMoon-Lab)
- **論文**: Hyper-YOLO: When Visual Object Detection Meets Hypergraph Computation (IEEE TPAMI 2025)
- **說明**: 結合超圖計算的 YOLOv8 增強版本

### RCS-YOLO
- **來源**: https://github.com/mkang315/RCS-YOLO
- **授權**: GPL-3.0
- **作者**: Ming Kang et al.
- **論文**: RCS-YOLO: A Fast and High-Accuracy Object Detector for Brain Tumor Detection (MICCAI 2023)
- **說明**: RepVGG/RepConv ShuffleNet YOLO,專注於醫學影像的快速高精度檢測器

### PST (P²HCT)
- **來源**: https://github.com/inlmouse/P2HCT
- **授權**: Apache-2.0
- **完整名稱**: Plug-and-Play Hierarchical C2F Transformer
- **說明**: PyramidSparseTransformer,用於多尺度特徵融合的可插拔模組

### FBRT-YOLO
- **來源**: https://github.com/galaxy-oss/FCM
- **授權**: 待確認 (GitHub 儲存庫未明確標示授權)
- **作者**: Yao Xiao, Tingfa Xu, Yu Xin, Jianan Li
- **論文**: FBRT-YOLO: Faster and Better for Real-Time Aerial Image Detection (AAAI 2025)
- **說明**: 專注於航空影像即時檢測,包含 FCM (特徵互補映射模組) 和 MKP (多核感知單元)

### CST-YOLO
- **來源**: https://github.com/mkang315/CST-YOLO
- **授權**: GPL-3.0
- **作者**: Ming Kang et al.
- **論文**: CST-YOLO: A Novel Method for Blood Cell Detection Based on Improved YOLOv7 and CNN-Swin Transformer (IEEE ICIP 2024 Oral)
- **說明**: 結合 CNN 與 Swin Transformer 的 YOLOv7 改進版本,專注於血細胞檢測

### ALSS-YOLO
- **來源論文**: https://arxiv.org/abs/2409.06259
- **GitHub**: https://github.com/helloworlder8/computer_vision
- **授權**: AGPL-3.0
- **作者**: Ang He, Xiaobo Li et al.
- **論文**: ALSS-YOLO: An Adaptive Lightweight Channel Split and Shuffling Network for TIR Wildlife Detection in UAV Imagery (arXiv 2024)
- **說明**: 專注於紅外線 (TIR) 無人機影像野生動物檢測的輕量級網路

### SYOLO
- **來源論文**: https://iopscience.iop.org/article/10.1088/1757-899X/768/7/072067
- **授權**: CC BY 3.0（論文，實作授權待確認）
- **作者**: Zhen Wang, Longhua Ma
- **論文**: SYOLO: An Efficient Pedestrian Detection (IOP Conf. Series: Materials Science and Engineering, 2020)
- **說明**: 基於 YOLOv3 的輕量級行人檢測模型,使用 ShuffleNet 單元減少 67.3% FLOPs

### HEIDet
- **來源**: https://github.com/VincentYuuuuuu/HEIDet
- **授權**: GPL-3.0
- **作者**: VincentYuuuuuu
- **說明**: YOLO 模型變體,專注於目標檢測任務

### YOLO-Master
- **來源論文**: https://arxiv.org/abs/2512.23273
- **來源**: https://github.com/Tencent/YOLO-Master
- **授權**: AGPL-3.0（程式碼）
- **作者**: Xu Lin, Jinlong Peng, Zhenye Gan, Jiawen Zhu, Jun Liu
- **論文**: YOLO-Master: MOE-Accelerated with Specialized Transformers for Enhanced Real-time Detection.
- **說明**: 混合專家模型 (MoE)深度整合到 YOLO 架構中

### Vajrav1
- **作者**: Naman Makkar
- **來源**: https://github.com/NamanMakkar/VayuAI
- **授權**: AGPL-3.0

---

## 其他模型與第三方模組

### YOLOv12
- **來源**: https://github.com/sunsmarterjie/yolov12
- **授權**: AGPL-3.0
- **說明**: YOLOv12 物件偵測及相關模型變體，設定檔位於 `12` 及 `v12`。

### YOLOv13
- **來源**: https://github.com/iMoonLab/yolov13
- **授權**: AGPL-3.0
- **說明**: YOLOv13 物件偵測及姿態估計架構，設定檔位於 `v13`。

### YOLOE
- **來源**: https://github.com/THU-MIG/yoloe
- **授權**: AGPL-3.0
- **說明**: 以提示資訊進行開放詞彙物件偵測及實例分割。

### CLIP
- **來源**: https://github.com/openai/CLIP
- **授權**: MIT
- **說明**: 影像與文字特徵編碼。

### SAM (Segment Anything)
- **來源**: https://github.com/facebookresearch/segment-anything
- **授權**: Apache-2.0
- **說明**: 依據點、方框等提示建立物件遮罩。

### SAM 2
- **來源**: https://github.com/facebookresearch/sam2
- **授權**: Apache-2.0，另有 LICENSE_cctorch
- **說明**: 影像與影片的提示式分割。

### FastSAM
- **來源**: https://github.com/CASIA-LMC-Lab/FastSAM
- **授權**: AGPL-3.0
- **說明**: 快速產生物件遮罩，搭配提示選取目標。

### ByteTrack、BoT-SORT
- **來源**: https://github.com/FoundationVision/ByteTrack
- **來源**: https://github.com/NirAharon/BoT-SORT
- **授權**: MIT
- **說明**: 多物件追蹤及跨影格的物件配對。

### RTMO、RTMPose、RLE
- **來源**: https://github.com/open-mmlab/mmpose
- **授權**: Apache-2.0
- **說明**: 人體姿態估計、關鍵點定位及相關損失函數的設計參考。

---

## RT-DETR 相關模型與模組

### DETR、Deformable DETR、Detectron2
- **來源**: https://github.com/facebookresearch/detr
- **來源**: https://github.com/fundamentalvision/Deformable-DETR
- **來源**: https://github.com/facebookresearch/detectron2
- **授權**: Apache-2.0
- **說明**: Transformer 偵測架構、可變形注意力及相關操作。

### RT-DETR、RT-DETRv4、DETRPose
- **來源**: https://github.com/lyuwenyu/RT-DETR
- **來源**: https://github.com/AIMIA-PKU/RT-DETRv4
- **來源**: https://github.com/SebastianJanampa/DETRPose
- **授權**: Apache-2.0
- **說明**: 物件偵測、關鍵點預測及解碼器。整合程式位於 `ultralytics/nn/rtdetrv4`。

### HGNetv2
- **來源**: https://github.com/PaddlePaddle/PaddleDetection
- **授權**: Apache-2.0
- **說明**: RT-DETR 系列使用的多階段骨幹網路。

### D-FINE、D-FINE-seg
- **來源**: https://github.com/Peterande/D-FINE
- **來源**: https://github.com/ArgoHA/D-FINE-seg
- **授權**: Apache-2.0
- **說明**: 邊界框細化、實例分割解碼器及損失計算。

### DEIM
- **來源**: https://github.com/Intellindust-AI-Lab/DEIM
- **授權**: 上游 LICENSE，待逐檔核對
- **說明**: 偵測結果配對及訓練損失的設計參考。

### LoopDVR
- **來源**: https://github.com/Intellindust-AI-Lab/LoopDVR
- **授權**: Apache-2.0
- **說明**: 重複使用骨幹或解碼器的特徵，提供 Detect、OBB、Pose、Segment 設定。

### RiO-DETRv2
- **來源**: https://github.com/RicePasteM/RiO-DETRv2
- **授權**: AGPL-3.0
- **說明**: 旋轉框預測、幾何轉換及損失函數。

### EdgeCrafter (ECDet)
- **來源**: https://github.com/Intellindust-AI-Lab/EdgeCrafter
- **授權**: 上游 LICENSE.md，待確認
- **說明**: RT-DETRv4 的 ECDet 模型變體。

### GTR
- **來源**: https://github.com/Intellindust-AI-Lab/GTR
- **授權**: MIT
- **說明**: 特徵遞迴及分割相關模組。

### DINOv3
- **來源**: https://github.com/facebookresearch/dinov3
- **授權**: DINOv3 LICENSE.md，另核對權重條款
- **說明**: 視覺特徵提取，權重的使用條件需另外確認。

### RF-DETR
- **來源**: https://github.com/roboflow/rf-detr
- **授權**: Apache-2.0
- **說明**: 偵測與分割模組設計參考。

---

## Backbone、注意力機制及特徵融合模組

### CPUBone、NextViT
- **來源**: https://github.com/altair199797/CPUBone
- **來源**: https://github.com/bytedance/Next-ViT
- **授權**: Apache-2.0，變體的新增部分另核對
- **說明**: CPU 骨幹及混合式網路，包含搭配 AttnRes 的版本。

### Attention Residuals (AttnRes)
- **來源**: https://github.com/MoonshotAI/Attention-Residuals
- **授權**: 待確認
- **說明**: 跨層特徵整合，相關實作位於 `AttnRes.py`。

### FDConv、FreqFusion
- **來源**: https://github.com/Linwei-Chen/FDConv
- **來源**: https://github.com/Linwei-Chen/FreqFusion
- **授權**: Apache-2.0
- **說明**: 頻率動態卷積及多尺度特徵融合。

### MogaNet、EfficientViT
- **來源**: https://github.com/Westlake-AI/MogaNet
- **來源**: https://github.com/mit-han-lab/efficientvit
- **授權**: Apache-2.0
- **說明**: 多階特徵聚合與輕量化視覺骨幹。

### FasterNet
- **來源**: https://github.com/JierunChen/FasterNet
- **授權**: 本地 FasterNet.py 標示 MIT，其他版本待確認
- **說明**: 使用部分卷積進行特徵提取。

### Swin Transformer、CSWin Transformer、FocalNet
- **來源**: https://github.com/microsoft/Swin-Transformer
- **來源**: https://github.com/microsoft/CSWin-Transformer
- **來源**: https://github.com/microsoft/FocalNet
- **授權**: MIT
- **說明**: 視窗注意力及多尺度特徵調節。

### RepVGG、InternImage、WTConv
- **來源**: https://github.com/DingXiaoH/RepVGG
- **來源**: https://github.com/OpenGVLab/InternImage
- **來源**: https://github.com/BGU-CS-VIL/WTConv
- **授權**: MIT
- **說明**: 結構重參數化、可變形卷積及小波卷積。

### ConvNeXt
- **來源**: https://github.com/facebookresearch/ConvNeXt
- **授權**: MIT
- **說明**: 卷積式骨幹網路及 TorchVision 骨幹選項。

### ConvNeXt V2
- **來源**: https://github.com/facebookresearch/ConvNeXt-V2
- **授權**: 上游 LICENSE，待確認
- **說明**: 第二代 ConvNeXt 骨幹及相關網路模組。

### MobileViT、MobileOne、FastViT
- **來源**: https://github.com/apple/ml-cvnets
- **來源**: https://github.com/apple/ml-mobileone
- **來源**: https://github.com/apple/ml-fastvit
- **授權**: 分別核對 Apple 各倉庫 LICENSE
- **說明**: 行動裝置及輕量化網路的骨幹設計。

### GhostNet、VanillaNet
- **來源**: https://github.com/huawei-noah/Efficient-AI-Backbones
- **授權**: 不同子專案分開核對
- **說明**: 低運算量卷積及簡化網路架構。

### GSPN、GCViT、FasterViT
- **來源**: https://github.com/NVlabs/GSPN
- **來源**: https://github.com/NVlabs/GCViT
- **來源**: https://github.com/NVlabs/FasterViT
- **授權**: NVIDIA 各專案授權條款，請確認原始版本及檔頭聲明
- **說明**: 空間特徵傳播、視窗注意力及階層式骨幹。請一併查看檔頭的使用限制。

### Mamba
- **來源**: https://github.com/state-spaces/mamba
- **授權**: Apache-2.0
- **說明**: 狀態空間模型的設計參考。Pro 中的 PyTorch 變體需另外核對。

---

## 訓練與推論相關模組

### LoRA、PEFT、bitsandbytes
- **來源**: https://github.com/microsoft/LoRA
- **來源**: https://github.com/huggingface/peft
- **來源**: https://github.com/bitsandbytes-foundation/bitsandbytes
- **授權**: LoRA (MIT)、PEFT (Apache-2.0)、bitsandbytes (MIT)
- **說明**: 低秩微調、選用的參數高效微調工具及量化功能。

### FlashAttention
- **來源**: https://github.com/Dao-AILab/flash-attention
- **授權**: BSD-3-Clause
- **說明**: 選用的注意力加速模組。

---

## 由 ultralytics_ultra 移入的其他模型與模組

本次移植參考 `ultralytics_ultra` 的 `6da972e` 版本，以下項目尚需確認各自的上游來源及授權。

### MASF-YOLO
- **來源**: [本專案整合位置](ultralytics/cfg/models/masf-yolo/)
- **授權**: 待確認
- **說明**: 使用 MFAM 進行多尺度特徵整合。

### YOLO-ULM
- **來源**: [本專案整合位置](ultralytics/cfg/models/yolo-ulm/)
- **授權**: 待確認
- **說明**: 包含 RLEPose 及 RTMOPose 版本。

### BinaryAttention
- **來源**: [本專案整合位置](ultralytics/nn/modules/BinaryAttention.py)
- **授權**: 待確認
- **說明**: 注意力計算及相關模組。

### MicroViTv2、PKINetv2、RepNeXt
- **來源**: [本專案整合位置](ultralytics/nn/modules/)
- **授權**: 待確認
- **說明**: 姿態估計模型採用的骨幹網路。

### TTT、ViTTT
- **來源**: [本專案整合位置](ultralytics/nn/modules/)
- **授權**: 待確認
- **說明**: YOLOv12 相關模型的特徵處理模組。

### Hybrid MoE
- **來源**: [本專案整合位置](ultralytics/nn/modules/moe/hybrid.py)
- **授權**: 待確認
- **說明**: 混合專家模組及特徵路由。

---

## 相依套件

以下為 [requirements.txt](requirements.txt) 內的相依套件與本次 Windows 測試版本，安裝版本範圍請參考 requirements.txt。各套件隨附的第三方函式庫請一併查閱安裝版本中的 LICENSE 及 dist-info。

### torch
- **來源**: https://pypi.org/project/torch/
- **授權**: 多重授權，見 PyTorch 的 LICENSE 及二進位檔附錄
- **測試版本**: 2.14.0+cu130
- **說明**: 模型訓練與推論

### torchvision
- **來源**: https://pypi.org/project/torchvision/
- **授權**: BSD
- **測試版本**: 0.29.0+cu130
- **說明**: 影像轉換、預訓練骨幹及 NMS 等操作

### numpy
- **來源**: https://pypi.org/project/numpy/
- **授權**: BSD-3-Clause、0BSD、MIT、Zlib、CC0-1.0
- **測試版本**: 2.4.6
- **說明**: 矩陣與陣列運算

### scipy
- **來源**: https://pypi.org/project/scipy/
- **授權**: BSD-3-Clause 及內含函式庫聲明
- **測試版本**: 1.17.1
- **說明**: 數值計算與配對演算法

### opencv-python
- **來源**: https://pypi.org/project/opencv-python/
- **授權**: Apache-2.0 及隨附元件
- **測試版本**: 5.0.0.93
- **說明**: 影像讀取與處理

### pillow
- **來源**: https://pypi.org/project/pillow/
- **授權**: MIT-CMU
- **測試版本**: 13.0.0
- **說明**: 影像載入及格式轉換

### matplotlib
- **來源**: https://pypi.org/project/matplotlib/
- **授權**: Matplotlib 授權條款
- **測試版本**: 3.11.2
- **說明**: 繪製訓練與驗證結果

### pandas
- **來源**: https://pypi.org/project/pandas/
- **授權**: BSD-3-Clause
- **測試版本**: 3.1.2
- **說明**: 資料表與訓練紀錄整理

### seaborn
- **來源**: https://pypi.org/project/seaborn/
- **授權**: BSD
- **測試版本**: 0.13.2
- **說明**: 統計圖表

### polars
- **來源**: https://pypi.org/project/polars/
- **授權**: MIT 及隨附聲明
- **測試版本**: 2.2.0
- **說明**: 資料表讀寫與分析

### PyYAML
- **來源**: https://pypi.org/project/PyYAML/
- **授權**: MIT
- **測試版本**: 6.0.5
- **說明**: 模型及資料集 YAML 設定檔讀取

### requests
- **來源**: https://pypi.org/project/requests/
- **授權**: Apache-2.0
- **測試版本**: 2.34.2
- **說明**: 網路請求與資源下載

### psutil
- **來源**: https://pypi.org/project/psutil/
- **授權**: BSD-3-Clause
- **測試版本**: 7.2.2
- **說明**: 系統資源檢查

### tqdm
- **來源**: https://pypi.org/project/tqdm/
- **授權**: MPL-2.0 AND MIT
- **測試版本**: 4.70.2
- **說明**: 進度顯示

### ultralytics-thop
- **來源**: https://pypi.org/project/ultralytics-thop/
- **授權**: AGPL-3.0
- **測試版本**: 2.2.7
- **說明**: 估算模型運算量及參數數量

### timm
- **來源**: https://pypi.org/project/timm/
- **授權**: [Apache-2.0](https://github.com/huggingface/pytorch-image-models)
- **測試版本**: 0.6.13
- **說明**: 影像模型及網路層

### einops
- **來源**: https://pypi.org/project/einops/
- **授權**: MIT
- **測試版本**: 0.8.2
- **說明**: 張量維度轉換

### fairscale
- **來源**: https://pypi.org/project/fairscale/
- **授權**: [BSD 類條款](https://github.com/facebookresearch/fairscale)
- **測試版本**: 0.4.13
- **說明**: 模型訓練與記憶體管理

### fvcore
- **來源**: https://pypi.org/project/fvcore/
- **授權**: [Apache-2.0](https://github.com/facebookresearch/fvcore)
- **測試版本**: 0.1.5.post20221221
- **說明**: 模型分析工具

### antialiased-cnns
- **來源**: https://pypi.org/project/antialiased-cnns/
- **授權**: [Adobe LICENSE.md](https://github.com/adobe/antialiased-cnns)，套件欄位未標明
- **測試版本**: 0.3
- **說明**: 抗混疊下採樣

### torch-dct
- **來源**: https://pypi.org/project/torch-dct/
- **授權**: MIT
- **測試版本**: 0.1.6
- **說明**: 離散餘弦轉換

### PyWavelets
- **來源**: https://pypi.org/project/PyWavelets/
- **授權**: MIT AND BSD-3-Clause
- **測試版本**: 1.9.0
- **說明**: 小波轉換

### setuptools
- **來源**: https://pypi.org/project/setuptools/
- **授權**: MIT
- **測試版本**: 80.10.2
- **說明**: 套件建置以及舊版模組相容性

### pytorch-wavelets
- **來源**: https://pypi.org/project/pytorch-wavelets/
- **授權**: [上游 LICENSE](https://github.com/fbcotter/pytorch_wavelets)，待確認
- **測試版本**: 1.3.0
- **說明**: PyTorch 小波轉換

### ttach
- **來源**: https://pypi.org/project/ttach/
- **授權**: MIT
- **測試版本**: 0.0.3
- **說明**: 測試時影像增強

### ipdb
- **來源**: https://pypi.org/project/ipdb/
- **授權**: BSD
- **測試版本**: 0.13.13
- **說明**: 程式除錯

---

## 第三方模組檔頭授權資訊

以下依 [ultralytics/nn/modules](ultralytics/nn/modules/) 各檔案的授權聲明整理，檔名省略 `.py`。未明列授權、引用其他 LICENSE 或包含多個來源的檔案列為待確認。

### Apache-2.0
- **模組**: `DFFormer`、`iFormer`、`MetaFormer`、`MogaNet_backbone`、`PoolFormer`、`ResTv1`、`ResTv2`、`RevCol`
- **模組**: `SPANet`、`UniRepLknet`

### MIT
- **模組**: `CSWinTransformer`、`FasterNet`、`FlashInternImage`、`FocalNet`、`LWGANet`、`LWGANet_det`、`MLLA`、`MLLA_2`
- **模組**: `MLLA_backbone`、`MLLABLock`、`PartialNet`、`PartialNet_modular`、`RepLKNet`、`RepVGG_backbone`、`SlabSwinTransformer`、`StripMLPNet`
- **模組**: `SwinTransformer_backbone`、`SwinTransformer_Mona_backbone`、`UniNeXt`、`VanillaNet_backbone`、`ViTTT`

### NVIDIA 限制聲明
- **模組**: `FasterViT`、`FasterViT_AttnRes`、`GCViT`、`GSPN`

### 含 Ultralytics AGPL-3.0 檔頭
- **模組**: `activation`、`AFPN`、`block`、`conv`、`head`、`mafyolo`、`transformer`、`utils`

### 待確認
- **模組**: `ADNet`、`AgentAttention`、`ALSSyolo`、`ARConv`、`ASFyolo`、`attention_blocks`、`AttnRes`、`bam`
- **模組**: `biformer`、`BiFPN`、`BinaryAttention`、`C2fGhostModuleDynamicConv`、`CAS_ViT`、`catalog`、`CGA`、`common_utils_mbyolo`
- **模組**: `ContextGuided`、`Conv2Former`、`ConViT`、`ConvNeXtV1`、`ConvNeXtv2`、`ConvNeXtV2_backbone`、`COSNet`、`CPA`
- **模組**: `CPUBone_AttnRes`、`CSPHet`、`CSPPC`、`cstyolo`、`DA`、`damoyolo`、`dcnv3`、`DeBiFormer`
- **模組**: `DecoupleNet`、`DFormerv2`、`DilatedReparam`、`DiT`、`DiverseBranch`、`DSAN`、`DSConv`、`DSConv_module`
- **模組**: `DWR`、`DySample`、`DySnakeConv`、`EdgeViT`、`EffectiveSE`、`EfficientFormerV2`、`EfficientNet`、`EfficientNetV1_backbone`
- **模組**: `EfficientNetV2`、`EfficientViM`、`EfficientViT_microsoft`、`EfficientViT_MIT`、`EMO`、`EMOv2`、`EMSC`、`EPSANet`
- **模組**: `EVC`、`EViT`、`extra_heads`、`F2SoftHG`、`FaNet`、`FasterBlock`、`FasterNet_modular`、`FastViT`
- **模組**: `FAT`、`FDAM`、`FDConv`、`FDConv_v2`、`FFANet`、`FocalModulation`、`FreqFusion`、`GhostNetv1`
- **模組**: `GhostNetv2`、`GhostNetv3`、`GLNet`、`GreedyViG`、`GroupMixFormer`、`Haar`、`HAttention`、`HorNet`
- **模組**: `HVI_CIDNet`、`hyperyolo`、`IAT`、`InceptionNext`、`iRMB`、`KAN`、`kan_convs/fast_kan_conv`、`kan_convs/kacn_conv`
- **模組**: `kan_convs/kagn_conv`、`kan_convs/kaln_conv`、`kan_convs/kan_conv`、`kan_convs/moe_kan`、`KSFA`、`KW_ResNet`、`LAE`、`LAUDNet`
- **模組**: `LCA`、`leyolo`、`LSKNet`、`LSNet`、`MALA`、`mamba_yolo`、`MambaNeXt`、`MambaOut`
- **模組**: `MaxViT`、`MedFormer`、`MicroViTv2`、`MobileNetv1`、`MobileNetv2`、`MobileNetv3`、`MobileNetv4`、`mobileone`
- **模組**: `MobileViGv2`、`MobileViTv1`、`MobileViTv2`、`moe/analysis`、`moe/experts`、`moe/hybrid`、`moe/loss`、`moe/modules`
- **模組**: `moe/pruning`、`moe/routers`、`moe/utils`、`MogaNet`、`MogaNet_modular`、`MPViT`、`MSBlock`、`MSCAM`
- **模組**: `MSDA`、`MSGDC`、`MSPANet`、`NextViT`、`NextViT_AttnRes`、`NFNet`、`ODConv`、`OREPA`
- **模組**: `OREPA_2`、`OrthoNet`、`OverLoCK`、`OverLoCK_modular`、`ParameterNet`、`ParC_ConvNeXtV1`、`ParCNetV2`、`ParCNetV2_modular`
- **模組**: `PKINet`、`PKINetv2`、`PolaFormer`、`ppyolo`、`pretrained_vit`、`PVTv2`、`QARepVGG`、`RAVLT`
- **模組**: `RCSOSA`、`RDNet`、`RepNeXt`、`RepNeXt_AttnRes`、`REPVGGOREPA`、`repvit`、`RepViT_backbone`、`ResNet_backbone`
- **模組**: `ResNet_MoE`、`Retinexformer`、`RetNet`、`RFAConv`、`RIDNet`、`RMT`、`RVB`、`SA_Net`
- **模組**: `SAConv`、`SBCFormer`、`ScalableViT`、`SCConv`、`SEAM`、`SENetV1`、`SENetV2`、`SFSConv`
- **模組**: `SGFormer`、`ShuffleNetV1`、`ShuffleNetV2`、`SHViT`、`SKConv`、`SlabPVTv2`、`SLaK`、`Slimneck`
- **模組**: `Slimneckv2`、`SMT`、`StarNet`、`StarNet_backbone`、`StripNet`、`StripNet_modular`、`STViT`、`SVT`
- **模組**: `SwiftFormer`、`SwinTransformer`、`SwinTransformerv2_backbone`、`TaylorFormer`、`TinyViT`、`TransNeXt`、`TransXNet`、`TTT`
- **模組**: `UIB`、`UNetv2`、`UniConvNet`、`UniFormer`、`upsample_anything`、`V2M`、`vajra`、`VAN`
- **模組**: `VanillaNet`、`VGG_backbone`、`vHeat`、`vHeat_modular`、`vHeat_MoE`、`WaveFormer`、`wtconv/util/wavelet`、`wtconv/wtconv2d`
- **模組**: `WTConv`、`WTConvNeXt`
