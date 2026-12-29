# Third-Party Licenses

本清單區分模型設計參考、整合的原始碼及安裝時取得的套件。上游倉庫的授權標示供追溯來源，不能直接推定每個移植檔案、資料集或權重的授權。原始檔頭及各發行版中的 LICENSE、NOTICE 和第三方條款應一併查閱。

**散布前需核對**　`FasterViT.py`、`FasterViT_AttnRes.py`、`GCViT.py`、`GSPN.py` 有 NVIDIA 的使用、複製及散布限制。此專案的 [LICENSE](LICENSE) 不取代這些聲明。下方「待核對」表示現有資料不足以確定本地版本的條款。

[模型任務索引](ultralytics/cfg/models/README.md) · [Ultra 移植對照](ultralytics/cfg/models/PORTS.md) · [安裝依賴](requirements.txt)

---

## 基礎框架

### Ultralytics YOLOv8/YOLO11/YOLO26
- **來源**: https://github.com/ultralytics/ultralytics
- **授權**: AGPL-3.0
- **版本**: 8.4.6
- **用途**: 核心框架與 YOLOv8/v11 模型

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
- **授權**: CC BY 3.0（論文，實作授權待核對）
- **作者**: Zhen Wang, Longhua Ma
- **論文**: SYOLO: An Efficient Pedestrian Detection (IOP Conf. Series: Materials Science and Engineering, 2020)
- **說明**: 基於 YOLOv3 的輕量級行人檢測模型,使用 ShuffleNet 單元減少 67.3% FLOPs

### HEYDet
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

## 模型與模組的上游參考

表中的名稱連至上游專案。技術參考也包含重新實作的架構，確切版本與逐檔來源需對照原始碼。移植來源為本機 `ultralytics_ultra` 的 `6da972e`。

| 本機用途或系列 | 上游 | 上游標示或待核對事項 |
|---|---|---|
| 12、v12 | [sunsmarterjie/yolov12](https://github.com/sunsmarterjie/yolov12) | AGPL-3.0 |
| v13 | [iMoonLab/yolov13](https://github.com/iMoonLab/yolov13) | AGPL-3.0 |
| YOLOE 與開放詞彙模型 | [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe) | AGPL-3.0 |
| CLIP 文字及影像編碼 | [openai/CLIP](https://github.com/openai/CLIP) | MIT |
| SAM | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) | Apache-2.0 |
| SAM 2 | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) | Apache-2.0，另有 LICENSE_cctorch |
| FastSAM | [CASIA-LMC-Lab/FastSAM](https://github.com/CASIA-LMC-Lab/FastSAM) | AGPL-3.0 |
| ByteTrack、BoT-SORT | [FoundationVision/ByteTrack](https://github.com/FoundationVision/ByteTrack)、[NirAharon/BoT-SORT](https://github.com/NirAharon/BoT-SORT) | MIT |
| RTMO、RTMPose、RLE 姿態估計參考 | [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) | Apache-2.0 |
| DETR、Deformable DETR、Detectron2 | [facebookresearch/detr](https://github.com/facebookresearch/detr)、[fundamentalvision/Deformable-DETR](https://github.com/fundamentalvision/Deformable-DETR)、[facebookresearch/detectron2](https://github.com/facebookresearch/detectron2) | Apache-2.0 |
| RT-DETR、RT-DETRv4、DETRPose | [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR)、[AIMIA-PKU/RT-DETRv4](https://github.com/AIMIA-PKU/RT-DETRv4)、[SebastianJanampa/DETRPose](https://github.com/SebastianJanampa/DETRPose) | Apache-2.0 |
| HGNetv2 與 PaddleDetection | [PaddlePaddle/PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection) | Apache-2.0 |
| D-FINE 解碼器、D-FINE-seg | [Peterande/D-FINE](https://github.com/Peterande/D-FINE)、[ArgoHA/D-FINE-seg](https://github.com/ArgoHA/D-FINE-seg) | Apache-2.0 |
| DEIM 相關匹配與損失 | [Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM) | 上游 LICENSE，待逐檔核對 |
| LoopDVR 重複骨幹與解碼器 | [Intellindust-AI-Lab/LoopDVR](https://github.com/Intellindust-AI-Lab/LoopDVR) | Apache-2.0 |
| RiO-DETRv2 旋轉框 | [RicePasteM/RiO-DETRv2](https://github.com/RicePasteM/RiO-DETRv2) | AGPL-3.0 |
| EdgeCrafter、ECDet | [Intellindust-AI-Lab/EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter) | 上游 LICENSE.md，待核對 |
| GTR 模組 | [Intellindust-AI-Lab/GTR](https://github.com/Intellindust-AI-Lab/GTR) | MIT |
| DINOv3 骨幹 | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) | DINOv3 LICENSE.md，另核對權重條款 |
| RF-DETR 相關參考 | [roboflow/rf-detr](https://github.com/roboflow/rf-detr) | Apache-2.0 |
| CPUBone、NextViT 及 AttnRes 變體 | [altair199797/CPUBone](https://github.com/altair199797/CPUBone)、[bytedance/Next-ViT](https://github.com/bytedance/Next-ViT) | Apache-2.0，變體的新增部分另核對 |
| Attention Residuals 設計參考 | [MoonshotAI/Attention-Residuals](https://github.com/MoonshotAI/Attention-Residuals) | 本地實作的逐檔來源待核對 |
| FDConv、FreqFusion | [Linwei-Chen/FDConv](https://github.com/Linwei-Chen/FDConv)、[Linwei-Chen/FreqFusion](https://github.com/Linwei-Chen/FreqFusion) | Apache-2.0 |
| MogaNet、EfficientViT MIT 版 | [Westlake-AI/MogaNet](https://github.com/Westlake-AI/MogaNet)、[mit-han-lab/efficientvit](https://github.com/mit-han-lab/efficientvit) | Apache-2.0 |
| FasterNet | [JierunChen/FasterNet](https://github.com/JierunChen/FasterNet) | 本地 FasterNet.py 標示 MIT，其他版本待核對 |
| Swin、CSWin、FocalNet | [microsoft/Swin-Transformer](https://github.com/microsoft/Swin-Transformer)、[microsoft/CSWin-Transformer](https://github.com/microsoft/CSWin-Transformer)、[microsoft/FocalNet](https://github.com/microsoft/FocalNet) | MIT |
| RepVGG、InternImage、WTConv | [DingXiaoH/RepVGG](https://github.com/DingXiaoH/RepVGG)、[OpenGVLab/InternImage](https://github.com/OpenGVLab/InternImage)、[BGU-CS-VIL/WTConv](https://github.com/BGU-CS-VIL/WTConv) | MIT |
| ConvNeXt | [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt) | MIT |
| ConvNeXt V2 | [facebookresearch/ConvNeXt-V2](https://github.com/facebookresearch/ConvNeXt-V2) | 上游 LICENSE，待核對 |
| MobileViT、MobileOne、FastViT | [apple/ml-cvnets](https://github.com/apple/ml-cvnets)、[apple/ml-mobileone](https://github.com/apple/ml-mobileone)、[apple/ml-fastvit](https://github.com/apple/ml-fastvit) | 分別核對 Apple 各倉庫 LICENSE |
| GhostNet、VanillaNet 等 | [huawei-noah/Efficient-AI-Backbones](https://github.com/huawei-noah/Efficient-AI-Backbones) | 不同子專案分開核對 |
| GSPN、GCViT、FasterViT | [NVlabs/GSPN](https://github.com/NVlabs/GSPN)、[NVlabs/GCViT](https://github.com/NVlabs/GCViT)、[NVlabs/FasterViT](https://github.com/NVlabs/FasterViT) | NVIDIA 條款，見檔頭限制 |
| Mamba 架構參考 | [state-spaces/mamba](https://github.com/state-spaces/mamba) | Apache-2.0，Pro 的 PyTorch 變體另核對 |
| LoRA、選用的 PEFT 與量化 | [microsoft/LoRA](https://github.com/microsoft/LoRA)、[huggingface/peft](https://github.com/huggingface/peft)、[bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | 依序為 MIT、Apache-2.0、MIT |
| 選用的 FlashAttention | [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) | BSD-3-Clause |

[RT-DETRv4 模組](ultralytics/nn/rtdetrv4/) 包含多個來源，請保留檔案中的作者與修改聲明。[MASF-YOLO](ultralytics/cfg/models/masf-yolo/)、[YOLO-ULM](ultralytics/cfg/models/yolo-ulm/)、BinaryAttention、MicroViTv2、PKINetv2、RepNeXt、TTT、混合 MoE 的個別上游版本待核對。

## 安裝時取得的直接依賴

依據 [requirements.txt](requirements.txt) 及 Windows 測試環境的發行版中繼資料整理。版本為測試樣本。含原生函式庫的 wheel 可能附多份授權，實際使用以安裝版本的 LICENSE 與 dist-info 為準。

| 套件 | 樣本版本 | 授權摘要或查核位置 |
|---|---|---|
| [torch](https://pypi.org/project/torch/) | 2.14.0+cu130 | 多重授權，見 PyTorch 的 LICENSE 及二進位檔附錄 |
| [torchvision](https://pypi.org/project/torchvision/) | 0.29.0+cu130 | BSD |
| [numpy](https://pypi.org/project/numpy/) | 2.4.6 | BSD-3-Clause、0BSD、MIT、Zlib、CC0-1.0 |
| [scipy](https://pypi.org/project/scipy/) | 1.17.1 | BSD-3-Clause 及內含函式庫聲明 |
| [opencv-python](https://pypi.org/project/opencv-python/) | 5.0.0.93 | Apache-2.0 及隨附元件 |
| [pillow](https://pypi.org/project/pillow/) | 13.0.0 | MIT-CMU |
| [matplotlib](https://pypi.org/project/matplotlib/) | 3.11.2 | Matplotlib 授權條款 |
| [pandas](https://pypi.org/project/pandas/) | 3.1.2 | BSD-3-Clause |
| [seaborn](https://pypi.org/project/seaborn/) | 0.13.2 | BSD |
| [polars](https://pypi.org/project/polars/) | 2.2.0 | MIT 及隨附聲明 |
| [PyYAML](https://pypi.org/project/PyYAML/) | 6.0.5 | MIT |
| [requests](https://pypi.org/project/requests/) | 2.34.2 | Apache-2.0 |
| [psutil](https://pypi.org/project/psutil/) | 7.2.2 | BSD-3-Clause |
| [tqdm](https://pypi.org/project/tqdm/) | 4.70.2 | MPL-2.0 AND MIT |
| [ultralytics-thop](https://pypi.org/project/ultralytics-thop/) | 2.2.7 | AGPL-3.0 |
| [timm](https://pypi.org/project/timm/) | 0.6.13 | [Apache-2.0](https://github.com/huggingface/pytorch-image-models) |
| [einops](https://pypi.org/project/einops/) | 0.8.2 | MIT |
| [fairscale](https://pypi.org/project/fairscale/) | 0.4.13 | [BSD 類條款](https://github.com/facebookresearch/fairscale) |
| [fvcore](https://pypi.org/project/fvcore/) | 0.1.5.post20221221 | [Apache-2.0](https://github.com/facebookresearch/fvcore) |
| [antialiased-cnns](https://pypi.org/project/antialiased-cnns/) | 0.3 | [Adobe LICENSE.md](https://github.com/adobe/antialiased-cnns)，套件欄位未標明 |
| [torch-dct](https://pypi.org/project/torch-dct/) | 0.1.6 | MIT |
| [PyWavelets](https://pypi.org/project/PyWavelets/) | 1.9.0 | MIT AND BSD-3-Clause |
| [setuptools](https://pypi.org/project/setuptools/) | 80.10.2 | MIT |
| [pytorch-wavelets](https://pypi.org/project/pytorch-wavelets/) | 1.3.0 | [上游 LICENSE](https://github.com/fbcotter/pytorch_wavelets)，待核對 |
| [ttach](https://pypi.org/project/ttach/) | 0.0.3 | MIT |
| [ipdb](https://pypi.org/project/ipdb/) | 0.13.13 | BSD |

## 本機模組檔頭索引

以下按 [nn/modules](ultralytics/nn/modules/) 中 Python 檔的明文標示分組，省略副檔名及套件初始化檔。這份索引涵蓋整合程式與本地工具。「待核對」包含未標示、僅引用其他 LICENSE 或混合來源的檔案，並不表示可自由散布。

### Apache-2.0

- `DFFormer`、`iFormer`、`MetaFormer`、`MogaNet_backbone`、`PoolFormer`、`ResTv1`、`ResTv2`、`RevCol`
- `SPANet`、`UniRepLknet`

### MIT

- `CSWinTransformer`、`FasterNet`、`FlashInternImage`、`FocalNet`、`LWGANet`、`LWGANet_det`、`MLLA`、`MLLA_2`
- `MLLA_backbone`、`MLLABLock`、`PartialNet`、`PartialNet_modular`、`RepLKNet`、`RepVGG_backbone`、`SlabSwinTransformer`、`StripMLPNet`
- `SwinTransformer_backbone`、`SwinTransformer_Mona_backbone`、`UniNeXt`、`VanillaNet_backbone`、`ViTTT`

### NVIDIA 限制聲明

- `FasterViT`、`FasterViT_AttnRes`、`GCViT`、`GSPN`

### 含 Ultralytics AGPL-3.0 檔頭

- `activation`、`AFPN`、`block`、`conv`、`head`、`mafyolo`、`transformer`、`utils`

### 待核對

- `ADNet`、`AgentAttention`、`ALSSyolo`、`ARConv`、`ASFyolo`、`attention_blocks`、`AttnRes`、`bam`
- `biformer`、`BiFPN`、`BinaryAttention`、`C2fGhostModuleDynamicConv`、`CAS_ViT`、`catalog`、`CGA`、`common_utils_mbyolo`
- `ContextGuided`、`Conv2Former`、`ConViT`、`ConvNeXtV1`、`ConvNeXtv2`、`ConvNeXtV2_backbone`、`COSNet`、`CPA`
- `CPUBone_AttnRes`、`CSPHet`、`CSPPC`、`cstyolo`、`DA`、`damoyolo`、`dcnv3`、`DeBiFormer`
- `DecoupleNet`、`DFormerv2`、`DilatedReparam`、`DiT`、`DiverseBranch`、`DSAN`、`DSConv`、`DSConv_module`
- `DWR`、`DySample`、`DySnakeConv`、`EdgeViT`、`EffectiveSE`、`EfficientFormerV2`、`EfficientNet`、`EfficientNetV1_backbone`
- `EfficientNetV2`、`EfficientViM`、`EfficientViT_microsoft`、`EfficientViT_MIT`、`EMO`、`EMOv2`、`EMSC`、`EPSANet`
- `EVC`、`EViT`、`extra_heads`、`F2SoftHG`、`FaNet`、`FasterBlock`、`FasterNet_modular`、`FastViT`
- `FAT`、`FDAM`、`FDConv`、`FDConv_v2`、`FFANet`、`FocalModulation`、`FreqFusion`、`GhostNetv1`
- `GhostNetv2`、`GhostNetv3`、`GLNet`、`GreedyViG`、`GroupMixFormer`、`Haar`、`HAttention`、`HorNet`
- `HVI_CIDNet`、`hyperyolo`、`IAT`、`InceptionNext`、`iRMB`、`KAN`、`kan_convs/fast_kan_conv`、`kan_convs/kacn_conv`
- `kan_convs/kagn_conv`、`kan_convs/kaln_conv`、`kan_convs/kan_conv`、`kan_convs/moe_kan`、`KSFA`、`KW_ResNet`、`LAE`、`LAUDNet`
- `LCA`、`leyolo`、`LSKNet`、`LSNet`、`MALA`、`mamba_yolo`、`MambaNeXt`、`MambaOut`
- `MaxViT`、`MedFormer`、`MicroViTv2`、`MobileNetv1`、`MobileNetv2`、`MobileNetv3`、`MobileNetv4`、`mobileone`
- `MobileViGv2`、`MobileViTv1`、`MobileViTv2`、`moe/analysis`、`moe/experts`、`moe/hybrid`、`moe/loss`、`moe/modules`
- `moe/pruning`、`moe/routers`、`moe/utils`、`MogaNet`、`MogaNet_modular`、`MPViT`、`MSBlock`、`MSCAM`
- `MSDA`、`MSGDC`、`MSPANet`、`NextViT`、`NextViT_AttnRes`、`NFNet`、`ODConv`、`OREPA`
- `OREPA_2`、`OrthoNet`、`OverLoCK`、`OverLoCK_modular`、`ParameterNet`、`ParC_ConvNeXtV1`、`ParCNetV2`、`ParCNetV2_modular`
- `PKINet`、`PKINetv2`、`PolaFormer`、`ppyolo`、`pretrained_vit`、`PVTv2`、`QARepVGG`、`RAVLT`
- `RCSOSA`、`RDNet`、`RepNeXt`、`RepNeXt_AttnRes`、`REPVGGOREPA`、`repvit`、`RepViT_backbone`、`ResNet_backbone`
- `ResNet_MoE`、`Retinexformer`、`RetNet`、`RFAConv`、`RIDNet`、`RMT`、`RVB`、`SA_Net`
- `SAConv`、`SBCFormer`、`ScalableViT`、`SCConv`、`SEAM`、`SENetV1`、`SENetV2`、`SFSConv`
- `SGFormer`、`ShuffleNetV1`、`ShuffleNetV2`、`SHViT`、`SKConv`、`SlabPVTv2`、`SLaK`、`Slimneck`
- `Slimneckv2`、`SMT`、`StarNet`、`StarNet_backbone`、`StripNet`、`StripNet_modular`、`STViT`、`SVT`
- `SwiftFormer`、`SwinTransformer`、`SwinTransformerv2_backbone`、`TaylorFormer`、`TinyViT`、`TransNeXt`、`TransXNet`、`TTT`
- `UIB`、`UNetv2`、`UniConvNet`、`UniFormer`、`upsample_anything`、`V2M`、`vajra`、`VAN`
- `VanillaNet`、`VGG_backbone`、`vHeat`、`vHeat_modular`、`vHeat_MoE`、`WaveFormer`、`wtconv/util/wavelet`、`wtconv/wtconv2d`
- `WTConv`、`WTConvNeXt`
