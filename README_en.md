# ultralytics_pro - YOLO Model Collection

[繁體中文](README.md) | English

## User Guide

Supported versions and installation
- We recommend `ultralytics==8.4.6`.
- Install the additional dependencies with the following command.
  ```powershell
  python -m pip install -r requirements.txt
  python -m pip install -e . --no-deps
  ```
- For a DINOv3 backbone or H2ViT pretraining with a DINOv3 teacher, install the following extra. The backbone or teacher weights download on first use.
  ```powershell
  python -m pip install -e ".[dinov3]"
  ```

This project provides an expanded, organized collection of Ultralytics model configurations and examples. You can use them for local development or replace the model configurations in the installed `ultralytics` package under `site-packages` (for example, `C:\Users\USER\AppData\Local\Programs\Python\Python310\Lib\site-packages\ultralytics`).

> [!IMPORTANT]
> Before replacing the installed package, back up the original folder and check that your Python version and dependencies are compatible.

> [!TIP]
> ## Using YOLO_tools
> You can use the [YOLO_tools](https://github.com/Chriz122/YOLO_tools) toolbox to train models, process annotations, and evaluate results.

## Model Guide

### YOLOv3 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| --------------------------------------------------------------------- | -----------------------------------------------------------: | ---------------------------------------------- | --------------------- |
| `yolov3.yaml` | Standard YOLOv3 | Standard YOLOv3 | General object detection |
| `yolov3-spp.yaml` | Spatial pyramid pooling (SPP) in the head | Expands the receptive field and fuses features across scales to improve small-object detection | Small objects in complex scenes with a wide range of object sizes |
| `yolov3-tiny.yaml` | Simplified backbone and head (tiny structure) | Uses fewer parameters for faster inference at the cost of accuracy | Real-time inference on resource-constrained embedded devices |
| `yolov3-rtdetr.yaml` | RT-DETR head | Replaces the detection head with `RTDETRDecoder` for more stable localization and classification | Real-time detection with high accuracy requirements |
| `yolov3-spp-rtdetr.yaml` | Both SPP and RT-DETR head | Combines multi-scale fusion with improved decoding to locate small objects and refine box boundaries | Small objects that require precise localization |
| `yolov3-tiny-rtdetr.yaml` | tiny + RT-DETR head | Targets better localization and classification in a very small model | Improving accuracy on devices with tight resource limits |

### YOLOv4 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| --------------------------------------------------------------------------- | --------------------------------------------: | ---------------------------- | ------------------- |
| `yolov4-p5.yaml` / `yolov4-p6.yaml` / `yolov4-p7.yaml` | Feature pyramid output levels (P5/P6/P7 correspond to different pyramid layers) | Adapts detection to object size, with P7 suited to larger objects | General detection with variants for small, medium and large objects |
| `yolov4-csp-rtdetr.yaml` | CSP + RT-DETR head | Combines CSP efficiency with RT-DETR-like decoding | Real-time detection with high accuracy requirements |
| `yolov4-csp.yaml` | CSPDarknet (Scaling Cross Stage Partial Network) backbone/head | Reduces redundant computation to use parameters more efficiently and stabilize training | Balancing training and inference efficiency for large models |
| `yolov4-mish-rtdetr.yaml` | Mish activation + RT-DETR head | Improves accuracy, decoding and localization | Real-time detection with high accuracy requirements |
| `yolov4-mish.yaml` | Uses Mish activation (smoother than ReLU/Leaky ReLU) | Smooths gradients and improves feature representation in models that prioritize accuracy | Accuracy-sensitive applications with a larger compute budget |

### YOLOv5 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| ----------------------------------------------------------------------- | ---------------------------------------------------------- | -------------------------------------------------- | ------------------------------------ |
| `yolov5.yaml` | Standard YOLOv5 | Standard YOLOv5 | General object detection |
| `yolov5-p6.yaml` / `yolov5-p7.yaml` / `yolov5-old-p6.yaml` / `yolov5-old.yaml` / `yolov5-p2.yaml` / `yolov5-p34.yaml` | Feature pyramid output levels (corresponding to different pyramid layers) | Adapts detection to object size, with P7 suited to larger objects | General detection with variants for small, medium and large objects |
| `yolov5-PPLCNet.yaml` | PPLCNet (PaddlePaddle Lightweight Network) backbone | Lightweight PPLCNet feature extraction | Mobile and edge deployment |
| `yolov5-AIFI.yaml` | AIFI (Attention-based Intrascale Feature Interaction) backbone | Attention-guided feature extraction | Cluttered backgrounds or objects with fine details |
| `yolov5-AKConv.yaml` | AKConv (Adaptive Kernel Convolution) | Replaces standard convolutions to adapt to different object shapes and sizes | Small or irregularly shaped objects |
| `yolov5-BoT3.yaml` | BoT3 (Bottleneck Transformer) | Adds multi-head self-attention (MHSA) to the C3 block | Scenes where the surrounding context matters |
| `yolov5-CAConv.yaml` | CAConv (Coordinate Attention Convolution) | Uses coordinate attention to connect spatial positions with channel features | Precise localization against complex backgrounds |
| `yolov5-CARAFE.yaml` | CARAFE (Content-Aware ReAssembly of FEatures) | Uses CARAFE upsampling to recover fine details | Small objects and boundary refinement |
| `yolov5-CCFM.yaml` | CCFM (Cross-Channel Feature Fusion Module) | Combines information across channels and layers to produce richer features | Multiple objects against cluttered backgrounds |
| `yolov5-CNeB-neck.yaml` | CNeB-neck (Cross-Stage Network Block Neck) | Changes the neck to improve feature fusion or reduce computation | Balancing accuracy and efficiency |
| `yolov5-CoordAtt.yaml` | CoordAtt (Coordinate Attention) | Adds coordinate attention to C3 to capture direction and position | Small objects and tasks that depend on precise location |
| `yolov5-CPCA.yaml` | CPCA (Channel and Position Cross Attention) | Improves interaction between channel attention and positional attention | Improving accuracy in complex scenes |
| `yolov5-CrissCrossAttention.yaml` | Criss-Cross Attention | Strengthens spatial attention | Tasks that rely heavily on attention |
| `yolov5-D-LKAAttention.yaml` | D-LKA (Deformable Large Kernel Attention) | Combines a large receptive field with deformable attention for distant and irregularly shaped objects | Distant or irregularly shaped objects |
| `yolov5-DAttention.yaml` | DAttention (Dynamic Attention Module) backbone | Adjusts attention weights dynamically to reduce sensitivity to noise | Scenes with distracting backgrounds |
| `yolov5-DCNv2.yaml` | DCNv2 (Deformable Convolution v2) | Learns sampling positions that adapt to object shapes | Nonrigid or deformable objects |
| `yolov5-deconv.yaml` | Deconv (Deconvolution Upsampling) neck | Replaces `nn.Upsample` with a transposed convolution that learns how to upsample | Recovering fine details |
| `yolov5-Dyample.yaml` | Dyample (Dynamic Sampling) | Extracts local features adaptively for richer representations | Objects with complex structures |
| `yolov5-ECAAttention.yaml` | ECA (Efficient Channel Attention) | Adds lightweight channel attention to C3 at little extra cost | High-accuracy detection with lightweight models |
| `yolov5-EffectiveSE.yaml` | EffectiveSE (Improved SE Attention) | Reweights channels within C3 with little additional computation | Improving overall detection accuracy |
| `yolov5-GAMAttention.yaml` | GAMAttention (Global Attention Module) backbone | Strengthens global attention | Tasks that rely heavily on attention |
| `yolov5-goldyolo.yaml` | Gold-YOLO (combined optimizations) | Combines several optimizations to improve the balance between average precision and speed | Improving overall model performance |
| `yolov5-hornet-backbone.yaml` / `yolov5-hornet-neck.yaml` | HorNet backbone with recursive gated convolutions | Uses `HorNet` blocks in the backbone or neck to improve efficiency and performance | Tasks that require high accuracy |
| `yolov5-ihp.yaml` | IHP (Independent Hierarchy Pyramid) Neck | Replaces FPN/PAN with IHP to reduce conflicts when combining features across scales | Real-time detection and lightweight applications |
| `yolov5-l-mobilenetv3s.yaml` / `yolov5-Lite-*` | MobileNet / Lite series backbone/variant | Keeps computation low for deployment on limited hardware | Mobile and edge deployment |
| `yolov5-LeakyReLU.yaml` / `yolov5-LeakyReLU-pose.yaml` / `yolov5-LeakyReLU-seg.yaml` | LeakyReLU | Compare activation functions with detection, pose or segmentation heads | Defect locations, landmarks and contours |
| `yolov5-mobile3s.yaml` / `yolov5-mobilev3l.yaml` | MobileNetv3 backbone/variant | Keeps computation low for deployment on limited hardware | Mobile and edge deployment |
| `yolov5-mobileone-backbone.yaml` / `yolov5-MobileOne-Lite-g.yaml` / `yolov5-MobileOne.yaml` | MobileOne series backbone/variant | Keeps computation low for deployment on limited hardware | Mobile and edge deployment |
| `yolov5-ODConvNext.yaml` | ODConvNext (Dynamic Convolution Next) | Introduces `ODConv`, a dynamic convolution that learns across multiple dimensions | Tasks that require complex feature representations |
| `yolov5-RepVGG.yaml` / `yolov5-RepVGG-A1-backbone.yaml` | RepVGG (Re-parameterized VGG) | Trains multiple branches and fuses them into a single convolution for efficient inference | Balancing training accuracy and inference efficiency |
| `yolov5-rtdetr.yaml` | RT-DETR head | Replaces the detection head with `RTDETRDecoder` for more stable localization and classification | Real-time detection with high accuracy requirements |
| `yolov5-scal-zoom.yaml` | scale/zoom augmentation or multi-scale strategy | Improves robustness to changes in object size | Datasets with objects at different scales |
| `yolov5-SEAttention.yaml` | SEAttention (Squeeze-and-Excitation Attention) backbone | Strengthens squeeze-and-excitation attention | Tasks that rely heavily on attention |
| `yolov5-SegNextAttention.yaml` | SegNeXt spatial attention | Combine multi-scale spatial features in the detector | Small objects in cluttered scenes |
| `yolov5-ShuffleAttention.yaml` / `yolov5-Shufflenetv2.yaml` | ShuffleNetV2 / ShuffleAttention backbone | Strengthens both channel and spatial attention | Tasks that rely heavily on attention |
| `yolov5-SimSPPF.yaml` | SimSPPF (Simple SPPF) backbone | Simplified SPPF module | Efficient feature extraction |
| `yolov5-SKAttention.yaml` | SKAttention (Selective Kernel Attention) backbone | Improves selective kernel attention | Objects that vary widely in size and shape |
| `yolov5-sn2.yaml` | SN² architecture | Combines multi-scale feature fusion with efficient convolutions to detect small objects in complex scenes | Small objects in crowded scenes with varying scales and complex backgrounds |
| `yolov5-SPPCSPC.yaml` | SPPCSPC (SPP + CSP variant) backbone | Combines SPP and CSP to pool and represent features at multiple scales | Small-object detection and stable feature representations |
| `yolov5-transformer.yaml` | Transformer module | Adds a `TransformerBlock` at the end of the backbone to capture global context | Long-range dependencies and complex scenes |
| `yolov5-TripletAttention.yaml` | TripletAttention backbone | Enhances triplet attention mechanism | Tasks that rely heavily on attention |
| `yolov5-VanillaNet.yaml` | VanillaNet (Minimalist Network) | Uses `VanillaNet` to simplify the backbone | Models that need to be easy to deploy and debug |

### YOLOv6 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| ------------------------------------------------------------------------------------------ | ---------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------ |
| `yolov6.yaml` | Standard YOLOv6 | Standard YOLOv6 | General object detection |
| `yolov6-3.0-p2.yaml` / `yolov6-3.0-p34.yaml` / `yolov6-3.0-p6.yaml` / `yolov6-3.0-p7.yaml` | Feature pyramid output levels (P2/P34/P6/P7 correspond to different pyramid layers) | Adapts detection to object size, with P7 suited to larger objects | General detection with variants for small, medium and large objects |
| `yolov6-3.0-rtdetr.yaml` / `yolov6-4.0-rtdetr.yaml` | RT-DETR head | Replaces the detection head with `RTDETRDecoder` for more stable localization and classification | Real-time detection with high accuracy requirements |
| `yolov6-4.0-CPCA.yaml` | CPCA (Channel and Position Cross Attention) | Improves interaction between channel attention and positional attention | Improving accuracy in complex scenes |
| `yolov6-4.0-CrissCrossAttention.yaml` | Criss-Cross Attention | Strengthens spatial attention | Tasks that rely heavily on attention |
| `yolov6-4.0-D-LKAAttention.yaml` | D-LKA (Deformable Large Kernel Attention) | Combines a large receptive field with deformable attention for distant and irregularly shaped objects | Distant or irregularly shaped objects |
| `yolov6-4.0-DAttention.yaml` | DAttention (Dynamic Attention Module) backbone | Adjusts attention weights dynamically to reduce sensitivity to noise | Scenes with distracting backgrounds |
| `yolov6-4.0-GAMAttention.yaml` | GAMAttention (Global Attention Module) backbone | Strengthens global attention | Tasks that rely heavily on attention |
| `yolov6-4.0-SEAttention.yaml` | SEAttention (Squeeze-and-Excitation Attention) backbone | Strengthens squeeze-and-excitation attention | Tasks that rely heavily on attention |
| `yolov6-4.0-SegNextAttention-obb.yaml` | SegNeXt Attention + Rotated Box (OBB) | Combines SegNeXt attention with oriented bounding box prediction to detect rotated objects | Rotated objects in remote sensing imagery |
| `yolov6-4.0-ShuffleAttention-obb.yaml` | ShuffleAttention backbone + Rotated Box (OBB) | Strengthens both channel and spatial attention | Tasks that rely heavily on attention |
| `yolov6-4.0-SKAttention-obb.yaml` | SKAttention + Rotated Box (OBB) | Multi-scale kernel attention combined with rotated box prediction | Rotated objects at multiple scales |
| `yolov6-4.0-TripletAttention-obb.yaml` | TripletAttention backbone + Rotated Box (OBB) | Enhances triplet attention mechanism | Tasks that rely heavily on attention |

### YOLOv7 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| ----------------------------------------------------------------------- | ---------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------ |
| `yolov7.yaml` / `yolov7-x.yaml` / `yolov7-w6.yaml` /  `yolov7-tiny.yaml` / `yolov7-tiny-silu.yaml` / `yolov7-e6e.yaml` / `yolov7-e6.yaml` / `yolov7-d6.yaml` | Standard YOLOv7 | Standard YOLOv7 | General detection with variants for small, medium and large objects |
| `yolov7-af-i.yaml` | AF-I (Lightweight Module) | Reduces the parameter count while retaining the ability to represent complex features | Mobile and edge deployment |
| `yolov7-af.yaml` | AF (Lightweight Module) | Reduces the parameter count while retaining the ability to represent complex features | Mobile and edge deployment |
| `yolov7-C3C2-CPCA.yaml` / `yolov7-C3C2-CPCA-u6.yaml` | C3C2 Module (C3 variant, cross-stage design) | Improves how features flow through the network and combine across layers | Improving accuracy in medium-sized models |
| `yolov7-C3C2-CrissCrossAttention.yaml` / `yolov7-C3C2-CrissCrossAttention-u6.yaml` | Integrates Criss-Cross Attention in C3C2 architecture | Strengthens spatial attention | Tasks that rely heavily on attention |
| `yolov7-C3C2-GAMAttention.yaml` / `yolov7-C3C2-GAMAttention-u6.yaml` | Integrates GAMAttention (Global Attention Module) backbone in C3C2 architecture | Strengthens global attention | Tasks that rely heavily on attention |
| `yolov7-C3C2-RepVGG.yaml` / `yolov7-C3C2-RepVGG-u6.yaml` | Integrates RepVGG (Re-parameterized VGG) module in C3C2 architecture | Trains multiple branches and fuses them into a single convolution for efficient inference | Balancing training accuracy and inference efficiency |
| `yolov7-C3C2-ResNet.yaml` / `yolov7-C3C2-ResNet-u6.yaml` | Integrates ResNet module in C3C2 architecture | Tailors attention to the task | Task-specific tuning for small objects or complex backgrounds |
| `yolov7-C3C2-SegNextAttention.yaml` / `yolov7-C3C2-SegNextAttention-u6.yaml` | SegNeXt spatial attention | Combine multi-scale spatial features in the detector | Small objects in cluttered scenes |
| `yolov7-C3C2.yaml` / `yolov7-C3C2-u6.yaml` | C3C2 Module (C3 variant, cross-stage design) | Improves how features flow through the network and combine across layers | Improving accuracy in medium-sized models |
| `yolov7-DCNv2.yaml` / `yolov7-DCNv2-u6.yaml` | DCNv2 (Deformable Convolution v2) | Learns sampling positions that adapt to object shapes | Nonrigid or deformable objects |
| `yolov7-goldyolo.yaml` / `yolov7-goldyolo-u6.yaml` / `yolov7-goldyolo-simple.yaml` | Gold-YOLO (combined optimizations) | Combines several optimizations to improve the balance between average precision and speed | Improving overall model performance |
| `yolov7-MobileOne.yaml` / `yolov7-MobileOne-u6.yaml` / `yolov7-tiny-MobileOne.yaml` | MobileOne lightweight backbone | Optimizes inference speed for phones and embedded devices | Mobile and edge devices |
| `yolov7-RepNCSPELAN.yaml` / `yolov7-RepNCSPELAN-u6.yaml` | RepNCSPELAN (Composite Module) backbone | Combines reparameterization with an NCSPELAN-style design | Balancing feature learning during training with efficient inference |
| `yolov7-rtdetr.yaml` / `yolov7-rtdetr-u6.yaml` | RT-DETR head | Replaces the detection head with `RTDETRDecoder` for more stable localization and classification | Real-time detection with high accuracy requirements |
| `yolov7-simple.yaml` | Simplified YOLOv7 | Reduces the parameter count and computation for faster inference | Very low latency inference |
| `yolov7-tiny-AKConv.yaml` | AKConv (Adaptive Kernel Convolution) | Replaces standard convolutions to adapt to different object shapes and sizes | Small or irregularly shaped objects |
| `yolov7-tiny-goldyolo-simple.yaml` | Gold-YOLO (combined optimizations) | Combines several optimizations to improve the balance between average precision and speed | Improving overall model performance |
| `yolov7-tiny-goldyolo.yaml` | Gold-YOLO (combined optimizations) | Combines several optimizations to improve the balance between average precision and speed | Improving overall model performance |
| `yolov7-tiny-MobileNetv3.yaml` | MobileNetv3 lightweight backbone | Uses a lightweight design for mobile and embedded devices | Mobile and edge devices |
| `yolov7-tiny-PPLCNet.yaml` | PPLCNet (PaddlePaddle Lightweight Network) backbone | Lightweight PPLCNet feature extraction | Mobile and edge deployment |
| `yolov7-tiny-RepNCSPELAN.yaml` | RepNCSPELAN (Composite Module) backbone | Combines reparameterization with an NCSPELAN-style design | Balancing feature learning during training with efficient inference |
| `yolov7-tiny-rtdetr.yaml` | RT-DETR head | Replaces the detection head with `RTDETRDecoder` for more stable localization and classification | Real-time detection with high accuracy requirements |
| `yolov7-tiny-simple.yaml` | Simplified YOLOv7-tiny | Reduces the parameter count and computation for faster inference | Very low latency inference |
| `yolov7-tiny-sn2.yaml` | SN² architecture | Combines multi-scale feature fusion with efficient convolutions to detect small objects in complex scenes | Small objects in crowded scenes with varying scales and complex backgrounds |
| `yolov7-u6.yaml` | YOLOv7-u6 (Large Scale Input) | Supports high-resolution inputs to improve small-object detection | Small objects in high-resolution images |

### YOLOv8 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------: | --------------------------------- | ----------------- |
| `yolov8.yaml` | Standard YOLOv8 | Standard YOLOv8 | General object detection |
| `yoloe-v8.yaml` | YOLOEDetect head | Open-vocabulary object detection model | General and open-vocabulary object detection |
| `yolov8-cls-resnet101.yaml` / `yolov8-cls-resnet50.yaml` / `yolov8-cls.yaml` | ResNet101/50 backbone | Enhances feature extraction for classification tasks | Image classification |
| `yolov8-rtdetr.yaml` | RT-DETR head | Replaces the detection head with `RTDETRDecoder` for more stable localization and classification | Real-time detection with high accuracy requirements |
| `yolov8-AIFI.yaml` | AIFI | Exchange information within a feature level using attention | Occluded objects and cluttered backgrounds |
| `yolov8-AKConv.yaml` | AKConv (Adaptive Kernel Convolution) | Replaces standard convolutions to adapt to different object shapes and sizes | Small or irregularly shaped objects |
| `yolov8-BoT3.yaml` | BoT3 (Bottleneck Transformer) | Adds multi-head self-attention (MHSA) to C2f | Scenes where the surrounding context matters |
| `yolov8-C2f-DAttention.yaml` | C2f + DAttention backbone | Combines C2f with dynamic attention mechanism | Tasks that rely heavily on attention |
| `yolov8-C2f-DRB.yaml` | C2f + DRB (Dynamic Residual Block) backbone | Combines C2f with dynamic residual block | Tasks that require flexible feature extraction |
| `yolov8-C2f-EMBC.yaml` | C2f + EMBC (Efficient Multi-Branch Convolution) backbone | Combines C2f with efficient multi-branch convolution | Efficient feature extraction |
| `yolov8-C2f-EMSC.yaml` | C2f + EMSC (Efficient Multi-Scale Convolution) backbone | Combines C2f with efficient multi-scale convolution | Multi-scale feature extraction |
| `yolov8-C2f-EMSCP.yaml` | C2f + EMSCP (Efficient Multi-Branch and Multi-Scale Convolution and Pooling) backbone | Combines C2f with efficient multi-scale convolution and pooling | Multi-scale feature extraction |
| `yolov8-C2f-FasterBlock.yaml` | C2f + FasterBlock backbone | Combines C2f with FasterBlock | Efficient feature extraction |
| `yolov8-C2f-GhostModule-DynamicConv.yaml` | C2f + GhostModule + DynamicConv backbone | Combines C2f, GhostModule, and Dynamic Convolution | Mobile and edge deployment |
| `yolov8-C2f-MSBlockv2.yaml` | C2f + MSBlockv2 backbone | Combines C2f with MSBlockv2 | Multi-scale feature extraction |
| `yolov8-C2f-OREPA.yaml` | C2f + OREPA (Optimized Re-parameterization) backbone | Combines C2f with OREPA | Joint optimization of training and deployment |
| `yolov8-C2f-REPVGGOREPA.yaml` | C2f + RepVGG + OREPA backbone | Combines C2f, RepVGG, and OREPA | Joint optimization of training and deployment |
| `yolov8-C2f-RetBlock.yaml` | C2f + RetBlock backbone | Combines C2f with RetBlock | Efficient feature extraction |
| `yolov8-C2f-RVB-EMA.yaml` | C2f + RVB (RepVGG Module) + EMA backbone | Combines C2f, RVB, and EMA | Joint optimization of training and deployment |
| `yolov8-C2f-RVB.yaml` | C2f + RVB (RepVGG Module) backbone | Combines C2f with RVB | Efficient feature extraction |
| `yolov8-C2f-Star-CAA.yaml` | C2f + Star-CAA (Criss-Cross Attention) backbone | Combines C2f with Criss-Cross Attention | Tasks that rely heavily on attention |
| `yolov8-C2f-StarNet.yaml` | C2f + StarNet backbone | Combines C2f with StarNet | Tasks that rely heavily on attention |
| `yolov8-C2f-UniRepLKNetBlock.yaml` | C2f + UniRepLKNetBlock backbone | Combines C2f with UniRepLKNetBlock | Efficient feature extraction |
| `yolov8-CAConv.yaml` | CAConv (Coordinate Attention Convolution) | Uses coordinate attention to connect spatial positions with channel features | Precise localization against complex backgrounds |
| `yolov8-ChannelAggregationFFN.yaml` | ChannelAggregationFFN backbone | Uses MogaNet’s ChannelAggregationFFN to aggregate features and exchange information across channels efficiently | High-performance detection in complex scenes |
| `yolov8-CNeB-neck.yaml` | CNeB-neck (Cross-Stage Network Block) neck | Changes the neck to improve feature fusion or reduce computation | Balancing accuracy and efficiency |
| `yolov8-CoordAtt.yaml` | CoordAtt (Coordinate Attention) | Adds coordinate attention to C2f to capture direction and position | Small objects and tasks that depend on precise location |
| `yolov8-CPAarch.yaml` | CPAarch (Channel and Position Attention Architecture) backbone | Combines channel and position attention mechanisms | Tasks that rely heavily on attention |
| `yolov8-CPCA.yaml` | CPCA (Channel and Position Cross Attention) | Improves interaction between channel attention and positional attention | Improving accuracy in complex scenes |
| `yolov8-CrissCrossAttention.yaml` | Criss-Cross Attention | Strengthens spatial attention | Tasks that rely heavily on attention |
| `yolov8-D-LKAAttention.yaml` | D-LKA (Deformable Large Kernel Attention) | Combines a large receptive field with deformable attention for distant and irregularly shaped objects | Distant or irregularly shaped objects |
| `yolov8-DAttention.yaml` | DAttention (Dynamic Attention Module) backbone | Adjusts attention weights dynamically to reduce sensitivity to noise | Scenes with distracting backgrounds |
| `yolov8-DCNv2.yaml` | DCNv2 (Deformable Convolution v2) | Learns sampling positions that adapt to object shapes | Nonrigid or deformable objects |
| `yolov8-deconv.yaml` | Deconv (Deconvolution Upsampling) neck | Replaces `nn.Upsample` with a transposed convolution that learns how to upsample | Recovering fine details |
| `yolov8-DiT-C2f-UIB-FMDI.yaml` | DiT + C2f + UIB (Unified Interaction block) + FMDI (Feature Multi-Dimension Interaction) backbone | Combines multiple modules to learn richer features | Tasks that require high accuracy |
| `yolov8-ECAAttention.yaml` | ECAAttention (Efficient Channel Attention) backbone | Efficient channel attention mechanism | Tasks that rely heavily on attention |
| `yolov8-EffectiveSE.yaml` | EffectiveSE (Improved SE Attention) | Reweights channels within C3 with little additional computation | Improving overall detection accuracy |
| `yolov8-Extend.yaml` | Extend（YOLOv8-Extend Improved Architecture） | Combines GSConv, BiFPN, CBAM and lightweight blocks to fuse features across scales and detect small objects | Small objects in complex scenes |
| `yolov8-Faster-Block-CGLU.yaml` | Faster-Block + CGLU (Convolutional Gated Linear Unit) backbone | Combines Faster-Block with CGLU | Efficient feature extraction |
| `yolov8-Faster-EMA.yaml` | Faster-EMA (Exponential Moving Average) backbone | Combines Faster-Block with EMA | Joint optimization of training and deployment |
| `yolov8-FasterNet.yaml` | FasterNet (High-efficiency backbone) | Improves feature flow and inference efficiency | Mobile and edge devices |
| `yolov8-GAMAttention.yaml` | GAMAttention (Global Attention Module) backbone | Strengthens global attention | Tasks that rely heavily on attention |
| `yolov8-goldyolo.yaml` | Gold-YOLO (combined optimizations) | Combines several optimizations to improve the balance between average precision and speed | Improving overall model performance |
| `yolov8-hornet-backbone.yaml` | Hornet (Recursive Gated Convolution) backbone | Uses `HorNet` blocks in the backbone or neck to improve efficiency and performance | Tasks that require high accuracy |
| `yolov8-hornet-neck.yaml` | Hornet neck | Improves feature fusion in the neck | Tasks that rely on feature fusion |
| `yolov8-HWD.yaml` | HWD (Hierarchical Weight Decomposition) backbone | Feature extraction with hierarchical weight decomposition | Efficient feature extraction |
| `yolov8-l-mobilenetv3s.yaml` | Lite MobileNetv3s backbone | Lightweight MobileNetv3s feature extraction | Mobile and edge deployment |
| `yolov8-LCDConv.yaml` | LCDConv (Lightweight Context Decomposition Convolution) backbone | Lightweight context decomposition convolution | Mobile and edge deployment |
| `yolov8-LeakyReLU.yaml` | Changes activation to LeakyReLU | Uses a more conservative activation function that can help training converge on some datasets | Tuning training stability for a particular dataset |
| `yolov8-Lite-c.yaml` | Lite-c (Lightweight Variant) backbone | Lightweight variant | Mobile and edge deployment |
| `yolov8-Lite-g.yaml` | Lite-g (Lightweight Variant with Ghost Module) backbone | Lightweight variant combined with Ghost module | Mobile and edge deployment |
| `yolov8-Lite-s.yaml` | Lite-s (Lightweight Small Variant) backbone | Lightweight small variant | Mobile and edge deployment |
| `yolov8-MHSA.yaml` | MHSA (Multi-Head Self-Attention) backbone | Enhances multi-head self-attention mechanism | Tasks that rely heavily on attention |
| `yolov8-MLA.yaml` | MLA (Mixed Local Attention module) | Adds mixed local channel attention (MLA) to the YOLOv8 backbone to capture channel information and local spatial details for small objects | Small-object detection in complex scenes |
| `yolov8-mobile3s.yaml` | Mobile3s backbone | Lightweight MobileNetv3 feature extraction | Mobile and edge deployment |
| `yolov8-mobileone-backbone.yaml` | MobileOne backbone | Lightweight MobileOne feature extraction | Mobile and edge deployment |
| `yolov8-MobileOne.yaml` | MobileOne neck | Improves feature fusion in the neck | Tasks that rely on feature fusion |
| `yolov8-mobilev3l.yaml` | MobileV3-Large backbone | Lightweight MobileNetv3 Large feature extraction | Mobile and edge deployment |
| `yolov8-MogaNet.yaml` | MogaNet module | Uses MogaNet’s channel aggregation in the YOLOv8 backbone to exchange information efficiently across channels | Fast, lightweight object detection |
| `yolov8-MSFM.yaml` | MSFM (Multi-Scale Feature Module) backbone | Strengthens features at multiple scales | Multi-scale feature extraction |
| `yolov8-MultiOrderGatedAggregation.yaml` | Multi-Order Gated Aggregation module | Uses multi-order gated aggregation to model interactions between channels and spatial features | Fine-grained detection in complex scenes |
| `yolov8-ODConvNext.yaml` | ODConvNext (Dynamic Convolution Next) | Introduces `ODConv`, a dynamic convolution that learns across multiple dimensions | Tasks that require complex feature representations |
| `yolov8-p2.yaml`、`yolov8-p34.yaml`、`yolov8-p6.yaml`、 `yolov8-p7.yaml` | Feature pyramid output levels (P2/P34/P6/P7 correspond to different pyramid layers) | Adapts detection to object size, with P7 suited to larger objects | General detection with variants for small, medium and large objects |
| `yolov8-PPLCNet.yaml` | PPLCNet (PaddlePaddle Lightweight Network) backbone | Lightweight PPLCNet feature extraction | Mobile and edge deployment |
| `yolov8-RepNCSPELAN.yaml` / `yolov8-RepNCSPELAN-pose.yaml` / `yolov8-RepNCSPELAN-seg.yaml` | RepNCSPELAN | Compare detection, pose and instance segmentation on a shared backbone design | Locating pedestrians, joints and individual silhouettes |
| `yolov8-RepVGG-A1-backbone.yaml` | RepVGG-A1 backbone | Lightweight RepVGG-A1 feature extraction | Mobile and edge deployment |
| `yolov8-RepVGG.yaml` | RepVGG (Re-parameterized VGG) | Trains multiple branches and fuses them into a single convolution for efficient inference | Balancing training accuracy and inference efficiency |
| `yolov8-RepViTBlock.yaml` | RepViTBlock backbone | Combines Rep and ViT feature extraction | Efficient feature extraction |
| `yolov8-SEAttention.yaml` | SEAttention (Squeeze-and-Excitation Attention) backbone | Strengthens squeeze-and-excitation attention | Tasks that rely heavily on attention |
| `yolov8-SegNextAttention.yaml` / `yolov8-SegNextAttention-seg.yaml` | SegNeXt spatial attention | Select a detection or instance segmentation head according to the labels | Locating small objects and tracing their outlines |
| `yolov8-ShuffleAttention.yaml` | ShuffleAttention backbone | Strengthens both channel and spatial attention | Tasks that rely heavily on attention |
| `yolov8-Shufflenetv2.yaml` | ShuffleNetv2 backbone | Lightweight ShuffleNetv2 feature extraction | Mobile and edge deployment |
| `yolov8-SimAM.yaml` | SimAM (Simple Attention Module) backbone | Simplified attention module | Tasks that rely heavily on attention |
| `yolov8-SimSPPF.yaml` | SimSPPF (Simple SPPF) backbone | Simplified SPPF module | Efficient feature extraction |
| `yolov8-SKAttention.yaml` | SKAttention (Selective Kernel Attention) backbone | Improves selective kernel attention | Objects that vary widely in size and shape |
| `yolov8-sn2.yaml` | SN² architecture | Combines multi-scale feature fusion with efficient convolutions to detect small objects in complex scenes | Small objects in crowded scenes with varying scales and complex backgrounds |
| `yolov8-SPDConv.yaml` | SPDConv (Spatially Pooled Convolution) backbone | Enhances spatially pooled convolution feature extraction | Efficient feature extraction |
| `yolov8-SPPCSPC.yaml` | SPPCSPC (SPP + CSP variant) backbone | Combines SPP and CSP to pool and represent features at multiple scales | Small-object detection and stable feature representations |
| `yolov8-StripNet-sn2.yaml` | StripNet-sn2 (Strip Backbone Network) | Uses strip convolutions to reduce computation and improve multi-scale fusion for small-object detection | Small objects and varied object sizes on mobile devices |
| `yolov8-SwinTransformer.yaml` | Swin Transformer backbone | Uses a Transformer to capture local and global features | Tasks that depend on the surrounding context |
| `yolov8-TripletAttention.yaml` | TripletAttention backbone | Enhances triplet attention mechanism | Tasks that rely heavily on attention |
| `yolov8-VanillaNet.yaml` | VanillaNet (Minimalist Network) | Uses `VanillaNet` to simplify the backbone | Models that need to be easy to deploy and debug |
| `yolov8-C2f-UIB-seg.yaml` | C2f + UIB (Unified Instance Boundary) segmentation module | Combines C2f with a UIB segmentation branch in YOLOv8 to refine instance masks and their boundaries | Fine-grained instance segmentation and boundary prediction |
| `yolov8-MobileViT-seg.yaml` | MobileViT (lightweight backbone network) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov8-ghost.yaml` / `yolov8-ghost-p2.yaml` / `yolov8-ghost-p6.yaml` | Ghost modules with P2 / P6 variants | Generate features with fewer convolutions and vary the output levels by object size | Edge devices, distant pedestrians or large vehicles |
| `yolov8-BlockAttnRes.yaml` / `yolov8-FBAttnRes.yaml` | Attention Residuals | Mix features from different stages with attention | Comparing miss rates in cluttered or occluded scenes |

### YOLOv9 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| ------------------------------------------------ | ---------------------------------------------------------------------: | ----------------------------------------- | -------------------------------------- |
| `yolov9*.yaml` / `gelan*.yaml` | Standard YOLOv9 | Standard YOLOv9 | General object detection |
| `gelan-c-AKConv.yaml` | AKConv (Adaptive Kernel Convolution) | Replaces standard convolutions to adapt to different object shapes and sizes | Small or irregularly shaped objects |
| `gelan-c-DCNV3RepNCSPELAN4.yaml` | DCNv3 + RepNCSPELAN (Deformable Convolution + Re-parameterization/Composite Module) | Adapts to deformable objects while balancing training and inference costs | Nonrigid objects and complex shapes |
| `gelan-c-DualConv.yaml` | DualConv (Dual Path Convolution) | Improves how channel and spatial information are separated and recombined | Multi-scale detection against cluttered backgrounds |
| `gelan-c-FasterRepNCSPELAN.yaml` | FasterBlock + RepNCSPELAN | Speeds up inference while retaining feature quality | High-throughput inference with strict accuracy requirements |
| `gelan-c-OREPAN.yaml` | OREPA (Re-parameterized attention/fusion) | Learns rich features during training and simplifies inference | Joint optimization of training and deployment |
| `gelan-c-SCConv.yaml` / `gelan-c-SPDConv.yaml` | SCConv / SPDConv (Special Convolution Variants) | Improves local and multi-scale feature extraction | Objects that vary in scale and structure |
| `gelan-s-FasterRepNCSPELAN.yaml` | s-FasterBlock + RepNCSPELAN (Lightweight Version) | Keeps the model small while retaining feature quality | Lightweight models for mobile devices |
| `gelan-c-dpose.yaml` | dpose variant (with pose head) | Detects objects and estimates their poses in one pass | Human and animal pose estimation |
| `gelan-c-dseg.yaml` | dseg variant (with segmentation head) | Detects objects and predicts their instance masks in one pass | Instance segmentation |
| `gelan-MoE.yaml` | GELAN + MoE | Combine mixture-of-experts blocks with the Pro Detect head | Mixed product types and images from different sites |

### YOLOv10 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| ------------------------------------------------ | ---------------------------------------------------------------------: | ----------------------------------------- | -------------------------------------- |
| `yolov10*.yaml` | Standard YOLOv10 | Standard YOLOv10 | General object detection |
| `yolov10n-ADNet.yaml` | ADNet (Dedicated attention / decoder module) | Improves consistency between classification and localization | Accuracy-sensitive detection with speed constraints |
| `yolov10n-ADown.yaml` | ADown (Adaptive Downsampling Module) | Reduces computation for faster inference | Latency-sensitive applications |
| `yolov10n-AIFI.yaml` | AIFI | Exchange information within a feature level using attention | Occluded objects and cluttered backgrounds |
| `yolov10n-AirNet.yaml` | RestorationStem | Use a simplified image restoration module before feature extraction | Measuring the effect of noise and uneven lighting on detection |
| `yolov10n-ASF.yaml` / `yolov10n-ASFF.yaml` | ASF / ASFF (Attention Fusion Module) | Improves feature fusion and background suppression | Cluttered backgrounds and low-contrast images |
| `yolov10n-BiFormer.yaml` / `yolov10n-BiFPN.yaml` | BiFormer / BiFPN (Transformer-like / BiFPN) | Better context modeling and pyramid fusion | Tasks that need broad spatial context or multi-scale fusion |
| `yolov10n-C2f-CSPHet.yaml` | CSPHet (CSP + Heterogeneous Attention) | Enhances feature extraction and fusion | Objects of different sizes in complex scenes |
| `yolov10n-C2f-CSPPC.yaml` | CSPPC (CSP + Pixel Attention) | Improves pixel-level feature fusion | High-resolution output |
| `yolov10n-C2f-DLKA.yaml` | DLKA (Deep Deformable Attention) | Expands the receptive field to better detect distant and irregularly shaped objects | Distant or irregularly shaped objects |
| `yolov10n-C2f-DWRSeg.yaml` | C2f + DWRSeg | Extract features at different dilation rates with a v10Detect head | Objects spanning a wide range of sizes |
| `yolov10n-C2f-GhostModule.yaml` | GhostModule (Lightweight Module) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-C2f-iRMB.yaml` | iRMB (Enhanced Re-parameterization Module) | Learns richer feature representations | Tasks that require more detailed features |
| `yolov10n-C2f-MLLABlock.yaml` | MLLABlock (Multi-Level Lightweight Module) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-C2f-MSBlock.yaml` | MSBlock (Multi-Scale Feature Extraction Module) | Enhances multi-scale feature extraction | Objects of varying sizes against cluttered backgrounds |
| `yolov10n-C2f-ODConv.yaml` | ODConv (Deformable Convolution Module) | Expands the receptive field to better detect distant and irregularly shaped objects | Distant or irregularly shaped objects |
| `yolov10n-C2f-OREPA.yaml` | OREPA (Re-parameterization Module) | Learns rich features during training and simplifies inference | Optimizing the training and deployment workflow |
| `yolov10n-C2f-RepELAN-high.yaml` | RepELAN-high (Efficient Re-parameterization Module) | Learns richer feature representations | Tasks that require more detailed features |
| `yolov10n-C2f-RepELAN-low.yaml` | RepELAN-low (Lightweight Re-parameterization Module) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-C2f-SAConv.yaml` | SAConv (Spatial Attention Convolution) | Enhances spatial feature extraction | Objects of varying sizes against cluttered backgrounds |
| `yolov10n-C2f-ScConv.yaml` | ScConv (Spatial Convolution) | Improves spatial feature extraction | Objects of varying sizes against cluttered backgrounds |
| `yolov10n-C2f-SENetV1.yaml` | SENetV1 (Channel Attention Network V1) | Improves channel feature extraction | Objects of varying sizes against cluttered backgrounds |
| `yolov10n-C2f-SENetV2.yaml` | SENetV2 (Channel Attention Network V2) | Improves channel feature extraction | Objects of varying sizes against cluttered backgrounds |
| `yolov10n-C2f-Triple.yaml` | Triple (Multiple Feature Fusion Module) | Improves fusion across multiple feature sources | Objects of different sizes in complex scenes |
| `yolov10n-CCFM.yaml` | CCFM (Cross-Scale Feature Fusion Module) | Combines information across channels and layers to produce richer features | Multiple objects against cluttered backgrounds |
| `yolov10n-DAT.yaml` | DAT (Dual Attention Variant) | Improves feature fusion and background suppression | Cluttered backgrounds and low-contrast images |
| `yolov10n-DLKA.yaml` | DLKA (Large Kernel + Deformable Attention) | Expands the receptive field to better detect distant and irregularly shaped objects | Distant or irregularly shaped objects |
| `yolov10n-DynamicConv.yaml` | DynamicConv (Dynamic Convolution) | Adapts the convolution to local features | Tasks that require adaptive local features |
| `yolov10n-EVC.yaml` | EVC (Efficient Convolution) | Improves convolution efficiency | Compute-constrained applications |
| `yolov10n-FFA.yaml` | FFA (Feature Fusion Module) | Improves feature fusion and representation | Objects of different sizes in complex scenes |
| `yolov10n-FocalModulation.yaml` | FocalModulation | Improves feature extraction for key regions | Tasks that focus on specific regions of an image |
| `yolov10n-HAT.yaml` | HAT (Efficient Attention Module) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-HGNet-l.yaml` | HGNet-l (Lightweight High-Order Feature Network) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-HGNet-x.yaml` | HGNet-x (High-Order Feature Network) | Enhances feature extraction and fusion | Objects of different sizes in complex scenes |
| `yolov10n-IAT.yaml` | IAT (Image Attention Module) | Improves image feature extraction | Tasks that depend on distinctive image features |
| `yolov10n-iRMB.yaml` | iRMB (Lightweight Inverted Module) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-Light-HGNet-l.yaml` | Light-HGNet-l (Lightweight High-Order Feature Network) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-Light-HGNet-x.yaml` | Light-HGNet-x (Lightweight High-Order Feature Network) | Enhances feature extraction and fusion | Objects of different sizes in complex scenes |
| `yolov10n-LSKA.yaml` | LSKA (Lightweight Spatial Attention) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-MBformer.yaml` | MBformer (Lightweight Transformer) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-MultiSEAM.yaml` | MultiSEAM (Multi-Scale Adaptive Module) | Enhances multi-scale feature extraction | Objects of different sizes in complex scenes |
| `yolov10n-OREPA.yaml` | OREPA (Object Re-identification and Re-localization Module) | Improves object re-identification and re-localization capability | Object identification |
| `yolov10n-RCSOSA.yaml` | RCSOSA (Re-parameterized Cross-Attention Module) | Improves feature fusion and representation quality | Complex scenes that rely on cross-channel fusion |
| `yolov10n-RepGFPN.yaml` | RepGFPN (Re-parameterized Feature Pyramid Network) | Improves feature pyramid representation capability | Objects of different sizes in complex scenes |
| `yolov10n-RIDNet.yaml` | RIDNet (Lightweight Re-identification Network) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-SEAM.yaml` | SEAM (Adaptive Feature Fusion Module) | Improves feature fusion and representation | Objects of different sizes in complex scenes |
| `yolov10n-SENetV2.yaml` | SENetV2 (Improved SENet) | Improves feature extraction and fusion capability | Objects of different sizes in complex scenes |
| `yolov10n-SlimNeck.yaml` | SlimNeck (Lightweight Neck Network) | Reduces computation, improves speed | Latency-sensitive applications |
| `yolov10n-SPDConv.yaml` | SPDConv (Spatial Attention Convolution) | Improves convolution efficiency | Compute-constrained applications |
| `yolov10n-SPPELAN.yaml` | SPPELAN (Spatial Pixel-level Feature Fusion Module) | Enhances spatial pixel-level feature fusion | Objects of different sizes in complex scenes |

### YOLOv11 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| ------------------------------------------------ | ---------------------------------------------------------------------: | ----------------------------------------- | -------------------------------------- |
| `yolov11.yaml` | Standard YOLOv11 | Standard YOLOv11 | General object detection |
| `yoloe-v11.yaml` | YOLOEDetect head | Open-vocabulary object detection model | General and open-vocabulary object detection |
| `yolov11-RGBIR.yaml` | RGB + IR dual backbone | Fuse three visible and three infrared channels | Nighttime pedestrian detection and thermal imaging |
| `yolov11-cls-resnet18.yaml` | ResNet18 backbone | Enhances feature extraction for classification tasks | Image classification |
| `yolov11-ASF.yaml` | ASF (Adaptive Fusion/Attention) | Improves multi-scale fusion and background suppression | Small objects against cluttered backgrounds |
| `yolov11-BCN.yaml` | BCN (Bidirectional Convolutional Network) | Enhances feature extraction and fusion | Objects of varying sizes against cluttered backgrounds |
| `yolov11-BiFPN.yaml` | BiFPN (Bidirectional Feature Pyramid Network) | Enhances multi-scale feature fusion | Multi-scale object detection |
| `yolov11-C2PSA-Agent.yaml` | C2PSA + Agent Attention | Combine regional and global information through agent features | Multiple objects in cluttered scenes |
| `yolov11-C2PSA-CGA.yaml` | C2PSA (Channel-Position Self-Attention) combined with CGA (Channel Guided Attention) | Enhances channel and position interaction | Multiple objects against cluttered backgrounds |
| `yolov11-C2PSA-DAT.yaml` | C2PSA combined with DAT (Dual Attention Transformer) | Combines local and global attention to improve representation capability | Multiple objects against cluttered backgrounds |
| `yolov11-C2PSA-DiT-CCFM.yaml` / `yolov11-C2PSA-DiT.yaml` | C2PSA combined with DiT (Dual Transformer) (and CCFM (Cross-Channel Fusion Module)) | Enhances channel/position interaction, improves global context modeling capability | Multiple objects against cluttered backgrounds |
| `yolov11-C2PSA-KS.yaml` | C2PSA (Position-Sensitive Attention) combined with Kernel Selection (KS) module | Captures information at multiple receptive field sizes and strengthens spatial attention | Small objects in complex scenes with a wide range of object sizes |
| `yolov11-C2PSA-SENetV2-LightHGNetV2-l.yaml` / `yolov11-C2PSA-SENetV2-LightHGNetV2-l-CCFM.yaml` | C2PSA combined with SENetV2 and LightHGNetV2-l (Lightweight Backbone) (and CCFM (Cross-Channel Fusion Module)) | Lightweight design, enhances channel and position interaction | Lightweight models for mobile devices |
| `yolov11-C2PSA_HV_LCA.yaml` | C2PSA (Position-Sensitive Attention) + HV-LCA (Horizontal-Vertical Local Channel Attention) module | Improves sensitivity to orientation and fine details | Elongated objects and structured scenes |
| `yolov11-C2PSA_HV_LCA_DynamicTanh.yaml` / `yolov11-C2PSA_HV_LCA_DynamicTanh-CCFM.yaml` | C2PSA (Position-Sensitive Attention) + HV-LCA + DynamicTanh + CCFM | Improves nonlinear feature modeling and cross-channel fusion | Precise detection across multiple scales in complex scenes |
| `yolov11-C3k2-ConvNeXtV2Block-BiFPN.yaml` | C3k2 (New block) with ConvNeXtV2 Block and BiFPN | Improves representation flow and multi-scale fusion | Medium and large models that need richer features |
| `yolov11-C3K2-DiTBlock.yaml` | C3K2 with DiT Block (Dual Transformer Block) | Improves representation flow and global context modeling | Medium and large models that need richer features |
| `yolov11-C3k2-FasterBlock-OREPA-v10Detect.yaml` | C3k2 with FasterBlock and OREPA (Re-parameterized Attention) | Improves feature flow and inference efficiency | Medium and large models that need richer features |
| `yolov11-C3k2-MLLABlock-2-SlimNeck.yaml` / `yolov11-C3k2-MLLABlock-2.yaml` | C3k2 with MLLABlock-2 (and SlimNeck) | Improves feature flow and inference efficiency | Medium and large models that need richer features |
| `yolov11-C3k2-OREPA-backbone-v10Detect.yaml` / `yolov11-C3k2-OREPA-backbone.yaml` | C3k2 with OREPA backbone (Re-parameterized Attention) | Improves feature flow and inference efficiency | Medium and large models that need richer features |
| `yolov11-C3k2-UIB-CCFM.yaml` / `yolov11-C3k2-UIB-FMDI.yaml` / `yolov11-C3k2-UIB.yaml` | C3k2 with UIB (Unified Interaction Block) | Improves representation flow and channel/position interaction | Medium and large models that need richer features |
| `yolov11-C3k2-WTConv.yaml` | C3k2 with WTConv (Weighted Convolution) | Improves representation flow and fusion efficiency | Medium and large models that need richer features |
| `yolov11-CAFormer.yaml` | CAFormer (Channel Attention Transformer) | Combines channel attention and global context modeling | Multiple objects against cluttered backgrounds |
| `yolov11-CAS-ViT.yaml` | CAS-ViT (Channel Attention Sparse ViT) module | Enhances global context and channel interaction capabilities | Precise detection across multiple scales in complex scenes |
| `yolov11-CCFM.yaml` / `yolov11-CCFM-C2PSA-DAT.yaml` / `yolov11-CCFM-C2PSA-DAT-v10Detect.yaml` | CCFM combined with C2PSA / DAT etc. composite attention | Enhances channel/position interaction and cross-layer fusion | Multiple objects against cluttered backgrounds |
| `yolov11-Conv2Former.yaml` | ConvFormer (Convolution + Transformer Hybrid) | Combines local convolution and global attention | Multiple objects against cluttered backgrounds |
| `yolov11-ConvFormer.yaml` | ConvFormer (Convolution + Transformer Hybrid) | Combines local convolution and global attention | Multiple objects against cluttered backgrounds |
| `yolov11-ConViT.yaml` | ConViT module | Adds ConViT to YOLOv11, combining convolution and self-attention to capture local textures and global context | Multi-scale detection in complex scenes |
| `yolov11-ConvNeXt.yaml` / `yolov11-ConvNeXtv2.yaml` | ConvNeXt (V2) module | Uses ConvNeXt V2 in YOLOv11 to extract features efficiently at different scales | Precise detection across multiple scales in complex scenes |
| `yolov11-COSNet.yaml` | COSNet (Channel Attention + Spatial Attention) | Combines channel and spatial attention to learn richer features | Multiple objects against cluttered backgrounds |
| `yolov11-DeBiFormer.yaml` | DeBiFormer (Decomposed Bi-Level Transformer) module | Uses two levels of factorized attention to capture global context and local details | Precise detection across multiple scales in complex scenes |
| `yolov11-DecoupleNet.yaml` | DecoupleNet (Decoupled Head Design) | Separates classification and box regression to improve accuracy | High-accuracy detection |
| `yolov11-DiT-C3k2-UIB-CCFM.yaml` | DiT combined with C3k2, UIB and CCFM | Connects channel and positional information to model global context | Multiple objects against cluttered backgrounds |
| `yolov11-DiT-C3k2-UIB-FMDI-IDetect.yaml` / `yolov11-DiT-C3k2-UIB-FMDI.yaml` | DiT combined with C3k2, UIB and FMDI (Feature Multi-Scale Bidirectional Interaction) | Connects channel and positional information to model global context | Multiple objects against cluttered backgrounds |
| `yolov11-DiT-C3k2-WTConv-CCFM.yaml` | DiT combined with C3k2, WTConv and CCFM | Connects channel and positional information to model global context | Multiple objects against cluttered backgrounds |
| `yolov11-DiT-CCFM-IDetect.yaml` / `yolov11-DiT-CCFM.yaml` | DiT combined with CCFM (Cross-Channel Fusion Module) | Connects channel and positional information to model global context | Multiple objects against cluttered backgrounds |
| `yolov11-DiT.yaml` | DiT (Dual Transformer) | Improves global context modeling capability | Multiple objects against cluttered backgrounds |
| `yolov11-DSAN-CCFM.yaml` | DSAN (Dual-Scale Attention Network) + CCFM module | Enhances multi-scale attention and channel feature interaction | Precise detection across multiple scales in complex scenes |
| `yolov11-DySnakeConv.yaml` | DySnakeConv (Dynamic Snake Convolution) | Improves feature representation and flow capability | Multiple objects against cluttered backgrounds |
| `yolov11-EfficientNet-CCFM-v10Detect.yaml` | EfficientNet combined with CCFM (Cross-Scale Feature Fusion Module) | Connects channel and positional information to model global context | Multiple objects against cluttered backgrounds |
| `yolov11-EfficientNet-OREPA-v10Detect.yaml` | EfficientNet combined with OREPA (Re-parameterized Attention) | Improves feature flow and inference efficiency | Medium and large models that need richer features |
| `yolov11-EfficientNet.yaml` | EfficientNet | Improves feature flow and inference efficiency | Medium and large models that need richer features |
| `yolov11-EfficientNetV1.yaml` / `yolov11-EfficientNetV2.yaml` | EfficientNet V1 / V2 Backbone | Scales width, depth and resolution together to extract features more efficiently | Mobile and edge devices |
| `yolov11-EfficientViM.yaml` / `yolov11-EfficientViT_microsoft.yaml` / `yolov11-EfficientViT_MIT.yaml` | EfficientViM M4 / EfficientViT | Compare feature extraction across backbones | Devices with limited memory and inference time |
| `yolov11-EMO.yaml` / `yolov11-EMOv2.yaml` | EMO(v2) (Context-Aware Module) | Incorporates context into feature representations | Multiple objects against cluttered backgrounds |
| `yolov11-EViT.yaml` / `yolov11-EViT-CCFM.yaml` | EViT (Efficient Vision Transformer) + CCFM | Improves global context modeling and efficiency | Multiple objects against cluttered backgrounds |
| `yolov11-FaNet.yaml` | FaNet (Feature Amplification Network) module | Refines spatial context and fine details to improve detection in complex scenes | Small objects in complex scenes with a wide range of object sizes |
| `yolov11-FasterNet.yaml` | FasterNet (High-Efficiency Backbone) | Improves feature flow and inference efficiency | Mobile and edge devices |
| `yolov11-FastViT.yaml` | FastViT Backbone | Combines convolutions with fast self-attention to model global context efficiently | Lightweight models with high performance requirements |
| `yolov11-FAT.yaml` | FAT (Feature Aggregation Transformer) module | Uses a Transformer to aggregate features across scales and capture global context | Complex scenes with objects of different sizes |
| `yolov11-FDConv.yaml` | FDConv (Frequency-Domain Convolution) module | Uses frequency-domain information to represent texture and spatial detail | Precise detection across multiple scales in complex scenes |
| `yolov11-FlashInternImage-CCFM.yaml` | Flash InternImage + CCFM module | Computes attention more efficiently and combines channel features | Precise detection across multiple scales in complex scenes |
| `yolov11-FloraNet.yaml` | FocalNet Tiny SRF | Retain the original filename and use a FocalNet backbone | Detection across varied backgrounds |
| `yolov11-FMDI.yaml` | FMDI (Feature Multi-Scale Bidirectional Interaction) | Enhances multi-scale feature fusion | Multi-scale object detection |
| `yolov11-FocalNet.yaml` | FocalNet module | Uses FocalNet in YOLOv11 to model local features and applies focal attention to capture long-range dependencies and refine local details | Precise detection across multiple scales in complex scenes |
| `yolov11-GCViT.yaml` | GCViT (Global Context Vision Transformer) module | Combines global and local self-attention to model both long- and short-range interactions | Precise detection across multiple scales in complex scenes |
| `yolov11-GhostNetv1.yaml` / `yolov11-GhostNetv2.yaml` | GhostNet v1 / v2 module | Uses GhostNet v1 or v2 as the YOLOv11 backbone to reduce redundant feature maps and speed up inference | Mobile and edge devices |
| `yolov11-GLNet.yaml` | GLNet (Global-Local Network) | Combines global and local features | Multiple objects against cluttered backgrounds |
| `yolov11-GroupMixFormer.yaml` | GroupMixFormer Backbone module | Uses GroupMixFormer to connect global and local features | Precise detection across multiple scales in complex scenes |
| `yolov11-GSPN.yaml` | GSPN (Generalized Spatial Propagation Network) module | Propagates information along scan lines in 2D feature maps to capture long-range spatial relationships efficiently | High-resolution detection that depends on global context |
| `yolov11-HorNet.yaml` | HorNet Backbone | Uses HorNet to capture higher-order spatial interactions and long-range dependencies efficiently | Precise detection across multiple scales in complex scenes |
| `yolov11-hyper.yaml` | hyper (Hyperparameter or Special Structure Integration) | Adjusts the architecture or training strategy to improve stability | Tuning for a particular dataset |
| `yolov11-IdentityFormer.yaml` | IdentityFormer (Lightweight Transformer) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-iFormer.yaml` | iFormer (Hybrid Convolution and Transformer) | Combines local convolution and global attention | Multiple objects against cluttered backgrounds |
| `yolov11-InceptionNext.yaml` | InceptionNeXt Backbone | Uses large InceptionNeXt kernels to expand the receptive field efficiently | Small objects in complex scenes with a wide range of object sizes |
| `yolov11-KW_ResNet.yaml` | KW_ResNet (Key Re-parameterized ResNet) | Improves feature flow and inference efficiency | Medium and large models that need richer features |
| `yolov11-LAE.yaml` | LAE (Lightweight Attention Enhancement) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-LAUDNet.yaml` | LAUDNet (Lightweight Backbone) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-LCA_DynamicTanh_Concat.yaml` | LCA + DynamicTanh Feature Fusion Module | Combines local context attention with DynamicTanh and concatenates features across layers to adapt to local context | Multi-scale object detection |
| `yolov11-LightHGNetV2-l.yaml` | LightHGNetV2-l (Lightweight Backbone) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-LSKNet.yaml` | LSKNet (Large Selective Kernel Network) Backbone | Uses large selective kernels and spatial selection to adjust the receptive field for long-range context and small objects | Small-object detection and remote sensing |
| `yolov11-LSNet.yaml` | LSNet (Lightweight Backbone) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-LWGANet.yaml` | LWGANet (Light-Weight Group Attention Network) Backbone | Uses LWGANet’s lightweight group attention to model features across scales efficiently | Lightweight detection of small objects in remote sensing imagery |
| `yolov11-MAFPN.yaml` | MAFPN (Multi‑Branch Auxiliary Feature Pyramid Network) Neck module | In YOLOv11, uses MAFPN’s Superficial Assisted Fusion (SAF) to preserve shallow details and Advanced Assisted Fusion (AAF) to combine them with higher-level features across scales | Complex scenes with objects of different sizes |
| `yolov11-MALA.yaml` | MALA (Magnitude-Aware Linear Attention) module | Uses query magnitude to approximate the attention distribution of softmax while retaining the O(N) complexity of linear attention | Small objects in complex scenes with a wide range of object sizes |
| `yolov11-Mamba-v10Detect.yaml` / `yolov11-Mamba.yaml` / `yolov11-MambaOut.yaml` | Mamba (Multi-Scale Attention Module) | Enhances multi-scale feature fusion | Multi-scale object detection |
| `yolov11-MASF.yaml` | MASF (Multi-Scale Adaptive Feature) | Enhances multi-scale feature fusion | Multi-scale object detection |
| `yolov11-MaxViT.yaml` | MaxViT Backbone | Uses MaxViT to capture fine details and global context | Multi-scale detection in complex scenes |
| `yolov11-MLLA.yaml` | MLLA (Multi-Level Lightweight Attention) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-MobileNetv1.yaml` / `yolov11-MobileNetv2.yaml` / `yolov11-MobileNetv3.yaml` / `yolov11-MobileNetv4.yaml` | MobileNetv1~4 (Lightweight Backbone) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-MobileOne.yaml` | MobileOne series Backbone/variant | Keeps computation low for deployment on limited hardware | Mobile and edge deployment |
| `yolov11-MobileViTv1.yaml` / `yolov11-MobileViTv2.yaml` | MobileViT (Lightweight Backbone Network) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-MogaNet.yaml` | MogaNet module | Uses MogaNet’s channel aggregation in the YOLOv8 backbone to exchange information efficiently across channels | Fast, lightweight object detection |
| `yolov11-MSPANet.yaml` | MSPANet (Multi-Scale Pyramid Attention Network) Backbone | Uses pyramid attention to capture context at multiple scales | Objects of different sizes in complex scenes |
| `yolov11-MultiOrderGatedAggregation-CCFM.yaml` | Multi-Order Gated Aggregation module + CCFM module | Uses multi-order gated aggregation to model interactions between channels and spatial features | Fine-grained detection in complex scenes |
| `yolov11-NextViT.yaml` | NextViT Backbone | Combines local CNN features and global Transformer attention in NextViT | Fine-grained detection in complex scenes |
| `yolov11-NFNet.yaml` | NFNet (Normalizer-Free Network) Backbone | Uses NFNet to stabilize training and improve feature extraction | High-resolution detection with tight performance requirements |
| `yolov11-OREPA-C2PSA-DAT-v10Detect.yaml` | OREPA (Re-parameterized Attention) + CCFM + C2PSA/DAT composite attention | Strengthens channel/position interaction and cross-layer fusion | Multiple objects against cluttered backgrounds |
| `yolov11-OREPA.yaml` / `yolov11-OREPA-v10Detect.yaml` | OREPA (Re-parameterized Attention) | Improves feature flow and inference efficiency | Medium and large models that need richer features |
| `yolov11-OrthoNet.yaml` | OrthoNet Backbone | Uses orthogonal filters to learn diverse, independent features for better generalization and finer detail | Fine-grained detection in complex scenes |
| `yolov11-OverLoCK.yaml` | OverLoCK (Cross-Level Attention Module) | Enhances cross-level feature fusion | Multi-scale object detection |
| `yolov11-PKINet.yaml` | PKINet (Position Key Interaction Network) | Enhances position interaction representation | Multiple objects against cluttered backgrounds |
| `yolov11-PolaFormer.yaml` | PolaFormer (Polarized Self‑Attention Transformer) Backbone | Combines polarized attention with a Transformer to connect local and global semantic features | Multiple objects against cluttered backgrounds |
| `yolov11-PoolFormer.yaml` / `yolov11-PoolFormerv2.yaml` | PoolFormerv1 / v2 (Lightweight Pooling Transformer) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-pst.yaml` | PST (Pyramid Sparse Transformer) | Improves multi-scale feature fusion and global context modeling efficiency | Multiple objects against cluttered backgrounds |
| `yolov11-PVTv2.yaml` | PVTv2 (Pyramid Vision Transformer v2) Backbone module | Uses the PVTv2 pyramid architecture in YOLOv11 for multi-scale self-attention and global context modeling | Precise detection across multiple scales in complex scenes |
| `yolov11-QARepVGG.yaml` | QARepVGG (Quantized Re-parameterized VGG) | Learns rich features during training and simplifies inference | Efficient deployment while retaining rich features |
| `yolov11-RandFormer.yaml` | RandFormer (Random Attention Transformer) | Improves global context modeling and efficiency | Multiple objects against cluttered backgrounds |
| `yolov11-RAVLT.yaml` | RAVLT (Rank-Augmented Vision Linear Transformer) Backbone | Uses rank-augmented linear attention (RALA) to increase the rank of feature matrices and capture spatial detail and global context efficiently | Small-object detection against cluttered backgrounds |
| `yolov11-RDNet.yaml` | RDNet (Revitalized Dense Network) Backbone Module | Builds on DenseNet with dense connections and channel expansion to reuse and fuse features across layers | High-accuracy detection with lightweight models |
| `yolov11-RepGFPN.yaml` | RepGFPN (Re-parameterized Feature Pyramid Network) | Improves the representation capability of the feature pyramid | Objects of different sizes in complex scenes |
| `yolov11-RepLKNet.yaml` | RepLKNet (Re-parameterized Large Kernel Network) | Learns rich features during training and simplifies inference | Efficient deployment while retaining rich features |
| `yolov11-RepVGG.yaml` | RepVGG (Re-parameterized VGG) | Trains multiple branches and fuses them into a single convolution for efficient inference | Balancing training accuracy and inference efficiency |
| `yolov11-RepViT.yaml` | RepViT Backbone | Combines Rep and ViT for feature extraction | Efficient feature extraction |
| `yolov11-ResNet.yaml` | ResNet Backbone | Enhances feature extraction for classification tasks | Basic object detection |
| `yolov11-ResNet_MoE.yaml` | ResNet_MoE (Mixture of Experts) | Improves model capacity and representation capability | Multiple objects against cluttered backgrounds |
| `yolov11-RevCol.yaml` | RevCol (Reversible Column Network) Backbone Module | Uses reversible connections between multiple columns to separate features gradually while preserving information and reducing memory use | Small-object detection against cluttered backgrounds |
| `yolov11-RFAConv.yaml` | RFAConv (Re-parameterized Attention Convolution) | Improves feature flow and inference efficiency | Medium and large models that need richer features |
| `yolov11-RMT.yaml` | RMT (Retentive Networks Meet Vision Transformers) Backbone | Combines RetNet retention with a vision Transformer. A spatial decay matrix encodes spatial priors and reduces the cost of modeling long-range dependencies | Objects of different sizes in complex scenes |
| `yolov11-SBCFormer.yaml` | SBCFormer (Single-Board-Computer Former) Backbone | Combines a CNN and a vision Transformer to capture local and global features at low cost | Mobile and edge deployment |
| `yolov11-SFSCNet.yaml` | SFSCNet (Spatial Frequency Selection Convolution Network) | Improves feature representation and flow capability | Multiple objects against cluttered backgrounds |
| `yolov11-SGFormer.yaml` | SGFormer (Sparse Global Attention Transformer) | Improves global context modeling and efficiency | Multiple objects against cluttered backgrounds |
| `yolov11-ShuffleNetv2.yaml` | ShuffleNetv2 Backbone | Lightweight ShuffleNetv2 feature extraction | Mobile and edge deployment |
| `yolov11-SimRepCSP.yaml` | SimRepCSP (Simple Re-parameterized Cross Stage Partial) Backbone | Combines CSP feature partitioning with structural reparameterization. Multiple training branches fuse into a single convolution for faster inference | Mobile and edge deployment |
| `yolov11-SlabPVTv2.yaml` | SlabPVTv2 (Lightweight Pyramid Vision Transformer) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-SlabSwinTransformer.yaml` | SlabSwinTransformer (Lightweight Swin Transformer) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-SlimNeck.yaml` | SlimNeck (Lightweight Neck Design) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-SMT.yaml` | SMT (Sparse Mixed Transformer) | Improves global context modeling and efficiency | Multiple objects against cluttered backgrounds |
| `yolov11-sn2.yaml` | SN² architecture | Combines multi-scale feature fusion with efficient convolutions to detect small objects in complex scenes | Small objects in crowded scenes with varying scales and complex backgrounds |
| `yolov11-SoftHGNN.yaml` | SoftHGNN (Soft Hyper Graph Neural Network) | Models high-level semantic relationships and enhances multi-scale feature reallocation and fusion | Multiple objects against cluttered backgrounds |
| `yolov11-SPANet.yaml` | SPANet (Spatial Attention Network) | Combines spatial attention to improve representation capability | Multiple objects against cluttered backgrounds |
| `yolov11-StarNet.yaml` | StarNet Backbone | Combines StarNet | Tasks that rely heavily on attention |
| `yolov11-StripMLPNet.yaml` | StripMLPNet (Strip MLP Network) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-StripNet-sn2.yaml` | StripNet-sn2 (Strip Backbone Network) | Uses strip convolutions to reduce computation and improve multi-scale fusion for small-object detection | Small objects and varied object sizes on mobile devices |
| `yolov11-StripNet.yaml` | StripNet Backbone | Strip convolution reduces computation, enhances multi-scale feature fusion | Lightweight models for mobile devices |
| `yolov11-STViT.yaml` / `yolov11-STViT-CCFM.yaml` | STViT-CCFM (Lightweight Transformer + CCFM) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-SwiftFormer.yaml` | SwiftFormer Backbone | Uses SwiftFormer’s lightweight attention to reduce computation while preserving global context | Lightweight models for mobile devices |
| `yolov11-SwinTransformerv1.yaml` / `yolov11-SwinTransformerv2.yaml` | Swin Transformer v1 / v2 Backbone | Uses Swin Transformer v1 or v2 to capture features across scales and model global context | Precise detection across multiple scales in complex scenes |
| `yolov11-TransNeXt.yaml` | TransNeXt (Aggregated Attention + Convolutional GLU) | Uses aggregated attention for global context and a convolutional GLU for local features | Crowded scenes with cluttered backgrounds and objects at multiple scales |
| `yolov11-TransXNet.yaml` | TransXNet (D‑Mixer + MS-FFN) | Combines IDConv and OSRA with multi-scale fusion to capture global and local features dynamically | Crowded scenes with cluttered backgrounds and objects at multiple scales |
| `yolov11-UniNeXt-CCFM.yaml` | UniNeXt-CCFM (Universal Backbone + CCFM) | Fuses high-dimensional features and models local and global patterns to improve performance across STMs | Crowded scenes with cluttered backgrounds and objects at multiple scales |
| `yolov11-VAN.yaml` | VAN (Visual Attention Network) | Combines channel attention and global context modeling | Multiple objects against cluttered backgrounds |
| `yolov11-VanillaNet.yaml` | VanillaNet (Minimalist Network) | Uses `VanillaNet` to simplify the backbone | Models that need to be easy to deploy and debug |
| `yolov11-VGG.yaml` | VGG (Visual Geometry Group Network) Backbone | Stacks 3×3 convolutions to learn richer image features with a simple architecture | Basic object detection |
| `yolov11-vHeat.yaml` | vHeat (Lightweight Backbone) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-WTConvNeXt.yaml` | WTConvNeXt (Weighted Convolution + ConvNeXt Hybrid) | Combines local convolution and global attention | Multiple objects against cluttered backgrounds |
| `yolov11-DiT-C3k2-WTConv-CCFM-pose.yaml` / `yolov11-C2PSA-DiT-C3k2-WTConv-CCFM-pose.yaml` | C2PSA-DiT-C3k2-WTConv-CCFM (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-C2PSA-MSDA-pose.yaml` / `yolov11-C2PSA-MSDA-CCFM-pose.yaml` | C2PSA + MSDA + CCFM (Cross-Scale Feature Fusion Module) Backbone | Combines C2PSA-MSDA attention with CCFM fusion to localize keypoints and recognize small objects | Small object detection |
| `yolov11-CoordConv-BiFPN-pose.yaml` | CoordConv-BiFPN (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-C3k2-FasterBlock-C2PSA-SENetV2-CCFM-pose.yaml` | C3k2 + FasterBlock + C2PSA + CCFM | Combines C3k2-FasterBlock with C2PSA-SENetV2 and CCFM feature fusion | Fast, lightweight object detection |
| `yolov11-EfficientViM-CCFM-pose.yaml` | EfficientViM-CCFM (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-FasterNet-CCFM-pose.yaml` | FasterNet-CCFM (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-GroupMixFormer-pose.yaml` | GroupMixFormer (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-GSConv-BiFPN-pose.yaml` | GSConv-BiFPN (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-LightHGNetV2-l-CCFM-pose.yaml` | LightHGNetV2-l-CCFM (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-LSNet-CCFM-pose.yaml` | LSNet-CCFM (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-MobileOne-BiFPN-Lite-g-pose.yaml` / `yolov11-MobileOne-BiFPN-Lite-g-ipose.yaml` | MobileOne-BiFPN-Lite-g (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-PartialNet-CCFM-pose.yaml` | PartialNet + CCFM (Cross-Scale Feature Fusion Module) | Combines PartialNet’s partial feature processing with CCFM’s cross-channel fusion to retain fine details across scales | Objects of varying sizes against cluttered backgrounds |
| `yolov11-SHViT-CCFM-pose.yaml` | SHViT + CCFM module | Combines SHViT’s local and global attention with CCFM to fuse information across channels | Small object detection |
| `yolov11-SlimNeck-BiFPN-pose.yaml` | SlimNeck-BiFPN (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-SwinTransformer-C2PSA-DAT-pose.yaml` | SwinTransformer-C2PSA-DAT (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-SwinTransformer-DiT-pose.yaml` | SwinTransformer-DiT (lightweight pose estimation model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-UPA-pose.yaml` | UPA (Upsample‑Anything) module | Uses lightweight UPA upsampling to recover spatial details from low-resolution features | Tasks that rely on fine-grained features |
| `yolov11-vHeat_MoE-CCFM-pose.yaml` | vHeat_MoE (Mixture of Experts) + CCFM (Cross-Scale Feature Fusion Module) | Enhances model capacity and representation capability | Multiple objects against cluttered backgrounds |
| `yolov11-C3k2-FasterBlock-seg.yaml` | C3k2 + FasterBlock Backbone | Combines C3k2 with FasterBlock | Efficient feature extraction |
| `yolov11-C3k2-RepVGG-CCFM-seg.yaml` / `yolov11-C3k2-RepVGG-seg.yaml` | C3k2-RepVGG(-CCFM) (Lightweight Instance Segmentation Model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-C3k2-SAConv-seg.yaml` | C3k2-SAConv (Lightweight Instance Segmentation Model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-C3k2-WTConv-CCFM-seg.yaml` | C3k2-WTConv-CCFM (Lightweight Instance Segmentation Model) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-Haar-seg.yaml` | Haar (Lightweight Backbone) | Uses a lightweight design to improve efficiency | Lightweight models for mobile devices |
| `yolov11-AIFI-CCFM.yaml` / `yolov11-AIFI-CCFM-rtmopose.yaml` | AIFI + CCFM | Combine within-scale and cross-scale features for detection or pose | Pedestrian detection at different distances and human pose estimation |
| `yolov11-BinaryAttention.yaml` | C2PBA attention | Compare attention implementations. Binary deployment is unverified | Attention studies and latency comparisons |
| `yolov11-CPUBone_AttnRes.yaml` | CPUBone + AttnRes | Change the backbone and how features are combined across layers | Industrial PCs and real-time video detection on CPU |
| `yolov11-rtmopose.yaml` / `yolov11-rtmpose.yaml` / `yolov11-pose26.yaml` | Pose head variants | Compare localization errors on the same keypoint labels | Sports and human pose analysis |
| `yolov11-HierMamba-pose.yaml` / `yolov11-WaveFormer-pose.yaml` | MambaNeXt / WaveFormer | Compare context and fine detail in keypoint localization | Overlapping limbs and occluded joints |
| `yolov11-FasterNet-pose.yaml` / `yolov11-MicroViTv2-pose.yaml` / `yolov11-RepNeXt-pose.yaml` | Alternative lightweight backbones | Compare latency and keypoint accuracy at a fixed resolution | Edge devices and preprocessing for action recognition |

### YOLOv12 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| ------------------------------------------------ | ---------------------------------------------------------------------: | ----------------------------------------- | -------------------------------------- |
| `yolov12.yaml` | Standard YOLOv12 | Standard YOLOv12 | General object detection |
| `yolo12-cls.yaml` / `yolo12-cls-upstream.yaml` | YOLO12 classification head | Choose the original 80 classes or the upstream 1,000 classes | Product classification and image sorting |
| `yolov12-ASF.yaml` | ASF (Adaptive Fusion/Attention) | Improves multi-scale fusion and background suppression | Small objects against cluttered backgrounds |
| `yolov12-CCFM.yaml` | CCFM (Cross-Channel Feature Fusion Module) | Combines information across channels and layers to produce richer features | Multiple objects against cluttered backgrounds |
| `yolov12-hyper.yaml` | hyper (Hyperparameter or Special Structure Integration) | Adjusts the architecture or training strategy to improve stability | Tuning for a particular dataset |
| `yolov12-MAFPN.yaml` | MAFPN (Multi‑Branch Auxiliary Feature Pyramid Network) Neck module | In YOLOv12, uses MAFPN’s Superficial Assisted Fusion (SAF) to preserve shallow details and Advanced Assisted Fusion (AAF) to combine them with higher-level features across scales | Complex scenes with objects of different sizes |
| `yolov12-ShuffleAttention-CCFM.yaml` | ShuffleAttention + CCFM | Lightweight attention enhances channel/position interaction | Lightweight models for mobile devices |
| `yolov12-UniRepLKNet.yaml` | UniRepLKNet (Universal Perception Large‑Kernel ConvNet) Backbone Module | Uses UniRepLKNet as the YOLOv12 backbone. Large kernels and structural reparameterization capture broad spatial context efficiently | Complex scenes with objects of different sizes |
| `yolov12-EMOv2-CCFM-pose.yaml` | EMOv2 + CCFM + pose head | Combines context awareness and pose estimation | Human and animal pose estimation |
| `yolov12-TransXNet-CCFM-pose.yaml` | TransXNet + CCFM + pose head | Combines Transformer and pose estimation | High-accuracy pose estimation |
| `yolov12-MobileNetv4-CCFM-seg.yaml` | MobileNetv4 + CCFM + segmentation head | Combines lightweight design and instance segmentation | Instance segmentation on mobile devices |
| `yolov12-MobileNetv4-ShuffleAttention-seg.yaml` | MobileNetv4 + ShuffleAttention + segmentation head | Combines lightweight attention and instance segmentation | Lightweight instance segmentation on mobile devices |
| `yolov12-UNetv2-seg.yaml` / `yolov12-UNetv2-CCFM-seg.yaml` | UNetv2 + CCFM | Combines the UNetv2 encoder and decoder with CCFM to fuse features across channels | Complex backgrounds |
| `yolov12-UNetv2-ShuffleAttention-seg.yaml` | UNetv2 + ShuffleAttention | Combines UNetv2 with lightweight channel and spatial attention from ShuffleAttention to capture context across scales | Lightweight instance segmentation on mobile devices |
| `yolov12-Hybrid-TTT-AttnRes.yaml` / `yolov12-Hybrid-TTT-AttnRes-obb.yaml` | Hybrid TTT + AttnRes | Choose the detection head to match horizontal or oriented boxes | Aerial vehicle detection and tilted components |
| `yolov12-Hybrid-TTT-AttnRes-pose.yaml` / `yolov12-Hybrid-TTT-AttnRes-pose26.yaml` / `yolov12-Hybrid-TTT-AttnRes-rtmopose.yaml` | Pose / Pose26 / RTMO | Compare pose heads with the same backbone | Motion analysis and landmark error comparisons |

### YOLOv13 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| ------------------------------------------------ | ---------------------------------------------------------------------: | ----------------------------------------- | -------------------------------------- |
| `yolov13.yaml` | Standard YOLOv13 | Standard YOLOv13 | General object detection |
| `yolov13-sn2.yaml` | SN² architecture | Combines multi-scale feature fusion with efficient convolutions to detect small objects in complex scenes | Small objects in crowded scenes with varying scales and complex backgrounds |

### YOLOv26 Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
| ------------------------------------------------ | ---------------------------------------------------------------------: | ----------------------------------------- | -------------------------------------- |
| `yolo26.yaml` / `yolo26-p2.yaml` / `yolo26-p6.yaml` | Feature pyramid output levels (P2/P6 correspond to different pyramid layers) | Adapts detection to object size, with P6 suited to larger objects | General detection with variants for small, medium and large objects |
| `yoloe-26.yaml` | YOLOEDetect head | Open-vocabulary object detection model | General and open-vocabulary object detection |
| `yolo26-cls.yaml` / `yolo26-seg.yaml` / `yolo26-obb.yaml` / `yolo26-pose.yaml` | Classification, instance segmentation, OBB and pose | Match the head to the annotation format | Product grading, outline measurement, rotated objects and keypoints |
| `yolo26-AttnRes.yaml` / `yolo26-AttnRes-obb.yaml` / `yolo26-AttnRes-C2PBA-obb.yaml` | AttnRes / C2PBA | Compare the effect of cross-layer fusion on localization | Densely packed parts and objects in aerial imagery |
| `yolo26-rtmopose.yaml` / `yolo26-rlepose.yaml` | RTMO / RLE keypoint estimation | Compare keypoint localization and loss functions | Human motion analysis and evaluation of occluded joints |
| `yolo26-CPUBone-AttnRes-rtmopose.yaml` / `yolo26-RepNeXt-AttnRes-rtmopose.yaml` | CPUBone / RepNeXt + AttnRes | Compare backbone cost and keypoint accuracy | CPU pose estimation and on-site motion analysis |

### RT-DETR Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
|---|---:|---|---|
| `rtdetr-l.yaml` / `rtdetr-x.yaml` / `rtdetr-resnet50.yaml` / `rtdetr-resnet101.yaml` | RTDETRDecoder | Predict boxes and classes with object queries | Retail shelves and traffic scenes |
| `rtdetrv4-s.yaml` / `rtdetrv4-m.yaml` / `rtdetrv4-l.yaml` / `rtdetrv4-x.yaml` | RT-DETRv4 | Compare model sizes, query counts and inference time | Crowded and occluded objects |
| `rtdetrv4-s-ecdet.yaml` / `rtdetrv4-s-seg.yaml` / `rtdetrv4-s-pose.yaml` | EdgeCrafter / segmentation / pose | Choose a variant by task and deployment hardware | Object locations, instance outlines and keypoints |

### DINO and MaskDINO Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
|---|---:|---|---|
| `dino-hgnetv2-s.yaml` / `maskdino-hgnetv2-s-seg.yaml` | HGNetv2 | DINO predicts boxes. MaskDINO adds a mask for each object | Part detection and instance masks on production lines |
| `dino-h2detr-s.yaml` / `maskdino-h2detr-s-seg.yaml` | H2ViT-S | Fuse features across backbone stages | Vehicles and pedestrians at different scales |
| `dino-loopdvr-s.yaml` / `maskdino-loopdvr-s-seg.yaml` | LoopDVR | Refine image features iteratively before selecting object queries | Occluded and crowded objects |
| `dino-gtr-s.yaml` / `maskdino-gtr-s-seg.yaml` | GTR | Project features from different layers to multiple resolutions | Small and large objects in the same image |
| `dino-dinov3-vits16.yaml` / `maskdino-dinov3-vits16-seg.yaml` | DINOv3 ViT-S/16 | Freeze the pretrained backbone and train the multiscale adapter and decoder | Transfer learning with limited annotations |
| `dino-hgnetv2-s-aifi.yaml` / `maskdino-hgnetv2-s-aifi-seg.yaml` | HGNetv2 + AIFI | Apply self-attention to P5 and adjust the query count | Encoder and query selection experiments |

### H2-DETR Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
|---|---:|---|---|
| `h2vit-yolo-s.yaml` / `h2vit-yolo-m.yaml` / `h2vit-yolo-l.yaml` / `h2vit-yolo-x.yaml` | YOLO Detect | Pair H2ViT with a YOLO detection head | General object detection |
| `h2vit-rtdetrv4-s.yaml` / `h2vit-rtdetrv4-m.yaml` / `h2vit-rtdetrv4-l.yaml` / `h2vit-rtdetrv4-x.yaml` | RT-DETRv4 | Predict classes and boxes with object queries | Traffic monitoring and retail shelves |
| `h2vit-rtdetrv4-s-ecdet.yaml` / `h2vit-rtdetrv4-m-ecdet.yaml` / `h2vit-rtdetrv4-l-ecdet.yaml` / `h2vit-rtdetrv4-x-ecdet.yaml` | RT-DETRv4 + ECDet | Use the ECDet decoder | Inference benchmarks on edge devices |
| `h2vit-riov2-s-obb.yaml` / `h2vit-riov2-m-obb.yaml` / `h2vit-riov2-l-obb.yaml` / `h2vit-riov2-x-obb.yaml` | RiO-DETRv2 | Predict object orientation and rotated boxes | Ships in aerial images and rotated text |
| `h2vit-rtdetrv4-s-pose.yaml` / `h2vit-rtdetrv4-m-pose.yaml` / `h2vit-rtdetrv4-l-pose.yaml` / `h2vit-rtdetrv4-x-pose.yaml` | RT-DETRv4 Pose | Locate 17 body keypoints | Human pose estimation and sports analysis |
| `h2vit-rtdetrv4-s-seg.yaml` / `h2vit-rtdetrv4-m-seg.yaml` / `h2vit-rtdetrv4-l-seg.yaml` / `h2vit-rtdetrv4-x-seg.yaml` | RT-DETRv4 Segment | Predict a separate mask for each object | Separating overlapping objects and measuring contours |

Use `h2_pretrained` to load H2ViT backbone weights of the matching size. See [third-party licenses](THIRD_PARTY_LICENSES.md#h2-detr) for the H2-DETR license status.

### LoopDVR Series
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
|---|---:|---|---|
| `loopbackbone-rtdetrv4-s.yaml` / `loopdecoder-rtdetrv4-s.yaml` / `loopdvr-rtdetrv4-s.yaml` | LoopBackbone / LoopDecoder | Evaluate repeated backbone and decoder operations separately | Latency, memory use and detection accuracy |
| `loopdvr-riov2-s-obb.yaml` | RiO-DETRv2 oriented boxes | Predict object orientation and extent | Ships in aerial images and densely packed elongated objects |
| `loopdvr-rtdetrv4-s-seg.yaml` / `loopdvr-rtdetrv4-s-pose.yaml` | RT-DETRv4 segmentation / pose | Predict masks or keypoints from repeated backbone features | Instance separation and pose analysis |

### Other Models
| Model Name | Module or Architecture Change | Improvements over the Original YOLO | Typical Applications |
|---|---:|---|---|
| `HEIDet-n.yaml` / `HEIDet-n-obb.yaml` / `HEIDet-n-pose.yaml` / `HEIDet-n-seg.yaml` | CSP_EIMS + HRIF | Detection, OBB, pose and instance segmentation variants | Locating parts at different scales and inspecting their outlines |
| `MASF-yolo-n.yaml` | MFAM feature fusion | Combine features from different stages | Multi-scale detection |
| `yolo-master-AttnRes-s-rlepose.yaml` / `yolo-ULM-s-rlepose.yaml` / `yolo-ULM-s-rtmopose.yaml` | YOLO-Master / YOLO-ULM pose | Compare keypoint localization across architectures | Multi-person pose estimation and motion analysis |
| `yolov8-world.yaml` / `yolov8-worldv2.yaml` / `yoloe-11.yaml` | YOLO-World / YOLOE | Specify target objects with text prompts | Product search with frequently changing categories |

## models Directory Structure
```
ultralytics_pro\ultralytics\cfg\models
├─11
│  ├─Classify
│  │      yolo11-cls-resnet18.yaml
│  │      yolo11-cls.yaml
│  ├─Detect
│  │      yolo11.yaml
│  │      yoloe-11.yaml
│  ├─OBB
│  │      yolo11-obb.yaml
│  ├─Pose
│  │      yolo11-pose.yaml
│  └─Segment
│          yolo11-seg.yaml
│          yoloe-11-seg.yaml
├─12
│  ├─Classify
│  │  │  yolo12-cls.yaml
│  │  └─upstream
│  │          yolo12-cls-upstream.yaml
│  ├─Detect
│  │      yolo12.yaml
│  ├─OBB
│  │      yolo12-obb.yaml
│  ├─Pose
│  │      yolo12-pose.yaml
│  └─Segment
│          yolo12-seg.yaml
├─26
│  ├─Classify
│  │  │  yolo26-cls.yaml
│  │  └─upstream
│  │          yolo26-cls.yaml
│  ├─Detect
│  │  │  yolo26-AttnRes.yaml
│  │  │  yolo26-p2.yaml
│  │  │  yolo26-p6.yaml
│  │  │  yolo26.yaml
│  │  │  yoloe-26.yaml
│  │  └─upstream
│  │          yolo26-p2.yaml
│  │          yolo26-p6.yaml
│  │          yolo26.yaml
│  │          yoloe-26.yaml
│  ├─OBB
│  │      yolo26-AttnRes-C2PBA-obb.yaml
│  │      yolo26-AttnRes-obb.yaml
│  │      yolo26-obb.yaml
│  ├─Pose
│  │  │  yolo26-AttnRes-rtmopose.yaml
│  │  │  yolo26-BinaryAttention-rtmopose.yaml
│  │  │  yolo26-CPUBone-AttnRes-rtmopose.yaml
│  │  │  yolo26-MobileOne-BinaryAttention-rtmopose.yaml
│  │  │  yolo26-PKINetv2-rtmopose.yaml
│  │  │  yolo26-pose.yaml
│  │  │  yolo26-RepNeXt-AttnRes-rtmopose.yaml
│  │  │  yolo26-rlepose.yaml
│  │  │  yolo26-rtmopose.yaml
│  │  └─upstream
│  │          yolo26-pose.yaml
│  └─Segment
│      │  yolo26-seg.yaml
│      │  yoloe-26-seg.yaml
│      └─upstream
│              yolo26-seg.yaml
│              yoloe-26-seg.yaml
├─alss-yolo
│  ├─Detect
│  │      alss-yolo-m.yaml
│  │      alss-yolo-n.yaml
│  │      alss-yolo-s.yaml
│  ├─OBB
│  │      alss-yolo-m-obb.yaml
│  │      alss-yolo-n-obb.yaml
│  │      alss-yolo-s-obb.yaml
│  ├─Pose
│  │      alss-yolo-m-pose.yaml
│  │      alss-yolo-n-pose.yaml
│  │      alss-yolo-s-pose.yaml
│  └─Segment
│          alss-yolo-m-seg.yaml
│          alss-yolo-MSCAM-s-seg.yaml
│          alss-yolo-n-seg.yaml
│          alss-yolo-s-seg.yaml
├─bgf-yolo
│  └─Detect
│          BGF-yolo.yaml
├─cst-yolo
│  └─Detect
│          CST-yolo.yaml
├─damoyolo
│  ├─Detect
│  │      DAMOyolo-b.yaml
│  │      DAMOyolo-l.yaml
│  │      DAMOyolo-m.yaml
│  │      DAMOyolo-n.yaml
│  │      DAMOyolo-s.yaml
│  │      DAMOyolo-t.yaml
│  │      DAMOyolo-x.yaml
│  ├─OBB
│  │      DAMOyolo-b-obb.yaml
│  │      DAMOyolo-l-obb.yaml
│  │      DAMOyolo-m-obb.yaml
│  │      DAMOyolo-n-obb.yaml
│  │      DAMOyolo-s-obb.yaml
│  │      DAMOyolo-t-obb.yaml
│  │      DAMOyolo-x-obb.yaml
│  ├─Pose
│  │      DAMOyolo-b-pose.yaml
│  │      DAMOyolo-l-pose.yaml
│  │      DAMOyolo-m-pose.yaml
│  │      DAMOyolo-n-pose.yaml
│  │      DAMOyolo-s-pose.yaml
│  │      DAMOyolo-t-pose.yaml
│  │      DAMOyolo-x-pose.yaml
│  └─Segment
│          DAMOyolo-b-seg.yaml
│          DAMOyolo-l-seg.yaml
│          DAMOyolo-m-seg.yaml
│          DAMOyolo-n-seg.yaml
│          DAMOyolo-s-seg.yaml
│          DAMOyolo-t-seg.yaml
│          DAMOyolo-x-seg.yaml
├─dino
│  ├─Detect
│  │  │  dino-dinov3-vits16.yaml
│  │  │  dino-gtr-s.yaml
│  │  │  dino-h2detr-s.yaml
│  │  │  dino-hgnetv2-s.yaml
│  │  │  dino-loopdvr-s.yaml
│  │  └─examples
│  │          dino-hgnetv2-s-aifi.yaml
│  └─Segment
│      │  maskdino-dinov3-vits16-seg.yaml
│      │  maskdino-gtr-s-seg.yaml
│      │  maskdino-h2detr-s-seg.yaml
│      │  maskdino-hgnetv2-s-seg.yaml
│      │  maskdino-loopdvr-s-seg.yaml
│      └─examples
│              maskdino-hgnetv2-s-aifi-seg.yaml
├─fbrt-yolo
│  ├─Detect
│  │      FBRT-yolo-C2f-FasterBlock-s.yaml
│  │      FBRT-yolo-l.yaml
│  │      FBRT-yolo-m.yaml
│  │      FBRT-yolo-n.yaml
│  │      FBRT-yolo-s.yaml
│  │      FBRT-yolo-x.yaml
│  ├─OBB
│  │      FBRT-yolo-l-obb.yaml
│  │      FBRT-yolo-m-obb.yaml
│  │      FBRT-yolo-n-obb.yaml
│  │      FBRT-yolo-s-obb.yaml
│  │      FBRT-yolo-x-obb.yaml
│  ├─Pose
│  │      FBRT-yolo-C2f-FasterBlock-s-pose.yaml
│  │      FBRT-yolo-l-pose.yaml
│  │      FBRT-yolo-m-pose.yaml
│  │      FBRT-yolo-n-pose.yaml
│  │      FBRT-yolo-s-pose.yaml
│  │      FBRT-yolo-x-pose.yaml
│  └─Segment
│          FBRT-yolo-l-seg.yaml
│          FBRT-yolo-m-seg.yaml
│          FBRT-yolo-n-seg.yaml
│          FBRT-yolo-s-seg.yaml
│          FBRT-yolo-x-seg.yaml
├─goldyolo
│  ├─Detect
│  │      GOLDYOLO-l.yaml
│  │      GOLDYOLO-m.yaml
│  │      GOLDYOLO-n.yaml
│  │      GOLDYOLO-s.yaml
│  │      GOLDYOLO-t.yaml
│  │      GOLDYOLO-x.yaml
│  ├─OBB
│  │      GOLDYOLO-l-obb.yaml
│  │      GOLDYOLO-m-obb.yaml
│  │      GOLDYOLO-n-obb.yaml
│  │      GOLDYOLO-s-obb.yaml
│  │      GOLDYOLO-t-obb.yaml
│  │      GOLDYOLO-x-obb.yaml
│  ├─Pose
│  │      GOLDYOLO-l-pose.yaml
│  │      GOLDYOLO-m-pose.yaml
│  │      GOLDYOLO-n-pose.yaml
│  │      GOLDYOLO-s-pose.yaml
│  │      GOLDYOLO-t-pose.yaml
│  │      GOLDYOLO-x-pose.yaml
│  └─Segment
│          GOLDYOLO-l-seg.yaml
│          GOLDYOLO-m-seg.yaml
│          GOLDYOLO-n-seg.yaml
│          GOLDYOLO-s-seg.yaml
│          GOLDYOLO-t-seg.yaml
│          GOLDYOLO-x-seg.yaml
├─h2detr
│  ├─Detect
│  │      h2vit-rtdetrv4-l-ecdet.yaml
│  │      h2vit-rtdetrv4-l.yaml
│  │      h2vit-rtdetrv4-m-ecdet.yaml
│  │      h2vit-rtdetrv4-m.yaml
│  │      h2vit-rtdetrv4-s-ecdet.yaml
│  │      h2vit-rtdetrv4-s.yaml
│  │      h2vit-rtdetrv4-x-ecdet.yaml
│  │      h2vit-rtdetrv4-x.yaml
│  │      h2vit-yolo-l.yaml
│  │      h2vit-yolo-m.yaml
│  │      h2vit-yolo-s.yaml
│  │      h2vit-yolo-x.yaml
│  ├─OBB
│  │      h2vit-riov2-l-obb.yaml
│  │      h2vit-riov2-m-obb.yaml
│  │      h2vit-riov2-s-obb.yaml
│  │      h2vit-riov2-x-obb.yaml
│  ├─Pose
│  │      h2vit-rtdetrv4-l-pose.yaml
│  │      h2vit-rtdetrv4-m-pose.yaml
│  │      h2vit-rtdetrv4-s-pose.yaml
│  │      h2vit-rtdetrv4-x-pose.yaml
│  └─Segment
│          h2vit-rtdetrv4-l-seg.yaml
│          h2vit-rtdetrv4-m-seg.yaml
│          h2vit-rtdetrv4-s-seg.yaml
│          h2vit-rtdetrv4-x-seg.yaml
├─HEIDet
│  ├─Detect
│  │      HEIDet-l.yaml
│  │      HEIDet-m.yaml
│  │      HEIDet-n.yaml
│  │      HEIDet-s.yaml
│  │      HEIDet-x.yaml
│  ├─OBB
│  │      HEIDet-l-obb.yaml
│  │      HEIDet-m-obb.yaml
│  │      HEIDet-n-obb.yaml
│  │      HEIDet-s-obb.yaml
│  │      HEIDet-x-obb.yaml
│  ├─Pose
│  │      HEIDet-l-pose.yaml
│  │      HEIDet-m-pose.yaml
│  │      HEIDet-n-pose.yaml
│  │      HEIDet-s-pose.yaml
│  │      HEIDet-x-pose.yaml
│  └─Segment
│          HEIDet-l-seg.yaml
│          HEIDet-m-seg.yaml
│          HEIDet-n-seg.yaml
│          HEIDet-s-seg.yaml
│          HEIDet-x-seg.yaml
├─hyper-yolo
│  ├─Detect
│  │      gelan-c-hyper.yaml
│  │      gelan-m-hyper.yaml
│  │      gelan-s-hyper.yaml
│  │      gelan-t-hyper.yaml
│  │      hyper-yolo-l.yaml
│  │      hyper-yolo-m.yaml
│  │      hyper-yolo-n.yaml
│  │      hyper-yolo-s.yaml
│  │      hyper-yolo-t.yaml
│  │      hyper-yolo-x.yaml
│  ├─Pose
│  │      gelan-c-hyper-pose.yaml
│  │      hyper-yolo-m-pose.yaml
│  └─Segment
│          hyper-yolo-m-seg.yaml
│          hyper-yolo-s-seg.yaml
├─icon
│      10245193.png
│      200px-Tsinghua_University_Logo.svg.ico
│      200px-Tsinghua_University_Logo.svg.png
│      3ymrl-8dk73-001.ico
│      6pzh4-dzva7-001.ico
│      8jfp0-ho2pu-001.ico
│      a1nt0-vyv7i-001.ico
│      a1y74-lzygv-001.ico
│      Academia_Sinica_Emblem.svg.ico
│      Academia_Sinica_Emblem.svg.png
│      aqey5-br9gr-001.ico
│      Arms_of_Monash_University.svg.png
│      Beijing_Institute_of_Technology_Logo.svg.png
│      channels4_profile.ico
│      channels4_profile.jpg
│      channels5_profile.ico
│      channels5_profile.jpg
│      DALL·E 2024-01-26 23.24.57 - A die-cut sticker of a human figure with visual indicators like lines or dots representing pose estimation technology. The figure is stylized and abst.ico
│      DALL·E 2024-01-26 23.24.57 - A die-cut sticker of a human figure with visual indicators like lines or dots representing pose estimation technology. The figure is stylized and abst.png
│      DALL·E 2024-01-26 23.25.02 - A die-cut sticker representing object detection technology. The design features symbolic graphics like a magnifying glass or target symbols on various.ico
│      DALL·E 2024-01-26 23.25.02 - A die-cut sticker representing object detection technology. The design features symbolic graphics like a magnifying glass or target symbols on various.png
│      DALL·E 2024-01-26 23.25.06 - A die-cut sticker illustrating the concept of instance segmentation in image processing. The design features color-coded outlines or distinct segments.ico
│      DALL·E 2024-01-26 23.25.06 - A die-cut sticker illustrating the concept of instance segmentation in image processing. The design features color-coded outlines or distinct segments.png
│      DALL·E 2024-01-26 23.25.10 - A die-cut sticker symbolizing 'Oriented Bounding Boxes Object Detection'. The design showcases objects enclosed in rotated bounding boxes illustratin.ico
│      DALL·E 2024-01-26 23.25.10 - A die-cut sticker symbolizing 'Oriented Bounding Boxes Object Detection'. The design showcases objects enclosed in rotated bounding boxes, illustratin.png
│      DALL·E 2024-01-26 23.25.14 - A die-cut sticker representing the concept of 'Classify'. The design includes symbolic elements like labels categories or sorting visuals illustrat.ico
│      DALL·E 2024-01-26 23.25.14 - A die-cut sticker representing the concept of 'Classify'. The design includes symbolic elements like labels, categories, or sorting visuals, illustrat.png
│      darknet_logo_blue.ico
│      darknet_logo_blue.png
│      eb0tf-fs007-001.ico
│      Guangdong_University_of_Technology_Logo.svg.png
│      Huawei_Standard_logo.svg.ico
│      Huawei_Standard_logo.svg.png
│      sii4h-vwhiq-001.ico
│      unnamed.ico
│      unnamed.png
│      Untitled design.png
│      US Davis.ico
│      US Davis.png
│      world.png
│      ZJUT_seal.svg.png
│      下載.ico
│      下載.png
│      註解 2024-01-26 195508.ico
│      註解 2024-01-26 195508.png
│      註解 2024-07-13 233815.png
├─Leyolo
│  ├─Detect
│  │      Leyolo-l.yaml
│  │      Leyolo-n.yaml
│  │      Leyolo-s.yaml
│  ├─OBB
│  │      Leyolo-l-obb.yaml
│  │      Leyolo-n-obb.yaml
│  │      Leyolo-s-obb.yaml
│  ├─Pose
│  │      Leyolo-l-pose.yaml
│  │      Leyolo-n-pose.yaml
│  │      Leyolo-s-pose.yaml
│  └─Segment
│          Leyolo-l-seg.yaml
│          Leyolo-n-seg.yaml
│          Leyolo-s-seg.yaml
├─loopdvr
│  ├─Detect
│  │      loopbackbone-rtdetrv4-s.yaml
│  │      loopdecoder-rtdetrv4-s.yaml
│  │      loopdvr-rtdetrv4-l.yaml
│  │      loopdvr-rtdetrv4-m.yaml
│  │      loopdvr-rtdetrv4-s.yaml
│  │      loopdvr-rtdetrv4-x.yaml
│  ├─OBB
│  │      loopbackbone-riov2-s-obb.yaml
│  │      loopdecoder-riov2-s-obb.yaml
│  │      loopdvr-riov2-l-obb.yaml
│  │      loopdvr-riov2-m-obb.yaml
│  │      loopdvr-riov2-s-obb.yaml
│  │      loopdvr-riov2-x-obb.yaml
│  ├─Pose
│  │      loopbackbone-rtdetrv4-s-pose.yaml
│  │      loopdecoder-rtdetrv4-s-pose.yaml
│  │      loopdvr-rtdetrv4-l-pose.yaml
│  │      loopdvr-rtdetrv4-m-pose.yaml
│  │      loopdvr-rtdetrv4-s-pose.yaml
│  │      loopdvr-rtdetrv4-x-pose.yaml
│  └─Segment
│          loopbackbone-rtdetrv4-s-seg.yaml
│          loopdecoder-rtdetrv4-s-seg.yaml
│          loopdvr-rtdetrv4-l-seg.yaml
│          loopdvr-rtdetrv4-m-seg.yaml
│          loopdvr-rtdetrv4-s-seg.yaml
│          loopdvr-rtdetrv4-x-seg.yaml
├─maf-yolo
│  ├─Detect
│  │      MAF-YOLOv2-lite-n-quick.yaml
│  │      MAF-YOLOv2-lite-n.yaml
│  │      MAF-YOLOv2-m.yaml
│  │      MAF-YOLOv2-n.yaml
│  │      MAF-YOLOv2-s-C2PSA-SENetV2.yaml
│  │      MAF-YOLOv2-s-C2PSA.yaml
│  │      MAF-YOLOv2-s-DiT.yaml
│  │      MAF-YOLOv2-s-PSA-SENetV2.yaml
│  │      MAF-YOLOv2-s.yaml
│  └─Pose
│          MAF-YOLOv2-s-pose.yaml
├─masf-yolo
│  └─Detect
│          MASF-yolo-n.yaml
├─Master
│  ├─Pose
│  │      yolo-master-AttnRes-s-rlepose.yaml
│  ├─v0
│  │  ├─Detect
│  │  │      yolo-master-l.yaml
│  │  │      yolo-master-m.yaml
│  │  │      yolo-master-n.yaml
│  │  │      yolo-master-s.yaml
│  │  │      yolo-master-x.yaml
│  │  ├─OBB
│  │  │      yolo-master-obb-l.yaml
│  │  │      yolo-master-obb-m.yaml
│  │  │      yolo-master-obb-n.yaml
│  │  │      yolo-master-obb-s.yaml
│  │  │      yolo-master-obb-x.yaml
│  │  │      yolo-master-obb.yaml
│  │  ├─Pose
│  │  │      yolo-master-pose-l.yaml
│  │  │      yolo-master-pose-m.yaml
│  │  │      yolo-master-pose-n.yaml
│  │  │      yolo-master-pose-s.yaml
│  │  │      yolo-master-pose-x.yaml
│  │  │      yolo-master-pose.yaml
│  │  └─Segment
│  │          yolo-master-seg-l.yaml
│  │          yolo-master-seg-m.yaml
│  │          yolo-master-seg-n.yaml
│  │          yolo-master-seg-s.yaml
│  │          yolo-master-seg-x.yaml
│  ├─v0_1
│  │  ├─Detect
│  │  │      yolo-master-l.yaml
│  │  │      yolo-master-m.yaml
│  │  │      yolo-master-n.yaml
│  │  │      yolo-master-s.yaml
│  │  │      yolo-master-x.yaml
│  │  ├─OBB
│  │  │      yolo-master-obb-l.yaml
│  │  │      yolo-master-obb-m.yaml
│  │  │      yolo-master-obb-n.yaml
│  │  │      yolo-master-obb-s.yaml
│  │  │      yolo-master-obb-x.yaml
│  │  │      yolo-master-obb.yaml
│  │  ├─Pose
│  │  │      yolo-master-AttnRes-s-rlepose.yaml
│  │  │      yolo-master-pose-l.yaml
│  │  │      yolo-master-pose-m.yaml
│  │  │      yolo-master-pose-n.yaml
│  │  │      yolo-master-pose-s.yaml
│  │  │      yolo-master-pose-x.yaml
│  │  │      yolo-master-pose.yaml
│  │  └─Segment
│  │          yolo-master-seg-l.yaml
│  │          yolo-master-seg-m.yaml
│  │          yolo-master-seg-n.yaml
│  │          yolo-master-seg-s.yaml
│  │          yolo-master-seg-x.yaml
│  │          yolo-master-seg.yaml
│  ├─v0_6
│  │  └─Pose
│  │          yolo-master-AttnRes-s-rlepose.yaml
│  └─v0_8
│      └─Pose
│              yolo-master-AttnRes-s-rlepose.yaml
├─Other
│  ├─FasterNet
│  │  └─v8
│  │      └─Detect
│  │              yolov8-FasterNet-L.yaml
│  │              yolov8-FasterNet-M.yaml
│  │              yolov8-FasterNet-S.yaml
│  │              yolov8-FasterNet-T0.yaml
│  │              yolov8-FasterNet-T1.yaml
│  │              yolov8-FasterNet-T2.yaml
│  ├─MogaNet
│  │  └─v8
│  │      └─Detect
│  │              yolov8-MogaNet-base.yaml
│  │              yolov8-MogaNet-large.yaml
│  │              yolov8-MogaNet-small.yaml
│  │              yolov8-MogaNet-tiny.yaml
│  │              yolov8-MogaNet-xlarge.yaml
│  │              yolov8-MogaNet-xtiny.yaml
│  ├─ParCNetv2
│  │  └─v8
│  │      └─Detect
│  │              yolov8-ParCNetv2-B.yaml
│  │              yolov8-ParCNetv2-S.yaml
│  │              yolov8-ParCNetv2-T.yaml
│  │              yolov8-ParCNetv2-XT.yaml
│  ├─PartialNet
│  │  └─v8
│  │      └─Detect
│  │              yolov8-PartialNet-L.yaml
│  │              yolov8-PartialNet-M.yaml
│  │              yolov8-PartialNet-S.yaml
│  ├─StripNet
│  │  └─v8
│  │      └─Detect
│  │              yolov8-StripNet-S.yaml
│  │              yolov8-StripNet-T.yaml
│  └─vHeat
│      └─v8
│          └─Detect
│                  yolov8-vHeat-B.yaml
│                  yolov8-vHeat-S.yaml
│                  yolov8-vHeat-T.yaml
├─PicoDet
│  ├─Detect
│  │      PicoDet-l.yaml
│  │      PicoDet-m.yaml
│  │      PicoDet-n.yaml
│  │      PicoDet-s.yaml
│  │      PicoDet-t.yaml
│  │      PicoDet-x.yaml
│  ├─OBB
│  │      PicoDet-l-obb.yaml
│  │      PicoDet-m-obb.yaml
│  │      PicoDet-n-obb.yaml
│  │      PicoDet-s-obb.yaml
│  │      PicoDet-t-obb.yaml
│  │      PicoDet-x-obb.yaml
│  ├─Pose
│  │      PicoDet-l-pose.yaml
│  │      PicoDet-m-pose.yaml
│  │      PicoDet-n-pose.yaml
│  │      PicoDet-s-pose.yaml
│  │      PicoDet-t-pose.yaml
│  │      PicoDet-x-pose.yaml
│  └─Segment
│          PicoDet-l-seg.yaml
│          PicoDet-m-seg.yaml
│          PicoDet-n-seg.yaml
│          PicoDet-s-seg.yaml
│          PicoDet-t-seg.yaml
│          PicoDet-x-seg.yaml
├─ppyoloe
│  ├─Detect
│  │      PPyoloE-l.yaml
│  │      PPyoloE-m.yaml
│  │      PPyoloE-s.yaml
│  │      PPyoloE-x.yaml
│  ├─OBB
│  │      PPyoloE-l-obb.yaml
│  │      PPyoloE-m-obb.yaml
│  │      PPyoloE-s-obb.yaml
│  │      PPyoloE-x-obb.yaml
│  ├─Pose
│  │      PPyoloE-l-pose.yaml
│  │      PPyoloE-m-pose.yaml
│  │      PPyoloE-s-pose.yaml
│  │      PPyoloE-x-pose.yaml
│  └─Segment
│          PPyoloE-l-seg.yaml
│          PPyoloE-m-seg.yaml
│          PPyoloE-s-seg.yaml
│          PPyoloE-x-seg.yaml
├─pst
│  ├─Classify
│  │      r101-cls-pst.yaml
│  │      r18-cls-pst.yaml
│  │      r50-cls-pst.yaml
│  └─Detect
│          r101-pst.yaml
│          r18-pst.yaml
│          r50-pst.yaml
├─R
│  ├─Classify
│  │      yoloR-cls-d6.yaml
│  │      yoloR-cls-e6.yaml
│  │      yoloR-cls-p6.yaml
│  │      yoloR-cls-w6.yaml
│  │      yoloR-csp-cls.yaml
│  │      yoloR-csp-x-cls.yaml
│  ├─Detect
│  │      r50-csp.yaml
│  │      x50-csp.yaml
│  │      yoloR-csp-rtdetr.yaml
│  │      yoloR-csp-x-rtdetr.yaml
│  │      yoloR-csp-x.yaml
│  │      yoloR-csp.yaml
│  │      yoloR-d6.yaml
│  │      yoloR-e6.yaml
│  │      yoloR-p6.yaml
│  │      yoloR-s2d.yaml
│  │      yoloR-w6.yaml
│  ├─OBB
│  │      r50-csp-obb.yaml
│  │      x50-csp-obb.yaml
│  │      yoloR-csp-obb.yaml
│  │      yoloR-csp-x-obb.yaml
│  │      yoloR-obb-d6.yaml
│  │      yoloR-obb-e6.yaml
│  │      yoloR-obb-p6.yaml
│  │      yoloR-obb-s2d.yaml
│  │      yoloR-obb-w6.yaml
│  ├─Pose
│  │      r50-csp-pose.yaml
│  │      x50-csp-pose.yaml
│  │      yoloR-csp-pose.yaml
│  │      yoloR-csp-x-pose.yaml
│  │      yoloR-pose-d6.yaml
│  │      yoloR-pose-e6.yaml
│  │      yoloR-pose-p6.yaml
│  │      yoloR-pose-s2d.yaml
│  │      yoloR-pose-w6.yaml
│  └─Segment
│          r50-csp-seg.yaml
│          x50-csp-seg.yaml
│          yoloR-csp-seg.yaml
│          yoloR-csp-x-seg.yaml
│          yoloR-seg-d6.yaml
│          yoloR-seg-e6.yaml
│          yoloR-seg-p6.yaml
│          yoloR-seg-s2d.yaml
│          yoloR-seg-w6.yaml
├─rcs-yolo
│  └─Detect
│          RCS-yolo.yaml
│          RCS3-yolo.yaml
├─rt-detr
│  ├─Detect
│  │  │  rtdetr-l.yaml
│  │  │  rtdetr-resnet101.yaml
│  │  │  rtdetr-resnet50.yaml
│  │  │  rtdetr-x.yaml
│  │  │  rtdetrv4-l-ecdet.yaml
│  │  │  rtdetrv4-l.yaml
│  │  │  rtdetrv4-m-ecdet.yaml
│  │  │  rtdetrv4-m.yaml
│  │  │  rtdetrv4-s-ecdet.yaml
│  │  │  rtdetrv4-s.yaml
│  │  │  rtdetrv4-x-ecdet.yaml
│  │  │  rtdetrv4-x.yaml
│  │  └─upstream
│  │          rtdetr-l.yaml
│  │          rtdetr-resnet101.yaml
│  │          rtdetr-resnet50.yaml
│  │          rtdetr-x.yaml
│  ├─Pose
│  │      rtdetrv4-l-pose.yaml
│  │      rtdetrv4-m-pose.yaml
│  │      rtdetrv4-s-pose.yaml
│  │      rtdetrv4-x-pose.yaml
│  └─Segment
│          rtdetrv4-l-seg.yaml
│          rtdetrv4-m-seg.yaml
│          rtdetrv4-s-seg.yaml
│          rtdetrv4-x-seg.yaml
├─RTMDet
│  ├─Detect
│  │      RTMDet-l.yaml
│  │      RTMDet-m.yaml
│  │      RTMDet-n.yaml
│  │      RTMDet-s.yaml
│  │      RTMDet-t.yaml
│  │      RTMDet-x.yaml
│  ├─OBB
│  │      RTMDet-l-obb.yaml
│  │      RTMDet-m-obb.yaml
│  │      RTMDet-n-obb.yaml
│  │      RTMDet-s-obb.yaml
│  │      RTMDet-t-obb.yaml
│  │      RTMDet-x-obb.yaml
│  ├─Pose
│  │      RTMDet-l-pose.yaml
│  │      RTMDet-m-pose.yaml
│  │      RTMDet-n-pose.yaml
│  │      RTMDet-s-pose.yaml
│  │      RTMDet-t-pose.yaml
│  │      RTMDet-x-pose.yaml
│  └─Segment
│          RTMDet-l-seg.yaml
│          RTMDet-m-seg.yaml
│          RTMDet-n-seg.yaml
│          RTMDet-s-seg.yaml
│          RTMDet-t-seg.yaml
│          RTMDet-x-seg.yaml
├─syolo
│  └─Detect
│          Syolo-s.yaml
│          Syolo.yaml
├─v10
│  └─Detect
│      │  yolov10b.yaml
│      │  yolov10l.yaml
│      │  yolov10m.yaml
│      │  yolov10n-ADNet.yaml
│      │  yolov10n-ADown.yaml
│      │  yolov10n-AIFI.yaml
│      │  yolov10n-AirNet.yaml
│      │  yolov10n-ASF.yaml
│      │  yolov10n-ASFF.yaml
│      │  yolov10n-BiFormer.yaml
│      │  yolov10n-BiFPN.yaml
│      │  yolov10n-C2f-CSPHet.yaml
│      │  yolov10n-C2f-CSPPC.yaml
│      │  yolov10n-C2f-DLKA.yaml
│      │  yolov10n-C2f-DWRSeg.yaml
│      │  yolov10n-C2f-GhostModule.yaml
│      │  yolov10n-C2f-iRMB.yaml
│      │  yolov10n-C2f-MLLABlock.yaml
│      │  yolov10n-C2f-MSBlock.yaml
│      │  yolov10n-C2f-ODConv.yaml
│      │  yolov10n-C2f-OREPA.yaml
│      │  yolov10n-C2f-RepELAN-high.yaml
│      │  yolov10n-C2f-RepELAN-low.yaml
│      │  yolov10n-C2f-SAConv.yaml
│      │  yolov10n-C2f-ScConv.yaml
│      │  yolov10n-C2f-SENetV1.yaml
│      │  yolov10n-C2f-SENetV2.yaml
│      │  yolov10n-C2f-Triple.yaml
│      │  yolov10n-CCFM.yaml
│      │  yolov10n-DAT.yaml
│      │  yolov10n-DLKA.yaml
│      │  yolov10n-DynamicConv.yaml
│      │  yolov10n-EVC.yaml
│      │  yolov10n-FFA.yaml
│      │  yolov10n-FocalModulation.yaml
│      │  yolov10n-HAT.yaml
│      │  yolov10n-HGNet-l.yaml
│      │  yolov10n-HGNet-x.yaml
│      │  yolov10n-IAT.yaml
│      │  yolov10n-iRMB.yaml
│      │  yolov10n-Light-HGNet-l.yaml
│      │  yolov10n-Light-HGNet-x.yaml
│      │  yolov10n-LSKA.yaml
│      │  yolov10n-MBformer.yaml
│      │  yolov10n-MultiSEAM.yaml
│      │  yolov10n-OREPA.yaml
│      │  yolov10n-RCSOSA.yaml
│      │  yolov10n-RepGFPN.yaml
│      │  yolov10n-RIDNet.yaml
│      │  yolov10n-SEAM.yaml
│      │  yolov10n-SENetV2.yaml
│      │  yolov10n-SlimNeck.yaml
│      │  yolov10n-SPDConv.yaml
│      │  yolov10n-SPPELAN.yaml
│      │  yolov10n.yaml
│      │  yolov10s.yaml
│      │  yolov10x.yaml
│      └─upstream
│              yolov10b.yaml
│              yolov10l.yaml
│              yolov10m.yaml
│              yolov10n.yaml
│              yolov10s.yaml
│              yolov10x.yaml
├─v11
│  ├─Classify
│  │      yolov11-cls-pst.yaml
│  │      yolov11-cls-resnet18.yaml
│  │      yolov11-cls.yaml
│  ├─Detect
│  │      yoloe-v11.yaml
│  │      yolov11-AIFI-CCFM.yaml
│  │      yolov11-ASF.yaml
│  │      yolov11-BCN.yaml
│  │      yolov11-BiFPN.yaml
│  │      yolov11-BinaryAttention.yaml
│  │      yolov11-C2PSA-Agent.yaml
│  │      yolov11-C2PSA-CGA.yaml
│  │      yolov11-C2PSA-DAT.yaml
│  │      yolov11-C2PSA-DiT-CCFM.yaml
│  │      yolov11-C2PSA-DiT.yaml
│  │      yolov11-C2PSA-KS.yaml
│  │      yolov11-C2PSA-SENetV2-LightHGNetV2-l-CCFM.yaml
│  │      yolov11-C2PSA-SENetV2-LightHGNetV2-l.yaml
│  │      yolov11-C2PSA_HV_LCA.yaml
│  │      yolov11-C2PSA_HV_LCA_DynamicTanh-CCFM.yaml
│  │      yolov11-C2PSA_HV_LCA_DynamicTanh.yaml
│  │      yolov11-C3k2-ConvNeXtV2Block-BiFPN.yaml
│  │      yolov11-C3K2-DiTBlock.yaml
│  │      yolov11-C3k2-FasterBlock-OREPA-v10Detect.yaml
│  │      yolov11-C3k2-MLLABlock-2-SlimNeck.yaml
│  │      yolov11-C3k2-MLLABlock-2.yaml
│  │      yolov11-C3k2-OREPA-backbone-v10Detect.yaml
│  │      yolov11-C3k2-OREPA-backbone.yaml
│  │      yolov11-C3k2-UIB-CCFM.yaml
│  │      yolov11-C3k2-UIB-FMDI.yaml
│  │      yolov11-C3k2-UIB.yaml
│  │      yolov11-C3k2-WTConv.yaml
│  │      yolov11-CAFormer.yaml
│  │      yolov11-CAS-ViT.yaml
│  │      yolov11-CCFM-C2PSA-DAT-v10Detect.yaml
│  │      yolov11-CCFM-C2PSA-DAT.yaml
│  │      yolov11-CCFM.yaml
│  │      yolov11-Conv2Former.yaml
│  │      yolov11-ConvFormer.yaml
│  │      yolov11-ConViT.yaml
│  │      yolov11-ConvNeXt.yaml
│  │      yolov11-ConvNeXtv2.yaml
│  │      yolov11-COSNet.yaml
│  │      yolov11-CPUBone_AttnRes.yaml
│  │      yolov11-DeBiFormer.yaml
│  │      yolov11-DecoupleNet.yaml
│  │      yolov11-DiT-C3k2-UIB-CCFM.yaml
│  │      yolov11-DiT-C3k2-UIB-FMDI-IDetect.yaml
│  │      yolov11-DiT-C3k2-UIB-FMDI.yaml
│  │      yolov11-DiT-C3k2-WTConv-CCFM.yaml
│  │      yolov11-DiT-CCFM-IDetect.yaml
│  │      yolov11-DiT-CCFM.yaml
│  │      yolov11-DiT.yaml
│  │      yolov11-DSAN-CCFM.yaml
│  │      yolov11-DySnakeConv.yaml
│  │      yolov11-EfficientNet-CCFM-v10Detect.yaml
│  │      yolov11-EfficientNet-OREPA-v10Detect.yaml
│  │      yolov11-EfficientNet.yaml
│  │      yolov11-EfficientNetV1.yaml
│  │      yolov11-EfficientNetV2.yaml
│  │      yolov11-EfficientViM.yaml
│  │      yolov11-EfficientViT_microsoft.yaml
│  │      yolov11-EfficientViT_MIT.yaml
│  │      yolov11-EMO.yaml
│  │      yolov11-EMOv2.yaml
│  │      yolov11-EViT-CCFM.yaml
│  │      yolov11-EViT.yaml
│  │      yolov11-FaNet.yaml
│  │      yolov11-FasterNet.yaml
│  │      yolov11-FastViT.yaml
│  │      yolov11-FAT.yaml
│  │      yolov11-FDConv.yaml
│  │      yolov11-FlashInternImage-CCFM.yaml
│  │      yolov11-FloraNet.yaml
│  │      yolov11-FMDI.yaml
│  │      yolov11-FocalNet.yaml
│  │      yolov11-GCViT.yaml
│  │      yolov11-GhostNetv1.yaml
│  │      yolov11-GhostNetv2.yaml
│  │      yolov11-GLNet.yaml
│  │      yolov11-GroupMixFormer.yaml
│  │      yolov11-GSPN.yaml
│  │      yolov11-HorNet.yaml
│  │      yolov11-hyper.yaml
│  │      yolov11-IdentityFormer.yaml
│  │      yolov11-iFormer.yaml
│  │      yolov11-InceptionNext.yaml
│  │      yolov11-KW_ResNet.yaml
│  │      yolov11-LAE.yaml
│  │      yolov11-LAUDNet.yaml
│  │      yolov11-LCA_DynamicTanh_Concat.yaml
│  │      yolov11-LightHGNetV2-l.yaml
│  │      yolov11-LSKNet.yaml
│  │      yolov11-LSNet.yaml
│  │      yolov11-LWGANet.yaml
│  │      yolov11-MAFPN.yaml
│  │      yolov11-MALA.yaml
│  │      yolov11-Mamba-v10Detect.yaml
│  │      yolov11-Mamba.yaml
│  │      yolov11-MambaOut.yaml
│  │      yolov11-MASF.yaml
│  │      yolov11-MaxViT.yaml
│  │      yolov11-MLLA.yaml
│  │      yolov11-MobileNetv1.yaml
│  │      yolov11-MobileNetv2.yaml
│  │      yolov11-MobileNetv3.yaml
│  │      yolov11-MobileNetv4.yaml
│  │      yolov11-MobileOne.yaml
│  │      yolov11-MobileViTv1.yaml
│  │      yolov11-MobileViTv2.yaml
│  │      yolov11-MogaNet.yaml
│  │      yolov11-MSPANet.yaml
│  │      yolov11-MultiOrderGatedAggregation-CCFM.yaml
│  │      yolov11-NextViT.yaml
│  │      yolov11-NFNet.yaml
│  │      yolov11-OREPA-C2PSA-DAT-v10Detect.yaml
│  │      yolov11-OREPA-v10Detect.yaml
│  │      yolov11-OREPA.yaml
│  │      yolov11-OrthoNet.yaml
│  │      yolov11-OverLoCK.yaml
│  │      yolov11-PKINet.yaml
│  │      yolov11-PolaFormer.yaml
│  │      yolov11-PoolFormer.yaml
│  │      yolov11-PoolFormerv2.yaml
│  │      yolov11-pst.yaml
│  │      yolov11-PVTv2.yaml
│  │      yolov11-QARepVGG.yaml
│  │      yolov11-RandFormer.yaml
│  │      yolov11-RAVLT.yaml
│  │      yolov11-RDNet.yaml
│  │      yolov11-RepGFPN.yaml
│  │      yolov11-RepLKNet.yaml
│  │      yolov11-RepVGG.yaml
│  │      yolov11-RepViT.yaml
│  │      yolov11-ResNet.yaml
│  │      yolov11-ResNet_MoE.yaml
│  │      yolov11-RevCol.yaml
│  │      yolov11-RFAConv.yaml
│  │      yolov11-RGBIR.yaml
│  │      yolov11-RMT.yaml
│  │      yolov11-SBCFormer.yaml
│  │      yolov11-SFSCNet.yaml
│  │      yolov11-SGFormer.yaml
│  │      yolov11-ShuffleNetv2.yaml
│  │      yolov11-SimRepCSP.yaml
│  │      yolov11-SlabPVTv2.yaml
│  │      yolov11-SlabSwinTransformer.yaml
│  │      yolov11-SlimNeck.yaml
│  │      yolov11-SMT.yaml
│  │      yolov11-sn2.yaml
│  │      yolov11-SoftHGNN.yaml
│  │      yolov11-SPANet.yaml
│  │      yolov11-StarNet.yaml
│  │      yolov11-StripMLPNet.yaml
│  │      yolov11-StripNet-sn2.yaml
│  │      yolov11-StripNet.yaml
│  │      yolov11-STViT-CCFM.yaml
│  │      yolov11-STViT.yaml
│  │      yolov11-SwiftFormer.yaml
│  │      yolov11-SwinTransformerv1.yaml
│  │      yolov11-SwinTransformerv2.yaml
│  │      yolov11-TransNeXt.yaml
│  │      yolov11-TransXNet.yaml
│  │      yolov11-UniNeXt-CCFM.yaml
│  │      yolov11-VAN.yaml
│  │      yolov11-VanillaNet.yaml
│  │      yolov11-VGG.yaml
│  │      yolov11-vHeat.yaml
│  │      yolov11-WTConvNeXt.yaml
│  │      yolov11.yaml
│  ├─OBB
│  │      yolov11-DecoupleNet-obb.yaml
│  │      yolov11-obb.yaml
│  ├─Pose
│  │      yoloF-s-rtmopose.yaml
│  │      yolov11-AIFI-CCFM-rtmopose.yaml
│  │      yolov11-BiFPN-pose.yaml
│  │      yolov11-C2PSA-DiT-C3k2-WTConv-CCFM-pose.yaml
│  │      yolov11-C2PSA-MSDA-CCFM-pose.yaml
│  │      yolov11-C2PSA-MSDA-pose.yaml
│  │      yolov11-C3k2-ConvNeXtV2Block-BiFPN-pose.yaml
│  │      yolov11-C3k2-FasterBlock-C2PSA-SENetV2-CCFM-pose.yaml
│  │      yolov11-CCFM-C2PSA-DAT-pose.yaml
│  │      yolov11-CCFM-pose.yaml
│  │      yolov11-CoordConv-BiFPN-pose.yaml
│  │      yolov11-DiT-C3k2-WTConv-CCFM-pose.yaml
│  │      yolov11-EfficientViM-CCFM-pose.yaml
│  │      yolov11-EfficientViT-Microsoft-CCFM-pose.yaml
│  │      yolov11-FasterNet-CCFM-pose.yaml
│  │      yolov11-FasterNet-pose.yaml
│  │      yolov11-FasterViT-AttnRes-rtmopose.yaml
│  │      yolov11-FDConv-AttnRes-rtmopose.yaml
│  │      yolov11-GroupMixFormer-pose.yaml
│  │      yolov11-GSConv-BiFPN-pose.yaml
│  │      yolov11-HierMamba-pose.yaml
│  │      yolov11-hyper-pose.yaml
│  │      yolov11-LightHGNetV2-l-CCFM-pose.yaml
│  │      yolov11-LSNet-CCFM-pose.yaml
│  │      yolov11-LWGANet-CCFM-pose.yaml
│  │      yolov11-MicroViTv2-pose.yaml
│  │      yolov11-MobileOne-BiFPN-Lite-g-ipose.yaml
│  │      yolov11-MobileOne-BiFPN-Lite-g-pose.yaml
│  │      yolov11-PartialNet-CCFM-pose.yaml
│  │      yolov11-pose.yaml
│  │      yolov11-pose26.yaml
│  │      yolov11-RepNeXt-pose.yaml
│  │      yolov11-rtmopose.yaml
│  │      yolov11-rtmpose.yaml
│  │      yolov11-SBCFormer-CCFM-pose.yaml
│  │      yolov11-ShuffleNetV2-pose.yaml
│  │      yolov11-SHViT-CCFM-pose.yaml
│  │      yolov11-SlimNeck-BiFPN-pose.yaml
│  │      yolov11-SwinTransformer-C2PSA-DAT-pose.yaml
│  │      yolov11-SwinTransformer-DiT-pose.yaml
│  │      yolov11-TorchVision_ConvNeXt-AttnRes-rtmopose.yaml
│  │      yolov11-UPA-pose.yaml
│  │      yolov11-vHeat_MoE-CCFM-pose.yaml
│  │      yolov11-WaveFormer-pose.yaml
│  └─Segment
│          yoloe-v11-seg.yaml
│          yolov11-C3k2-FasterBlock-seg.yaml
│          yolov11-C3k2-RepVGG-CCFM-seg.yaml
│          yolov11-C3k2-RepVGG-seg.yaml
│          yolov11-C3k2-SAConv-seg.yaml
│          yolov11-C3k2-WTConv-CCFM-seg.yaml
│          yolov11-C3k2-WTConv-seg.yaml
│          yolov11-CCFM-seg.yaml
│          yolov11-ConvNeXtv2-seg.yaml
│          yolov11-EfficientNetV2-seg.yaml
│          yolov11-GhostNetv2-seg.yaml
│          yolov11-Haar-seg.yaml
│          yolov11-hyper-seg.yaml
│          yolov11-LightHGNetV2-l-seg.yaml
│          yolov11-MobileNetv4-seg.yaml
│          yolov11-MobileViTv2-seg.yaml
│          yolov11-seg.yaml
│          yolov11-WTConvNeXt-seg.yaml
├─v12
│  ├─Classify
│  │      yolov12-cls.yaml
│  ├─Detect
│  │      yolov12-ASF.yaml
│  │      yolov12-CCFM.yaml
│  │      yolov12-Hybrid-TTT-AttnRes.yaml
│  │      yolov12-hyper.yaml
│  │      yolov12-MAFPN.yaml
│  │      yolov12-ShuffleAttention-CCFM.yaml
│  │      yolov12-UniRepLKNet.yaml
│  │      yolov12.yaml
│  ├─OBB
│  │      yolov12-Hybrid-TTT-AttnRes-obb.yaml
│  │      yolov12-obb.yaml
│  ├─Pose
│  │      yolov12-AttnRes-rtmopose.yaml
│  │      yolov12-CCFM-pose.yaml
│  │      yolov12-EMOv2-CCFM-pose.yaml
│  │      yolov12-FasterViT-AttnRes-rtmopose.yaml
│  │      yolov12-Hybrid-TTT-AttnRes-pose.yaml
│  │      yolov12-Hybrid-TTT-AttnRes-pose26.yaml
│  │      yolov12-Hybrid-TTT-AttnRes-rtmopose.yaml
│  │      yolov12-LaSt-rtmopose.yaml
│  │      yolov12-NextViT-AttnRes-rtmopose.yaml
│  │      yolov12-pose.yaml
│  │      yolov12-rtmopose.yaml
│  │      yolov12-TorchVision_ConvNeXt-AttnRes-rtmopose.yaml
│  │      yolov12-TransXNet-CCFM-pose.yaml
│  │      yolov12-TTT-AttnRes-rtmopose.yaml
│  │      yolov12-ViT-5-RoPEMixed-AttnRes-rtmopose.yaml
│  │      yolov12-ViT-5-rtmopose.yaml
│  │      yolov12-ViTTT-AttnRes-rtmopose.yaml
│  └─Segment
│          yolov12-ASF-seg.yaml
│          yolov12-CCFM-seg.yaml
│          yolov12-EfficientViT_MIT-CCFM-seg.yaml
│          yolov12-hyper-seg.yaml
│          yolov12-MobileNetv4-CCFM-seg.yaml
│          yolov12-MobileNetv4-ShuffleAttention-seg.yaml
│          yolov12-seg.yaml
│          yolov12-ShuffleAttention-CCFM-seg.yaml
│          yolov12-UNetv2-CCFM-seg.yaml
│          yolov12-UNetv2-seg.yaml
│          yolov12-UNetv2-ShuffleAttention-seg.yaml
├─v13
│  ├─Detect
│  │      yolov13-sn2.yaml
│  │      yolov13.yaml
│  └─Pose
│          yolov13-pose.yaml
├─v3
│  ├─Classify
│  │      yolov3-cls.yaml
│  │      yolov3-spp-cls.yaml
│  │      yolov3-tiny-cls.yaml
│  ├─Detect
│  │  │  yolov3-rtdetr.yaml
│  │  │  yolov3-spp-rtdetr.yaml
│  │  │  yolov3-spp.yaml
│  │  │  yolov3-tiny-rtdetr.yaml
│  │  │  yolov3-tiny.yaml
│  │  │  yolov3.yaml
│  │  └─upstream
│  │          yolov3-spp.yaml
│  │          yolov3-tiny.yaml
│  │          yolov3.yaml
│  ├─OBB
│  │      yolov3-obb.yaml
│  │      yolov3-spp-obb.yaml
│  │      yolov3-tiny-obb.yaml
│  ├─Pose
│  │      yolov3-pose.yaml
│  │      yolov3-spp-pose.yaml
│  │      yolov3-tiny-pose.yaml
│  └─Segment
│          yolov3-seg.yaml
│          yolov3-spp-seg.yaml
│          yolov3-tiny-seg.yaml
├─v4
│  ├─Classify
│  │      yolov4-csp-cls.yaml
│  │      yolov4-mish-cls.yaml
│  │      yolov4-p6-cls.yaml
│  ├─Detect
│  │      yolov4-csp-rtdetr.yaml
│  │      yolov4-csp.yaml
│  │      yolov4-mish-rtdetr.yaml
│  │      yolov4-mish.yaml
│  │      yolov4-p5.yaml
│  │      yolov4-p6.yaml
│  │      yolov4-p7.yaml
│  ├─OBB
│  │      yolov4-csp-obb.yaml
│  │      yolov4-mish-obb.yaml
│  │      yolov4-obb-p5.yaml
│  │      yolov4-obb-p6.yaml
│  │      yolov4-obb-p7.yaml
│  ├─Pose
│  │      yolov4-csp-pose.yaml
│  │      yolov4-mish-pose.yaml
│  │      yolov4-pose-p5.yaml
│  │      yolov4-pose-p6.yaml
│  │      yolov4-pose-p7.yaml
│  └─Segment
│          yolov4-csp-seg.yaml
│          yolov4-mish-seg.yaml
│          yolov4-seg-p5.yaml
│          yolov4-seg-p6.yaml
│          yolov4-seg-p7.yaml
├─v5
│  ├─Classify
│  │      yolov5-AIFI-cls.yaml
│  │      yolov5-cls-p6.yaml
│  │      yolov5-cls.yaml
│  │      yolov5-PPLCNet-cls.yaml
│  │      yolov5-RepVGG-cls.yaml
│  ├─Detect
│  │  │  yolov5-AIFI.yaml
│  │  │  yolov5-AKConv.yaml
│  │  │  yolov5-BoT3.yaml
│  │  │  yolov5-CAConv.yaml
│  │  │  yolov5-CARAFE.yaml
│  │  │  yolov5-CCFM.yaml
│  │  │  yolov5-CNeB-neck.yaml
│  │  │  yolov5-CoordAtt.yaml
│  │  │  yolov5-CPCA.yaml
│  │  │  yolov5-CrissCrossAttention.yaml
│  │  │  yolov5-D-LKAAttention.yaml
│  │  │  yolov5-DAttention.yaml
│  │  │  yolov5-DCNv2.yaml
│  │  │  yolov5-deconv.yaml
│  │  │  yolov5-Dyample.yaml
│  │  │  yolov5-ECAAttention.yaml
│  │  │  yolov5-EffectiveSE.yaml
│  │  │  yolov5-GAMAttention.yaml
│  │  │  yolov5-goldyolo.yaml
│  │  │  yolov5-hornet-backbone.yaml
│  │  │  yolov5-hornet-neck.yaml
│  │  │  yolov5-ihp.yaml
│  │  │  yolov5-l-mobilenetv3s.yaml
│  │  │  yolov5-LeakyReLU.yaml
│  │  │  yolov5-Lite-c.yaml
│  │  │  yolov5-Lite-e.yaml
│  │  │  yolov5-Lite-g.yaml
│  │  │  yolov5-Lite-s.yaml
│  │  │  yolov5-mobile3s.yaml
│  │  │  yolov5-mobileone-backbone.yaml
│  │  │  yolov5-MobileOne-Lite-g.yaml
│  │  │  yolov5-MobileOne.yaml
│  │  │  yolov5-mobilev3l.yaml
│  │  │  yolov5-ODConvNext.yaml
│  │  │  yolov5-old-p6.yaml
│  │  │  yolov5-old.yaml
│  │  │  yolov5-p2.yaml
│  │  │  yolov5-p34.yaml
│  │  │  yolov5-p6.yaml
│  │  │  yolov5-p7.yaml
│  │  │  yolov5-PPLCNet.yaml
│  │  │  yolov5-RepVGG-A1-backbone.yaml
│  │  │  yolov5-RepVGG.yaml
│  │  │  yolov5-rtdetr.yaml
│  │  │  yolov5-scal-zoom.yaml
│  │  │  yolov5-SEAttention.yaml
│  │  │  yolov5-SegNextAttention.yaml
│  │  │  yolov5-ShuffleAttention.yaml
│  │  │  yolov5-Shufflenetv2.yaml
│  │  │  yolov5-SimSPPF.yaml
│  │  │  yolov5-SKAttention.yaml
│  │  │  yolov5-sn2.yaml
│  │  │  yolov5-SPPCSPC.yaml
│  │  │  yolov5-transformer.yaml
│  │  │  yolov5-TripletAttention.yaml
│  │  │  yolov5-VanillaNet.yaml
│  │  │  yolov5.yaml
│  │  └─upstream
│  │          yolov5-p6.yaml
│  │          yolov5.yaml
│  ├─OBB
│  │      yolov5-AIFI-obb.yaml
│  │      yolov5-AKConv-obb.yaml
│  │      yolov5-CAConv-obb.yaml
│  │      yolov5-CCFM-obb.yaml
│  │      yolov5-CNeB-neck-obb.yaml
│  │      yolov5-CoordAtt-obb.yaml
│  │      yolov5-CPCA-obb.yaml
│  │      yolov5-CrissCrossAttention-obb.yaml
│  │      yolov5-D-LKAAttention-obb.yaml
│  │      yolov5-DAttention-obb.yaml
│  │      yolov5-DCNv2-obb.yaml
│  │      yolov5-deconv-obb.yaml
│  │      yolov5-ECAAttention-obb.yaml
│  │      yolov5-EffectiveSE-obb.yaml
│  │      yolov5-GAMAttention-obb.yaml
│  │      yolov5-goldyolo-obb.yaml
│  │      yolov5-hornet-backbone-obb.yaml
│  │      yolov5-hornet-neck-obb.yaml
│  │      yolov5-l-mobilenetv3s-obb.yaml
│  │      yolov5-LeakyReLU-obb.yaml
│  │      yolov5-Lite-c-obb.yaml
│  │      yolov5-Lite-e-obb.yaml
│  │      yolov5-Lite-g-obb.yaml
│  │      yolov5-Lite-s-obb.yaml
│  │      yolov5-mobile3s-obb.yaml
│  │      yolov5-mobileone-backbone-obb.yaml
│  │      yolov5-mobilev3l-obb.yaml
│  │      yolov5-obb-p2.yaml
│  │      yolov5-obb-p34.yaml
│  │      yolov5-obb-p6.yaml
│  │      yolov5-obb-p7.yaml
│  │      yolov5-obb.yaml
│  │      yolov5-PPLCNet-obb.yaml
│  │      yolov5-RepVGG-A1-backbone-obb.yaml
│  │      yolov5-RepVGG-obb.yaml
│  │      yolov5-SEAttention-obb.yaml
│  │      yolov5-SegNextAttention-obb.yaml
│  │      yolov5-ShuffleAttention-obb.yaml
│  │      yolov5-Shufflenetv2-obb.yaml
│  │      yolov5-SimSPPF-obb.yaml
│  │      yolov5-SKAttention-obb.yaml
│  │      yolov5-SPPCSPC-obb.yaml
│  │      yolov5-transformer-obb.yaml
│  │      yolov5-TripletAttention-obb.yaml
│  ├─Pose
│  │      yolov5-AIFI-pose.yaml
│  │      yolov5-AKConv-pose.yaml
│  │      yolov5-boost-pose.yaml
│  │      yolov5-CAConv-pose.yaml
│  │      yolov5-CCFM-pose.yaml
│  │      yolov5-CNeB-neck-pose.yaml
│  │      yolov5-CoordAtt-pose.yaml
│  │      yolov5-CPCA-pose.yaml
│  │      yolov5-CrissCrossAttention-pose.yaml
│  │      yolov5-D-LKAAttention-pose.yaml
│  │      yolov5-DAttention-pose.yaml
│  │      yolov5-DCNv2-pose.yaml
│  │      yolov5-deconv-pose.yaml
│  │      yolov5-ECAAttention-pose.yaml
│  │      yolov5-EffectiveSE-pose.yaml
│  │      yolov5-GAMAttention-pose.yaml
│  │      yolov5-goldyolo-pose.yaml
│  │      yolov5-hornet-backbone-pose.yaml
│  │      yolov5-hornet-neck-pose.yaml
│  │      yolov5-l-mobilenetv3s-pose.yaml
│  │      yolov5-LeakyReLU-pose.yaml
│  │      yolov5-Lite-c-pose.yaml
│  │      yolov5-Lite-e-pose.yaml
│  │      yolov5-Lite-g-pose.yaml
│  │      yolov5-Lite-s-pose.yaml
│  │      yolov5-mobile3s-pose.yaml
│  │      yolov5-mobileone-backbone-pose.yaml
│  │      yolov5-mobilev3l-pose.yaml
│  │      yolov5-old-pose-p6.yaml
│  │      yolov5-pose-p2.yaml
│  │      yolov5-pose-p34.yaml
│  │      yolov5-pose-p6.yaml
│  │      yolov5-pose-p7.yaml
│  │      yolov5-pose.yaml
│  │      yolov5-PPLCNet-pose.yaml
│  │      yolov5-RepVGG-A1-backbone-pose.yaml
│  │      yolov5-RepVGG-pose.yaml
│  │      yolov5-SEAttention-pose.yaml
│  │      yolov5-SegNextAttention-pose.yaml
│  │      yolov5-ShuffleAttention-pose.yaml
│  │      yolov5-Shufflenetv2-pose.yaml
│  │      yolov5-SimSPPF-pose.yaml
│  │      yolov5-SKAttention-pose.yaml
│  │      yolov5-SPPCSPC-pose.yaml
│  │      yolov5-transformer-pose.yaml
│  │      yolov5-TripletAttention-pose.yaml
│  └─Segment
│          yolov5-AIFI-seg.yaml
│          yolov5-AKConv-seg.yaml
│          yolov5-BoT3-seg.yaml
│          yolov5-CAConv-seg.yaml
│          yolov5-CARAFE-seg.yaml
│          yolov5-CCFM-seg.yaml
│          yolov5-CNeB-neck-seg.yaml
│          yolov5-CoordAtt-seg.yaml
│          yolov5-CPCA-seg.yaml
│          yolov5-CrissCrossAttention-seg.yaml
│          yolov5-D-LKAAttention-seg.yaml
│          yolov5-DAttention-seg.yaml
│          yolov5-DCNv2-seg.yaml
│          yolov5-deconv-seg.yaml
│          yolov5-Dyample-seg.yaml
│          yolov5-ECAAttention-seg.yaml
│          yolov5-EffectiveSE-seg.yaml
│          yolov5-GAMAttention-seg.yaml
│          yolov5-goldyolo-seg.yaml
│          yolov5-hornet-backbone-seg.yaml
│          yolov5-hornet-neck-seg.yaml
│          yolov5-l-mobilenetv3s-seg.yaml
│          yolov5-LeakyReLU-seg.yaml
│          yolov5-Lite-c-seg.yaml
│          yolov5-Lite-e-seg.yaml
│          yolov5-Lite-g-seg.yaml
│          yolov5-Lite-s-seg.yaml
│          yolov5-mobile3s-seg.yaml
│          yolov5-mobileone-backbone-seg.yaml
│          yolov5-MobileOne-Lite-g-seg.yaml
│          yolov5-MobileOne-seg.yaml
│          yolov5-mobilev3l-seg.yaml
│          yolov5-PPLCNet-seg.yaml
│          yolov5-RepVGG-A1-backbone-seg.yaml
│          yolov5-RepVGG-seg.yaml
│          yolov5-SEAttention-seg.yaml
│          yolov5-seg-p2.yaml
│          yolov5-seg-p34.yaml
│          yolov5-seg-p6.yaml
│          yolov5-seg-p7.yaml
│          yolov5-seg.yaml
│          yolov5-SegNextAttention-seg.yaml
│          yolov5-ShuffleAttention-seg.yaml
│          yolov5-Shufflenetv2-seg.yaml
│          yolov5-SimSPPF-seg.yaml
│          yolov5-SKAttention-seg.yaml
│          yolov5-SPPCSPC-seg.yaml
│          yolov5-transformer-seg.yaml
│          yolov5-Triplet-D-LKAAttention-seg.yaml
│          yolov5-TripletAttention-seg.yaml
├─v6
│  ├─Classify
│  │      yolov6-3.0-cls-p6.yaml
│  │      yolov6-3.0-cls.yaml
│  │      yolov6-4.0-cls-p6.yaml
│  │      yolov6-4.0-cls.yaml
│  ├─Detect
│  │  │  yolov6-3.0-p2.yaml
│  │  │  yolov6-3.0-p34.yaml
│  │  │  yolov6-3.0-p6.yaml
│  │  │  yolov6-3.0-p7.yaml
│  │  │  yolov6-3.0-rtdetr.yaml
│  │  │  yolov6-3.0.yaml
│  │  │  yolov6-4.0-CPCA.yaml
│  │  │  yolov6-4.0-CrissCrossAttention.yaml
│  │  │  yolov6-4.0-D-LKAAttention.yaml
│  │  │  yolov6-4.0-DAttention.yaml
│  │  │  yolov6-4.0-GAMAttention.yaml
│  │  │  yolov6-4.0-p2.yaml
│  │  │  yolov6-4.0-p34.yaml
│  │  │  yolov6-4.0-p6.yaml
│  │  │  yolov6-4.0-p7.yaml
│  │  │  yolov6-4.0-rtdetr.yaml
│  │  │  yolov6-4.0-SEAttention.yaml
│  │  │  yolov6-4.0-SegNextAttention.yaml
│  │  │  yolov6-4.0-ShuffleAttention.yaml
│  │  │  yolov6-4.0-SKAttention.yaml
│  │  │  yolov6-4.0-TripletAttention.yaml
│  │  │  yolov6-4.0.yaml
│  │  │  yolov6.yaml
│  │  └─upstream
│  │          yolov6.yaml
│  ├─OBB
│  │      yolov6-3.0-obb-p2.yaml
│  │      yolov6-3.0-obb-p34.yaml
│  │      yolov6-3.0-obb-p6.yaml
│  │      yolov6-3.0-obb-p7.yaml
│  │      yolov6-3.0-obb.yaml
│  │      yolov6-4.0-CPCA-obb.yaml
│  │      yolov6-4.0-CrissCrossAttention-obb.yaml
│  │      yolov6-4.0-D-LKAAttention-obb.yaml
│  │      yolov6-4.0-DAttention-obb.yaml
│  │      yolov6-4.0-GAMAttention-obb.yaml
│  │      yolov6-4.0-obb-p2.yaml
│  │      yolov6-4.0-obb-p34.yaml
│  │      yolov6-4.0-obb-p6.yaml
│  │      yolov6-4.0-obb-p7.yaml
│  │      yolov6-4.0-obb.yaml
│  │      yolov6-4.0-SEAttention-obb.yaml
│  │      yolov6-4.0-SegNextAttention-obb.yaml
│  │      yolov6-4.0-ShuffleAttention-obb.yaml
│  │      yolov6-4.0-SKAttention-obb.yaml
│  │      yolov6-4.0-TripletAttention-obb.yaml
│  ├─Pose
│  │      yolov6-3.0-pose-p2.yaml
│  │      yolov6-3.0-pose-p34.yaml
│  │      yolov6-3.0-pose-p6.yaml
│  │      yolov6-3.0-pose-p7.yaml
│  │      yolov6-3.0-pose.yaml
│  │      yolov6-4.0-CPCA-pose.yaml
│  │      yolov6-4.0-CrissCrossAttention-pose.yaml
│  │      yolov6-4.0-D-LKAAttention-pose.yaml
│  │      yolov6-4.0-DAttention-pose.yaml
│  │      yolov6-4.0-GAMAttention-pose.yaml
│  │      yolov6-4.0-pose-p2.yaml
│  │      yolov6-4.0-pose-p34.yaml
│  │      yolov6-4.0-pose-p6.yaml
│  │      yolov6-4.0-pose-p7.yaml
│  │      yolov6-4.0-pose.yaml
│  │      yolov6-4.0-SEAttention-pose.yaml
│  │      yolov6-4.0-SegNextAttention-pose.yaml
│  │      yolov6-4.0-ShuffleAttention-pose.yaml
│  │      yolov6-4.0-SKAttention-pose.yaml
│  │      yolov6-4.0-TripletAttention-pose.yaml
│  └─Segment
│          yolov6-3.0-seg-p2.yaml
│          yolov6-3.0-seg-p34.yaml
│          yolov6-3.0-seg-p6.yaml
│          yolov6-3.0-seg-p7.yaml
│          yolov6-3.0-seg.yaml
│          yolov6-4.0-CPCA-seg.yaml
│          yolov6-4.0-CrissCrossAttention-seg.yaml
│          yolov6-4.0-D-LKAAttention-seg.yaml
│          yolov6-4.0-DAttention-seg.yaml
│          yolov6-4.0-GAMAttention-seg.yaml
│          yolov6-4.0-SEAttention-seg.yaml
│          yolov6-4.0-seg-p2.yaml
│          yolov6-4.0-seg-p34.yaml
│          yolov6-4.0-seg-p6.yaml
│          yolov6-4.0-seg-p7.yaml
│          yolov6-4.0-seg.yaml
│          yolov6-4.0-SegNextAttention-seg.yaml
│          yolov6-4.0-ShuffleAttention-seg.yaml
│          yolov6-4.0-SKAttention-seg.yaml
│          yolov6-4.0-TripletAttention-seg.yaml
├─v7
│  ├─Classify
│  │      yolov7-cls-d6.yaml
│  │      yolov7-cls-e6.yaml
│  │      yolov7-cls-e6e.yaml
│  │      yolov7-cls-w6.yaml
│  │      yolov7-cls.yaml
│  │      yolov7-DCNv2-cls.yaml
│  │      yolov7-swin-cls.yaml
│  │      yolov7-tiny-cls.yaml
│  │      yolov7-x-cls.yaml
│  ├─Detect
│  │  │  yolov7-af-i.yaml
│  │  │  yolov7-af.yaml
│  │  │  yolov7-C3C2-CPCA.yaml
│  │  │  yolov7-C3C2-CrissCrossAttention.yaml
│  │  │  yolov7-C3C2-GAMAttention.yaml
│  │  │  yolov7-C3C2-RepVGG.yaml
│  │  │  yolov7-C3C2-ResNet.yaml
│  │  │  yolov7-C3C2-SegNextAttention.yaml
│  │  │  yolov7-C3C2.yaml
│  │  │  yolov7-d6.yaml
│  │  │  yolov7-DCNv2.yaml
│  │  │  yolov7-e6.yaml
│  │  │  yolov7-e6e.yaml
│  │  │  yolov7-goldyolo-simple.yaml
│  │  │  yolov7-goldyolo.yaml
│  │  │  yolov7-MobileOne.yaml
│  │  │  yolov7-RepNCSPELAN.yaml
│  │  │  yolov7-rtdetr.yaml
│  │  │  yolov7-simple.yaml
│  │  │  yolov7-tiny-AKConv.yaml
│  │  │  yolov7-tiny-goldyolo-simple.yaml
│  │  │  yolov7-tiny-goldyolo.yaml
│  │  │  yolov7-tiny-MobileNetv3.yaml
│  │  │  yolov7-tiny-MobileOne.yaml
│  │  │  yolov7-tiny-PPLCNet.yaml
│  │  │  yolov7-tiny-RepNCSPELAN.yaml
│  │  │  yolov7-tiny-rtdetr.yaml
│  │  │  yolov7-tiny-SiLU.yaml
│  │  │  yolov7-tiny-simple.yaml
│  │  │  yolov7-tiny-sn2.yaml
│  │  │  yolov7-tiny.yaml
│  │  │  yolov7-w6.yaml
│  │  │  yolov7-x-rtdetr.yaml
│  │  │  yolov7-x.yaml
│  │  │  yolov7.yaml
│  │  ├─deploy
│  │  │      yolov7-d6.yaml
│  │  │      yolov7-e6.yaml
│  │  │      yolov7-e6e.yaml
│  │  │      yolov7-tiny-silu.yaml
│  │  │      yolov7-tiny.yaml
│  │  │      yolov7-w6.yaml
│  │  │      yolov7-x.yaml
│  │  │      yolov7.yaml
│  │  └─u6
│  │          yolov7-C3C2-CPCA-u6.yaml
│  │          yolov7-C3C2-CrissCrossAttention-u6.yaml
│  │          yolov7-C3C2-GAMAttention-u6.yaml
│  │          yolov7-C3C2-RepVGG-u6.yaml
│  │          yolov7-C3C2-ResNet-u6.yaml
│  │          yolov7-C3C2-SegNextAttention-u6.yaml
│  │          yolov7-C3C2-u6.yaml
│  │          yolov7-DCNv2-u6.yaml
│  │          yolov7-goldyolo-u6.yaml
│  │          yolov7-MobileOne-u6.yaml
│  │          yolov7-RepNCSPELAN-u6.yaml
│  │          yolov7-rtdetr-u6.yaml
│  │          yolov7-u6.yaml
│  ├─OBB
│  │  │  yolov7-af-Iobb.yaml
│  │  │  yolov7-af-obb.yaml
│  │  │  yolov7-C3C2-CPCA-obb.yaml
│  │  │  yolov7-C3C2-CrissCrossAttention-obb.yaml
│  │  │  yolov7-C3C2-GAMAttention-obb.yaml
│  │  │  yolov7-C3C2-obb.yaml
│  │  │  yolov7-C3C2-RepVGG-obb.yaml
│  │  │  yolov7-C3C2-ResNet-obb.yaml
│  │  │  yolov7-C3C2-SegNextAttention-obb.yaml
│  │  │  yolov7-DCNv2-obb.yaml
│  │  │  yolov7-goldyolo-obb.yaml
│  │  │  yolov7-MobileOne-obb.yaml
│  │  │  yolov7-obb-d6.yaml
│  │  │  yolov7-obb-e6.yaml
│  │  │  yolov7-obb-e6e.yaml
│  │  │  yolov7-obb-w6.yaml
│  │  │  yolov7-obb.yaml
│  │  │  yolov7-RepNCSPELAN-obb.yaml
│  │  │  yolov7-simple-obb.yaml
│  │  │  yolov7-tiny-AKConv-obb.yaml
│  │  │  yolov7-tiny-goldyolo-obb.yaml
│  │  │  yolov7-tiny-MobileNetv3-obb.yaml
│  │  │  yolov7-tiny-MobileOne-obb.yaml
│  │  │  yolov7-tiny-obb.yaml
│  │  │  yolov7-tiny-PPLCNet-obb.yaml
│  │  │  yolov7-tiny-RepNCSPELAN-obb.yaml
│  │  │  yolov7-tiny-SiLU-obb.yaml
│  │  │  yolov7-x-obb.yaml
│  │  ├─deploy
│  │  │      yolov7-obb-d6.yaml
│  │  │      yolov7-obb-e6.yaml
│  │  │      yolov7-obb-e6e.yaml
│  │  │      yolov7-obb-w6.yaml
│  │  │      yolov7-obb.yaml
│  │  │      yolov7-tiny-obb.yaml
│  │  │      yolov7-tiny-silu-obb.yaml
│  │  │      yolov7-x-obb.yaml
│  │  └─u6
│  │          yolov7-C3C2-CPCA-obb-u6.yaml
│  │          yolov7-C3C2-CrissCrossAttention-obb-u6.yaml
│  │          yolov7-C3C2-GAMAttention-obb-u6.yaml
│  │          yolov7-C3C2-obb-u6.yaml
│  │          yolov7-C3C2-RepVGG-obb-u6.yaml
│  │          yolov7-C3C2-ResNet-obb-u6.yaml
│  │          yolov7-C3C2-SegNextAttention-obb-u6.yaml
│  │          yolov7-DCNv2-obb-u6.yaml
│  │          yolov7-goldyolo-obb-u6.yaml
│  │          yolov7-MobileOne-obb-u6.yaml
│  │          yolov7-obb-u6.yaml
│  ├─Pose
│  │  │  yolov7-af-ipose.yaml
│  │  │  yolov7-af-pose.yaml
│  │  │  yolov7-C3C2-CPCA-pose.yaml
│  │  │  yolov7-C3C2-CrissCrossAttention-pose.yaml
│  │  │  yolov7-C3C2-GAMAttention-pose.yaml
│  │  │  yolov7-C3C2-pose.yaml
│  │  │  yolov7-C3C2-RepVGG-pose.yaml
│  │  │  yolov7-C3C2-ResNet-pose.yaml
│  │  │  yolov7-C3C2-SegNextAttention-pose.yaml
│  │  │  yolov7-DCNv2-pose.yaml
│  │  │  yolov7-goldyolo-pose.yaml
│  │  │  yolov7-MobileOne-pose.yaml
│  │  │  yolov7-pose-d6.yaml
│  │  │  yolov7-pose-e6.yaml
│  │  │  yolov7-pose-e6e.yaml
│  │  │  yolov7-pose-w6.yaml
│  │  │  yolov7-pose.yaml
│  │  │  yolov7-RepNCSPELAN-pose.yaml
│  │  │  yolov7-simple-pose.yaml
│  │  │  yolov7-tiny-AKConv-pose.yaml
│  │  │  yolov7-tiny-goldyolo-pose.yaml
│  │  │  yolov7-tiny-MobileNetv3-pose.yaml
│  │  │  yolov7-tiny-MobileOne-pose.yaml
│  │  │  yolov7-tiny-pose.yaml
│  │  │  yolov7-tiny-PPLCNet-pose.yaml
│  │  │  yolov7-tiny-RepNCSPELAN-pose.yaml
│  │  │  yolov7-tiny-SiLU-pose.yaml
│  │  │  yolov7-x-pose.yaml
│  │  ├─deploy
│  │  │      yolov7-pose-d6.yaml
│  │  │      yolov7-pose-e6.yaml
│  │  │      yolov7-pose-e6e.yaml
│  │  │      yolov7-pose-w6.yaml
│  │  │      yolov7-pose.yaml
│  │  │      yolov7-tiny-pose.yaml
│  │  │      yolov7-tiny-silu-pose.yaml
│  │  │      yolov7-x-pose.yaml
│  │  └─u6
│  │          yolov7-C3C2-CPCA-pose-u6.yaml
│  │          yolov7-C3C2-CrissCrossAttention-pose-u6.yaml
│  │          yolov7-C3C2-GAMAttention-pose-u6.yaml
│  │          yolov7-C3C2-pose-u6.yaml
│  │          yolov7-C3C2-RepVGG-pose-u6.yaml
│  │          yolov7-C3C2-ResNet-pose-u6.yaml
│  │          yolov7-C3C2-SegNextAttention-pose-u6.yaml
│  │          yolov7-DCNv2-pose-u6.yaml
│  │          yolov7-goldyolo-pose-u6.yaml
│  │          yolov7-MobileOne-pose-u6.yaml
│  │          yolov7-pose-u6.yaml
│  └─Segment
│      │  yolov7-af-iseg.yaml
│      │  yolov7-af-seg.yaml
│      │  yolov7-C3C2-CPCA-seg.yaml
│      │  yolov7-C3C2-CrissCrossAttention-seg.yaml
│      │  yolov7-C3C2-GAMAttention-seg.yaml
│      │  yolov7-C3C2-RepVGG-seg.yaml
│      │  yolov7-C3C2-ResNet-seg.yaml
│      │  yolov7-C3C2-seg.yaml
│      │  yolov7-C3C2-SegNextAttention-seg.yaml
│      │  yolov7-DCNv2-seg.yaml
│      │  yolov7-goldyolo-seg.yaml
│      │  yolov7-goldyolo-simple-seg.yaml
│      │  yolov7-MobileOne-seg.yaml
│      │  yolov7-RepNCSPELAN-seg.yaml
│      │  yolov7-seg-d6.yaml
│      │  yolov7-seg-e6.yaml
│      │  yolov7-seg-e6e.yaml
│      │  yolov7-seg-w6.yaml
│      │  yolov7-seg.yaml
│      │  yolov7-simple-seg.yaml
│      │  yolov7-tiny-AKConv-seg.yaml
│      │  yolov7-tiny-goldyolo-seg.yaml
│      │  yolov7-tiny-goldyolo-simple-seg.yaml
│      │  yolov7-tiny-MobileNetv3-seg.yaml
│      │  yolov7-tiny-MobileOne-seg.yaml
│      │  yolov7-tiny-PPLCNet-seg.yaml
│      │  yolov7-tiny-RepNCSPELAN-seg.yaml
│      │  yolov7-tiny-seg.yaml
│      │  yolov7-tiny-SiLU-seg.yaml
│      │  yolov7-tiny-simple-seg.yaml
│      │  yolov7-x-seg.yaml
│      ├─deploy
│      │      yolov7-seg-d6.yaml
│      │      yolov7-seg-e6.yaml
│      │      yolov7-seg-e6e.yaml
│      │      yolov7-seg-w6.yaml
│      │      yolov7-seg.yaml
│      │      yolov7-tiny-seg.yaml
│      │      yolov7-tiny-silu-seg.yaml
│      │      yolov7-x-seg.yaml
│      └─u6
│              yolov7-C3C2-CPCA-seg-u6.yaml
│              yolov7-C3C2-CrissCrossAttention-seg-u6.yaml
│              yolov7-C3C2-GAMAttention-seg-u6.yaml
│              yolov7-C3C2-RepVGG-seg-u6.yaml
│              yolov7-C3C2-ResNet-seg-u6.yaml
│              yolov7-C3C2-seg-u6.yaml
│              yolov7-C3C2-SegNextAttention-seg-u6.yaml
│              yolov7-DCNv2-seg-u6.yaml
│              yolov7-goldyolo-seg-u6.yaml
│              yolov7-MobileOne-seg-u6.yaml
│              yolov7-seg-u6.yaml
├─v8
│  ├─Classify
│  │  │  yolov8-AIFI-cls.yaml
│  │  │  yolov8-cls-p2.yaml
│  │  │  yolov8-cls-p6.yaml
│  │  │  yolov8-cls-resnet101.yaml
│  │  │  yolov8-cls-resnet50.yaml
│  │  │  yolov8-cls.yaml
│  │  │  yolov8-RepVGG-cls.yaml
│  │  └─upstream
│  │          yolov8-cls.yaml
│  ├─Detect
│  │  │  yoloe-v8.yaml
│  │  │  yolov8-AIFI.yaml
│  │  │  yolov8-AKConv.yaml
│  │  │  yolov8-BlockAttnRes.yaml
│  │  │  yolov8-BoT3.yaml
│  │  │  yolov8-C2f-DAttention.yaml
│  │  │  yolov8-C2f-DRB.yaml
│  │  │  yolov8-C2f-EMBC.yaml
│  │  │  yolov8-C2f-EMSC.yaml
│  │  │  yolov8-C2f-EMSCP.yaml
│  │  │  yolov8-C2f-FasterBlock.yaml
│  │  │  yolov8-C2f-GhostModule-DynamicConv.yaml
│  │  │  yolov8-C2f-MSBlockv2.yaml
│  │  │  yolov8-C2f-OREPA.yaml
│  │  │  yolov8-C2f-REPVGGOREPA.yaml
│  │  │  yolov8-C2f-RetBlock.yaml
│  │  │  yolov8-C2f-RVB-EMA.yaml
│  │  │  yolov8-C2f-RVB.yaml
│  │  │  yolov8-C2f-Star-CAA.yaml
│  │  │  yolov8-C2f-StarNet.yaml
│  │  │  yolov8-C2f-UniRepLKNetBlock.yaml
│  │  │  yolov8-CAConv.yaml
│  │  │  yolov8-ChannelAggregationFFN.yaml
│  │  │  yolov8-CNeB-neck.yaml
│  │  │  yolov8-CoordAtt.yaml
│  │  │  yolov8-CPAarch.yaml
│  │  │  yolov8-CPCA.yaml
│  │  │  yolov8-CrissCrossAttention.yaml
│  │  │  yolov8-D-LKAAttention.yaml
│  │  │  yolov8-DAttention.yaml
│  │  │  yolov8-DCNv2.yaml
│  │  │  yolov8-deconv.yaml
│  │  │  yolov8-DiT-C2f-UIB-FMDI.yaml
│  │  │  yolov8-ECAAttention.yaml
│  │  │  yolov8-EffectiveSE.yaml
│  │  │  yolov8-Extend.yaml
│  │  │  yolov8-Faster-Block-CGLU.yaml
│  │  │  yolov8-Faster-EMA.yaml
│  │  │  yolov8-FasterNet.yaml
│  │  │  yolov8-FBAttnRes.yaml
│  │  │  yolov8-GAMAttention.yaml
│  │  │  yolov8-ghost-p2.yaml
│  │  │  yolov8-ghost-p6.yaml
│  │  │  yolov8-ghost.yaml
│  │  │  yolov8-goldyolo.yaml
│  │  │  yolov8-hornet-backbone.yaml
│  │  │  yolov8-hornet-neck.yaml
│  │  │  yolov8-HWD.yaml
│  │  │  yolov8-l-mobilenetv3s.yaml
│  │  │  yolov8-LCDConv.yaml
│  │  │  yolov8-LeakyReLU.yaml
│  │  │  yolov8-Lite-c.yaml
│  │  │  yolov8-Lite-g.yaml
│  │  │  yolov8-Lite-s.yaml
│  │  │  yolov8-MHSA.yaml
│  │  │  yolov8-MLA.yaml
│  │  │  yolov8-mobile3s.yaml
│  │  │  yolov8-mobileone-backbone.yaml
│  │  │  yolov8-MobileOne.yaml
│  │  │  yolov8-mobilev3l.yaml
│  │  │  yolov8-MogaNet.yaml
│  │  │  yolov8-MSFM.yaml
│  │  │  yolov8-MultiOrderGatedAggregation.yaml
│  │  │  yolov8-ODConvNext.yaml
│  │  │  yolov8-p2.yaml
│  │  │  yolov8-p34.yaml
│  │  │  yolov8-p6.yaml
│  │  │  yolov8-p7.yaml
│  │  │  yolov8-PPLCNet.yaml
│  │  │  yolov8-RepNCSPELAN.yaml
│  │  │  yolov8-RepVGG-A1-backbone.yaml
│  │  │  yolov8-RepVGG.yaml
│  │  │  yolov8-RepViTBlock.yaml
│  │  │  yolov8-rtdetr.yaml
│  │  │  yolov8-SEAttention.yaml
│  │  │  yolov8-SegNextAttention.yaml
│  │  │  yolov8-ShuffleAttention.yaml
│  │  │  yolov8-Shufflenetv2.yaml
│  │  │  yolov8-SimAM.yaml
│  │  │  yolov8-SimSPPF.yaml
│  │  │  yolov8-SKAttention.yaml
│  │  │  yolov8-sn2.yaml
│  │  │  yolov8-SPDConv.yaml
│  │  │  yolov8-SPPCSPC.yaml
│  │  │  yolov8-StripNet-sn2.yaml
│  │  │  yolov8-SwinTransformer.yaml
│  │  │  yolov8-TripletAttention.yaml
│  │  │  yolov8-VanillaNet.yaml
│  │  │  yolov8-world.yaml
│  │  │  yolov8-worldv2.yaml
│  │  │  yolov8.yaml
│  │  └─upstream
│  │          yoloe-v8.yaml
│  │          yolov8-ghost-p2.yaml
│  │          yolov8-ghost-p6.yaml
│  │          yolov8-ghost.yaml
│  │          yolov8-p2.yaml
│  │          yolov8-p6.yaml
│  │          yolov8-rtdetr.yaml
│  │          yolov8.yaml
│  ├─OBB
│  │  │  yolov8-AIFI-obb.yaml
│  │  │  yolov8-AKConv-obb.yaml
│  │  │  yolov8-CAConv-obb.yaml
│  │  │  yolov8-CNeB-neck-obb.yaml
│  │  │  yolov8-CPCA-obb.yaml
│  │  │  yolov8-CrissCrossAttention-obb.yaml
│  │  │  yolov8-D-LKAAttention-obb.yaml
│  │  │  yolov8-DAttention-obb.yaml
│  │  │  yolov8-DCNv2-obb.yaml
│  │  │  yolov8-deconv-obb.yaml
│  │  │  yolov8-ECAAttention-obb.yaml
│  │  │  yolov8-EffectiveSE-obb.yaml
│  │  │  yolov8-GAMAttention-obb.yaml
│  │  │  yolov8-goldyolo-obb.yaml
│  │  │  yolov8-hornet-backbone-obb.yaml
│  │  │  yolov8-hornet-neck-obb.yaml
│  │  │  yolov8-l-mobilenetv3s-obb.yaml
│  │  │  yolov8-LeakyReLU-obb.yaml
│  │  │  yolov8-Lite-c-obb.yaml
│  │  │  yolov8-Lite-g-obb.yaml
│  │  │  yolov8-Lite-s-obb.yaml
│  │  │  yolov8-mobile3s-obb.yaml
│  │  │  yolov8-mobileone-backbone-obb.yaml
│  │  │  yolov8-MobileOne-obb.yaml
│  │  │  yolov8-mobilev3l-obb.yaml
│  │  │  yolov8-obb-p2.yaml
│  │  │  yolov8-obb-p34.yaml
│  │  │  yolov8-obb-p6.yaml
│  │  │  yolov8-obb-p7.yaml
│  │  │  yolov8-obb.yaml
│  │  │  yolov8-PPLCNet-obb.yaml
│  │  │  yolov8-RepNCSPELAN-obb.yaml
│  │  │  yolov8-RepVGG-A1-backbone-obb.yaml
│  │  │  yolov8-RepVGG-obb.yaml
│  │  │  yolov8-SEAttention-obb.yaml
│  │  │  yolov8-SegNextAttention-obb.yaml
│  │  │  yolov8-ShuffleAttention-obb.yaml
│  │  │  yolov8-Shufflenetv2-obb.yaml
│  │  │  yolov8-SimAM-obb.yaml
│  │  │  yolov8-SimSPPF-obb.yaml
│  │  │  yolov8-SKAttention-obb.yaml
│  │  │  yolov8-SPPCSPC-obb.yaml
│  │  │  yolov8-TripletAttention-obb.yaml
│  │  └─upstream
│  │          yolov8-obb.yaml
│  ├─Pose
│  │  │  yolov8-AIFI-pose.yaml
│  │  │  yolov8-AKConv-pose.yaml
│  │  │  yolov8-CAConv-pose.yaml
│  │  │  yolov8-CNeB-neck-pose.yaml
│  │  │  yolov8-CoordAtt-pose.yaml
│  │  │  yolov8-CPCA-pose.yaml
│  │  │  yolov8-CrissCrossAttention-pose.yaml
│  │  │  yolov8-D-LKAAttention-pose.yaml
│  │  │  yolov8-DAttention-pose.yaml
│  │  │  yolov8-DCNv2-pose.yaml
│  │  │  yolov8-deconv-pose.yaml
│  │  │  yolov8-ECAAttention-pose.yaml
│  │  │  yolov8-EffectiveSE-pose.yaml
│  │  │  yolov8-GAMAttention-pose.yaml
│  │  │  yolov8-goldyolo-pose.yaml
│  │  │  yolov8-hornet-backbone-pose.yaml
│  │  │  yolov8-hornet-neck-pose.yaml
│  │  │  yolov8-l-mobilenetv3s-pose.yaml
│  │  │  yolov8-LeakyReLU-pose.yaml
│  │  │  yolov8-Lite-c-pose.yaml
│  │  │  yolov8-Lite-g-pose.yaml
│  │  │  yolov8-Lite-s-pose.yaml
│  │  │  yolov8-mobile3s-pose.yaml
│  │  │  yolov8-mobileone-backbone-pose.yaml
│  │  │  yolov8-MobileOne-pose.yaml
│  │  │  yolov8-mobilev3l-pose.yaml
│  │  │  yolov8-neck-moe-pose.yaml
│  │  │  yolov8-pose-p2.yaml
│  │  │  yolov8-pose-p34.yaml
│  │  │  yolov8-pose-p6.yaml
│  │  │  yolov8-pose-p7.yaml
│  │  │  yolov8-pose.yaml
│  │  │  yolov8-PPLCNet-pose.yaml
│  │  │  yolov8-RepNCSPELAN-pose.yaml
│  │  │  yolov8-RepVGG-A1-backbone-pose.yaml
│  │  │  yolov8-RepVGG-pose.yaml
│  │  │  yolov8-SEAttention-pose.yaml
│  │  │  yolov8-SegNextAttention-pose.yaml
│  │  │  yolov8-ShuffleAttention-pose.yaml
│  │  │  yolov8-Shufflenetv2-pose.yaml
│  │  │  yolov8-SimAM-pose.yaml
│  │  │  yolov8-SimSPPF-pose.yaml
│  │  │  yolov8-SKAttention-pose.yaml
│  │  │  yolov8-SPPCSPC-pose.yaml
│  │  │  yolov8-TripletAttention-pose.yaml
│  │  └─upstream
│  │          yolov8-pose-p6.yaml
│  │          yolov8-pose.yaml
│  └─Segment
│      │  yoloe-v8-seg.yaml
│      │  yolov8-AIFI-seg.yaml
│      │  yolov8-AKConv-seg.yaml
│      │  yolov8-BoT3-seg.yaml
│      │  yolov8-C2f-UIB-seg.yaml
│      │  yolov8-CAConv-seg.yaml
│      │  yolov8-CNeB-neck-seg.yaml
│      │  yolov8-CPCA-seg.yaml
│      │  yolov8-CrissCrossAttention-seg.yaml
│      │  yolov8-D-LKAAttention-seg.yaml
│      │  yolov8-DAttention-seg.yaml
│      │  yolov8-DCNv2-seg.yaml
│      │  yolov8-deconv-seg.yaml
│      │  yolov8-ECAAttention-seg.yaml
│      │  yolov8-EffectiveSE-seg.yaml
│      │  yolov8-GAMAttention-seg.yaml
│      │  yolov8-goldyolo-seg.yaml
│      │  yolov8-hornet-backbone-seg.yaml
│      │  yolov8-hornet-neck-seg.yaml
│      │  yolov8-l-mobilenetv3s-seg.yaml
│      │  yolov8-LeakyReLU-seg.yaml
│      │  yolov8-Lite-c-seg.yaml
│      │  yolov8-Lite-g-seg.yaml
│      │  yolov8-Lite-s-seg.yaml
│      │  yolov8-mobile3s-seg.yaml
│      │  yolov8-mobileone-backbone-seg.yaml
│      │  yolov8-MobileOne-seg.yaml
│      │  yolov8-mobilev3l-seg.yaml
│      │  yolov8-MobileViT-seg.yaml
│      │  yolov8-PPLCNet-seg.yaml
│      │  yolov8-RepNCSPELAN-seg.yaml
│      │  yolov8-RepVGG-A1-backbone-seg.yaml
│      │  yolov8-RepVGG-seg.yaml
│      │  yolov8-SEAttention-seg.yaml
│      │  yolov8-seg-p2.yaml
│      │  yolov8-seg-p34.yaml
│      │  yolov8-seg-p6.yaml
│      │  yolov8-seg-p7.yaml
│      │  yolov8-seg.yaml
│      │  yolov8-SegNextAttention-seg.yaml
│      │  yolov8-ShuffleAttention-seg.yaml
│      │  yolov8-Shufflenetv2-seg.yaml
│      │  yolov8-SimAM-seg.yaml
│      │  yolov8-SimSPPF-seg.yaml
│      │  yolov8-SKAttention-seg.yaml
│      │  yolov8-SPPCSPC-seg.yaml
│      │  yolov8-TripletAttention-seg.yaml
│      └─upstream
│              yoloe-v8-seg.yaml
│              yolov8-seg-p6.yaml
│              yolov8-seg.yaml
├─v9
│  ├─Detect
│  │  │  gelan-c-AKConv.yaml
│  │  │  gelan-c-DCNV3RepNCSPELAN4.yaml
│  │  │  gelan-c-DualConv.yaml
│  │  │  gelan-c-FasterRepNCSPELAN.yaml
│  │  │  gelan-c-KANRepNCSPELAN4.yaml
│  │  │  gelan-c-OREPAN.yaml
│  │  │  gelan-c-p2.yaml
│  │  │  gelan-c-p34.yaml
│  │  │  gelan-c-p6.yaml
│  │  │  gelan-c-SCConv.yaml
│  │  │  gelan-c-SPDConv.yaml
│  │  │  gelan-c.yaml
│  │  │  gelan-dual-backbone.yaml
│  │  │  gelan-e.yaml
│  │  │  gelan-m.yaml
│  │  │  gelan-MoE.yaml
│  │  │  gelan-s-DySnakeRepNCSPELAN.yaml
│  │  │  gelan-s-FasterRepNCSPELAN.yaml
│  │  │  gelan-s.yaml
│  │  │  gelan-t.yaml
│  │  │  gelan.yaml
│  │  │  yolov9c.yaml
│  │  │  yolov9e.yaml
│  │  │  yolov9m.yaml
│  │  │  yolov9s.yaml
│  │  │  yolov9t.yaml
│  │  └─u
│  │          yolov9c.yaml
│  │          yolov9e.yaml
│  │          yolov9m.yaml
│  │          yolov9s.yaml
│  │          yolov9t.yaml
│  ├─OBB
│  │  │  gelan-c-AKConv-obb.yaml
│  │  │  gelan-c-dobb.yaml
│  │  │  gelan-c-obb-p2.yaml
│  │  │  gelan-c-obb-p34.yaml
│  │  │  gelan-c-obb-p6.yaml
│  │  │  gelan-c-obb.yaml
│  │  │  gelan-c-OREPAN-obb.yaml
│  │  │  gelan-e-obb.yaml
│  │  │  gelan-m-obb.yaml
│  │  │  gelan-obb.yaml
│  │  │  gelan-s-obb.yaml
│  │  │  gelan-t-obb.yaml
│  │  └─u
│  │          yolov9-c-obb.yaml
│  │          yolov9-e-obb.yaml
│  │          yolov9-obb.yaml
│  ├─Pose
│  │  │  gelan-c-AKConv-pose.yaml
│  │  │  gelan-c-dpose.yaml
│  │  │  gelan-c-OREPAN-pose.yaml
│  │  │  gelan-c-pose-p2.yaml
│  │  │  gelan-c-pose-p34.yaml
│  │  │  gelan-c-pose-p6.yaml
│  │  │  gelan-c-pose.yaml
│  │  │  gelan-c-SPDConv-pose.yaml
│  │  │  gelan-e-pose.yaml
│  │  │  gelan-m-pose.yaml
│  │  │  gelan-pose.yaml
│  │  │  gelan-s-pose.yaml
│  │  │  gelan-t-pose.yaml
│  │  └─u
│  │          yolov9-c-pose.yaml
│  │          yolov9-e-pose.yaml
│  │          yolov9-pose.yaml
│  └─Segment
│      │  gelan-c-AKConv-dseg.yaml
│      │  gelan-c-AKConv-seg.yaml
│      │  gelan-c-dseg.yaml
│      │  gelan-c-OREPAN-dseg.yaml
│      │  gelan-c-OREPAN-seg.yaml
│      │  gelan-c-SCConv-dseg.yaml
│      │  gelan-c-seg-p2.yaml
│      │  gelan-c-seg-p34.yaml
│      │  gelan-c-seg-p6.yaml
│      │  gelan-c-seg.yaml
│      │  gelan-e-dseg.yaml
│      │  gelan-e-seg.yaml
│      │  gelan-m-seg.yaml
│      │  gelan-s-DySnakeRepNCSPELAN4-seg.yaml
│      │  gelan-s-seg.yaml
│      │  gelan-seg.yaml
│      │  gelan-t-seg.yaml
│      │  yolov9c-seg.yaml
│      │  yolov9e-seg.yaml
│      └─u
│              yolov9-c-seg.yaml
│              yolov9-e-seg.yaml
│              yolov9-seg.yaml
├─Vajrav1
│  ├─Detect
│  │      Vajrav1-l.yaml
│  │      Vajrav1-m.yaml
│  │      Vajrav1-n.yaml
│  │      Vajrav1-s.yaml
│  └─Pose
│          Vajrav1-l-pose.yaml
│          Vajrav1-m-pose.yaml
│          Vajrav1-n-pose.yaml
│          Vajrav1-s-pose.yaml
├─X
│  ├─Detect
│  │      yoloX-l-lite-c.yaml
│  │      yoloX-l-lite-g.yaml
│  │      yoloX-l-p6.yaml
│  │      yoloX-l-rtdetr.yaml
│  │      yoloX-l.yaml
│  │      yoloX-m-lite-c.yaml
│  │      yoloX-m-lite-g.yaml
│  │      yoloX-m-p6.yaml
│  │      yoloX-m-rtdetr.yaml
│  │      yoloX-m.yaml
│  │      yoloX-n-lite-c.yaml
│  │      yoloX-n-lite-g.yaml
│  │      yoloX-n-p6.yaml
│  │      yoloX-n-rtdetr.yaml
│  │      yoloX-n.yaml
│  │      yoloX-s-lite-c.yaml
│  │      yoloX-s-lite-g.yaml
│  │      yoloX-s-p6.yaml
│  │      yoloX-s-rtdetr.yaml
│  │      yoloX-s.yaml
│  │      yoloX-t-lite-c.yaml
│  │      yoloX-t-lite-g.yaml
│  │      yoloX-t-p6.yaml
│  │      yoloX-t-rtdetr.yaml
│  │      yoloX-t.yaml
│  │      yoloX-x-lite-c.yaml
│  │      yoloX-x-lite-g.yaml
│  │      yoloX-x-p6.yaml
│  │      yoloX-x-rtdetr.yaml
│  │      yoloX-x.yaml
│  │      yoloXnano-Lite-e.yaml
│  ├─OBB
│  │      yoloX-l-lite-c-obb.yaml
│  │      yoloX-l-lite-g-obb.yaml
│  │      yoloX-l-obb-p6.yaml
│  │      yoloX-l-obb.yaml
│  │      yoloX-m-lite-c-obb.yaml
│  │      yoloX-m-lite-g-obb.yaml
│  │      yoloX-m-obb-p6.yaml
│  │      yoloX-m-obb.yaml
│  │      yoloX-n-lite-c-obb.yaml
│  │      yoloX-n-lite-g-obb.yaml
│  │      yoloX-n-obb-p6.yaml
│  │      yoloX-n-obb.yaml
│  │      yoloX-s-lite-c-obb.yaml
│  │      yoloX-s-lite-g-obb.yaml
│  │      yoloX-s-obb-p6.yaml
│  │      yoloX-s-obb.yaml
│  │      yoloX-t-lite-c-obb.yaml
│  │      yoloX-t-lite-g-obb.yaml
│  │      yoloX-t-obb-p6.yaml
│  │      yoloX-t-obb.yaml
│  │      yoloX-x-lite-c-obb.yaml
│  │      yoloX-x-lite-g-obb.yaml
│  │      yoloX-x-obb-p6.yaml
│  │      yoloX-x-obb.yaml
│  ├─Pose
│  │      yoloX-l-lite-c-pose.yaml
│  │      yoloX-l-lite-g-pose.yaml
│  │      yoloX-l-pose-p6.yaml
│  │      yoloX-l-pose.yaml
│  │      yoloX-m-lite-c-pose.yaml
│  │      yoloX-m-lite-g-pose.yaml
│  │      yoloX-m-pose-p6.yaml
│  │      yoloX-m-pose.yaml
│  │      yoloX-n-lite-c-pose.yaml
│  │      yoloX-n-lite-g-pose.yaml
│  │      yoloX-n-pose-p6.yaml
│  │      yoloX-n-pose.yaml
│  │      yoloX-s-lite-c-pose.yaml
│  │      yoloX-s-lite-g-pose.yaml
│  │      yoloX-s-pose-p6.yaml
│  │      yoloX-s-pose.yaml
│  │      yoloX-t-lite-c-pose.yaml
│  │      yoloX-t-lite-g-pose.yaml
│  │      yoloX-t-pose-p6.yaml
│  │      yoloX-t-pose.yaml
│  │      yoloX-x-lite-c-pose.yaml
│  │      yoloX-x-lite-g-pose.yaml
│  │      yoloX-x-pose-p6.yaml
│  │      yoloX-x-pose.yaml
│  └─Segment
│          yoloX-l-lite-c-seg.yaml
│          yoloX-l-lite-g-seg.yaml
│          yoloX-l-seg-p6.yaml
│          yoloX-l-seg.yaml
│          yoloX-m-lite-c-seg.yaml
│          yoloX-m-lite-g-seg.yaml
│          yoloX-m-seg-p6.yaml
│          yoloX-m-seg.yaml
│          yoloX-n-lite-c-seg.yaml
│          yoloX-n-lite-g-seg.yaml
│          yoloX-n-seg-p6.yaml
│          yoloX-n-seg.yaml
│          yoloX-s-lite-c-seg.yaml
│          yoloX-s-lite-g-seg.yaml
│          yoloX-s-seg-p6.yaml
│          yoloX-s-seg.yaml
│          yoloX-t-lite-c-seg.yaml
│          yoloX-t-lite-g-seg.yaml
│          yoloX-t-seg-p6.yaml
│          yoloX-t-seg.yaml
│          yoloX-x-lite-c-seg.yaml
│          yoloX-x-lite-g-seg.yaml
│          yoloX-x-seg-p6.yaml
│          yoloX-x-seg.yaml
├─yolact
│  └─Segment
│          yolact-cspdarknet53.yaml
│          yolact-resnet101.yaml
│          yolact-resnet50.yaml
├─yolo-ulm
│  └─Pose
│          yolo-ULM-s-rlepose.yaml
│          yolo-ULM-s-rtmopose.yaml
├─yolo-world
│  └─Detect
│          yolov8-world.yaml
│          yolov8-worldv2.yaml
└─yoloe
    ├─Detect
    │      yoloe-26.yaml
    │      yoloe-v11.yaml
    │      yoloe-v8.yaml
    └─Segment
            yoloe-26-seg.yaml
            yoloe-v11-seg.yaml
            yoloe-v8-seg.yaml
```
