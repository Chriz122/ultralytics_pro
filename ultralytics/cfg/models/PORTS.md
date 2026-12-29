# Ultra → Pro · Windows

Source · `ultralytics_ultra` @ `6da972e` · [Model index](README.md)

以相對路徑比對兩個目錄，保留 Pro 同路徑的版本。下表列出移入的 95 份設定及調整後的位置。
The comparison keeps existing Pro files for shared paths. The table maps 95 additional configurations to their Windows paths.

## 保留在 Ultra · Exclusions

| Ultra | 原因 / Reason |
|---|---|
| Four MambaVision YAMLs (26 Detect/Pose/Semantic, v11 Segment) | 依賴 / require `selective_scan_cuda` |
| v11 DefMamba Pose | 依賴 / requires `selective_scan_cuda_core` |
| 26/Semantic/yolo26-sem.yaml | Pro 缺少語意分割流程 / no semantic segmentation pipeline |
| Master/v0_8 Pose MoA-MoT (n, s) | 缺少 / missing `C2fMoA`, `C2fMoT` |
| v11 D-FINE, DEIM, DEIM-RTMO | 缺少 / missing `DFINEDetect`, `DEIMDetect`, `DEIMRTMOPose` |
| v11/Classify/test.yaml | 空檔 / empty |

## 相容性 · Compatibility

HierMamba 使用本機 PyTorch 路徑。GELAN-MoE 使用 Pro 的 Detect 頭。BinaryAttention 變體透過 C2PBA 接入，未驗證二值化部署。移植範圍為模型與任務頭，未搬入 Ultra 的蒸餾訓練流程。

HierMamba uses local PyTorch operations. GELAN-MoE uses the Pro Detect head. BinaryAttention variants use C2PBA, with no binary deployment validation. The port covers models and task heads. Ultra’s distillation training pipeline remains separate.

## 移入清單 · Imported configurations

| Ultra | Pro |
|---|---|
| `26/Detect/yolo26-AttnRes.yaml` | [26/Detect/yolo26-AttnRes.yaml](26/Detect/yolo26-AttnRes.yaml) |
| `26/OBB/yolo26-AttnRes-C2PBA-obb.yaml` | [26/OBB/yolo26-AttnRes-C2PBA-obb.yaml](26/OBB/yolo26-AttnRes-C2PBA-obb.yaml) |
| `26/OBB/yolo26-AttnRes-obb.yaml` | [26/OBB/yolo26-AttnRes-obb.yaml](26/OBB/yolo26-AttnRes-obb.yaml) |
| `26/Pose/yolo26-AttnRes-rtmopose.yaml` | [26/Pose/yolo26-AttnRes-rtmopose.yaml](26/Pose/yolo26-AttnRes-rtmopose.yaml) |
| `26/Pose/yolo26-BinaryAttention-rtmopose.yaml` | [26/Pose/yolo26-BinaryAttention-rtmopose.yaml](26/Pose/yolo26-BinaryAttention-rtmopose.yaml) |
| `26/Pose/yolo26-CPUBone-AttnRes-rtmopose.yaml` | [26/Pose/yolo26-CPUBone-AttnRes-rtmopose.yaml](26/Pose/yolo26-CPUBone-AttnRes-rtmopose.yaml) |
| `26/Pose/yolo26-MobileOne-BinaryAttention-rtmopose.yaml` | [26/Pose/yolo26-MobileOne-BinaryAttention-rtmopose.yaml](26/Pose/yolo26-MobileOne-BinaryAttention-rtmopose.yaml) |
| `26/Pose/yolo26-PKINetv2-rtmopose.yaml` | [26/Pose/yolo26-PKINetv2-rtmopose.yaml](26/Pose/yolo26-PKINetv2-rtmopose.yaml) |
| `26/Pose/yolo26-RepNeXt-AttnRes-rtmopose.yaml` | [26/Pose/yolo26-RepNeXt-AttnRes-rtmopose.yaml](26/Pose/yolo26-RepNeXt-AttnRes-rtmopose.yaml) |
| `26/Pose/yolo26-rlepose.yaml` | [26/Pose/yolo26-rlepose.yaml](26/Pose/yolo26-rlepose.yaml) |
| `26/Pose/yolo26-rtmopose.yaml` | [26/Pose/yolo26-rtmopose.yaml](26/Pose/yolo26-rtmopose.yaml) |
| `Master/Pose/yolo-master-AttnRes-s-rlepose.yaml` | [Master/Pose/yolo-master-AttnRes-s-rlepose.yaml](Master/Pose/yolo-master-AttnRes-s-rlepose.yaml) |
| `Master/v0_1/Pose/yolo-master-AttnRes-s-rlepose.yaml` | [Master/v0_1/Pose/yolo-master-AttnRes-s-rlepose.yaml](Master/v0_1/Pose/yolo-master-AttnRes-s-rlepose.yaml) |
| `Master/v0_6/Pose/yolo-master-AttnRes-s-rlepose.yaml` | [Master/v0_6/Pose/yolo-master-AttnRes-s-rlepose.yaml](Master/v0_6/Pose/yolo-master-AttnRes-s-rlepose.yaml) |
| `Master/v0_8/Pose/yolo-master-AttnRes-s-rlepose.yaml` | [Master/v0_8/Pose/yolo-master-AttnRes-s-rlepose.yaml](Master/v0_8/Pose/yolo-master-AttnRes-s-rlepose.yaml) |
| `loopdvr/loopbackbone-riov2-s-obb.yaml` | [loopdvr/OBB/loopbackbone-riov2-s-obb.yaml](loopdvr/OBB/loopbackbone-riov2-s-obb.yaml) |
| `loopdvr/loopbackbone-rtdetrv4-s-pose.yaml` | [loopdvr/Pose/loopbackbone-rtdetrv4-s-pose.yaml](loopdvr/Pose/loopbackbone-rtdetrv4-s-pose.yaml) |
| `loopdvr/loopbackbone-rtdetrv4-s-seg.yaml` | [loopdvr/Segment/loopbackbone-rtdetrv4-s-seg.yaml](loopdvr/Segment/loopbackbone-rtdetrv4-s-seg.yaml) |
| `loopdvr/loopbackbone-rtdetrv4-s.yaml` | [loopdvr/Detect/loopbackbone-rtdetrv4-s.yaml](loopdvr/Detect/loopbackbone-rtdetrv4-s.yaml) |
| `loopdvr/loopdecoder-riov2-s-obb.yaml` | [loopdvr/OBB/loopdecoder-riov2-s-obb.yaml](loopdvr/OBB/loopdecoder-riov2-s-obb.yaml) |
| `loopdvr/loopdecoder-rtdetrv4-s-pose.yaml` | [loopdvr/Pose/loopdecoder-rtdetrv4-s-pose.yaml](loopdvr/Pose/loopdecoder-rtdetrv4-s-pose.yaml) |
| `loopdvr/loopdecoder-rtdetrv4-s-seg.yaml` | [loopdvr/Segment/loopdecoder-rtdetrv4-s-seg.yaml](loopdvr/Segment/loopdecoder-rtdetrv4-s-seg.yaml) |
| `loopdvr/loopdecoder-rtdetrv4-s.yaml` | [loopdvr/Detect/loopdecoder-rtdetrv4-s.yaml](loopdvr/Detect/loopdecoder-rtdetrv4-s.yaml) |
| `loopdvr/loopdvr-riov2-l-obb.yaml` | [loopdvr/OBB/loopdvr-riov2-l-obb.yaml](loopdvr/OBB/loopdvr-riov2-l-obb.yaml) |
| `loopdvr/loopdvr-riov2-m-obb.yaml` | [loopdvr/OBB/loopdvr-riov2-m-obb.yaml](loopdvr/OBB/loopdvr-riov2-m-obb.yaml) |
| `loopdvr/loopdvr-riov2-s-obb.yaml` | [loopdvr/OBB/loopdvr-riov2-s-obb.yaml](loopdvr/OBB/loopdvr-riov2-s-obb.yaml) |
| `loopdvr/loopdvr-riov2-x-obb.yaml` | [loopdvr/OBB/loopdvr-riov2-x-obb.yaml](loopdvr/OBB/loopdvr-riov2-x-obb.yaml) |
| `loopdvr/loopdvr-rtdetrv4-l-pose.yaml` | [loopdvr/Pose/loopdvr-rtdetrv4-l-pose.yaml](loopdvr/Pose/loopdvr-rtdetrv4-l-pose.yaml) |
| `loopdvr/loopdvr-rtdetrv4-l-seg.yaml` | [loopdvr/Segment/loopdvr-rtdetrv4-l-seg.yaml](loopdvr/Segment/loopdvr-rtdetrv4-l-seg.yaml) |
| `loopdvr/loopdvr-rtdetrv4-l.yaml` | [loopdvr/Detect/loopdvr-rtdetrv4-l.yaml](loopdvr/Detect/loopdvr-rtdetrv4-l.yaml) |
| `loopdvr/loopdvr-rtdetrv4-m-pose.yaml` | [loopdvr/Pose/loopdvr-rtdetrv4-m-pose.yaml](loopdvr/Pose/loopdvr-rtdetrv4-m-pose.yaml) |
| `loopdvr/loopdvr-rtdetrv4-m-seg.yaml` | [loopdvr/Segment/loopdvr-rtdetrv4-m-seg.yaml](loopdvr/Segment/loopdvr-rtdetrv4-m-seg.yaml) |
| `loopdvr/loopdvr-rtdetrv4-m.yaml` | [loopdvr/Detect/loopdvr-rtdetrv4-m.yaml](loopdvr/Detect/loopdvr-rtdetrv4-m.yaml) |
| `loopdvr/loopdvr-rtdetrv4-s-pose.yaml` | [loopdvr/Pose/loopdvr-rtdetrv4-s-pose.yaml](loopdvr/Pose/loopdvr-rtdetrv4-s-pose.yaml) |
| `loopdvr/loopdvr-rtdetrv4-s-seg.yaml` | [loopdvr/Segment/loopdvr-rtdetrv4-s-seg.yaml](loopdvr/Segment/loopdvr-rtdetrv4-s-seg.yaml) |
| `loopdvr/loopdvr-rtdetrv4-s.yaml` | [loopdvr/Detect/loopdvr-rtdetrv4-s.yaml](loopdvr/Detect/loopdvr-rtdetrv4-s.yaml) |
| `loopdvr/loopdvr-rtdetrv4-x-pose.yaml` | [loopdvr/Pose/loopdvr-rtdetrv4-x-pose.yaml](loopdvr/Pose/loopdvr-rtdetrv4-x-pose.yaml) |
| `loopdvr/loopdvr-rtdetrv4-x-seg.yaml` | [loopdvr/Segment/loopdvr-rtdetrv4-x-seg.yaml](loopdvr/Segment/loopdvr-rtdetrv4-x-seg.yaml) |
| `loopdvr/loopdvr-rtdetrv4-x.yaml` | [loopdvr/Detect/loopdvr-rtdetrv4-x.yaml](loopdvr/Detect/loopdvr-rtdetrv4-x.yaml) |
| `masf-yolo/Detect/MASF-yolo-n.yaml` | [masf-yolo/Detect/MASF-yolo-n.yaml](masf-yolo/Detect/MASF-yolo-n.yaml) |
| `rt-detr/rtdetrv4-l-ecdet.yaml` | [rt-detr/Detect/rtdetrv4-l-ecdet.yaml](rt-detr/Detect/rtdetrv4-l-ecdet.yaml) |
| `rt-detr/rtdetrv4-l-pose.yaml` | [rt-detr/Pose/rtdetrv4-l-pose.yaml](rt-detr/Pose/rtdetrv4-l-pose.yaml) |
| `rt-detr/rtdetrv4-l-seg.yaml` | [rt-detr/Segment/rtdetrv4-l-seg.yaml](rt-detr/Segment/rtdetrv4-l-seg.yaml) |
| `rt-detr/rtdetrv4-l.yaml` | [rt-detr/Detect/rtdetrv4-l.yaml](rt-detr/Detect/rtdetrv4-l.yaml) |
| `rt-detr/rtdetrv4-m-ecdet.yaml` | [rt-detr/Detect/rtdetrv4-m-ecdet.yaml](rt-detr/Detect/rtdetrv4-m-ecdet.yaml) |
| `rt-detr/rtdetrv4-m-pose.yaml` | [rt-detr/Pose/rtdetrv4-m-pose.yaml](rt-detr/Pose/rtdetrv4-m-pose.yaml) |
| `rt-detr/rtdetrv4-m-seg.yaml` | [rt-detr/Segment/rtdetrv4-m-seg.yaml](rt-detr/Segment/rtdetrv4-m-seg.yaml) |
| `rt-detr/rtdetrv4-m.yaml` | [rt-detr/Detect/rtdetrv4-m.yaml](rt-detr/Detect/rtdetrv4-m.yaml) |
| `rt-detr/rtdetrv4-s-ecdet.yaml` | [rt-detr/Detect/rtdetrv4-s-ecdet.yaml](rt-detr/Detect/rtdetrv4-s-ecdet.yaml) |
| `rt-detr/rtdetrv4-s-pose.yaml` | [rt-detr/Pose/rtdetrv4-s-pose.yaml](rt-detr/Pose/rtdetrv4-s-pose.yaml) |
| `rt-detr/rtdetrv4-s-seg.yaml` | [rt-detr/Segment/rtdetrv4-s-seg.yaml](rt-detr/Segment/rtdetrv4-s-seg.yaml) |
| `rt-detr/rtdetrv4-s.yaml` | [rt-detr/Detect/rtdetrv4-s.yaml](rt-detr/Detect/rtdetrv4-s.yaml) |
| `rt-detr/rtdetrv4-x-ecdet.yaml` | [rt-detr/Detect/rtdetrv4-x-ecdet.yaml](rt-detr/Detect/rtdetrv4-x-ecdet.yaml) |
| `rt-detr/rtdetrv4-x-pose.yaml` | [rt-detr/Pose/rtdetrv4-x-pose.yaml](rt-detr/Pose/rtdetrv4-x-pose.yaml) |
| `rt-detr/rtdetrv4-x-seg.yaml` | [rt-detr/Segment/rtdetrv4-x-seg.yaml](rt-detr/Segment/rtdetrv4-x-seg.yaml) |
| `rt-detr/rtdetrv4-x.yaml` | [rt-detr/Detect/rtdetrv4-x.yaml](rt-detr/Detect/rtdetrv4-x.yaml) |
| `v11/Detect/yolov11-AIFI-CCFM.yaml` | [v11/Detect/yolov11-AIFI-CCFM.yaml](v11/Detect/yolov11-AIFI-CCFM.yaml) |
| `v11/Detect/yolov11-BinaryAttention.yaml` | [v11/Detect/yolov11-BinaryAttention.yaml](v11/Detect/yolov11-BinaryAttention.yaml) |
| `v11/Detect/yolov11-CPUBone_AttnRes.yaml` | [v11/Detect/yolov11-CPUBone_AttnRes.yaml](v11/Detect/yolov11-CPUBone_AttnRes.yaml) |
| `v11/Pose/yoloF-s-rtmopose.yaml` | [v11/Pose/yoloF-s-rtmopose.yaml](v11/Pose/yoloF-s-rtmopose.yaml) |
| `v11/Pose/yolov11-AIFI-CCFM-rtmopose.yaml` | [v11/Pose/yolov11-AIFI-CCFM-rtmopose.yaml](v11/Pose/yolov11-AIFI-CCFM-rtmopose.yaml) |
| `v11/Pose/yolov11-FDConv-AttnRes-rtmopose.yaml` | [v11/Pose/yolov11-FDConv-AttnRes-rtmopose.yaml](v11/Pose/yolov11-FDConv-AttnRes-rtmopose.yaml) |
| `v11/Pose/yolov11-FasterNet-pose.yaml` | [v11/Pose/yolov11-FasterNet-pose.yaml](v11/Pose/yolov11-FasterNet-pose.yaml) |
| `v11/Pose/yolov11-FasterViT-AttnRes-rtmopose.yaml` | [v11/Pose/yolov11-FasterViT-AttnRes-rtmopose.yaml](v11/Pose/yolov11-FasterViT-AttnRes-rtmopose.yaml) |
| `v11/Pose/yolov11-HierMamba-pose.yaml` | [v11/Pose/yolov11-HierMamba-pose.yaml](v11/Pose/yolov11-HierMamba-pose.yaml) |
| `v11/Pose/yolov11-MicroViTv2-pose.yaml` | [v11/Pose/yolov11-MicroViTv2-pose.yaml](v11/Pose/yolov11-MicroViTv2-pose.yaml) |
| `v11/Pose/yolov11-RepNeXt-pose.yaml` | [v11/Pose/yolov11-RepNeXt-pose.yaml](v11/Pose/yolov11-RepNeXt-pose.yaml) |
| `v11/Pose/yolov11-TorchVision_ConvNeXt-AttnRes-rtmopose.yaml` | [v11/Pose/yolov11-TorchVision_ConvNeXt-AttnRes-rtmopose.yaml](v11/Pose/yolov11-TorchVision_ConvNeXt-AttnRes-rtmopose.yaml) |
| `v11/Pose/yolov11-WaveFormer-pose.yaml` | [v11/Pose/yolov11-WaveFormer-pose.yaml](v11/Pose/yolov11-WaveFormer-pose.yaml) |
| `v11/Pose/yolov11-pose26.yaml` | [v11/Pose/yolov11-pose26.yaml](v11/Pose/yolov11-pose26.yaml) |
| `v11/Pose/yolov11-rtmopose.yaml` | [v11/Pose/yolov11-rtmopose.yaml](v11/Pose/yolov11-rtmopose.yaml) |
| `v11/Pose/yolov11-rtmpose.yaml` | [v11/Pose/yolov11-rtmpose.yaml](v11/Pose/yolov11-rtmpose.yaml) |
| `v12/Detect/yolov12-Hybrid-TTT-AttnRes.yaml` | [v12/Detect/yolov12-Hybrid-TTT-AttnRes.yaml](v12/Detect/yolov12-Hybrid-TTT-AttnRes.yaml) |
| `v12/OBB/yolov12-Hybrid-TTT-AttnRes-obb.yaml` | [v12/OBB/yolov12-Hybrid-TTT-AttnRes-obb.yaml](v12/OBB/yolov12-Hybrid-TTT-AttnRes-obb.yaml) |
| `v12/Pose/yolov12-AttnRes-rtmopose.yaml` | [v12/Pose/yolov12-AttnRes-rtmopose.yaml](v12/Pose/yolov12-AttnRes-rtmopose.yaml) |
| `v12/Pose/yolov12-FasterViT-AttnRes-rtmopose.yaml` | [v12/Pose/yolov12-FasterViT-AttnRes-rtmopose.yaml](v12/Pose/yolov12-FasterViT-AttnRes-rtmopose.yaml) |
| `v12/Pose/yolov12-Hybrid-TTT-AttnRes-pose.yaml` | [v12/Pose/yolov12-Hybrid-TTT-AttnRes-pose.yaml](v12/Pose/yolov12-Hybrid-TTT-AttnRes-pose.yaml) |
| `v12/Pose/yolov12-Hybrid-TTT-AttnRes-pose26.yaml` | [v12/Pose/yolov12-Hybrid-TTT-AttnRes-pose26.yaml](v12/Pose/yolov12-Hybrid-TTT-AttnRes-pose26.yaml) |
| `v12/Pose/yolov12-Hybrid-TTT-AttnRes-rtmopose.yaml` | [v12/Pose/yolov12-Hybrid-TTT-AttnRes-rtmopose.yaml](v12/Pose/yolov12-Hybrid-TTT-AttnRes-rtmopose.yaml) |
| `v12/Pose/yolov12-LaSt-rtmopose.yaml` | [v12/Pose/yolov12-LaSt-rtmopose.yaml](v12/Pose/yolov12-LaSt-rtmopose.yaml) |
| `v12/Pose/yolov12-NextViT-AttnRes-rtmopose.yaml` | [v12/Pose/yolov12-NextViT-AttnRes-rtmopose.yaml](v12/Pose/yolov12-NextViT-AttnRes-rtmopose.yaml) |
| `v12/Pose/yolov12-TTT-AttnRes-rtmopose.yaml` | [v12/Pose/yolov12-TTT-AttnRes-rtmopose.yaml](v12/Pose/yolov12-TTT-AttnRes-rtmopose.yaml) |
| `v12/Pose/yolov12-TorchVision_ConvNeXt-AttnRes-rtmopose.yaml` | [v12/Pose/yolov12-TorchVision_ConvNeXt-AttnRes-rtmopose.yaml](v12/Pose/yolov12-TorchVision_ConvNeXt-AttnRes-rtmopose.yaml) |
| `v12/Pose/yolov12-ViT-5-RoPEMixed-AttnRes-rtmopose.yaml` | [v12/Pose/yolov12-ViT-5-RoPEMixed-AttnRes-rtmopose.yaml](v12/Pose/yolov12-ViT-5-RoPEMixed-AttnRes-rtmopose.yaml) |
| `v12/Pose/yolov12-ViT-5-rtmopose.yaml` | [v12/Pose/yolov12-ViT-5-rtmopose.yaml](v12/Pose/yolov12-ViT-5-rtmopose.yaml) |
| `v12/Pose/yolov12-ViTTT-AttnRes-rtmopose.yaml` | [v12/Pose/yolov12-ViTTT-AttnRes-rtmopose.yaml](v12/Pose/yolov12-ViTTT-AttnRes-rtmopose.yaml) |
| `v12/Pose/yolov12-rtmopose.yaml` | [v12/Pose/yolov12-rtmopose.yaml](v12/Pose/yolov12-rtmopose.yaml) |
| `v8/Detect/yolov8-BlockAttnRes.yaml` | [v8/Detect/yolov8-BlockAttnRes.yaml](v8/Detect/yolov8-BlockAttnRes.yaml) |
| `v8/Detect/yolov8-FBAttnRes.yaml` | [v8/Detect/yolov8-FBAttnRes.yaml](v8/Detect/yolov8-FBAttnRes.yaml) |
| `v8/Detect/yolov8-ghost-p2.yaml` | [v8/Detect/yolov8-ghost-p2.yaml](v8/Detect/yolov8-ghost-p2.yaml) |
| `v8/Detect/yolov8-ghost-p6.yaml` | [v8/Detect/yolov8-ghost-p6.yaml](v8/Detect/yolov8-ghost-p6.yaml) |
| `v8/Detect/yolov8-ghost.yaml` | [v8/Detect/yolov8-ghost.yaml](v8/Detect/yolov8-ghost.yaml) |
| `v9/Detect/gelan-MoE.yaml` | [v9/Detect/gelan-MoE.yaml](v9/Detect/gelan-MoE.yaml) |
| `yolo-ulm/Pose/yolo-ULM-s-rlepose.yaml` | [yolo-ulm/Pose/yolo-ULM-s-rlepose.yaml](yolo-ulm/Pose/yolo-ULM-s-rlepose.yaml) |
| `yolo-ulm/Pose/yolo-ULM-s-rtmopose.yaml` | [yolo-ulm/Pose/yolo-ULM-s-rtmopose.yaml](yolo-ulm/Pose/yolo-ULM-s-rtmopose.yaml) |
