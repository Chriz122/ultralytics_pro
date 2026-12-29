# Ultralytics Pro

[繁體中文](README.md) · English · [Model index](ultralytics/cfg/models/README.md) · [Ultra → Pro](ultralytics/cfg/models/PORTS.md)

The Windows catalog contains 1,767 model configurations. Start with your annotation format, then compare candidates on the same validation split. A YAML builds the network. Meaningful predictions require trained weights.

## Choose a model by annotation and use case

| Task | YAMLs | Use case and labels | Start here | What to measure |
|---|---:|---|---|---|
| Classify | 50 | One product or defect grade per image, grouped by class folder | [yolo11-cls](ultralytics/cfg/models/11/Classify/yolo11-cls.yaml) | Per-class recall and confusion |
| Detect | 718 | Stock counts or traffic, one horizontal box per object | [yolo11](ultralytics/cfg/models/11/Detect/yolo11.yaml) | Misses, duplicates and latency |
| OBB | 283 | Ships or tilted parts, four corners per box | [yolo11-obb](ultralytics/cfg/models/11/OBB/yolo11-obb.yaml) | Oriented mAP and crowded scenes |
| Pose | 372 | Motion analysis or landmarks, boxes with ordered keypoints | [yolo11-pose](ultralytics/cfg/models/11/Pose/yolo11-pose.yaml) | Keypoint mAP, occlusions and left/right swaps |
| Segment | 344 | Area per object, one polygon per instance | [yolo11-seg](ultralytics/cfg/models/11/Segment/yolo11-seg.yaml) | Mask mAP, edges and touching objects |

## When to try another architecture
- [yolo26](ultralytics/cfg/models/26/Detect/yolo26.yaml) — Compare with YOLO11 for general detection. Keep splits and training budget fixed and time the entire image pipeline.
- [yolov8-p2](ultralytics/cfg/models/v8/Detect/yolov8-p2.yaml) — For tiny defects or distant targets, try the high-resolution P2 level. Track recall by object size and peak memory.
- [yolov11-CPUBone_AttnRes](ultralytics/cfg/models/v11/Detect/yolov11-CPUBone_AttnRes.yaml) — For CPU deployment, compare warmed-up p95 latency at batch size 1 and the real camera resolution.
- [rtdetrv4-s](ultralytics/cfg/models/rt-detr/Detect/rtdetrv4-s.yaml) — For crowded scenes, compare with [rtdetr-l](ultralytics/cfg/models/rt-detr/Detect/rtdetr-l.yaml). Check query count, detection limits and misses.
- [loopdvr-riov2-s-obb](ultralytics/cfg/models/loopdvr/OBB/loopdvr-riov2-s-obb.yaml) — Compare with YOLO11-OBB for packed elongated objects, including angle errors and runtime.
- [yolo26-rtmopose](ultralytics/cfg/models/26/Pose/yolo26-rtmopose.yaml) — For human pose also try [yolo26-rlepose](ultralytics/cfg/models/26/Pose/yolo26-rlepose.yaml). Check kpt_shape and flip_idx for custom skeletons.
- [yolov8-world](ultralytics/cfg/models/yolo-world/Detect/yolov8-world.yaml) — For changing vocabularies, compare with [yoloe-11](ultralytics/cfg/models/11/Detect/yoloe-11.yaml). Prepare compatible encoders, prompts and weights.

## Windows installation

Run PowerShell from the repository root. Use a dedicated environment because `ultralytics-pro` shares its import name and CLI with `ultralytics`. For CUDA, install a matching PyTorch and TorchVision pair in that environment first.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -c "import ultralytics; print(ultralytics.__file__)"
```

Installation reads [requirements.txt](requirements.txt). Use `pip install .` for a regular install. Legacy tools can use `setup.py`. Package metadata lives in [pyproject.toml](pyproject.toml).

## Check the model first

```python
import torch
from ultralytics import YOLO
from ultralytics.utils import ROOT

cfg = ROOT / "cfg/models/11/Detect/yolo11.yaml"
model = YOLO(cfg)
result = model.predict(torch.rand(1, 3, 256, 256), imgsz=256, device="cpu", verbose=False)[0]
print(model.task, result.boxes.shape)
```

Random inputs and initial weights can produce zero boxes. To detect objects in a photo, use `YOLO("best.pt").predict("image.jpg")` with compatible weights and an image.

## Train with your own data

Run the script from the checkout. Set `data.yaml` to your detection dataset and check train, val and class names. Start with a single process on Windows while validating labels.

```python
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("ultralytics/cfg/models/11/Detect/yolo11.yaml")
    model.train(data="data.yaml", epochs=10, imgsz=640, batch=2, workers=0, device="cpu")
```

## Paths and compatibility
- Paths group each family by task, e.g. `11/Detect` and `Master/v0/Pose`. Use an explicit path for duplicate names. The `upstream/` folder preserves upstream variants. Prefer the folder and head over a historical filename suffix.
- Four fixed-size configurations (GCViT, RandFormer, StripMLPNet and TransNeXt) use 224 × 224 inputs. RGBIR expects aligned RGB and three-channel IR concatenated as `[B, 6, H, W]`. Supply a paired loader for training.
- Two ResNet18 classifiers and two ConvNeXt RTMO configurations request TorchVision `DEFAULT` weights. Allow the first download or prefill the cache.
- Some experimental implementations were missing. FloraNet uses FocalNet Tiny SRF, AirNet uses a simplified RestorationStem and EfficientViM uses M4. DSAN, GSPN and [adapters](ultralytics/nn/modules/catalog.py) use local implementations. Recheck checkpoint keys and shapes and remeasure performance.

## Reproduce the catalog checks

```powershell
.\.venv\Scripts\python.exe -m tools.check_models '11/**/*.yaml' --predict
.\.venv\Scripts\python.exe -m tools.check_models --predict --report models.jsonl
```

Run from the source checkout. Windows CPU checks used Python 3.11, PyTorch 2.14 and TorchVision 0.29. Each YAML uses its default scale and one synthetic tensor at 256 pixels unless fixed. Tests check task selection, finite forward output and prediction fields. Other scales, full training, accuracy, GPU and exports require separate validation.

[YOLO_tools](https://github.com/Chriz122/YOLO_tools) can help with labels and evaluation. Review the [project license](LICENSE) and [third-party notices](THIRD_PARTY_LICENSES.md) before redistribution.
