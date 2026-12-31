"""Smoke-test model YAMLs from the repository root with python -m tools.check_models."""

import argparse
import gc
import json
import logging
from pathlib import Path

import torch

from ultralytics import YOLO
from ultralytics.utils import LOGGER, ROOT, torch_utils


@torch.no_grad()
def check_model(path, predict=False, device="cpu"):
    """Exercise the public constructor, then the underlying module without NMS or weight fusion."""
    torch.manual_seed(0)
    wrapper = YOLO(path)
    model = wrapper.model.to(device).eval()
    task = next((part.lower() for part in path.relative_to(ROOT / "cfg" / "models").parts if part in {"Pose", "OBB", "Classify", "Detect", "Segment"}), None)
    if task is None:
        raise ValueError("YAML is missing its task folder")
    if wrapper.task != task:
        raise ValueError(f"Expected {task}, got {wrapper.task}")
    side = model.yaml.get("fixed_size", 256)
    channels = model.yaml.get("ch", 3)
    image = torch.rand(1, channels, side, side, device=device)
    result = model(image)
    while isinstance(result, (list, tuple)):
        result = result[0]
    if not isinstance(result, torch.Tensor) or not result.numel() or result.shape[0] != 1:
        raise ValueError("Expected a non-empty prediction tensor for one image")
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite predictions")
    if predict:
        results = wrapper.predict(image, imgsz=side, device=device, verbose=False, save=False)
        field = {"detect": "boxes", "classify": "probs", "segment": "boxes", "pose": "keypoints", "obb": "obb"}
        if len(results) != 1 or getattr(results[0], field[wrapper.task]) is None:
            raise ValueError(f"Missing {wrapper.task} results")
    return dict(task=wrapper.task, head=type(model.model[-1]).__name__, input=[channels, side, side], output=list(result.shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pattern", nargs="?", default="**/*.yaml", help="glob relative to ultralytics/cfg/models")
    parser.add_argument("--predict", action="store_true", help="also run the public predictor on a tensor")
    parser.add_argument("--device", default="cpu", help="torch device such as cpu or cuda:0")
    parser.add_argument("--report", type=Path, help="write one JSON record per configuration")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0, help="zero-based worker index")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("expected 0 <= shard < shards")
    root = ROOT / "cfg" / "models"
    paths = sorted(root.glob(args.pattern))[args.shard::args.shards]
    if not paths:
        parser.error("no configurations matched")
    LOGGER.setLevel(logging.ERROR)
    torch_utils.NUM_THREADS = 1
    torch.set_num_threads(1)
    failed = 0
    report = args.report.open("w", encoding="utf-8") if args.report else None
    try:
        for i, path in enumerate(paths, 1):
            record = dict(path=path.relative_to(root).as_posix())
            try:
                record.update(check_model(path, args.predict, args.device))
            except Exception as exc:
                failed += 1
                record["error"] = f"{type(exc).__name__} {exc}"
            if report:
                print(json.dumps(record), file=report, flush=True)
            print(f"[{i}/{len(paths)}] {record['path']} {record.get('error', 'OK')}", flush=True)
            if i % 10 == 0:
                gc.collect()
    finally:
        if report:
            report.close()
    print(f"{len(paths) - failed} passed, {failed} failed")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
