"""Label-free H2ViT backbone distillation. See H2-DETR §3.3 and supplementary table S2."""

from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image, ImageOps
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import transforms as T

from ultralytics.utils.torch_utils import torch_distributed_zero_first

from ..dinov3_backbone import load_lightly_vit
from ..hgnetv2 import ImageNetNormalize
from .alignment import H2Alignment
from .backbone import H2_PRESETS, H2ViTBackbone, load_h2_weights


class H2DINOv3Teacher(nn.Module):
    """Frozen full-resolution DINOv3 teacher for standalone H2ViT pretraining."""

    def __init__(self, model_name, weights=None):
        super().__init__()
        self.model = load_lightly_vit(model_name, weights)
        if self.model.patch_size() != 16:
            raise ValueError("H2-DETR requires a stride-16 DINOv3 ViT.")
        self.teacher_feature_dim = 2 * int(self.model.feature_dim())
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3 or images.shape[-2] % 16 or images.shape[-1] % 16:
            raise ValueError("H2-DETR needs RGB BCHW images with H and W divisible by 16.")
        h, w = images.shape[-2:]
        images = (images.float() - self.mean) / self.std
        # LightlyTrain 0.17.0 removes CLS/register tokens and concatenates the last n blocks in order.
        features = self.model.forward_features(images, n_blocks=2)["features"]
        expected = (images.shape[0], self.teacher_feature_dim, h // 16, w // 16)
        if features.shape != expected:
            raise RuntimeError(f"Expected DINOv3 L-1/L patch maps of shape {expected}, got {features.shape}.")
        return features.detach()


class UnlabeledImages(Dataset):
    """Allow flat COCO folders and nested ImageNet directories in one run."""

    def __init__(self, roots, size):
        self.paths = []
        for root in roots:
            root = Path(root).expanduser()
            if not root.is_dir():
                raise NotADirectoryError(root)
            images = sorted(
                p
                for p in root.rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"} and p.is_file()
            )
            if not images:
                raise ValueError(f"No supported images under {root}")
            self.paths.extend(images)
        self.transform = T.Compose(
            [
                T.RandomResizedCrop(size, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                T.RandomGrayscale(p=0.2),
                T.RandomApply([T.GaussianBlur(2 * (size // 20) + 1, sigma=(0.1, 2.0))], p=0.5),
                T.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            return self.transform(ImageOps.exif_transpose(im).convert("RGB"))


class PretrainStudent(nn.Module):
    """Train the native backbone without a detection neck, class labels or detection projections."""

    def __init__(self, scale, teacher_dim, hidden_dim=None):
        super().__init__()
        self.normalize = ImageNetNormalize()
        self.backbone = H2ViTBackbone(scale=scale).backbone
        self.adaptor = H2Alignment(self.backbone.out_channels, teacher_dim, hidden_dim)

    def forward(self, images, target):
        return self.adaptor(self.backbone(self.normalize(images)), target)


def schedule(step, steps, warmup, peak):
    """Linear warm-up followed by cosine decay to 0.001 of the peak, indexed from zero."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(steps - warmup - 1, 1)
    return peak * (0.001 + 0.999 * 0.5 * (1 + math.cos(math.pi * progress)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", nargs="+", required=True, help="One or more directories of unlabeled training images.")
    p.add_argument("--scale", choices=tuple(H2_PRESETS), default="s")
    p.add_argument("--teacher", help="LightlyTrain DINOv3 name. Defaults to ViT-S/16 for S/M and ViT-B/16 for L/X.")
    p.add_argument("--teacher-weights", help="Local DINOv3 ViT weights for LightlyTrain.")
    p.add_argument("--hidden-dim", type=int, help="Width of the two-layer adaptor.")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--warmup", type=float, default=5.0, help="Warm-up in epochs.")
    p.add_argument("--batch", type=int, default=128, help="Total batch across all ranks.")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument(
        "--base-lr", type=float, help="Reference peak LR at batch 1536. Defaults to 4 for S/M and 9 for L/X."
    )
    p.add_argument("--mixup", type=float, default=0.8, help="Beta distribution alpha. Use 0 to disable.")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0. Use torchrun for DDP.")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", help="Use CUDA float16 autocast with dynamic loss scaling.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, help="Output directory (default runs/h2distill/<scale>).")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--init", help="Initial H2ViT weights: auto, seg, or a local .pth.")
    g.add_argument("--resume", type=Path, help="Resume a pretraining last.pt. Use the same model settings.")
    args = p.parse_args(argv)
    if min(args.epochs, args.batch, args.imgsz) < 1 or args.imgsz % 32 or args.workers < 0:
        p.error("Use positive epochs and batch, a positive multiple of 32 for imgsz and nonnegative workers.")
    if args.warmup < 0 or args.mixup < 0 or (args.base_lr is not None and args.base_lr <= 0):
        p.error("Invalid warmup, mixup or base LR.")
    args.teacher = args.teacher or ("dinov3/vits16" if args.scale in ("s", "m") else "dinov3/vitb16")
    args.base_lr = args.base_lr or (4.0 if args.scale in ("s", "m") else 9.0)
    args.out = args.out or Path("runs/h2distill") / args.scale
    return args


def save_atomic(state, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def run(args, device, rank, world):
    from lightly.utils.lars import LARS

    if args.batch % world:
        raise ValueError("Global batch must be divisible by WORLD_SIZE.")
    batch = args.batch // world
    if args.imgsz == 32 and batch == 1:
        raise ValueError("BatchNorm needs at least two samples per rank at imgsz=32.")
    dataset = UnlabeledImages(args.data, args.imgsz)
    if len(dataset) < args.batch:
        raise ValueError(f"Found {len(dataset)} training images. Use --batch <= {len(dataset)}.")
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
    loader = DataLoader(
        dataset,
        batch_size=batch,
        num_workers=args.workers,
        sampler=sampler,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    torch.manual_seed(args.seed)
    with torch_distributed_zero_first(rank):
        teacher = H2DINOv3Teacher(args.teacher, weights=args.teacher_weights).to(device).eval()
    model = PretrainStudent(args.scale, teacher.teacher_feature_dim, args.hidden_dim)
    if args.init:
        with torch_distributed_zero_first(rank):
            load_h2_weights(model.backbone, args.scale, args.init)
    if world > 1 and device.type == "cuda":
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.to(device).train()
    peak = args.base_lr * math.sqrt(args.batch / 1536)
    groups = [
        {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": 1e-6},
        {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
    ]
    opt = LARS(groups, lr=peak, momentum=0.9, trust_coefficient=0.001)
    amp = args.amp and device.type == "cuda"
    scaler = (
        torch.amp.GradScaler("cuda", enabled=amp)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=amp)
    )
    start = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (ckpt["scale"], ckpt["teacher"]) != (args.scale, args.teacher):
            raise ValueError("Resume requires the same scale and DINOv3 teacher.")
        model.backbone.load_state_dict(ckpt["backbone"])
        model.adaptor.load_state_dict(ckpt["adaptor"])
        opt.load_state_dict(ckpt["optimizer"])
        if amp and ckpt["scaler"]:
            scaler.load_state_dict(ckpt["scaler"])
        start = ckpt["epoch"] + 1
        del ckpt
        if start >= args.epochs:
            raise ValueError(f"Already trained for {start} epochs. Increase --epochs to continue.")
    student = model
    if world > 1:
        student = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    steps = args.epochs * len(loader)
    warmup = min(steps, round(args.warmup * len(loader)))
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        print(
            f"H2ViT-{args.scale.upper()} | {args.teacher} | images={len(dataset)} batch={args.batch} "
            f"world_size={world} peak_lr={peak:.6g} | {args.out}",
            flush=True,
        )

    for epoch in range(start, args.epochs):
        sampler.set_epoch(epoch)
        seed = args.seed + epoch * world + rank
        random.seed(seed)
        torch.manual_seed(seed)
        running = torch.zeros((), device=device)
        for i, images in enumerate(loader):
            lr = schedule(epoch * len(loader) + i, steps, warmup, peak)
            for group in opt.param_groups:
                group["lr"] = lr
            images = images.to(device, non_blocking=True)
            if args.mixup and batch > 1:
                lam = random.betavariate(args.mixup, args.mixup)
                images = torch.lerp(images, images.flip(0), lam)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                # Identical crop and Mixup for teacher and student. Both normalize exactly once.
                target = teacher(images)
                loss = student(images, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite distillation loss at epoch {epoch + 1}, step {i + 1}")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.detach()
            if rank == 0 and (i + 1) % 100 == 0:
                print(
                    f"epoch {epoch + 1} step {i + 1}/{len(loader)} mean_mse={running.item() / (i + 1):.6f}", flush=True
                )
        if world > 1:
            dist.all_reduce(running)
        if rank == 0:
            mean = running.item() / (len(loader) * world)
            print(f"epoch {epoch + 1}/{args.epochs} mse={mean:.6f} lr={lr:.6g}", flush=True)
            state = model.backbone.state_dict()
            save_atomic(state, args.out / (H2_PRESETS[args.scale][0] + ".pth"))
            save_atomic(
                {
                    "backbone": state,
                    "adaptor": model.adaptor.state_dict(),
                    "epoch": epoch,
                    "scale": args.scale,
                    "teacher": args.teacher,
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "mse": mean,
                },
                args.out / "last.pt",
            )
        if world > 1:
            dist.barrier()


def main(argv=None):
    args = parse_args(argv)
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0")) if world > 1 else 0
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]) if world > 1 else (device.index or 0))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
