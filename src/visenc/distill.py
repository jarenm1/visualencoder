"""Feature distillation from a frozen vision teacher (e.g. LingBot-Vision or DINOv3) into a ViT student.

Per pose, every requested appearance view goes through one shared random-resized crop and
flip (so patch grids stay aligned across views and between teacher and student). The
teacher sees the clean crop; the student optionally sees a photometrically corrupted copy.

Targets (cosine loss on CLS and on every patch token):
  own   each view distils the teacher's features of that same view
  mean  every view of a pose distils the view-averaged teacher features, i.e. the student
        is pushed to give one physical state the same representation under any appearance
Unpaired extra images (e.g. real frames) always use `own`.
"""

import argparse
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as TF
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from .data import ImageFolder, PairedViews, Split
from .models import Student, load_encoder, load_student, save_backbone


class UnlabelledArray(Dataset):
    """Prepared RGB frames only; never opens semantic labels or validation data."""

    def __init__(self, path: str | Path, size: tuple[int, int]):
        self.images = np.load(path, mmap_mode="r")
        if self.images.ndim != 4 or self.images.dtype != np.uint8 or self.images.shape[1:] != (*size, 3):
            raise ValueError(
                f"{path}: expected uint8 [N,{size[0]},{size[1]},3], got {self.images.dtype} {self.images.shape}"
            )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.images[index].copy()).permute(2, 0, 1)[None]


def shared_crop(views: torch.Tensor, scale: tuple[float, float]) -> torch.Tensor:
    """views: float [B,V,3,H,W]. One crop+flip per scene, applied to all V views."""
    batch_size, _, _, height, width = views.shape
    ratio = (width / height * 3 / 4, width / height * 4 / 3)
    cropped = torch.empty_like(views)
    for i in range(batch_size):
        top, left, crop_h, crop_w = T.RandomResizedCrop.get_params(views[i, 0], scale, ratio)
        crop = TF.resized_crop(views[i], top, left, crop_h, crop_w, [height, width], antialias=True)
        cropped[i] = TF.horizontal_flip(crop) if torch.rand(()) < 0.5 else crop
    return cropped


class PhotometricAug:
    """Appearance-only corruption for the student input (geometry untouched)."""

    def __init__(self):
        self.jitter = T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8)
        self.gray = T.RandomGrayscale(p=0.1)
        self.blur = T.RandomApply([T.GaussianBlur(9, (0.1, 2.0))], p=0.3)

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        augmented = torch.stack([self.blur(self.gray(self.jitter(image))) for image in images])
        sigma = torch.rand(len(augmented), 1, 1, 1, device=augmented.device) * 0.03
        return (augmented + sigma * torch.randn_like(augmented)).clamp(0, 1)


def cosine_loss(student: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (1.0 - F.cosine_similarity(student.float(), target.float(), dim=-1)).mean()


def _cycle(loader: DataLoader) -> Iterator[torch.Tensor]:
    while True:
        yield from loader


def _build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader | None]:
    paths = [args.data] if isinstance(args.data, (str, Path)) else args.data
    splits = [Split(Path(path)) for path in paths]
    image_size = splits[0].size
    classes = splits[0].meta["classes"]
    if any(split.size != image_size or split.meta["classes"] != classes for split in splits):
        raise ValueError("training splits must have matching image sizes and class definitions")

    poses = ConcatDataset([PairedViews(split, args.views) for split in splits])
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(poses) < args.batch_size:
        raise ValueError("training dataset is smaller than one batch")
    paired_loader = DataLoader(
        poses,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )

    extra_loader: DataLoader | None = None
    if args.extra_images:
        extra_path = Path(args.extra_images)
        extra_dataset: Dataset = (
            UnlabelledArray(extra_path, image_size)
            if extra_path.suffix == ".npy"
            else ImageFolder(extra_path, image_size)
        )
        if args.extra_batch_size < 1 or len(extra_dataset) < args.extra_batch_size:
            raise ValueError("unlabelled dataset must contain at least one positive-sized extra batch")
        extra_loader = DataLoader(
            extra_dataset,
            batch_size=args.extra_batch_size,
            shuffle=True,
            num_workers=args.workers,
            drop_last=True,
            persistent_workers=args.workers > 0,
        )
    return paired_loader, extra_loader


def _build_optimizer(student: Student, lr: float, weight_decay: float) -> torch.optim.AdamW:
    trainable = [param for param in student.parameters() if param.requires_grad]
    decay_params = [param for param in trainable if param.ndim >= 2]
    no_decay_params = [param for param in trainable if param.ndim < 2]
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999))


def _cosine_lr(step: int, total_steps: int, warmup: int, base_lr: float, min_lr_ratio: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def _compute_teacher_targets(
    teacher: nn.Module,
    clean_images: torch.Tensor,
    num_poses: int,
    num_views: int,
    pair_target: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pair_target not in ("own", "mean"):
        raise ValueError(f"unknown pair_target {pair_target!r}; expected 'own' or 'mean'")
    teacher_cls, teacher_patch = teacher(clean_images)
    teacher_cls = F.normalize(teacher_cls.float(), dim=-1)
    teacher_patch = F.normalize(teacher_patch.float(), dim=-1)
    if pair_target == "mean" and num_views > 1:
        paired_count = num_poses * num_views
        paired_cls = (
            teacher_cls[:paired_count]
            .unflatten(0, (num_poses, num_views))
            .mean(dim=1, keepdim=True)
            .expand(-1, num_views, -1)
            .flatten(0, 1)
        )
        paired_patch = (
            teacher_patch[:paired_count]
            .unflatten(0, (num_poses, num_views))
            .mean(dim=1, keepdim=True)
            .expand(-1, num_views, -1, -1)
            .flatten(0, 1)
        )
        teacher_cls = torch.cat([paired_cls, teacher_cls[paired_count:]], dim=0)
        teacher_patch = torch.cat([paired_patch, teacher_patch[paired_count:]], dim=0)
    return teacher_cls, teacher_patch


def _log_step(log_file: TextIO, record: dict[str, int | float]) -> None:
    log_file.write(json.dumps(record) + "\n")
    log_file.flush()
    summary = " ".join(
        f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}"
        for key, value in record.items()
    )
    print(summary, flush=True)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    paired_loader, extra_loader = _build_loaders(args)
    paired_batches = _cycle(paired_loader)
    extra_batches = _cycle(extra_loader) if extra_loader is not None else None

    teacher = load_encoder(args.teacher).to(device).eval().requires_grad_(False)
    backbone = load_student(args.student, args.student_init)
    student = Student(backbone, teacher.dim).to(device).train()
    optimizer = _build_optimizer(student, lr=args.lr, weight_decay=args.weight_decay)
    trainable_params = [param for group in optimizer.param_groups for param in group["params"]]

    photometric = PhotometricAug() if args.student_aug else None
    num_views = len(args.views)
    started = time.perf_counter()

    with (out / "log.jsonl").open("a") as log_file:
        for step in range(args.steps):
            lr = _cosine_lr(step, args.steps, args.warmup, args.lr, args.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr

            views = next(paired_batches).to(device, non_blocking=True).float().div_(255)  # [B,V,3,H,W]
            views = shared_crop(views, (args.crop_min_scale, 1.0))
            batch_size = views.shape[0]
            clean_images = views.flatten(0, 1)  # scene-major: [b0v0, b0v1, b1v0, ...]
            if extra_batches is not None:
                extra_images = next(extra_batches).to(device, non_blocking=True).float().div_(255)
                extra_cropped = shared_crop(extra_images, (args.crop_min_scale, 1.0)).flatten(0, 1)
                clean_images = torch.cat([clean_images, extra_cropped], dim=0)
            student_images = photometric(clean_images) if photometric is not None else clean_images

            with torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_cls, teacher_patch = _compute_teacher_targets(
                    teacher, clean_images, batch_size, num_views, args.pair_target
                )
                student_cls, student_patch = student(student_images)
            loss_cls = cosine_loss(student_cls, teacher_cls)
            loss_patch = cosine_loss(student_patch, teacher_patch)
            loss = args.cls_weight * loss_cls + args.patch_weight * loss_patch

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_grad)
            optimizer.step()

            if step % args.log_every == 0 or step == args.steps - 1:
                elapsed = time.perf_counter() - started
                record = {
                    "step": step,
                    "loss": loss.item(),
                    "loss_cls": loss_cls.item(),
                    "loss_patch": loss_patch.item(),
                    "grad_norm": grad_norm.item(),
                    "lr": lr,
                    "images_per_s": (step + 1) * len(clean_images) / elapsed,
                    "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
                _log_step(log_file, record)
            if (step + 1) % args.save_every == 0 or step == args.steps - 1:
                save(student, out)


def save(student: Student, out: Path) -> None:
    save_backbone(student.backbone, out / "student")
    heads = {
        "cls_head": student.cls_head.state_dict(),
        "patch_head": student.patch_head.state_dict(),
    }
    torch.save(heads, out / "heads.pt")


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", nargs="+", required=True, help="one or more split directories from `visenc data`")
    p.add_argument("--views", nargs="+", default=["random1", "random2"], help="appearance views per pose, e.g. random1 random2")
    p.add_argument("--pair-target", choices=["own", "mean"], default="own")
    p.add_argument("--extra-images", help="folder or prepared RGB .npy of unlabelled training images; own targets")
    p.add_argument("--extra-batch-size", type=int, default=16)
    p.add_argument("--teacher", default="lingbot:large", help="encoder spec (see visenc.models.load_encoder)")
    p.add_argument("--student", default="lingbot:small", help="hf:<id> or lingbot:<variant>; architecture (and weights if pretrained)")
    p.add_argument("--student-init", choices=["pretrained", "random"], default="pretrained")
    p.add_argument("--student-aug", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--crop-min-scale", type=float, default=0.4)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=32, help="poses per step (images = poses x views); ~1.6 GiB + 0.14 GiB/pose")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--cls-weight", type=float, default=1.0)
    p.add_argument("--patch-weight", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="new run directory")
