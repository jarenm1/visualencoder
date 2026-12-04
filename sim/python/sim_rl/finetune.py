"""Shared pieces of the two student fine-tuning entry points, ``posttrain`` and ``refine``."""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from visenc.models import Student, load_lingbot, save_backbone

HEAD_DIM = 1024                 # width of the projection heads of a ``visenc distill`` student
HEAD_WEIGHT_DECAY = 1e-4
BACKBONE_WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
DECAY_FLOOR = 0.1               # the cosine schedule ends at this fraction of each base learning rate
LOG_EVERY = 50                  # training steps between logged losses
SALIENCY_GRID = (15, 20)        # patch grid passed to saliency_targets (failures.py and posttrain.py)


def image_array(path, limit=None):
    array = np.load(path, mmap_mode="r")
    if array.dtype != np.uint8 or array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"{path}: expected uint8 [N,H,W,3]")
    return array if limit is None else array[:limit]


def anchor_batch(array, count, generator, device):
    ids = np.sort(generator.choice(len(array), count, replace=False))
    images = torch.from_numpy(np.ascontiguousarray(array[ids])).to(device).permute(0, 3, 1, 2).float().div_(255)
    flip = torch.from_numpy(generator.random(count) < 0.5).to(device)
    return torch.where(flip[:, None, None, None], images.flip(-1), images)


def open_student(base, device):
    """The distilled student of a ``visenc distill`` run, projection heads loaded, every parameter frozen."""
    student = Student(load_lingbot(base / "student", pretrained=True), HEAD_DIM)
    heads = torch.load(base / "heads.pt", map_location="cpu")
    student.cls_head.load_state_dict(heads["cls_head"])
    student.patch_head.load_state_dict(heads["patch_head"])
    return student.requires_grad_(False).to(device)


def last_block_modules(backbone, count):
    """The last ``count`` transformer blocks and the final norm: the modules a fine-tune adapts."""
    blocks = backbone.model.blocks
    return list(blocks[len(blocks) - count:]) + [backbone.model.norm]


def warmup_cosine(optimizer, base_lrs, step, warmup, steps):
    """Linear warmup over ``warmup`` steps, then cosine decay over ``steps`` to DECAY_FLOOR of the base rates."""
    warm = min(1.0, (step + 1) / warmup)
    decay = 0.5 * (1 + math.cos(math.pi * step / steps))
    for group, lr in zip(optimizer.param_groups, base_lrs):
        group["lr"] = lr * warm * (DECAY_FLOOR + 0.9 * decay)


def save_student(student, out):
    """Backbone and projection heads in the layout ``visenc`` loads as a student."""
    save_backbone(student.backbone, out / "student")
    torch.save({"cls_head": student.cls_head.state_dict(), "patch_head": student.patch_head.state_dict()},
               out / "heads.pt")


def log_line(log, payload):
    """Append one JSON line to a run's log and echo it to stdout."""
    log.write(json.dumps(payload) + "\n")
    log.flush()
    print(json.dumps(payload), flush=True)
