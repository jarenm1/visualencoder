"""Shared setup, data collection and scoring for the temporal-memory experiment scripts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from visenc.models import load_encoder
from visenc.temporal import TemporalEncoder
from visenc.temporal_clips import ROOT, generate

BACKBONE = 'run:runs/refine-anchors-mv'
DEVICE = 'cuda'
FPS = 4  # frames per second of the synthetic clips
GRID = (15, 20)  # backbone patch grid at 240x320 input
SPLITS = (('train', ('train-101', 'train-102')), ('val', ('heldout-10001',)),
          ('test', ('heldout-10002',)))
RANGE_SCALE_M = 20.0  # metres per unit of normalised range
BEARING_TOLERANCE_DEG = 10.0
RANGE_TOLERANCE_M = 5.0
CALIBRATION_QUANTILE = 0.95
EXTRACT_BATCH = 4
MEMORY_FRACTION = 0.20
CONFIDENCE_LEVELS = (2.5, 97.5)
POOL_GRID = (3, 4)  # spatial pooling of the patch grid before linear readouts


def emit(message: str) -> None:
    print(message, flush=True)


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16)


def configure_torch() -> None:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    torch.set_float32_matmul_precision('high')


def load_backbone():
    return load_encoder(BACKBONE).to(DEVICE).eval().requires_grad_(False)


def peak_cuda_mib() -> float:
    return round(torch.cuda.max_memory_allocated() / 2**20, 1)


@torch.no_grad()
def pooled_patch_features(patches: torch.Tensor) -> torch.Tensor:
    """Flattened spatial-pooled patch grid for [clips, patches, dim] tokens of a single-frame encode."""
    grid = patches[:, 0].float().transpose(1, 2).reshape(patches.shape[0], -1, *GRID)
    return F.adaptive_avg_pool2d(grid, POOL_GRID).flatten(1)


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + '\n')


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def gap_label(gap_frames: int) -> str:
    return f'{gap_frames / FPS:g}s'


def _distinct_frames(rgb: np.ndarray):
    """Unique frames of a triplet, and each (path, frame) position's index into them."""
    index: dict[bytes, int] = {}
    unique, ids = [], []
    for frame in rgb.reshape(-1, *rgb.shape[2:]):
        key = frame.tobytes()
        if key not in index:
            index[key] = len(unique)
            unique.append(frame)
        ids.append(index[key])
    return unique, ids


@torch.no_grad()
def extract(rgb: np.ndarray, adapter: TemporalEncoder) -> torch.Tensor:
    """Prefix tokens for a [3, frames, H, W, 3] triplet, encoding each distinct frame once."""
    unique, ids = _distinct_frames(rgb)
    encoded = []
    for start in range(0, len(unique), EXTRACT_BATCH):
        batch = np.stack(unique[start:start + EXTRACT_BATCH])
        with amp():
            tokens = adapter.prefix(images(batch))
        encoded.append(tokens.to('cpu', torch.float16))
    return torch.cat(encoded)[ids].unflatten(0, rgb.shape[:2])


def images(rgb: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(rgb, device=DEVICE).permute(0, 3, 1, 2).float().div_(255)


def collect_matched(backbone, *, train_per_city: int, eval_per_city: int, seed: int,
                    keep_eval_rgb: bool = False) -> dict[str, list]:
    """Encode every matched triplet split by split; clips are (tokens, target, hidden, metadata)."""
    adapter = TemporalEncoder(backbone, 'inside').to(DEVICE).eval()
    data: dict[str, list] = {}
    for i, (split, cities) in enumerate(SPLITS):
        data[split] = []
        count = train_per_city if split == 'train' else eval_per_city
        for j, city in enumerate(cities):
            for clip in generate(ROOT / 'assets/geometry' / city, count, seed + 1000 * i + 100 * j):
                rgb, target, hidden, *extra = clip
                assert hidden >= 1 and hidden + 2 * FPS < rgb.shape[1], (hidden, rgb.shape)
                assert np.all(rgb[:, hidden:] == rgb[0, hidden:]), 'RGB leakage in scored suffix'
                meta = extra[0] if extra else {}
                if keep_eval_rgb and split != 'train':
                    # Keep only the held-out RGB for comparison with the existing map stack.
                    meta['rgb'] = rgb
                data[split].append((extract(rgb, adapter), target, hidden, meta))
            emit(f'{split} {city}: {count} matched triplets')
    return data


def eligible(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-frame hits: bearing within tolerance and range within tolerance of the target."""
    bearing_error = np.abs(wrap_angle(prediction[..., 0] - target[..., 0]))
    range_error = np.abs(prediction[..., 1] * RANGE_SCALE_M - target[..., 1])
    return (bearing_error <= math.radians(BEARING_TOLERANCE_DEG)) & (range_error <= RANGE_TOLERANCE_M)


def score(validation: list, test: list) -> dict:
    """Recall at a validation-calibrated memory threshold, with false-memory and bearing summaries."""
    # One clip is the calibration unit: any positive memory during a negative clip counts.
    negative = np.stack([prediction[2, :, 2].max() for prediction, _ in validation])
    threshold = float(np.quantile(negative, CALIBRATION_QUANTILE, method='higher'))
    hit = np.stack([eligible(p[:2], y[:2]) & (p[:2, :, 2] > threshold) for p, y in test])
    false = [p[2, :, 2].max() > threshold for p, _ in test]
    bearing_mae = []
    for p, y in test:
        bearing_mae.append(np.abs(wrap_angle(p[:2, :, 0] - y[:2, :, 0])).mean())
    unthresholded = [eligible(p[:2], y[:2]).mean() for p, y in test]
    confidence_gap = [p[:2, :, 2].mean() - p[2, :, 2].mean() for p, _ in test]
    return {'threshold': threshold, 'recall': float(hit.mean()),
            'unthresholded_localization': float(np.mean(unthresholded)),
            'mean_present_minus_never_logit_or_evidence': float(np.mean(confidence_gap)),
            'false_memory_clips': int(sum(false)), 'test_negative_clips': len(test),
            'bearing_mae_deg': float(np.degrees(np.mean(bearing_mae))),
            'trajectory_recall': hit.mean(axis=(1, 2)).tolist()}


def pair_rank(gap: np.ndarray) -> np.ndarray:
    """Probability-style rank of the right-side logit over the left, counting ties as half."""
    return (gap > 0) + 0.5 * (gap == 0)


def side_summary(rows: np.ndarray, draws: np.ndarray) -> dict:
    """Side-classification metrics for [clips, 2] logits; column 0 is the left-swap, column 1 the right."""
    right_probability = 1 / (1 + np.exp(-rows))
    correct = (rows[:, 0] <= 0).astype(float) / 2 + (rows[:, 1] > 0) / 2
    gap = rows[:, 1] - rows[:, 0]
    rank = pair_rank(gap)
    return {
        'accuracy': float(correct.mean()),
        'accuracy_ci95': np.percentile(correct[draws].mean(axis=1), CONFIDENCE_LEVELS).tolist(),
        'both_correct': int(((rows[:, 0] <= 0) & (rows[:, 1] > 0)).sum()),
        'paired_right_rank': float(rank.mean()),
        'paired_right_rank_ci95': np.percentile(rank[draws].mean(axis=1), CONFIDENCE_LEVELS).tolist(),
        'pair_ties': int((gap == 0).sum()),
        'mean_absolute_swap_probability_delta': float(np.abs(np.diff(right_probability, axis=1)).mean()),
        'logits_left_right': rows.tolist(),
    }
