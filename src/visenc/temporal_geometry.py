"""Geometry clips and gap metrics for direct bearing/range memory readouts."""
from __future__ import annotations

import numpy as np
import torch

from visenc.temporal import TemporalEncoder
from visenc.temporal_clips import ROOT, generate
from visenc.temporal_experiments import (
    BEARING_TOLERANCE_DEG, CALIBRATION_QUANTILE, DEVICE, FPS, RANGE_SCALE_M, RANGE_TOLERANCE_M,
    emit, extract, gap_label)

GEOMETRY_LAYOUTS = {'train': ('train-101', 'train-102'), 'val': ('train-103',),
                    'test': ('train-104', 'heldout-10002')}
GAPS = (0, FPS, 2 * FPS, 4 * FPS)  # frames after the first identical frame
BOOTSTRAP_RESAMPLES = 2000


def body_axes(yaw: np.ndarray) -> np.ndarray:
    """Ground-plane (forward, right) body axes per yaw, shape [T, 2, 2] in x/z coordinates."""
    forward = np.stack((-np.sin(yaw), -np.cos(yaw)), -1)
    right = np.stack((np.cos(yaw), -np.sin(yaw)), -1)
    return np.stack((forward, right), -2)


def relative_motion(poses) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and scaled displacement taking the first pose's ground frame to each later pose."""
    axes = body_axes(np.array([pose.yaw for pose in poses]))
    position = np.array([pose.position[[0, 2]] for pose in poses])
    rotation = axes @ axes[0].T
    displacement = np.einsum('tij,tj->ti', axes, position - position[0]) / RANGE_SCALE_M
    return rotation, displacement


def _clip_record(encoder: TemporalEncoder, rgb, target, hidden: int, meta) -> tuple:
    """Clip tuple (tokens, target xy, rotation, displacement, hidden) with the target in the first pose's frame."""
    assert np.array_equal(rgb[0, hidden:], rgb[1, hidden:]) and np.array_equal(rgb[0, hidden:], rgb[2, hidden:])
    tokens = extract(rgb, encoder)
    last = hidden + max(GAPS)
    # A stationary hold after the last rendered pose tests memory decay, not additional motion.
    times = np.minimum(np.arange(last + 1), tokens.shape[1] - 1)
    rotation, displacement = relative_motion([meta['poses'][k] for k in times])
    bearing, distance = target[:, times].transpose(2, 0, 1)
    xy = np.stack((np.cos(bearing) * distance, np.sin(bearing) * distance), -1) / RANGE_SCALE_M
    oracle = np.einsum('tij,bj->bti', rotation, xy[:2, 0]) - displacement
    np.testing.assert_allclose(oracle, xy[:2], atol=2e-6, rtol=0)
    return (tokens[:, times], torch.tensor(xy), torch.tensor(rotation, dtype=torch.float32),
            torch.tensor(displacement, dtype=torch.float32), hidden)


def collect_clips(backbone, train_count: int, eval_count: int, scene_seed: int, wide: bool) -> dict[str, list]:
    encoder = TemporalEncoder(backbone, 'inside').to(DEVICE).eval()
    splits: dict[str, list] = {}
    for i, (split, layouts) in enumerate(GEOMETRY_LAYOUTS.items()):
        splits[split] = []
        count = train_count if split == 'train' else eval_count
        for j, city in enumerate(layouts):
            for rgb, target, hidden, meta in generate(ROOT / 'assets/geometry' / city, count,
                                                      scene_seed + 100 * i + j, sideways=True, wide=wide):
                splits[split].append(_clip_record(encoder, rgb, target, hidden, meta))
            emit(f'{split}/{city}: {count} triplets')
    return splits


def _gap_metrics(calibration: np.ndarray, test, i: int, threshold: float, draws: np.ndarray) -> dict:
    """Recall and calibration metrics at sampled gap i; calibration is validation confidence [paths, 3, gaps]."""
    angle, distance, confidence = (array[:, :, i] for array in test)
    plausible = (angle <= BEARING_TOLERANCE_DEG) & (distance <= RANGE_TOLERANCE_M)
    present, absent = confidence[:, :2], confidence[:, 2]
    hits = plausible & (present > threshold)
    gap_threshold = np.quantile(calibration[:, 2, i], CALIBRATION_QUANTILE, method='higher')
    pairwise_margin = present.reshape(-1, 1) - absent
    return {
        'recall': float(hits.mean()),
        'recall_ci95': np.percentile(hits.mean(axis=1)[draws].mean(axis=1), [2.5, 97.5]).tolist(),
        'unthresholded': float(plausible.mean()),
        'false_memory_paths': int((absent > threshold).sum()),
        'gap_calibrated_recall': float((plausible & (present > gap_threshold)).mean()),
        'gap_calibrated_false_paths': int((absent > gap_threshold).sum()),
        'presence_auroc': float(((pairwise_margin > 0) + 0.5 * (pairwise_margin == 0)).mean()),
        'bearing_mae_deg': float(angle.mean()),
        'range_mae_m': float(distance.mean()),
        'present_above_absent': float(((present > absent[:, None])
                                       + .5 * (present == absent[:, None])).mean()),
        'recall_by_path': hits.mean(axis=1).tolist(),
    }


def metrics(validation: tuple, test: tuple, seed: int) -> dict:
    """Score (angle deg, range m, confidence) predictions per gap, calibrated on absent validation paths."""
    angle, _, _ = test
    # Calibrate once per variant using all sampled gaps on each absent validation path.
    threshold = float(np.quantile(validation[2][:, 2].max(axis=1), CALIBRATION_QUANTILE, method='higher'))
    draws = np.random.default_rng(seed).integers(len(angle), size=(BOOTSTRAP_RESAMPLES, len(angle)))
    rows = {gap_label(gap): _gap_metrics(validation[2], test, i, threshold, draws)
            for i, gap in enumerate(GAPS)}
    return {'threshold': threshold, 'paths': len(angle), 'gaps': rows}
