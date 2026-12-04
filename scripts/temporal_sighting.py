"""Localize a car on one frozen frame, then retain that observation without recurrent state."""
import argparse
from pathlib import Path

import numpy as np
import torch

from visenc.temporal import TemporalEncoder
from visenc.temporal_experiments import (
    DEVICE, FPS, GRID, RANGE_SCALE_M, amp, configure_torch, emit, gap_label, load_backbone, peak_cuda_mib,
    pooled_patch_features, wrap_angle, write_json)
from visenc.temporal_geometry import GAPS, collect_clips, metrics

TRAIN_PER_CITY, EVAL_PER_CITY = 10, 12
BOOTSTRAP_SEED = 17
DEFAULT_SCENE_SEED = 5831
RIDGE_FRACTION = 0.05  # penalty as a fraction of the mean kernel diagonal
MIN_RIDGE = 1e-12
PRESENCE_TARGETS = np.array([1., 1., -1.])  # two present paths and one absent path per triplet
DRIFT_YAW_DEG_S = 2.0
DRIFT_RIGHT_M_S = 0.25


@torch.no_grad()
def features(encoder, clips):
    cls_tokens, pooled = [], []
    for x, *_ in clips:
        with amp():
            global_token, patch_tokens = encoder.cold(x[:, :1].to(DEVICE), grid=GRID)
            spatial = pooled_patch_features(patch_tokens)
        cls_tokens.append(global_token[:, 0].float().cpu().numpy())
        pooled.append(spatial.cpu().numpy())
    return {'cls': np.stack(cls_tokens), 'patches': np.stack(pooled)}


def ridge_readout(features_2d: np.ndarray, targets: np.ndarray):
    """Kernel ridge regression on centered features, returning a callable that predicts new feature rows."""
    feature_mean = features_2d.mean(0)
    target_mean = targets.mean(0)
    centered = features_2d - feature_mean
    kernel = centered @ centered.T
    penalty = max(RIDGE_FRACTION * np.trace(kernel) / len(features_2d), MIN_RIDGE)
    weight = centered.T @ np.linalg.solve(kernel + penalty * np.eye(len(features_2d)), targets - target_mean)
    return lambda rows: (rows - feature_mean) @ weight + target_mean


def fit(triplets: np.ndarray, targets: np.ndarray):
    # Negatives supervise presence only. No synthetic look or paired RGB difference is a model input.
    x = triplets.astype(np.float64)
    location = ridge_readout(x[:, :2].reshape(-1, x.shape[-1]), targets.reshape(-1, 2))
    confidence = ridge_readout(x.reshape(-1, x.shape[-1]), np.tile(PRESENCE_TARGETS, len(x)))

    def predict(rows):
        rows = rows.astype(np.float64)
        return location(rows), confidence(rows)

    return predict


def records(predictions, clips, *, reveal=False, drift_yaw_deg_s=0., drift_right_m_s=0.):
    positions, scores = predictions
    angles, distances = [], []
    for xy, (_, y, rotation, displacement, hidden) in zip(positions, clips, strict=True):
        # The reveal estimate and its confidence are fixed; later RGB is never consumed.
        times = [0] * len(GAPS) if reveal else [hidden + gap for gap in GAPS]
        xy = np.einsum('tij,bj->bti', rotation[times].numpy(), xy[:2]) - displacement[times].numpy()
        elapsed = np.asarray(times) / FPS
        yaw = np.deg2rad(drift_yaw_deg_s * elapsed)
        bias = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]).transpose(2, 0, 1)
        xy = np.einsum('tij,btj->bti', bias, xy)
        xy[..., 1] -= drift_right_m_s * elapsed / RANGE_SCALE_M
        truth = y[:2, times].numpy()
        angle = wrap_angle(np.arctan2(xy[..., 1], xy[..., 0]) - np.arctan2(truth[..., 1], truth[..., 0]))
        angles.append(np.abs(np.rad2deg(angle)))
        distances.append(RANGE_SCALE_M * np.abs(np.linalg.norm(xy, axis=-1) - np.linalg.norm(truth, axis=-1)))
    return np.stack(angles), np.stack(distances), np.repeat(scores[:, :, None], len(GAPS), axis=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scene-seed', type=int, default=DEFAULT_SCENE_SEED)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    configure_torch()
    backbone = load_backbone()
    data = collect_clips(backbone, TRAIN_PER_CITY, EVAL_PER_CITY, args.scene_seed, wide=True)
    encoder = TemporalEncoder(backbone, 'inside').to(DEVICE).eval()
    feats = {split: features(encoder, clips) for split, clips in data.items()}
    train_targets = np.stack([clip[1][:2, 0].numpy() for clip in data['train']])
    result = {}
    for kind in ('cls', 'patches'):
        predict = fit(feats['train'][kind], train_targets)
        val, test = (predict(feats[split][kind]) for split in ('val', 'test'))
        calibration = records(val, data['val'], reveal=True)
        result[kind] = {
            'reveal': metrics(calibration, records(test, data['test'], reveal=True), BOOTSTRAP_SEED)['gaps'][gap_label(0)],
            'exact_motion': metrics(calibration, records(test, data['test']), BOOTSTRAP_SEED),
        }
        for sign in (-1, 1):
            perturbed = records(test, data['test'], drift_yaw_deg_s=sign * DRIFT_YAW_DEG_S,
                                drift_right_m_s=sign * DRIFT_RIGHT_M_S)
            result[kind][f'drift_{sign:+d}'] = metrics(calibration, perturbed, BOOTSTRAP_SEED)
        reveal = result[kind]['reveal']
        exact = result[kind]['exact_motion']['gaps']
        emit(f'{kind}: reveal recall {reveal["recall"]:.1%}, '
             + ', '.join(f'{gap} recall {r["recall"]:.1%}, bearing {r["bearing_mae_deg"]:.1f}°, '
                         f'range {r["range_mae_m"]:.1f} m' for gap, r in exact.items()))
    output = {'scene_seed': args.scene_seed, 'variants': result, 'peak_torch_cuda_mib': peak_cuda_mib()}
    write_json(args.out / 'sighting.json', output)


if __name__ == '__main__':
    main()
