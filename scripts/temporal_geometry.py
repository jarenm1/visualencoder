"""Bounded offline test: direct visual memory readout with or without ego-motion transport."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from visenc.temporal import TemporalEncoder
from visenc.temporal_experiments import (
    BEARING_TOLERANCE_DEG, DEVICE, FPS, RANGE_SCALE_M, RANGE_TOLERANCE_M, amp, configure_torch, emit, gap_label,
    load_backbone, peak_cuda_mib, write_json)
from visenc.temporal_geometry import GAPS, GEOMETRY_LAYOUTS, collect_clips, metrics

TRAIN_SEEDS = (17, 29)
MAX_STEPS, MAX_TRAIN_PER_CITY, MAX_EVAL_PER_CITY = 150, 12, 16
MEMORY_SLOTS = 16
HEAD_WIDTH = 64
LEARNING_RATE = 6e-4
GRAD_CLIP = 2.0
BEARING_LOSS_BETA = 0.1
PRESENCE_LOSS_WEIGHT = 0.25
ABSENT_PATH = 2  # index of the car-absent path in each clip
TYPICAL_REVEAL_M = 15.0  # reveal distance the pose-only prior assumes


def predict(encoder, head, clip, use_motion, stop=None):
    x, y, rotation, displacement, _ = clip
    with amp():
        memory = encoder.prefix_memory(x[:, :stop].to(DEVICE))
        raw = head(memory.flatten(2)).float()
    xy = raw[..., :2]
    if use_motion:
        xy = torch.einsum('tij,btj->bti', rotation[:stop].to(DEVICE), xy) - displacement[:stop].to(DEVICE)
    return xy, raw[..., 2], y[:, :stop].to(DEVICE)


def fit(backbone, clips, mode, use_motion, steps, seed):
    torch.manual_seed(seed)
    encoder = TemporalEncoder(backbone, mode).to(DEVICE).train()
    # Same direct head, supervision, memory size, optimizer and trajectory draws for FIFO and recurrence.
    width = MEMORY_SLOTS * encoder.width
    head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, HEAD_WIDTH), nn.GELU(),
                         nn.Linear(HEAD_WIDTH, 3)).to(DEVICE)
    params = [p for p in encoder.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE)
    for k in np.random.default_rng(seed).integers(len(clips), size=steps):
        clip = clips[k]
        hidden = clip[-1]
        xy, confidence, y = predict(encoder, head, clip, use_motion, hidden + 2 * FPS + 1)
        labels = torch.ones_like(confidence[:, 1:])
        labels[ABSENT_PATH] = 0
        loss = F.smooth_l1_loss(xy[:2, 1:], y[:2, 1:], beta=BEARING_LOSS_BETA)
        loss = loss + PRESENCE_LOSS_WEIGHT * F.binary_cross_entropy_with_logits(confidence[:, 1:], labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optimizer.step()
    return encoder.eval(), head.eval()


@torch.no_grad()
def records(encoder, head, clips, motion):
    rows = []
    for clip in clips:
        xy, confidence, y = predict(encoder, head, clip, motion)
        times = [clip[-1] + gap for gap in GAPS]
        predicted = xy[:2, times]
        answer = y[:2, times]
        bearing_error = (torch.atan2(predicted[..., 1], predicted[..., 0])
                         - torch.atan2(answer[..., 1], answer[..., 0]))
        bearing_deg = torch.rad2deg(torch.atan2(bearing_error.sin(), bearing_error.cos()).abs())
        range_m = (predicted.norm(dim=-1) - answer.norm(dim=-1)).abs() * RANGE_SCALE_M
        rows.append((bearing_deg.cpu().numpy(), range_m.cpu().numpy(), confidence[:, times].cpu().numpy()))
    return tuple(np.stack(column) for column in zip(*rows))


def pose_only(clips):
    """Predict the typical reveal-frame point for every clip, without reading any pixels."""
    rows = {}
    for gap in GAPS:
        measures = []
        for _, y, rotation, displacement, hidden in clips:
            t = hidden + gap
            predicted = rotation[t] @ torch.tensor([TYPICAL_REVEAL_M / RANGE_SCALE_M, 0.]) - displacement[t]
            bearing = torch.rad2deg((torch.atan2(y[:2, t, 1], y[:2, t, 0])
                                     - torch.atan2(predicted[1], predicted[0])).abs())
            distance = RANGE_SCALE_M * (y[:2, t].norm(dim=-1) - predicted.norm()).abs()
            measures.append(torch.stack((bearing, distance)))
        angle, distance = torch.cat(measures, dim=1)
        rows[gap_label(gap)] = {
            'unthresholded': float(((angle <= BEARING_TOLERANCE_DEG) & (distance <= RANGE_TOLERANCE_M))
                                   .float().mean()),
            'bearing_mae_deg': float(angle.mean()), 'range_mae_m': float(distance.mean())}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--train-per-city', type=int, default=10)
    parser.add_argument('--eval-per-city', type=int, default=12)
    parser.add_argument('--scene-seed', type=int, default=2701)
    parser.add_argument('--transport-only', action='store_true')
    parser.add_argument('--wide', action='store_true',
                        help='vary reveal distance and lateral offset beyond the original task')
    args = parser.parse_args()
    if not (1 <= args.steps <= MAX_STEPS and 1 <= args.train_per_city <= MAX_TRAIN_PER_CITY
            and 2 <= args.eval_per_city <= MAX_EVAL_PER_CITY):
        parser.error('caps: 150 steps, 12 training and 16 evaluation paths per city')
    args.out.mkdir(parents=True, exist_ok=False)
    configure_torch()
    backbone = load_backbone()
    data = collect_clips(backbone, args.train_per_city, args.eval_per_city, args.scene_seed, args.wide)
    prior = pose_only(data['test'])
    emit(f'Pose-only prior: {prior}')
    rows = {}
    for seed in TRAIN_SEEDS:
        for mode in ('fifo', 'inside'):
            for motion in ((True,) if args.transport_only else (False, True)):
                encoder, head = fit(backbone, data['train'], mode, motion, args.steps, seed)
                val, test = (records(encoder, head, data[split], motion) for split in ('val', 'test'))
                key = f'{mode}_{"transport" if motion else "rgb"}'
                row = metrics(val, test, seed)
                rows.setdefault(key, {})[str(seed)] = row
                emit(f'{seed} {key}: ' + ', '.join(f'{gap} {r["recall"]:.1%} / {r["bearing_mae_deg"]:.1f} deg'
                                                  for gap, r in row['gaps'].items()))
                result = {'config': vars(args), 'layouts': GEOMETRY_LAYOUTS, 'variants': rows,
                          'pose_only': prior, 'peak_torch_cuda_mib': peak_cuda_mib()}
                write_json(args.out / 'geometry.json', result)


if __name__ == '__main__':
    main()
