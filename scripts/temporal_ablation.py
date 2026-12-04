"""Test whether slot supervision and a nonzero reader gate rescue causal visual memory."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from visenc.temporal import TemporalEncoder
from visenc.temporal_experiments import (
    DEVICE, GRID, amp, collect_matched, configure_torch, emit, gap_label, load_backbone, peak_cuda_mib,
    side_summary, write_json)

GAPS = (0, 2, 4, 8)  # frames after the first identical frame
SEED = 17  # data seed; the training seeds below vary the fit
TRAIN_SEEDS = (17, 29)
LEARNING_RATE = 8e-4
GRAD_CLIP = 2.0
SLOT_HIDDEN = 32
MEMORY_SLOTS = 16
DRAWS = 2000
MAX_STEPS, MAX_TRAIN_PER_CITY, MAX_EVAL_PER_CITY = 120, 12, 16


@dataclass(frozen=True)
class Variant:
    name: str
    mode: str
    supervised: bool  # adds an auxiliary slot-logit head trained on the same first-frame targets
    gate: float  # initial value of the reader gate


VARIANTS = (
    Variant('fifo', 'fifo', False, 0.),
    Variant('inside', 'inside', False, 0.),
    Variant('inside_gate', 'inside', False, 0.05),
    Variant('inside_aux', 'inside', True, 0.),
    Variant('inside_aux_gate', 'inside', True, 0.05),
    Variant('late_aux_gate', 'late', True, 0.05),
)


def clip_input(clip):
    x, _, hidden, _ = clip
    return x[:2, :hidden + GAPS[-1] + 1].to(DEVICE, dtype=torch.float32), hidden


def _slot_head(width: int) -> nn.Module:
    return nn.Sequential(nn.LayerNorm(MEMORY_SLOTS * width), nn.Linear(MEMORY_SLOTS * width, SLOT_HIDDEN),
                         nn.GELU(), nn.Linear(SLOT_HIDDEN, 1)).to(DEVICE)


def fit(backbone, clips, steps, seed, variant: Variant):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TemporalEncoder(backbone, variant.mode).to(DEVICE).train()
    nn.init.constant_(model.reader.gate, variant.gate)
    slot_head = _slot_head(model.width) if variant.supervised else None
    params = [p for p in model.parameters() if p.requires_grad]
    if slot_head is not None:
        params.extend(slot_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE)
    labels = torch.tensor([0., 1.], device=DEVICE)[:, None]
    for i in rng.integers(len(clips), size=steps):
        x, hidden = clip_input(clips[i])
        with amp():
            slot_loss = None
            if slot_head is None:
                pred = model.forward_cached(x, grid=GRID)
            else:
                pred, slots = model.supervised_cached(x, grid=GRID)
                slot_logits = slot_head(slots[:, 1:].flatten(2)).squeeze(-1).float()
                slot_loss = F.binary_cross_entropy_with_logits(slot_logits, labels.expand_as(slot_logits))
            logits = pred[:, [hidden + gap for gap in GAPS], 0].float()
            loss = F.binary_cross_entropy_with_logits(logits, labels.expand_as(logits))
            if slot_loss is not None:
                loss = loss + slot_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optimizer.step()
    return model.eval(), slot_head.eval() if slot_head is not None else None


@torch.no_grad()
def measure(model, slot_head, clips, draws):
    visual_rows, slot_rows = [], []
    for clip in clips:
        x, hidden = clip_input(clip)
        indices = [hidden + gap for gap in GAPS]
        with amp():
            if slot_head is None:
                pred = model.forward_cached(x, grid=GRID)
            else:
                pred, slots = model.supervised_cached(x, grid=GRID)
                slot_rows.append(slot_head(slots[:, indices].flatten(2)).squeeze(-1).float().cpu().numpy())
        visual_rows.append(pred[:, indices, 0].float().cpu().numpy())
    result = {}
    for name, rows in (('visual_head', visual_rows), ('slot_head', slot_rows)):
        if rows:
            scores = np.stack(rows)
            result[name] = {gap_label(gap): side_summary(scores[:, :, j], draws) for j, gap in enumerate(GAPS)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--train-per-city', type=int, default=8)
    parser.add_argument('--eval-per-city', type=int, default=12)
    args = parser.parse_args()
    if not (1 <= args.steps <= MAX_STEPS and 1 <= args.train_per_city <= MAX_TRAIN_PER_CITY
            and 2 <= args.eval_per_city <= MAX_EVAL_PER_CITY):
        parser.error('caps: 120 steps, 12 train paths/city, 16 eval paths/city')
    args.out.mkdir(parents=True, exist_ok=False)
    configure_torch()
    backbone = load_backbone()
    data = collect_matched(backbone, train_per_city=args.train_per_city, eval_per_city=args.eval_per_city,
                           seed=SEED)
    rng = np.random.default_rng(SEED)
    draws = {split: rng.integers(len(clips), size=(DRAWS, len(clips))) for split, clips in data.items()}
    results = {'config': {**vars(args), 'seed': SEED, 'map_checkpoint': None}, 'variants': {}}
    for seed in TRAIN_SEEDS:
        for variant in VARIANTS:
            model, slot_head = fit(backbone, data['train'], args.steps, seed, variant)
            scores = {split: measure(model, slot_head, clips, draws[split]) for split, clips in data.items()}
            results['variants'].setdefault(variant.name, {})[str(seed)] = scores
            for head, rows in scores['test'].items():
                emit(f'{seed} {variant.name} {head}: '
                     + ', '.join(f'{gap}={row["accuracy"]:.1%}' for gap, row in rows.items()))
            results['peak_torch_cuda_mib'] = peak_cuda_mib()
            write_json(args.out / 'ablation.json', results)


if __name__ == '__main__':
    main()
