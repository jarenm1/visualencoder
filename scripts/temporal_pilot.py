"""Run the offline temporal encoder pilot (no PPO or external downloads)."""
import argparse
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from visenc import real
from visenc.models import load_encoder
from visenc.probes import FeatureExtractor
from visenc.temporal import TemporalEncoder
from visenc.temporal_clips import ROOT
from visenc.temporal_experiments import (
    CONFIDENCE_LEVELS, DEVICE, EXTRACT_BATCH, FPS, GRID, RANGE_SCALE_M, amp, collect_matched, configure_torch,
    emit, images, load_backbone, peak_cuda_mib, pooled_patch_features, score, side_summary, write_json)

MODES = ('reset', 'fifo', 'inside', 'late')
PAIRED_BASELINES = ('reset', 'fifo', 'late')
PAIRED_RESAMPLES = 1000
UAVID_BOOTSTRAP_RESAMPLES = 200
LEARNING_RATE = 8e-4
GRAD_CLIP = 2.0
LOG_EVERY = 25
PRESENT_LOSS_WEIGHT = 0.5
NEVER_CLIP = 2  # index of the car-absent clip in each (left, right, never) triplet
CHECK_TOLERANCE = 0.02
SWAP_TOLERANCE = 0.01
RIDGE_SCALE = 0.1
MIN_RIDGE = 1e-12
EPSILON = 1e-12
INPUT_HEIGHT, INPUT_WIDTH = 240, 320
LATENCY_STEPS = 30
LATENCY_WARMUP = 10
MAP_IMAGE_SIZE = (320, 240)  # PIL (width, height) for the reference goal image
PROPRIO_DIM = 19
CONSTANT_PROPRIO_INDEX = 1  # always -1
YAW_RATE_PROPRIO_INDEX = 4
RIGHT_SPEED_PROPRIO_INDEX = 6
FORWARD_SPEED_PROPRIO_INDEX = 8
HEIGHT_PROPRIO_INDEX = 9
SIM_FIT_MIN, SIM_FIT_MAX = 16, 200


def device_tensor(values):
    return torch.as_tensor(values, device=DEVICE)


def scored_window(hidden: int) -> slice:
    return slice(hidden + FPS, hidden + 2 * FPS + 1)


class _LoadedEncoder:
    """An in-memory temporal encoder behind the encoder interface that real.run expects."""

    def __init__(self, model):
        self.device = torch.device(DEVICE)
        self._extractor = FeatureExtractor(model, self.device, batch_size=EXTRACT_BATCH)

    @torch.no_grad()
    def __call__(self, frames):
        cls, patches = self._extractor.encode_images(frames)
        return SimpleNamespace(cls=cls, patches=patches)

    def release(self) -> None:
        torch.cuda.empty_cache()


def _side_loss(adapter, x, hidden):
    # Reveal-side classification, not the sign of bearing after the camera turns.
    with amp():
        pred = adapter.forward_cached(x[:2, :hidden + 1].to(DEVICE, dtype=torch.float32), grid=GRID)
    return F.binary_cross_entropy_with_logits(pred[:, -1, 0].float(), device_tensor([0., 1.]))


def _location_loss(adapter, x, y, hidden):
    end = hidden + 2 * FPS + 1
    with amp():
        pred = adapter.forward_cached(x[:, :end].to(DEVICE, dtype=torch.float32), grid=GRID).float()
    y = device_tensor(y[:, :end])
    logit = pred[:, hidden:, 2]
    present = torch.ones_like(logit)
    present[NEVER_CLIP] = 0
    angle = pred[:2, hidden:, 0] - y[:2, hidden:, 0]
    location = (1 - angle.cos()).mean() + F.smooth_l1_loss(pred[:2, hidden:, 1], y[:2, hidden:, 1] / RANGE_SCALE_M)
    return location + PRESENT_LOSS_WEIGHT * F.binary_cross_entropy_with_logits(logit, present)


def train(mode, backbone, clips, steps, seed, *, side=False):
    torch.manual_seed(seed)
    adapter = TemporalEncoder(backbone, mode).to(DEVICE).train()
    optimizer = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad], lr=LEARNING_RATE)
    rng = np.random.default_rng(seed)
    assert not any(p.requires_grad for p in backbone.parameters())
    for step in range(steps):
        x, y, hidden, _ = clips[int(rng.integers(len(clips)))]
        loss = _side_loss(adapter, x, hidden) if side else _location_loss(adapter, x, y, hidden)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), GRAD_CLIP)
        optimizer.step()
        if (step + 1) % LOG_EVERY == 0 or step + 1 == steps:
            emit(f'{mode} {step + 1}/{steps}, loss {loss.item():.3f}')
    return adapter.eval()


@torch.no_grad()
def predict(model, clips):
    predictions = []
    for x, y, hidden, _ in clips:
        with amp():
            pred = model.forward_cached(x.to(DEVICE, dtype=torch.float32), grid=GRID).float().cpu().numpy()
        window = scored_window(hidden)
        predictions.append((pred[:, window], y[:, window]))
    return predictions


@torch.no_grad()
def map_predictions(checkpoint, clips):
    # This is the existing deployed map stack, not a parameter-matched visual ablation.
    from PIL import Image

    sys.path.insert(0, str(ROOT / 'sim/python'))
    from sim_rl.memory import EGO_RADIUS, RATE_SCALE, VELOCITY_SCALE, SpatialMemory
    from sim_rl.model import ActorCritic, goal_tokens
    from sim_rl.native import CONTROL_HZ
    from sim_rl.perception import HEIGHT_SCALE, ground_prior

    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    meta = saved['metadata']
    assert meta['goal'] == 'patch' and meta['memory']
    dim = meta['feature_dim']
    policy = ActorCritic('visual', dim, dim, *GRID, meta['action_dim'], 'patch', True,
                         meta['commands'], meta['memory']['depth_view'], meta.get('teacher_target', False))
    policy.load_state_dict(saved['model'])
    policy.to(DEVICE).eval()
    encoder = load_encoder(meta['encoder']).to(DEVICE).eval()
    predictions = []
    goals = {}
    for _, y, hidden, info in clips:
        poses = info['poses']
        goal_name = info['car']
        if goal_name not in goals:
            with Image.open(ROOT / 'runs/reference-library' / f'cars-{goal_name}.png') as image:
                goal_rgb = np.asarray(image.convert('RGB').resize(MAP_IMAGE_SIZE)).copy()
            with amp():
                cls, patch = encoder(images(goal_rgb[None]))
            goals[goal_name] = goal_tokens(cls, patch, *GRID).expand(3, -1, -1)
        memory = SpatialMemory(3, *GRID, {'aspect': 4 / 3, 'uptilt_rad': poses[0].pitch,
                                          'vertical_fov_rad': poses[0].vfov}, torch.device(DEVICE))
        trace = []
        for t, pose in enumerate(poses):
            assert pose.pitch == poses[0].pitch and pose.roll == 0 and pose.vfov == poses[0].vfov
            last = poses[max(t - 1, 0)]
            motion = pose.position - last.position
            forward = np.array([-math.sin(pose.yaw), 0., -math.cos(pose.yaw)])
            right = np.cross(forward, [0., 1., 0.])
            proprio = torch.zeros((3, PROPRIO_DIM), device=DEVICE)
            proprio[:, CONSTANT_PROPRIO_INDEX] = -1
            proprio[:, YAW_RATE_PROPRIO_INDEX] = (pose.yaw - last.yaw) * CONTROL_HZ / RATE_SCALE
            proprio[:, RIGHT_SPEED_PROPRIO_INDEX] = float(motion @ right) * CONTROL_HZ / VELOCITY_SCALE
            proprio[:, FORWARD_SPEED_PROPRIO_INDEX] = -float(motion @ forward) * CONTROL_HZ / VELOCITY_SCALE
            proprio[:, HEIGHT_PROPRIO_INDEX] = float(pose.position[1]) / HEIGHT_SCALE
            with amp():
                cls, patch = encoder(images(info['rgb'][:, t]))
            _, logits = policy.attention(goals[goal_name], cls, patch)
            evidence = (logits[:, :-1] - logits[:, -1:]).sigmoid()
            depth, _ = policy.perception.predict(patch, ground_prior(proprio, memory.rays))
            memory.update(proprio, depth, evidence)
            candidate = memory.candidate().cpu().numpy()
            trace.append(np.stack([np.arctan2(candidate[:, 1], candidate[:, 0]),
                                   candidate[:, 2] * EGO_RADIUS / RANGE_SCALE_M, candidate[:, 3]], axis=-1))
        window = scored_window(hidden)
        predictions.append((np.stack(trace, axis=1)[:, window], y[:, window]))
    return predictions


@torch.no_grad()
def check_and_time(model, clip):
    x, _, hidden, _ = clip
    x = x.to(DEVICE, dtype=torch.float32)
    with amp():
        pred = model.forward_cached(x, grid=GRID).float()
        prefix_pred = model.forward_cached(x[:, :hidden + 1], grid=GRID).float()
        torch.testing.assert_close(pred[:, :hidden + 1], prefix_pred, atol=CHECK_TOLERANCE, rtol=CHECK_TOLERANCE)
        # With identical suffix pixels, swapping only history must swap the predictions.
        swapped = torch.cat((x[[1, 0, 2], :hidden], x[:, hidden:]), dim=1)
        other = model.forward_cached(swapped, grid=GRID).float()
        torch.testing.assert_close(other[:, hidden:], pred[[1, 0, 2], hidden:],
                                   atol=CHECK_TOLERANCE, rtol=CHECK_TOLERANCE)
        window = scored_window(hidden)
        delta = pred[0, window, 0] - other[0, window, 0]
        history_deg = torch.rad2deg(torch.atan2(delta.sin(), delta.cos()).abs().mean()).item()
    return history_deg


@torch.no_grad()
def latency(model, temporal):
    pic = torch.zeros((1, 3, INPUT_HEIGHT, INPUT_WIDTH), device=DEVICE)
    state, elapsed = None, []
    with amp():
        for i in range(LATENCY_STEPS):
            torch.cuda.synchronize()
            before = time.perf_counter()
            if temporal:
                _, _, _, state = model.step_cached(model.prefix(pic), state, grid=GRID)
            else:
                model(pic)
            torch.cuda.synchronize()
            if i >= LATENCY_WARMUP:
                elapsed.append(1000 * (time.perf_counter() - before))
    return np.percentile(elapsed, [50, 95]).tolist()


@torch.no_grad()
def side_logits(model, clips):
    rows = []
    for x, _, hidden, _ in clips:
        x = x[:2, :hidden + 1].to(DEVICE, dtype=torch.float32)
        swapped = torch.cat((x.flip(0)[:, :hidden], x[:, hidden:]), dim=1)
        with amp():
            logits = model.forward_cached(x, grid=GRID)[:, -1, 0].float()
            other = model.forward_cached(swapped, grid=GRID)[:, -1, 0].float()
        torch.testing.assert_close(other, logits.flip(0), rtol=0, atol=SWAP_TOLERANCE)
        rows.append(logits.cpu().numpy())
    return np.stack(rows)


@torch.no_grad()
def probe_features(model, clips, *, visible, current=False):
    rows = []
    for x, _, hidden, _ in clips:
        with amp():
            if visible or current:
                t = hidden if current else 0
                _, patches = model.cold(x[:2, t:t + 1].to(DEVICE), grid=GRID)
                features = pooled_patch_features(patches)
            else:
                state = None
                for frame in x[:2, :hidden].to(DEVICE).unbind(dim=1):
                    _, _, _, state = model.step_cached(frame, state, grid=GRID)
                # Incoming state at the first pixel-identical frame; no contribution from that frame.
                features = state[0].flatten(1)
        rows.append(features.float().cpu().numpy())
    return np.stack(rows)


def _ridge_solve(gram, targets):
    penalty = max(RIDGE_SCALE * np.trace(gram) / len(gram), MIN_RIDGE)
    return np.linalg.solve(gram + penalty * np.eye(len(gram)), targets)


def _scores_only(summary: dict) -> dict:
    # Ridge scores are not calibrated logits, so drop the probability-swap delta.
    del summary['mean_absolute_swap_probability_delta']
    summary['scores_left_right'] = summary.pop('logits_left_right')
    return summary


def fit_side_probe(features, draws):
    # Learn on within-path contrasts to remove shared scenery without exposing test labels.
    train = features['train'].astype(np.float64)
    center = train.mean(axis=(0, 1))
    differences = train[:, 1] - train[:, 0]
    gram = differences @ differences.T
    weights = differences.T @ _ridge_solve(gram, np.ones(len(gram)))
    return {split: _scores_only(side_summary((x.astype(np.float64) - center) @ weights, draws[split]))
            for split, x in features.items()}


def _standardize_block(block):
    train = block['train'].astype(np.float64)
    center = train.mean(axis=(0, 1), keepdims=True)
    scale = max(np.sqrt(np.square(train - center).sum(axis=-1).mean()), EPSILON)
    return {split: (x.astype(np.float64) - center) / scale for split, x in block.items()}


def fit_clip_readout(blocks, draws):
    """Fit a linear classifier on individual clips, with equally scaled input blocks."""
    normalized = [_standardize_block(block) for block in blocks]
    inputs = {split: np.concatenate([b[split] for b in normalized], axis=-1) for split in draws}
    train = inputs['train'].reshape(-1, inputs['train'].shape[-1])
    labels = np.tile([-1., 1.], len(inputs['train']))
    weights = train.T @ _ridge_solve(train @ train.T, labels)
    result = {}
    for split, x in inputs.items():
        scores = x @ weights
        # Replace only the history block; the current image is unchanged.
        if len(normalized) > 1:
            frame, history = (b[split] for b in normalized)
            swapped = np.concatenate((frame, history[:, ::-1]), axis=-1) @ weights
            np.testing.assert_allclose(swapped, scores[:, ::-1], atol=1e-9, rtol=0)
        summary = _scores_only(side_summary(scores, draws[split]))
        summary['decision_flip_rate_on_swap'] = float(((scores[:, 0] > 0) != (scores[:, 1] > 0)).mean())
        result[split] = summary
    return result


def run_side(args, backbone, data):
    rng = np.random.default_rng(args.seed)
    draws = {split: rng.integers(len(clips), size=(2000, len(clips))) for split, clips in data.items()}
    results = {'config': dict(vars(args)), 'variants': {}}
    if args.probe or args.readout:
        cold = TemporalEncoder(backbone, 'inside').to(DEVICE).eval()
        if args.probe:
            results['probes'] = {
                'visible_patches': fit_side_probe(
                    {split: probe_features(cold, clips, visible=True) for split, clips in data.items()}, draws)
            }
        if args.readout:
            frame = {split: probe_features(cold, clips, visible=False, current=True)
                     for split, clips in data.items()}
            results['readouts'] = {'frame_only': fit_clip_readout([frame], draws)}
        del cold
    for mode in MODES:
        model = train(mode, backbone, data['train'], args.steps, args.seed, side=True)
        row = {split: side_summary(side_logits(model, clips), draws[split]) for split, clips in data.items()}
        results['variants'][mode] = row
        if (args.probe or args.readout) and mode != 'reset':
            slots = {split: probe_features(model, clips, visible=False) for split, clips in data.items()}
            if args.probe:
                results['probes'][f'{mode}_state'] = fit_side_probe(slots, draws)
            if args.readout:
                results['readouts'][f'{mode}_state_only'] = fit_clip_readout([slots], draws)
                results['readouts'][f'{mode}_state_and_frame'] = fit_clip_readout([frame, slots], draws)
        emit(f"{mode}: train/val/test accuracy = "
             + '/'.join(f"{row[split]['accuracy']:.1%}" for split in ('train', 'val', 'test'))
             + f"; test pair rank {row['test']['paired_right_rank']:.1%}, "
             + f"swap delta {row['test']['mean_absolute_swap_probability_delta']:.4f}")
    results['peak_torch_cuda_mib'] = peak_cuda_mib()
    write_json(args.out / 'side.json', results)


def real_check(out, baseline, model, fit):
    encoders = {'frozen': baseline, 'temporal-inside-reset': model}
    real.run(SimpleNamespace(sim='data/eval-v2', sim_view='canonical', sim_fit=fit, real='data/uavid',
                             encoders=list(encoders), out=out, baseline='frozen',
                             bootstrap_resamples=UAVID_BOOTSTRAP_RESAMPLES),
             encoder_factory=lambda spec, **_: _LoadedEncoder(encoders[spec]))


def add_paired_intervals(variants: dict, rng: np.random.Generator) -> None:
    """Bootstrap the trajectory-recall gap between the inside variant and each baseline."""
    inside = np.asarray(variants['inside']['trajectory_recall'])
    for baseline in PAIRED_BASELINES:
        difference = inside - np.asarray(variants[baseline]['trajectory_recall'])
        draws = rng.integers(len(inside), size=(PAIRED_RESAMPLES, len(inside)))
        variants['inside'][f'paired_ci95_vs_{baseline}'] = np.percentile(
            difference[draws].mean(1), CONFIDENCE_LEVELS).tolist()


def run_modes(args, backbone, data):
    results = {'config': dict(vars(args)), 'variants': {},
               'frozen_step_p50_p95_ms': latency(backbone, False)}
    models = {}
    for mode in MODES:
        model = train(mode, backbone, data['train'], args.steps, args.seed)
        row = score(predict(model, data['val']), predict(model, data['test']))
        row['counterfactual_bearing_shift_deg'] = check_and_time(model, data['test'][0])
        row['step_p50_p95_ms'] = latency(model, True)
        models[mode] = model
        results['variants'][mode] = row
        emit(f'{mode}: {row}')
        write_json(args.out / 'pilot.json', results)
    add_paired_intervals(results['variants'], np.random.default_rng(args.seed))
    if args.map_checkpoint:
        row = score(map_predictions(args.map_checkpoint, data['val']),
                    map_predictions(args.map_checkpoint, data['test']))
        results['variants']['current_map'] = row
        emit(f'current_map: {row}')
        write_json(args.out / 'pilot.json', results)
    model = models['inside']
    params = dict(model.named_parameters())
    adapter_state = {name: value for name, value in model.state_dict().items()
                     if name in params and params[name].requires_grad}
    torch.save(adapter_state, args.out / 'inside-adapter.pt')
    real_check(args.out / 'uavid-cold', backbone, model, args.sim_fit)
    results['peak_torch_cuda_mib'] = peak_cuda_mib()
    write_json(args.out / 'pilot.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--train-per-city', type=int, default=12)
    parser.add_argument('--eval-per-city', type=int, default=12)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--sim-fit', type=int, default=120, help='bounded UAVid sim-probe fit poses')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--probe', action='store_true',
                        help='with --side, probe frozen visible patches and incoming memory state')
    parser.add_argument('--readout', action='store_true',
                        help='with --side, compare individual-clip frozen state/frame readouts')
    parser.add_argument('--side', action='store_true',
                        help='classify reveal side at the first identical frame; skip map and UAVid')
    parser.add_argument('--map-checkpoint', type=Path, default=Path('runs/drone13-v5-seed0/best.pt'))
    args = parser.parse_args()
    if (args.probe or args.readout) and not args.side:
        parser.error('--probe and --readout require --side')
    if not (1 <= args.train_per_city <= 24 and 2 <= args.eval_per_city <= 24 and 1 <= args.steps <= 200):
        parser.error('pilot caps: train/city 1–24, eval/city 2–24, steps 1–200')
    if not SIM_FIT_MIN <= args.sim_fit <= SIM_FIT_MAX:
        parser.error('pilot caps: sim-fit 16–200')
    args.out.mkdir(parents=True, exist_ok=False)
    configure_torch()
    backbone = load_backbone()
    if args.side:
        args.map_checkpoint = None
    data = collect_matched(backbone, train_per_city=args.train_per_city, eval_per_city=args.eval_per_city,
                           seed=args.seed, keep_eval_rgb=args.map_checkpoint is not None)
    if args.side:
        run_side(args, backbone, data)
        return
    run_modes(args, backbone, data)


if __name__ == '__main__':
    main()
