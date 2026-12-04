#!/usr/bin/env python3
"""Same held-out city starts and frozen waypoint PPO; change only the source of the landmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from city_commands import SCAN_SECONDS, Landmarks, parse_move
from gemma_goal import rotate
from sim_rl.artifacts import DEFAULT_LIBRARY, sha256
from sim_rl.protocol import TEST_SEED, TEST_STYLE
from sim_rl.policies import build_policy
from sim_rl.checkpoints import load_checkpoint, validate_checkpoint
from sim_rl.envs import open_env_checkpoint
from sim_rl.curriculum import fixed_lanes
from sim_rl.features import checkpoint_features
from sim_rl.model import deterministic_action
from sim_rl.native import DEFAULT_CITY, PATCH
from sim_rl.perception import CLASSES, ground_prior, patch_rays
from sim_rl.vision_landmarks import VisionLandmarks

COMMANDS = {'car': 'Move to a car', 'building': 'Move to a building'}
LOOK_STRIDE = 5
LOCATION_TOLERANCE_M = 3.0


def pose(env):
    return torch.cat((env.diagnostics[:, :3], env.diagnostics[:, 6:10]), dim=-1)


def box_distance(point, center, half):
    return np.linalg.norm(np.maximum(np.abs(point - center) - half, 0))


def scan(env, seed, observe=None):
    """Scripted local scan, shared by both arms and repeated before each flight."""
    env.reset(seed)
    last = SCAN_SECONDS * env.control_hz
    survived = torch.ones(env.n, dtype=torch.bool, device=env.device)
    actions = torch.zeros((env.n, env.action_dim), device=env.device)
    yaw_scale = env.metadata['action']['scale'][3]
    actions[:, 3] = 2 * np.pi / ((SCAN_SECONDS - 1) * yaw_scale)
    for step in range(last + 1):
        if observe is not None and step % LOOK_STRIDE == 0:
            observe(pose(env).cpu().numpy(), survived.cpu().numpy())
        if step != last:
            actions[:, 2] = (1.4 - env.diagnostics[:, 1]).clamp(0, 0.30)
            env.step(actions)
            survived &= ~env.done.bool()
    return pose(env).cpu().numpy(), survived.cpu().numpy()


def landmark_table(env):
    records = json.loads((env.city_path / 'layout.json').read_text())['objects']
    lo = np.array([row['min'] for row in records])
    hi = np.array([row['max'] for row in records])
    return {'index': np.arange(len(records)), 'center': (lo + hi) / 2, 'half': (hi - lo) / 2,
            'class': np.array([row['class'] for row in records]), 'asset': np.array([row['asset'] for row in records])}


def identify(track, labels, lane):
    """Scoring only: assign an instance if a majority of the track's patch votes agree."""
    hits = np.concatenate([labels[frame][lane, patches] for frame, patches in track.evidence])
    ids, counts = np.unique(hits, return_counts=True)
    best = counts.argmax()
    return int(ids[best]) if ids[best] >= 0 and 2 * counts[best] > len(hits) else None


def actor_command(proprio, poses, target, remaining, radius):
    """Replace *all* native target/clock lanes with the external command contract."""
    x, y, z, w = poses[:, 3:].unbind(-1)
    forward = torch.nn.functional.normalize(torch.stack((-2 * (x*z+w*y), 2*(x*x+y*y)-1), -1), dim=-1)
    relative = target - poses[:, :3]
    fx, fz = forward.unbind(-1)
    rx, ry, rz = relative.unbind(-1)
    sensors = proprio.clone()
    sensors[:, 14] = (-fz * rx + fx * rz) / 32
    sensors[:, 15] = ry / 32
    sensors[:, 16] = -(fx * rx + fz * rz) / 32
    sensors[:, 17] = remaining
    sensors[:, 18] = 1
    sensors[:, 19] = radius / 32
    return sensors


def fly(env, features, policy, rays, grid, objects, reset, arm):
    """Native retarget is for scoring the identified object, not for supplying policy hints."""
    ids, points = arm
    rows = []
    for index in ids:
        if index is None:
            rows.append([0, 0, 0, -1, 0, 0, 0, 0])
        else:
            rows.append([*objects['center'][index], index, *objects['half'][index],
                         env.layout_classes.index(objects['class'][index])])
    active = torch.tensor([point is not None for point in points], device=env.device)
    scored = torch.tensor([index is not None for index in ids], device=env.device)
    if not bool(active.any()):
        return ['no command'] * env.n
    actual, alive = scan(env, reset[0])
    np.testing.assert_allclose(actual, reset[1], atol=1e-4, rtol=0)
    np.testing.assert_array_equal(alive, reset[2])
    targets = torch.tensor(rows, device=env.device, dtype=torch.float32)
    env.retarget(targets)
    point = torch.tensor(np.array([p if p is not None else fallback for p, fallback in zip(points, actual[:, :3])]),
                         device=env.device, dtype=torch.float32)
    hidden = torch.zeros((env.n, policy.hidden_size), device=env.device)
    starts = torch.ones(env.n, device=env.device)
    outcomes = torch.where(active, 4, 0)  # unset active lanes time out
    for step in range(env.horizon):
        _, tokens = features.observe(env)
        proprio = actor_command(env.proprio, pose(env), point, 1 - step / env.horizon, radius=3.0)
        obstacles = policy.waypoint_obstacles(tokens, proprio, rays, grid)
        inputs = policy.actor_inputs(None, None, None, proprio, None, obstacles=obstacles)
        mean, hidden = policy.step(inputs, hidden, starts)
        actions = torch.where(active[:, None], deterministic_action(mean), 0).contiguous()
        env.step(actions)
        arrived = active & scored & env.success.bool()
        outcomes = torch.where(arrived, 1, outcomes)
        outcomes = torch.where(active & env.collision.bool(), 2, outcomes)
        outcomes = torch.where(active & env.out_of_bounds.bool(), 3, outcomes)
        active &= ~(arrived | env.done.bool())
        starts.zero_()
        if step % 30 == 29 and not bool(active.any()):
            break
    names = ['no command', 'success', 'collision', 'out of bounds', 'timeout']
    return [names[result] for result in outcomes.tolist()]


@torch.no_grad()
def compare(env, features, policy, seed):
    objects = landmark_table(env)
    grid = env.height // PATCH, env.width // PATCH
    camera = env.metadata['camera']
    rays = patch_rays(*grid, camera, env.device)
    body_rays = rays.cpu().numpy()
    nouns = ['car' if lane % 2 == 0 else 'building' for lane in range(env.n)]
    intents = [parse_move(COMMANDS[noun]) for noun in nouns]
    classes = [CLASSES.index('vehicle' if noun == 'car' else 'building') for noun in nouns]
    tracks = [VisionLandmarks() for _ in nouns]
    label_frames: list[np.ndarray] = []

    def observe(poses, survived):
        _, tokens = features.observe(env)
        d, p = policy.perception.predict(tokens, ground_prior(env.proprio, rays))
        depth = d.cpu().numpy()
        probability = p.cpu().numpy()[np.arange(env.n), :, classes]
        xyz, q = poses[:, :3], poses[:, 3:]
        eye = xyz + rotate(q, np.asarray(camera['offset_body_m']))
        points = eye[:, None, :] + rotate(q[:, None, :], body_rays * depth[..., None])
        # Identity labels are retained only for oracle selection and scoring, never passed to the tracker.
        frame = len(label_frames)
        label_frames.append(np.where(survived[:, None], env.patch_object.cpu().numpy(), -1))
        for lane in np.flatnonzero(survived):
            tracks[lane].observe(frame, depth[lane], probability[lane], points[lane], grid)

    env.set_free_flight(True)
    env.write_curriculum(fixed_lanes(env.device, no_gps=1.0))
    end, survived = scan(env, seed, observe)
    labels = np.stack(label_frames)
    memory = Landmarks(objects)
    oracle_ids, vision_ids, estimate, errors, recognition = [], [], [], [], []
    for i, (p, intent, tracker) in enumerate(zip(end[:, :3], intents, tracks)):
        seen = np.unique(labels[:, i])
        eligible = seen[seen >= 0]
        oracle = memory.select(intent, eligible, p, None) if survived[i] else None
        track = tracker.nearest(p) if survived[i] else None
        identity = None if track is None else identify(track, labels, i)
        correct = identity is not None and memory.select(intent, [identity], p, None) is not None
        oracle_ids.append(oracle)
        vision_ids.append(identity if correct else None)
        estimate.append(None if track is None else track.point)
        errors.append(float(box_distance(track.point, objects['center'][identity], objects['half'][identity]))
                      if track is not None and correct else None)
        recognition.append('scan failed' if not survived[i] else 'no detection' if track is None else
                           'correct class' if correct else 'wrong object or background')
    def centers(ids):
        return [None if idx is None else objects['center'][idx] for idx in ids]

    reset = (seed, end, survived)
    oracle_outcomes = fly(env, features, policy, rays, grid, objects, reset, (oracle_ids, centers(oracle_ids)))
    camera_outcomes = fly(env, features, policy, rays, grid, objects, reset, (vision_ids, estimate))
    corrected = fly(env, features, policy, rays, grid, objects, reset, (vision_ids, centers(vision_ids)))
    return [dict(lane=i, command=COMMANDS[noun], oracle_object=oracle_ids[i], camera_object=vision_ids[i],
                 recognition=recognition[i], target_error_m=errors[i], oracle=oracle_outcomes[i],
                 camera=camera_outcomes[i], camera_with_oracle_location=corrected[i])
            for i, noun in enumerate(nouns)]


def summarize(rows):
    result = {}
    for command in COMMANDS.values():
        cohort = [row for row in rows if row['command'] == command]
        paired = [row for row in cohort if row['camera_object'] is not None]
        errors = [row['target_error_m'] for row in cohort if row['target_error_m'] is not None]
        result[command] = {
            'episodes': len(cohort),
            'oracle_targets': sum(row['oracle_object'] is not None for row in cohort),
            'oracle_success': sum(row['oracle'] == 'success' for row in cohort),
            'wrong_object_or_background': sum(row['recognition'] == 'wrong object or background' for row in cohort),
            'missed_when_oracle_saw_target': sum(row['recognition'] == 'no detection' and row['oracle_object'] is not None for row in cohort),
            'scan_failed': sum(row['recognition'] == 'scan failed' for row in cohort),
            'no_target_in_scan': sum(row['oracle_object'] is None and row['recognition'] != 'scan failed' for row in cohort),
            'correct_class_tracks': len(errors),
            'same_instance_as_oracle': sum(row['camera_object'] is not None and row['camera_object'] == row['oracle_object'] for row in cohort),
            'location_over_3m_from_box': sum(error > LOCATION_TOLERANCE_M for error in errors),
            'location_median_box_error_m': float(np.median(errors)) if errors else None,
            'camera_success': sum(row['camera'] == 'success' for row in cohort),
            'camera_collision': sum(row['camera'] == 'collision' for row in cohort),
            'success_recovered_with_true_location': sum(
                row['camera'] != 'success' and row['camera_with_oracle_location'] == 'success' for row in paired),
            'flight_failed_even_with_true_location': sum(
                row['camera'] != 'success' and row['camera_with_oracle_location'] != 'success' for row in paired),
            'success_lost_with_true_location': sum(
                row['camera'] == 'success' and row['camera_with_oracle_location'] != 'success' for row in paired),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--library', type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument('--city', type=Path, default=DEFAULT_CITY)
    parser.add_argument('--eval-envs', type=int, default=32)
    parser.add_argument('--seed', type=int, default=TEST_SEED)
    args = parser.parse_args()
    if args.eval_envs < 2 or args.eval_envs % 2:
        parser.error('--eval-envs must be positive and even (alternating car and building)')
    saved = load_checkpoint(args.checkpoint)
    meta = saved['metadata']
    if meta['policy_mode'] != 'waypoint':
        parser.error('requires a waypoint checkpoint')
    features = checkpoint_features(meta, torch.device('cuda:0'))
    with open_env_checkpoint(args, meta, args.seed, TEST_STYLE) as env, env.execution():
        validate_checkpoint(saved, env, features)
        policy = build_policy(env, features, saved).eval()
        rows = compare(env, features, policy, args.seed)
        report = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                      city_fingerprint=env.metadata['city_fingerprint'], seed=args.seed,
                      scan_seconds=SCAN_SECONDS, pose_source='simulator pose supplied equally as a localization surrogate',
                      summary=summarize(rows), flights=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
