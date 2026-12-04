"""Evaluation commands: a checkpoint on one split, the held-out hard set, verifier labelling, and the
offline goal-localization probe."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from .artifacts import emit, sha256
from .checkpoints import load_checkpoint, validate_checkpoint
from .envs import open_env, open_env_checkpoint
from .evaluation import evaluate, heuristics_for
from .features import FrozenFeatures, checkpoint_features
from .hardset import evaluate_hard
from .native import PATCH, CudaEnv
from .policies import build_policy
from .probe import collect_frames, protocol_of, run_encoder, write_markdown
from .protocol import (PROBE_TRAIN_SEED, TEST_SEED, TEST_STYLE, TRAIN_STYLE, VALIDATION_SEED, VALIDATION_STYLE,
                       check_episodes, seed_all)

GPS_MODES = (("gps", 0.0), ("no_gps", 1.0))


def gps_modes(env, features, policy, seed, heuristics=True, goal_refresh_steps=0):
    """Policy (and optionally blind heuristics) in both GPS modes: GPS available and GPS denied."""
    results = {}
    for label, no_gps in GPS_MODES:
        results[label] = {"policy": check_episodes(evaluate(
            env, features, policy=policy, seed=seed, no_gps=no_gps, goal_refresh_steps=goal_refresh_steps))}
        if heuristics:
            results[label]["heuristics"] = {
                name: check_episodes(evaluate(env, features, heuristic=name, seed=seed, no_gps=no_gps))
                for name in heuristics_for(env.control_mode)}
    return results


def run_eval(args, started):
    saved = load_checkpoint(args.checkpoint)
    metadata = saved["metadata"]
    device = torch.device("cuda:0")
    features = checkpoint_features(metadata, device)
    seed, style = (VALIDATION_SEED, VALIDATION_STYLE) if args.split == "validation" else (TEST_SEED, TEST_STYLE)
    with open_env_checkpoint(args, metadata, seed, style) as env:
        with env.execution():
            validate_checkpoint(saved, env, features)
            policy = build_policy(env, features, saved)
            results = gps_modes(env, features, policy, seed,
                                goal_refresh_steps=metadata.get("goal_refresh_steps", 0))
    payload = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
               "split": args.split, "control_mode": metadata["control_mode"], **results}
    emit(payload, args.out)


def _hard_checkpoint_setup(args, device):
    """Checkpoint arm of eval-hard: its policy, features, env and start range."""
    saved = load_checkpoint(args.checkpoint)
    metadata = saved["metadata"]
    features = checkpoint_features(metadata, device)
    env = open_env_checkpoint(args, metadata, TEST_SEED, TEST_STYLE)
    start = tuple(metadata.get("start_distance") or ())
    return saved, metadata, features, env, start


def _hard_heuristic_setup(args, labels, device):
    """Blind-heuristic arm of eval-hard: a state-only feature arm and a velocity-mode env at the
    labels' start range."""
    features = FrozenFeatures("state", device, "fp16")
    start = tuple(labels["start_distance"])
    env = CudaEnv(args.library, args.eval_envs, TEST_SEED, args.width, args.height, TEST_STYLE, "velocity",
                  args.city, start_distance=start)
    return None, {"control_mode": "velocity"}, features, env, start


def run_eval_hard(args, started):
    """Held-out hard set (hardset.py) on verified-solvable test episodes, for a checkpoint or a blind
    heuristic (``gps``: fly straight at the hint, no vision)."""
    if (args.checkpoint is None) == (args.heuristic is None):
        raise SystemExit("eval-hard needs exactly one of --checkpoint and --heuristic")
    labels = torch.load(args.verifier, map_location="cpu", weights_only=False)
    device = torch.device("cuda:0")
    if args.checkpoint is not None:
        saved, metadata, features, env, start = _hard_checkpoint_setup(args, device)
    else:
        saved, metadata, features, env, start = _hard_heuristic_setup(args, labels, device)
    with env, env.execution():
        expected = {"city_fingerprint": env.metadata["city_fingerprint"], "seed": TEST_SEED, "style": TEST_STYLE,
                    "catalog_size": env.catalog_size}
        if {key: labels[key] for key in expected} != expected or tuple(labels["start_distance"]) != start:
            raise SystemExit(f"{args.verifier} labels another test catalogue than this checkpoint's")
        policy = None
        if saved is not None:
            validate_checkpoint(saved, env, features)
            policy = build_policy(env, features, saved)
            policy.eval()
        refresh = metadata.get("goal_refresh_steps", 0) if args.goal_refresh_steps is None else args.goal_refresh_steps
        results = evaluate_hard(env, features, policy, labels, TEST_SEED, refresh, args.heuristic)
    summary = {name: {key: result[key] for key in ("success", "collision", "out_of_bounds", "timeout")}
               for name, result in results.items() if name != "cohort_sizes"}
    print(json.dumps(summary), flush=True)
    source = ({"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint)}
              if args.checkpoint is not None else {"heuristic": args.heuristic})
    emit({**source, "goal_refresh_steps": refresh, "seconds": round(time.monotonic() - started, 1),
          "summary": summary, **results}, args.out)


def _split_seed_and_style(args):
    return {"train": (args.seed, TRAIN_STYLE), "validation": (VALIDATION_SEED, VALIDATION_STYLE),
            "test": (TEST_SEED, TEST_STYLE)}[args.split]


def run_verify(args, started):
    """Label every catalog entry of one split solvable or not (verifier.py) and summarize."""
    from .verifier import REASONS, verify  # noqa: PLC0415 (pulls in scipy; only verification needs it)
    seed, style = _split_seed_and_style(args)
    result = verify(args.library, args.city, seed, style, tuple(args.start_distance), args.catalog_size,
                    args.num_envs, lambda done, total: print(json.dumps({"read": done, "of": total}), flush=True)
                    if done % (args.num_envs * 32) == 0 or done == total else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({key: torch.as_tensor(value) if hasattr(value, "shape") else value for key, value in result.items()},
               args.out)
    reason, bucket, kind = result["reason"], result["meta"][:, 1], result["meta"][:, 2]
    summary = {"split": args.split, "seed": seed, "entries": int(len(reason)),
               "solvable": float((reason == 0).mean()),
               "reasons": {name: int((reason == k).sum()) for k, name in enumerate(REASONS)},
               "solvable_by_bucket": {b: float((reason[bucket == i] == 0).mean())
                                      for i, b in enumerate(("visible", "partial", "hidden")) if (bucket == i).any()},
               "solvable_by_class": {str(int(c)): float((reason[kind == c] == 0).mean()) for c in np.unique(kind)},
               "seconds": round(time.monotonic() - started, 1)}
    print(json.dumps(summary), flush=True)
    emit(summary, args.out.with_suffix(".json"))


def _probe_arms(args, device):
    """Visual arms keyed by spec; a spec without a visual encoder is refused."""
    arms = {}
    for spec in args.encoders:
        arm = FrozenFeatures(spec, device, args.encoder_precision)
        if not arm.visual:
            raise SystemExit(f"probe needs a visual encoder; {spec} has none")
        arms[spec] = arm
    return arms


def run_probe(args, started):
    if not args.encoders:
        raise SystemExit("--encoders must name at least one visual arm")
    device = torch.device("cuda:0")
    arms = _probe_arms(args, device)
    # Catalog goal tables render through the env, so each is built before that env's first reset.
    with open_env(args, args.probe_envs, PROBE_TRAIN_SEED, TRAIN_STYLE) as env:
        with env.execution():
            train_tables = {spec: arm.catalog_goals(env, args.appearance) for spec, arm in arms.items()}
            train_frames = collect_frames(env, args.train_frames, PROBE_TRAIN_SEED, args.seed, args.appearance)
            class_index = {name: env.layout_classes.index(name) for name in env.target_classes}
    with open_env(args, args.probe_envs, TEST_SEED, TEST_STYLE) as env:
        with env.execution():
            test_tables = {spec: arm.catalog_goals(env, args.appearance) for spec, arm in arms.items()}
            test_frames = collect_frames(env, args.test_frames, TEST_SEED, args.seed + 1, args.appearance)
    probe_config = {"epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate}
    encoders = {}
    for spec in args.encoders:
        seed_all(args.seed)
        encoders[spec] = run_encoder(arms.pop(spec), train_frames, train_tables.pop(spec), test_frames,
                                     test_tables.pop(spec), args.height // PATCH, args.width // PATCH, probe_config,
                                     args.seed, class_index)
    train_count, test_count = train_frames.images.shape[0], test_frames.images.shape[0]
    payload = {"protocol": protocol_of(train_count, test_count), "train_frames": train_count,
               "test_frames": test_count, "train_seed": PROBE_TRAIN_SEED, "test_seed": TEST_SEED,
               "control_mode": args.control, "width": args.width, "height": args.height,
               "seed": args.seed, "config": probe_config, "appearance": args.appearance,
               "target_classes": list(class_index), "encoders": encoders}
    args.out.mkdir(parents=True, exist_ok=True)
    emit(payload, args.out / "probe.json")
    (args.out / "probe.md").write_text(write_markdown(payload))
