"""Run configuration from parsed arguments: the PPO config, the training settings recorded in
checkpoint metadata, and the verifier labels that gate hard-episode replay."""
from __future__ import annotations

import torch

from .artifacts import sha256
from .memory import CELL, EGO, EGO_RADIUS, GRID
from .ppo import Config
from .protocol import TRAIN_STYLE


def make_config(args):
    return Config(total_steps=args.total_steps, rollout_steps=args.rollout_steps,
                  sequence_length=args.sequence_length, epochs=args.epochs,
                  minibatch_sequences=args.minibatch_sequences, learning_rate=args.learning_rate,
                  gamma=args.gamma, gae_lambda=args.gae_lambda, clip=args.clip, entropy=args.entropy,
                  value_coefficient=args.value_coefficient, max_grad_norm=args.max_grad_norm,
                  curriculum=args.curriculum, aux_coefficient=args.aux_coefficient,
                  no_gps_fraction=args.no_gps_fraction, appearance=args.appearance,
                  coarse_hint_fraction=args.coarse_hint_fraction, wrong_hint_fraction=args.wrong_hint_fraction,
                  goal_refresh_steps=args.goal_refresh_steps, explore_fraction=args.explore_fraction,
                  mask_confusion=args.mask_confusion, replay_fraction=args.replay_fraction,
                  category_goal_fraction=args.category_goal_fraction)


def commands_of(args):
    return 2 if args.explore_fraction > 0 else 1


def _memory_settings(args):
    if args.memory_heads is None:
        return None
    return {
        "heads": str(args.memory_heads), "heads_sha256": sha256(args.memory_heads),
        "grid": GRID, "cell_m": CELL, "ego": EGO, "ego_radius_m": EGO_RADIUS,
        "pose": "dead reckoning from noisy gyro and body velocity", "depth": "frozen monocular patch heads",
        "depth_view": args.depth_view}


def _waypoint_settings(memory):
    return {"source": "simulator-supplied precise location hint (1–5 m uncertainty)",
            "heads": memory["heads"], "heads_sha256": memory["heads_sha256"]}


def training_settings(args):
    memory = _memory_settings(args)
    waypoint = None
    if args.goal == "waypoint":
        waypoint = _waypoint_settings(memory)
        memory = None
    return {"curriculum": args.curriculum, "no_gps_fraction": args.no_gps_fraction,
            "coarse_hint_fraction": args.coarse_hint_fraction, "wrong_hint_fraction": args.wrong_hint_fraction,
            "aux_coefficient": args.aux_coefficient, "appearance": args.appearance,
            "goal_refresh_steps": args.goal_refresh_steps,
            "goal_box_source": "simulator" if args.goal_refresh_steps else None,
            "start_distance": args.start_distance, "memory": memory,
            "waypoint": waypoint,
            "train_cities": None if not args.train_cities else {
                "paths": [str(path) for path in (args.city, *args.train_cities)],
                "catalog_size_per_city": args.city_catalog_size},
            "explore_fraction": args.explore_fraction, "commands": commands_of(args),
            "teacher_target": args.teacher_target,
            "mask_confusion": args.mask_confusion,
            "category_goal_fraction": args.category_goal_fraction,
            "replay": None if not args.replay_fraction else {"fraction": args.replay_fraction,
                                                             "verifier": str(args.verifier),
                                                             "verifier_sha256": sha256(args.verifier)},
            "init_from": None if args.init_from is None else {"path": str(args.init_from),
                                                               "sha256": sha256(args.init_from)}}


def solvable_labels(args, env):
    """The verifier's solvable mask for this training catalogue (None without hard-episode replay);
    refuses labels computed for another city, seed, start range or catalogue size."""
    if not args.replay_fraction:
        return None
    if args.verifier is None:
        raise SystemExit("--replay-fraction needs --verifier (train.py verify --split train --seed <seed>)")
    labels = torch.load(args.verifier, map_location="cpu", weights_only=False)
    expected = {"city_fingerprint": env.metadata["city_fingerprint"], "seed": args.seed, "style": TRAIN_STYLE,
                "start_distance": tuple(args.start_distance), "catalog_size": env.catalog_size}
    found = {key: tuple(labels[key]) if key == "start_distance" else labels[key] for key in expected}
    if found != expected:
        raise SystemExit(f"{args.verifier} labels another catalogue: {found} != {expected}")
    return labels["solvable"].bool()
