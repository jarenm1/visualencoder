"""The evaluation protocol: the env styles and seeds that keep training, validation and test apart,
the episode minimum a reported number needs, and the checkpoint-selection score. A leaf module:
perception and the evaluation code both import it."""
from __future__ import annotations

import random

import torch

TRAIN_STYLE, VALIDATION_STYLE, TEST_STYLE = 0, 1, 2
VALIDATION_SEED, TEST_SEED = 10_001, 20_002
PROBE_TRAIN_SEED = 30_003
MIN_EPISODES = 256


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_episodes(result):
    if result["episodes"] < MIN_EPISODES:
        raise RuntimeError(f"evaluation produced {result['episodes']} episodes; at least {MIN_EPISODES} required")
    return result


def selection_success(result, config):
    """Checkpoint selection: GPS success alone when no GPS episodes are trained, else the mean of both modes."""
    if config.no_gps_fraction == 0:
        return result["gps"]["policy"]["success"]
    return (result["gps"]["policy"]["success"] + result["no_gps"]["policy"]["success"]) / 2
