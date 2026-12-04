"""Paired near/hidden/far evaluations under the same sustained-hold objective."""
from typing import Any

import torch

from .protocol import TEST_SEED, TEST_STYLE, check_episodes
from .policies import build_policy
from .artifacts import emit, sha256
from .checkpoints import load_checkpoint, validate_checkpoint
from .curriculum import UNIFORM_WEIGHTS
from .evaluation import evaluate
from .features import checkpoint_features
from .native import TASK, CudaEnv

HIDDEN_WEIGHTS = (0., 0., 1.)
FAR_START_RANGE_M = (35., 50.)   # start distance band beyond the training range
NEAR_COHORTS = (('standard', UNIFORM_WEIGHTS), ('hidden', HIDDEN_WEIGHTS))
FAR_COHORTS = (('far', UNIFORM_WEIGHTS), ('hidden_far', HIDDEN_WEIGHTS))
# (start distance, cohorts) per CudaEnv: the standard hidden range stays separate from the out-of-range cohort.
START_RANGES = ((None, NEAR_COHORTS), (FAR_START_RANGE_M, FAR_COHORTS))
GPS_MODES = (('gps', 0.), ('no_gps', 1.))


def arm_key(meta):
    return meta['encoder'], meta['preprocessing'], meta.get('goal', 'global')


def features_by_checkpoint(checkpoints, make_features):
    """Feature extractor per checkpoint name. Checkpoints that agree on encoder, preprocessing and goal
    share one, built once by ``make_features(metadata)``."""
    arms: dict[tuple, Any] = {}
    features_of = {}
    for name, saved, _ in checkpoints:
        meta = saved['metadata']
        key = arm_key(meta)
        if key not in arms:
            arms[key] = make_features(meta)
        features_of[name] = arms[key]
    return features_of


def evaluate_cell(env, features, policy, weights, goal_refresh_steps):
    """Episodes for one cohort in both GPS modes."""
    return {mode: check_episodes(evaluate(env, features, policy=policy, seed=TEST_SEED, no_gps=no_gps,
                                          goal_refresh_steps=goal_refresh_steps, bucket_weights=weights))
            for mode, no_gps in GPS_MODES}


def evaluate_block(env, checkpoints, features_of, cohorts, args, results):
    for name, saved, transfer in checkpoints:
        features = features_of[name]
        validate_checkpoint(saved, env, features, for_task_transfer=transfer)
        policy = build_policy(env, features, saved)
        for cohort, weights in cohorts:
            cell = evaluate_cell(env, features, policy, weights, args.goal_refresh_steps)
            results[name]['cohorts'][cohort] = cell
            emit({'seed': TEST_SEED, 'goal_refresh_steps': args.goal_refresh_steps, 'results': results}, args.out)
            print({'checkpoint': name, 'cohort': cohort,
                   'success': {mode: value['success'] for mode, value in cell.items()}}, flush=True)
        del policy


def run(args):
    checkpoints = [(str(path), load_checkpoint(path), False) for path in args.checkpoint]
    checkpoints += [(str(path), load_checkpoint(path, for_task_transfer=True), True)
                    for path in args.baseline_checkpoint]
    first = checkpoints[0][1]['metadata']
    # Checkpoints may differ in goal representation (a patch-goal policy against a global-goal baseline).
    features_of = features_by_checkpoint(checkpoints, lambda meta: checkpoint_features(meta, torch.device('cuda:0')))
    results: dict[str, dict[str, Any]] = {name: {'sha256': sha256(name), 'selected_steps': saved['metadata']['steps'],
                      'source_task': saved['metadata']['task'], 'evaluation_task': TASK,
                      'explicit_task_transfer': transfer, 'cohorts': {}}
               for name, saved, transfer in checkpoints}
    for start_distance, cohorts in START_RANGES:
        with CudaEnv(args.library, args.eval_envs, TEST_SEED, first['width'], first['height'], TEST_STYLE,
                     first['control_mode'], args.city, start_distance=start_distance) as env:
            with env.execution():
                evaluate_block(env, checkpoints, features_of, cohorts, args, results)
    return results
