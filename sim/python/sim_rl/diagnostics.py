"""Diagnostic commands: per-stage throughput, a torch-profiler capture, a device-memory leak check, and
the trace-verification summary. Each builds the same trainer the training command would."""
from __future__ import annotations

import torch

from .artifacts import emit
from .envs import open_env
from .features import FrozenFeatures
from .native import HOVER_ACTIONS
from .policies import build_policy, mode_of
from .ppo import Trainer
from .profiling import capture, verify_trace
from .protocol import TRAIN_STYLE, seed_all
from .run_config import commands_of, make_config


def timed(fn, iterations):
    """Mean GPU seconds per call on the current (env) stream; one host sync at the end."""
    fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1000 / iterations


def _features(args):
    return FrozenFeatures(args.encoder, torch.device("cuda:0"), args.encoder_precision, args.goal)


def _warmed_trainer(args, env, features, config):
    """The policy the training command would build, with its trainer warmed up on this env."""
    policy = build_policy(env, features, memory_heads=args.memory_heads, commands=commands_of(args),
                          depth_view=args.depth_view)
    trainer = Trainer(env, features, policy, config)
    trainer.warmup(args.seed)
    return trainer


def _benchmark_row(args, features, config, num_envs):
    with open_env(args, num_envs, args.seed, TRAIN_STYLE) as env:
        with env.execution():
            trainer = _warmed_trainer(args, env, features, config)
            hover = torch.tensor(HOVER_ACTIONS[env.control_mode], device=env.device).expand(num_envs, -1).contiguous()
            native_step = timed(lambda: env.step(hover), args.iterations)
            encoder = timed(lambda: features.observe(env), args.iterations) if features.visual else None
            collect = timed(lambda: trainer.collect(config.rollout_steps), 1)
            update = timed(lambda: trainer.update(config.rollout_steps), 1)
    transitions = config.rollout_steps * num_envs
    return {"num_envs": num_envs, "native_step_seconds": native_step, "encoder_seconds": encoder,
            "collect_seconds": collect, "update_seconds": update,
            "transitions_per_second": transitions / (collect + update)}


def run_benchmark(args, started):
    rows = []
    for num_envs in args.batch_sizes:
        seed_all(args.seed)
        features = _features(args)
        rows.append(_benchmark_row(args, features, make_config(args), num_envs))
    emit({"arm": args.encoder, "policy_mode": mode_of(features), "control_mode": args.control,
          "rows": rows}, args.out)


def run_profile(args, started):
    seed_all(args.seed)
    features = _features(args)
    config = make_config(args)
    with open_env(args, args.num_envs, args.seed, TRAIN_STYLE) as env:
        with env.execution():
            trainer = _warmed_trainer(args, env, features, config)
            result = capture(trainer, args.out, args.iterations)
    emit(result)


def run_memory_check(args, started):
    seed_all(args.seed)
    features = _features(args)
    config = make_config(args)
    allocated = []
    with open_env(args, args.num_envs, args.seed, TRAIN_STYLE) as env:
        with env.execution():
            trainer = _warmed_trainer(args, env, features, config)
            for _ in range(args.repeats):
                length = trainer.collect(config.rollout_steps)
                trainer.update(length)
                env.stream.synchronize()
                allocated.append(torch.cuda.memory_allocated(env.device))
    growth = allocated[-1] - allocated[0]
    result = {"allocated_bytes": allocated, "growth_bytes": growth,
              "growth_tolerance_bytes": args.growth_tolerance_bytes}
    emit(result, args.out)
    if growth > args.growth_tolerance_bytes:
        raise RuntimeError(f"device memory grew by {growth} bytes across repeated iterations")


def run_verify_trace(args, started):
    emit({scope: verify_trace(args.trace, scope) for scope in ("sim.collect", "sim.ppo_update")})
