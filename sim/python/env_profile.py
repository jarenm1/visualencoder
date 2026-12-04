"""Native simulator step timing for one (env count, resolution): plain throughput, then the per-stage
breakdown and render statistics. Used by sim_profile.py (CLI) and sim_lod.py (fidelity sweep)."""
from __future__ import annotations

import time

import torch

from sim_rl.artifacts import DEFAULT_LIBRARY
from sim_rl.native import CudaEnv

WARMUP_STEPS = 10
ACTION_BOUND = 0.6                    # random velocity commands are uniform in [-ACTION_BOUND, ACTION_BOUND]
START_DISTANCE = (8.0, 60.0)          # episode start distance range (metres) used for the profile


def profile(n, width, height, steps, seed):
    with CudaEnv(DEFAULT_LIBRARY, n, seed, width, height, 0, "velocity", start_distance=START_DISTANCE) as env, \
            env.execution():
        generator = torch.Generator(device=env.device).manual_seed(seed)
        actions = torch.empty(n, env.action_dim, device=env.device)

        def step():
            actions.uniform_(-ACTION_BOUND, ACTION_BOUND, generator=generator)
            env.step(actions)

        for _ in range(WARMUP_STEPS):
            step()
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
        throughput = n * steps / (time.perf_counter() - started)
        env.set_profiling(True)
        for _ in range(steps):
            step()
        stages = env.profile()
        env.set_profiling(False)
        stats = env.render_stats()
    return {"envs": n, "width": width, "height": height, "steps_per_second": round(throughput),
            "stages_ms": {key: round(value, 4) for key, value in stages.items() if key != "steps"},
            "profiled_steps": int(stages["steps"]), "render": stats}
