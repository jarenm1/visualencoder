"""Held-out evaluation: first completed episode per environment, one readback after the horizon."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .curriculum import BUCKETS, UNIFORM_WEIGHTS, fixed_lanes
from .features import RefreshedGoals
from .memory import SpatialMemory, observe as observe_memory
from .model import EXPLORE_COMMAND, GOAL_COMMAND, deterministic_action
from .native import (
    EPISODE_CURRENT_TILES, EPISODE_HOLD_LANE, EPISODE_TERMINAL_TILES, HOVER_ACTIONS, INITIAL_DISTANCE_LANE,
    POSITION_SCALE, PRIVILEGED_BOX_DISTANCE_LANE, PRIVILEGED_HOLD_LANE, START_LANDED_LANE, TARGET_CLASS_LANE,
    VELOCITY_LANES, patch_grid,
)
from .perception import patch_rays
from .profiling import EVALUATE_EXPLORE_SCOPE, EVALUATE_SCOPE, gpu_range
from .stats import wilson

GPS_SPEED_GAIN = 0.5             # 1/s, proportional horizontal and vertical gain on GPS error (metres)
GPS_MAX_HORIZONTAL = 4.0         # m/s
GPS_MAX_VERTICAL = 2.0           # m/s
GPS_MAX_YAW_RATE = 1.5           # rad/s
# proprio lanes 14..16 hold the target hint (right, up, -forward) in metres / POSITION_SCALE; lane 18 is hint available.
HINT_RIGHT_LANE, HINT_UP_LANE, HINT_FORWARD_LANE = 14, 15, 16
GPS_LANE = 18
STATIONARY_SPEED = 0.2           # m/s below which an agent far from its target is stationary
STATIONARY_DISTANCE = 6.0        # m
FLYING, LANDED = 0, 1            # start-landed states
START_STATES = (FLYING, LANDED)
FIELDS = ("completed", "success", "collision", "out_of_bounds", "timeout", "success_steps",
          "return", "return_squared", "steps")


def heuristics_for(control_mode):
    """Blind hover and random baselines in both modes; the GPS pursuit needs velocity commands."""
    return ("hover", "random", "gps") if control_mode == "velocity" else ("hover", "random")


def gps_pursuit(proprio, action_scales):
    """Velocity-mode GPS pursuit: float32 [n, 4] actions from the proprio GPS hint.

    Commands are proportional to the GPS error and capped; yaw turns toward the target
    bearing. Environments without GPS receive a zero (hover) command. Commands are divided by
    the native action scales, so actions are in [-1, 1] before clamping.
    """
    right = proprio[:, HINT_RIGHT_LANE] * POSITION_SCALE
    up = proprio[:, HINT_UP_LANE] * POSITION_SCALE
    forward = -proprio[:, HINT_FORWARD_LANE] * POSITION_SCALE
    horizontal = torch.stack((forward, right), dim=-1) * GPS_SPEED_GAIN
    speed = horizontal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    horizontal = horizontal * (speed.clamp(max=GPS_MAX_HORIZONTAL) / speed)
    vertical = (up * GPS_SPEED_GAIN).clamp(-GPS_MAX_VERTICAL, GPS_MAX_VERTICAL)
    bearing = torch.atan2(right, forward)
    yaw_rate = (-bearing).clamp(-GPS_MAX_YAW_RATE, GPS_MAX_YAW_RATE)
    command = torch.stack((horizontal[:, 0], horizontal[:, 1], vertical, yaw_rate), dim=-1)
    scale = torch.tensor(action_scales, device=proprio.device, dtype=torch.float32)
    actions = (command / scale).clamp(-1, 1)
    available = proprio[:, GPS_LANE:GPS_LANE + 1]
    return actions * available


@dataclass
class _Tally:
    """Per-environment accumulators on the device; reduced into tables once after the horizon."""
    active: torch.Tensor
    starts: torch.Tensor
    completed: torch.Tensor
    success: torch.Tensor
    collision: torch.Tensor
    out_of_bounds: torch.Tensor
    bucket: torch.Tensor
    steps: torch.Tensor
    returns: torch.Tensor
    observed_tiles: torch.Tensor
    stationary_away: torch.Tensor
    arrived: torch.Tensor
    first_arrival_steps: torch.Tensor
    post_arrival_steps: torch.Tensor
    post_arrival_holding: torch.Tensor
    lost_hold: torch.Tensor

    @classmethod
    def zeros(cls, n, device):
        def zeros():
            return torch.zeros(n, device=device)
        return cls(active=torch.ones(n, device=device), starts=torch.ones(n, device=device),
                   completed=zeros(), success=zeros(), collision=zeros(), out_of_bounds=zeros(),
                   bucket=zeros(), steps=zeros(), returns=zeros(), observed_tiles=zeros(),
                   stationary_away=zeros(), arrived=zeros(), first_arrival_steps=zeros(),
                   post_arrival_steps=zeros(), post_arrival_holding=zeros(), lost_hold=zeros())


def _expected_mode(features):
    if features.goal == "waypoint":
        return "waypoint"
    return "visual" if features.visual else features.spec


def _check_arm(env, features, policy, heuristic):
    if (policy is None) == (heuristic is None):
        raise ValueError("provide exactly one trained policy or blind heuristic")
    if heuristic is not None and heuristic not in heuristics_for(env.control_mode):
        raise ValueError(f"blind heuristic {heuristic} is unavailable in {env.control_mode} mode")
    if policy is not None and policy.mode != _expected_mode(features):
        raise ValueError("policy mode differs from the frozen feature arm")


def _prepare_episodes(env, features, policy, bucket_weights, no_gps, appearance, coarse, wrong, entries, seed):
    """Write the curriculum, fix first catalog entries if given, reset; returns catalog goals or None."""
    if len(bucket_weights) != len(BUCKETS) or min(bucket_weights) < 0 or sum(bucket_weights) <= 0:
        raise ValueError("bucket_weights must contain three nonnegative weights with positive sum")
    env.write_curriculum(fixed_lanes(env.device, tuple(bucket_weights), no_gps, appearance, coarse, wrong))
    goals = features.catalog_goals(env, appearance) if policy is not None and features.image_goal else None
    if entries is not None:
        env.next_catalog.copy_(entries)
    env.reset(seed)
    return goals


def _checkpoint_command(env, features, policy, goal_source, spatial, rays, grid, waypoint, hidden, starts,
                        hover, goal_command):
    cls, tokens = features.observe(env) if features.visual else (None, None)
    goal = goal_source.step(starts) if goal_source is not None else None
    memory = (observe_memory(policy, spatial, cls, tokens, goal, env.proprio, starts)
              if spatial is not None else None)
    obstacles = policy.waypoint_obstacles(tokens, env.proprio, rays, grid) if waypoint else None
    inputs, _ = policy.actor_inputs_and_features(cls, tokens, goal, env.proprio, env.privileged, memory,
                                                 goal_command, obstacles=obstacles)
    mean, hidden = policy.step(inputs, hidden, starts)
    command = deterministic_action(mean)
    if waypoint:
        command = torch.where(env.proprio[:, GPS_LANE:GPS_LANE + 1] > 0.5, command, hover)
    return command, hidden


def _heuristic_command(heuristic, env, hover, generator):
    if heuristic == "hover":
        return hover
    if heuristic == "gps":
        return gps_pursuit(env.proprio, env.action_scales)
    if heuristic == "random":
        return torch.rand((env.n, env.action_dim), device=env.device, generator=generator) * 2 - 1
    raise ValueError(f"unknown blind heuristic {heuristic}")


def _record_stationary(tally, env):
    speed = env.diagnostics[:, VELOCITY_LANES].square().sum(-1).sqrt()
    far = env.privileged[:, PRIVILEGED_BOX_DISTANCE_LANE] * POSITION_SCALE > STATIONARY_DISTANCE
    tally.stationary_away.add_(tally.active * ((speed < STATIONARY_SPEED) & far).float())


def _record_step(tally, env, hold_steps, arrival_steps):
    active = tally.active
    finished = active * env.done
    tally.returns.add_(active * env.reward)
    tally.steps.add_(active)
    # Terminal hold survives native autoreset; include arrivals on the final action.
    hold = torch.where(env.done.bool(), env.episode_diagnostics[:, EPISODE_HOLD_LANE],
                       env.privileged[:, PRIVILEGED_HOLD_LANE] * hold_steps)
    holding = (hold > 0).float()
    reached = active * (hold >= arrival_steps - 0.5).float()  # Normalized integer counter.
    tally.first_arrival_steps.add_(reached * (1 - tally.arrived) * tally.steps)
    torch.maximum(tally.arrived, reached, out=tally.arrived)
    tally.post_arrival_steps.add_(active * tally.arrived)
    tally.post_arrival_holding.add_(active * tally.arrived * holding)
    torch.maximum(tally.lost_hold, active * tally.arrived * (1 - holding), out=tally.lost_hold)
    tally.completed.add_(finished)
    tally.success.add_(finished * env.success)
    tally.collision.add_(finished * env.collision * (1 - env.success))
    tally.out_of_bounds.add_(finished * env.out_of_bounds * (1 - env.success) * (1 - env.collision))
    tally.bucket.add_(finished * env.ended_bucket)
    tally.observed_tiles.add_(finished * env.episode_diagnostics[:, EPISODE_TERMINAL_TILES])
    active.mul_(1 - env.done)
    tally.starts.copy_(env.done)


def _reduce_tables(tally, env, start_landed, target_class):
    """Reduce first-episode records on the GPU into [field, bucket, start-landed] and class tables."""
    device = env.device
    timeout = tally.completed - tally.success - tally.collision - tally.out_of_bounds
    rows = torch.stack((tally.completed, tally.success, tally.collision, tally.out_of_bounds,
                        timeout, tally.steps * tally.success, tally.returns, tally.returns.square(), tally.steps))
    bucket_onehot = (tally.bucket.unsqueeze(-1) == torch.arange(len(BUCKETS), device=device, dtype=torch.float32))
    bucket_onehot = bucket_onehot.float() * tally.completed.unsqueeze(-1)
    landed_onehot = torch.stack((1 - start_landed, start_landed), dim=-1)
    table = torch.einsum("kn,nb,ns->kbs", rows, bucket_onehot, landed_onehot)
    layout = torch.tensor([env.layout_classes.index(name) for name in env.target_classes], device=device,
                          dtype=torch.float32)
    class_table = torch.stack((tally.completed, tally.success)) @ (target_class.unsqueeze(-1) == layout).float()
    return table, class_table


def _aggregate(cells, buckets, landed):
    """Sum table cells over the selected buckets and start-landed indices."""
    return [sum(cells[k][b][s] for b in buckets for s in landed) for k in range(len(FIELDS))]


def _rates(values):
    completed, success, collision, out_of_bounds, timeout, success_steps, _, _, steps = values
    if completed == 0:
        return {"episodes": 0}
    return {"episodes": round(completed), "success": success / completed,
            "success_wilson95": wilson(success, round(completed)),
            "collision": collision / completed, "out_of_bounds": out_of_bounds / completed,
            "timeout": timeout / completed, "mean_steps": steps / completed,
            "mean_success_steps": success_steps / success if success else None}


def summarize(n, cells, policy, horizon, no_gps):
    overall = _aggregate(cells, range(len(BUCKETS)), START_STATES)
    result = {"policy": policy, "horizon_terminal": horizon, "no_gps_fraction": no_gps, **_rates(overall)}
    returns, squares = overall[6], overall[7]
    mean_return = returns / n
    result["mean_return"] = mean_return
    result["return_standard_error"] = (max(0.0, squares / n - mean_return * mean_return) / n) ** 0.5
    result["buckets"] = {name: _rates(_aggregate(cells, [b], START_STATES)) | {"bucket": name}
                         for b, name in enumerate(BUCKETS)}
    result["start_landed"] = {"flying": _rates(_aggregate(cells, range(len(BUCKETS)), [FLYING])),
                              "landed": _rates(_aggregate(cells, range(len(BUCKETS)), [LANDED]))}
    result["bucket_start"] = {name: {"flying": _rates(_aggregate(cells, [b], [FLYING])),
                                     "landed": _rates(_aggregate(cells, [b], [LANDED]))}
                              for b, name in enumerate(BUCKETS)}
    return result


def _episode_extras(env, tally, initial_coverage, initial_distance):
    """Start-distance, coverage, stationary, and arrival/hold statistics beyond the outcome table."""
    arrival_count = float(tally.arrived.sum())
    return {
        "start_box_distance_m": {"min": float(initial_distance.min()), "max": float(initial_distance.max()),
                                 "mean": float(initial_distance.mean())},
        "mean_observed_tiles": float(tally.observed_tiles.mean()),
        "mean_new_observed_tiles": float((tally.observed_tiles - initial_coverage).mean()),
        "stationary_away_fraction": float(tally.stationary_away.sum() / tally.steps.sum().clamp_min(1)),
        "arrival_rate": arrival_count / env.n,
        "mean_first_arrival_seconds": (float(tally.first_arrival_steps.sum()) / arrival_count / env.control_hz
                                       if arrival_count else None),
        "post_arrival_hold_fraction": (float(tally.post_arrival_holding.sum() / tally.post_arrival_steps.sum())
                                       if arrival_count else None),
        "hold_loss_after_arrival_rate": float(tally.lost_hold.sum()) / arrival_count if arrival_count else None,
        "arrival_to_success_rate": float(tally.success.sum()) / arrival_count if arrival_count else None,
    }


@torch.no_grad()
def evaluate(env, features, policy=None, heuristic=None, seed=0, no_gps=0.0, appearance=1.0,
             goal_refresh_steps=0, bucket_weights=UNIFORM_WEIGHTS, coarse=0.0, wrong=0.0, entries=None,
             category=None):
    """Deterministic policy (tanh of the mean) or blind heuristic over one reset of the native finite horizon.

    Curriculum is uniform over visibility buckets with p_no_gps = ``no_gps`` (episodes without a
    target hint), hinted episodes coarse / wrong with probabilities ``coarse`` / ``wrong`` (precise
    otherwise), and the given appearance strength. ``entries`` (int32 [n] catalog indices, -1 to
    sample) fixes each environment's first episode (the hard set); ``category``
    (category.CategoryReferences) starts every goal from another same-type object's reference until
    the refresh sees the actual target. Outcomes are exclusive
    (success > collision > out_of_bounds > timeout) and recorded only for each environment's first
    completed episode.
    """
    _check_arm(env, features, policy, heuristic)
    waypoint = policy is not None and policy.mode == "waypoint"
    n, device = env.n, env.device
    goals = _prepare_episodes(env, features, policy, bucket_weights, no_gps, appearance, coarse, wrong, entries,
                              seed)
    goal_source = (RefreshedGoals(env, features, goals, goal_refresh_steps, category, float(category is not None))
                   if goals is not None else None)
    start_landed = env.diagnostics[:, START_LANDED_LANE].clamp(0, 1).clone()
    target_class = env.diagnostics[:, TARGET_CLASS_LANE].clone()
    initial_coverage = env.episode_diagnostics[:, EPISODE_CURRENT_TILES].clone()
    initial_distance = env.diagnostics[:, INITIAL_DISTANCE_LANE].clone()
    tally = _Tally.zeros(n, device)
    hold_steps = env.metadata["success"]["hold_steps"]
    arrival_steps = env.metadata["success"]["arrival_steps"]
    actions = torch.empty((n, env.action_dim), device=device)
    hidden = torch.zeros((n, policy.hidden_size), device=device) if policy is not None else None
    grid = patch_grid(env)
    spatial = SpatialMemory(n, *grid, env.metadata["camera"], device) if policy is not None and policy.spatial else None
    rays = patch_rays(*grid, env.metadata["camera"], device) if waypoint else None
    hover = torch.tensor(HOVER_ACTIONS[env.control_mode], device=device).expand(n, -1)
    goal_command = torch.full((n,), GOAL_COMMAND, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    if policy is not None:
        policy.eval()
    with gpu_range(EVALUATE_SCOPE):
        for _ in range(env.horizon):
            _record_stationary(tally, env)
            if policy is not None:
                command, hidden = _checkpoint_command(env, features, policy, goal_source, spatial, rays, grid,
                                                      waypoint, hidden, tally.starts, hover, goal_command)
            else:
                command = _heuristic_command(heuristic, env, hover, generator)
            actions.copy_(command)
            env.step(actions)
            _record_step(tally, env, hold_steps, arrival_steps)
    table, class_table = _reduce_tables(tally, env, start_landed, target_class)
    unfinished = tally.active.sum()
    env.stream.synchronize()  # Explicit evaluation end-batch boundary.
    values = table.sum((1, 2)).cpu().tolist()
    if unfinished.item() != 0 or round(values[0]) != n:
        raise RuntimeError(f"native finite horizon violated: {n - round(values[0])} environments unfinished")
    cells = table.cpu().tolist()
    result = summarize(n, cells, policy=heuristic or "checkpoint", horizon=env.horizon, no_gps=no_gps)
    result["appearance"] = appearance
    result["goal_refresh_steps"] = goal_refresh_steps if goals is not None else 0
    result["goal_box_source"] = "simulator" if goals is not None and goal_refresh_steps else None
    result["bucket_weights"] = list(bucket_weights)
    result.update(_episode_extras(env, tally, initial_coverage, initial_distance))
    result["classes"] = {name: {"episodes": round(count), "success": hits / count if count else None}
                         for name, count, hits in zip(env.target_classes, *class_table.cpu().tolist())}
    return result


@torch.no_grad()
def evaluate_explore(env, features, policy, seed=0, appearance=1.0, no_gps=1.0):
    """Deterministic policy under the explore command (no goal) for one reset of the horizon: surface
    tiles observed by each environment's first episode (native coverage), and how it ended."""
    n, device = env.n, env.device
    env.write_curriculum(fixed_lanes(device, no_gps=no_gps, appearance=appearance))
    env.reset(seed)
    spatial = SpatialMemory(n, *patch_grid(env), env.metadata["camera"], device) if policy.spatial else None
    command = torch.full((n,), EXPLORE_COMMAND, dtype=torch.long, device=device)
    goal = torch.zeros((n, features.goal_dim), device=device) if features.visual else None
    no_goal = torch.zeros(n, device=device)
    starts, active = torch.ones(n, device=device), torch.ones(n, device=device)
    hidden = torch.zeros((n, policy.hidden_size), device=device)
    tiles, crashed, left, steps = (torch.zeros(n, device=device) for _ in range(4))
    policy.eval()
    with gpu_range(EVALUATE_EXPLORE_SCOPE):
        for _ in range(env.horizon):
            cls, tokens = features.observe(env) if features.visual else (None, None)
            memory = (observe_memory(policy, spatial, cls, tokens, goal, env.proprio, starts, no_goal)
                      if spatial is not None else None)
            inputs, _ = policy.actor_inputs_and_features(cls, tokens, goal, env.proprio, env.privileged, memory, command)
            mean, hidden = policy.step(inputs, hidden, starts)
            env.step(deterministic_action(mean).contiguous())
            finished = active * env.done
            steps.add_(active)
            tiles.add_(finished * env.episode_diagnostics[:, EPISODE_TERMINAL_TILES])
            crashed.add_(finished * env.collision)
            left.add_(finished * env.out_of_bounds * (1 - env.collision))
            active.mul_(1 - env.done)
            starts.copy_(env.done)
    env.stream.synchronize()  # Explicit evaluation end-batch boundary.
    return {"episodes": n, "mean_observed_tiles": float(tiles.mean()), "collision": float(crashed.mean()),
            "out_of_bounds": float(left.mean()), "mean_steps": float(steps.mean()), "no_gps_fraction": no_gps,
            "appearance": appearance}
