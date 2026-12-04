"""Policy construction: a new actor-critic for a feature arm, or one restored from a checkpoint."""
from __future__ import annotations

from .model import ActorCritic
from .native import PATCH
from .perception import load_heads


def mode_of(features):
    if features.goal == "waypoint":
        return "waypoint"
    return "visual" if features.visual else features.spec


def build_policy(env, features, saved=None, memory_heads=None, commands=1, depth_view=False, teacher_target=False):
    """Visual arms attend over the frozen patch grid; the grid is height//PATCH x width//PATCH.
    ``saved`` loads a checkpoint (its recorded spatial memory, depth view, commands and teacher
    target included); ``memory_heads`` starts a new spatial-memory policy from frozen perception
    heads trained on this exact encoder; ``commands`` > 1 makes a new policy command-conditioned
    (goal, explore); ``depth_view`` gives a new memory policy the heads' coarse obstacle view;
    ``teacher_target`` makes it a privileged teacher that also reads the true target position."""
    recorded = saved["metadata"].get("memory") if saved is not None else None
    memory = memory_heads is not None or bool(recorded)
    commands = saved["metadata"].get("commands", 1) if saved is not None else commands
    depth_view = bool(recorded.get("depth_view")) if recorded else depth_view
    if saved is not None and features.goal == "waypoint":
        depth_view = bool(saved["metadata"].get("waypoint"))
    teacher_target = bool(saved["metadata"].get("teacher_target")) if saved is not None else teacher_target
    policy = ActorCritic(mode_of(features), features.dim, features.goal_dim, env.height // PATCH, env.width // PATCH,
                         env.action_dim, features.goal, memory and features.goal != "waypoint",
                         commands, depth_view, teacher_target).to(env.device)
    if memory_heads is not None:
        policy.perception.load_state_dict(load_heads(memory_heads, features, env.device).state_dict())
    if saved is not None:
        policy.load_state_dict(saved["model"])
    return policy
