"""Checkpoint format, provenance, validation against the live env, loading, and warm starts."""
from __future__ import annotations

import torch

from .artifacts import sha256
from .native import ABI_VERSION, SPLIT_SPECIFIC_METADATA, TASK
from .policies import mode_of

CHECKPOINT_FORMAT = "sim-drone-ppo-v3"
ACTOR_INPUTS = {
    "visual": "target-saliency(frozen CLS + patch tokens, goal-crop embedding: global or patch) + proprio(19)",
    "state": "privileged(29) + proprio(19)",
    "hint": "proprio(19)",
    "waypoint": "onboard sensors and commanded body-relative offset + frozen patch-depth obstacle view",
}
CRITIC_INPUTS = "privileged(29) + proprio(19)"
# Recorded and compared on load; the library hash is provenance only (rebuilds keep the contract).
CHECKED_KEYS = ("task", "abi_version", "action_dim", "horizon", "control_hz", "control_mode",
                "width", "height", "policy_mode", "encoder", "feature_dim", "encoder_fingerprint",
                "preprocessing", "goal", "native_task_contract")
# Values of keys added after earlier checkpoints were written.
UNRECORDED = {"goal": "global"}
# Keys a task transfer may change: the observation and reward contract is checked on the rest.
TRANSFER_UNCHECKED = ("task", "abi_version", "horizon", "native_task_contract")

# The previous task, which explicit visual-policy evaluation may transfer from. v5 changed the
# reward (search, reach and hold terms) and replaced the GPS lane with hint modes, which also adds a
# sensor lane; so a v4 policy, whose sensors differ, is still rejected by the contract check.
TRANSFER_SOURCE = ("city-drone-goal-v4", 7)
TRANSFER_CHANGED = {"task", "abi_version", "reward", "gps", "hints"}


def native_provenance(env, features):
    mode = mode_of(features)
    return {
        "format": CHECKPOINT_FORMAT, "task": TASK, "abi_version": ABI_VERSION,
        "action_dim": env.action_dim, "horizon": env.horizon, "control_hz": env.control_hz,
        "control_mode": env.control_mode, "catalog_size": env.catalog_size,
        "width": env.width, "height": env.height,
        "policy_mode": mode, "encoder": features.spec, "feature_dim": features.dim,
        "encoder_fingerprint": features.fingerprint, "preprocessing": features.preprocessing, "goal": features.goal,
        "actor_inputs": ACTOR_INPUTS[mode], "critic_inputs": CRITIC_INPUTS,
        "native_task_contract": env.task_contract, "native_library_sha256": sha256(env.library),
        "cities": list(env.city_fingerprints),
    }


def provenance(env, features, training):
    return {**native_provenance(env, features), **training}


def checkpoint(policy, metadata, steps):
    return {"format": CHECKPOINT_FORMAT, "metadata": {**metadata, "steps": steps},
            "model": policy.state_dict()}


def load_checkpoint(path, *, for_task_transfer=False):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint; earlier checkpoints "
                         f"cannot be used for {TASK} ABI {ABI_VERSION}")
    metadata = saved["metadata"]
    source = (metadata.get("task"), metadata.get("abi_version"))
    if source != (TASK, ABI_VERSION) and not (for_task_transfer and source == TRANSFER_SOURCE):
        raise ValueError(f"checkpoint targets an incompatible native ABI or task; retrain on sim_env ABI v{ABI_VERSION}")
    return saved


def _check_task_transfer(recorded, expected, features, for_task_transfer):
    """A previous-task checkpoint may be evaluated only as an explicit visual transfer whose
    dynamics, sensors and observation contract match the current task."""
    if not (for_task_transfer and features.visual and
            (recorded.get("task"), recorded.get("abi_version")) == TRANSFER_SOURCE):
        raise ValueError(f"only explicit visual-policy evaluation may transfer a {TRANSFER_SOURCE} checkpoint")
    # Visual actors never read privileged hold progress; controls, sensors and encoders must match.
    source_contract = {k: v for k, v in recorded["native_task_contract"].items() if k not in TRANSFER_CHANGED}
    target_contract = {k: v for k, v in expected["native_task_contract"].items() if k not in TRANSFER_CHANGED}
    if source_contract != target_contract:
        raise ValueError("task-transfer checkpoint differs in dynamics, sensors or observation contract")


def validate_checkpoint(saved, env, features, *, for_task_transfer=False):
    recorded = dict(saved["metadata"])
    # Checkpoints before multi-city training recorded their city inside the contract.
    recorded["native_task_contract"] = {key: value for key, value in recorded["native_task_contract"].items()
                                        if key not in SPLIT_SPECIFIC_METADATA}
    expected = native_provenance(env, features)
    transfer = (recorded.get("task"), recorded.get("abi_version")) != (TASK, ABI_VERSION)
    if transfer:
        _check_task_transfer(recorded, expected, features, for_task_transfer)
    for key in CHECKED_KEYS:
        if transfer and key in TRANSFER_UNCHECKED:
            continue
        if recorded.get(key, UNRECORDED.get(key)) != expected[key]:
            raise ValueError(f"checkpoint {key} differs from the native/feature configuration: "
                             f"recorded {recorded.get(key, UNRECORDED.get(key))!r}, current {expected[key]!r}")


def _gains_input_lanes(target, value):
    """A 2-D weight whose input dimension grew (a new command one-hot appended last)."""
    return target.dim() == 2 and target.shape[0] == value.shape[0] and target.shape[1] > value.shape[1]


def warm_start(policy, state):
    """Initialize ``policy`` from an earlier checkpoint's weights. Tensors of equal shape are copied;
    first layers that gained input lanes (the command one-hot appended last) keep the old columns and
    start the new ones at zero, so the warm-started policy initially acts exactly as before."""
    own = policy.state_dict()
    for name, value in state.items():
        if name not in own:
            continue
        target = own[name]
        if target.shape == value.shape:
            target.copy_(value)
        elif _gains_input_lanes(target, value):
            target.zero_()
            target[:, :value.shape[1]].copy_(value)
        else:
            raise ValueError(f"cannot warm-start {name}: {tuple(value.shape)} -> {tuple(target.shape)}")
