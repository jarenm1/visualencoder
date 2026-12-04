"""Mine flight frames for encoder evaluation and post-training.

A frozen visual policy flies fixed catalog goals (no oracle refresh); it is only the camera
operator that produces realistic drone viewpoints. Every ``stride`` control steps each
environment's observation is stored with simulator ground truth: target box and visibility
(privileged), per-patch object and depth labels, diagnostics and the catalog entry. Encoder
failures are defined later by fresh probes on frozen features (``confusion-probe --samples``,
``failures.py``), not by this policy. ``kind`` records the policy's own saliency outcome as
metadata only:

  normal       the policy's saliency agrees with ground truth
  wrong_peak   target visible, policy confident it is in view (P > 0.5), peak patch off the target
  false_view   target not visible, policy confident it is in view (it locked onto something else)

``normal_rate`` < 1 keeps only that fraction of normal samples (the old policy-failure mining);
encoder-centric mining keeps every sample (``--normal-rate 1``). Each split directory holds uint8
frames, the labels above, the policy saliency summary, and the goal-crop image of every catalog
entry used (``goal_images`` indexed by ``goal_index``), stored as images so an updated encoder
re-encodes them. Mining is an offline boundary: host copies happen once per sampled step.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import torch

from .protocol import TEST_SEED, TEST_STYLE, TRAIN_STYLE, VALIDATION_SEED, VALIDATION_STYLE
from .policies import build_policy
from .artifacts import emit, sha256
from .checkpoints import load_checkpoint, validate_checkpoint
from .curriculum import fixed_lanes
from .features import checkpoint_features, crop_goals
from .memory import SpatialMemory, observe as observe_memory
from .model import GOAL_COMMAND, deterministic_action, saliency_targets
from .native import PATCH, CudaEnv

KINDS = ("normal", "wrong_peak", "false_view")
KIND_WRONG_PEAK, KIND_FALSE_VIEW = 1, 2
IN_VIEW_THRESHOLD = 0.5     # the policy calls the target in view above this probability
SPLITS = {"train": (TRAIN_STYLE, 40_001), "validation": (VALIDATION_STYLE, VALIDATION_SEED + 7),
          "test": (TEST_STYLE, TEST_SEED + 7)}
# Step ids of mined frames: round * ROUND_STEP_STRIDE + control step. ``refine`` decodes the round from it.
ROUND_STEP_STRIDE = 10_000


@dataclass
class MinedRows:
    """Sampled columns of one split, one host chunk per sampled step. Field order is the on-disk order."""
    images: list = field(default_factory=list)
    privileged: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)
    catalog: list = field(default_factory=list)
    kind: list = field(default_factory=list)
    in_view: list = field(default_factory=list)
    peak: list = field(default_factory=list)
    step: list = field(default_factory=list)
    patch_object: list = field(default_factory=list)
    patch_depth: list = field(default_factory=list)

    def kept(self):
        return sum(len(chunk) for chunk in self.kind)

    def stacked(self):
        return {name: torch.cat(chunks).numpy() for name, chunks in vars(self).items()}


@dataclass
class Outcome:
    """The policy's saliency reading for every environment at one step."""
    kind: torch.Tensor      # long [n], index into KINDS
    in_view: torch.Tensor   # float [n], policy P(target in view)
    peak: torch.Tensor      # long [n], most likely patch


def saliency_outcome(logits, privileged, grid_h, grid_w):
    probs = logits.softmax(-1)
    in_view = 1 - probs[:, -1]
    peak = probs[:, :-1].argmax(-1)
    _, visible, on_target = saliency_targets(privileged, grid_h, grid_w)
    hit = on_target.gather(1, peak.unsqueeze(-1)).squeeze(-1)
    confident = in_view > IN_VIEW_THRESHOLD
    kind = torch.zeros(len(peak), dtype=torch.long, device=peak.device)
    kind[visible & confident & ~hit] = KIND_WRONG_PEAK
    kind[~visible & confident] = KIND_FALSE_VIEW
    return Outcome(kind, in_view, peak)


def append_rows(rows, env, outcome, ids, step_id):
    rows.images.append((env.obs[ids] * 255).round().to(torch.uint8).cpu())
    rows.privileged.append(env.privileged[ids].cpu())
    rows.diagnostics.append(env.diagnostics[ids].cpu())
    rows.catalog.append(env.catalog_index[ids].long().cpu())
    rows.kind.append(outcome.kind[ids].cpu())
    rows.in_view.append(outcome.in_view[ids].cpu())
    rows.peak.append(outcome.peak[ids].cpu())
    rows.step.append(torch.full((len(ids),), step_id))
    rows.patch_object.append(env.patch_object[ids].cpu())
    rows.patch_depth.append(env.patch_depth[ids].to(torch.float16).cpu())


@torch.no_grad()
def goal_images(env, catalog):
    """uint8 [U,3,H,W] goal-crop images for sorted unique catalog indices. Each render_goals call
    renders n consecutive entries, so one call covers every wanted index inside its window."""
    wanted = sorted(set(catalog))
    images = {}
    position = 0
    while position < len(wanted):
        first = wanted[position]
        env.render_goals(first)
        crops = crop_goals(env.goal_views, env.goal_crops)
        while position < len(wanted) and wanted[position] < first + env.n:
            index = wanted[position]
            images[index] = (crops[index - first].clamp(0, 1) * 255).round().to(torch.uint8).cpu()
            position += 1
    return wanted, torch.stack([images[index] for index in wanted]).numpy()


@torch.no_grad()
def mine_split(args, saved, features, split):
    style, seed = SPLITS[split]
    metadata = saved["metadata"]
    out = args.out / split
    out.mkdir(parents=True, exist_ok=False)
    rows = MinedRows()
    sampled = 0
    with CudaEnv(args.library, args.num_envs, seed, metadata["width"], metadata["height"], style,
                 metadata["control_mode"], args.city) as env, env.execution():
        validate_checkpoint(saved, env, features, for_task_transfer=args.allow_task_transfer)
        policy = build_policy(env, features, saved)
        policy.eval()
        grid_h, grid_w = env.height // PATCH, env.width // PATCH
        env.write_curriculum(fixed_lanes(env.device, appearance=args.appearance))
        table = features.catalog_goals(env, args.appearance)
        generator = torch.Generator(device=env.device).manual_seed(seed)
        spatial = (SpatialMemory(env.n, grid_h, grid_w, env.metadata["camera"], env.device)
                   if policy.spatial else None)
        goal_command = torch.full((env.n,), GOAL_COMMAND, dtype=torch.long, device=env.device)
        for round_index in range(args.rounds):
            env.reset(seed + round_index)
            hidden = torch.zeros((env.n, policy.hidden_size), device=env.device)
            starts = torch.ones(env.n, device=env.device)
            for step in range(env.horizon * args.horizons):
                cls, tokens = features.observe(env)
                goal = table[env.catalog_index.long()].float()
                memory = (observe_memory(policy, spatial, cls, tokens, goal, env.proprio, starts)
                          if spatial is not None else None)
                inputs, logits = policy.actor_inputs_and_features(cls, tokens, goal, env.proprio, env.privileged,
                                                                  memory, goal_command)
                if step % args.stride == args.stride - 1:
                    outcome = saliency_outcome(logits, env.privileged, grid_h, grid_w)
                    keep = ((outcome.kind > 0)
                            | (torch.rand(env.n, device=env.device, generator=generator) < args.normal_rate))
                    ids = keep.nonzero().squeeze(-1)
                    sampled += env.n
                    if len(ids):
                        append_rows(rows, env, outcome, ids, round_index * ROUND_STEP_STRIDE + step)
                mean, hidden = policy.step(inputs, hidden, starts)
                env.step(deterministic_action(mean).contiguous())
                starts.copy_(env.done)
            print(json.dumps({"split": split, "round": round_index, "kept": rows.kept()}), flush=True)
        arrays = rows.stacked()
        wanted, goals = goal_images(env, arrays["catalog"].tolist())
    position = {index: slot for slot, index in enumerate(wanted)}
    arrays["goal_index"] = np.asarray([position[index] for index in arrays["catalog"]], dtype=np.int64)
    arrays["goal_images"] = goals
    for name, value in arrays.items():
        np.save(out / f"{name}.npy", value)
    counts = {name: int((arrays["kind"] == kind).sum()) for kind, name in enumerate(KINDS)}
    return {"split": split, "style": style, "seed": seed, "sampled_observations": sampled,
            "kept": len(arrays["kind"]), "counts": counts, "unique_goals": len(wanted)}


def run(args):
    saved = load_checkpoint(args.checkpoint, for_task_transfer=args.allow_task_transfer)
    metadata = saved["metadata"]
    features = checkpoint_features(metadata, torch.device("cuda:0"))
    args.out.mkdir(parents=True, exist_ok=True)
    splits = [mine_split(args, saved, features, split) for split in args.splits]
    payload = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
               "checkpoint_task": metadata["task"], "encoder": metadata["encoder"],
               "goal_source": "fixed catalog goal crop (no refresh)", "stride": args.stride,
               "normal_rate": args.normal_rate, "horizons": args.horizons, "rounds": args.rounds,
               "num_envs": args.num_envs, "appearance": args.appearance, "kinds": list(KINDS),
               "splits": splits}
    emit(payload, args.out / "mining.json")
    print(json.dumps(payload, indent=2), flush=True)
