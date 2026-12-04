"""Frozen visual backbones: online GPU inference, CLS + patch-token outputs only."""
from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F

from visenc.models import PATCH, load_encoder

from .curriculum import APPEARANCE_LANE
from .model import BOX_LANES, GOAL_POOL, VISIBLE_LANE, goal_tokens

ARMS = {"pretrained": "lingbot:small", "baseline": "run:runs/baseline", "mean": "run:runs/mean",
        "state": "state", "hint": "hint"}
# Recorded in checkpoints; each string fixes the encoder numerics the policy was trained on.
PREPROCESSING = {
    "bf16": "native-NCHW-float01/ImageNet/bf16/CLS+patch-grid16/token-LayerNorm/v3",
    "fp16": "native-NCHW-float01/ImageNet/fp16-tensorrt/CLS+patch-grid16/token-LayerNorm/v3",
}
PRECISIONS = tuple(PREPROCESSING)
# Goal representation the policy compares against the frame: "global" = concat(CLS, mean patch)
# [2D]; "patch" = CLS + the goal crop's patch grid pooled to GOAL_POOL, flattened [(1+K)*D].
GOALS = ("global", "patch", "waypoint")
GLOBAL_GOAL_PARTS = 2                              # CLS and mean patch, each D wide
PATCH_GOAL_TOKENS = 1 + GOAL_POOL[0] * GOAL_POOL[1]  # CLS plus the pooled goal patch grid
GOAL_MARGIN = 0.15                                 # growth per side of a goal box (square_goal_box)
GOAL_BOX_SCALE = 1 + 2 * GOAL_MARGIN               # box span / target span
MIN_CROP_SIDE, MAX_CROP_SIDE = 0.05, 1.0           # goal crop side in normalized frame units
# RefreshedGoals only refreshes while the target is recognizable: a visible target whose box spans
# at least MIN_REFRESH_SPAN, and whose goal box (GOAL_BOX_SCALE times the span) still fits MAX_REFRESH_SPAN.
VISIBLE_THRESHOLD = 0.5
MIN_REFRESH_SPAN, MAX_REFRESH_SPAN = 0.08, 0.8


def precision_of(preprocessing):
    """Encoder precision recorded by a checkpoint's ``preprocessing`` string."""
    for precision, text in PREPROCESSING.items():
        if text == preprocessing:
            return precision
    raise ValueError(f"unknown encoder preprocessing {preprocessing!r}")


def crop_goals(images, crops):
    """Bilinear crop-and-resize: images float32 [m,3,H,W], crops [m,4] normalized [x0,y0,x1,y1]
    (top-left origin) -> [m,3,H,W]. The same operation turns any box in a frame (catalog goal
    reference, operator tap, language-model detection) into the policy's goal image."""
    x0, y0, x1, y1 = crops.unbind(-1)
    zeros = torch.zeros_like(x0)
    theta = torch.stack((torch.stack((x1 - x0, zeros, x0 + x1 - 1), -1),
                         torch.stack((zeros, y1 - y0, y0 + y1 - 1), -1)), 1)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=False)


def square_goal_box(boxes, margin=GOAL_MARGIN):
    """Arbitrary normalized boxes [m,4] -> goal crops shaped like catalog goals: grown by ``margin``
    per side, squared in normalized units (4:3 in pixels, so the resize keeps the aspect), and
    shifted inside the frame. Operator drags and detector boxes go through this before cropping."""
    x0, y0, x1, y1 = boxes.unbind(-1)
    side = ((x1 - x0).maximum(y1 - y0) * (1 + 2 * margin)).clamp(MIN_CROP_SIDE, MAX_CROP_SIDE)
    left = ((x0 + x1 - side) / 2).clamp(min=0.0).minimum(1 - side)
    top = ((y0 + y1 - side) / 2).clamp(min=0.0).minimum(1 - side)
    return torch.stack((left, top, left + side, top + side), -1)


def _parameter_fingerprint(encoder):
    """SHA-256 over the loaded parameters (name, shape, dtype, bytes), taken before the one-time upload."""
    digest = hashlib.sha256()
    for name, tensor in sorted(encoder.state_dict().items()):
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _patch_grid(images):
    """Patch-grid (height, width) of images [m,3,H,W] on the common PATCH-pixel grid."""
    return images.shape[2] // PATCH, images.shape[3] // PATCH


class FrozenFeatures:
    """Visual arms own a frozen encoder; ``state`` and ``hint`` arms own none.

    ``precision`` selects the inference path: ``bf16`` is the torch.compile'd encoder under bf16
    autocast (the numerics of every pre-TensorRT checkpoint); ``fp16`` is a TensorRT FP16 engine.
    ``goal`` selects the goal representation (GOALS).
    """

    def __init__(self, spec, device, precision, goal="global"):
        if goal not in GOALS:
            raise ValueError(f"unknown goal representation {goal!r}")
        self.spec = ARMS.get(spec, spec)
        self.device = device
        self.precision = precision
        self.preprocessing = PREPROCESSING[precision]
        self.goal = goal
        self.encoder = None
        self.dim = 0
        if self.spec in ("state", "hint"):
            self.fingerprint = f"city-drone-{self.spec}-only-v1"
            return
        if self.spec != "lingbot:small" and not self.spec.startswith("run:"):
            raise ValueError("visual arms must use lingbot:small or an actual distilled run:<dir>")
        encoder = load_encoder(self.spec).eval().requires_grad_(False)
        self.fingerprint = _parameter_fingerprint(encoder)
        self.dim = encoder.dim
        if precision == "bf16":
            self.encoder = torch.compile(encoder.to(device=device, dtype=torch.bfloat16))
        else:
            from .tensorrt_encoder import TensorRTEncoder
            self.encoder = TensorRTEncoder(encoder, self.fingerprint, device)

    @property
    def visual(self):
        return self.encoder is not None

    @property
    def image_goal(self):
        return self.visual and self.goal != "waypoint"

    @torch.no_grad()
    def encode(self, images):
        """images: float32 [m,3,H,W] in [0,1]. Returns layer-normalized (cls f32 [m,D], patches bf16 [m,P,D])."""
        if self.encoder is None:
            raise ValueError(f"{self.spec} arm has no visual encoder")
        if self.precision == "bf16":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cls, patches = self.encoder(images)
        else:
            cls, patches = self.encoder(images)
        height, width = _patch_grid(images)
        if patches.shape[1] != height * width:
            raise ValueError("encoder patch layout is not the common 16px grid")
        cls = F.layer_norm(cls.float(), (cls.shape[-1],))
        patches = F.layer_norm(patches.float(), (patches.shape[-1],)).to(torch.bfloat16)
        return cls, patches

    @torch.no_grad()
    def observe(self, env):
        """Encode the current env.obs; the only visual pass per control step."""
        return self.encode(env.obs)

    @property
    def goal_dim(self):
        if not self.image_goal:
            return 0
        goal_parts = GLOBAL_GOAL_PARTS if self.goal == "global" else PATCH_GOAL_TOKENS
        return goal_parts * self.dim

    @torch.no_grad()
    def goal_embedding(self, images):
        """Goal embedding [m, goal_dim] of goal images [m,3,H,W] (see GOALS)."""
        if not self.image_goal:
            raise ValueError("this arm does not use goal images")
        cls, patches = self.encode(images)
        if self.goal == "global":
            return torch.cat((cls, patches.float().mean(1)), dim=-1)
        height, width = _patch_grid(images)
        return goal_tokens(cls, patches, height, width).flatten(1)

    @torch.no_grad()
    def catalog_goals(self, env, appearance):
        """bf16 [catalog_size, goal_dim] goal embedding per catalog entry, built once per env, encoder and
        appearance strength.

        Startup work outside collection: the env renders each entry's goal reference view (with that
        entry's randomized appearance at ``appearance`` strength), which is cropped to its goal box
        and encoded. Episodes look up their row by ``env.catalog_index``.
        """
        if not self.image_goal:
            raise ValueError("this arm does not use catalog goal images")
        if hasattr(env, "joined"):   # CityPool: per-city tables, catalog indices already offset
            return env.joined(lambda city: self.catalog_goals(city, appearance))
        cache = env.__dict__.setdefault("goal_tables", {})
        key = (self.fingerprint, self.goal, float(appearance))
        if key not in cache:
            cache[key] = self._render_catalog(env, appearance)
        return cache[key]

    def _render_catalog(self, env, appearance):
        """Renders and encodes every catalog entry's reference view at ``appearance``, then restores the
        env's curriculum lanes."""
        restore = env.curriculum.clone()
        env.curriculum[APPEARANCE_LANE] = appearance
        table = torch.empty((env.catalog_size, self.goal_dim), device=env.device, dtype=torch.bfloat16)
        for first in range(0, env.catalog_size, env.n):
            count = min(env.n, env.catalog_size - first)
            env.render_goals(first)
            goals = crop_goals(env.goal_views[:count], env.goal_crops[:count])
            table[first:first + count] = self.goal_embedding(goals).to(torch.bfloat16)
        env.curriculum.copy_(restore)
        return table


def checkpoint_features(metadata, device):
    """The frozen features a checkpoint was trained with (checkpoints before ``goal`` used "global")."""
    return FrozenFeatures(metadata["encoder"], device, precision_of(metadata["preprocessing"]),
                          metadata.get("goal", "global"))


def _goal_boxes(privileged):
    """Privileged target box (NDC, y up) [n, 4] -> normalized top-left-origin boxes [n, 4]."""
    x0, y0, x1, y1 = privileged[:, BOX_LANES].unbind(-1)
    return torch.stack(((x0 + 1) / 2, (1 - y1) / 2, (x1 + 1) / 2, (1 - y0) / 2), -1)


class RefreshedGoals:
    """Simulator-supervised goal refresh, not an action controller.

    Keep the last crop when the target is hidden or too small/large to recognize.
    Reset rows immediately on autoreset, including two consecutive episodes of the same object.
    ``step`` is called once per observation; the fixed batch schedule never reads GPU state.
    Deployment must supply boxes from perception, not these privileged simulator bounds.

    With ``category`` (category.CategoryReferences), a ``category_fraction`` of new episodes start
    from another same-type object's goal row; ``instance`` marks the episodes whose goal shows the
    actual target (from the start, or since a refresh).
    """

    def __init__(self, env, features, table, interval, category=None, category_fraction=0.0):
        self.env, self.features, self.table, self.interval = env, features, table, interval
        self.category, self.category_fraction = category, category_fraction
        self.goal = table[env.catalog_index.long()].clone()
        self.instance = torch.ones(env.n, dtype=torch.bool, device=env.device)
        self.ticks = 0
        self.updates = torch.zeros(env.n, device=env.device, dtype=torch.long)

    @torch.no_grad()
    def step(self, starts):
        index = self.env.catalog_index.long()
        fresh = starts > 0.5
        if self.category is not None:
            index = self._category_index(index, fresh)
        self.goal.copy_(torch.where(fresh[:, None], self.table[index], self.goal))
        if self.interval and self.ticks and self.ticks % self.interval == 0:
            self._refresh(fresh)
        self.ticks += 1
        return self.goal.float()

    def _category_index(self, index, fresh):
        """Goal row per environment: the instance row, or a same-type object's row for a
        ``category_fraction`` of new episodes."""
        by_type = torch.rand(self.env.n, device=self.env.device) < self.category_fraction
        alternate = self.category.alternate(index)
        # A type with a single object has no other reference: the goal is the instance.
        self.instance.copy_(torch.where(fresh, ~by_type | (alternate == index), self.instance))
        return torch.where(self.instance, index, alternate)

    def _refresh(self, fresh):
        """Re-crops the goal from the live frame wherever the target is recognizable."""
        privileged = self.env.privileged
        boxes = _goal_boxes(privileged)
        span = (boxes[:, 2] - boxes[:, 0]).maximum(boxes[:, 3] - boxes[:, 1])
        recognizable = ((privileged[:, VISIBLE_LANE] > VISIBLE_THRESHOLD) & (span >= MIN_REFRESH_SPAN)
                        & (span * GOAL_BOX_SCALE <= MAX_REFRESH_SPAN))
        refresh = recognizable & ~fresh
        crops = crop_goals(self.env.obs, square_goal_box(boxes))
        refreshed = self.features.goal_embedding(crops).to(self.goal.dtype)
        self.goal.copy_(torch.where(refresh[:, None], refreshed, self.goal))
        self.instance.logical_or_(refresh)
        self.updates.add_(refresh)
