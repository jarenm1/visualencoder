"""Encoders with a common interface: uint8/float images in, (cls [B,D], patches [B,P,D]) out."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH = 16


class Encoder(nn.Module):
    dim: int
    autocast: bool = True

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class Backbone(Encoder):
    """Trainable ViT backbone with built-in ImageNet normalisation and checkpoint saving."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def _normalize(self, images: torch.Tensor) -> torch.Tensor:
        return (images - self.mean) / self.std

    def save(self, path: Path) -> None:
        raise NotImplementedError


class Upsampled(Encoder):
    """Test-time resolution probe: the inner encoder sees the image upsampled ``factor``x (bilinear)
    and its patch tokens are average-pooled back to the original 16 px grid, so every probe keeps
    its grid while each token summarises 1/factor^2 of the original patch's pixels at full detail."""

    def __init__(self, inner: Encoder, factor: int = 2):
        super().__init__()
        self.inner = inner
        self.factor = factor
        self.dim = inner.dim
        self.autocast = inner.autocast

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = images.shape[-2:]
        if height % PATCH != 0 or width % PATCH != 0:
            raise ValueError(f"expected image H and W divisible by {PATCH}, got {height}x{width}")
        grid_h = height // PATCH
        grid_w = width // PATCH
        upsampled = F.interpolate(images, scale_factor=self.factor, mode="bilinear", align_corners=False)
        cls, patches = self.inner(upsampled)
        patch_grid = patches.transpose(1, 2).reshape(len(patches), -1, grid_h * self.factor, grid_w * self.factor)
        pooled_patches = F.avg_pool2d(patch_grid, self.factor).flatten(2).transpose(1, 2)
        return cls, pooled_patches


class HFViT(Backbone):
    """DINOv3-style HF ViT. Token layout: [CLS, registers..., patches] after the final norm."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        config = model.config
        if config.patch_size != PATCH:
            raise ValueError(f"expected patch size {PATCH}, got {config.patch_size}")
        self.num_registers = getattr(config, "num_register_tokens", 0)
        self.dim = config.hidden_size

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """images: float [B,3,H,W] in [0,1], H and W multiples of 16."""
        tokens = self.model(pixel_values=self._normalize(images)).last_hidden_state
        return tokens[:, 0], tokens[:, 1 + self.num_registers :]

    def save(self, path: Path) -> None:
        self.model.save_pretrained(path)


class Pixels(Encoder):
    """Floor baseline: cls = image average-pooled to the patch grid; patches = raw 16x16 RGB patches."""

    dim = 3 * PATCH * PATCH

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = F.avg_pool2d(images, PATCH).flatten(1)
        patches = F.unfold(images, PATCH, stride=PATCH).transpose(1, 2)
        return pooled, patches


class LingBotViT(Backbone):
    """LingBot-Vision ViT (DINOv3-style: registers, RoPE). Same token outputs as HFViT."""

    def __init__(self, model: nn.Module, variant: str):
        super().__init__()
        self.model = model
        self.variant = variant
        self.dim = model.embed_dim

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model.forward_features(self._normalize(images))
        return out["x_norm_clstoken"], out["x_norm_patchtokens"]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "model.pt")
        (path / "lingbot.json").write_text(json.dumps({"variant": self.variant}))


def load_hf(name_or_path: str | Path, pretrained: bool) -> HFViT:
    if pretrained:
        return HFViT(AutoModel.from_pretrained(name_or_path))
    return HFViT(AutoModel.from_config(AutoConfig.from_pretrained(name_or_path)))


def _resolve_lingbot_checkpoint(variant_or_dir: str | Path, pretrained: bool) -> tuple[str, str | Path | None]:
    from lingbot_vision.loader import PRETRAINED_VARIANTS, resolve_pretrained_files

    local = Path(variant_or_dir) / "lingbot.json"
    if local.exists():
        variant = json.loads(local.read_text())["variant"]
        return variant, Path(variant_or_dir) / "model.pt"

    variant = str(variant_or_dir)
    if variant not in PRETRAINED_VARIANTS:
        raise ValueError(f"unknown LingBot-Vision variant {variant!r}; use {sorted(PRETRAINED_VARIANTS)}")
    checkpoint = resolve_pretrained_files(variant=variant)[1] if pretrained else None
    return variant, checkpoint


def load_lingbot(variant_or_dir: str | Path, pretrained: bool) -> LingBotViT:
    """variant_or_dir: small|base|large|giant, or a directory written by LingBotViT.save."""
    from lingbot_vision import load_backbone, load_backbone_state, load_config
    from lingbot_vision.build import build_backbone_from_cfg
    from lingbot_vision.loader import PRETRAINED_VARIANTS

    variant, checkpoint = _resolve_lingbot_checkpoint(variant_or_dir, pretrained)
    cfg = load_config(PRETRAINED_VARIANTS[variant]["config_file"])
    if checkpoint is None:
        model, _ = build_backbone_from_cfg(cfg)
    else:
        model, _ = load_backbone(cfg, load_backbone_state(checkpoint), device="cpu", dtype=torch.float32, verbose=False)
    return LingBotViT(model.float().requires_grad_(True), variant)  # load_backbone returns it frozen


def _parse_spec(spec: str) -> tuple[str, str]:
    kind, sep, arg = spec.partition(":")
    if kind == "pixels":
        if sep or arg:
            raise ValueError(f"'pixels' encoder spec does not take an argument, got {spec!r}")
        return kind, ""
    if not arg.strip():
        raise ValueError(f"encoder spec {spec!r} requires a non-empty argument after ':'")
    return kind, arg


def _load_backbone(kind: str, arg: str, *, pretrained: bool) -> Backbone:
    if kind == "hf":
        return load_hf(arg, pretrained=pretrained)
    if kind == "lingbot":
        return load_lingbot(arg, pretrained=pretrained)
    raise ValueError(f"unknown backbone kind {kind!r}")


def _load_run(run_dir: Path) -> Backbone:
    student_dir = run_dir / "student"
    if (student_dir / "lingbot.json").exists():
        return load_lingbot(student_dir, pretrained=True)
    return load_hf(student_dir, pretrained=True)


def load_encoder(spec: str) -> Encoder:
    """Specs:
    pixels                   raw-pixel floor
    hf:<id|path>             pretrained HF backbone (e.g. hf:facebook/dinov3-vits16-pretrain-lvd1689m)
    random:<id|path>         same HF architecture, random init
    lingbot:<variant>        pretrained LingBot-Vision (small|base|large|giant)
    lingbot-random:<variant> same LingBot architecture, random init
    run:<dir>                distilled student saved by `visenc distill`
    fp16:<spec>              any spec above run purely in float16 (FP16 TensorRT stand-in)
    up2:<spec>               any spec above on 2x upsampled input, tokens pooled back to the 16 px grid
    int8:<deploy dir>        simulated-INT8 model written by `visenc deploy`
    """
    kind, arg = _parse_spec(spec)
    if kind == "pixels":
        return Pixels()
    if kind in {"hf", "lingbot"}:
        return _load_backbone(kind, arg, pretrained=True)
    if kind in {"random", "lingbot-random"}:
        backbone_kind = "hf" if kind == "random" else "lingbot"
        with torch.random.fork_rng():
            torch.manual_seed(0)
            return _load_backbone(backbone_kind, arg, pretrained=False)
    if kind == "run":
        return _load_run(Path(arg))
    if kind == "up2":
        return Upsampled(load_encoder(arg), 2)
    if kind == "fp16":
        from .deploy import FP16

        return FP16(load_encoder(arg))
    if kind == "int8":
        from .deploy import load_int8

        return load_int8(Path(arg))
    raise ValueError(f"unknown encoder spec {spec!r}")


def load_student(spec: str, init: str) -> Backbone:
    """Trainable backbone from an hf:<id> or lingbot:<variant> spec; init is pretrained|random."""
    if init not in {"pretrained", "random"}:
        raise ValueError(f"student init must be 'pretrained' or 'random', got {init!r}")
    kind, arg = _parse_spec(spec)
    if kind not in {"hf", "lingbot"}:
        raise ValueError(f"student spec must be hf:<id> or lingbot:<variant>, got {spec!r}")
    return _load_backbone(kind, arg, pretrained=init == "pretrained")


def save_backbone(backbone: Backbone, path: Path) -> None:
    backbone.save(path)


class Student(nn.Module):
    """Student backbone plus linear heads projecting into the teacher's feature space."""

    def __init__(self, backbone: Backbone, teacher_dim: int):
        super().__init__()
        self.backbone = backbone
        self.cls_head = nn.Linear(backbone.dim, teacher_dim)
        self.patch_head = nn.Linear(backbone.dim, teacher_dim)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls, patches = self.backbone(images)
        return self.cls_head(cls), self.patch_head(patches)
