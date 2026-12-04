"""Shared frozen-encoder feature extraction, ridge probing, and dense target helpers."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .city import STATE_NAMES
from .data import Split
from .models import PATCH

LAMBDAS = [10.0**k for k in range(-4, 4)]
TRAIN_PATCHES_PER_IMAGE = 64
SKY = 0  # class id of background/sky in layout.json
DEFAULT_HELDOUT_REGION = (0.0, 0.0, 245.0, 245.0)


class Ridge:
    """Standardised closed-form ridge; lambda chosen on the last `val_frac` of the fit rows."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, device: torch.device, val_frac: float = 0.2):
        x = x.to(device, torch.float32)
        y = y.to(device, torch.float32)
        self.mx = x.mean(0)
        self.sx = x.std(0).clamp_min(1e-6)
        self.my = y.mean(0)
        self.sy = y.std(0).clamp_min(1e-6)

        xs = (x - self.mx) / self.sx
        ys = (y - self.my) / self.sy
        n_val = max(1, int(len(xs) * val_frac))
        fit_x, val_x = xs[:-n_val], xs[-n_val:]
        fit_y, val_y = ys[:-n_val], ys[-n_val:]

        self.lam = self._select_lambda(fit_x, fit_y, val_x, val_y)
        self.w = self._solve(xs, ys, self.lam)

    @classmethod
    def _select_lambda(
        cls,
        fit_x: torch.Tensor,
        fit_y: torch.Tensor,
        val_x: torch.Tensor,
        val_y: torch.Tensor,
    ) -> float:
        best_lam = LAMBDAS[0]
        best_mse = float("inf")
        for lam in LAMBDAS:
            weights = cls._solve(fit_x, fit_y, lam)
            mse = ((val_x @ weights - val_y) ** 2).mean().item()
            if mse < best_mse:
                best_mse = mse
                best_lam = lam
        return best_lam

    @staticmethod
    def _solve(x: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
        xtx = (x.T @ x).double()
        xtx.diagonal().add_(lam * len(x))
        return torch.linalg.solve(xtx, (x.T @ y).double()).float()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.w.device, torch.float32)
        return ((x - self.mx) / self.sx) @ self.w * self.sy + self.my


def r2(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    y = y.to(pred.device)
    sst = ((y - y.mean(0)) ** 2).sum(0)
    return 1 - ((pred - y) ** 2).sum(0) / sst.clamp_min(1e-12)


def miou(pred: torch.Tensor, gt: torch.Tensor, n_classes: int) -> float:
    ious = []
    for class_id in range(n_classes):
        union = ((pred == class_id) | (gt == class_id)).sum().item()
        if (gt == class_id).any():
            ious.append(((pred == class_id) & (gt == class_id)).sum().item() / union)
    return float(np.mean(ious))


def in_region(state: np.ndarray, region: Sequence[float] | None) -> np.ndarray:
    if region is None:
        return np.zeros(len(state), dtype=bool)
    x0, z0, x1, z1 = region
    x = state[:, STATE_NAMES.index("pos_x")]
    z = state[:, STATE_NAMES.index("pos_z")]
    return (x >= x0) & (x <= x1) & (z >= z0) & (z <= z1)


def dense_targets(
    split: Split,
    indices: np.ndarray,
    n_classes: int,
    chunk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-patch class fractions [n,P,C] and mean log-depth [n,P], patch order row-major.

    Chunked: a full-resolution one-hot of every image at once does not fit in RAM at 640x480.
    """
    fracs: list[torch.Tensor] = []
    logds: list[torch.Tensor] = []
    for start in range(0, len(indices), chunk):
        idx = indices[start : start + chunk]
        sem = torch.from_numpy(np.stack([split.semantic[i] for i in idx])).long()
        depth = torch.from_numpy(np.stack([split.depth[i] for i in idx]).astype(np.float32))
        one_hot = F.one_hot(sem, n_classes).permute(0, 3, 1, 2).float()
        fracs.append(F.avg_pool2d(one_hot, PATCH).flatten(2).transpose(1, 2))
        logds.append(F.avg_pool2d(depth.clamp_min(0.1).log()[:, None], PATCH).flatten(1))
    return torch.cat(fracs), torch.cat(logds)


def gather_patches(tensor: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Gather per-image patch positions [N, K] from [N, P] or [N, P, D] patch tensors."""
    index = positions.to(device=tensor.device, dtype=torch.long)
    if tensor.ndim == 2:
        return torch.gather(tensor, 1, index)
    if tensor.ndim == 3:
        return torch.gather(tensor, 1, index[..., None].expand(-1, -1, tensor.shape[-1]))
    raise ValueError(f"expected 2D or 3D patch tensor, got shape {tuple(tensor.shape)}")


def sample_patch_positions(
    n_images: int,
    n_patches: int,
    per_image: int = TRAIN_PATCHES_PER_IMAGE,
    *,
    seed: int = 0,
    sort: bool = True,
) -> np.ndarray:
    """Sample `min(per_image, n_patches)` patch indices per image without replacement."""
    rng = np.random.default_rng(seed)
    count = min(per_image, n_patches)
    rows = []
    for _ in range(n_images):
        chosen = rng.choice(n_patches, count, replace=False)
        rows.append(np.sort(chosen) if sort else chosen)
    return np.stack(rows)


class FeatureExtractor:
    """Batched frozen-encoder runner for global and patch feature extraction."""

    def __init__(self, encoder, device: torch.device | str, batch_size: int = 32):
        self.encoder = encoder
        self.device = torch.device(device)
        self.batch_size = batch_size

    def _forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = batch.to(self.device).float().div_(255)
        # Precision wrappers (fp16:, int8:) run their own numerics; CUDA encoders use bf16 autocast.
        if self.device.type == "cuda" and getattr(self.encoder, "autocast", True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cls, tok = self.encoder(x)
        else:
            cls, tok = self.encoder(x)
        return cls.float(), tok.float()

    @torch.no_grad()
    def extract(
        self,
        images,
        indices: np.ndarray,
        patch_keep: dict[int, np.ndarray | None],
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Extract global features [N, D_cls + D_patch] and selected half-precision patches.

        images: uint8 array-like [N,H,W,3] or Dataset of [1,3,H,W].
        patch_keep: index -> patch positions to keep (None = all); absent indices keep no patches.
        """
        globals_: list[torch.Tensor] = []
        patches: dict[int, torch.Tensor] = {}
        for start in range(0, len(indices), self.batch_size):
            idx = indices[start : start + self.batch_size]
            if isinstance(images, np.ndarray):
                batch = torch.from_numpy(np.stack([images[i] for i in idx])).permute(0, 3, 1, 2)
            else:
                batch = torch.cat([images[i] for i in idx])
            cls, tok = self._forward(batch)
            globals_.append(torch.cat([cls, tok.mean(1)], 1).cpu())
            for row, i in enumerate(idx):
                key = int(i)
                if key in patch_keep:
                    keep = patch_keep[key]
                    selected = tok[row] if keep is None else tok[row, keep]
                    patches[key] = selected.half().cpu()
        return torch.cat(globals_), patches

    @torch.no_grad()
    def encode_images(self, images: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode uint8 images [N,H,W,3] -> (cls [N,D_cls], patches [N,h,w,D_patch]) in float32 on CPU."""
        height = images.shape[1] // PATCH
        width = images.shape[2] // PATCH
        cls_batches: list[torch.Tensor] = []
        patch_batches: list[torch.Tensor] = []
        for start in range(0, len(images), self.batch_size):
            chunk = np.array(images[start : start + self.batch_size], copy=True)
            batch = torch.from_numpy(chunk).permute(0, 3, 1, 2)
            cls, tok = self._forward(batch)
            cls_batches.append(cls.cpu())
            patch_batches.append(tok.cpu().unflatten(1, (height, width)))
        return torch.cat(cls_batches), torch.cat(patch_batches)


@dataclass
class DenseProbeSet:
    """Linear per-patch depth (log metres) and segmentation probes."""

    depth: Ridge
    semantic: Ridge
    n_classes: int

    @torch.no_grad()
    def predict(self, patches: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """patches [N,h,w,D] -> (depth metres [N,h,w], class ids [N,h,w])."""
        n, height, width, dim = patches.shape
        flat = patches.reshape(-1, dim)
        depth = self.depth(flat).exp().reshape(n, height, width).cpu().numpy()
        seg = self.semantic(flat).argmax(-1).reshape(n, height, width).cpu().numpy()
        return depth, seg


def fit_dense_probes_from_patches(
    patch_features: torch.Tensor,
    class_fracs: torch.Tensor,
    log_depths: torch.Tensor,
    device: torch.device,
) -> DenseProbeSet:
    """Fit depth (non-sky patches only) and semantic Ridge probes from flat patch arrays."""
    solid = class_fracs[:, SKY] < 0.5
    if int(solid.sum().item()) < 2:
        raise ValueError("too few geometry patches for depth probe")
    depth_targets = log_depths.reshape(-1, 1)
    depth_probe = Ridge(patch_features[solid], depth_targets[solid], device)
    semantic_probe = Ridge(patch_features, class_fracs, device)
    return DenseProbeSet(depth=depth_probe, semantic=semantic_probe, n_classes=class_fracs.shape[-1])


def _encode_patch_grid(extractor, images: np.ndarray) -> torch.Tensor:
    if isinstance(extractor, FeatureExtractor):
        _, patches = extractor.encode_images(images)
        return patches
    return extractor(images).patches


def fit_dense_probes(
    extractor,
    split: Split,
    fit_indices: np.ndarray,
    *,
    view: str = "canonical",
    per_image: int = TRAIN_PATCHES_PER_IMAGE,
    chunk: int = 64,
    device: torch.device | None = None,
    sort_positions: bool = False,
) -> DenseProbeSet:
    """Sample `per_image` patches per pose on `view` and fit depth + semantic Ridge probes."""
    fit_indices = np.asarray(fit_indices)
    n_classes = len(split.meta["classes"])
    target_device = torch.device(device if device is not None else extractor.device)
    class_fracs, log_depths = dense_targets(split, fit_indices, n_classes)
    positions = torch.from_numpy(
        sample_patch_positions(
            len(fit_indices),
            class_fracs.shape[1],
            per_image,
            seed=0,
            sort=sort_positions,
        )
    )

    patch_rows: list[torch.Tensor] = []
    for start in range(0, len(fit_indices), chunk):
        batch_idx = fit_indices[start : start + chunk]
        batch_rgb = np.stack([split.rgb[view][i] for i in batch_idx])
        patches = _encode_patch_grid(extractor, batch_rgb).flatten(1, 2)
        selected = gather_patches(patches, positions[start : start + chunk])
        patch_rows.append(selected.reshape(-1, patches.shape[-1]))

    features = torch.cat(patch_rows)
    selected_fracs = gather_patches(class_fracs, positions).reshape(-1, n_classes)
    selected_log_depths = gather_patches(log_depths, positions).reshape(-1, 1)
    return fit_dense_probes_from_patches(features, selected_fracs, selected_log_depths, target_device)
