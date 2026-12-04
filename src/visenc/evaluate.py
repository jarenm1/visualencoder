"""Frozen-encoder evaluation against simulator ground truth.

All probes are linear (closed-form ridge, regularisation picked on a validation slice) so
scores measure what the frozen features expose, not what a probe can learn. Probes are fit
on one appearance view (default "canonical") and tested on every view of held-out poses:
the gap between the fit view and the random views is the appearance-shift penalty, our
in-simulator proxy for sim-to-real.

Metrics per encoder:
  state      R^2 of pose/clearance from the global feature (CLS ++ mean patch), per group
  depth      per-patch log-depth regression: AbsRel and RMSE(log)
  semantic   per-patch class prediction: mIoU over classes present
  pairs      same pose, different appearance (no fitting): retrieval@1 among test poses
             and mean centred cosine of global and patch features
  region     optional spatially held-out region: state/depth/semantic on poses there
  real       optional unlabelled real images: linear sim-vs-real domain accuracy
             (lower = less separable; read together with probe scores to rule out collapse)
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .city import OBSERVABLE_STATE, STATE_GROUPS, STATE_NAMES
from .data import ImageFolder, Split
from .models import PATCH, load_encoder
from .probes import (
    LAMBDAS,
    SKY,
    TRAIN_PATCHES_PER_IMAGE,
    DenseProbeSet,
    FeatureExtractor,
    Ridge,
    dense_targets,
    fit_dense_probes_from_patches,
    gather_patches,
    in_region,
    miou,
    r2,
    sample_patch_positions,
)

# Backwards-compatible alias for callers that imported Features from visenc.evaluate.
Features = FeatureExtractor

__all__ = [
    "LAMBDAS",
    "TRAIN_PATCHES_PER_IMAGE",
    "SKY",
    "Ridge",
    "r2",
    "miou",
    "in_region",
    "dense_targets",
    "Features",
    "evaluate_encoder",
    "sample_name",
    "view_group",
    "pose_r2",
    "summary_table",
    "rescore",
    "run",
    "add_args",
]


def _split_pose_indices(
    state: np.ndarray,
    fit_frac: float,
    heldout_region: list[float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    region_mask = in_region(state, heldout_region)
    n_poses = len(state)
    n_fit = int(n_poses * fit_frac)
    order = np.arange(n_poses)
    fit_indices = order[(order < n_fit) & ~region_mask]
    test_indices = order[(order >= n_fit) & ~region_mask]
    region_indices = order[region_mask]
    return fit_indices, test_indices, region_indices


def _fit_probes(
    extractor: FeatureExtractor,
    split: Split,
    state: np.ndarray,
    fit_indices: np.ndarray,
    fit_view: str,
    device: torch.device,
) -> tuple[Ridge, DenseProbeSet, torch.Tensor]:
    n_classes = len(split.meta["classes"])
    height, width = split.size
    n_patches = (height // PATCH) * (width // PATCH)
    sampled_positions = sample_patch_positions(
        len(fit_indices),
        n_patches,
        TRAIN_PATCHES_PER_IMAGE,
        seed=0,
        sort=True,
    )
    patch_keep = {int(idx): row for idx, row in zip(fit_indices, sampled_positions)}

    global_fit, patch_fit = extractor.extract(split.rgb[fit_view], fit_indices, patch_keep)
    state_targets = torch.from_numpy(state[fit_indices])
    state_probe = Ridge(global_fit, state_targets, device)

    class_fracs, log_depths = dense_targets(split, fit_indices, n_classes)
    patch_rows = torch.cat([patch_fit[int(idx)] for idx in fit_indices])
    positions = torch.from_numpy(sampled_positions)
    selected_fracs = gather_patches(class_fracs, positions).reshape(-1, n_classes)
    selected_log_depths = gather_patches(log_depths, positions).reshape(-1, 1)
    dense_probes = fit_dense_probes_from_patches(patch_rows, selected_fracs, selected_log_depths, device)
    return state_probe, dense_probes, global_fit


def _score_view(
    extractor: FeatureExtractor,
    split: Split,
    state: np.ndarray,
    state_probe: Ridge,
    dense_probes: DenseProbeSet,
    view: str,
    indices: np.ndarray,
    samples: dict[str, np.ndarray] | None,
    prefix: str = "",
) -> tuple[dict, tuple[torch.Tensor, torch.Tensor]]:
    n_classes = dense_probes.n_classes
    depth_probe = dense_probes.depth
    semantic_probe = dense_probes.semantic

    global_feats, patch_dict = extractor.extract(
        split.rgb[view],
        indices,
        {int(idx): None for idx in indices},
    )
    state_pred = state_probe(global_feats).cpu()
    state_scores = r2(state_pred, torch.from_numpy(state[indices]))

    class_fracs, log_depths = dense_targets(split, indices, n_classes)
    patch_tokens = torch.stack([patch_dict[int(idx)] for idx in indices])  # [n,P,D]
    pred_log_depths = torch.cat([depth_probe(tok) for tok in patch_tokens]).view(len(indices), -1).cpu()
    valid_depth = class_fracs[..., SKY] < 0.5
    pred_valid_logd = pred_log_depths[valid_depth]
    true_valid_logd = log_depths[valid_depth]

    pred_classes = torch.cat([semantic_probe(tok).argmax(-1) for tok in patch_tokens]).view(len(indices), -1).cpu()
    true_classes = class_fracs.argmax(-1)

    metrics = {
        "state_r2": state_scores.mean().item(),
        **{f"state_r2_{group}": state_scores[group_slice].mean().item() for group, group_slice in STATE_GROUPS.items()},
        "state_r2_per_dim": dict(zip(STATE_NAMES, state_scores.tolist())),
        "depth_absrel": ((pred_valid_logd.exp() - true_valid_logd.exp()).abs() / true_valid_logd.exp()).mean().item(),
        "depth_rmse_log": ((pred_valid_logd - true_valid_logd) ** 2).mean().sqrt().item(),
        "semantic_miou": miou(pred_classes, true_classes, n_classes),
    }

    if samples is not None:
        # Per-pose sufficient statistics, so paired bootstraps can recompute every metric.
        absrel = torch.where(
            valid_depth,
            (pred_log_depths.exp() - log_depths.exp()).abs() / log_depths.exp(),
            0.0,
        )
        class_ids = torch.arange(n_classes)
        pred_one_hot = pred_classes[..., None] == class_ids  # [n,P,C]
        true_one_hot = true_classes[..., None] == class_ids  # [n,P,C]
        samples.update({
            f"{prefix}{view}/state_pred": state_pred.numpy(),
            f"{prefix}{view}/state_true": state[indices],
            f"{prefix}{view}/depth_absrel_sum": absrel.sum(1).numpy(),
            f"{prefix}{view}/depth_count": valid_depth.sum(1).numpy(),
            f"{prefix}{view}/class_intersection": (pred_one_hot & true_one_hot).sum(1).numpy(),
            f"{prefix}{view}/class_union": (pred_one_hot | true_one_hot).sum(1).numpy(),
            f"{prefix}{view}/class_support": true_one_hot.sum(1).numpy(),
        })

    return metrics, (global_feats, patch_tokens)


def _score_pairs(
    views: list[str],
    fit_view: str,
    view_cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
    global_fit: torch.Tensor,
    samples: dict[str, np.ndarray] | None,
) -> dict:
    """Pair metrics: same pose, other appearance. Centre with the fit-view mean so the shared
    mean direction does not inflate cosine."""
    fit_global, fit_tokens = view_cache[fit_view]
    global_mean = global_fit.mean(0)
    patch_mean = fit_tokens.float().mean((0, 1))
    norm_fit_global = F.normalize(fit_global - global_mean, dim=1)

    pairs: dict[str, dict] = {}
    for view in views:
        if view == fit_view:
            continue
        view_global, view_tokens = view_cache[view]
        norm_view_global = F.normalize(view_global - global_mean, dim=1)
        similarity = norm_fit_global @ norm_view_global.T
        hits = similarity.argmax(1) == torch.arange(len(similarity))
        patch_cos = F.cosine_similarity(
            fit_tokens.float() - patch_mean,
            view_tokens.float() - patch_mean,
            dim=-1,
        )
        pairs[view] = {
            "retrieval_at_1": hits.float().mean().item(),
            "global_cosine": similarity.diagonal().mean().item(),
            "patch_cosine": patch_cos.mean().item(),
        }
        if samples is not None:
            samples[f"pairs/{view}/retrieval_hit"] = hits.cpu().numpy()
            samples[f"pairs/{view}/patch_cosine"] = patch_cos.mean(1).cpu().numpy()
    return pairs


def _score_real_domain(
    extractor: FeatureExtractor,
    real_dir: str | Path,
    image_size: tuple[int, int],
    sim_global: torch.Tensor,
    device: torch.device,
) -> float:
    real_images = ImageFolder(Path(real_dir), image_size)
    count = min(len(real_images), len(sim_global))
    real_global, _ = extractor.extract(real_images, np.arange(count), {})
    features = torch.cat([sim_global[:count], real_global])
    labels = torch.cat([torch.zeros(count), torch.ones(count)])[:, None]
    perm = torch.from_numpy(np.random.default_rng(1).permutation(2 * count))
    features, labels = features[perm], labels[perm]
    classifier = Ridge(features[:count], labels[:count], device)
    return ((classifier(features[count:]) > 0.5).float().cpu() == labels[count:]).float().mean().item()


def _save_samples(
    samples_dir: str | Path,
    spec: str,
    test_indices: np.ndarray,
    samples: dict[str, np.ndarray],
) -> None:
    out_dir = Path(samples_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples["test_index"] = test_indices
    np.savez(out_dir / f"{sample_name(spec)}.npz", **samples)


def evaluate_encoder(spec: str, split: Split, args, device: torch.device) -> dict:
    encoder = load_encoder(spec).to(device).eval()
    extractor = FeatureExtractor(encoder, device, args.batch_size)
    state = np.asarray(split.state)
    fit_indices, test_indices, region_indices = _split_pose_indices(
        state,
        args.fit_frac,
        args.heldout_region,
    )

    state_probe, dense_probes, global_fit = _fit_probes(
        extractor,
        split,
        state,
        fit_indices,
        args.fit_view,
        device,
    )

    samples: dict[str, np.ndarray] | None = {} if args.samples else None
    views_out: dict[str, dict] = {}
    view_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for view in split.views:
        views_out[view], view_cache[view] = _score_view(
            extractor,
            split,
            state,
            state_probe,
            dense_probes,
            view,
            test_indices,
            samples,
        )

    result: dict = {
        "spec": spec,
        "probe_lambda": {
            "state": state_probe.lam,
            "depth": dense_probes.depth.lam,
            "semantic": dense_probes.semantic.lam,
        },
        "fit_view": args.fit_view,
        "n": {"fit": len(fit_indices), "test": len(test_indices), "region": len(region_indices)},
        "views": views_out,
    }
    if len(region_indices):
        result["region"] = {
            view: _score_view(
                extractor,
                split,
                state,
                state_probe,
                dense_probes,
                view,
                region_indices,
                samples,
                prefix="region/",
            )[0]
            for view in split.views
        }

    result["pairs"] = _score_pairs(split.views, args.fit_view, view_cache, global_fit, samples)

    if args.real:
        result["real_domain_accuracy"] = _score_real_domain(
            extractor,
            args.real,
            split.size,
            view_cache[args.fit_view][0],
            device,
        )

    if samples is not None:
        _save_samples(args.samples, spec, test_indices, samples)

    return result


def sample_name(spec: str) -> str:
    """File-safe name of an encoder spec (run:runs/mean -> run_runs_mean)."""
    return "".join(c if c.isalnum() or c in "-." else "_" for c in spec)


def view_group(view: str) -> str:
    """Appearance shift group of a non-fit view: 'seen' (training distribution) or 'novel' (held out)."""
    return "novel" if view.startswith("novel") else "seen"


def pose_r2(view_result: dict) -> float:
    """Headline pose R²: mean over state dimensions except yaw (see city.OBSERVABLE_STATE). Computed from the
    stored per-dimension R², so older report.json files are re-scored the same way."""
    per_dim = view_result["state_r2_per_dim"]
    return float(np.mean([per_dim[n] for n in OBSERVABLE_STATE]))


def summary_table(results: list[dict], fit_view: str) -> str:
    others = sorted({v for r in results for v in r["views"] if v != fit_view})
    groups = [g for g in ("seen", "novel") if any(view_group(v) == g for v in others)]
    cols = ["encoder"]
    for metric in ("pose R² (no yaw)", "depth AbsRel", "seg mIoU"):
        cols += [f"{metric} {fit_view}", *(f"{metric} {g}" for g in groups)]
    cols += [f"{m} {g}" for m in ("retrieval@1", "patch cos") for g in groups]
    if any("real_domain_accuracy" in r for r in results):
        cols.append("real domain acc")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        def value(view: str, key: str) -> float:
            return pose_r2(r["views"][view]) if key == "pose_r2" else r["views"][view][key]

        def mean_views(key: str, group: str) -> float:
            vals = [value(v, key) for v in others if view_group(v) == group and v in r["views"]]
            return float(np.mean(vals)) if vals else math.nan

        def mean_pairs(key: str, group: str) -> float:
            vals = [r["pairs"][v][key] for v in others if view_group(v) == group and v in r["pairs"]]
            return float(np.mean(vals)) if vals else math.nan

        row: list = [r["spec"]]
        for key in ("pose_r2", "depth_absrel", "semantic_miou"):
            row += [value(fit_view, key), *(mean_views(key, g) for g in groups)]
        row += [mean_pairs(key, g) for key in ("retrieval_at_1", "patch_cosine") for g in groups]
        if "real domain acc" in cols:
            row.append(r.get("real_domain_accuracy", math.nan))
        lines.append("| " + " | ".join(c if isinstance(c, str) else f"{c:.3f}" for c in row) + " |")
    return "\n".join(lines)


def rescore(report_json: Path, fit_view: str = "canonical") -> str:
    """Regenerate report.md from a saved report.json with the current summary rules."""
    table = summary_table(json.loads(report_json.read_text()), fit_view)
    report_json.with_name("report.md").write_text(table + "\n")
    return table


def run(args) -> None:
    device = torch.device("cuda")
    split = Split(args.data)
    if args.fit_view not in split.views:
        raise ValueError(f"fit view {args.fit_view!r} not in {split.views}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in args.encoders:
        print(f"evaluating {spec}", flush=True)
        results.append(evaluate_encoder(spec, split, args, device))
        torch.cuda.empty_cache()
        (out / "report.json").write_text(json.dumps(results, indent=2))
    table = summary_table(results, args.fit_view)
    (out / "report.md").write_text(table + "\n")
    print(table)


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", required=True, help="evaluation split (canonical + random views)")
    p.add_argument("--encoders", nargs="+", required=True, help="specs: pixels | hf:<id> | random:<id> | run:<dir>")
    p.add_argument("--fit-view", default="canonical")
    p.add_argument("--fit-frac", type=float, default=0.8, help="leading fraction of poses used to fit probes")
    p.add_argument(
        "--heldout-region",
        type=float,
        nargs=4,
        metavar=("X0", "Z0", "X1", "Z1"),
        help="report this world rectangle separately and exclude it from probe fitting",
    )
    p.add_argument("--real", help="folder of unlabelled real images for the domain-separability metric")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out", required=True, help="report directory")
    p.add_argument("--samples", help="also save per-pose statistics per encoder here (encoder gate bootstraps)")
