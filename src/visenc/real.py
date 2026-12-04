"""Sim-to-real evaluation on UAVid (real oblique urban drone video frames, CC BY-NC-SA 4.0).

`visenc uavid --out data/uavid` downloads the labelled splits (200 train, 70 val frames, 3840 or 4096 x 2160), centre-crops
each to 4:3 (2880x2160), resizes the RGB to 320x240, and stores per-patch class fractions computed on the full-
resolution mask: the 4:3 crop is exactly 15x20 patches of 144 px, so no label resampling is needed.

UAVid classes map onto ours; human and clutter have no counterpart in the city and are ignored:
    building -> building, road -> road, tree -> vegetation, low vegetation -> ground,
    static car / moving car -> vehicle

`visenc real-eval` fits the per-patch segmentation probe two ways and scores both on UAVid val:
    sim -> real   probe fit on simulator renders (canonical view, as in `visenc eval`), applied unchanged
    real -> real  probe fit on UAVid train: an upper bound for what the frozen features hold about real images
The gap between the two is the part of the sim-to-real gap that the features do not close.

Evaluation saves complete per-frame probe scores and provenance. Recompute metrics without models with
`python -m visenc.real rescore --reports RUN/report.json --out RESCORED --bootstrap-resamples 1000`.
Intervals resample whole validation video sequences, paired across methods; standard UAVid has only
seven validation sequences, so these intervals exclude training uncertainty and have limited support.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

REPO = "dronefreak/UAVid-2020"
UAVID_NAMES = ["clutter", "building", "road", "static_car", "tree", "low_vegetation", "human", "moving_car"]
# Our classes: 0 sky, 1 ground, 2 road, 3 building, 4 vegetation, 5 vehicle, 6 prop; 7 = ignore.
VEHICLE_CLASS = 5
IGNORE = 7
UAVID_TO_OURS = np.array([IGNORE, 3, 2, VEHICLE_CLASS, 4, 1, IGNORE, VEHICLE_CLASS], dtype=np.uint8)
EVAL_CLASSES = [1, 2, 3, 4, VEHICLE_CLASS]  # classes present in both worlds
EVAL_NAMES = {1: "ground", 2: "road", 3: "building", 4: "vegetation", VEHICLE_CLASS: "vehicle"}
GRID = (15, 20)
CROP = (2160, 2880)
METRICS = ("miou", "vehicle_auroc", "vehicle_ap")
DIRECTIONS = ("sim_to_real", "real_to_real")


def prepare(out: Path) -> None:
    from huggingface_hub import snapshot_download
    from PIL import Image

    patterns = [f"{kind}/{split}/*" for kind in ("images", "masks") for split in ("train", "val")]
    root = Path(snapshot_download(REPO, repo_type="dataset", allow_patterns=patterns))
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {
        "source": REPO,
        "license": "CC BY-NC-SA 4.0",
        "classes_ours": "0 sky,1 ground,2 road,3 building,4 vegetation,5 vehicle,6 prop,7 ignore",
    }

    patch_px = CROP[0] // GRID[0]
    for split in ("train", "val"):
        paths = sorted((root / "images" / split).glob("*.png"))
        rgb = np.zeros((len(paths), 240, 320, 3), np.uint8)
        frac = np.zeros((len(paths), GRID[0] * GRID[1], IGNORE + 1), np.float32)

        for idx, path in enumerate(paths):
            image = Image.open(path).convert("RGB")
            mask = np.asarray(Image.open(root / "masks" / split / path.name))
            width = image.size[0]
            if image.size[1] != 2160 or width < CROP[1] or mask.shape != (2160, width):
                raise ValueError(f"unexpected size {image.size} / {mask.shape} for {path.name}")

            x0 = (width - CROP[1]) // 2
            rgb[idx] = np.asarray(image.crop((x0, 0, x0 + CROP[1], CROP[0])).resize((320, 240), Image.LANCZOS))
            cropped_mask = mask[:, x0 : x0 + CROP[1]]
            ours = UAVID_TO_OURS[np.minimum(cropped_mask, IGNORE)]  # 255 (unknown colour) -> ignore via clamp+map
            ours[cropped_mask == 255] = IGNORE
            blocks = ours.reshape(GRID[0], patch_px, GRID[1], patch_px).transpose(0, 2, 1, 3).reshape(-1, patch_px**2)
            frac[idx] = np.stack([(blocks == class_id).mean(1) for class_id in range(IGNORE + 1)], 1)
            print(f"{split} {idx + 1}/{len(paths)} {path.name}", flush=True)

        np.save(out / f"{split}_rgb.npy", rgb)
        np.save(out / f"{split}_frac.npy", frac)
        meta[split] = [p.name for p in paths]

    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def patch_targets(frac: np.ndarray, max_ignore: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch label over EVAL_CLASSES (argmax of mapped fractions) and a validity mask (mostly mapped)."""
    valid = frac[..., IGNORE] < max_ignore
    label = np.asarray(EVAL_CLASSES)[frac[..., EVAL_CLASSES].argmax(-1)]
    return label, valid


def sequence_ids(frames: list[str]) -> np.ndarray:
    """Recover video identity from the UAVid filenames saved by prepare()."""
    ids = []
    for frame in frames:
        match = re.fullmatch(r"(seq\d+)_\d+\.[A-Za-z0-9]+", Path(frame).name)
        if match is None:
            raise ValueError(f"cannot recover UAVid video sequence from {frame!r}")
        ids.append(match[1])
    return np.asarray(ids)


def validate_provenance(meta: dict, n_train: int, n_val: int) -> tuple[np.ndarray, np.ndarray]:
    """Check the actual frame ordering and sequence-disjoint split before fitting any probe."""
    for split, count in (("train", n_train), ("val", n_val)):
        frames = meta[split]
        if len(frames) != count or len(set(frames)) != count or count == 0:
            raise ValueError(f"{split} metadata must contain exactly {count} unique, nonempty frame names")

    train_seqs = sequence_ids(meta["train"])
    val_seqs = sequence_ids(meta["val"])
    overlap = sorted(set(train_seqs) & set(val_seqs))
    if overlap:
        raise ValueError(f"train/val video sequence leakage: {', '.join(overlap)}")
    return train_seqs, val_seqs


def sequence_resamples(ids: np.ndarray, resamples: int = 1000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return sequence multiplicities, never independently sampled frames or patches."""
    if resamples < 0:
        raise ValueError("bootstrap resamples must be nonnegative")
    unique = np.unique(ids)
    if not len(unique):
        raise ValueError("at least one validation sequence is required")

    draws = np.random.default_rng(seed).integers(len(unique), size=(resamples, len(unique)))
    weights = np.zeros((resamples, len(unique)), dtype=np.int64)
    np.add.at(weights, (np.arange(resamples)[:, None], draws), 1)
    return unique, weights


def _binary_metrics(pos: np.ndarray, neg: np.ndarray) -> dict:
    """Counts at ascending, distinct score thresholds; ties receive half credit in AUROC."""
    n_pos = float(pos.sum())
    n_neg = float(neg.sum())
    auroc = float(np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / (n_pos * n_neg)) if n_pos and n_neg else float("nan")
    # Non-interpolated AP: add each tied group together, then evaluate its precision.
    tp = np.cumsum(pos[::-1])
    fp = np.cumsum(neg[::-1])
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    ap = float(np.sum(pos[::-1] * precision) / n_pos) if n_pos else float("nan")
    return {
        "vehicle_auroc": auroc,
        "vehicle_ap": ap,
        "vehicle_positive_count": int(n_pos),
        "vehicle_negative_count": int(n_neg),
        "vehicle_prevalence": n_pos / (n_pos + n_neg) if n_pos + n_neg else float("nan"),
    }


def _blocks(
    pred: np.ndarray,
    label: np.ndarray,
    valid: np.ndarray,
    frac: np.ndarray,
    vehicle_score: np.ndarray,
    ids: np.ndarray,
) -> dict:
    """Sufficient statistics per sequence; threshold groups retain exact tied-score semantics."""
    _, inverse = np.unique(ids, return_inverse=True)
    n_seq = int(inverse.max()) + 1
    seq = np.broadcast_to(inverse.reshape((-1,) + (1,) * (pred.ndim - 1)), pred.shape)

    class_index = np.full(IGNORE + 1, -1, dtype=int)
    class_index[EVAL_CLASSES] = np.arange(len(EVAL_CLASSES))
    confusion = np.zeros((n_seq, len(EVAL_CLASSES), len(EVAL_CLASSES)), dtype=np.int64)
    np.add.at(confusion, (seq[valid], class_index[label[valid]], class_index[pred[valid]]), 1)

    pos = frac[..., VEHICLE_CLASS] >= 0.1
    neg = frac[..., VEHICLE_CLASS] == 0
    eligible = pos | neg
    if not np.isfinite(vehicle_score[eligible]).all():
        raise ValueError("car detection scores must be finite")

    _, group = np.unique(vehicle_score[eligible], return_inverse=True)
    n_groups = int(group.max()) + 1 if len(group) else 0
    positive = np.zeros((n_seq, n_groups), dtype=np.int64)
    negative = np.zeros_like(positive)
    np.add.at(positive, (seq[eligible], group), pos[eligible])
    np.add.at(negative, (seq[eligible], group), neg[eligible])
    return {"confusion": confusion, "positive": positive, "negative": negative}


def _block_scores(blocks: dict, weights: np.ndarray) -> dict:
    confusion = np.einsum("s,sij->ij", weights, blocks["confusion"])
    gt = confusion.sum(1)
    predicted = confusion.sum(0)
    intersection = confusion.diagonal()
    ious = {
        EVAL_NAMES[class_id]: float(intersection[i] / (gt[i] + predicted[i] - intersection[i]))
        for i, class_id in enumerate(EVAL_CLASSES)
        if gt[i]
    }
    binary = _binary_metrics(
        np.einsum("s,sg->g", weights, blocks["positive"]),
        np.einsum("s,sg->g", weights, blocks["negative"]),
    )
    return {
        "miou": float(np.mean(list(ious.values()))) if ious else float("nan"),
        "accuracy": float(intersection.sum() / confusion.sum()) if confusion.sum() else float("nan"),
        "iou": ious,
        **binary,
    }


def scores(
    pred: np.ndarray,
    label: np.ndarray,
    valid: np.ndarray,
    frac: np.ndarray,
    vehicle_score: np.ndarray,
) -> dict:
    blocks = _blocks(pred, label, valid, frac, vehicle_score, np.zeros(len(pred), dtype=int))
    return _block_scores(blocks, np.ones(1, dtype=int))


def _ci(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    lo, hi = np.quantile(finite, [0.025, 0.975]) if len(finite) else (None, None)
    return {
        "low": None if lo is None else float(lo),
        "high": None if hi is None else float(hi),
        "valid_resamples": int(len(finite)),
    }


def _summarize_cache(cache: dict, weights: np.ndarray) -> tuple[dict, dict]:
    row: dict = {"spec": str(cache["spec"].item())}
    samples: dict = {}
    unit_weights = np.ones(weights.shape[1], dtype=int)

    for direction in DIRECTIONS:
        output = cache[f"{direction}_scores"]
        blocks = _blocks(
            cache[f"{direction}_pred"],
            cache["label"],
            cache["valid"],
            cache["frac"],
            output[..., VEHICLE_CLASS],
            cache["sequence_ids"],
        )
        row[direction] = _block_scores(blocks, unit_weights)
        draws = [_block_scores(blocks, weight) for weight in weights]
        samples[direction] = {metric: np.asarray([draw[metric] for draw in draws]) for metric in METRICS}
        row[direction]["ci95"] = {metric: _ci(samples[direction][metric]) for metric in METRICS}

    row["gap"] = {metric: row["real_to_real"][metric] - row["sim_to_real"][metric] for metric in METRICS}
    samples["gap"] = {metric: samples["real_to_real"][metric] - samples["sim_to_real"][metric] for metric in METRICS}
    row["gap"]["ci95"] = {metric: _ci(samples["gap"][metric]) for metric in METRICS}
    return row, samples


def _protocol(meta: dict, ids: np.ndarray, resamples: int, seed: int) -> dict:
    return {
        "schema_version": 2,
        "source": meta.get("source", REPO),
        "train_frames": meta["train"],
        "val_frames": meta["val"],
        "train_sequence_ids": sorted(set(sequence_ids(meta["train"]))),
        "val_sequence_ids": sorted(set(ids)),
        "sequence_disjoint_checked": True,
        "segmentation": "Shared-class argmax [ground,road,building,vegetation,vehicle]; valid iff ignore fraction <0.5; mIoU averages classes with ground-truth support.",
        "car_detection": "Positive car fraction >=0.1; negative exactly 0; ambiguous (0,0.1) excluded. Uses all eligible patches, independently of segmentation validity. Score is uncalibrated ridge vehicle output. AUROC gives ties half credit; AP groups all equal-score thresholds (non-interpolated).",
        "bootstrap": {
            "unit": "whole UAVid validation video sequence",
            "resamples": resamples,
            "seed": seed,
            "interval": "95% percentile",
            "paired": "Identical sequence draws across encoders, probe directions and gaps; probes fixed, not refit.",
            "undefined": "Nonfinite draws excluded per metric; valid_resamples is reported. No-negative AUROC and no-positive AUROC/AP are undefined.",
        },
        "gap": "real_to_real minus sim_to_real, separately for mIoU, car AUROC and car AP",
        "limitation": f"Only {len(set(ids))} validation sequences (standard UAVid val has only 7): intervals are descriptive, have limited cluster support, and exclude probe-fit/training uncertainty.",
    }


def _render_report(results: list[dict], protocol: dict) -> str:
    def cell(branch: dict, metric: str) -> str:
        value = branch[metric]
        ci = branch["ci95"][metric]
        if ci["low"] is None:
            return f"{value:.3f} [undefined CI]"
        return f"{value:.3f} [{ci['low']:.3f}, {ci['high']:.3f}]"

    lines = [
        "| encoder | sim→real mIoU [95% CI] | car AUROC [95% CI] | car AP [95% CI] | real→real mIoU [95% CI] | mIoU gap [95% CI] | car + / − | prevalence |",
        "|" + "---|" * 8,
    ]
    for row in results:
        sim_branch = row["sim_to_real"]
        real_branch = row["real_to_real"]
        cells = [
            row["spec"],
            cell(sim_branch, "miou"),
            cell(sim_branch, "vehicle_auroc"),
            cell(sim_branch, "vehicle_ap"),
            cell(real_branch, "miou"),
            cell(row["gap"], "miou"),
            f"{sim_branch['vehicle_positive_count']} / {sim_branch['vehicle_negative_count']}",
            f"{sim_branch['vehicle_prevalence']:.4f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        protocol["limitation"],
        "",
        protocol["segmentation"],
        "",
        protocol["car_detection"],
        "",
        f"Bootstrap: {protocol['bootstrap']['resamples']} whole-sequence resamples; seed {protocol['bootstrap']['seed']}. "
        + protocol["bootstrap"]["paired"],
        "",
        "Full real→real car metrics, gap intervals, valid-resample counts and paired baseline differences are in report.json.",
    ]
    return "\n".join(lines) + "\n"


def _load_cached_report_paths(reports: list[Path]) -> list[Path]:
    entries: list[Path] = []
    for report in reports:
        report_path = Path(report)
        for entry in json.loads(report_path.read_text()):
            if "predictions" not in entry:
                raise ValueError(
                    f"{report_path}: no saved predictions; historical reports need one encoder/probe rerun"
                )
            entries.append((report_path.parent / Path(entry["predictions"])).resolve())
    if not entries:
        raise ValueError("no saved encoder predictions")
    return entries


def _compute_paired_vs_baseline(results: list[dict], samples: list[dict], baseline: str) -> None:
    matches = [i for i, row in enumerate(results) if row["spec"] == baseline]
    if len(matches) != 1:
        raise ValueError(f"baseline {baseline!r} must exactly match one encoder spec in the input reports")
    baseline_index = matches[0]

    for row, draws in zip(results, samples):
        comparison: dict = {"spec": baseline}
        for direction in (*DIRECTIONS, "gap"):
            comparison[direction] = {
                metric: {
                    "difference": row[direction][metric] - results[baseline_index][direction][metric],
                    "ci95": _ci(draws[direction][metric] - samples[baseline_index][direction][metric]),
                }
                for metric in METRICS
            }
        row["paired_vs_baseline"] = comparison


def rescore(
    reports: list[Path],
    out: Path,
    resamples: int = 1000,
    seed: int = 0,
    baseline: str | None = None,
) -> list[dict]:
    """Recompute all metrics from saved per-frame arrays, optionally merging evaluation reports."""
    entries = _load_cached_report_paths(reports)

    # Load one cache at a time; the frame arrays, not encoder weights, suffice.
    results: list[dict] = []
    samples: list[dict] = []
    reference: dict | None = None
    weights: np.ndarray | None = None
    protocol: dict | None = None

    for path in entries:
        with np.load(path, allow_pickle=False) as archive:
            cache = dict(archive)
        meta = json.loads(str(cache["provenance"].item()))
        _, val_ids = validate_provenance(meta, len(meta["train"]), len(cache["frac"]))
        if not np.array_equal(val_ids, cache["sequence_ids"]):
            raise ValueError(f"{path}: cached sequence IDs disagree with metadata")

        identity = {key: cache[key] for key in ("frames", "sequence_ids", "label", "valid", "frac")}
        if reference is None:
            reference = identity
            _, weights = sequence_resamples(val_ids, resamples, seed)
            protocol = _protocol(meta, val_ids, resamples, seed)
        elif any(not np.array_equal(reference[key], identity[key]) for key in reference):
            raise ValueError("paired reports must have identical validation frame order, labels, masks and fractions")

        if list(cache["frames"]) != meta["val"]:
            raise ValueError(f"{path}: frame ordering disagrees with provenance")

        assert weights is not None
        row, draws = _summarize_cache(cache, weights)
        if any(existing["spec"] == row["spec"] for existing in results):
            raise ValueError(f"duplicate encoder spec {row['spec']!r}; use one report per encoder")
        row["predictions"] = str(path)
        row["probe_fit"] = json.loads(str(cache["probe_fit"].item()))
        results.append(row)
        samples.append(draws)

    assert protocol is not None
    if baseline is not None:
        _compute_paired_vs_baseline(results, samples, baseline)
        protocol["baseline"] = baseline

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(results, indent=2))
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2))
    table = _render_report(results, protocol)
    (out_dir / "report.md").write_text(table)
    print(table)
    return results


class _EncoderSession:
    """Manages one frozen encoder's lifecycle during real-world evaluation."""

    def __init__(self, spec: str, batch_size: int = 16, encoder_factory=None):
        import torch

        from .models import load_encoder
        from .probes import FeatureExtractor

        if encoder_factory is not None:
            self._custom = encoder_factory(spec, batch_size=batch_size)
            self._model = None
            self.extractor = self._custom
            self.device = self._custom.device
        else:
            self._custom = None
            self.device = torch.device("cuda")
            self._model = load_encoder(spec).to(self.device).eval()
            self.extractor = FeatureExtractor(self._model, self.device, batch_size=batch_size)

    def encode_patches(self, images: np.ndarray):
        if self._custom is not None:
            return self._custom(images).patches
        _, patches = self.extractor.encode_images(images)
        return patches

    def release(self) -> None:
        import torch

        if self._custom is not None:
            self._custom.release()
            self._custom = None
        elif self._model is not None:
            del self._model
            self._model = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()


def _select_sim_fit_indices(sim_split, max_fit: int) -> np.ndarray:
    """Select the historical sim-probe poses: outside [0,245]x[0,245], leading 80% of split."""
    from .probes import DEFAULT_HELDOUT_REGION, in_region

    state = np.asarray(sim_split.state)
    outside = ~in_region(state, DEFAULT_HELDOUT_REGION)
    return np.flatnonzero(outside[: int(0.8 * len(sim_split))])[:max_fit]


def _load_existing_results(out_dir: Path, append: bool) -> list[dict]:
    report_path = out_dir / "report.json"
    if not report_path.exists():
        return []
    if not append:
        raise ValueError(f"{out_dir}/report.json already exists; use --append or a new output directory")
    results = json.loads(report_path.read_text())
    if any("predictions" not in row for row in results):
        raise ValueError("cannot append historical reports without cached predictions; use a new output directory")
    return results


def _evaluate_single_encoder(
    spec: str,
    sim,
    sim_fit: np.ndarray,
    sim_view: str,
    sim_fit_requested: int,
    real_dir: Path,
    meta: dict,
    val_sequence_ids: np.ndarray,
    train_rgb: np.ndarray,
    train_frac: np.ndarray,
    val_rgb: np.ndarray,
    val_frac: np.ndarray,
    val_label: np.ndarray,
    val_valid: np.ndarray,
    prediction_path: Path,
    *,
    encoder_factory=None,
) -> dict:
    import torch

    from .probes import Ridge, fit_dense_probes

    if prediction_path.exists():
        raise ValueError(f"refusing to overwrite saved predictions: {prediction_path}")

    session = _EncoderSession(spec, batch_size=16, encoder_factory=encoder_factory)
    try:
        val_patches = session.encode_patches(val_rgb).flatten(1, 2)
        val_flat = val_patches.reshape(-1, val_patches.shape[-1])

        sim_probe = fit_dense_probes(session.extractor, sim, sim_fit, view=sim_view).semantic
        sim_scores = sim_probe(val_flat).reshape(*val_patches.shape[:2], -1).cpu().numpy()
        sim_pred = np.asarray(EVAL_CLASSES)[sim_scores[..., EVAL_CLASSES].argmax(-1)]

        train_patches = session.encode_patches(train_rgb).flatten(1, 2)
        train_valid = train_frac[..., IGNORE] < 0.5
        train_targets = torch.from_numpy(train_frac[..., :IGNORE][train_valid])
        real_probe = Ridge(train_patches[torch.from_numpy(train_valid)], train_targets, session.device)
        real_scores = real_probe(val_flat).reshape(*val_patches.shape[:2], -1).cpu().numpy()
        real_pred = np.asarray(EVAL_CLASSES)[real_scores[..., EVAL_CLASSES].argmax(-1)]
    finally:
        session.release()

    fit_metadata = {
        "sim": str(Path(sim.root).resolve()),
        "sim_view": sim_view,
        "sim_fit_requested": sim_fit_requested,
        "sim_fit_indices": sim_fit.tolist(),
        "sim_selection": "outside [0,245]x[0,245], first 80% of split, first sim_fit eligible poses; historical real-eval protocol",
        "real": str(real_dir.resolve()),
        "real_train_frames": meta["train"],
    }
    np.savez_compressed(
        prediction_path,
        spec=np.asarray(spec),
        provenance=np.asarray(json.dumps(meta)),
        probe_fit=np.asarray(json.dumps(fit_metadata)),
        frames=np.asarray(meta["val"]),
        sequence_ids=val_sequence_ids,
        label=val_label,
        valid=val_valid,
        frac=val_frac,
        sim_to_real_pred=sim_pred,
        sim_to_real_scores=sim_scores,
        real_to_real_pred=real_pred,
        real_to_real_scores=real_scores,
    )
    print(f"{spec}: saved per-frame predictions to {prediction_path}", flush=True)
    return {"spec": spec, "predictions": prediction_path.name}


def run(args: argparse.Namespace, *, encoder_factory=None) -> None:
    # Keep the historical fit data, region selection, row ordering and probe settings unchanged.
    from .data import Split

    real_dir = Path(args.real)
    train_rgb = np.load(real_dir / "train_rgb.npy")
    train_frac = np.load(real_dir / "train_frac.npy")
    val_rgb = np.load(real_dir / "val_rgb.npy")
    val_frac = np.load(real_dir / "val_frac.npy")
    meta = json.loads((real_dir / "meta.json").read_text())

    _, val_ids = validate_provenance(meta, len(train_rgb), len(val_rgb))
    if len(train_frac) != len(train_rgb) or len(val_frac) != len(val_rgb):
        raise ValueError("RGB/fraction frame counts differ")

    resamples = getattr(args, "bootstrap_resamples", 1000)
    seed = getattr(args, "bootstrap_seed", 0)
    sequence_resamples(val_ids, resamples, seed)  # Reject invalid settings before fits.

    baseline = getattr(args, "baseline", None)
    out_dir = Path(args.out)
    results = _load_existing_results(out_dir, getattr(args, "append", False))
    existing_specs = {row["spec"] for row in results}
    if baseline is not None and baseline not in existing_specs and args.encoders.count(baseline) != 1:
        raise ValueError("--baseline must exactly match an existing or new encoder spec")
    if len(set(args.encoders)) != len(args.encoders) or existing_specs.intersection(args.encoders):
        raise ValueError("encoder specs must be unique across existing and new rows")

    val_label, val_valid = patch_targets(val_frac)
    sim_split = Split(args.sim)
    sim_fit = _select_sim_fit_indices(sim_split, args.sim_fit)

    out_dir.mkdir(parents=True, exist_ok=True)
    for index, spec in enumerate(args.encoders, start=len(results)):
        prediction_path = out_dir / f"predictions-{index:03d}.npz"
        row = _evaluate_single_encoder(
            spec,
            sim_split,
            sim_fit,
            args.sim_view,
            args.sim_fit,
            real_dir,
            meta,
            val_ids,
            train_rgb,
            train_frac,
            val_rgb,
            val_frac,
            val_label,
            val_valid,
            prediction_path,
            encoder_factory=encoder_factory,
        )
        results.append(row)
        (out_dir / "report.json").write_text(json.dumps(results, indent=2))

    rescore([out_dir / "report.json"], out_dir, resamples, seed, baseline)


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sim", default="data/eval-v2", help="simulator split to fit the sim->real probe on (historical default)")
    p.add_argument("--sim-view", default="canonical")
    p.add_argument("--sim-fit", type=int, default=1200, help="simulator poses for the sim probe")
    p.add_argument("--real", default="data/uavid", help="output of `visenc uavid`")
    p.add_argument("--encoders", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--append", action="store_true", help="add new encoder rows to an existing cached report without overwriting prior rows")
    _add_bootstrap_args(p)


def _add_bootstrap_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--bootstrap-resamples", type=int, default=1000, help="whole-video sequence bootstrap draws; 0 disables CIs")
    p.add_argument("--bootstrap-seed", type=int, default=0)
    p.add_argument("--baseline", help="exact encoder spec for paired differences (must be present in input encoders/reports)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add_args(commands.add_parser("eval", help="fit historical probes and save reusable per-frame predictions"))
    p = commands.add_parser("rescore", help="metrics/bootstrap only; no encoder loading or probe fitting")
    p.add_argument("--reports", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    _add_bootstrap_args(p)
    args = parser.parse_args()
    if args.command == "eval":
        run(args)
    else:
        rescore(args.reports, args.out, args.bootstrap_resamples, args.bootstrap_seed, args.baseline)


if __name__ == "__main__":
    main()
