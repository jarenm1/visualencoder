import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from visenc import cli, deploy, distill, evaluate, real
from visenc.city import (
    N_MATERIAL_CHOICES,
    PIXELFORMAT_DEPTH_24,
    PIXELFORMAT_RGBA8,
    STATE_NAMES,
    Appearance,
    Pose,
    _srgb_u8,
    pose_state,
)
from visenc.data import PairedViews, Split, view_appearance, view_names
from visenc.deploy import FP16, Simulated, _build_deploy_metadata, calibration_images, mean_cosine
from visenc.experiments import (
    DEFAULT_HELDOUT_REGION,
    _expected_training_args,
    _flatten_specs,
    completed_training,
)
from visenc.models import PATCH, Encoder


class _DummyEncoder(Encoder):
    dim = 4

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = images.shape[0]
        mean = images.mean(dim=(2, 3)) * self.scale  # [B, 3]
        cls = torch.cat([mean, mean[:, :1]], dim=-1)  # [B, 4]
        patches = cls.unsqueeze(1).expand(batch, 2, self.dim).clone()
        return cls, patches


def _make_synthetic_split(
    root: Path,
    count: int = 6,
    height: int = 16,
    width: int = 32,
    views: tuple[str, ...] = ("canonical", "random1"),
) -> Split:
    root.mkdir(parents=True, exist_ok=True)
    meta = {
        "count": count,
        "width": width,
        "height": height,
        "seed": 0,
        "views": list(views),
        "classes": ["sky", "ground"],
        "state_names": STATE_NAMES,
        "far_m": 2000.0,
        "scene": "synthetic",
        "exclude_region": None,
    }
    (root / "meta.json").write_text(json.dumps(meta))
    np.save(root / "state.npy", np.zeros((count, len(STATE_NAMES)), dtype=np.float32))
    np.save(root / "depth.npy", np.ones((count, height, width), dtype=np.float16))
    np.save(root / "semantic.npy", np.zeros((count, height, width), dtype=np.uint8))
    for view_idx, view in enumerate(views):
        rgb = np.zeros((count, height, width, 3), dtype=np.uint8)
        for pose_idx in range(count):
            rgb[pose_idx, ..., 0] = view_idx * 50 + pose_idx
            rgb[pose_idx, ..., 1] = pose_idx
            rgb[pose_idx, ..., 2] = view_idx
        np.save(root / f"rgb_{view}.npy", rgb)
    return Split(root)


class DeployTests(unittest.TestCase):
    def test_fp16_wrapper_cpu(self) -> None:
        wrapped = FP16(_DummyEncoder())
        self.assertIs(wrapped.autocast, False)
        self.assertEqual(wrapped.dim, 4)
        self.assertEqual(wrapped.inner.scale.dtype, torch.float16)

        images = torch.rand(2, 3, 16, 16, dtype=torch.float32)
        cls, patches = wrapped(images)
        self.assertEqual(cls.dtype, torch.float32)
        self.assertEqual(patches.dtype, torch.float32)
        self.assertEqual(tuple(cls.shape), (2, 4))
        self.assertEqual(tuple(patches.shape), (2, 2, 4))

    def test_simulated_wrapper_cpu(self) -> None:
        sim = Simulated(_DummyEncoder(), dim=4)
        self.assertIs(sim.autocast, False)
        self.assertEqual(sim.dim, 4)

        images = torch.rand(2, 3, 16, 16, dtype=torch.float16)
        cls, patches = sim(images)
        self.assertEqual(cls.dtype, torch.float32)
        self.assertEqual(patches.dtype, torch.float32)
        self.assertEqual(tuple(cls.shape), (2, 4))
        self.assertEqual(tuple(patches.shape), (2, 2, 4))

    def test_mean_cosine(self) -> None:
        a = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        b = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        self.assertAlmostEqual(mean_cosine(a, a), 1.0, places=6)
        self.assertAlmostEqual(mean_cosine(a, -a), -1.0, places=6)
        self.assertAlmostEqual(mean_cosine(a, b), 0.0, places=6)
        self.assertAlmostEqual(mean_cosine(a.half(), a.half()), 1.0, places=4)

    def test_calibration_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            split = _make_synthetic_split(Path(tmp), count=6, height=16, width=32, views=("canonical", "random1"))
            imgs = calibration_images(split, count=4, seed=0)
            self.assertEqual(imgs.dtype, torch.uint8)
            self.assertEqual(tuple(imgs.shape), (4, 3, 16, 32))
            # Evenly alternates across views: canonical (0), random1 (1), canonical (0), random1 (1).
            self.assertEqual([int(imgs[k, 2, 0, 0]) for k in range(4)], [0, 1, 0, 1])
            # Sampled poses are distinct (replace=False).
            self.assertEqual(len({int(imgs[k, 1, 0, 0]) for k in range(4)}), 4)
            # Reproducible with the same seed.
            self.assertTrue(torch.equal(imgs, calibration_images(split, count=4, seed=0)))

    def test_build_deploy_metadata_uses_patch_constant(self) -> None:
        cls = torch.ones(2, 8)
        patches = torch.ones(2, 6, 8)
        meta = _build_deploy_metadata(
            "pixels",
            dim=8,
            height=32,
            width=48,
            calib_split="data/train",
            calib_count=16,
            ref=(cls, patches),
            fp32_onnx=[cls, patches],
            sim=(cls, patches),
            int8_onnx=[cls, patches],
        )
        self.assertEqual(meta["outputs"]["patches"], [1, (32 // PATCH) * (48 // PATCH), 8])
        self.assertAlmostEqual(meta["cosine_to_pytorch_fp32"]["onnx_fp32"]["cls"], 1.0, places=6)
        self.assertAlmostEqual(meta["cosine_to_pytorch_fp32"]["simulated_int8"]["patches"], 1.0, places=6)


class DataTests(unittest.TestCase):
    def test_view_names(self) -> None:
        self.assertEqual(view_names(0), ["canonical"])
        self.assertEqual(view_names(2), ["canonical", "random1", "random2"])
        self.assertEqual(view_names(2, 1), ["canonical", "random1", "random2", "novel1"])

    def test_view_appearance(self) -> None:
        self.assertEqual(view_appearance("canonical", seed=0, index=0, k=0), Appearance.canonical())
        seen_a = view_appearance("random1", seed=42, index=3, k=1)
        seen_b = view_appearance("random1", seed=42, index=3, k=1)
        seen_other = view_appearance("random2", seed=42, index=3, k=2)
        novel = view_appearance("novel1", seed=42, index=3, k=3)
        self.assertEqual(seen_a.texture_split, "train")
        self.assertEqual(seen_a, seen_b)
        self.assertNotEqual(seen_a, seen_other)
        self.assertEqual(novel.texture_split, "heldout")

    def test_split_and_paired_views(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            split = _make_synthetic_split(
                Path(tmp), count=4, height=16, width=32, views=("canonical", "random1", "random2")
            )
            self.assertEqual(len(split), 4)
            self.assertEqual(split.size, (16, 32))
            self.assertEqual(split.views, ["canonical", "random1", "random2"])

            dataset = PairedViews(split, ["canonical", "random2"])
            self.assertEqual(len(dataset), 4)
            sample = dataset[2]
            self.assertEqual(sample.dtype, torch.uint8)
            self.assertEqual(tuple(sample.shape), (2, 3, 16, 32))
            self.assertEqual(int(sample[0, 2, 0, 0]), 0)
            self.assertEqual(int(sample[1, 2, 0, 0]), 2)
            self.assertEqual(int(sample[0, 1, 0, 0]), 2)

            with self.assertRaises(ValueError):
                PairedViews(split, ["canonical", "novel1"])


class CityTests(unittest.TestCase):
    def test_pixelformat_constants(self) -> None:
        self.assertEqual(PIXELFORMAT_RGBA8, 7)
        self.assertEqual(PIXELFORMAT_DEPTH_24, 19)

    def test_pose_basis_orthonormal(self) -> None:
        neutral = Pose(np.zeros(3), yaw=0.0, pitch=0.0, roll=0.0, vfov=1.0)
        forward, up = neutral.basis()
        np.testing.assert_allclose(forward, [0.0, 0.0, -1.0], atol=1e-7)
        np.testing.assert_allclose(up, [0.0, 1.0, 0.0], atol=1e-7)

        for yaw, pitch, roll in [(0.7, -0.4, 0.2), (-2.1, 0.25, -0.35), (math.pi, -0.8, 0.3)]:
            pose = Pose(np.array([1.0, 2.0, 3.0]), yaw=yaw, pitch=pitch, roll=roll, vfov=1.1)
            fwd, up_vec = pose.basis()
            right = np.cross(fwd, up_vec)
            self.assertAlmostEqual(float(np.linalg.norm(fwd)), 1.0, places=6)
            self.assertAlmostEqual(float(np.linalg.norm(up_vec)), 1.0, places=6)
            self.assertAlmostEqual(float(np.linalg.norm(right)), 1.0, places=6)
            self.assertAlmostEqual(float(np.dot(fwd, up_vec)), 0.0, places=6)

    def test_appearance_canonical_and_random(self) -> None:
        canonical = Appearance.canonical()
        self.assertAlmostEqual(float(np.linalg.norm(canonical.sun_dir)), 1.0, places=6)
        self.assertEqual(len(canonical.materials), N_MATERIAL_CHOICES)
        self.assertEqual(canonical.texture_split, "train")

        rng = np.random.default_rng(7)
        for _ in range(5):
            seen = Appearance.random(rng, "seen")
            self.assertEqual(seen.texture_split, "train")
            self.assertAlmostEqual(float(np.linalg.norm(seen.sun_dir)), 1.0, places=6)
            self.assertEqual(len(seen.materials), N_MATERIAL_CHOICES)
            self.assertGreaterEqual(seen.exposure, 0.75)
            self.assertLessEqual(seen.exposure, 1.3)
            self.assertGreaterEqual(seen.fog_density, 0.0)
            self.assertLessEqual(seen.fog_density, 0.006)

            novel = Appearance.random(rng, "novel")
            self.assertEqual(novel.texture_split, "heldout")
            self.assertAlmostEqual(float(np.linalg.norm(novel.sun_dir)), 1.0, places=6)
            self.assertEqual(len(novel.materials), N_MATERIAL_CHOICES)
            self.assertGreaterEqual(novel.fog_density, 0.005)
            self.assertLessEqual(novel.fog_density, 0.008)
            self.assertTrue((0.55 <= novel.exposure <= 0.75) or (1.3 <= novel.exposure <= 1.55))

        with self.assertRaises(ValueError):
            Appearance.random(rng, "invalid")

    def test_pose_state(self) -> None:
        pose = Pose(np.array([10.0, 5.0, -3.0]), yaw=0.5, pitch=-0.2, roll=0.1, vfov=1.1)
        depth = np.full((64, 64), 100.0, dtype=np.float32)
        depth[28:36, 28:36] = 12.0
        state = pose_state(pose, clearance=4.5, depth=depth)

        self.assertEqual(state.shape, (len(STATE_NAMES),))
        self.assertEqual(state.dtype, np.float32)
        expected = np.array(
            [10.0, 5.0, -3.0, math.sin(0.5), math.cos(0.5), -0.2, 0.1, 1.1, 4.5, math.log(12.0)],
            dtype=np.float32,
        )
        np.testing.assert_allclose(state, expected, rtol=1e-5, atol=1e-5)

    def test_srgb_u8(self) -> None:
        self.assertEqual(_srgb_u8(0), 0)
        self.assertEqual(_srgb_u8(255), 255)
        values = [_srgb_u8(c) for c in range(256)]
        self.assertEqual(values, sorted(values))
        self.assertGreater(_srgb_u8(128), 128)


class CLITests(unittest.TestCase):
    def test_build_parser_all_subcommands(self) -> None:
        parser = cli.build_parser()

        args = parser.parse_args(["data", "--out", "data/split", "--seed", "3", "--count", "50"])
        self.assertEqual(args.command, "data")
        self.assertEqual(args.scene, Path("assets/city"))
        self.assertEqual(args.out, Path("data/split"))
        self.assertEqual(args.seed, 3)
        self.assertEqual(args.count, 50)
        self.assertEqual(args.width, 320)
        self.assertEqual(args.height, 240)
        self.assertEqual(args.random_views, 2)
        self.assertEqual(args.novel_views, 0)
        self.assertEqual(args.workers, 8)
        self.assertIsNone(args.exclude_region)
        self.assertIs(args.handler, cli._run_data)

        args = parser.parse_args(
            ["data", "--out", "data/s", "--seed", "1", "--count", "10", "--exclude-region", "0", "0", "245", "245"]
        )
        self.assertEqual(args.exclude_region, [0.0, 0.0, 245.0, 245.0])

        args = parser.parse_args(["distill", "--data", "data/train", "--out", "runs/d"])
        self.assertEqual(args.command, "distill")
        self.assertEqual(args.data, ["data/train"])
        self.assertEqual(args.views, ["random1", "random2"])
        self.assertEqual(args.pair_target, "own")
        self.assertEqual(args.steps, 20000)
        self.assertEqual(args.batch_size, 32)
        self.assertIs(args.handler, distill.train)

        args = parser.parse_args(["eval", "--data", "data/eval", "--encoders", "pixels", "--out", "reports/e"])
        self.assertEqual(args.command, "eval")
        self.assertEqual(args.encoders, ["pixels"])
        self.assertEqual(args.fit_view, "canonical")
        self.assertEqual(args.fit_frac, 0.8)
        self.assertEqual(args.batch_size, 64)
        self.assertIs(args.handler, evaluate.run)

        args = parser.parse_args(["deploy", "--encoder", "run:runs/x", "--calib", "data/train", "--out", "deploy/x"])
        self.assertEqual(args.command, "deploy")
        self.assertEqual(args.calib_count, 512)
        self.assertIs(args.handler, deploy.run)

        args = parser.parse_args(["rescore", "reports/e/report.json"])
        self.assertEqual(args.command, "rescore")
        self.assertEqual(args.report, Path("reports/e/report.json"))
        self.assertIs(args.handler, cli._run_rescore)

        args = parser.parse_args(["uavid"])
        self.assertEqual(args.command, "uavid")
        self.assertEqual(args.out, Path("data/uavid"))
        self.assertIs(args.handler, cli._run_uavid)

        args = parser.parse_args(["real-eval", "--encoders", "pixels", "--out", "reports/real"])
        self.assertEqual(args.command, "real-eval")
        self.assertEqual(args.sim, "data/eval-v2")
        self.assertEqual(args.real, "data/uavid")
        self.assertEqual(args.sim_fit, 1200)
        self.assertEqual(args.bootstrap_resamples, 1000)
        self.assertIs(args.handler, real.run)


class ExperimentsTests(unittest.TestCase):
    def test_flatten_specs_and_constants(self) -> None:
        self.assertEqual(_flatten_specs({"own": ["run:a", "run:b"], "mean": ["run:c"]}), ["run:a", "run:b", "run:c"])
        self.assertEqual(_flatten_specs({}), [])
        self.assertEqual(DEFAULT_HELDOUT_REGION, ("0", "0", "245", "245"))

    def test_expected_training_args(self) -> None:
        sim_only = _expected_training_args(["data/train-v2"], "own", steps=500, seed=0)
        self.assertEqual(sim_only["batch_size"], 32)
        self.assertEqual(sim_only["warmup"], 50)
        self.assertEqual(sim_only["extra_batch_size"], 16)
        self.assertIsNone(sim_only["extra_images"])

        mixed = _expected_training_args(["data/train-v2"], "mean", steps=20000, seed=1, extra="data/uavid/train_rgb.npy")
        self.assertEqual(mixed["batch_size"], 24)
        self.assertEqual(mixed["warmup"], 1000)
        self.assertEqual(mixed["extra_images"], "data/uavid/train_rgb.npy")

        legacy = _expected_training_args(["data/train-v2"], "own", steps=10000, seed=0, include_extra_batch_size=False)
        self.assertNotIn("extra_batch_size", legacy)

    def test_completed_training_states(self) -> None:
        expected = _expected_training_args(["data/train-v2"], "own", steps=10, seed=0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Missing directory -> False
            self.assertFalse(completed_training(root / "missing", expected))

            # Directory missing args.json / log.jsonl -> ValueError
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaises(ValueError):
                completed_training(empty, expected)

            # Matching completed run -> True
            done = root / "done"
            done.mkdir()
            (done / "args.json").write_text(json.dumps(expected))
            (done / "log.jsonl").write_text(json.dumps({"step": 0}) + "\n" + json.dumps({"step": 9}) + "\n")
            (done / "student").mkdir()
            self.assertTrue(completed_training(done, expected))

            # Single-string data path in args.json still matches
            legacy_args = {**expected, "data": "data/train-v2"}
            (done / "args.json").write_text(json.dumps(legacy_args))
            self.assertTrue(completed_training(done, expected))

            # Mismatched args -> ValueError
            bad_args = {**expected, "seed": 99}
            (done / "args.json").write_text(json.dumps(bad_args))
            with self.assertRaises(ValueError):
                completed_training(done, expected)

            # Incomplete step -> ValueError
            (done / "args.json").write_text(json.dumps(expected))
            (done / "log.jsonl").write_text(json.dumps({"step": 5}) + "\n")
            with self.assertRaises(ValueError):
                completed_training(done, expected)

            # Empty log -> ValueError
            (done / "log.jsonl").write_text("")
            with self.assertRaises(ValueError):
                completed_training(done, expected)

            # Missing student directory -> ValueError
            (done / "log.jsonl").write_text(json.dumps({"step": 9}) + "\n")
            (done / "student").rmdir()
            with self.assertRaises(ValueError):
                completed_training(done, expected)


if __name__ == "__main__":
    unittest.main()
