"""CPU-only unit and end-to-end tests for shared probing and evaluation boundaries.

Run: python -m unittest discover -s tests -p 'test_probes.py'
"""

import argparse
import ast
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from visenc import evaluate as eval_mod
from visenc import explore as explore_mod
from visenc import real as real_mod
from visenc.city import STATE_NAMES
from visenc.data import Split
from visenc.evaluate import Features, evaluate_encoder, summary_table
from visenc.models import Pixels
from visenc.probes import (
    DEFAULT_HELDOUT_REGION,
    LAMBDAS,
    SKY,
    TRAIN_PATCHES_PER_IMAGE,
    DenseProbeSet,
    FeatureExtractor,
    Ridge,
    dense_targets,
    fit_dense_probes,
    gather_patches,
    in_region,
    miou,
    r2,
)


def _make_synthetic_split(
    root: Path,
    n: int = 10,
    views: tuple[str, ...] = ("canonical", "random1", "novel1"),
    seed: int = 42,
) -> Split:
    root.mkdir(parents=True, exist_ok=True)
    height, width = 32, 32
    classes = ["sky", "ground", "building"]
    meta = {
        "count": n,
        "width": width,
        "height": height,
        "views": list(views),
        "classes": classes,
    }
    (root / "meta.json").write_text(json.dumps(meta))

    rng = np.random.default_rng(seed)
    state = rng.normal(size=(n, len(STATE_NAMES))).astype(np.float32)
    depth = rng.uniform(5.0, 50.0, size=(n, height, width)).astype(np.float16)
    semantic = np.zeros((n, height, width), dtype=np.uint8)
    semantic[:, :16, :16] = 0  # sky (patch 0)
    semantic[:, :16, 16:] = 1  # ground (patch 1)
    semantic[:, 16:, :16] = 1  # ground (patch 2)
    semantic[:, 16:, 16:] = 2  # building (patch 3)

    np.save(root / "state.npy", state)
    np.save(root / "depth.npy", depth)
    np.save(root / "semantic.npy", semantic)
    for view in views:
        rgb = rng.integers(0, 256, size=(n, height, width, 3), dtype=np.uint8)
        np.save(root / f"rgb_{view}.npy", rgb)
    return Split(root)


class ProbePrimitiveTests(unittest.TestCase):
    def test_ridge_recovers_exact_linear_mapping_on_cpu(self):
        torch.manual_seed(0)
        x = torch.randn(50, 5)
        true_w = torch.tensor([[2.0, -1.5], [0.5, 3.0], [-0.7, 0.2], [1.2, -0.4], [-2.5, 0.8]])
        true_b = torch.tensor([1.5, -2.0])
        y = x @ true_w + true_b

        probe = Ridge(x, y, torch.device("cpu"))
        pred = probe(x)

        self.assertIn(probe.lam, LAMBDAS)
        self.assertEqual(probe.w.shape, (5, 2))
        self.assertTrue(torch.allclose(pred, y, atol=1e-2))
        self.assertTrue((r2(pred, y) > 0.999).all())

    def test_r2_and_miou(self):
        y = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        torch.testing.assert_close(r2(y, y), torch.ones(2))
        mean_pred = y.mean(0, keepdim=True).expand_as(y)
        torch.testing.assert_close(r2(mean_pred, y), torch.zeros(2))

        gt = torch.tensor([0, 0, 1, 1])
        pred = torch.tensor([0, 1, 1, 1])
        # Class 0: inter=1, union=2 -> 0.5; class 1: inter=2, union=3 -> 2/3; class 2 absent -> ignored.
        self.assertAlmostEqual(miou(pred, gt, n_classes=3), (0.5 + 2.0 / 3.0) / 2.0)
        self.assertAlmostEqual(miou(gt, gt, n_classes=3), 1.0)

    def test_in_region_and_default_heldout_region(self):
        state = np.zeros((4, len(STATE_NAMES)), dtype=np.float32)
        pos_x = STATE_NAMES.index("pos_x")
        pos_y = STATE_NAMES.index("pos_y")
        pos_z = STATE_NAMES.index("pos_z")
        state[:, pos_x] = [0.0, 245.0, -1.0, 100.0]
        state[:, pos_y] = [999.0, -999.0, 10.0, 10.0]
        state[:, pos_z] = [0.0, 245.0, 100.0, 246.0]

        np.testing.assert_array_equal(in_region(state, None), [False, False, False, False])
        np.testing.assert_array_equal(in_region(state, DEFAULT_HELDOUT_REGION), [True, True, False, False])

    def test_dense_targets_and_gather_patches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "split"
            root.mkdir()
            meta = {"count": 2, "width": 32, "height": 32, "views": ["canonical"], "classes": ["sky", "ground", "building"]}
            (root / "meta.json").write_text(json.dumps(meta))
            np.save(root / "state.npy", np.zeros((2, len(STATE_NAMES)), dtype=np.float32))
            np.save(root / "rgb_canonical.npy", np.zeros((2, 32, 32, 3), dtype=np.uint8))

            semantic = np.zeros((2, 32, 32), dtype=np.uint8)
            semantic[:, :16, :16] = 0
            semantic[:, :16, 16:] = 1
            semantic[:, 16:24, :16] = 1
            semantic[:, 24:32, :16] = 2
            semantic[:, 16:, 16:] = 2

            depth = np.zeros((2, 32, 32), dtype=np.float16)
            depth[:, :16, :16] = 0.0  # clamped to 0.1
            depth[:, :16, 16:] = 10.0
            depth[:, 16:, :16] = 20.0
            depth[:, 16:, 16:] = 40.0

            np.save(root / "semantic.npy", semantic)
            np.save(root / "depth.npy", depth)

            split = Split(root)
            frac, logd = dense_targets(split, np.array([0, 1]), n_classes=3, chunk=1)

            self.assertEqual(tuple(frac.shape), (2, 4, 3))
            self.assertEqual(tuple(logd.shape), (2, 4))
            expected_frac = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]])
            torch.testing.assert_close(frac[0], expected_frac)
            expected_logd = torch.tensor([math.log(0.1), math.log(10.0), math.log(20.0), math.log(40.0)])
            torch.testing.assert_close(logd[0], expected_logd, atol=1e-4, rtol=1e-4)

            positions = torch.tensor([[3, 1], [2, 0]])
            gathered_2d = gather_patches(logd, positions)
            gathered_3d = gather_patches(frac, positions)
            self.assertEqual(tuple(gathered_2d.shape), (2, 2))
            self.assertEqual(tuple(gathered_3d.shape), (2, 2, 3))
            torch.testing.assert_close(gathered_2d[0], expected_logd[[3, 1]], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(gathered_3d[1], expected_frac[[2, 0]])

            with self.assertRaises(ValueError):
                gather_patches(torch.zeros(2, 4, 3, 1), positions)


class FeatureExtractorAndEvalTests(unittest.TestCase):
    def test_feature_extractor_extract_and_encode_images_on_cpu(self):
        extractor = FeatureExtractor(Pixels(), torch.device("cpu"), batch_size=2)
        images = np.random.default_rng(0).integers(0, 256, size=(5, 32, 32, 3), dtype=np.uint8)

        cls, patch_grid = extractor.encode_images(images)
        self.assertEqual(tuple(cls.shape), (5, 12))
        self.assertEqual(tuple(patch_grid.shape), (5, 2, 2, 768))
        self.assertEqual(cls.dtype, torch.float32)
        self.assertEqual(patch_grid.dtype, torch.float32)

        indices = np.array([0, 2, 4])
        globals_, patches = extractor.extract(images, indices, {0: None, 4: np.array([1, 3])})
        self.assertEqual(tuple(globals_.shape), (3, 12 + 768))
        self.assertEqual(set(patches.keys()), {0, 4})
        self.assertEqual(tuple(patches[0].shape), (4, 768))
        self.assertEqual(patches[0].dtype, torch.float16)
        self.assertEqual(tuple(patches[4].shape), (2, 768))
        torch.testing.assert_close(patches[0], patch_grid[0].reshape(4, 768).half())
        torch.testing.assert_close(patches[4], patch_grid[4].reshape(4, 768)[[1, 3]].half())

    def test_fit_dense_probes_and_explore_wrappers_on_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = _make_synthetic_split(Path(tmp) / "split", n=8, views=("canonical",))
            extractor = FeatureExtractor(Pixels(), torch.device("cpu"), batch_size=4)
            probes = fit_dense_probes(extractor, split, np.arange(8), view="canonical", per_image=4, chunk=4)
            self.assertIsInstance(probes, DenseProbeSet)
            self.assertEqual(probes.n_classes, 3)

            _, patch_grid = extractor.encode_images(np.asarray(split.rgb["canonical"][:2]))
            depth_pred, seg_pred = probes.predict(patch_grid)
            self.assertEqual(depth_pred.shape, (2, 2, 2))
            self.assertEqual(seg_pred.shape, (2, 2, 2))

            enc = explore_mod.Encoder("pixels", device="cpu", batch_size=4)
            try:
                feats = enc(np.asarray(split.rgb["canonical"][:2]))
                self.assertEqual(tuple(feats.patches.shape), (2, 2, 2, 768))
                explore_probes = explore_mod.DenseProbes(enc, split, np.arange(8), per_image=4, chunk=4)
                e_depth, e_seg = explore_probes.predict(feats.patches)
                np.testing.assert_allclose(e_depth, depth_pred, rtol=1e-5, atol=1e-5)
                np.testing.assert_array_equal(e_seg, seg_pred)
            finally:
                enc.release()

    def test_evaluate_encoder_end_to_end_on_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = _make_synthetic_split(root / "split", n=10, views=("canonical", "random1", "novel1"))
            samples_dir = root / "samples"
            args = argparse.Namespace(
                fit_view="canonical",
                fit_frac=0.8,
                heldout_region=None,
                real=None,
                batch_size=4,
                samples=str(samples_dir),
            )

            result = evaluate_encoder("pixels", split, args, torch.device("cpu"))
            # Result must be clean JSON.
            roundtrip = json.loads(json.dumps(result))
            self.assertEqual(roundtrip["spec"], "pixels")
            self.assertEqual(roundtrip["fit_view"], "canonical")
            self.assertEqual(roundtrip["n"], {"fit": 8, "test": 2, "region": 0})
            self.assertEqual(set(roundtrip["probe_lambda"]), {"state", "depth", "semantic"})
            self.assertEqual(set(roundtrip["views"]), {"canonical", "random1", "novel1"})
            self.assertEqual(set(roundtrip["pairs"]), {"random1", "novel1"})

            for view_metrics in roundtrip["views"].values():
                self.assertTrue(math.isfinite(view_metrics["state_r2"]))
                self.assertTrue(math.isfinite(view_metrics["depth_absrel"]))
                self.assertTrue(math.isfinite(view_metrics["depth_rmse_log"]))
                self.assertTrue(math.isfinite(view_metrics["semantic_miou"]))
                self.assertEqual(set(view_metrics["state_r2_per_dim"]), set(STATE_NAMES))

            for pair_metrics in roundtrip["pairs"].values():
                self.assertTrue(math.isfinite(pair_metrics["retrieval_at_1"]))
                self.assertTrue(math.isfinite(pair_metrics["global_cosine"]))
                self.assertTrue(math.isfinite(pair_metrics["patch_cosine"]))

            table = summary_table([result], "canonical")
            lines = table.splitlines()
            self.assertEqual(len(lines), 3)
            self.assertIn("canonical", lines[0])
            self.assertIn("seen", lines[0])
            self.assertIn("novel", lines[0])
            self.assertIn("| pixels |", lines[2])

            sample_path = samples_dir / "pixels.npz"
            self.assertTrue(sample_path.exists())
            with np.load(sample_path) as archive:
                np.testing.assert_array_equal(archive["test_index"], np.array([8, 9]))
                for key in (
                    "canonical/state_pred",
                    "canonical/state_true",
                    "canonical/depth_absrel_sum",
                    "canonical/depth_count",
                    "canonical/class_intersection",
                    "canonical/class_union",
                    "canonical/class_support",
                    "pairs/random1/retrieval_hit",
                    "pairs/novel1/patch_cosine",
                ):
                    self.assertIn(key, archive)

    def test_compatibility_exports_and_real_has_no_explore_import(self):
        self.assertIs(Features, FeatureExtractor)
        self.assertIs(eval_mod.Ridge, Ridge)
        self.assertIs(eval_mod.LAMBDAS, LAMBDAS)
        self.assertEqual(eval_mod.SKY, SKY)
        self.assertEqual(eval_mod.TRAIN_PATCHES_PER_IMAGE, TRAIN_PATCHES_PER_IMAGE)
        self.assertEqual(real_mod.VEHICLE_CLASS, 5)

        real_source = Path(real_mod.__file__).read_text()
        tree = ast.parse(real_source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("explore", alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertNotIn("explore", node.module.split("."))
                for alias in node.names:
                    self.assertNotEqual(alias.name, "explore")


if __name__ == "__main__":
    unittest.main()
