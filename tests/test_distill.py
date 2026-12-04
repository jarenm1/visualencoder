"""Unit tests for visenc.distill (CPU-only, no downloads or real training)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from visenc.distill import (
    PhotometricAug,
    UnlabelledArray,
    _build_optimizer,
    _compute_teacher_targets,
    _cosine_lr,
    _log_step,
    cosine_loss,
    shared_crop,
)
from visenc.models import Student


class _DummyTeacher(nn.Module):
    """Deterministic teacher mapping each image's mean RGB to distinct CLS and patch tokens."""

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_mean = images.mean(dim=(2, 3))  # [N, 3]
        cls = torch.cat([rgb_mean, rgb_mean + 1.0], dim=-1)  # [N, 6]
        patch0 = cls * 2.0
        patch1 = torch.flip(cls, dims=[-1]) + 0.5
        patches = torch.stack([patch0, patch1], dim=1)  # [N, 2, 6]
        return cls, patches


class _DummyBackbone(nn.Module):
    """Minimal backbone stub compatible with Student.__init__."""

    def __init__(self, dim: int = 8):
        super().__init__()
        self.dim = dim
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.frozen = nn.Parameter(torch.ones(dim, dim), requires_grad=False)


class TestCosineLoss(unittest.TestCase):
    def test_identical_vectors_have_zero_loss(self) -> None:
        vec = torch.tensor([[1.0, 2.0, 3.0], [-0.5, 0.5, 1.0]])
        loss = cosine_loss(vec, vec)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_opposite_vectors_have_loss_two(self) -> None:
        vec = torch.tensor([[1.0, 2.0, 3.0], [-0.5, 0.5, 1.0]])
        loss = cosine_loss(vec, -vec)
        self.assertAlmostEqual(loss.item(), 2.0, places=6)

    def test_orthogonal_and_patch_tensors(self) -> None:
        student = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.bfloat16)
        target = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.bfloat16)
        loss = cosine_loss(student, target)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertAlmostEqual(loss.item(), 1.0, places=5)


class TestSharedCrop(unittest.TestCase):
    def test_identical_views_remain_identical_after_crop_and_flip(self) -> None:
        torch.manual_seed(0)
        base = torch.rand(6, 1, 3, 32, 48)
        views = base.expand(-1, 3, -1, -1, -1).clone()

        cropped = shared_crop(views, scale=(0.4, 1.0))

        self.assertEqual(cropped.shape, views.shape)
        torch.testing.assert_close(cropped[:, 0], cropped[:, 1])
        torch.testing.assert_close(cropped[:, 0], cropped[:, 2])


class TestPhotometricAug(unittest.TestCase):
    def test_preserves_shape_and_clamps_to_unit_interval(self) -> None:
        torch.manual_seed(0)
        aug = PhotometricAug()

        images = torch.rand(4, 3, 32, 48)
        out = aug(images)
        self.assertEqual(out.shape, images.shape)
        self.assertEqual(out.dtype, images.dtype)
        self.assertGreaterEqual(out.min().item(), 0.0)
        self.assertLessEqual(out.max().item(), 1.0)

        extremes = torch.cat([torch.zeros(2, 3, 32, 32), torch.ones(2, 3, 32, 32)], dim=0)
        out_extremes = aug(extremes)
        self.assertEqual(out_extremes.shape, extremes.shape)
        self.assertGreaterEqual(out_extremes.min().item(), 0.0)
        self.assertLessEqual(out_extremes.max().item(), 1.0)


class TestCosineLr(unittest.TestCase):
    def test_linear_warmup_and_cosine_decay(self) -> None:
        total_steps, warmup, base_lr, min_lr_ratio = 1000, 100, 1e-3, 0.01

        self.assertAlmostEqual(_cosine_lr(0, total_steps, warmup, base_lr, min_lr_ratio), base_lr / warmup, places=12)
        self.assertAlmostEqual(_cosine_lr(49, total_steps, warmup, base_lr, min_lr_ratio), base_lr * 0.5, places=12)
        self.assertAlmostEqual(_cosine_lr(warmup - 1, total_steps, warmup, base_lr, min_lr_ratio), base_lr, places=12)
        self.assertAlmostEqual(_cosine_lr(warmup, total_steps, warmup, base_lr, min_lr_ratio), base_lr, places=12)

        midpoint = warmup + (total_steps - warmup) // 2
        expected_mid = base_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio))
        self.assertAlmostEqual(_cosine_lr(midpoint, total_steps, warmup, base_lr, min_lr_ratio), expected_mid, places=12)

        final_lr = _cosine_lr(total_steps - 1, total_steps, warmup, base_lr, min_lr_ratio)
        self.assertAlmostEqual(final_lr, base_lr * min_lr_ratio, delta=1e-7)
        self.assertAlmostEqual(
            _cosine_lr(total_steps, total_steps, warmup, base_lr, min_lr_ratio),
            base_lr * min_lr_ratio,
            places=12,
        )

        decay_lrs = [_cosine_lr(step, total_steps, warmup, base_lr, min_lr_ratio) for step in range(warmup, total_steps)]
        self.assertEqual(decay_lrs, sorted(decay_lrs, reverse=True))

    def test_handles_zero_warmup(self) -> None:
        total_steps, base_lr, min_lr_ratio = 100, 2e-4, 0.05
        self.assertAlmostEqual(_cosine_lr(0, total_steps, 0, base_lr, min_lr_ratio), base_lr, places=12)
        self.assertAlmostEqual(
            _cosine_lr(total_steps, total_steps, 0, base_lr, min_lr_ratio),
            base_lr * min_lr_ratio,
            places=12,
        )

    def test_handles_steps_equal_warmup(self) -> None:
        base_lr, min_lr_ratio = 2e-4, 0.01
        self.assertAlmostEqual(_cosine_lr(0, 10, 10, base_lr, min_lr_ratio), base_lr / 10, places=12)
        self.assertAlmostEqual(_cosine_lr(9, 10, 10, base_lr, min_lr_ratio), base_lr, places=12)
        self.assertAlmostEqual(_cosine_lr(10, 10, 10, base_lr, min_lr_ratio), base_lr, places=12)


class TestComputeTeacherTargets(unittest.TestCase):
    def setUp(self) -> None:
        self.teacher = _DummyTeacher().eval()
        colors = torch.tensor(
            [
                [1.0, 0.0, 0.0],  # pose 0, view 0
                [0.0, 1.0, 0.0],  # pose 0, view 1
                [0.0, 0.0, 1.0],  # pose 1, view 0
                [1.0, 1.0, 0.0],  # pose 1, view 1
                [1.0, 0.0, 1.0],  # extra 0
                [0.0, 1.0, 1.0],  # extra 1
            ]
        )
        self.clean_images = colors[:, :, None, None].expand(-1, -1, 16, 16).clone()
        with torch.no_grad():
            raw_cls, raw_patch = self.teacher(self.clean_images)
        self.norm_cls = F.normalize(raw_cls.float(), dim=-1)
        self.norm_patch = F.normalize(raw_patch.float(), dim=-1)

    def test_own_returns_normalized_per_view_features(self) -> None:
        t_cls, t_patch = _compute_teacher_targets(
            self.teacher, self.clean_images, num_poses=2, num_views=2, pair_target="own"
        )
        self.assertFalse(t_cls.requires_grad)
        self.assertFalse(t_patch.requires_grad)
        torch.testing.assert_close(t_cls, self.norm_cls)
        torch.testing.assert_close(t_patch, self.norm_patch)
        self.assertFalse(torch.allclose(t_cls[0], t_cls[1]))

    def test_mean_averages_paired_views_and_preserves_extra_frames(self) -> None:
        t_cls, t_patch = _compute_teacher_targets(
            self.teacher, self.clean_images, num_poses=2, num_views=2, pair_target="mean"
        )

        # Pose 0 views (indices 0, 1) share their averaged target
        expected_pose0_cls = 0.5 * (self.norm_cls[0] + self.norm_cls[1])
        expected_pose0_patch = 0.5 * (self.norm_patch[0] + self.norm_patch[1])
        torch.testing.assert_close(t_cls[0], t_cls[1])
        torch.testing.assert_close(t_cls[0], expected_pose0_cls)
        torch.testing.assert_close(t_patch[0], t_patch[1])
        torch.testing.assert_close(t_patch[0], expected_pose0_patch)

        # Pose 1 views (indices 2, 3) share their own averaged target
        expected_pose1_cls = 0.5 * (self.norm_cls[2] + self.norm_cls[3])
        expected_pose1_patch = 0.5 * (self.norm_patch[2] + self.norm_patch[3])
        torch.testing.assert_close(t_cls[2], t_cls[3])
        torch.testing.assert_close(t_cls[2], expected_pose1_cls)
        torch.testing.assert_close(t_patch[2], t_patch[3])
        torch.testing.assert_close(t_patch[2], expected_pose1_patch)
        self.assertFalse(torch.allclose(t_cls[0], t_cls[2]))

        # Appended extra unpaired frames (indices 4, 5) retain their individual own targets
        torch.testing.assert_close(t_cls[4:], self.norm_cls[4:])
        torch.testing.assert_close(t_patch[4:], self.norm_patch[4:])
        self.assertFalse(torch.allclose(t_cls[4], t_cls[5]))


class TestUnlabelledArray(unittest.TestCase):
    def test_loads_valid_uint8_array(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "frames.npy"
            raw = np.random.default_rng(0).integers(0, 256, size=(3, 16, 24, 3), dtype=np.uint8)
            np.save(path, raw)

            dataset = UnlabelledArray(str(path), size=(16, 24))
            self.assertEqual(len(dataset), 3)
            sample = dataset[1]
            self.assertEqual(sample.shape, (1, 3, 16, 24))
            self.assertEqual(sample.dtype, torch.uint8)
            expected = torch.from_numpy(raw[1].copy()).permute(2, 0, 1)[None]
            self.assertTrue(torch.equal(sample, expected))

    def test_rejects_wrong_shape_and_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bad_cases = [
                ("wrong_hw.npy", np.zeros((2, 16, 16, 3), dtype=np.uint8)),
                ("wrong_channels.npy", np.zeros((2, 16, 24, 4), dtype=np.uint8)),
                ("wrong_ndim.npy", np.zeros((16, 24, 3), dtype=np.uint8)),
                ("wrong_dtype.npy", np.zeros((2, 16, 24, 3), dtype=np.float32)),
            ]
            for name, arr in bad_cases:
                path = root / name
                np.save(path, arr)
                with self.subTest(case=name):
                    with self.assertRaises(ValueError):
                        UnlabelledArray(str(path), size=(16, 24))


class TestHelpers(unittest.TestCase):
    def test_build_optimizer_splits_decay_and_excludes_frozen(self) -> None:
        backbone = _DummyBackbone(dim=8)
        student = Student(backbone, teacher_dim=16)  # type: ignore[arg-type]
        opt = _build_optimizer(student, lr=1e-3, weight_decay=0.05)

        self.assertEqual(len(opt.param_groups), 2)
        decay_group, no_decay_group = opt.param_groups
        self.assertEqual(decay_group["weight_decay"], 0.05)
        self.assertEqual(no_decay_group["weight_decay"], 0.0)
        self.assertTrue(all(p.ndim >= 2 and p.requires_grad for p in decay_group["params"]))
        self.assertTrue(all(p.ndim < 2 and p.requires_grad for p in no_decay_group["params"]))

        all_ids = {id(p) for group in opt.param_groups for p in group["params"]}
        self.assertNotIn(id(backbone.frozen), all_ids)
        self.assertIn(id(student.cls_head.weight), all_ids)
        self.assertIn(id(student.cls_head.bias), all_ids)

    def test_log_step_writes_jsonl_and_prints_summary(self) -> None:
        log_buf = io.StringIO()
        stdout_buf = io.StringIO()
        record = {"step": 10, "loss": 0.123456, "lr": 1e-4}

        with contextlib.redirect_stdout(stdout_buf):
            _log_step(log_buf, record)

        parsed = json.loads(log_buf.getvalue().strip())
        self.assertEqual(parsed, record)
        self.assertEqual(stdout_buf.getvalue().strip(), "step=10 loss=0.1235 lr=0.0001")


if __name__ == "__main__":
    unittest.main()
