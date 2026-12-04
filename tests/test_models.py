"""CPU unit tests for visenc.models."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from visenc import models
from visenc.models import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PATCH,
    Backbone,
    Encoder,
    HFViT,
    LingBotViT,
    Pixels,
    Student,
    Upsampled,
    load_encoder,
    load_student,
    save_backbone,
)


class _ConstantEncoder(Encoder):
    def __init__(self, dim: int = 4, autocast: bool = True):
        super().__init__()
        self.dim = dim
        self.autocast = autocast

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, height, width = images.shape
        num_patches = (height // PATCH) * (width // PATCH)
        cls_token = torch.ones(batch, self.dim, dtype=images.dtype)
        patches = torch.arange(num_patches, dtype=images.dtype).view(1, num_patches, 1).expand(batch, -1, self.dim)
        return cls_token, patches


class _FakeHFModel(nn.Module):
    def __init__(self, hidden_size: int = 8, patch_size: int = PATCH, num_register_tokens: int = 2):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            patch_size=patch_size,
            num_register_tokens=num_register_tokens,
        )
        self.last_pixel_values: torch.Tensor | None = None
        self.saved_to: Path | None = None

    def forward(self, pixel_values: torch.Tensor):
        self.last_pixel_values = pixel_values
        batch, _, height, width = pixel_values.shape
        num_patches = (height // PATCH) * (width // PATCH)
        dim = self.config.hidden_size
        cls_token = torch.full((batch, 1, dim), 1.0, dtype=pixel_values.dtype)
        registers = torch.full((batch, self.config.num_register_tokens, dim), 2.0, dtype=pixel_values.dtype)
        patches = torch.full((batch, num_patches, dim), 3.0, dtype=pixel_values.dtype)
        tokens = torch.cat([cls_token, registers, patches], dim=1)
        return SimpleNamespace(last_hidden_state=tokens)

    def save_pretrained(self, path: Path) -> None:
        self.saved_to = Path(path)


class _FakeLingBotModel(nn.Module):
    def __init__(self, embed_dim: int = 12):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj = nn.Linear(3, embed_dim)
        self.last_input: torch.Tensor | None = None

    def forward_features(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        self.last_input = images
        batch, _, height, width = images.shape
        num_patches = (height // PATCH) * (width // PATCH)
        cls_token = torch.zeros(batch, self.embed_dim, dtype=images.dtype)
        patches = torch.ones(batch, num_patches, self.embed_dim, dtype=images.dtype)
        return {"x_norm_clstoken": cls_token, "x_norm_patchtokens": patches}


class _RandomLinearBackbone(Backbone):
    def __init__(self):
        super().__init__()
        self.dim = 4
        self.layer = nn.Linear(4, 4)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError


class TestPixels(unittest.TestCase):
    def test_output_shapes_and_dim(self):
        encoder = Pixels()
        self.assertEqual(encoder.dim, 3 * PATCH * PATCH)
        self.assertTrue(encoder.autocast)

        images = torch.rand(2, 3, 240, 320)
        cls_token, patches = encoder(images)

        expected_grid = (240 // PATCH) * (320 // PATCH)
        self.assertEqual(cls_token.shape, (2, 3 * expected_grid))
        self.assertEqual(patches.shape, (2, expected_grid, encoder.dim))


class TestUpsampled(unittest.TestCase):
    def test_pools_patches_back_to_16px_grid(self):
        inner = _ConstantEncoder(dim=6, autocast=True)
        encoder = Upsampled(inner, factor=2)
        self.assertEqual(encoder.dim, 6)

        images = torch.rand(2, 3, 48, 64)
        cls_token, patches = encoder(images)
        self.assertEqual(cls_token.shape, (2, 6))
        self.assertEqual(patches.shape, (2, (48 // PATCH) * (64 // PATCH), 6))

    def test_propagates_autocast(self):
        self.assertTrue(Upsampled(_ConstantEncoder(autocast=True)).autocast)
        self.assertFalse(Upsampled(_ConstantEncoder(autocast=False)).autocast)

    def test_rejects_non_multiple_of_patch_size(self):
        encoder = Upsampled(_ConstantEncoder(), factor=2)
        with self.assertRaises(ValueError):
            encoder(torch.rand(1, 3, 30, 32))
        with self.assertRaises(ValueError):
            encoder(torch.rand(1, 3, 32, 30))


class TestHFViT(unittest.TestCase):
    def test_normalization_slicing_and_save_delegation(self):
        fake = _FakeHFModel(hidden_size=8, patch_size=PATCH, num_register_tokens=2)
        vit = HFViT(fake)

        self.assertIsInstance(vit, Backbone)
        self.assertEqual(vit.dim, 8)
        self.assertEqual(vit.num_registers, 2)
        self.assertTrue(vit.autocast)
        self.assertNotIn("mean", vit.state_dict())
        self.assertNotIn("std", vit.state_dict())

        images = torch.rand(2, 3, 32, 48)
        cls_token, patches = vit(images)

        expected_mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        expected_std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        assert fake.last_pixel_values is not None
        torch.testing.assert_close(fake.last_pixel_values, (images - expected_mean) / expected_std)

        self.assertEqual(cls_token.shape, (2, 8))
        self.assertEqual(patches.shape, (2, 6, 8))
        torch.testing.assert_close(cls_token, torch.full((2, 8), 1.0))
        torch.testing.assert_close(patches, torch.full((2, 6, 8), 3.0))

        target = Path("/tmp/test-hf-save")
        save_backbone(vit, target)
        self.assertEqual(fake.saved_to, target)

    def test_rejects_non_16_patch_size(self):
        with self.assertRaises(ValueError):
            HFViT(_FakeHFModel(patch_size=14))


class TestLingBotViT(unittest.TestCase):
    def test_normalization_outputs_and_save(self):
        fake = _FakeLingBotModel(embed_dim=12)
        vit = LingBotViT(fake, variant="small")

        self.assertIsInstance(vit, Backbone)
        self.assertEqual(vit.dim, 12)
        self.assertEqual(vit.variant, "small")
        self.assertTrue(vit.autocast)
        self.assertNotIn("mean", vit.state_dict())
        self.assertNotIn("std", vit.state_dict())

        images = torch.rand(2, 3, 32, 32)
        cls_token, patches = vit(images)

        expected_mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        expected_std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        assert fake.last_input is not None
        torch.testing.assert_close(fake.last_input, (images - expected_mean) / expected_std)
        self.assertEqual(cls_token.shape, (2, 12))
        self.assertEqual(patches.shape, (2, 4, 12))

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "student"
            save_backbone(vit, out)
            self.assertTrue((out / "model.pt").exists())
            self.assertEqual(json.loads((out / "lingbot.json").read_text()), {"variant": "small"})


class TestStudent(unittest.TestCase):
    def test_projects_backbone_tokens_to_teacher_dim(self):
        backbone = HFViT(_FakeHFModel(hidden_size=8, num_register_tokens=1))
        student = Student(backbone, teacher_dim=16)

        cls_token, patches = student(torch.rand(2, 3, 32, 48))
        self.assertEqual(cls_token.shape, (2, 16))
        self.assertEqual(patches.shape, (2, 6, 16))


class TestLoadSpecAndRngIsolation(unittest.TestCase):
    def test_load_encoder_pixels_and_up2_pixels(self):
        pixels = load_encoder("pixels")
        self.assertIsInstance(pixels, Pixels)

        up = load_encoder("up2:pixels")
        self.assertIsInstance(up, Upsampled)
        self.assertIsInstance(up.inner, Pixels)
        self.assertEqual(up.factor, 2)

    def test_load_encoder_invalid_and_empty_specs(self):
        for bad_spec in ("unknown:foo", "unknown", "hf:", "run:", "up2:", "pixels:extra", ""):
            with self.subTest(spec=bad_spec):
                with self.assertRaises(ValueError):
                    load_encoder(bad_spec)

    def test_load_student_invalid_specs(self):
        for bad_spec in ("pixels", "random:foo", "run:runs/x", "hf:", "lingbot:"):
            with self.subTest(spec=bad_spec):
                with self.assertRaises(ValueError):
                    load_student(bad_spec, "pretrained")

        with self.assertRaises(ValueError):
            load_student("hf:foo", "invalid")

    def test_load_student_delegates_to_load_backbone(self):
        sentinel = _RandomLinearBackbone()
        with patch.object(models, "_load_backbone", return_value=sentinel) as mock_load:
            self.assertIs(load_student("hf:foo", "pretrained"), sentinel)
            mock_load.assert_called_once_with("hf", "foo", pretrained=True)

        with patch.object(models, "_load_backbone", return_value=sentinel) as mock_load:
            self.assertIs(load_student("lingbot:small", "random"), sentinel)
            mock_load.assert_called_once_with("lingbot", "small", pretrained=False)

    def test_random_encoder_is_deterministic_and_does_not_mutate_caller_rng(self):
        def fake_load_backbone(kind: str, arg: str, *, pretrained: bool) -> Backbone:
            self.assertEqual(kind, "hf")
            self.assertEqual(arg, "foo")
            self.assertFalse(pretrained)
            return _RandomLinearBackbone()

        torch.manual_seed(12345)
        expected_caller_draw = torch.rand(4)

        with patch.object(models, "_load_backbone", side_effect=fake_load_backbone):
            torch.manual_seed(12345)
            enc1 = load_encoder("random:foo")
            caller_draw_after = torch.rand(4)
            enc2 = load_encoder("random:foo")

        self.assertIsInstance(enc1, _RandomLinearBackbone)
        self.assertIsInstance(enc2, _RandomLinearBackbone)
        assert isinstance(enc1, _RandomLinearBackbone)
        assert isinstance(enc2, _RandomLinearBackbone)
        torch.testing.assert_close(enc1.layer.weight, enc2.layer.weight)
        torch.testing.assert_close(enc1.layer.bias, enc2.layer.bias)
        torch.testing.assert_close(caller_draw_after, expected_caller_draw)

    def test_lingbot_random_encoder_is_deterministic_and_does_not_mutate_caller_rng(self):
        def fake_load_backbone(kind: str, arg: str, *, pretrained: bool) -> Backbone:
            self.assertEqual(kind, "lingbot")
            self.assertEqual(arg, "small")
            self.assertFalse(pretrained)
            return _RandomLinearBackbone()

        torch.manual_seed(54321)
        expected_caller_draw = torch.rand(4)

        with patch.object(models, "_load_backbone", side_effect=fake_load_backbone):
            torch.manual_seed(54321)
            enc1 = load_encoder("lingbot-random:small")
            caller_draw_after = torch.rand(4)
            enc2 = load_encoder("lingbot-random:small")

        self.assertIsInstance(enc1, _RandomLinearBackbone)
        self.assertIsInstance(enc2, _RandomLinearBackbone)
        assert isinstance(enc1, _RandomLinearBackbone)
        assert isinstance(enc2, _RandomLinearBackbone)
        torch.testing.assert_close(enc1.layer.weight, enc2.layer.weight)
        torch.testing.assert_close(enc1.layer.bias, enc2.layer.bias)
        torch.testing.assert_close(caller_draw_after, expected_caller_draw)


if __name__ == "__main__":
    unittest.main()
