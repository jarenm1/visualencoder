import unittest

import torch
from torch import nn

from visenc.temporal import FIFO_FRAMES, FIFO_STRIDE, FIFO_TOKENS, MEM, MODES, PATCH, TemporalEncoder


class _TinyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, rope=None) -> torch.Tensor:
        del rope
        return tokens + 0.1 * torch.tanh(self.proj(self.norm(tokens)))


class _FakeViT(nn.Module):
    def __init__(self, embed_dim: int = 16, n_storage_tokens: int = 2, depth: int = 4):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_storage_tokens = n_storage_tokens
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=PATCH, stride=PATCH)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.storage_tokens = nn.Parameter(torch.randn(1, n_storage_tokens, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([_TinyBlock(embed_dim) for _ in range(depth)])
        self.rope_embed = None
        self.norm = nn.LayerNorm(embed_dim)

    def prepare_tokens_with_masks(self, images: torch.Tensor) -> tuple[torch.Tensor, None]:
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        batch_size = images.shape[0]
        cls = self.cls_token.expand(batch_size, -1, -1)
        storage = self.storage_tokens.expand(batch_size, -1, -1)
        return torch.cat([cls, storage, patches], dim=1), None


class _FakeBackbone(nn.Module):
    def __init__(self, embed_dim: int = 16, n_storage_tokens: int = 2, depth: int = 4):
        super().__init__()
        self.model = _FakeViT(embed_dim=embed_dim, n_storage_tokens=n_storage_tokens, depth=depth)
        self.dim = embed_dim
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False)


class TemporalEncoderTest(unittest.TestCase):
    def _make_model(self, mode: str, *, depth: int = 4, width: int = 16, heads: int = 4) -> TemporalEncoder:
        torch.manual_seed(0)
        backbone = _FakeBackbone(embed_dim=16, n_storage_tokens=2, depth=depth)
        return TemporalEncoder(backbone, mode, width=width, heads=heads, head_hidden=16)

    def test_cold_start_identity_and_zero_init_gate(self) -> None:
        torch.manual_seed(1)
        images_t0 = torch.rand(2, 3, 32, 32)
        images_t1 = torch.rand(2, 3, 32, 32)

        for mode in MODES:
            with self.subTest(mode=mode):
                model = self._make_model(mode)
                cls_fwd, patches_fwd = model(images_t0)
                prefix_t0 = model.prefix(images_t0)
                cls_cold0, patches_cold0 = model.cold(prefix_t0.unsqueeze(1))

                self.assertTrue(torch.allclose(cls_fwd, cls_cold0[:, 0], atol=1e-6))
                self.assertTrue(torch.allclose(patches_fwd, patches_cold0[:, 0], atol=1e-6))

                cls_step0, patches_step0, pred_step0, state = model.step_cached(prefix_t0, state=None)
                self.assertTrue(torch.allclose(cls_step0, cls_cold0[:, 0], atol=1e-6))
                self.assertTrue(torch.allclose(patches_step0, patches_cold0[:, 0], atol=1e-6))
                self.assertEqual(pred_step0.shape, (2, 3))

                if mode == "reset":
                    self.assertIsNone(state)
                else:
                    self.assertIsNotNone(state)
                    assert state is not None
                    self.assertEqual(state[0].shape, (2, MEM, 16))
                    self.assertEqual(state[0].dtype, torch.float32)
                    self.assertEqual(state[1], 1)

                # With zero-initialised readout gate, a warm step also matches the cold baseline.
                prefix_t1 = model.prefix(images_t1)
                cls_cold1, patches_cold1 = model.cold(prefix_t1.unsqueeze(1))
                cls_step1, patches_step1, _, _ = model.step_cached(prefix_t1, state)
                self.assertTrue(torch.allclose(cls_step1, cls_cold1[:, 0], atol=1e-6))
                self.assertTrue(torch.allclose(patches_step1, patches_cold1[:, 0], atol=1e-6))

    def test_streaming_equivalence_with_nonzero_gate(self) -> None:
        torch.manual_seed(2)
        # 2x2 patch grid => 1 cls + 2 storage + 4 patches = 7 tokens.
        features = torch.randn(2, 6, 7, 16)

        for mode in MODES:
            with self.subTest(mode=mode):
                model = self._make_model(mode)
                with torch.no_grad():
                    model.reader.gate.copy_(torch.linspace(-0.5, 0.5, model.dim))

                batched_preds = model.forward_cached(features)
                self.assertEqual(batched_preds.shape, (2, 6, 3))

                state = None
                streamed_preds = []
                for step in range(features.shape[1]):
                    _, _, pred, state = model.step_cached(features[:, step], state)
                    streamed_preds.append(pred)
                stacked_preds = torch.stack(streamed_preds, dim=1)

                self.assertTrue(torch.allclose(stacked_preds, batched_preds, atol=1e-5))
                if mode == "reset":
                    self.assertIsNone(state)
                else:
                    self.assertIsNotNone(state)
                    assert state is not None
                    self.assertEqual(state[1], 6)

    def test_strict_causality(self) -> None:
        torch.manual_seed(3)
        features = torch.randn(2, 6, 7, 16)

        for mode in MODES:
            with self.subTest(mode=mode):
                model = self._make_model(mode)
                with torch.no_grad():
                    model.reader.gate.copy_(torch.linspace(0.2, 0.8, model.dim))

                baseline = model.forward_cached(features)
                for future_step in range(1, features.shape[1]):
                    perturbed = features.clone()
                    perturbed[:, future_step] = perturbed[:, future_step] + 5.0
                    perturbed_preds = model.forward_cached(perturbed)
                    self.assertTrue(
                        torch.allclose(perturbed_preds[:, :future_step], baseline[:, :future_step], atol=1e-5)
                    )

    def test_supervised_cached_mode_support(self) -> None:
        torch.manual_seed(4)
        features = torch.randn(2, 6, 7, 16)

        for mode in ("inside", "late"):
            with self.subTest(mode=mode):
                model = self._make_model(mode)
                with torch.no_grad():
                    model.reader.gate.fill_(0.25)
                preds, incoming = model.supervised_cached(features, grid=(2, 2))
                expected_preds = model.forward_cached(features, grid=(2, 2))
                self.assertEqual(preds.shape, (2, 6, 3))
                self.assertEqual(incoming.shape, (2, 6, MEM, 16))
                self.assertTrue(torch.allclose(preds, expected_preds, atol=1e-5))
                self.assertTrue(torch.equal(incoming[:, 0], torch.zeros_like(incoming[:, 0])))
                self.assertGreater(incoming[:, 1:].abs().sum().item(), 0.0)

        for mode in ("reset", "fifo"):
            with self.subTest(mode=mode):
                model = self._make_model(mode)
                with self.assertRaises(ValueError):
                    model.supervised_cached(features, grid=(2, 2))

    def test_prefix_memory_mode_support(self) -> None:
        torch.manual_seed(5)
        features = torch.randn(2, 6, 7, 16)

        for mode in ("inside", "fifo"):
            with self.subTest(mode=mode):
                model = self._make_model(mode)
                incoming = model.prefix_memory(features)
                self.assertEqual(incoming.shape, (2, 6, MEM, 16))
                self.assertTrue(torch.equal(incoming[:, 0], torch.zeros_like(incoming[:, 0])))
                self.assertGreater(incoming[:, 1:].abs().sum().item(), 0.0)
                if mode == "inside":
                    _, sup_incoming = model.supervised_cached(features, grid=(2, 2))
                    self.assertTrue(torch.allclose(incoming, sup_incoming, atol=1e-6))
                else:
                    # FIFO writes at frames 0 and FIFO_STRIDE (3); frames 1..3 share the same incoming buffer.
                    self.assertEqual(FIFO_FRAMES * FIFO_TOKENS, MEM)
                    self.assertTrue(torch.equal(incoming[:, 1], incoming[:, FIFO_STRIDE]))

        for mode in ("reset", "late"):
            with self.subTest(mode=mode):
                model = self._make_model(mode)
                with self.assertRaises(ValueError):
                    model.prefix_memory(features)

    def test_train_keeps_backbone_frozen_and_in_eval(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                backbone = _FakeBackbone(embed_dim=16, n_storage_tokens=2, depth=4).train()
                self.assertTrue(backbone.training)
                self.assertTrue(all(param.requires_grad for param in backbone.parameters()))

                model = TemporalEncoder(backbone, mode, width=16, heads=4, head_hidden=16)
                model.train()

                self.assertTrue(model.training)
                self.assertTrue(model.reader.training)
                self.assertFalse(model.backbone.training)
                self.assertTrue(all(not param.requires_grad for param in model.backbone.parameters()))
                self.assertTrue(all(param.requires_grad for param in model.reader.parameters()))
                self.assertTrue(all(param.requires_grad for param in model.head.parameters()))

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            TemporalEncoder(_FakeBackbone(), "invalid", width=16, heads=4)

        with self.assertRaises(ValueError):
            TemporalEncoder(_FakeBackbone(), "inside", width=18, heads=4)

        with self.assertRaises(ValueError):
            TemporalEncoder(_FakeBackbone(depth=2), "inside", width=16, heads=4)

        model = self._make_model("inside")
        # 6 patches (2x3) => 1 cls + 2 storage + 6 patches = 9 tokens (non-square).
        nonsquare = torch.randn(1, 2, 9, 16)
        with self.assertRaises(ValueError):
            model.forward_cached(nonsquare)
        with self.assertRaises(ValueError):
            model.cold(nonsquare)
        with self.assertRaises(ValueError):
            model.step_cached(nonsquare[:, 0], None)
        with self.assertRaises(ValueError):
            model.forward_cached(nonsquare, grid=(2, 2))

        preds = model.forward_cached(nonsquare, grid=(2, 3))
        self.assertEqual(preds.shape, (1, 2, 3))

    def test_state_dict_keys_preserved(self) -> None:
        common = {
            "reader.ln.weight",
            "reader.ln.bias",
            "reader.q.weight",
            "reader.q.bias",
            "reader.k.weight",
            "reader.k.bias",
            "reader.v.weight",
            "reader.v.bias",
            "reader.o.weight",
            "reader.o.bias",
            "reader.gate",
            "head.net.0.weight",
            "head.net.0.bias",
            "head.net.1.weight",
            "head.net.1.bias",
            "head.net.3.weight",
            "head.net.3.bias",
        }
        writer = {
            "write.q_ln.weight",
            "write.q_ln.bias",
            "write.q.weight",
            "write.q.bias",
            "write.ln.weight",
            "write.ln.bias",
            "write.k.weight",
            "write.k.bias",
            "write.v.weight",
            "write.v.bias",
        }
        gated = {"slots", "cand.weight", "cand.bias", "gate.weight", "gate.bias"} | writer
        expected = {
            "reset": common | {"slots"},
            "fifo": common | writer | {"fifo_q"},
            "inside": common | gated,
            "late": common | gated,
        }
        for mode in MODES:
            with self.subTest(mode=mode):
                model = self._make_model(mode)
                adapter_keys = {k for k in model.state_dict() if not k.startswith("backbone.")}
                self.assertEqual(adapter_keys, expected[mode])


if __name__ == "__main__":
    unittest.main()
