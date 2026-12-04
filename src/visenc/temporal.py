"""Temporal adapter over a frozen LingBot-Vision ViT (offline pilot).

The backbone's first ``depth - 2`` blocks are frozen and run once per frame (``prefix``). The last two
blocks plus the final norm are the frozen ``tail``. A recurrent adapter reads a per-sequence memory:
before the tail for ``reset``/``fifo``/``inside``, after the tail for ``late``.

Contracts
- images: float NCHW in [0,1], H and W multiples of 16. Normalised internally with the backbone's mean/std.
- prefix features: [B,L,D] for one frame, [B,T,L,D] for a sequence, L = 1 + n_storage + P.
- grid: (h, w) patch grid of a frame, needed for RoPE in the tail. Inferred as square when omitted;
  non-square frames must pass ``grid=``.
- state: ``None`` (no history) or ``(memory [B,M,width] float32, n_frames)``. Owned by the caller; the module
  keeps no state between calls.
- Dtype: parameters are float32; features are cast to float32 and run under the caller's autocast if any.

Cold start: with no valid state the adapter is skipped, so cls/patches are exactly the frozen backbone's
output (``cold`` gives the same tokens for distillation targets). Readout gates start at zero, so the adapter
is also the identity at initialisation for every mode.

Modes
- ``reset``: memoryless control. The readout attends to 16 learned constant slots at every frame and the
  state is always ``None``. Trainable: readout + slots + prediction head.
- ``fifo``: four snapshots, spaced three input frames apart, of four pooled tokens each. Each
  snapshot uses learned pooling queries. This spans the pilot's two-second gap at 4 Hz.
- ``inside``: 16 learned gated slots (``width``) updated recurrently by cross-attention over each frame's tokens.
- ``late``: the ``inside`` memory, applied after the frozen tail on final normalised tokens.

Memory visible at frame t comes only from frames < t, so predictions do not depend on future frames.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .models import PATCH

MODES = ("reset", "fifo", "inside", "late")
MEM = 16  # memory tokens visible to the readout (16 slots / 4 frames x 4 pooled tokens / 16 constants)
FIFO_FRAMES = 4
FIFO_STRIDE = 3
FIFO_TOKENS = 4  # pooled tokens per frame

TemporalState = tuple[Tensor, int] | None


def _attend(queries: Tensor, keys: Tensor, values: Tensor, mask: Tensor | None, heads: int) -> Tensor:
    """queries [N,Lq,A], keys/values [N,Lk,A], mask [N,Lk] bool (True = attend; at least one True per row) -> [N,Lq,A]."""
    batch_size, query_len, attn_dim = queries.shape
    key_len = keys.shape[1]
    head_dim = attn_dim // heads
    q_heads = queries.reshape(batch_size, query_len, heads, head_dim).transpose(1, 2)
    k_heads = keys.reshape(batch_size, key_len, heads, head_dim).transpose(1, 2)
    v_heads = values.reshape(batch_size, key_len, heads, head_dim).transpose(1, 2)
    attn_mask = None if mask is None else mask[:, None, None, :]
    attended = F.scaled_dot_product_attention(q_heads, k_heads, v_heads, attn_mask=attn_mask)
    return attended.transpose(1, 2).reshape(batch_size, query_len, attn_dim)


class _Writer(nn.Module):
    """Queries [B,Q,width] attend over one frame's tokens [B,L,dim] -> [B,Q,width]."""

    def __init__(self, dim: int, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_ln = nn.LayerNorm(width)
        self.q = nn.Linear(width, width)
        self.ln = nn.LayerNorm(dim)
        self.k = nn.Linear(dim, width)
        self.v = nn.Linear(dim, width)

    def forward(self, queries: Tensor, tokens: Tensor) -> Tensor:
        norm_tokens = self.ln(tokens)
        projected_q = self.q(self.q_ln(queries))
        return _attend(projected_q, self.k(norm_tokens), self.v(norm_tokens), None, self.heads)


class _Reader(nn.Module):
    """Tokens [N,L,dim] attend over memory [N,M,width]; output enters through a zero-initialised gate."""

    def __init__(self, dim: int, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.o = nn.Linear(width, dim)
        self.gate = nn.Parameter(torch.zeros(dim))

    def forward(self, tokens: Tensor, memory: Tensor, valid_mask: Tensor) -> Tensor:
        projected_q = self.q(self.ln(tokens))
        attended = _attend(projected_q, self.k(memory), self.v(memory), valid_mask, self.heads)
        return tokens + self.gate * self.o(attended)


class _Head(nn.Module):
    """Trainable prediction MLP on [cls, mean patch] -> (bearing rad, range/20, confidence logit)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, cls: Tensor, patches: Tensor) -> Tensor:
        return self.net(torch.cat([cls, patches.mean(-2)], -1))


class TemporalEncoder(nn.Module):
    """Temporal wrapper over ``backbone`` (a ``visenc.models.LingBotViT``; uses ``.model``, ``.mean``, ``.std``).

    Construction freezes the backbone (``requires_grad_(False)``) and keeps it in eval mode even under ``train()``.
    """

    def __init__(self, backbone: nn.Module, mode: str, *, width: int = 256, heads: int = 4, head_hidden: int = 256):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if width % heads:
            raise ValueError(f"width {width} must be divisible by heads {heads}")
        self.mode = mode
        self.backbone = backbone.requires_grad_(False).eval()
        vit = backbone.model
        self.dim = vit.embed_dim
        self.n_storage = vit.n_storage_tokens
        self.width = width
        self.heads = heads
        if len(vit.blocks) < 3:
            raise ValueError("backbone needs at least 3 blocks to split prefix and tail")

        self._init_memory_modules(width, heads)
        self.reader = _Reader(self.dim, width, heads)
        self.head = _Head(self.dim, head_hidden)

    def _init_memory_modules(self, width: int, heads: int) -> None:
        if self.mode in ("reset", "inside", "late"):
            self.slots = nn.Parameter(torch.randn(MEM, width) * 0.02)
        if self.mode in ("inside", "late"):
            self.write = _Writer(self.dim, width, heads)
            self.cand = nn.Linear(width, width)
            self.gate = nn.Linear(2 * width, width)
            nn.init.constant_(self.gate.bias, -1.0)
        elif self.mode == "fifo":
            self.write = _Writer(self.dim, width, heads)
            self.fifo_q = nn.Parameter(torch.randn(FIFO_TOKENS, width) * 0.02)

    def train(self, mode: bool = True) -> "TemporalEncoder":
        super().train(mode)
        self.backbone.eval()  # no dropout / RoPE coordinate augmentation in the frozen backbone
        return self

    # ----- frozen backbone pieces -----

    @property
    def _vit(self) -> nn.Module:
        return self.backbone.model

    @property
    def _device(self) -> torch.device:
        return self.reader.q.weight.device

    @property
    def _dtype(self) -> torch.dtype:
        return self.reader.q.weight.dtype

    def _rope(self, grid_h: int, grid_w: int):
        rope = self._vit.rope_embed
        return None if rope is None else rope(H=grid_h, W=grid_w)

    def _tail(self, tokens: Tensor, rope) -> Tensor:
        for block in self._vit.blocks[-2:]:
            tokens = block(tokens, rope)
        return self._vit.norm(tokens)

    def _split_tokens(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        return tokens[..., 0, :], tokens[..., 1 + self.n_storage :, :]

    def _grid(self, token_len: int, grid: tuple[int, int] | None) -> tuple[int, int]:
        num_patches = token_len - 1 - self.n_storage
        if grid is None:
            side = math.isqrt(num_patches)
            if side * side != num_patches:
                raise ValueError(f"{num_patches} patch tokens is not square; pass grid=(h, w)")
            return side, side
        if grid[0] * grid[1] != num_patches:
            raise ValueError(f"grid {grid} does not match {num_patches} patch tokens")
        return grid

    @torch.no_grad()
    def prefix(self, images: Tensor) -> Tensor:
        """images float [B,3,H,W] in [0,1] -> frozen prefix tokens [B,L,D] (blocks[:-2] applied, pre-norm)."""
        grid_h, grid_w = images.shape[-2] // PATCH, images.shape[-1] // PATCH
        tokens, _ = self._vit.prepare_tokens_with_masks((images - self.backbone.mean) / self.backbone.std)
        rope = self._rope(grid_h, grid_w)
        for block in self._vit.blocks[:-2]:
            tokens = block(tokens, rope)
        return tokens

    @torch.no_grad()
    def cold(self, features: Tensor, *, grid: tuple[int, int] | None = None) -> tuple[Tensor, Tensor]:
        """Unadapted backbone tokens for prefix features [B,T,L,D] -> (cls [B,T,D], patches [B,T,P,D]).

        Use as the reconstruction target for the adapted tokens returned by ``step_cached``."""
        batch_size, seq_len, token_len, embed_dim = features.shape
        grid_h, grid_w = self._grid(token_len, grid)
        tokens = self._tail(features.flatten(0, 1).to(self._dtype), self._rope(grid_h, grid_w))
        return self._split_tokens(tokens.reshape(batch_size, seq_len, token_len, embed_dim))

    @torch.no_grad()
    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Conventional cold-start encoder: images [B,3,H,W] in [0,1] -> (cls [B,D], patches [B,P,D]).

        Identical to the frozen backbone's ``forward_features`` (no adapter, no state)."""
        grid_h, grid_w = images.shape[-2] // PATCH, images.shape[-1] // PATCH
        tokens = self._tail(self.prefix(images), self._rope(grid_h, grid_w))
        return self._split_tokens(tokens)

    # ----- recurrent memory -----

    def _read_fifo(self, memory: Tensor, frame_count: int) -> tuple[Tensor, Tensor]:
        snapshot_count = min(FIFO_FRAMES, (frame_count + FIFO_STRIDE - 1) // FIFO_STRIDE)
        valid_mask = torch.arange(MEM, device=memory.device) >= MEM - FIFO_TOKENS * snapshot_count
        return memory, valid_mask

    def _read(self, state: TemporalState, batch_size: int) -> tuple[Tensor, Tensor] | None:
        """(memory [B,MEM,width], valid mask [MEM]) visible to the next frame; None when no history exists."""
        if self.mode == "reset":
            valid_all = torch.ones(MEM, dtype=torch.bool, device=self._device)
            return self.slots.unsqueeze(0).expand(batch_size, -1, -1), valid_all
        if state is None:
            return None
        memory, frame_count = state
        if self.mode == "fifo":
            return self._read_fifo(memory, frame_count)
        valid_all = torch.ones(MEM, dtype=torch.bool, device=self._device)
        return memory, valid_all

    def _advance_fifo(self, state: TemporalState, tokens: Tensor, batch_size: int) -> tuple[Tensor, int]:
        if state is None:
            history, frame_count = tokens.new_zeros(batch_size, MEM, self.width, dtype=torch.float32), 0
        else:
            history, frame_count = state
        if frame_count % FIFO_STRIDE != 0:
            return history, frame_count + 1
        queries = self.fifo_q.unsqueeze(0).expand(batch_size, -1, -1)
        pooled = self.write(queries, tokens)
        return torch.cat([history[:, FIFO_TOKENS:], pooled.float()], dim=1), frame_count + 1

    def _advance_gated_slots(self, state: TemporalState, tokens: Tensor, batch_size: int) -> tuple[Tensor, int]:
        if state is None:
            slots, frame_count = self.slots.unsqueeze(0).expand(batch_size, -1, -1), 0
        else:
            slots, frame_count = state
        attended = self.write(slots, tokens)
        candidate = torch.tanh(self.cand(attended))
        update_gate = torch.sigmoid(self.gate(torch.cat([slots, candidate], dim=-1)))
        updated_slots = ((1 - update_gate) * slots + update_gate * candidate).float()
        return updated_slots, frame_count + 1

    def _advance(self, state: TemporalState, tokens: Tensor, batch_size: int) -> TemporalState:
        """Fold one frame's tokens [B,L,D] into the state. Depends on frozen-prefix tokens only."""
        if self.mode == "reset":
            return None
        if self.mode == "fifo":
            return self._advance_fifo(state, tokens, batch_size)
        return self._advance_gated_slots(state, tokens, batch_size)

    def _apply_readout(self, tokens: Tensor, reads: list[tuple[Tensor, Tensor] | None]) -> Tensor:
        """Apply cross-attention readout on frames with available memory; cold-start frames pass through."""
        batch_size, seq_len, token_len, embed_dim = tokens.shape
        start = next((idx for idx, read in enumerate(reads) if read is not None), seq_len)
        if start == seq_len:
            return tokens
        active_steps = seq_len - start
        active_reads = [read for read in reads[start:] if read is not None]
        memory = torch.stack([read[0] for read in active_reads], dim=1).flatten(0, 1)
        valid_mask = (
            torch.stack([read[1] for read in active_reads])
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
            .reshape(batch_size * active_steps, MEM)
        )
        adapted_tokens = self.reader(tokens[:, start:].flatten(0, 1), memory, valid_mask).reshape(
            batch_size, active_steps, token_len, embed_dim
        )
        if start == 0:
            return adapted_tokens
        return torch.cat([tokens[:, :start], adapted_tokens], dim=1)

    def _run(
        self,
        features: Tensor,
        state: TemporalState,
        grid: tuple[int, int] | None,
        incoming: list[Tensor] | None = None,
    ) -> tuple[Tensor, TemporalState]:
        """features [B,T,L,D] -> final tokens [B,T,L,D], state after the T frames."""
        batch_size, seq_len, token_len, embed_dim = features.shape
        grid_h, grid_w = self._grid(token_len, grid)
        rope = self._rope(grid_h, grid_w)
        features = features.to(self._dtype)
        if self.mode == "late":
            with torch.no_grad():
                source_tokens = self._tail(features.flatten(0, 1), rope).reshape(
                    batch_size, seq_len, token_len, embed_dim
                )
        else:
            source_tokens = features

        # Recurrence first (cheap): memory seen at frame t is the state after frames < t.
        reads: list[tuple[Tensor, Tensor] | None] = []
        for step in range(seq_len):
            reads.append(self._read(state, batch_size))
            if incoming is not None:
                incoming.append(
                    torch.zeros_like(self.slots).expand(batch_size, -1, -1) if state is None else state[0]
                )
            state = self._advance(state, source_tokens[:, step], batch_size)

        adapted_tokens = self._apply_readout(source_tokens, reads)
        if self.mode == "late":
            return adapted_tokens, state
        final_tokens = self._tail(adapted_tokens.flatten(0, 1), rope).reshape(
            batch_size, seq_len, token_len, embed_dim
        )
        return final_tokens, state

    def _sequence(
        self, features: Tensor, state: TemporalState, grid: tuple[int, int] | None
    ) -> tuple[Tensor, Tensor, Tensor, TemporalState]:
        tokens, state = self._run(features, state, grid)
        cls, patches = self._split_tokens(tokens)
        return cls, patches, self.head(cls, patches), state

    def forward_cached(self, features: Tensor, *, grid: tuple[int, int] | None = None) -> Tensor:
        """Prefix features [B,T,L,D] of one sequence from cold start -> prediction [B,T,3].

        Channels: bearing (radians, raw), range/20 (raw), confidence (logit)."""
        return self._sequence(features, None, grid)[2]

    def supervised_cached(self, features: Tensor, *, grid: tuple[int, int]) -> tuple[Tensor, Tensor]:
        """Predictions and incoming recurrent slots at every frame, for auxiliary supervision."""
        if self.mode not in ("inside", "late"):
            raise ValueError("slot supervision requires recurrent state")
        incoming: list[Tensor] = []
        tokens, _ = self._run(features, None, grid, incoming)
        cls, patches = self._split_tokens(tokens)
        return self.head(cls, patches), torch.stack(incoming, dim=1)

    def prefix_memory(self, features: Tensor) -> Tensor:
        """Incoming state [B,T,16,width] without the visual readout, for inside and FIFO modes."""
        if self.mode not in ("inside", "fifo"):
            raise ValueError("prefix_memory requires a prefix-based writer")
        features = features.to(self._dtype)
        state: TemporalState = None
        incoming: list[Tensor] = []
        for frame in features.unbind(dim=1):
            batch_size = len(frame)
            incoming.append(frame.new_zeros(batch_size, MEM, self.width) if state is None else state[0])
            state = self._advance(state, frame, batch_size)
        return torch.stack(incoming, dim=1)

    def step_cached(
        self, features: Tensor, state: TemporalState, *, grid: tuple[int, int] | None = None
    ) -> tuple[Tensor, Tensor, Tensor, TemporalState]:
        """One frame: prefix features [B,L,D], state None (cold) or the previous returned state.

        Returns (cls [B,D], patches [B,P,D], prediction [B,3], state). Pass ``state=None`` to start a sequence.
        ``reset`` always returns ``None``."""
        cls, patches, pred, state = self._sequence(features.unsqueeze(1), state, grid)
        return cls[:, 0], patches[:, 0], pred[:, 0], state
