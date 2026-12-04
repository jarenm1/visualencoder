"""Perception post-training on mined policy failures, and the matching confusion probe.

post-train: fine-tune a distilled student (`visenc distill` run) and the policy's TargetSaliency
head on mined frames (``sim_rl.mine``), sampling failures and correct frames equally. The
saliency loss is the policy's own box-region soft cross-entropy. A cosine distillation term to
the frozen teacher, through the student's original projection heads (frozen), on unlabelled real
frames (UAVid train) and simulator renders anchors the general features against forgetting.
Goals are re-encoded from stored goal-crop images by the encoder being trained.

confusion-probe: the paper comparison. Each frozen encoder gets a fresh TargetSaliency trained on
the same mined training frames (identical seed and schedule), scored on held-out mined frames.

Metrics (both): ``visible_on_target`` = peak patch on the target among frames where it is visible;
``absent_correct`` = P(in view) < 0.5 among frames where it is not; ``score`` = their mean. The
held-out sets keep every sampled observation (unbiased); ``*_failed`` restricts to observations the
mining policy got wrong, which is biased against the mining encoder by construction.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from visenc.distill import cosine_loss
from visenc.evaluate import sample_name
from visenc.models import load_encoder

from .artifacts import emit, sha256
from .checkpoints import load_checkpoint
from .finetune import (BACKBONE_WEIGHT_DECAY, GRAD_CLIP, HEAD_WEIGHT_DECAY, LOG_EVERY, SALIENCY_GRID, anchor_batch,
                       image_array, last_block_modules, log_line, open_student, save_student, warmup_cosine)
from .model import GOAL_POOL, PatchMatchSaliency, TargetSaliency, goal_tokens, saliency_loss, saliency_targets

TOKEN_CHUNK = 128
PROBE_WEIGHT_DECAY = 1e-4
CONFUSION_EVAL_BATCH = 256

# Tally slots: frame counts and correct counts over all observations, then over the mining policy's failures.
VISIBLE_FRAMES, VISIBLE_ON_TARGET, ABSENT_FRAMES, ABSENT_CORRECT = 0, 1, 2, 3
FAILED_VISIBLE_FRAMES, FAILED_VISIBLE_ON_TARGET, FAILED_ABSENT_FRAMES, FAILED_ABSENT_CORRECT = 4, 5, 6, 7
TALLY_SLOTS = 8


class Mined:
    """One mined split held in host memory; batches are moved to the GPU on demand."""

    def __init__(self, path: Path, limit: int | None = None):
        load = lambda name: torch.from_numpy(np.load(path / f"{name}.npy"))
        self.images, self.privileged, self.kind = load("images"), load("privileged").float(), load("kind")
        self.goal_index, self.goal_images = load("goal_index"), load("goal_images")
        if limit is not None and limit < len(self.kind):
            keep = torch.randperm(len(self.kind), generator=torch.Generator().manual_seed(0))[:limit].sort().values
            self.images, self.privileged = self.images[keep], self.privileged[keep]
            self.kind, self.goal_index = self.kind[keep], self.goal_index[keep]

    def __len__(self):
        return len(self.kind)

    def batch(self, ids, device):
        frames = self.images[ids].to(device, non_blocking=True).float().div_(255)
        goals = self.goal_images[self.goal_index[ids]].to(device, non_blocking=True).float().div_(255)
        return frames, goals, self.privileged[ids].to(device)


def encode(backbone, images):
    """Same normalization as FrozenFeatures.encode: layer-normed CLS and patch tokens (float)."""
    cls, patches = backbone(images)
    return F.layer_norm(cls.float(), (cls.shape[-1],)), F.layer_norm(patches.float(), (patches.shape[-1],))


def goal_embedding(backbone, goals):
    cls, patches = encode(backbone, goals)
    return torch.cat((cls, patches.mean(1)), dim=-1)


def frame_outcomes(logits, privileged):
    """Per frame: target visible, peak patch on the target, P(in view) < 0.5 (bool [N] each)."""
    _, visible, on_target = saliency_targets(privileged, *SALIENCY_GRID)
    hit = on_target.gather(1, logits[:, :-1].argmax(-1, keepdim=True)).squeeze(-1)
    absent_ok = logits.softmax(-1)[:, -1] > 0.5
    return visible, hit, absent_ok


def _fraction(hits, total):
    return hits / total if total else None


class Tally:
    """Running counts for the saliency metrics; one host read at the end."""

    def __init__(self, device):
        self.counts = torch.zeros(TALLY_SLOTS, device=device)

    @torch.no_grad()
    def add(self, logits, privileged, failed):
        visible, hit, absent_ok = frame_outcomes(logits, privileged)
        rows = torch.stack((visible, visible & hit, ~visible, ~visible & absent_ok,
                            visible & failed, visible & failed & hit, ~visible & failed,
                            ~visible & failed & absent_ok)).float().sum(-1)
        self.counts += rows

    def result(self):
        c = self.counts.tolist()
        out = {"visible_frames": int(c[VISIBLE_FRAMES]),
               "visible_on_target": _fraction(c[VISIBLE_ON_TARGET], c[VISIBLE_FRAMES]),
               "absent_frames": int(c[ABSENT_FRAMES]),
               "absent_correct": _fraction(c[ABSENT_CORRECT], c[ABSENT_FRAMES]),
               "visible_failed_frames": int(c[FAILED_VISIBLE_FRAMES]),
               "visible_on_target_failed": _fraction(c[FAILED_VISIBLE_ON_TARGET], c[FAILED_VISIBLE_FRAMES]),
               "absent_failed_frames": int(c[FAILED_ABSENT_FRAMES]),
               "absent_correct_failed": _fraction(c[FAILED_ABSENT_CORRECT], c[FAILED_ABSENT_FRAMES])}
        parts = [out["visible_on_target"], out["absent_correct"]]
        out["score"] = sum(parts) / 2 if None not in parts else None
        return out


@torch.no_grad()
def evaluate(backbone, saliency, data, device, batch_size=64):
    tally = Tally(device)
    for begin in range(0, len(data), batch_size):
        ids = torch.arange(begin, min(begin + batch_size, len(data)))
        frames, goals, privileged = data.batch(ids, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cls, tokens = encode(backbone, frames)
            goal = goal_embedding(backbone, goals)
        _, logits = saliency(goal.float(), cls, tokens)
        tally.add(logits.float(), privileged, data.kind[ids].to(device) > 0)
    return tally.result()


def load_policy_saliency(path, token_dim, goal_dim, allow_task_transfer):
    saved = load_checkpoint(path, for_task_transfer=allow_task_transfer)
    saliency = TargetSaliency(token_dim, goal_dim, *SALIENCY_GRID)
    state = {key.removeprefix("attention."): value for key, value in saved["model"].items()
             if key.startswith("attention.")}
    saliency.load_state_dict(state)
    return saliency, saved["metadata"]


def check_policy_encoder(policy_meta, base):
    if Path(policy_meta["encoder"].removeprefix("run:")).resolve() != base.resolve():
        raise ValueError(f"policy saliency head was trained on {policy_meta['encoder']}, not {base}")


def sample_training_ids(failed, correct, batch_size):
    """Half frames the mining policy got wrong, half it got right, each drawn uniformly from its pool."""
    half = batch_size // 2
    return torch.cat((failed[torch.randint(len(failed), (half,))],
                      correct[torch.randint(len(correct), (batch_size - half,))]))


def training_loss(student, saliency, teacher, frames, goals, privileged, anchors, anchor_weight):
    """Saliency loss on the mined batch plus cosine distillation on the anchors.
    Returns (total loss, saliency loss, anchor loss, train patch accuracy)."""
    backbone = student.backbone
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cls, tokens = encode(backbone, frames)
        goal = goal_embedding(backbone, goals)
        with torch.no_grad():
            t_cls, t_patch = teacher(anchors)
            t_cls, t_patch = F.normalize(t_cls.float(), dim=-1), F.normalize(t_patch.float(), dim=-1)
        s_cls, s_patch = student(anchors)
    _, logits = saliency(goal.float(), cls, tokens)
    loss_saliency, accuracy = saliency_loss(logits.float(), privileged, *SALIENCY_GRID)
    loss_anchor = cosine_loss(s_cls, t_cls) + cosine_loss(s_patch, t_patch)
    return loss_saliency + anchor_weight * loss_anchor, loss_saliency, loss_anchor, accuracy


def make_optimizer(saliency, backbone_params, args):
    groups = [{"params": list(saliency.parameters()), "lr": args.head_lr, "weight_decay": HEAD_WEIGHT_DECAY}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": args.lr, "weight_decay": BACKBONE_WEIGHT_DECAY})
    return torch.optim.AdamW(groups)


def validate(student, saliency, validation, device, step):
    """Held-out metrics with both networks in eval mode; training mode is restored afterwards."""
    student.eval()
    saliency.eval()
    result = evaluate(student.backbone, saliency, validation, device)
    student.train()
    saliency.train()
    return {"step": step, **result}


def post_train(args):
    torch.manual_seed(args.seed)
    generator = np.random.default_rng(args.seed)
    device = torch.device("cuda:0")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    base = args.base
    student = open_student(base, device)
    backbone = student.backbone
    # Only the last blocks and the final norm adapt (nothing with --train-blocks 0: head-only ablation);
    # earlier features and the projection heads stay fixed.
    trainable = last_block_modules(backbone, args.train_blocks) if args.train_blocks else []
    for module in trainable:
        module.requires_grad_(True)
    saliency, policy_meta = load_policy_saliency(args.policy, backbone.dim, 2 * backbone.dim,
                                                 args.allow_task_transfer)
    check_policy_encoder(policy_meta, base)
    saliency = saliency.to(device)
    teacher = load_encoder(args.teacher).to(device).eval().requires_grad_(False)

    train = Mined(args.mined / "train")
    validation = Mined(args.held_out / "validation")
    real = image_array(args.real)
    sim = image_array(args.sim)
    failed = (train.kind > 0).nonzero().squeeze(-1)
    correct = (train.kind == 0).nonzero().squeeze(-1)

    backbone_params = [p for module in trainable for p in module.parameters()]
    optimizer = make_optimizer(saliency, backbone_params, args)
    base_lrs = [group["lr"] for group in optimizer.param_groups]

    log = (out / "log.jsonl").open("w")
    first = validate(student, saliency, validation, device, 0)
    log_line(log, {"validation": first})
    best = first
    save(student, saliency, out)
    started = time.perf_counter()
    for step in range(args.steps):
        warmup_cosine(optimizer, base_lrs, step, args.warmup, args.steps)
        ids = sample_training_ids(failed, correct, args.batch_size)
        frames, goals, privileged = train.batch(ids, device)
        anchors = torch.cat((anchor_batch(real, args.real_batch, generator, device),
                             anchor_batch(sim, args.sim_batch, generator, device)))
        loss, loss_saliency, loss_anchor, accuracy = training_loss(student, saliency, teacher, frames, goals,
                                                                   privileged, anchors, args.anchor_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(backbone_params + list(saliency.parameters()), GRAD_CLIP)
        optimizer.step()
        if step % LOG_EVERY == 0:
            log_line(log, {"step": step, "loss_saliency": loss_saliency.item(), "loss_anchor": loss_anchor.item(),
                           "train_patch_accuracy": accuracy.item(), "seconds": time.perf_counter() - started,
                           "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30})
        if (step + 1) % args.validate_every == 0 or step + 1 == args.steps:
            result = validate(student, saliency, validation, device, step + 1)
            log_line(log, {"validation": result})
            if result["score"] > best["score"]:
                best = result
                save(student, saliency, out)
    log.close()
    emit({"base": str(base), "policy": str(args.policy), "policy_sha256": sha256(args.policy),
          "teacher": args.teacher, "initial_validation": first, "best_validation": best}, out / "summary.json")


def save(student, saliency, out):
    save_student(student, out)
    torch.save(saliency.state_dict(), out / "saliency.pt")


@torch.no_grad()
def encode_all(encoder, data, device):
    """Frozen encoder pass on the GPU: cls float [N,D], tokens bf16 [N,P,D], and per unique goal crop
    a goal vector float [U,2D] and goal tokens bf16 [U,1+K,D]; rows map through ``data.goal_index``."""
    cls_all = tokens_all = None
    for begin in range(0, len(data), TOKEN_CHUNK):
        ids = torch.arange(begin, min(begin + TOKEN_CHUNK, len(data)))
        frames = data.images[ids].to(device).float().div_(255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cls, tokens = encode(encoder, frames)
        if tokens_all is None:   # preallocate: concatenating chunks would double peak memory (ViT-L)
            cls_all = torch.empty((len(data), cls.shape[-1]), device=device)
            tokens_all = torch.empty((len(data), *tokens.shape[1:]), dtype=torch.bfloat16, device=device)
        cls_all[begin:begin + len(ids)] = cls.float()
        tokens_all[begin:begin + len(ids)] = tokens.to(torch.bfloat16)
    vectors, matches = [], []
    for begin in range(0, len(data.goal_images), TOKEN_CHUNK):
        goals = data.goal_images[begin:begin + TOKEN_CHUNK].to(device).float().div_(255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cls, patches = encode(encoder, goals)
        vectors.append(torch.cat((cls, patches.mean(1)), dim=-1).float())
        matches.append(goal_tokens(cls, patches, *SALIENCY_GRID).to(torch.bfloat16))
    return cls_all, tokens_all, torch.cat(vectors), torch.cat(matches)


@dataclass
class EncodedFrames:
    """Frozen-encoder outputs for one mined split; see ``encode_all``."""
    cls: torch.Tensor
    tokens: torch.Tensor
    vectors: torch.Tensor
    matches: torch.Tensor


def fit_saliency_head(head, dim, encoded, goal_index, privileged, args, device):
    """A fresh saliency head of the given kind trained on the mined training split. The seed and
    schedule are shared by every encoder, so only the encoder differs."""
    torch.manual_seed(args.seed)
    saliency = (TargetSaliency(dim, 2 * dim, *SALIENCY_GRID) if head == "global" else PatchMatchSaliency(dim, *SALIENCY_GRID)).to(device)
    optimizer = torch.optim.Adam(saliency.parameters(), lr=args.learning_rate, weight_decay=PROBE_WEIGHT_DECAY)
    order_generator = torch.Generator(device=device).manual_seed(args.seed)
    for _ in range(args.epochs):
        order = torch.randperm(len(goal_index), device=device, generator=order_generator)
        for begin in range(0, len(goal_index), args.batch_size):
            ids = order[begin:begin + args.batch_size]
            goal = encoded.vectors[goal_index[ids]] if head == "global" else encoded.matches[goal_index[ids]]
            _, logits = saliency(goal, encoded.cls[ids], encoded.tokens[ids])
            loss, _ = saliency_loss(logits, privileged[ids], *SALIENCY_GRID)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return saliency


def score_head(head, saliency, encoded, test_goal, test, device):
    """Held-out tally plus per-frame outcome arrays (see ``write_samples``) for one trained head."""
    tally = Tally(device)
    frames, peaks, in_view = [], [], []
    with torch.no_grad():
        for begin in range(0, len(test), CONFUSION_EVAL_BATCH):
            ids = torch.arange(begin, min(begin + CONFUSION_EVAL_BATCH, len(test)), device=device)
            goal = encoded.vectors[test_goal[ids]] if head == "global" else encoded.matches[test_goal[ids]]
            _, logits = saliency(goal, encoded.cls[ids], encoded.tokens[ids])
            privileged = test.privileged[ids.cpu()].to(device)
            tally.add(logits, privileged, test.kind[ids.cpu()].to(device) > 0)
            frames.append(torch.stack(frame_outcomes(logits, privileged), -1).cpu())
            peaks.append(logits[:, :-1].argmax(-1).cpu())
            in_view.append((1 - logits.softmax(-1)[:, -1]).cpu())
    return tally.result(), frames, peaks, in_view


def write_samples(directory, spec, head, frames, peaks, in_view, test):
    """Per held-out frame: [visible, peak on target, absent correct], the peak patch and P(in view).
    The goal index is the bootstrap cluster (one goal's frames correlate)."""
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / f"{sample_name(spec)}-{head}.npz", outcomes=torch.cat(frames).numpy(),
             peak=torch.cat(peaks).numpy(), in_view=torch.cat(in_view).numpy(),
             goal_index=test.goal_index.numpy(), kind=test.kind.numpy())


def confusion_probe(args):
    device = torch.device("cuda:0")
    train = Mined(args.mined / "train", limit=args.train_frames)
    test = Mined(args.held_out / "test")
    train_goal, test_goal = train.goal_index.to(device), test.goal_index.to(device)
    results = {}
    for spec in args.encoders:
        encoder = load_encoder(spec).to(device).eval().requires_grad_(False)
        encoded = EncodedFrames(*encode_all(encoder, train, device))   # one split resident at a time
        dim = encoded.tokens.shape[-1]
        privileged = train.privileged.to(device)
        heads = {head: fit_saliency_head(head, dim, encoded, train_goal, privileged, args, device)
                 for head in args.heads}
        del encoded, privileged
        torch.cuda.empty_cache()
        encoded = EncodedFrames(*encode_all(encoder, test, device))
        del encoder
        for head, saliency in heads.items():
            result, frames, peaks, in_view = score_head(head, saliency, encoded, test_goal, test, device)
            results.setdefault(spec, {"dim": int(dim)})[head] = result
            if args.samples is not None:
                write_samples(args.samples, spec, head, frames, peaks, in_view, test)
            print(json.dumps({spec: {head: results[spec][head]}}), flush=True)
        del encoded, heads
        torch.cuda.empty_cache()
    emit({"mined": str(args.mined), "held_out": str(args.held_out), "train_frames": len(train),
          "test_frames": len(test), "epochs": args.epochs, "batch_size": args.batch_size,
          "learning_rate": args.learning_rate, "seed": args.seed, "goal_pool": list(GOAL_POOL),
          "encoders": results}, args.out)
