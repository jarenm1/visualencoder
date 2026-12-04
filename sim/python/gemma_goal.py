"""Language goals by grounding: Gemma 4 boxes the instructed object in the drone's first frame.

No training. The policy's goal is the crop of the start frame at Gemma's box, the same crop an
operator tap would give; the env scores the city object that box matches. Separate processes
so Gemma and the simulator never share the GPU:

  frames  reset a held-out batch and save each env's first-person start frame   (sim shell)
  ground  Gemma 4 boxes the instructed object in each frame and the box is
          matched to the city object whose projected bounding box overlaps it most   (sim shell)

then `sim/python/replay.py --goal-boxes DIR/boxes.json` flies and records those episodes.

    nix develop path:sim --command .venv/bin/python sim/python/gemma_goal.py frames --out runs/gemma-ground
    nix develop path:sim --command .venv/bin/python sim/python/gemma_goal.py ground --out runs/gemma-ground \
        --instruction "fly to the tallest building"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gemma_model import detect, load_gemma
from grounding import (INSTRUCTION_LIMIT, MATCH_IOU, iou, object_boxes, object_phrase,
                       project_boxes, start_camera)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))  # sim_rl imports visenc from this checkout's src

# Sizing a box's area for log-ratio statistics: avoids log(0) on degenerate boxes.
MIN_AREA = 1e-6
FRAME_WIDTH, FRAME_HEIGHT = 320, 240


def frames(args):
    """Save start frames and cameras of a fresh held-out batch (same seed/envs replay later)."""
    from sim_rl.artifacts import DEFAULT_LIBRARY
    from sim_rl.protocol import TEST_SEED, TEST_STYLE
    from sim_rl.curriculum import fixed_lanes
    from sim_rl.native import CudaEnv
    args.out.mkdir(parents=True, exist_ok=True)
    seed = TEST_SEED if args.seed is None else args.seed
    size = (FRAME_WIDTH, FRAME_HEIGHT)
    with CudaEnv(DEFAULT_LIBRARY, args.num_envs, seed, *size, TEST_STYLE, "velocity") as env, env.execution():
        env.write_curriculum(fixed_lanes(env.device, appearance=args.appearance))
        env.reset(seed)
        images = (env.obs.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        diagnostics = env.diagnostics.cpu().numpy().astype(float)
        metadata, layout = env.metadata, json.loads((env.city_path / "layout.json").read_text())
    eye, forward, up = start_camera(diagnostics, metadata)
    for index, image in enumerate(images):
        Image.fromarray(image).save(args.out / f"frame-{index:03d}.png")
    targets = [i for i, o in enumerate(layout["objects"]) if o["class"] in metadata["target_classes"]]
    record = {"seed": seed, "num_envs": args.num_envs, "split": "test", "appearance": args.appearance,
              "camera": metadata["camera"], "targets": targets,
              "envs": [{"env": i, "eye": eye[i].tolist(), "forward": forward[i].tolist(), "up": up[i].tolist(),
                        "catalog": int(diagnostics[i, 16]), "object": int(diagnostics[i, 27])}
                       for i in range(args.num_envs)]}
    (args.out / "frames.json").write_text(json.dumps(record) + "\n")
    print(f"wrote {args.num_envs} start frames (seed {seed}) to {args.out}")


def match_box(box, env, record, layout, targets, centers, halves):
    """The city object whose projected box (from this env's camera) overlaps ``box`` most, or {}."""
    projected = project_boxes(np.array(env["eye"]), np.array(env["forward"]), np.array(env["up"]),
                              centers, halves, record["camera"])
    overlap = iou(np.array(box), projected)
    best = int(overlap.argmax())
    if overlap[best] < MATCH_IOU:
        return {}
    index = int(targets[best])
    return {"object": index, "object_class": layout[index]["class"], "asset": layout[index]["asset"],
            "iou": round(float(overlap[best]), 3), "center": centers[best].tolist(), "half": halves[best].tolist()}


def ground(args):
    """Box the instructed object in every saved start frame and match each box to a city object."""
    from transformers import AutoProcessor
    instruction = args.instruction.strip() if args.instruction else ""
    if not 0 < len(instruction) <= INSTRUCTION_LIMIT:
        raise SystemExit(f"instruction must be 1-{INSTRUCTION_LIMIT} characters")
    record = json.loads((args.out / "frames.json").read_text())
    layout = json.loads((ROOT / "assets/city/layout.json").read_text())["objects"]
    targets = np.array(record["targets"])
    centers, halves = object_boxes(layout, targets)
    processor = AutoProcessor.from_pretrained(args.model)
    model = load_gemma(args.model, args.quantize)
    boxes = []
    for env in record["envs"]:
        image = Image.open(args.out / f"frame-{env['env']:03d}.png").convert("RGB")
        box, answer, latency = detect(model, processor, image, instruction)
        entry = {"env": env["env"], "box": box, "answer": answer, "latency_s": round(latency, 3), "object": None}
        if box is not None:
            entry.update(match_box(box, env, record, layout, targets, centers, halves))
        boxes.append(entry)
        print(json.dumps({k: entry[k] for k in ("env", "box", "object", "latency_s")}), flush=True)
    found = sum(entry["box"] is not None for entry in boxes)
    matched = sum(entry["object"] is not None for entry in boxes)
    summary = {"instruction": instruction, "model": args.model, "seed": record["seed"], "num_envs": record["num_envs"],
               "split": record["split"], "appearance": record["appearance"], "found": found, "matched": matched,
               "match_iou": MATCH_IOU, "boxes": boxes}
    (args.out / "boxes.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({"instruction": instruction, "found": found, "matched": matched}), flush=True)


def bench_frames(visible, rng, visible_count, absent_count):
    """Indices of mined frames: ``visible_count`` with the target in view, then ``absent_count`` without."""
    return np.concatenate((rng.choice(np.flatnonzero(visible), visible_count, replace=False),
                           rng.choice(np.flatnonzero(~visible), absent_count, replace=False)))


def clamped_area(box):
    return max((box[2] - box[0]) * (box[3] - box[1]), MIN_AREA)


def bench_row(index, privileged, diagnostics, layout, visible, box_for):
    """One mined frame's grounding result; ``box_for(image, instruction)`` -> (box, answer, latency)."""
    asset = layout[int(diagnostics[index, 27])]["asset"]
    instruction = f"Fly to the {object_phrase(asset)}."
    box, answer, latency = box_for(index, instruction)
    row = {"frame": int(index), "asset": asset, "instruction": instruction, "visible": bool(visible[index]),
           "box": box, "answer": answer, "latency_s": round(latency, 3)}
    if visible[index]:
        x0, y0, x1, y1 = privileged[index, 25:29]
        truth = np.array([(x0 + 1) / 2, (1 - y1) / 2, (x1 + 1) / 2, (1 - y0) / 2])
        row["truth"] = truth.round(4).tolist()
        if box is not None:
            b = np.array(box)
            row["iou"] = float(iou(truth, b[None])[0])
            row["centre_offset"] = (((b[:2] + b[2:]) - (truth[:2] + truth[2:])) / 2).round(4).tolist()
            row["log_area_ratio"] = float(np.log(clamped_area(b) / clamped_area(truth)))
    return row


def bench_summary(rows, args, mined):
    seen = [row for row in rows if row["visible"]]
    boxed = [row for row in seen if row["box"] is not None]
    absent = [row for row in rows if not row["visible"]]
    mean = lambda values: float(np.mean(values)) if values else None
    return {"model": args.model, "mined": str(mined), "upscale": args.upscale, "match_iou": MATCH_IOU,
            "visible": len(seen), "visible_boxed": len(boxed),
            "visible_hit": sum(row["iou"] >= MATCH_IOU for row in boxed),
            "visible_mean_iou": mean([row.get("iou", 0.0) for row in seen]),
            "centre_offset_mean": np.mean([row["centre_offset"] for row in boxed], 0).round(4).tolist() if boxed else None,
            "log_area_ratio_mean": mean([row["log_area_ratio"] for row in boxed]),
            "absent": len(absent), "absent_false_box": sum(row["box"] is not None for row in absent),
            "latency_s_mean": mean([row["latency_s"] for row in rows]), "rows": rows}


def bench(args):
    """Grounding benchmark on mined held-out frames with known targets (sim_rl.mine output).

    Each frame gets the instruction "Fly to the <asset phrase>." for its catalog target. Visible
    targets score IoU with the true projected box (hit: IoU >= MATCH_IOU) and the box's centre/size
    bias, which exposes coordinate-frame errors; hidden targets score whether Gemma answers []."""
    from transformers import AutoProcessor
    data = Path(args.mined)
    images = np.load(data / "images.npy", mmap_mode="r")
    privileged, diagnostics = np.load(data / "privileged.npy"), np.load(data / "diagnostics.npy")
    layout = json.loads((ROOT / "assets/city/layout.json").read_text())["objects"]
    rng = np.random.default_rng(args.seed or 0)
    visible = privileged[:, 14] > 0.5
    chosen = bench_frames(visible, rng, args.visible, args.absent)
    processor = AutoProcessor.from_pretrained(args.model)
    model = load_gemma(args.model, args.quantize)

    def box_for(index, instruction):
        image = Image.fromarray(np.ascontiguousarray(images[index].transpose(1, 2, 0)))
        if args.upscale > 1:
            image = image.resize((image.width * args.upscale, image.height * args.upscale), Image.LANCZOS)
        return detect(model, processor, image, instruction)

    rows = []
    for index in chosen:
        row = bench_row(index, privileged, diagnostics, layout, visible, box_for)
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("frame", "instruction", "visible", "box", "iou")}), flush=True)
    summary = bench_summary(rows, args, data)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"bench-x{args.upscale}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("frames", "ground", "bench"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--quantize", action="store_true", help="4-bit NF4 Gemma language model")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, help="held-out reset seed (default: the test seed)")
    parser.add_argument("--appearance", type=float, default=1.0)
    parser.add_argument("--instruction", help="free-text goal for the ground stage")
    parser.add_argument("--mined", help="bench: a mined split directory (sim_rl.mine), e.g. runs/mined-drone6/eval-set/test")
    parser.add_argument("--visible", type=int, default=150, help="bench: frames with the target visible")
    parser.add_argument("--absent", type=int, default=50, help="bench: frames with the target not visible")
    parser.add_argument("--upscale", type=int, default=1, help="bench: integer upscale of the 320x240 frame")
    args = parser.parse_args()
    {"frames": frames, "ground": ground, "bench": bench}[args.stage](args)


if __name__ == "__main__":
    main()
