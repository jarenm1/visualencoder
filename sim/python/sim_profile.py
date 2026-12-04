"""Native simulator step profile: per-stage GPU time, unprofiled throughput and culling statistics.

For each (env count, resolution): steps with random velocity commands, measures plain throughput
(no profiler, one sync at the end), then the per-stage breakdown from the native profiler (which
waits after every step), then the culling statistics of the last render. Writes JSON; prints a table.

    python sim/python/sim_profile.py --envs 64 256 1024 --sizes 320x240 128x96 --out reports/sim-profile.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from env_profile import profile


def size(text):
    width, height = (int(part) for part in text.lower().split("x"))
    return width, height


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--envs", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--sizes", type=size, nargs="+", default=[(320, 240), (128, 96)])
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for width, height in args.sizes:
        for n in args.envs:
            row = profile(n, width, height, args.steps, args.seed)
            rows.append(row)
            s, r = row["stages_ms"], row["render"]
            print(f"{width}x{height} n={n}: {row['steps_per_second']} steps/s | gpu {s['gpu_step_ms']:.2f} ms = "
                  f"control {s['control_ms']:.2f} finish {s['finish_ms']:.2f} observe {s['observe_ms']:.2f} "
                  f"render+handoff {s['render_handoff_ms']:.2f} (cull {s['vk_cull_ms']:.2f} cameras "
                  f"{s['vk_camera_passes_ms']:.2f} pack {s['vk_pack_ms']:.2f} gaps {s['vk_gaps_ms']:.2f} "
                  f"handoff {s['handoff_ms']:.2f}) appearance {s['appearance_ms']:.2f} labels {s['labels_ms']:.2f} "
                  f"coverage {s['coverage_ms']:.2f} | host enqueue {s['host_enqueue_ms']:.2f} wall {s['wall_ms']:.2f} | "
                  f"draws {r['draws_per_camera']:.0f} visible {r['visible_draws_per_camera']:.1f}, triangles "
                  f"{r['scene_triangles']:.0f} visible {r['visible_triangles_per_camera']:.0f}", flush=True)
            torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"device": torch.cuda.get_device_name(0), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
