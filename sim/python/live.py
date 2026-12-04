"""Live drone: the trained policy flies in real time in free flight; steer it from a browser.

Waypoint commands use observed city landmarks and can scan for unseen targets. Gemma
optionally translates language into text-only intents; PPO flies numeric waypoints.
Dragging a box selects a visible city object directly. Only the separate image-goal
checkpoint path uses goal crops.
In free flight the city edge and a 100 m ceiling bound the scene, and crashes restart it.

    nix develop path:sim --command .venv/bin/python sim/python/live.py \
        --checkpoint runs/drone5-mean-seed0/best.pt [--gemma]
    open http://127.0.0.1:8790/
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "sim/python"), str(ROOT / "src")]

from live_pilot import Pilot  # noqa: E402
from live_server import make_server  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/drone11-v4-memory-explore-seed0/best.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--hz", type=float, default=30.0, help="control rate of the live loop (30 = real time)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--appearance", type=float, default=1.0)
    parser.add_argument("--gemma", action="store_true", help="load Gemma 4 for visual descriptions or mission planning")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--gemma-4bit", action="store_true", help="4-bit NF4 Gemma language model (fits 8 GB)")
    parser.add_argument("--adapter", type=Path, help="grounding LoRA for the agent's boxes (runs/gemma-tune/lora-sum)")
    parser.add_argument("--references", type=Path, default=ROOT / "runs/reference-library",
                        help="type reference library (references.py) for objects not yet boxable")
    args = parser.parse_args()
    pilot = Pilot(args)
    server = make_server(args.host, args.port, pilot)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Live drone: http://{args.host}:{args.port}/", flush=True)
    pilot.run()


if __name__ == "__main__":
    main()
