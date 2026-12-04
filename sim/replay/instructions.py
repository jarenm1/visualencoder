"""Typed instructions for --live: frames -> Gemma boxes -> grounded policy recording -> swap.

The pipeline knows nothing about HTTP. The server passes in how to report progress and how to
install a finished recording.
"""

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from recording import load_recording


REPO = Path(__file__).resolve().parents[2]
PYTHON = REPO / ".venv/bin/python"
INSTRUCTION_LIMIT = 300
INSTRUCTION_ERROR = f'Expected JSON {{"instruction": text of 1-{INSTRUCTION_LIMIT} characters}}'
# Pipeline states during which a new instruction is refused.
WORKING = ("framing", "grounding", "flying")
FRAMES_TIMEOUT = 900
GROUND_TIMEOUT = 1800
RECORD_TIMEOUT = 1800


@dataclass(frozen=True)
class LiveConfig:
    checkpoint: Path
    out: Path
    model: str
    num_envs: int


def parse_instruction(body):
    """Read the instruction text out of a POST /api/instruct JSON body; raises ValueError if unusable."""
    instruction = str(json.loads(body)["instruction"]).strip()
    if not 0 < len(instruction) <= INSTRUCTION_LIMIT:
        raise ValueError("instruction length out of range")
    return instruction


def tail(text, lines=6):
    return "\n".join(text.strip().splitlines()[-lines:])


def sim_python(script, *args, timeout):
    """Run a repo script with the venv inside the sim nix shell (CUDA, libstdc++, Vulkan)."""
    result = subprocess.run(["nix", "develop", "path:sim", "--command", str(PYTHON), str(REPO / script), *args],
                            cwd=REPO, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"{Path(script).name} failed: " + tail(result.stderr or result.stdout))
    return result.stdout


def run_instruction(config, instruction, report, install):
    """Run one instruction end to end on a worker thread; report progress and the outcome."""
    try:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        work, out = config.out / f"{stamp}-ground", config.out / stamp
        # Fresh scenes per instruction; repeating an instruction must not replay the same episodes.
        seed = int.from_bytes(os.urandom(7), "little")
        report(state="framing", instruction=instruction)
        sim_python("sim/python/gemma_goal.py", "frames", "--out", str(work), "--num-envs", str(config.num_envs),
                   "--seed", str(seed), timeout=FRAMES_TIMEOUT)
        report(state="grounding", instruction=instruction)
        sim_python("sim/python/gemma_goal.py", "ground", "--out", str(work), "--instruction", instruction,
                   "--model", config.model, timeout=GROUND_TIMEOUT)
        grounded = json.loads((work / "boxes.json").read_text())
        if grounded["matched"] == 0:
            raise RuntimeError(f"Gemma's boxes for \"{instruction}\" matched no city object in "
                               f"{grounded['num_envs']} start views ({grounded['found']} boxed)")
        report(state="flying", instruction=instruction, found=grounded["found"], matched=grounded["matched"])
        sim_python("sim/python/replay.py", "--checkpoint", str(config.checkpoint), "--out", str(out),
                   "--num-envs", str(config.num_envs), "--split", "test", "--goal-boxes", str(work / "boxes.json"),
                   timeout=RECORD_TIMEOUT)
        recording = load_recording(out)
        install(recording)
        report(state="done", instruction=instruction, found=grounded["found"], matched=grounded["matched"],
               recording=recording.name, episodes=recording.episode_count)
    except Exception as error:  # Reported to the page; the previous recording stays served.
        report(state="error", instruction=instruction, message=str(error))
