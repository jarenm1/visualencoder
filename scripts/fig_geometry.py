"""Representative layouts and paired appearances, chosen without model outputs."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Semantic ids in the simulator label maps (same ids as visenc.real.EVAL_NAMES).
ROAD_CLASS, BUILDING_CLASS, VEGETATION_CLASS = 2, 3, 4
# Target class coverage of the selected view, plus the camera-height band that counts as in range.
ROAD_SHARE, BUILDING_SHARE, VEGETATION_SHARE = 0.2, 0.35, 0.2
HEIGHT_MIN, HEIGHT_MAX = 10, 30
OUT_OF_HEIGHT_PENALTY = 2
VIEWS = ("canonical", "novel1")
CAPTION_PX = 25
TEXT_OFFSET = (6, 5)
LABELS = ["Original training city", "Training layout 101", "Training layout 102",
          "Held-out layout 10001", "Held-out layout 10002"]


def select_view(semantic, state):
    """Index of the frame whose class coverage and camera height are closest to the targets."""
    road = (semantic == ROAD_CLASS).mean((1, 2))
    building = (semantic == BUILDING_CLASS).mean((1, 2))
    vegetation = (semantic == VEGETATION_CLASS).mean((1, 2))
    score = abs(building - BUILDING_SHARE) + abs(road - ROAD_SHARE) + abs(vegetation - VEGETATION_SHARE)
    height = state[:, 1]
    score += ((height < HEIGHT_MIN) | (height > HEIGHT_MAX)) * OUT_OF_HEIGHT_PENALTY
    return int(score.argmin())


def main():
    manifest = json.loads(Path("data/geometry/geometry.json").read_text())
    entries = [manifest["arms"]["fixed"]["familiar"][0],
               *manifest["arms"]["multi"]["familiar"][1:], *manifest["heldout"]]
    width, height = manifest["config"]["width"], manifest["config"]["height"]
    row_height = height + CAPTION_PX
    sheet = Image.new("RGB", (len(entries) * width, len(VIEWS) * row_height))
    draw = ImageDraw.Draw(sheet)
    selected = []
    for column, (entry, label) in enumerate(zip(entries, LABELS)):
        split = Path(entry["split"])
        semantic = np.load(split / "semantic.npy", mmap_mode="r")[:entry["count"]]
        state = np.load(split / "state.npy", mmap_mode="r")[:entry["count"]]
        index = select_view(semantic, state)
        selected.append({"split": str(split), "index": index})
        for row, view in enumerate(VIEWS):
            pixels = np.load(split / f"rgb_{view}.npy", mmap_mode="r")[index]
            y = row * row_height
            draw.text((column * width + TEXT_OFFSET[0], y + TEXT_OFFSET[1]), f"{label}: {view}", fill="white")
            sheet.paste(Image.fromarray(pixels), (column * width, y + CAPTION_PX))
    sheet.save("report/figures/geometry.png")
    out = Path("reports/experiments/geometry/figure.json")
    out.write_text(json.dumps({"selection": "Mixed urban ground-truth coverage and camera height; no encoder outputs",
                               "selected": selected}, indent=2) + "\n")
    print("report/figures/geometry.png")


if __name__ == "__main__":
    main()
