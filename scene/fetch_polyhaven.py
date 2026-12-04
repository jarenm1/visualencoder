"""Fetch the CC0 Poly Haven textures used by the renderer (1k diffuse + OpenGL normal).

    python scene/fetch_polyhaven.py [OUT]        # OUT defaults to assets/polyhaven

Writes <OUT>/<id>/{diff,nor}.jpg and <OUT>/materials.json:
    {"roles": {role: [id, ...]}, "heldout": {role: [id, ...]}, "textures": {id: {"size_m": [w, h]}}}
Roles are the texture pools the renderer draws appearance variants from. "heldout" textures are
eval-only: training data never uses them (Appearance regime "novel" draws only these).
"""

import argparse
import json
import urllib.request
from pathlib import Path

ROLES = {
    "grass": ["leafy_grass", "sparse_grass", "grass_path_2", "aerial_grass_rock", "withered_grass"],
    "dirt": ["park_dirt", "dirt", "forest_ground_04", "stony_dirt_path"],
    "asphalt": ["asphalt_02", "asphalt_04", "clean_asphalt", "road_damaged_clean", "aerial_asphalt_01"],
    "pavement": ["concrete_tiles", "rectangular_paving", "hexagonal_concrete_paving", "square_brick_paving", "precast_stone_paving"],
    "wall": ["concrete_block_wall", "painted_plaster_wall", "grey_plaster", "rectangular_facade_tiles", "concrete_tile_facade", "plaster_brick_01", "brick_4"],
    "roof": ["clay_roof_tiles", "clay_roof_tiles_02", "box_profile_metal_sheet", "concrete_floor"],
    "foliage": ["forest_leaves_02", "forest_leaves_03", "forest_leaves_04"],
    "bark": ["bark_brown_01", "bark_willow", "bark_platanus"],
    "metal": ["metal_plate", "painted_metal_shutter", "blue_metal_plate"],
    "concrete": ["brushed_concrete", "chipped_concrete", "dirty_concrete"],
}
# Eval-only texture(s) per role: the last entry (two for walls, the largest pool).
HELDOUT_WALL_COUNT = 2
HELDOUT = {
    role: ids[-HELDOUT_WALL_COUNT:] if role == "wall" else ids[-1:]
    for role, ids in ROLES.items()
}
API = "https://api.polyhaven.com"
HEADERS = {"User-Agent": "visenc-asset-fetch"}
REQUEST_TIMEOUT_S = 60
TEXTURE_TYPE = 1  # Poly Haven asset type for textures
FALLBACK_SIZE_PX = 2000  # used when the API omits dimensions
PIXELS_PER_METRE = 1000.0  # size_m = dimensions_px / 1000, the renderer's texture scale
DEFAULT_OUT = "assets/polyhaven"
# (API file key, local file name) for the 1k JPEG maps the renderer reads.
MAPS = (("Diffuse", "diff.jpg"), ("nor_gl", "nor.jpg"))


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=REQUEST_TIMEOUT_S) as r:
        return r.read()


def _fetch_texture(out: Path, tid: str) -> dict:
    """Download one texture's 1k maps into out/<tid>/ and return its materials.json entry."""
    info = json.loads(_get(f"{API}/info/{tid}"))
    if info.get("type") != TEXTURE_TYPE:
        raise ValueError(f"{tid} is not a Poly Haven texture")
    files = json.loads(_get(f"{API}/files/{tid}"))
    texture_dir = out / tid
    texture_dir.mkdir(exist_ok=True)
    for key, name in MAPS:
        if not (texture_dir / name).exists():
            (texture_dir / name).write_bytes(_get(files[key]["1k"]["jpg"]["url"]))
    width, height = info.get("dimensions") or [FALLBACK_SIZE_PX, FALLBACK_SIZE_PX]
    print(f"fetched {tid}", flush=True)
    return {"size_m": [width / PIXELS_PER_METRE, height / PIXELS_PER_METRE]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", nargs="?", default=DEFAULT_OUT, type=Path, help="output directory")
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    textures: dict[str, dict] = {}
    for ids in ROLES.values():
        for tid in ids:
            if tid not in textures:
                textures[tid] = _fetch_texture(out, tid)
    (out / "materials.json").write_text(json.dumps({"roles": ROLES, "heldout": HELDOUT, "textures": textures}, indent=1))


if __name__ == "__main__":
    main()
