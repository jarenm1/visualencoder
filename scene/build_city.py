"""Assemble one large static city from CC0 Kenney kits and export it per semantic class.

Run headless:
    blender -b --python scene/build_city.py -- --assets assets/kenney --out assets/city

Layout: a square grid of city blocks separated by roads. Districts by distance from the
centre: downtown (commercial towers on pavement), suburbs (houses, yards, trees), and
parks/woods on the outskirts; street lights and cars along roads. Placement is seeded
and deterministic.

Outputs (glTF convention: metres, +Y up, ground at y=0):
    <out>/<class>.glb   one merged mesh per semantic class
    <out>/layout.json   classes, scene bounds, and every placed object's world AABB

Random draws happen in a fixed order per tile and per block; changing that order changes every
layout for a given seed, so keep it when editing the placement helpers.
"""

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

TILE = 10.0  # metres per Kenney city tile
BLOCK = 4  # tiles per block period: 1 road + 3 interior
CLASSES = ["sky", "ground", "road", "building", "vegetation", "vehicle", "prop"]
SOLID = {"building", "vegetation", "vehicle", "prop"}  # cameras must stay outside these
FOREST_RING = 3  # tiles of dense trees around the city
GROUND_HALF_EXTENT = 2500.0  # metres; reaches the renderer's far plane from anywhere in the city
MAX_LOOPS_PER_MESH = 60000  # raylib meshes use 16-bit indices; bounds exported glTF vertices per batch
BUILDER_VERSION = 2
LAYOUT_SEED_PREFIX = "visenc-layout-v2"

KITS = {
    "commercial": "city-commercial/Models/GLB format",
    "suburban": "city-suburban/Models/GLB format",
    "roads": "city-roads/Models/GLB format",
    "nature": "nature/Models/GLTF format",
    "cars": "cars/Models/GLB format",
}
# Per-kit scale to metres (city kits are 1 unit = 1 tile; others are measured).
KIT_SCALE = {"commercial": TILE, "suburban": TILE, "roads": TILE, "nature": 7.0, "cars": 1.8}

DOWNTOWN = [f"building-{c}" for c in "abcdefghijklmn"]
TOWERS = [f"building-skyscraper-{c}" for c in "abcde"]
HOUSES = [f"building-type-{c}" for c in "abcdefghijklmnopqrstu"]
SUBURB_TREES = ["tree-large", "tree-small"]
FENCES = ["fence-2x2", "fence-3x3", "planter"]
PARK_TREES = ["tree_oak", "tree_default", "tree_detailed", "tree_fat", "tree_pineRoundA", "tree_pineRoundC", "tree_cone", "tree_blocks"]
BUSHES = ["plant_bushLarge", "plant_bush", "plant_bushDetailed"]
ROCKS = ["rock_largeA", "rock_largeB", "rock_largeC", "stone_largeA", "stone_largeB"]
CARS = ["sedan", "suv", "taxi", "van", "hatchback-sports", "police", "delivery", "truck", "suv-luxury", "sedan-sports"]

# Surface kinds written to vertex colour G (kind / KIND_CHANNEL_SCALE); the renderer picks textures from them.
KIND_DEFAULT, KIND_FOLIAGE, KIND_BARK, KIND_PAVEMENT = 0, 1, 2, 3
KIND_CHANNEL_SCALE = 4.0
GRASS_RGBA = (0.28, 0.45, 0.2, 1.0)
GROUND_VARIANT = 0.5

# Layout design draws. Varied mode samples each value from its range; fixed mode uses the constant.
QUARTER_TURN_DEG = 90.0
DISTRICT_CENTRE_JITTER = 0.25  # fraction of the block count the district centre may move
ASPECT_RANGE = (0.7, 1.4)
HOUSE_DENSITY_RANGE = (0.4, 0.7)
FIXED_HOUSE_DENSITY = 0.55
VEHICLE_DENSITY_RANGE = (0.12, 0.32)
FIXED_VEHICLE_DENSITY = 0.22
DOWNTOWN_RADIUS = 0.35  # normalised district distance
SUBURB_RADIUS = 0.75
PARK_OVERRIDE_P = 0.12  # chance a non-park block is re-labelled as park
TOWER_P_MAX = 0.55  # tower probability at the downtown core, falling to 0 at the edge
LOT_JITTER = 0.06  # fraction of a tile a building may be offset from its lot centre
FOOTPRINT_RANGE = (0.65, 0.95)
HEIGHT_RANGE = (0.65, 1.9)
# Suburban lot roll: below house_density is a house, below SUBURB_TREE_CUTOFF is trees, else a fence.
SUBURB_TREE_CUTOFF = 0.85
SUBURB_TREE_COUNT = (1, 3)
SUBURB_TREE_SPREAD = 0.35  # fraction of a tile
CANOPY_SPREAD = 0.45  # fraction of a tile, for park and forest-ring trees
PARK_OBJECT_COUNT = (2, 5)
PARK_TREE_CUTOFF = 0.65  # park object roll: below is a tree, below PARK_BUSH_CUTOFF a bush, else a rock
PARK_BUSH_CUTOFF = 0.85
PARK_TREE_SCALE = (0.8, 1.3)
PARK_BUSH_SCALE = (0.8, 1.4)
ROCK_SCALE = (0.6, 1.2)
FOREST_TREE_COUNT = (2, 4)
FOREST_TREE_SCALE = (1.0, 1.6)
RANDOM_YAW = (0.0, 360.0)
STREET_LIGHT_P = 0.18
LIGHT_OFFSET = 0.42  # fraction of a tile from the road centre line
VEHICLE_LANE_OFFSET = 0.18  # fraction of a tile from the road centre line


class Library:
    """Imports each asset once as a hidden, transform-applied, single-mesh prototype."""

    def __init__(self, root: Path):
        self.root = root
        self.protos: dict[tuple[str, str], bpy.types.Object] = {}
        self.stash = bpy.data.collections.new("prototypes")

    def get(self, kit: str, name: str) -> bpy.types.Object:
        key = (kit, name)
        if key in self.protos:
            return self.protos[key]
        path = self.root / KITS[kit] / f"{name}.glb"
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(path))
        new = [o for o in bpy.data.objects if o not in before]
        meshes = [o for o in new if o.type == "MESH"]
        if not meshes:
            raise RuntimeError(f"{path} has no meshes")
        for o in meshes:
            world = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = world
        for o in new:
            if o.type != "MESH":
                bpy.data.objects.remove(o)
        proto = _join(meshes)
        s = KIT_SCALE[kit]
        proto.scale = (s * proto.scale[0], s * proto.scale[1], s * proto.scale[2])
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        proto.name = f"{kit}:{name}"
        for c in list(proto.users_collection):
            c.objects.unlink(proto)
        self.stash.objects.link(proto)
        self.protos[key] = proto
        return proto


def _join(objs: list) -> "bpy.types.Object":
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def _material_kind(material) -> int:
    name = (material.name if material else "").lower()
    if "leaf" in name:
        return KIND_FOLIAGE
    if "wood" in name or "bark" in name or "trunk" in name:
        return KIND_BARK
    return KIND_DEFAULT


def tag_mesh(mesh, variant: float, kind: int | None = None) -> None:
    """Vertex colour R = per-object variant in [0, 1), G = surface kind / KIND_CHANNEL_SCALE (per material if kind is None)."""
    n_polys, n_loops = len(mesh.polygons), len(mesh.loops)
    if kind is None:
        kinds = np.array([_material_kind(m) for m in mesh.materials] or [KIND_DEFAULT], dtype=np.float32)
        mat_index = np.zeros(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("material_index", mat_index)
        totals = np.zeros(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", totals)
        loop_kind = np.repeat(kinds[np.minimum(mat_index, len(kinds) - 1)], totals)
    else:
        loop_kind = np.full(n_loops, kind, dtype=np.float32)
    colors = np.zeros((n_loops, 4), dtype=np.float32)
    colors[:, 0] = variant
    colors[:, 1] = loop_kind / KIND_CHANNEL_SCALE
    colors[:, 3] = 1.0
    attr = mesh.color_attributes.new("tag", "FLOAT_COLOR", "CORNER")
    attr.data.foreach_set("color", colors.ravel())
    mesh.color_attributes.active_color = attr


@dataclass
class DistrictDesign:
    """The seeded layout parameters, recorded in layout.json under "design"."""

    mode: str
    periods_x: list[int]
    periods_y: list[int]
    district_centre: tuple[float, float]
    district_aspect: float
    house_density: float
    vehicle_density: float

    def to_json(self) -> dict:
        return {
            "mode": self.mode,
            "periods_x": self.periods_x,
            "periods_y": self.periods_y,
            "district_centre": list(self.district_centre),
            "district_aspect": self.district_aspect,
            "house_density": self.house_density,
            "vehicle_density": self.vehicle_density,
        }


def block_periods(rng: random.Random, blocks: int, varied: bool) -> list[int]:
    """Tile count of each block period along one axis; varied mode widens some and narrows others."""
    if not varied or blocks < 2:
        return [BLOCK] * blocks
    pairs = rng.randint(1, blocks // 2)
    widths = [BLOCK - 1, BLOCK + 1] * pairs + [BLOCK] * (blocks - 2 * pairs)
    rng.shuffle(widths)
    return widths


def draw_district_design(rng: random.Random, blocks: int, varied: bool) -> DistrictDesign:
    periods_x = block_periods(rng, blocks, varied)
    periods_y = block_periods(rng, blocks, varied)
    centre = (blocks - 1) / 2
    if varied:
        district_x = centre + rng.uniform(-DISTRICT_CENTRE_JITTER, DISTRICT_CENTRE_JITTER) * blocks
        district_y = centre + rng.uniform(-DISTRICT_CENTRE_JITTER, DISTRICT_CENTRE_JITTER) * blocks
        aspect = rng.uniform(*ASPECT_RANGE)
        house_density = rng.uniform(*HOUSE_DENSITY_RANGE)
        vehicle_density = rng.uniform(*VEHICLE_DENSITY_RANGE)
    else:
        district_x = district_y = centre
        aspect, house_density, vehicle_density = 1.0, FIXED_HOUSE_DENSITY, FIXED_VEHICLE_DENSITY
    return DistrictDesign(
        mode="varied" if varied else "fixed",
        periods_x=periods_x,
        periods_y=periods_y,
        district_centre=(district_x, district_y),
        district_aspect=aspect,
        house_density=house_density,
        vehicle_density=vehicle_density,
    )


def classify_district(bi: int, bj: int, design: DistrictDesign, blocks: int) -> tuple[str, float]:
    """District of block (bi, bj) and its normalised distance from the district centre."""
    district_x, district_y = design.district_centre
    aspect = design.district_aspect
    radius_scale = max((blocks - 1) / 2, 1)
    r = max(abs(bi - district_x) * aspect, abs(bj - district_y) / aspect) / radius_scale
    if r < DOWNTOWN_RADIUS:
        return "downtown", r
    if r < SUBURB_RADIUS:
        return "suburb", r
    return "park", r


def _jitter(rng: random.Random, spread: float) -> tuple[float, float]:
    """Offset (metres) drawn uniformly in [-spread, spread] tiles on each axis."""
    return (rng.uniform(-spread, spread) * TILE, rng.uniform(-spread, spread) * TILE)


def _footprint_scale(rng: random.Random) -> tuple[float, float, float]:
    return (rng.uniform(*FOOTPRINT_RANGE), rng.uniform(*FOOTPRINT_RANGE), rng.uniform(*HEIGHT_RANGE))


def _tile_centre(i: int, j: int, half: float) -> tuple[float, float]:
    return (i + 0.5) * TILE - half, (j + 0.5) * TILE - half


def _world_bounds(inst, proto) -> tuple[list[float], list[float]]:
    corners = [inst.matrix_world @ Vector(c) for c in proto.bound_box]
    lo = [min(c[i] for c in corners) for i in range(3)]
    hi = [max(c[i] for c in corners) for i in range(3)]
    return lo, hi


class City:
    def __init__(self, lib: Library, rng: random.Random):
        self.lib, self.rng = lib, rng
        self.tag_rng = random.Random(rng.random())  # separate stream: tags never perturb the layout
        self.collections = {}
        for cls in CLASSES[1:]:
            col = bpy.data.collections.new(cls)
            bpy.context.scene.collection.children.link(col)
            self.collections[cls] = col
        self.layout: list[dict] = []
        self.design: dict = {}

    def place(self, cls: str, kit: str, name: str, x: float, y: float, yaw_deg: float = 0.0,
              scale: float | tuple[float, float, float] = 1.0) -> None:
        """x, y in Blender ground-plane metres; tuple scale is (width, length, height)."""
        proto = self.lib.get(kit, name)
        inst = proto.copy()
        inst.data = proto.data.copy()
        tag_mesh(inst.data, self.tag_rng.random(), KIND_PAVEMENT if name.startswith("tile-") else None)
        axes = (scale, scale, scale) if isinstance(scale, (int, float)) else scale
        inst.matrix_world = (Matrix.Translation((x, y, 0.0))
                             @ Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
                             @ Matrix.Diagonal((*axes, 1.0)))
        self.collections[cls].objects.link(inst)
        lo, hi = _world_bounds(inst, proto)
        # Blender (x, y, z-up) -> glTF (x, y-up, z = -y)
        self.layout.append(
            {"class": cls, "asset": f"{kit}:{name}", "position": [x, 0.0, -y],
             "yaw_deg": yaw_deg, "scale": list(axes),
             "min": [lo[0], lo[2], -hi[1]], "max": [hi[0], hi[2], -lo[1]]}
        )

    def ground_plane(self, half: float) -> None:
        bpy.ops.mesh.primitive_plane_add(size=2 * half, location=(0, 0, 0))
        plane = bpy.context.view_layer.objects.active
        mat = bpy.data.materials.new("grass")
        mat.use_nodes = True
        mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = GRASS_RGBA
        plane.data.materials.append(mat)
        tag_mesh(plane.data, GROUND_VARIANT, KIND_DEFAULT)
        for c in list(plane.users_collection):
            c.objects.unlink(plane)
        self.collections["ground"].objects.link(plane)


def _road_indices(periods: list[int]) -> list[int]:
    """Tile index of each road line along one axis, including the origin edge."""
    return [0] + list(np.cumsum(periods).astype(int))


def _place_road_tile(city: City, rng: random.Random, x: float, y: float, along_x: bool,
                     vehicle_density: float) -> None:
    """A straight road tile, with an optional street light on one kerb and an optional car in one lane."""
    yaw = 0.0 if along_x else QUARTER_TURN_DEG  # road-straight runs along local Y
    city.place("road", "roads", "road-straight", x, y, yaw)
    if rng.random() < STREET_LIGHT_P:
        side = rng.choice([-1, 1]) * LIGHT_OFFSET * TILE
        lx, ly = (x + side, y) if along_x else (x, y + side)
        city.place("prop", "roads", "light-square", lx, ly, yaw + (180 if side > 0 else 0))
    if rng.random() < vehicle_density:
        lane = rng.choice([-1, 1]) * VEHICLE_LANE_OFFSET * TILE
        cx, cy = (x + lane, y) if along_x else (x, y + lane)
        city.place("vehicle", "cars", rng.choice(CARS), cx, cy, yaw + rng.choice([0, 180]))


def _place_road_grid(city: City, rng: random.Random, roads_x: list[int], roads_y: list[int],
                     n_tiles: int, half: float, vehicle_density: float) -> None:
    for i in range(n_tiles):
        for j in range(n_tiles):
            on_x_road, on_y_road = i in roads_x, j in roads_y
            if not (on_x_road or on_y_road):
                continue
            x, y = _tile_centre(i, j, half)
            if on_x_road and on_y_road:
                city.place("road", "roads", "road-crossroad", x, y)
                continue
            _place_road_tile(city, rng, x, y, on_x_road, vehicle_density)


def _place_downtown(city: City, rng: random.Random, x: float, y: float, yaw: float, r: float,
                    footprint, jitter: tuple[float, float]) -> None:
    city.place("road", "roads", "tile-low", x, y)
    tower_p = TOWER_P_MAX * (1 - r / DOWNTOWN_RADIUS)
    name = rng.choice(TOWERS) if rng.random() < tower_p else rng.choice(DOWNTOWN)
    city.place("building", "commercial", name, x + jitter[0], y + jitter[1], yaw, footprint)


def _place_suburb(city: City, rng: random.Random, x: float, y: float, yaw: float, footprint,
                  jitter: tuple[float, float], house_density: float) -> None:
    roll = rng.random()
    if roll < house_density:
        city.place("building", "suburban", rng.choice(HOUSES), x + jitter[0], y + jitter[1], yaw, footprint)
    elif roll < SUBURB_TREE_CUTOFF:
        for _ in range(rng.randint(*SUBURB_TREE_COUNT)):
            tree_dx, tree_dy = _jitter(rng, SUBURB_TREE_SPREAD)
            city.place("vegetation", "suburban", rng.choice(SUBURB_TREES), x + tree_dx, y + tree_dy,
                       rng.uniform(*RANDOM_YAW))
    else:
        city.place("prop", "suburban", rng.choice(FENCES), x, y, yaw)


def _place_park(city: City, rng: random.Random, x: float, y: float) -> None:
    for _ in range(rng.randint(*PARK_OBJECT_COUNT)):
        dx, dy = _jitter(rng, CANOPY_SPREAD)
        roll = rng.random()
        if roll < PARK_TREE_CUTOFF:
            city.place("vegetation", "nature", rng.choice(PARK_TREES), x + dx, y + dy,
                       rng.uniform(*RANDOM_YAW), rng.uniform(*PARK_TREE_SCALE))
        elif roll < PARK_BUSH_CUTOFF:
            city.place("vegetation", "nature", rng.choice(BUSHES), x + dx, y + dy,
                       rng.uniform(*RANDOM_YAW), rng.uniform(*PARK_BUSH_SCALE))
        else:
            city.place("prop", "nature", rng.choice(ROCKS), x + dx, y + dy,
                       rng.uniform(*RANDOM_YAW), rng.uniform(*ROCK_SCALE))


def _place_block(city: City, rng: random.Random, design: DistrictDesign, blocks: int, bi: int, bj: int,
                 roads_x: list[int], roads_y: list[int], half: float, varied: bool) -> None:
    district, r = classify_district(bi, bj, design, blocks)
    if district != "park" and rng.random() < PARK_OVERRIDE_P:
        district = "park"
    cells = [(i, j) for i in range(roads_x[bi] + 1, roads_x[bi + 1])
             for j in range(roads_y[bj] + 1, roads_y[bj + 1])]
    for i, j in cells:
        x, y = _tile_centre(i, j, half)
        yaw = QUARTER_TURN_DEG * rng.randrange(4)
        # Varied footprints fit inside their lot; height varies independently.
        footprint = _footprint_scale(rng) if varied else 1.0
        jitter = _jitter(rng, LOT_JITTER) if varied else (0.0, 0.0)
        if district == "downtown":
            _place_downtown(city, rng, x, y, yaw, r, footprint, jitter)
        elif district == "suburb":
            _place_suburb(city, rng, x, y, yaw, footprint, jitter, design.house_density)
        else:
            _place_park(city, rng, x, y)


def _place_blocks(city: City, rng: random.Random, design: DistrictDesign, blocks: int,
                  roads_x: list[int], roads_y: list[int], half: float, varied: bool) -> None:
    for bi in range(blocks):
        for bj in range(blocks):
            _place_block(city, rng, design, blocks, bi, bj, roads_x, roads_y, half, varied)


def _place_forest_ring(city: City, rng: random.Random, n_tiles: int, half: float) -> None:
    """Trees around the city so outward-looking cameras see a horizon of trees, not the world's edge."""
    for i in range(-FOREST_RING, n_tiles + FOREST_RING):
        for j in range(-FOREST_RING, n_tiles + FOREST_RING):
            if 0 <= i < n_tiles and 0 <= j < n_tiles:
                continue
            x, y = _tile_centre(i, j, half)
            for _ in range(rng.randint(*FOREST_TREE_COUNT)):
                dx, dy = _jitter(rng, CANOPY_SPREAD)
                city.place("vegetation", "nature", rng.choice(PARK_TREES), x + dx, y + dy,
                           rng.uniform(*RANDOM_YAW), rng.uniform(*FOREST_TREE_SCALE))


def build(city: City, blocks: int, varied: bool = True) -> float:
    """Place the whole city in `city` and return the half-extent of its tiled area in metres."""
    rng = city.rng
    design = draw_district_design(rng, blocks, varied)
    city.design = design.to_json()
    roads_x = _road_indices(design.periods_x)
    roads_y = _road_indices(design.periods_y)
    n_tiles = max(roads_x[-1], roads_y[-1]) + 1
    half = n_tiles * TILE / 2
    _place_road_grid(city, rng, roads_x, roads_y, n_tiles, half, design.vehicle_density)
    _place_blocks(city, rng, design, blocks, roads_x, roads_y, half, varied)
    _place_forest_ring(city, rng, n_tiles, half)
    city.ground_plane(GROUND_HALF_EXTENT)
    return half


def _loop_batches(objs: list) -> list[list]:
    """Split objects into consecutive batches whose total loop count stays under MAX_LOOPS_PER_MESH."""
    batches, batch, loops = [], [], 0
    for o in objs:
        n = len(o.data.loops)
        if batch and loops + n > MAX_LOOPS_PER_MESH:
            batches.append(batch)
            batch, loops = [], 0
        batch.append(o)
        loops += n
    batches.append(batch)
    return batches


def _export_class(cls: str, objs: list, out: Path) -> None:
    merged = [_join(b) for b in _loop_batches(objs)]
    bpy.ops.object.select_all(action="DESELECT")
    for i, m in enumerate(merged):
        m.name = f"{cls}.{i:03d}"
        m.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out / f"{cls}.glb"), export_format="GLB", use_selection=True, export_yup=True, export_apply=True,
        export_vertex_color="ACTIVE",
    )
    faces = sum(len(m.data.polygons) for m in merged)
    print(f"exported {cls}: {faces} faces in {len(merged)} meshes", flush=True)


def export(city: City, out: Path) -> None:
    for cls, col in city.collections.items():
        objs = list(col.objects)
        if objs:
            _export_class(cls, objs, out)


def write_layout(city: City, args: argparse.Namespace, rng_seed, half: float) -> None:
    solid = [o for o in city.layout if o["class"] in SOLID]
    (args.out / "layout.json").write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "solid_classes": sorted(SOLID),
                "seed": args.seed,
                "blocks": args.blocks,
                "builder_version": BUILDER_VERSION,
                "seed_family": args.family,
                "rng_seed": rng_seed,
                "design": city.design,
                "assets_root": str(args.assets.resolve()),
                "tile_m": TILE,
                "city_half_extent_m": half,
                "objects": solid,
            },
            indent=1,
        )
    )
    print(f"placed {len(city.layout)} objects ({len(solid)} solid); city spans {2 * half:.0f} m", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=12, help=f"city is blocks x blocks; each block is {BLOCK * TILE:.0f} m")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--family", choices=["train", "heldout"], default="train",
                   help="disjoint build RNG namespace, heldout is never used for training")
    p.add_argument("--layout-mode", choices=["varied", "fixed"], default="varied")
    args = p.parse_args(argv)

    if args.blocks < 1 or args.seed < 0:
        p.error("blocks must be positive and seed nonnegative")
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f"refusing to overwrite existing scene: {args.out}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    args.out.mkdir(parents=True, exist_ok=True)
    # Domain-separated seeds preserve a held-out build-seed family even with equal integer seeds.
    rng_seed = f"{LAYOUT_SEED_PREFIX}:{args.family}:{args.seed}" if args.layout_mode == "varied" else args.seed
    city = City(Library(args.assets.resolve()), random.Random(rng_seed))
    half = build(city, args.blocks, varied=args.layout_mode == "varied")
    export(city, args.out)
    write_layout(city, args, rng_seed, half)


main()
