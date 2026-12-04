"""Matched driving-clip triplets for the temporal-encoder experiments.

A clip is one camera path rendered three times through one look. Variant ``left`` has a Kenney
car in the lane on the camera's left, ``right`` the same car in the lane on the right, and
``never`` no car. The camera turns away from the car so it leaves the frustum; from
``first_hidden`` on, all three variants are pixel-identical.

generate(scene, count, seed) yields (rgb, target, first_hidden, meta) per clip:
  rgb           uint8   [3, FRAMES, HEIGHT, WIDTH, 3]  variants in VARIANTS order (left, right, never)
  target        float32 [3, FRAMES, 2]                 (bearing rad, planar range m); zeros for ``never``
  first_hidden  int                                    common-suffix start; frames [first_hidden, FRAMES) identical
  meta          dict                                   geometry and hashes, see clip_meta

Bearing sign: positive = car to the right of the camera's horizontal forward (clockwise seen
from above). Range is the XZ distance from the camera to the car centre.

Repro (repo root):
    .venv/bin/python -c "from pathlib import Path
    from visenc.temporal_clips import generate
    rgb, tgt, f, meta = next(generate(Path('assets/geometry/train-101'), 1, 0))
    print(rgb.shape, tgt.shape, f, meta['suffix_sha256']['never'][:16])"
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyray as rl
from raylib import ffi

from visenc.city import DETAIL_SLOTS, SHADOW_SLOT, Appearance, CityRenderer, Pose, srgb_u8

ROOT = Path(__file__).resolve().parents[2]
KENNEY_CARS = ROOT / "assets/kenney/cars/Models/GLB format"
POLYHAVEN = ROOT / "assets/polyhaven"

VARIANTS = ("left", "right", "never")
LEFT, RIGHT, NEVER = 0, 1, 2  # indices into VARIANTS
FRAMES, HEIGHT, WIDTH = 18, 240, 320  # frames at 4 Hz; render size
VFOV = math.radians(60.0)  # fixed across clips
TURN_FRAMES = 9  # yaw ramp length; the car has left the frustum by about frame 7
MIN_SUFFIX = 9
MIN_CAR_PIXELS = 100  # frame-0 pixels that must differ from ``never`` for each positive
MAX_PATH_ATTEMPTS = 128  # cheap geometry rejections do not consume the rendering budget
MAX_RENDER_ATTEMPTS = 12
CLEARANCE_M = 1.5
LANE_OFFSET_M = 1.8  # 0.18 * tile, the lane offset build_city.py uses for cars
CAR_SCALE = 1.8  # build_city.py KIT_SCALE["cars"]; Kenney prototypes carry no other scale
CARS = (
    "sedan", "suv", "taxi", "van", "hatchback-sports", "police", "delivery", "truck", "suv-luxury", "sedan-sports",
)  # fmt: skip
SOLID_MARGIN_M = 0.5
BEARING_SIGN = "positive = car right of camera forward (clockwise seen from above)"
VERTEX_BYTES = 3 * np.dtype(np.float32).itemsize  # xyz per vertex


class _TargetCity(CityRenderer):
    """CityRenderer without background vehicles; the target car is attached only while rendering."""

    def __init__(self, scene_dir: Path, width: int, height: int, textures_dir: Path):
        super().__init__(scene_dir, width, height, textures_dir)
        self.vehicle_id = self.layout.classes.index("vehicle")
        background = self.models.pop(self.vehicle_id, None)
        if background is not None:
            _free_model(background)

    def render_target(self, pose: Pose, look: Appearance, car_model) -> np.ndarray:
        if car_model is None:
            self.models.pop(self.vehicle_id, None)
        else:
            self.models[self.vehicle_id] = car_model
        try:
            return self.render_rgb(pose, look)
        finally:
            self.models.pop(self.vehicle_id, None)  # keeps close() from unloading the caller's car


def _free_model(model) -> None:
    for i in range(model.materialCount):
        for slot, _ in (*DETAIL_SLOTS, SHADOW_SLOT):
            model.materials[i].maps[slot].texture = rl.Texture(0, 0, 0, 0, 0)  # not owned by the model
    rl.unload_model(model)


def _load_car(name: str):
    model = rl.load_model(str(KENNEY_CARS / f"{name}.glb"))
    default = rl.rl_get_texture_id_default()
    for i in range(model.materialCount):
        albedo = model.materials[i].maps[rl.MATERIAL_MAP_ALBEDO]
        if albedo.texture.id == default:
            albedo.color = rl.Color(
                srgb_u8(albedo.color.r), srgb_u8(albedo.color.g), srgb_u8(albedo.color.b), albedo.color.a,
            )
    return model


def _raw_bounds(model) -> tuple[np.ndarray, np.ndarray]:
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for k in range(model.meshCount):
        mesh = model.meshes[k]
        vertex_count = int(mesh.vertexCount)
        vertices = np.frombuffer(
            ffi.buffer(mesh.vertices, vertex_count * VERTEX_BYTES), dtype=np.float32,
        ).reshape(vertex_count, 3)
        lo = np.minimum(lo, vertices.min(0))
        hi = np.maximum(hi, vertices.max(0))
    return lo, hi


@dataclass(frozen=True)
class Car:
    name: str
    model: object
    lo: np.ndarray  # raw glTF AABB, prototype units
    hi: np.ndarray
    base_yaw: float  # rotates the long axis onto world Z (the road direction)
    hl: float  # half length along Z, scaled
    hw: float  # half width along X, scaled
    centre_y: float  # height of the scaled AABB centre above the ground


def car_spec(name: str, model) -> Car:
    lo, hi = _raw_bounds(model)
    extent = (hi - lo) * CAR_SCALE
    ext_x, ext_z = extent[0], extent[2]
    if ext_x > ext_z:
        base_yaw, hl, hw = math.pi / 2, ext_x / 2, ext_z / 2
    else:
        base_yaw, hl, hw = 0.0, ext_z / 2, ext_x / 2
    centre_y = float(CAR_SCALE * (hi[1] - lo[1]) / 2)
    return Car(name, model, lo, hi, base_yaw, float(hl), float(hw), centre_y)


def car_matrix(car: Car, yaw: float, centre: np.ndarray):
    """Scale, then yaw about +Y, then translate so the car's AABB centre sits at ``centre`` (base on y=0).

    Same composition as raylib's DrawModelEx; positive yaw here matches the Blender yaw in layout.json.
    """
    scale_factor = CAR_SCALE
    centre_x, centre_z = ((car.lo + car.hi) * (0.5 * scale_factor))[[0, 2]]
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    rotated_x = centre_x * cos_yaw + centre_z * sin_yaw
    rotated_z = -centre_x * sin_yaw + centre_z * cos_yaw
    scale = rl.matrix_scale(scale_factor, scale_factor, scale_factor)
    rot = rl.matrix_rotate((0.0, 1.0, 0.0), yaw)
    move = rl.matrix_translate(
        float(centre[0] - rotated_x), float(-scale_factor * car.lo[1]), float(centre[2] - rotated_z),
    )
    return rl.matrix_multiply(rl.matrix_multiply(scale, rot), move)


@dataclass(frozen=True)
class Scene:
    tile: float
    half: float
    cols: tuple[int, ...]  # road columns (x tiles) that are not the boundary
    free_rows: tuple[int, ...]  # rows (z tiles) that are not a crossing road
    bmin: np.ndarray  # non-vehicle solid AABBs; background cars are not drawn, so they do not block
    bmax: np.ndarray

    @staticmethod
    def from_layout(layout: dict) -> "Scene":
        tile, half = float(layout["tile_m"]), float(layout["city_half_extent_m"])
        tiles_per_side = round(2 * half / tile)
        design = layout["design"]
        road_x = {0, *np.cumsum(design["periods_x"]).tolist()}
        road_y = {0, *np.cumsum(design["periods_y"]).tolist()}
        cols = tuple(i for i in sorted(road_x) if 0 < i < tiles_per_side - 1)
        free_rows = tuple(j for j in range(1, tiles_per_side - 1) if j not in road_y)
        solids = [o for o in layout["objects"] if o["class"] != "vehicle"]
        return Scene(
            tile, half, cols, free_rows,
            np.array([o["min"] for o in solids], dtype=np.float64),
            np.array([o["max"] for o in solids], dtype=np.float64),
        )  # fmt: skip

    def centre(self, index: int) -> float:
        """Tile centre in build_city's Blender (x or y) coordinates."""
        return (index + 0.5) * self.tile - self.half


def hits_solid(centre: np.ndarray, car: Car, scene: Scene) -> bool:
    """True when the car's footprint, grown by SOLID_MARGIN_M, overlaps a solid AABB."""
    margin = SOLID_MARGIN_M
    hit = (
        (scene.bmax[:, 0] > centre[0] - car.hw - margin) & (scene.bmin[:, 0] < centre[0] + car.hw + margin)
        & (scene.bmax[:, 2] > centre[2] - car.hl - margin) & (scene.bmin[:, 2] < centre[2] + car.hl + margin)
    )  # fmt: skip
    return bool(hit.any())


@dataclass(frozen=True)
class CameraPath:
    cam: np.ndarray  # [FRAMES,3] camera positions
    yaw: np.ndarray  # [FRAMES] radians
    pitch: float
    sun_az: float  # total sun azimuth drift over the clip (rad)
    exposure_drift: float  # fractional exposure change over the clip
    mid: np.ndarray  # [3] lane-centre point between the two lanes (y = car centre height)
    left: np.ndarray  # [3] car centre, camera-left lane
    right: np.ndarray  # [3] car centre, camera-right lane


def sample_path(rng: np.random.Generator, scene: Scene, car: Car, city: _TargetCity,
                sideways: bool, wide: bool) -> CameraPath | str:
    """One candidate camera path, or a string naming why it was rejected.

    The draw order is part of the dataset: changing it changes every clip for a given seed.
    """
    i = int(rng.choice(scene.cols))
    j = int(rng.choice(scene.free_rows))
    tx, tz = scene.centre(i), -scene.centre(j)  # world X = Blender x, world Z = -Blender y
    room = scene.tile / 2 - SOLID_MARGIN_M - car.hl
    if room < 0:
        return "car longer than the road tile"
    zc = tz + float(rng.uniform(-room, room))

    yaw0 = (math.pi if rng.uniform() < 0.5 else 0.0) + math.radians(float(rng.uniform(-5.0, 5.0)))
    fx, fz = -math.sin(yaw0), -math.cos(yaw0)  # horizontal forward (Pose.basis at pitch 0)
    rx, rz = -fz, fx  # horizontal right
    dist = float(rng.uniform(13.0, 17.0))
    altitude = float(rng.uniform(9.0, 13.0))
    drift = float(rng.uniform(0.0, 2.0))  # forward travel towards the car over the clip
    turn = (1.0 if rng.uniform() < 0.5 else -1.0) * math.radians(float(rng.uniform(76.0, 102.0)))
    pitch = -math.radians(float(rng.uniform(22.0, 30.0)))  # magnitude <= 45 deg
    if wide:
        dist = float(rng.uniform(8.0, 27.0))
        altitude = float(rng.uniform(5.0, 11.0))
        pitch = -math.atan2(altitude - car.centre_y, dist)

    mid = np.array([tx, car.centre_y, zc])
    lateral = LANE_OFFSET_M * np.array([rx, 0.0, rz])
    left, right = mid - lateral, mid + lateral
    if hits_solid(left, car, scene) or hits_solid(right, car, scene):
        return "car footprint overlaps a solid object"

    cam0 = np.array([tx - dist * fx, altitude, zc - dist * fz])  # car sits ``dist`` ahead of the camera
    if wide:
        cam0 += rng.uniform(-4.0, 4.0) * np.array([rx, 0.0, rz])
    progress = np.arange(FRAMES) / (FRAMES - 1)
    cam = cam0 + np.outer(progress * drift, [fx, 0.0, fz])
    if sideways:
        cam += np.outer(progress * rng.uniform(-3.0, 3.0), [rx, 0.0, rz])
    ramp = np.minimum(np.arange(FRAMES) / TURN_FRAMES, 1.0)
    yaw = yaw0 + turn * ramp * ramp * (3.0 - 2.0 * ramp)  # smoothstep turn away from the car
    if min(city.layout.clearance(p) for p in cam) < CLEARANCE_M:
        return "camera within clearance of a solid object"
    return CameraPath(
        cam, yaw, pitch, float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.04, 0.04)), mid, left, right,
    )  # fmt: skip


def look_at(base: Appearance, path: CameraPath, frame: int) -> Appearance:
    """Shared look with the sun azimuth and exposure drifting linearly over the clip."""
    progress = frame / (FRAMES - 1)
    az = path.sun_az * progress
    cos_az, sin_az = math.cos(az), math.sin(az)
    x, y, z = base.sun_dir
    return replace(
        base,
        sun_dir=(cos_az * x + sin_az * z, y, -sin_az * x + cos_az * z),
        exposure=base.exposure * (1.0 + path.exposure_drift * progress),
    )  # fmt: skip


def first_hidden(rgb: np.ndarray) -> int | str:
    """Start of the common identical suffix, or the reason the clip is invalid."""
    for variant in (LEFT, RIGHT):
        diff = int(np.any(rgb[variant, 0] != rgb[NEVER, 0], axis=-1).sum())
        if diff < MIN_CAR_PIXELS:
            return f"{VARIANTS[variant]} differs from never in {diff} px at frame 0"
    same = np.all(rgb[LEFT] == rgb[NEVER], axis=(1, 2, 3)) & np.all(rgb[RIGHT] == rgb[NEVER], axis=(1, 2, 3))
    start = FRAMES
    while start > 0 and same[start - 1]:
        start -= 1
    if FRAMES - start < MIN_SUFFIX:
        return f"common suffix {FRAMES - start} < {MIN_SUFFIX} frames"
    return start


def targets(poses: list[Pose], centres: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Per-frame (bearing, range) of each lane centre, relative to the camera's horizontal frame."""
    out = np.zeros((len(VARIANTS), FRAMES, 2), dtype=np.float32)
    cam_xz = np.array([p.position[[0, 2]] for p in poses])
    yaw = np.array([p.yaw for p in poses])
    fx, fz = -np.sin(yaw), -np.cos(yaw)
    rx, rz = -fz, fx
    for variant, centre in enumerate(centres):
        delta = centre[[0, 2]][None] - cam_xz
        out[variant, :, 0] = np.arctan2(delta[:, 0] * rx + delta[:, 1] * rz, delta[:, 0] * fx + delta[:, 1] * fz)
        out[variant, :, 1] = np.hypot(delta[:, 0], delta[:, 1])
    return out


def _poses(path: CameraPath) -> list[Pose]:
    return [Pose(path.cam[t].copy(), float(path.yaw[t]), path.pitch, 0.0, VFOV) for t in range(FRAMES)]


def _render_variants(city: _TargetCity, car: Car, path: CameraPath, poses: list[Pose],
                     look_base: Appearance, car_yaw: float) -> np.ndarray:
    looks = [look_at(look_base, path, t) for t in range(FRAMES)]
    rgb = np.empty((len(VARIANTS), FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    for variant, centre in ((LEFT, path.left), (RIGHT, path.right), (NEVER, None)):
        if centre is not None:
            car.model.transform = car_matrix(car, car_yaw, centre)
        car_model = None if centre is None else car.model
        for t in range(FRAMES):
            rgb[variant, t] = city.render_target(poses[t], looks[t], car_model)
    return rgb


def _suffix_digests(rgb: np.ndarray, first: int) -> dict[str, str]:
    return {
        name: hashlib.sha256(np.ascontiguousarray(rgb[variant, first:]).tobytes()).hexdigest()
        for variant, name in enumerate(VARIANTS)
    }


def clip_meta(car: Car, car_yaw: float, path: CameraPath, poses: list[Pose], digests: dict[str, str]) -> dict:
    return {
        "variants": VARIANTS,
        "car": car.name,
        "car_yaw_deg": math.degrees(car_yaw),
        "car_scale": CAR_SCALE,
        "bearing_sign": BEARING_SIGN,
        "poses": poses,
        "camera_position": np.stack([p.position for p in poses]).astype(np.float32),
        "vfov_deg": math.degrees(VFOV),
        "pitch_deg": math.degrees(path.pitch),
        "car_world_centres": np.stack([path.left, path.right, path.mid]).astype(np.float32),
        "suffix_sha256": digests,
    }


def _render_triplet(city: _TargetCity, scene: Scene, car: Car, rng: np.random.Generator,
                    sideways: bool, wide: bool):
    reasons: list[str] = []
    rendered = 0
    for _ in range(MAX_PATH_ATTEMPTS):
        path = sample_path(rng, scene, car, city, sideways, wide)
        if isinstance(path, str):
            reasons.append(path)
            continue
        if rendered == MAX_RENDER_ATTEMPTS:
            break
        rendered += 1
        look_base = Appearance.random(rng, "seen")  # one look for all three variants
        car_yaw = car.base_yaw + (math.pi if rng.uniform() < 0.5 else 0.0)  # facing, does not move the footprint
        poses = _poses(path)
        rgb = _render_variants(city, car, path, poses, look_base, car_yaw)
        first = first_hidden(rgb)
        if isinstance(first, str):
            reasons.append(first)
            continue
        digests = _suffix_digests(rgb, first)
        if len(set(digests.values())) != 1:
            raise RuntimeError(f"common suffix differs across variants: {digests}")
        target = targets(poses, (path.left, path.right))
        return rgb, target, first, clip_meta(car, car_yaw, path, poses, digests)
    raise RuntimeError(f"no valid clip for car {car.name} after {rendered} renders: {reasons[-MAX_RENDER_ATTEMPTS:]}")


def generate(scene: Path, count: int, seed: int, *, sideways: bool = False,
             wide: bool = False) -> Iterator[tuple[np.ndarray, np.ndarray, int, dict]]:
    scene = Path(scene)
    layout = json.loads((scene / "layout.json").read_text())
    context = Scene.from_layout(layout)
    rng = np.random.default_rng(seed)
    with _TargetCity(scene, WIDTH, HEIGHT, POLYHAVEN) as city:
        for _ in range(count):
            name = CARS[int(rng.integers(len(CARS)))]
            model = _load_car(name)
            try:
                car = car_spec(name, model)
                yield _render_triplet(city, context, car, rng, sideways, wide)
            finally:
                _free_model(model)
