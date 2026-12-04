"""Raylib renderer for the static city built by scene/build_city.py.

Randomisation is only over camera pose (where the drone is in the one city) and over
appearance (lighting, sky, fog, exposure, tint, and which Poly Haven surface textures each
class wears), never over geometry. Every pose is rendered with three passes: lit RGB (2x
supersampled, sun shadow map), semantic class ids, and optical-Z depth.

Surface detail is world-space triplanar: Kenney meshes only carry palette UVs. Each textured
class binds three texture slots A/B/C (albedo + normal); per-object variant and surface kind
come from the vertex colour written by build_city.py (R = variant, G = kind / 4).
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyray as rl
from PIL import Image
from raylib import ffi

SHADERS_DIR = Path(__file__).resolve().parent / "shaders"


def _read_shader(name: str) -> str:
    return (SHADERS_DIR / name).read_text()

NEAR, FAR = 0.1, 2000.0
SUPERSAMPLE = 2
SHADOW_SIZE = 4096
SHADOW_EXTENT_M = 320.0  # side of the square shadowed region, centred ahead of the camera
SHADOW_BIAS_M = 0.15
PIXELFORMAT_RGBA8 = 7
PIXELFORMAT_DEPTH_24 = 19

# Texture slots per textured class: (role A, role B, role C) drawn from the Poly Haven pools.
CLASS_SLOTS = {
    "ground": ("grass", "grass", "dirt"),
    "road": ("asphalt", "pavement", "asphalt"),
    "building": ("wall", "wall", "roof"),
    "vegetation": ("foliage", "foliage", "bark"),
    "prop": ("metal", "concrete", "concrete"),
}
CLASS_MODE = {"ground": 1, "road": 2, "building": 3, "vegetation": 4, "prop": 5}
DETAIL_STRENGTH = {"ground": 1.0, "road": 0.85, "building": 0.8, "vegetation": 0.8, "prop": 0.7}
PHOTO_COLOUR = {"ground": (0, 0, 1), "road": (0, 0, 0), "building": (0, 0, 1), "vegetation": (0, 0, 1), "prop": (0, 0, 0)}
# Material map slots used as extra samplers (raylib binds maps[i] to texture unit i). Slots 7-9
# are bound as cubemaps and slot 11 aliases a vertex-attribute location, so they are avoided.
DETAIL_SLOTS = (
    (rl.MATERIAL_MAP_METALNESS, "detailA"),
    (rl.MATERIAL_MAP_NORMAL, "normalA"),
    (rl.MATERIAL_MAP_ROUGHNESS, "detailB"),
    (rl.MATERIAL_MAP_OCCLUSION, "normalB"),
    (rl.MATERIAL_MAP_EMISSION, "detailC"),
    (rl.MATERIAL_MAP_HEIGHT, "normalC"),
)
SHADOW_SLOT = (rl.MATERIAL_MAP_BRDF, "shadowMap")
N_MATERIAL_CHOICES = sum(len(s) for s in CLASS_SLOTS.values())


@dataclass(frozen=True)
class Pose:
    position: np.ndarray  # [3] world metres, +Y up
    yaw: float  # radians about +Y; 0 looks along -Z
    pitch: float  # radians, positive looks up
    roll: float  # radians about the view axis
    vfov: float  # radians

    def basis(self) -> tuple[np.ndarray, np.ndarray]:
        cp = math.cos(self.pitch)
        forward = np.array([-math.sin(self.yaw) * cp, math.sin(self.pitch), -math.cos(self.yaw) * cp])
        right = np.cross(forward, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        up_rolled = math.cos(self.roll) * up + math.sin(self.roll) * right
        return forward, up_rolled


REGIMES = ("seen", "novel")


@dataclass(frozen=True)
class Appearance:
    sun_dir: tuple[float, float, float]
    sun_color: tuple[float, float, float]
    sky_ambient: tuple[float, float, float]
    ground_ambient: tuple[float, float, float]
    sky: tuple[float, float, float]  # background and fog colour
    fog_density: float
    exposure: float
    tint: tuple[float, float, float]
    materials: tuple[int, ...]  # raw choice per (class, slot) in CLASS_SLOTS order; resolved modulo pool size
    texture_split: str = "train"  # "train" pools or eval-only "heldout" pools (see materials.json)

    @staticmethod
    def canonical() -> "Appearance":
        sun = np.array([0.35, 0.85, 0.4])
        return Appearance(
            sun_dir=tuple(sun / np.linalg.norm(sun)),
            sun_color=(0.85, 0.8, 0.72),
            sky_ambient=(0.42, 0.48, 0.56),
            ground_ambient=(0.28, 0.26, 0.23),
            sky=(0.55, 0.7, 0.88),
            fog_density=0.002,
            exposure=1.0,
            tint=(1.0, 1.0, 1.0),
            materials=(0,) * N_MATERIAL_CHOICES,
        )

    @staticmethod
    def random(rng: np.random.Generator, regime: str = "seen") -> "Appearance":
        """Task-valid variation: lighting, atmosphere, camera response and surface materials; geometry untouched.

        seen:  the training distribution (train texture pools, moderate sun/fog/exposure ranges).
        novel: eval-only: held-out textures, low sun (long shadows), dim light, heavy fog, and
               exposure/tint outside the seen ranges. Never used for training data.
        """
        if regime == "seen":
            elevation, intensity = rng.uniform(0.35, 1.45), rng.uniform(0.45, 1.1)
            fog = float(rng.uniform() ** 2 * 0.006)
            exposure = float(rng.uniform(0.75, 1.3))
            tint = rng.uniform(0.88, 1.12, 3)
            split = "train"
        elif regime == "novel":
            elevation, intensity = rng.uniform(0.1, 0.35), rng.uniform(0.25, 0.45)
            fog = float(rng.uniform(0.005, 0.008))  # above most seen fog (mean ~0.002), distant content still visible
            exposure = float(rng.uniform(0.55, 0.75) if rng.uniform() < 0.5 else rng.uniform(1.3, 1.55))
            tint = 1.0 + rng.choice([-1.0, 1.0], 3) * rng.uniform(0.12, 0.2, 3)
            split = "heldout"
        else:
            raise ValueError(f"unknown appearance regime {regime!r}; use {REGIMES}")
        azimuth = rng.uniform(0, 2 * math.pi)
        sun = (math.cos(elevation) * math.cos(azimuth), math.sin(elevation), math.cos(elevation) * math.sin(azimuth))
        warmth = rng.uniform(-1, 1)
        sun_color = np.array([1.0 + 0.25 * warmth, 0.95, 1.0 - 0.3 * warmth]) * intensity
        sky = np.clip(rng.uniform([0.25, 0.3, 0.35], [0.95, 0.95, 1.0]) * rng.uniform(0.4, 1.1), 0, 1)
        ambient = rng.uniform(0.15, 0.6)
        return Appearance(
            sun_dir=sun,
            sun_color=tuple(sun_color),
            sky_ambient=tuple(sky * ambient / max(sky.max(), 1e-3) + 0.05),
            ground_ambient=tuple(rng.uniform(0.1, 0.35, 3)),
            sky=tuple(sky),
            fog_density=fog,
            exposure=exposure,
            tint=tuple(float(t) for t in tint),
            materials=tuple(int(v) for v in rng.integers(0, 1 << 16, N_MATERIAL_CHOICES)),
            texture_split=split,
        )


class CityLayout:
    def __init__(self, scene_dir: Path):
        layout = json.loads((scene_dir / "layout.json").read_text())
        self.classes: list[str] = layout["classes"]
        self.half_extent: float = layout["city_half_extent_m"]
        self.box_min = np.array([o["min"] for o in layout["objects"]], dtype=np.float64)
        self.box_max = np.array([o["max"] for o in layout["objects"]], dtype=np.float64)

    def clearance(self, p: np.ndarray) -> float:
        """Distance from p to the nearest solid object's AABB (0 inside)."""
        d = np.maximum(np.maximum(self.box_min - p, p - self.box_max), 0.0)
        return float(np.sqrt((d * d).sum(1)).min())

    def sample_pose(self, rng: np.random.Generator, margin: float = 1.5) -> Pose:
        limit = self.half_extent - 10.0
        while True:
            p = np.array([rng.uniform(-limit, limit), 2.0 + 43.0 * rng.uniform() ** 2, rng.uniform(-limit, limit)])
            if self.clearance(p) >= margin:
                return Pose(
                    position=p,
                    yaw=rng.uniform(-math.pi, math.pi),
                    pitch=math.radians(rng.uniform(-60, 15)),
                    roll=math.radians(float(np.clip(rng.normal(0, 8), -20, 20))),
                    vfov=math.radians(rng.uniform(55, 75)),
                )


STATE_NAMES = ["pos_x", "pos_y", "pos_z", "yaw_sin", "yaw_cos", "pitch", "roll", "vfov", "clearance", "forward_log_depth"]
# Yaw is kept apart: in a grid city it is mostly visible only through sun/shadow direction, which the
# appearance randomisation changes, so a probe fit on the canonical view learns a lighting shortcut.
STATE_GROUPS = {
    "position": slice(0, 3),
    "yaw": slice(3, 5),
    "pitch_roll": slice(5, 7),
    "intrinsics": slice(7, 8),
    "clearance": slice(8, 10),
}
# Headline pose score: every dimension except yaw.
OBSERVABLE_STATE = [n for n in STATE_NAMES if not n.startswith("yaw")]


def pose_state(pose: Pose, clearance: float, depth: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    cy, cx = h // 2, w // 2
    dy, dx = h // 16, w // 16
    centre_depth = depth[cy - dy : cy + dy, cx - dx : cx + dx]
    forward = math.log(float(np.median(centre_depth)))
    return np.array(
        [
            *pose.position,
            math.sin(pose.yaw),
            math.cos(pose.yaw),
            pose.pitch,
            pose.roll,
            pose.vfov,
            clearance,
            forward,
        ],
        dtype=np.float32,
    )


def _vec(values) -> object:
    return ffi.new(f"float[{len(values)}]", [float(v) for v in values])


def _srgb_u8(c: int) -> int:
    v = c / 255.0
    return round(255 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055))


@dataclass
class SurfaceTexture:
    albedo: object
    normal: object
    size_m: float
    height_m: float
    mean: tuple[float, float, float]


class CityRenderer:
    def __init__(
        self,
        scene_dir: Path,
        width: int,
        height: int,
        textures_dir: Path = Path("assets/polyhaven"),
        *,
        presentation: bool = False,
    ):
        # Preserve the benchmark image distribution; the grade is for qualitative renders only.
        self.presentation = presentation
        self.shadow_far = 640.0 if presentation else FAR
        self.layout = CityLayout(scene_dir)
        self.width, self.height = width, height
        rl.set_trace_log_level(rl.LOG_WARNING)
        rl.set_config_flags(rl.FLAG_WINDOW_HIDDEN)
        rl.init_window(width, height, "visenc-city")
        self.rgb_target = rl.load_render_texture(width * SUPERSAMPLE, height * SUPERSAMPLE)
        self.target = rl.load_render_texture(width, height)
        self.shadow = self._load_shadow_target()
        self.lit, self.semantic, self.depth = self._init_shaders(presentation)
        self.models = self._load_models(scene_dir, presentation)
        self.pools = self._load_textures(textures_dir)

    def _init_shaders(self, presentation: bool) -> tuple[object, object, object]:
        vertex = _read_shader("city.vert")
        lit_source = _read_shader("lit.frag")
        fragment = (
            lit_source.replace("#version 330", "#version 330\n#define PRESENTATION_LIGHT", 1)
            if presentation
            else lit_source
        )
        lit = rl.load_shader_from_memory(vertex, fragment)
        if lit.id == rl.rl_get_shader_id_default():
            raise RuntimeError("city lighting shader did not compile")
        semantic = rl.load_shader_from_memory(vertex, _read_shader("semantic.frag"))
        depth = rl.load_shader_from_memory(vertex, _read_shader("depth.frag"))
        for shader in (lit, semantic, depth):
            shader.locs[rl.SHADER_LOC_MATRIX_MODEL] = rl.get_shader_location(shader, "matModel")
            shader.locs[rl.SHADER_LOC_MATRIX_NORMAL] = rl.get_shader_location(shader, "matNormal")
        for slot, name in (*DETAIL_SLOTS, SHADOW_SLOT):
            lit.locs[rl.SHADER_LOC_MAP_DIFFUSE + slot] = rl.get_shader_location(lit, name)
        return lit, semantic, depth

    def _load_models(self, scene_dir: Path, presentation: bool) -> dict[int, object]:
        models: dict[int, object] = {}
        default_texture = rl.rl_get_texture_id_default()
        for class_id, name in enumerate(self.layout.classes):
            path = scene_dir / f"{name}.glb"
            if not path.exists():
                continue
            model = rl.load_model(str(path))
            for i in range(model.materialCount):
                m = model.materials[i].maps[rl.MATERIAL_MAP_ALBEDO]
                if not presentation and m.texture.id == default_texture:
                    # Untextured glTF materials carry a linear base colour; the shader works in sRGB values.
                    m.color = rl.Color(_srgb_u8(m.color.r), _srgb_u8(m.color.g), _srgb_u8(m.color.b), m.color.a)
            models[class_id] = model
        return models

    def _load_shadow_target(self):
        fbo = rl.rl_load_framebuffer()
        rl.rl_enable_framebuffer(fbo)
        depth_id = rl.rl_load_texture_depth(SHADOW_SIZE, SHADOW_SIZE, False)
        rl.rl_framebuffer_attach(fbo, depth_id, rl.RL_ATTACHMENT_DEPTH, rl.RL_ATTACHMENT_TEXTURE2D, 0)
        if not rl.rl_framebuffer_complete(fbo):
            raise RuntimeError("shadow framebuffer incomplete")
        rl.rl_disable_framebuffer()
        depth = rl.Texture(depth_id, SHADOW_SIZE, SHADOW_SIZE, 1, PIXELFORMAT_DEPTH_24)
        return rl.RenderTexture(fbo, rl.Texture(0, SHADOW_SIZE, SHADOW_SIZE, 1, PIXELFORMAT_RGBA8), depth)

    def _load_textures(self, root: Path) -> dict[str, dict[str, list[SurfaceTexture]]]:
        """pools[split][role]: 'train' excludes the eval-only textures listed in materials.json 'heldout'."""
        spec = json.loads((root / "materials.json").read_text())
        if "heldout" not in spec:
            raise ValueError(f"{root}/materials.json has no 'heldout' split; re-run scene/fetch_polyhaven.py")
        loaded: dict[str, SurfaceTexture] = {}
        pools: dict[str, dict[str, list[SurfaceTexture]]] = {"train": {}, "heldout": {}}
        for role, ids in spec["roles"].items():
            held = set(spec["heldout"][role])
            pools["train"][role], pools["heldout"][role] = [], []
            for tid in ids:
                if tid not in loaded:
                    textures = []
                    for name in ("diff.jpg", "nor.jpg"):
                        tex = rl.load_texture(str(root / tid / name))
                        rl.gen_texture_mipmaps(ffi.addressof(tex))
                        rl.set_texture_filter(tex, rl.TEXTURE_FILTER_TRILINEAR)
                        rl.rl_texture_parameters(tex.id, rl.RL_TEXTURE_FILTER_ANISOTROPIC, 8)
                        rl.set_texture_wrap(tex, rl.TEXTURE_WRAP_REPEAT)
                        textures.append(tex)
                    with Image.open(root / tid / "diff.jpg") as image:
                        if self.presentation:
                            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)[::8, ::8] / 255.0
                            mean = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).mean((0, 1))
                        else:
                            mean = np.asarray(image.convert("RGB").reduce(16), dtype=np.float64).mean((0, 1)) / 255
                    size_x, size_y = map(float, spec["textures"][tid]["size_m"])
                    loaded[tid] = SurfaceTexture(textures[0], textures[1], size_x, size_y, tuple(mean))
                pools["heldout" if tid in held else "train"][role].append(loaded[tid])
        self._all_textures = list(loaded.values())
        return pools

    def close(self) -> None:
        for model in self.models.values():
            for i in range(model.materialCount):
                for slot, _ in (*DETAIL_SLOTS, SHADOW_SLOT):
                    model.materials[i].maps[slot].texture = rl.Texture(0, 0, 0, 0, 0)  # not owned by the model
            rl.unload_model(model)
        for t in self._all_textures:
            rl.unload_texture(t.albedo)
            rl.unload_texture(t.normal)
        for shader in (self.lit, self.semantic, self.depth):
            rl.unload_shader(shader)
        rl.rl_unload_framebuffer(self.shadow.id)
        rl.rl_unload_texture(self.shadow.depth.id)
        rl.unload_render_texture(self.rgb_target)
        rl.unload_render_texture(self.target)
        rl.close_window()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @staticmethod
    def _set(shader, name: str, values) -> None:
        kinds = {1: rl.SHADER_UNIFORM_FLOAT, 3: rl.SHADER_UNIFORM_VEC3, 4: rl.SHADER_UNIFORM_VEC4}
        rl.set_shader_value(shader, rl.get_shader_location(shader, name), _vec(values), kinds[len(values)])

    def _resolve_materials(self, look: Appearance) -> dict[str, list[SurfaceTexture]]:
        """Pick each class's three textures from the look's split; slots sharing a role get distinct
        textures while the pool allows (held-out pools may hold a single texture)."""
        pools = self.pools[look.texture_split]
        choices = iter(look.materials)
        out = {}
        for cls, roles in CLASS_SLOTS.items():
            used: dict[str, set[int]] = {}
            picked = []
            for role in roles:
                pool = pools[role]
                idx = next(choices) % len(pool)
                taken = used.setdefault(role, set())
                while idx in taken and len(taken) < len(pool):
                    idx = (idx + 1) % len(pool)
                taken.add(idx)
                picked.append(pool[idx])
            out[cls] = picked
        return out

    def _render_models(self, shader, per_class=None) -> None:
        for class_id, model in self.models.items():
            if per_class is not None:
                per_class(class_id, model)
            for i in range(model.materialCount):
                model.materials[i].shader = shader
            rl.draw_model(model, (0.0, 0.0, 0.0), 1.0, rl.WHITE)

    def _draw(self, target, pose: Pose, clear, shader, per_class=None, extra: Callable[[], None] | None = None) -> np.ndarray:
        forward, up = pose.basis()
        camera = rl.Camera3D(
            tuple(pose.position), tuple(pose.position + forward), tuple(up), math.degrees(pose.vfov), rl.CAMERA_PERSPECTIVE
        )
        rl.begin_texture_mode(target)
        rl.clear_background(clear)
        rl.rl_set_clip_planes(NEAR, FAR)
        rl.begin_mode_3d(camera)
        self._render_models(shader, per_class)
        if extra is not None:
            extra()
        rl.end_mode_3d()
        rl.end_texture_mode()
        image = rl.load_image_from_texture(target.texture)
        w, h = target.texture.width, target.texture.height
        pixels = np.frombuffer(ffi.buffer(image.data, w * h * 4), dtype=np.uint8).reshape(h, w, 4)[::-1].copy()
        rl.unload_image(image)
        return pixels

    def _render_shadow_map(self, pose: Pose, sun: np.ndarray):
        """Orthographic sun depth over a square ahead of the camera; returns the light view-projection."""
        forward, _ = pose.basis()
        flat = np.array([forward[0], 0.0, forward[2]])
        norm = np.linalg.norm(flat)
        ahead = flat / norm * (SHADOW_EXTENT_M * 0.3) if norm > 1e-6 else np.zeros(3)
        centre = np.array([pose.position[0], 0.0, pose.position[2]]) + ahead
        up = (0.0, 0.0, 1.0) if abs(sun[1]) > 0.99 else (0.0, 1.0, 0.0)
        camera = rl.Camera3D(tuple(centre + sun * (self.shadow_far / 2)), tuple(centre), up,
                             SHADOW_EXTENT_M, rl.CAMERA_ORTHOGRAPHIC)
        rl.begin_texture_mode(self.shadow)
        rl.clear_background(rl.WHITE)
        rl.rl_set_clip_planes(NEAR, self.shadow_far)
        rl.begin_mode_3d(camera)
        light_vp = rl.matrix_multiply(rl.rl_get_matrix_modelview(), rl.rl_get_matrix_projection())
        self._render_models(self.semantic)
        rl.end_mode_3d()
        rl.end_texture_mode()
        return light_vp

    def render_geometry(self, pose: Pose) -> tuple[np.ndarray, np.ndarray]:
        """Appearance-independent passes: (semantic uint8 [H,W], depth float32 [H,W] metres)."""
        forward, _ = pose.basis()
        self._set(self.depth, "viewPos", pose.position)
        self._set(self.depth, "camForward", forward)
        self._set(self.depth, "far", [FAR])
        packed = self._draw(self.target, pose, (255, 255, 255, 255), self.depth).astype(np.uint32)
        depth = ((packed[..., 0] << 16) | (packed[..., 1] << 8) | packed[..., 2]).astype(np.float32) * (FAR / 16777215.0)
        semantic = self._draw(
            self.target,
            pose,
            (0, 0, 0, 255),
            self.semantic,
            lambda c, _m: self._set(self.semantic, "classColor", [c / 255.0, 0.0, 0.0, 1.0]),
        )[..., 0]
        return semantic, depth

    def _set_lighting_uniforms(self, pose: Pose, look: Appearance, sun: np.ndarray, light_vp) -> None:
        s = self.lit
        rl.set_shader_value_matrix(s, rl.get_shader_location(s, "lightVP"), light_vp)
        self._set(s, "shadowTexel", [1.0 / SHADOW_SIZE])
        self._set(s, "shadowBias", [SHADOW_BIAS_M / (self.shadow_far - NEAR)])
        self._set(s, "viewPos", pose.position)
        self._set(s, "sunDir", sun)
        uniforms = [
            ("sunColor", look.sun_color),
            ("skyAmbient", look.sky_ambient),
            ("groundAmbient", look.ground_ambient),
            ("tint", look.tint),
            ("fogColor", look.sky),
            ("fogDensity", [look.fog_density]),
            ("exposure", [look.exposure]),
        ]
        for name, value in uniforms:
            self._set(s, name, value)

    def _bind_class_materials(
        self,
        class_id: int,
        model,
        materials: dict[str, list[SurfaceTexture]],
        mode_loc: int,
    ) -> None:
        s = self.lit
        cls = self.layout.classes[class_id]
        mode = CLASS_MODE.get(cls, 0)
        rl.set_shader_value(s, mode_loc, ffi.new("int *", mode), rl.SHADER_UNIFORM_INT)
        picked = materials.get(cls)
        if picked is not None:
            self._set(s, "detailStrength", [DETAIL_STRENGTH[cls]])
            self._set(s, "photoColour", PHOTO_COLOUR[cls])
            self._set(s, "tileSize", [t.size_m for t in picked])
            if self.presentation:
                self._set(s, "tileHeight", [t.height_m for t in picked])
            for t, name in zip(picked, ("meanA", "meanB", "meanC")):
                self._set(s, name, t.mean)
        for i in range(model.materialCount):
            maps = model.materials[i].maps
            if picked is not None:
                for k, t in enumerate(picked):
                    maps[DETAIL_SLOTS[2 * k][0]].texture = t.albedo
                    maps[DETAIL_SLOTS[2 * k + 1][0]].texture = t.normal
            maps[SHADOW_SLOT[0]].texture = self.shadow.depth

    def render_rgb(self, pose: Pose, look: Appearance, *, extra: Callable[[], None] | None = None) -> np.ndarray:
        """uint8 [H,W,3], box-downsampled from a SUPERSAMPLE x render."""
        sun = np.asarray(look.sun_dir, dtype=np.float64)
        sun = sun / np.linalg.norm(sun)
        light_vp = self._render_shadow_map(pose, sun)
        self._set_lighting_uniforms(pose, look, sun, light_vp)
        materials = self._resolve_materials(look)
        mode_loc = rl.get_shader_location(self.lit, "classMode")

        def bind(class_id: int, model) -> None:
            self._bind_class_materials(class_id, model, materials, mode_loc)

        sky = tuple(int(round(255 * v)) for v in look.sky) + (255,)
        big = self._draw(self.rgb_target, pose, sky, self.lit, bind, extra)[..., :3].astype(np.float32)
        h, w = self.height, self.width
        small = big.reshape(h, SUPERSAMPLE, w, SUPERSAMPLE, 3).mean((1, 3))
        return np.round(small).astype(np.uint8)
