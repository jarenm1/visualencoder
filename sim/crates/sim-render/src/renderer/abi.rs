// SPDX-License-Identifier: MIT OR Apache-2.0
//! GPU-visible `#[repr(C)]` records and constants. Layouts are mirrored by `render.wgsl`,
//! `cull.wgsl`, and `pack.wgsl`; change a field only together with its shader declaration.
use bytemuck::{Pod, Zeroable};

use crate::{BaseColorTexture, Instance, Lighting, MAX_LODS, WrapMode};

/// Bytes per body in the body state binding: the sim-state `BodyState` ABI (four vec4<f32>).
pub(super) const BODY_STATE_BYTES: u64 = 64;
/// One indexed indirect command: index count, instance count, first index, base vertex, first instance.
pub(super) const INDIRECT_COMMAND_BYTES: u64 = 20;
/// One visible-command count per camera (u32).
pub(super) const COUNT_BYTES: u64 = 4;
/// Bytes of one pixel in an RGBA8 or 32-bit scalar output region.
pub(super) const PIXEL_BYTES: u64 = 4;
/// Output regions packed back to back: RGBA8, optical depth, object ID.
pub(super) const OUTPUT_REGIONS: u64 = 3;
/// Edge of the square `pack.wgsl` workgroup; dispatches use `ceil(extent / edge)`.
pub(super) const PACK_WORKGROUP_EDGE: u32 = 8;
/// Body index reserved for static instances.
pub(super) const STATIC_BODY: u32 = u32::MAX;

const DEFAULT_ROUGHNESS: f32 = 0.5;
/// `pbr[2]`: marks an instance whose material came from an imported mesh.
const IMPORTED_MATERIAL: f32 = 1.0;
/// `TextureInfo.data[3]` bit layout: U wrap mode, V wrap mode shifted by `WRAP_V_SHIFT`,
/// then the linear-filter flag.
const WRAP_V_SHIFT: u32 = 2;
const LINEAR_FILTER_FLAG: u32 = 1 << 4;

/// Descriptor of the 1x1 white texel at atlas row 0, used by meshes without a base-color texture.
pub(super) const WHITE_TEXTURE: TextureInfo = TextureInfo { data: [0, 1, 1, 0] };

/// Instance record. `metadata`: body index (`STATIC_BODY` for static), object ID, camera filter
/// (0 = every camera, else camera + 1), base-color texture index. `pbr`: metallic, roughness,
/// imported flag, double-sided flag.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GpuInstance {
    pub position: [f32; 4],
    pub rotation: [f32; 4],
    pub scale: [f32; 4],
    pub color: [f32; 4],
    pub surface: [f32; 4],
    pub metadata: [u32; 4],
    pub pbr: [f32; 4],
}

const _: () = assert!(size_of::<GpuInstance>() == 112);

impl From<&Instance> for GpuInstance {
    fn from(instance: &Instance) -> Self {
        let material = &instance.material;
        Self {
            position: xyz0(instance.position),
            rotation: instance.rotation,
            scale: xyz0(instance.scale),
            color: material.color,
            surface: [material.shininess, material.specular, material.checker_scale, material.checker_contrast],
            metadata: [
                instance.body_index.unwrap_or(STATIC_BODY),
                instance.object_id,
                instance.camera.map_or(0, |camera| camera + 1),
                0,
            ],
            pbr: [0.0, DEFAULT_ROUGHNESS, 0.0, 0.0],
        }
    }
}

/// `pbr` for an instance whose mesh carries an imported material.
pub(super) fn imported_pbr(metallic: f32, roughness: f32, double_sided: bool) -> [f32; 4] {
    [metallic, roughness, IMPORTED_MATERIAL, if double_sided { 1.0 } else { 0.0 }]
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Globals {
    pub light_direction: [f32; 4],
    pub light_color: [f32; 4],
    pub ambient: [f32; 4],
    pub camera_index: [u32; 4],
}

impl Globals {
    pub(super) fn new(lighting: &Lighting, camera_index: u32) -> Self {
        Self {
            light_direction: xyz0(lighting.direction),
            light_color: xyz0(lighting.color),
            ambient: xyz0(lighting.ambient),
            camera_index: [camera_index, 0, 0, 0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct DrawInfo {
    pub bounds_min: [f32; 4],
    pub bounds_max: [f32; 4],
    /// index_count, first_index, base_vertex (bitcast i32), instance_index
    pub command: [u32; 4],
    /// Levels of detail 1..=MAX_LODS: first index, index count (0 = absent), error in mesh units.
    pub lod_first: [u32; MAX_LODS],
    pub lod_count: [u32; MAX_LODS],
    pub lod_error: [f32; MAX_LODS],
}

/// Cull pass parameters; mirrored by cull.wgsl's `Params`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct CullParams {
    pub tile_height: f32,
    pub lod_pixels: f32,
    pub _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
pub(super) struct TextureInfo {
    /// Atlas row offset, width, height, packed wrap modes and filter flag.
    pub data: [u32; 4],
}

impl TextureInfo {
    /// Descriptor of `texture` whose image starts at atlas row `row`.
    pub(super) fn sampled(row: u32, texture: &BaseColorTexture) -> Self {
        let flags = wrap_code(texture.wrap_u)
            | (wrap_code(texture.wrap_v) << WRAP_V_SHIFT)
            | (u32::from(texture.linear) * LINEAR_FILTER_FLAG);
        Self { data: [row, texture.image.width, texture.image.height, flags] }
    }
}

fn wrap_code(wrap: WrapMode) -> u32 {
    match wrap {
        WrapMode::Repeat => 0,
        WrapMode::MirroredRepeat => 1,
        WrapMode::ClampToEdge => 2,
    }
}

/// Point or direction as a vec4 with zero w.
pub(super) fn xyz0(v: [f32; 3]) -> [f32; 4] {
    [v[0], v[1], v[2], 0.0]
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{BaseColorImage, Material};

    #[test]
    fn static_instance_encodes_reserved_body_and_all_camera_filter() {
        let gpu = GpuInstance::from(&Instance::static_mesh(0));
        assert_eq!(gpu.metadata, [STATIC_BODY, 1, 0, 0]);
        assert_eq!(gpu.pbr, [0.0, DEFAULT_ROUGHNESS, 0.0, 0.0]);
    }

    #[test]
    fn body_and_camera_filters_encode_index_and_camera_plus_one() {
        let instance = Instance { camera: Some(2), ..Instance::body(0, 7) };
        let gpu = GpuInstance::from(&instance);
        assert_eq!(gpu.metadata[0], 7);
        assert_eq!(gpu.metadata[2], 3);
    }

    #[test]
    fn material_surface_fields_follow_instance_material() {
        let instance = Instance {
            material: Material { color: [1.0; 4], shininess: 4.0, specular: 0.5, checker_scale: 2.0, checker_contrast: 0.9 },
            ..Instance::static_mesh(0)
        };
        assert_eq!(GpuInstance::from(&instance).surface, [4.0, 0.5, 2.0, 0.9]);
    }

    #[test]
    fn texture_descriptor_packs_wrap_modes_and_filter() {
        let image = Arc::new(BaseColorImage { width: 2, height: 3, rgba8: vec![0; 24] });
        let texture = BaseColorTexture {
            image: image.clone(),
            wrap_u: WrapMode::MirroredRepeat,
            wrap_v: WrapMode::ClampToEdge,
            linear: true,
        };
        // U mirrored (1) | V clamp (2) << 2 | linear << 4
        assert_eq!(TextureInfo::sampled(5, &texture).data, [5, 2, 3, 1 | (2 << 2) | 16]);
        let nearest = BaseColorTexture { linear: false, wrap_u: WrapMode::Repeat, wrap_v: WrapMode::Repeat, ..texture };
        assert_eq!(TextureInfo::sampled(0, &nearest).data, [0, 2, 3, 0]);
    }

    #[test]
    fn imported_pbr_sets_flags_and_double_sided() {
        assert_eq!(imported_pbr(0.25, 0.75, true), [0.25, 0.75, 1.0, 1.0]);
        assert_eq!(imported_pbr(0.0, 1.0, false), [0.0, 1.0, 1.0, 0.0]);
    }
}
