// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host-side scene gathering: validates meshes and instances, then packs geometry, LOD index
//! ranges, draw records, and the deduplicated base-color atlas into the arrays `Renderer::new`
//! uploads.
use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};
use glam::Vec3;

use super::abi::{
    BODY_STATE_BYTES, DrawInfo, GpuInstance, PIXEL_BYTES, STATIC_BODY, TextureInfo, WHITE_TEXTURE, imported_pbr, xyz0,
};

use crate::{BaseColorImage, Instance, MAX_LODS, MeshData, MeshMaterial, MeshVertex};

/// Scene arrays in upload order. Draws and instances are grouped by mesh, then by instance order.
pub(super) struct Scene {
    pub instances: Vec<GpuInstance>,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub draws: Vec<DrawInfo>,
    pub textures: Vec<TextureInfo>,
    pub images: ImageAtlas,
    pub scene_triangles: u64,
}

/// Deduplicated sRGB images stacked vertically. Each image keeps its own resolution; shader-side
/// texel wrapping prevents bleed between neighbours. Row 0 holds the 1x1 white texel.
pub(super) struct ImageAtlas {
    pub width: u32,
    pub height: u32,
    /// Each image with its first atlas row.
    pub placements: Vec<(Arc<BaseColorImage>, u32)>,
}

impl ImageAtlas {
    fn new() -> Self {
        Self { width: 1, height: 1, placements: Vec::new() }
    }

    /// Returns the atlas row of `image`, placing it on first use. Images match by identity or
    /// by identical content.
    fn place(&mut self, image: &Arc<BaseColorImage>) -> Result<u32> {
        if let Some((_, row)) = self.placements.iter().find(|(other, _)| same_image(other, image)) {
            return Ok(*row);
        }
        let row = self.height;
        self.height = self.height.checked_add(image.height).ok_or_else(|| anyhow!("texture atlas height overflow"))?;
        self.width = self.width.max(image.width);
        self.placements.push((image.clone(), row));
        Ok(row)
    }
}

fn same_image(a: &Arc<BaseColorImage>, b: &Arc<BaseColorImage>) -> bool {
    Arc::ptr_eq(a, b) || (a.width == b.width && a.height == b.height && a.rgba8 == b.rgba8)
}

/// Checks every instance against the mesh count and the camera batch.
pub(super) fn validate_instances(mesh_count: usize, instances: &[Instance], camera_count: u32) -> Result<()> {
    for instance in instances {
        ensure!(instance.mesh < mesh_count, "instance references missing mesh");
        ensure!(instance.body_index != Some(STATIC_BODY), "body index u32::MAX is reserved for static instances");
        ensure!(instance.scale.iter().all(|v| v.is_finite() && *v > 0.0), "instance scale must be finite and positive");
        ensure!(instance.object_id != 0, "object ID zero is reserved for background");
        ensure!(instance.camera.is_none_or(|camera| camera < camera_count), "instance camera is outside the camera batch");
    }
    Ok(())
}

/// Bytes of the body state binding: one `BODY_STATE_BYTES` slot per index up to the largest body.
pub(super) fn body_binding_bytes(instances: &[Instance]) -> u64 {
    let body_count = instances
        .iter()
        .filter_map(|instance| instance.body_index)
        .max()
        .map_or(1, |index| u64::from(index) + 1);
    body_count * BODY_STATE_BYTES
}

/// Gathers every mesh and its instances. Instances must already pass `validate_instances`.
pub(super) fn gather(meshes: &[MeshData], instances: &[Instance]) -> Result<Scene> {
    let mut instances_by_mesh = vec![Vec::<&Instance>::new(); meshes.len()];
    for instance in instances {
        instances_by_mesh[instance.mesh].push(instance);
    }
    let mut scene = Scene {
        instances: Vec::with_capacity(instances.len()),
        vertices: Vec::new(),
        indices: Vec::new(),
        draws: Vec::new(),
        textures: vec![WHITE_TEXTURE],
        images: ImageAtlas::new(),
        scene_triangles: 0,
    };
    for (mesh_index, mesh) in meshes.iter().enumerate() {
        append_mesh(&mut scene, mesh_index, mesh, &instances_by_mesh[mesh_index])?;
    }
    scene.scene_triangles = scene.draws.iter().map(|draw| u64::from(draw.command[0] / 3)).sum();
    Ok(scene)
}

fn append_mesh(scene: &mut Scene, mesh_index: usize, mesh: &MeshData, mesh_instances: &[&Instance]) -> Result<()> {
    validate_triangles(mesh_index, mesh)?;
    let (bounds_min, bounds_max) = vertex_bounds(mesh_index, mesh)?;
    let first_index = u32::try_from(scene.indices.len())?;
    let base_vertex = i32::try_from(scene.vertices.len())?;
    let index_count = u32::try_from(mesh.indices.len())?;
    scene.vertices.extend_from_slice(&mesh.vertices);
    scene.indices.extend_from_slice(&mesh.indices);
    let lods = push_lods(mesh_index, mesh, &mut scene.indices)?;
    let texture_index = base_color_texture_index(mesh, scene)?;
    for instance in mesh_instances {
        let instance_index = u32::try_from(scene.instances.len())?;
        scene.instances.push(gpu_instance(instance, mesh.material.as_ref(), texture_index));
        scene.draws.push(DrawInfo {
            bounds_min: xyz0(bounds_min.to_array()),
            bounds_max: xyz0(bounds_max.to_array()),
            command: [index_count, first_index, base_vertex as u32, instance_index],
            lod_first: lods.first,
            lod_count: lods.count,
            lod_error: lods.error,
        });
    }
    Ok(())
}

fn validate_triangles(mesh_index: usize, mesh: &MeshData) -> Result<()> {
    ensure!(!mesh.vertices.is_empty() && !mesh.indices.is_empty() && mesh.indices.len().is_multiple_of(3),
        "mesh {mesh_index} must contain indexed triangles");
    ensure!(mesh.indices.iter().all(|&index| (index as usize) < mesh.vertices.len()),
        "mesh {mesh_index} has an invalid index");
    Ok(())
}

fn vertex_bounds(mesh_index: usize, mesh: &MeshData) -> Result<(Vec3, Vec3)> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for vertex in &mesh.vertices {
        let position = Vec3::from_array(vertex.position);
        ensure!(position.is_finite(), "mesh {mesh_index} has non-finite vertices");
        min = min.min(position);
        max = max.max(position);
    }
    Ok((min, max))
}

/// Per-level index ranges of one mesh. Absent levels keep a zero count.
struct LodTable {
    first: [u32; MAX_LODS],
    count: [u32; MAX_LODS],
    error: [f32; MAX_LODS],
}

fn push_lods(mesh_index: usize, mesh: &MeshData, indices: &mut Vec<u32>) -> Result<LodTable> {
    ensure!(mesh.lods.len() <= MAX_LODS, "mesh {mesh_index} has more than {MAX_LODS} levels of detail");
    let mut table = LodTable { first: [0; MAX_LODS], count: [0; MAX_LODS], error: [0.0; MAX_LODS] };
    let mut previous_error = 0.0f32;
    for (level, lod) in mesh.lods.iter().enumerate() {
        ensure!(!lod.indices.is_empty() && lod.indices.len().is_multiple_of(3)
            && lod.indices.iter().all(|&index| (index as usize) < mesh.vertices.len()),
            "mesh {mesh_index} level of detail {level} has invalid indices");
        ensure!(lod.error.is_finite() && lod.error >= previous_error,
            "mesh {mesh_index} levels of detail must have nondecreasing finite error");
        previous_error = lod.error;
        table.first[level] = u32::try_from(indices.len())?;
        table.count[level] = u32::try_from(lod.indices.len())?;
        table.error[level] = lod.error;
        indices.extend_from_slice(&lod.indices);
    }
    Ok(table)
}

/// Atlas-backed texture index of `mesh`'s base-color texture, or 0 (the white texel) when absent.
fn base_color_texture_index(mesh: &MeshData, scene: &mut Scene) -> Result<u32> {
    let Some(texture) = mesh.material.as_ref().and_then(|material| material.base_color_texture.as_ref()) else {
        return Ok(0);
    };
    let image = &texture.image;
    ensure!(image.width > 0 && image.height > 0
        && image.rgba8.len() as u64 == u64::from(image.width) * u64::from(image.height) * PIXEL_BYTES,
        "invalid base-color image");
    let row = scene.images.place(image)?;
    Ok(intern_texture(&mut scene.textures, TextureInfo::sampled(row, texture)))
}

/// Index of `descriptor` in `textures`, appending it when new.
fn intern_texture(textures: &mut Vec<TextureInfo>, descriptor: TextureInfo) -> u32 {
    if let Some(index) = textures.iter().position(|existing| *existing == descriptor) {
        return index as u32;
    }
    textures.push(descriptor);
    (textures.len() - 1) as u32
}

fn gpu_instance(instance: &Instance, material: Option<&MeshMaterial>, texture_index: u32) -> GpuInstance {
    let mut gpu = GpuInstance::from(instance);
    gpu.metadata[3] = texture_index;
    if let Some(material) = material {
        for (color, factor) in gpu.color.iter_mut().zip(material.base_color_factor) {
            *color *= factor;
        }
        gpu.pbr = imported_pbr(material.metallic_factor, material.roughness_factor, material.double_sided);
    }
    gpu
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BaseColorTexture, MeshLod, WrapMode};

    fn image(width: u32, height: u32, texel: u8) -> Arc<BaseColorImage> {
        Arc::new(BaseColorImage { width, height, rgba8: vec![texel; (width * height * 4) as usize] })
    }

    fn textured(image: &Arc<BaseColorImage>, linear: bool) -> MeshMaterial {
        MeshMaterial {
            base_color_factor: [1.0; 4],
            base_color_texture: Some(BaseColorTexture {
                image: image.clone(),
                wrap_u: WrapMode::Repeat,
                wrap_v: WrapMode::ClampToEdge,
                linear,
            }),
            metallic_factor: 0.0,
            roughness_factor: 0.8,
            double_sided: false,
        }
    }

    fn at_x(x: f32, mesh: usize) -> Instance {
        Instance { position: [x, 0.0, 0.0], ..Instance::static_mesh(mesh) }
    }

    #[test]
    fn draws_follow_mesh_order_then_instance_order() {
        let meshes = [MeshData::plane(), MeshData::cube()];
        let instances = [at_x(1.0, 1), at_x(2.0, 0), at_x(3.0, 1)];
        let scene = gather(&meshes, &instances).unwrap();

        // Mesh 0 (plane) gets the x=2 instance; mesh 1 (cube) gets x=1 then x=3.
        let positions: Vec<f32> = scene.instances.iter().map(|gpu| gpu.position[0]).collect();
        assert_eq!(positions, [2.0, 1.0, 3.0]);
        let instance_indices: Vec<u32> = scene.draws.iter().map(|draw| draw.command[3]).collect();
        assert_eq!(instance_indices, [0, 1, 2]);
        let first_indices: Vec<u32> = scene.draws.iter().map(|draw| draw.command[1]).collect();
        let plane_indices = meshes[0].indices.len() as u32;
        assert_eq!(first_indices, [0, plane_indices, plane_indices]);
        assert_eq!(scene.draws[1].command[2], meshes[0].vertices.len() as u32);
        assert_eq!(scene.scene_triangles, (meshes[0].indices.len() as u64 + 2 * meshes[1].indices.len() as u64) / 3);
    }

    #[test]
    fn lod_ranges_follow_full_detail_indices() {
        let mut mesh = MeshData::plane();
        mesh.lods = vec![
            MeshLod { indices: vec![0, 1, 2], error: 0.1 },
            MeshLod { indices: vec![0, 2, 3], error: 0.5 },
        ];
        let full = mesh.indices.len() as u32;
        let scene = gather(&[mesh], &[Instance::static_mesh(0)]).unwrap();
        let draw = &scene.draws[0];
        assert_eq!(draw.lod_first, [full, full + 3, 0, 0]);
        assert_eq!(draw.lod_count, [3, 3, 0, 0]);
        assert_eq!(draw.lod_error[..2], [0.1, 0.5]);
    }

    #[test]
    fn rejects_invalid_lod_tables() {
        let decreasing = MeshData {
            lods: vec![
                MeshLod { indices: vec![0, 1, 2], error: 0.5 },
                MeshLod { indices: vec![0, 1, 2], error: 0.1 },
            ],
            ..MeshData::plane()
        };
        let out_of_range = MeshData {
            lods: vec![MeshLod { indices: vec![0, 1, 99], error: 0.1 }],
            ..MeshData::plane()
        };
        let too_many = MeshData {
            lods: (0..=MAX_LODS).map(|level| MeshLod { indices: vec![0, 1, 2], error: level as f32 }).collect(),
            ..MeshData::plane()
        };
        for mesh in [decreasing, out_of_range, too_many] {
            assert!(gather(&[mesh], &[Instance::static_mesh(0)]).is_err());
        }
    }

    #[test]
    fn shared_images_are_placed_once_and_descriptors_dedupe() {
        let shared = image(2, 3, 10);
        let same_content = image(2, 3, 10);
        let other = image(4, 1, 20);
        let mut plane = MeshData::plane();
        plane.material = Some(textured(&shared, true));
        let mut cube = MeshData::cube();
        cube.material = Some(textured(&same_content, true));
        let mut second_plane = MeshData::plane();
        second_plane.material = Some(textured(&other, false));
        let meshes = [plane, cube, second_plane];
        let instances = [Instance::static_mesh(0), Instance::static_mesh(1), Instance::static_mesh(2)];

        let scene = gather(&meshes, &instances).unwrap();

        // Row 0 is the white texel; `shared` takes rows 1..4, `other` takes row 4.
        assert_eq!((scene.images.width, scene.images.height), (4, 5));
        assert_eq!(scene.images.placements.len(), 2);
        assert_eq!(scene.textures.len(), 3);
        assert_eq!(scene.textures[1].data, [1, 2, 3, (2 << 2) | 16]);
        assert_eq!(scene.textures[2].data, [4, 4, 1, 2 << 2]);
        let texture_indices: Vec<u32> = scene.instances.iter().map(|gpu| gpu.metadata[3]).collect();
        assert_eq!(texture_indices, [1, 1, 2]);
    }

    #[test]
    fn meshes_without_textures_use_the_white_texel_and_material_scales_color() {
        let mut plane = MeshData::plane();
        plane.material = Some(MeshMaterial {
            base_color_factor: [0.5, 1.0, 1.0, 1.0],
            base_color_texture: None,
            metallic_factor: 0.25,
            roughness_factor: 0.75,
            double_sided: true,
        });
        let mut plain = Instance::static_mesh(1);
        plain.material.color = [0.7, 0.7, 0.7, 1.0];
        let scene = gather(&[plane, MeshData::cube()], &[Instance { mesh: 0, ..plain }, plain]).unwrap();

        let scaled = &scene.instances[0];
        for (actual, expected) in scaled.color.iter().zip([0.35, 0.7, 0.7, 1.0]) {
            assert!((actual - expected).abs() < 1e-6);
        }
        assert_eq!(scaled.pbr, [0.25, 0.75, 1.0, 1.0]);
        let untextured = &scene.instances[1];
        assert_eq!((untextured.metadata[3], untextured.pbr), (0, [0.0, 0.5, 0.0, 0.0]));
    }

    #[test]
    fn validation_rejects_reserved_and_out_of_range_instances() {
        let valid = Instance::body(0, 1);
        assert!(validate_instances(1, &[valid], 1).is_ok());
        let cases = [
            Instance { mesh: 1, ..valid },
            Instance { body_index: Some(u32::MAX), ..valid },
            Instance { scale: [1.0, 0.0, 1.0], ..valid },
            Instance { object_id: 0, ..valid },
            Instance { camera: Some(1), ..valid },
        ];
        for instance in cases {
            assert!(validate_instances(1, &[instance], 1).is_err());
        }
    }

    #[test]
    fn body_binding_covers_the_highest_body_index() {
        assert_eq!(body_binding_bytes(&[Instance::static_mesh(0)]), BODY_STATE_BYTES);
        let sparse = [Instance::body(0, 1), Instance::body(2, 9)];
        assert_eq!(body_binding_bytes(&sparse), 10 * BODY_STATE_BYTES);
    }
}
