//! Import the city's actual transformed triangles once for both graphics and collision.
//!
//! `layout.json` supplies task extent only, never collision proxies. Six embedded
//! GLBs supply indexed geometry, inverse-transpose normals and palette UVs.
//! Material-compatible triangle-centroid chunks are 16m across in X/Z; their
//! unclipped vertices are exactly the triangles reordered into the collision BVH.
//! All imported file bytes and names enter the SHA-256 provenance fingerprint.
use std::{collections::BTreeMap, path::Path};

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use sim_render::{Instance, MeshData};
use sim_state::collision::{BvhNode, Triangle};

mod bvh;
mod import;
mod landable;
mod layout;
mod lod;

pub mod drone;

pub use landable::Landable;
pub use layout::CityObject;

const LAYOUT_FILE: &str = "layout.json";

pub struct CityScene {
    pub meshes: Vec<MeshData>,
    /// Unique-material index of each mesh in `meshes` (render object id = mesh + 1).
    pub mesh_materials: Vec<u32>,
    pub material_count: u32,
    pub instances: Vec<Instance>,
    pub nodes: Vec<BvhNode>,
    pub triangles: Vec<Triangle>,
    pub half_extent: f32,
    pub landable: Landable,
    /// `layout.json` class names; `objects[i].class` indexes this list.
    pub classes: Vec<String>,
    /// Placed assets with world AABBs, in layout order (the object index of episodes).
    pub objects: Vec<CityObject>,
    pub fingerprint: String,
}

impl CityScene {
    pub fn load(path: &Path) -> Result<Self> {
        let layout = std::fs::read(path.join(LAYOUT_FILE)).context("reading city layout")?;
        let json: serde_json::Value = serde_json::from_slice(&layout)?;
        let half_extent = json["city_half_extent_m"].as_f64().context("layout lacks city_half_extent_m")? as f32;
        ensure!(half_extent.is_finite() && half_extent > 0.0, "invalid city half extent");
        let mut hash = Sha256::new();
        hash_file(&mut hash, LAYOUT_FILE, &layout);
        let classes = json["classes"].as_array().context("layout lacks classes")?;
        let objects = layout::objects(&json, classes)?;
        let mut importer = import::Importer::default();
        for (name, class_name) in import::ASSETS {
            let class = layout::class_index(classes, class_name)?;
            let bytes = std::fs::read(path.join(name)).with_context(|| format!("reading {name}"))?;
            hash_file(&mut hash, name, &bytes);
            importer.import_glb(&bytes, name, class)?;
        }
        let (chunks, mut triangles) = importer.finish();
        ensure!(!triangles.is_empty(), "city contains no triangles");
        ensure!(triangles.len() <= u32::MAX as usize, "city triangle count exceeds collision ABI");
        let landable = landable::landable_plane(&triangles)?;

        let mut material_ids: BTreeMap<import::MaterialKey, u32> = BTreeMap::new();
        let mut mesh_materials = Vec::with_capacity(chunks.len());
        let mut meshes = Vec::with_capacity(chunks.len());
        for (key, mut mesh) in chunks {
            let next = material_ids.len() as u32;
            mesh_materials.push(*material_ids.entry(key).or_insert(next));
            mesh.lods = lod::levels_of_detail(&mesh)?;
            meshes.push(mesh);
        }
        let instances = (0..meshes.len())
            .map(|mesh| {
                let mut instance = Instance::static_mesh(mesh);
                instance.material.color = [1.0; 4];
                instance.object_id = mesh as u32 + 1;
                instance
            })
            .collect();
        let mut nodes = Vec::with_capacity(bvh::node_capacity(triangles.len()));
        bvh::build(&mut triangles, 0, &mut nodes);
        Ok(Self {
            meshes,
            mesh_materials,
            material_count: material_ids.len() as u32,
            instances,
            nodes,
            triangles,
            half_extent,
            landable,
            classes: classes.iter().map(|c| c.as_str().unwrap_or_default().to_owned()).collect(),
            objects,
            fingerprint: format!("sha256:{:x}", hash.finalize()),
        })
    }

    /// Bit k of `ignore` skips triangles of class k; the BVH is still traversed in full.
    pub fn sweep_hits(&self, from: [f32; 3], to: [f32; 3], radius: f32, ignore: u32) -> bool {
        // The immutable vectors own every node/range visited by the shared
        // stackless CPU/CUDA implementation for the duration of this call.
        unsafe {
            sim_state::collision::sweep_hits(
                self.nodes.as_ptr(),
                self.nodes.len() as u32,
                self.triangles.as_ptr(),
                from,
                to,
                radius,
                ignore,
            )
        }
    }
}

fn hash_file(hash: &mut Sha256, name: &str, bytes: &[u8]) {
    hash.update((name.len() as u64).to_le_bytes());
    hash.update(name.as_bytes());
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::verify;
    use sim_render::MAX_LODS;

    fn face_positions(mesh: &MeshData, face: &[u32]) -> [u32; 9] {
        let a = mesh.vertices[face[0] as usize].position;
        let b = mesh.vertices[face[1] as usize].position;
        let c = mesh.vertices[face[2] as usize].position;
        [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]].map(f32::to_bits)
    }

    #[test]
    #[ignore = "requires generated assets/city; geometry agreement is an explicit asset smoke check"]
    fn real_city_render_and_collision_geometry_agree() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../assets/city");
        let scene = CityScene::load(&path).unwrap();
        verify(&scene.nodes, &scene.triangles);
        let mut render_faces: Vec<_> = scene
            .meshes
            .iter()
            .flat_map(|mesh| mesh.indices.chunks_exact(3).map(move |face| face_positions(mesh, face)))
            .collect();
        let mut collision_faces: Vec<_> = scene
            .triangles
            .iter()
            .map(|t| [t.a[0], t.a[1], t.a[2], t.b[0], t.b[1], t.b[2], t.c[0], t.c[1], t.c[2]].map(f32::to_bits))
            .collect();
        render_faces.sort_unstable();
        collision_faces.sort_unstable();
        assert_eq!(render_faces, collision_faces);
    }

    #[test]
    #[ignore = "requires generated assets/city; prints level-of-detail statistics"]
    fn real_city_level_of_detail_statistics() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../assets/city");
        let scene = CityScene::load(&path).unwrap();
        let full: usize = scene.meshes.iter().map(|m| m.indices.len() / 3).sum();
        let with_lods = scene.meshes.iter().filter(|m| !m.lods.is_empty()).count();
        println!("chunks {} with levels {with_lods}, triangles {full}", scene.meshes.len());
        for level in 0..MAX_LODS {
            let (mut triangles, mut errors) = (0usize, Vec::new());
            for mesh in &scene.meshes {
                // A chunk without this level keeps drawing its coarsest available level.
                let lod = mesh.lods.get(level).or(mesh.lods.last());
                triangles += lod.map_or(mesh.indices.len(), |lod| lod.indices.len()) / 3;
                if let Some(lod) = mesh.lods.get(level) {
                    errors.push(lod.error);
                }
            }
            errors.sort_by(f32::total_cmp);
            let quantile = |p: f32| errors.get(((errors.len() as f32 - 1.0) * p) as usize).copied().unwrap_or(f32::NAN);
            println!(
                "level {}: chunks {} triangles if all chunks use it {} ({:.1}%), error m p10 {:.3} p50 {:.3} p90 {:.3}",
                level + 1,
                errors.len(),
                triangles,
                100.0 * triangles as f32 / full as f32,
                quantile(0.1),
                quantile(0.5),
                quantile(0.9)
            );
        }
    }
}
