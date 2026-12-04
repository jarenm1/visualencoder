//! Levels of detail for render chunks: quadric levels that keep border and colour seams, then sloppy
//! levels for far views.
//!
//! Near levels keep topology and colour seams; far levels use vertex clustering (sloppy), which
//! ignores topology and seams but reaches any triangle budget.
use std::collections::HashMap;

use anyhow::{Result, anyhow};
use sim_render::{MAX_LODS, MeshData, MeshLod, MeshVertex};

/// Target fractions of a chunk's triangles for the quadric levels.
const LOD_FRACTIONS: [f32; 2] = [0.5, 0.25];
/// Target fractions for the sloppy levels; fills the rest of the `MAX_LODS` budget.
const LOD_SLOPPY_FRACTIONS: [f32; MAX_LODS - 2] = [0.1, 0.03];
/// A level is kept only if it removes at least this fraction of the previous level's triangles.
const LOD_MIN_SAVING: f32 = 0.15;
/// Chunks below this triangle count keep only the full-detail mesh.
const LOD_MIN_TRIANGLES: usize = 32;
/// UV distance at which two copies of one corner count as different palette colours.
const LOD_UV_SEAM: f32 = 1e-4;
/// Quadric levels take no error cap; the triangle budget alone decides.
const NO_ERROR_CAP: f32 = f32::MAX;
/// Sloppy levels take a relative error cap; 1.0 means no cap.
const SLOPPY_TARGET_ERROR: f32 = 1.0;

/// Quadric-simplified levels of detail of one chunk (meshoptimizer), over the chunk's own
/// vertices so render object IDs and materials are unchanged. Open borders (where an object is
/// split between chunks) stay locked, so neighbouring chunks at different levels do not crack.
/// Errors are absolute (metres) and nondecreasing.
pub(crate) fn levels_of_detail(mesh: &MeshData) -> Result<Vec<MeshLod>> {
    let triangles = mesh.indices.len() / 3;
    if triangles < LOD_MIN_TRIANGLES {
        return Ok(Vec::new());
    }
    let positions = meshopt::VertexDataAdapter::new(
        bytemuck::cast_slice(&mesh.vertices),
        std::mem::size_of::<MeshVertex>(),
        0,
    )
    .map_err(|error| anyhow!("simplifier vertex layout: {error}"))?;
    let locks = seam_locks(&mesh.vertices);
    let mut levels = LevelList::new(mesh.indices.len());
    for fraction in LOD_FRACTIONS {
        // Positions only: the reported error is the geometric deviation in metres.
        let mut error = 0.0f32;
        let options = meshopt::SimplifyOptions::LockBorder
            | meshopt::SimplifyOptions::ErrorAbsolute
            | meshopt::SimplifyOptions::Permissive;
        let indices = meshopt::simplify_with_locks(
            &mesh.indices,
            &positions,
            &locks,
            target_index_count(triangles, fraction),
            NO_ERROR_CAP,
            options,
            Some(&mut error),
        );
        levels.keep(indices, error);
    }
    // Sloppy error is relative to the mesh extent; the scale converts it to metres.
    let scale = meshopt::simplify_scale(&positions);
    for fraction in LOD_SLOPPY_FRACTIONS {
        let mut error = 0.0f32;
        let indices = meshopt::simplify_sloppy(
            &mesh.indices,
            &positions,
            target_index_count(triangles, fraction),
            SLOPPY_TARGET_ERROR,
            Some(&mut error),
        );
        levels.keep(indices, error * scale);
    }
    Ok(levels.lods)
}

fn target_index_count(triangles: usize, fraction: f32) -> usize {
    ((triangles as f32 * fraction) as usize).max(1) * 3
}

/// Locks every vertex whose position has copies with different UVs. Flat-shaded palette assets
/// duplicate every corner per face. Copies that differ only in normal may collapse (Permissive);
/// copies with different UVs sit on a colour boundary and are protected, so palette colour regions
/// keep their exact outlines.
fn seam_locks(vertices: &[MeshVertex]) -> Vec<meshopt::SimplifyVertex> {
    let mut first_uv: HashMap<[u32; 3], [f32; 2]> = HashMap::new();
    let mut seams: HashMap<[u32; 3], bool> = HashMap::new();
    for vertex in vertices {
        let key = vertex.position.map(f32::to_bits);
        let uv = *first_uv.entry(key).or_insert(vertex.uv);
        let seam = seams.entry(key).or_insert(false);
        *seam |= (uv[0] - vertex.uv[0]).abs() > LOD_UV_SEAM || (uv[1] - vertex.uv[1]).abs() > LOD_UV_SEAM;
    }
    vertices
        .iter()
        .map(|vertex| {
            if seams[&vertex.position.map(f32::to_bits)] {
                meshopt::SimplifyVertex::Protect
            } else {
                meshopt::SimplifyVertex::None
            }
        })
        .collect()
}

/// Accepts simplified levels in order. A level must shrink the previous one by `LOD_MIN_SAVING`,
/// and its error never drops below the previous level's error.
struct LevelList {
    lods: Vec<MeshLod>,
    previous_indices: usize,
}

impl LevelList {
    fn new(full_indices: usize) -> Self {
        Self { lods: Vec::new(), previous_indices: full_indices }
    }

    fn keep(&mut self, indices: Vec<u32>, error: f32) {
        if indices.is_empty() || indices.len() as f32 > self.previous_indices as f32 * (1.0 - LOD_MIN_SAVING) {
            return;
        }
        self.previous_indices = indices.len();
        let floor = self.lods.last().map_or(0.0, |lod| lod.error);
        self.lods.push(MeshLod { indices, error: error.max(floor) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_keep_only_real_savings_with_nondecreasing_error() {
        let mut levels = LevelList::new(300);
        levels.keep(vec![0; 200], 0.5);
        levels.keep(vec![0; 100], 0.2);
        levels.keep(vec![0; 90], 0.9);
        levels.keep(Vec::new(), 0.9);
        let kept: Vec<(usize, f32)> = levels.lods.iter().map(|lod| (lod.indices.len(), lod.error)).collect();
        assert_eq!(kept, [(200, 0.5), (100, 0.5)]);
    }
}
