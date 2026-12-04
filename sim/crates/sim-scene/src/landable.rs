//! Landable collision surface: a level band check and a summary of its height and slope.
use anyhow::{Result, ensure};
use glam::Vec3;
use sim_state::collision::{LANDABLE, Triangle};

/// Every landable vertex must lie within this band of y = 0.
const LEVEL_BAND: f32 = 0.25;
/// Landable triangles with |n_y| / |n| at or below this cosine are counted as non-level (curbs, steps).
const LEVEL_COS: f32 = 0.98;
/// Normals shorter than this are degenerate and never counted as non-level.
const MIN_NORMAL_LENGTH: f32 = 1e-6;

/// Landable geometry. Every landable vertex lies within the level band, so the plane at
/// `height` (the highest landable vertex) is at or above every landable feature.
#[derive(Clone, Copy, Debug)]
pub struct Landable {
    pub height: f32,
    pub triangles: usize,
    pub non_level: usize,
}

/// Verifies that every landable vertex lies in the level band and summarises the landable
/// surface. Zero-area triangles still constrain the band but do not count as non-level.
pub(crate) fn landable_plane(triangles: &[Triangle]) -> Result<Landable> {
    let mut height = f32::NEG_INFINITY;
    let mut landable = Landable { height: 0.0, triangles: 0, non_level: 0 };
    for triangle in triangles {
        // Triangle `a` carries the collision class in its fourth lane.
        let class = triangle.a[3] as u32;
        if class >= u32::BITS || (LANDABLE >> class) & 1 == 0 {
            continue;
        }
        let points = [triangle.a, triangle.b, triangle.c].map(|p| Vec3::new(p[0], p[1], p[2]));
        for point in points {
            ensure!(point.y.abs() <= LEVEL_BAND, "landable vertex at y = {} lies outside the level band", point.y);
            height = height.max(point.y);
        }
        landable.triangles += 1;
        let normal = (points[1] - points[0]).cross(points[2] - points[0]);
        let length = normal.length();
        if length >= MIN_NORMAL_LENGTH && (normal.y / length).abs() <= LEVEL_COS {
            landable.non_level += 1;
        }
    }
    ensure!(landable.triangles > 0, "city has no landable triangles");
    landable.height = height;
    Ok(landable)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(y: f32, class: f32) -> Triangle {
        Triangle { a: [0.0, y, 0.0, class], b: [1.0, y, 0.0, 0.0], c: [0.0, y, 1.0, 0.0] }
    }

    #[test]
    fn landable_plane_accepts_any_orientation_inside_band_and_rejects_outside() {
        let level = landable_plane(&[flat(0.1, 1.0), flat(0.2, 2.0), flat(0.5, 3.0)]).unwrap();
        assert_eq!((level.height, level.triangles, level.non_level), (0.2, 2, 0));
        let curb = Triangle { a: [0.0, 0.0, 0.0, 2.0], b: [1.0, 0.0, 0.0, 0.0], c: [0.0, 0.25, 0.5, 0.0] };
        let step = landable_plane(&[curb]).unwrap();
        assert_eq!((step.height, step.triangles, step.non_level), (0.25, 1, 1));
        let slope = Triangle { a: [0.0, 0.0, 0.0, 1.0], b: [1.0, 0.0, 0.0, 0.0], c: [0.0, 1.0, 1.0, 0.0] };
        assert!(landable_plane(&[slope]).is_err());
        assert!(landable_plane(&[flat(0.5, 1.0)]).is_err());
        assert!(landable_plane(&[flat(0.0, 3.0)]).is_err());
    }
}
