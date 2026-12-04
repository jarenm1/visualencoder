//! Visibility of a target from a camera (box-surface sampling with occlusion) and goal crops.
use glam::Vec3;
use sim_state::collision::LANDABLE;
use sim_state::drone::{self, segment_box_entry};

use super::config::*;
use super::math::radical_inverse;
use crate::CityScene;

/// A roll-free or body camera: eye and orthonormal forward/up/right.
#[derive(Clone, Copy)]
pub(super) struct View {
    pub(super) eye: Vec3,
    pub(super) forward: Vec3,
    pub(super) up: Vec3,
    pub(super) right: Vec3,
}

impl View {
    /// Roll-free camera looking along `forward` (world up stays up in the image).
    pub(super) fn level(eye: Vec3, forward: Vec3) -> Self {
        let forward = forward.normalize();
        let right = forward.cross(Vec3::Y).normalize();
        Self { eye, forward, up: right.cross(forward), right }
    }
}

/// Bucket of a target's visible fraction: 0 fully visible, 1 partially visible, 2 barely visible.
pub(super) fn bucket_of(fraction: f32) -> usize {
    if fraction >= BUCKET_EDGES[0] {
        0
    } else if fraction >= BUCKET_EDGES[1] {
        1
    } else {
        2
    }
}

/// Fraction of box-surface samples inside the frustum whose sight line reaches the box
/// unobstructed by non-landable geometry. The line stops `OCCLUSION_STOP_M` before the box, so
/// the object's own triangles never count as occluders.
pub(super) fn visible_fraction(scene: &CityScene, view: &View, center: Vec3, half: Vec3) -> f32 {
    let half_tan = (drone::CAMERA_VFOV_RAD * 0.5).tan();
    let visible = box_samples(half).into_iter().filter(|&s| {
        let point = center + s;
        let d = point - view.eye;
        let depth = d.dot(view.forward);
        if !(drone::CAMERA_NEAR..=drone::CAMERA_FAR).contains(&depth) {
            return false;
        }
        let half_h = depth * half_tan;
        if d.dot(view.up).abs() > half_h || d.dot(view.right).abs() > half_h * CATALOG_ASPECT {
            return false;
        }
        let entry = segment_box_entry(view.eye.to_array(), point.to_array(), center.to_array(), half.to_array());
        let stop = (entry.max(0.0) - OCCLUSION_STOP_M / d.length()).max(0.0);
        stop == 0.0 || !scene.sweep_hits(view.eye.to_array(), (view.eye + d * stop).to_array(), 0.0, LANDABLE)
    }).count();
    visible as f32 / BOX_SAMPLES as f32
}

/// Area-stratified sample points on the faces of a box with half extents `half`, relative
/// to its centre.
fn box_samples(half: Vec3) -> Vec<Vec3> {
    // Faces: +-x (area y*z), +-y (x*z), +-z (x*y).
    let areas = [half.y * half.z, half.y * half.z, half.x * half.z, half.x * half.z, half.x * half.y, half.x * half.y];
    let total: f32 = areas.iter().sum();
    (0..BOX_SAMPLES).map(|k| {
        let goal = (k as f32 + 0.5) / BOX_SAMPLES as f32 * total;
        let mut acc = 0.0;
        let mut face = areas.len() - 1;
        for (i, area) in areas.iter().enumerate() {
            acc += area;
            if acc >= goal {
                face = i;
                break;
            }
        }
        let u = 2.0 * radical_inverse(k as u64, 2) - 1.0;
        let v = 2.0 * radical_inverse(k as u64, 3) - 1.0;
        let sign = if face % 2 == 0 { 1.0 } else { -1.0 };
        match face / 2 {
            0 => Vec3::new(sign * half.x, u * half.y, v * half.z),
            1 => Vec3::new(u * half.x, sign * half.y, v * half.z),
            _ => Vec3::new(u * half.x, v * half.y, sign * half.z),
        }
    }).collect()
}

/// Normalized goal crop `[x0, y0, x1, y1]` (top-left origin) around the box's projection,
/// grown by `CROP_MARGIN`, squared, and shifted inside the frame. None when a box corner lies
/// behind the near plane, the object projects smaller than `MIN_PROJECTED`, or the crop would
/// exceed `CROP_MAX` of the frame.
pub(super) fn crop_rect(view: &View, center: Vec3, half: Vec3) -> Option<[f32; 4]> {
    let half_tan = (drone::CAMERA_VFOV_RAD * 0.5).tan();
    let (mut u0, mut v0, mut u1, mut v1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for corner in 0..8 {
        let sign = |bit: usize| if corner & bit == 0 { -1.0 } else { 1.0 };
        let point = center + Vec3::new(sign(1) * half.x, sign(2) * half.y, sign(4) * half.z);
        let d = point - view.eye;
        let depth = d.dot(view.forward);
        if depth <= drone::CAMERA_NEAR {
            return None;
        }
        let x = d.dot(view.right) / (depth * half_tan * CATALOG_ASPECT);
        let y = d.dot(view.up) / (depth * half_tan);
        let (u, v) = (0.5 * (x + 1.0), 0.5 * (1.0 - y));
        u0 = u0.min(u);
        u1 = u1.max(u);
        v0 = v0.min(v);
        v1 = v1.max(v);
    }
    let (u0, u1, v0, v1) = (u0.clamp(0.0, 1.0), u1.clamp(0.0, 1.0), v0.clamp(0.0, 1.0), v1.clamp(0.0, 1.0));
    let extent = (u1 - u0).max(v1 - v0);
    let side = extent * (1.0 + 2.0 * CROP_MARGIN);
    if extent < MIN_PROJECTED || side > CROP_MAX {
        return None;
    }
    let x0 = (0.5 * (u0 + u1) - 0.5 * side).clamp(0.0, 1.0 - side);
    let y0 = (0.5 * (v0 + v1) - 0.5 * side).clamp(0.0, 1.0 - side);
    Some([x0, y0, x0 + side, y0 + side])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_samples_lie_on_faces() {
        let half = Vec3::new(1.0, 3.0, 0.5);
        let samples = box_samples(half);
        assert_eq!(samples.len(), BOX_SAMPLES);
        for p in samples {
            let on_face = (p.x.abs() - half.x).abs() < 1e-5 || (p.y.abs() - half.y).abs() < 1e-5
                || (p.z.abs() - half.z).abs() < 1e-5;
            let inside = p.abs().cmple(half + 1e-5).all();
            assert!(on_face && inside, "sample {p:?} is off the box surface");
        }
    }

    #[test]
    fn crop_frames_a_centred_box_as_a_square() {
        let view = View::level(Vec3::new(0.0, 1.0, 10.0), Vec3::new(0.0, 0.0, -1.0));
        let crop = crop_rect(&view, Vec3::new(0.0, 1.0, 0.0), Vec3::splat(1.0)).unwrap();
        let (w, h) = (crop[2] - crop[0], crop[3] - crop[1]);
        assert!((w - h).abs() < 1e-6 && w < 0.5);
        assert!(((crop[0] + crop[2]) * 0.5 - 0.5).abs() < 1e-5 && ((crop[1] + crop[3]) * 0.5 - 0.5).abs() < 1e-5);
        // No goal from a box enclosing the camera, one too far to recognize, or one filling the frame.
        assert_eq!(crop_rect(&view, Vec3::new(0.0, 1.0, 10.0), Vec3::splat(2.0)), None);
        assert_eq!(crop_rect(&view, Vec3::new(0.0, 1.0, -200.0), Vec3::splat(0.5)), None);
        assert_eq!(crop_rect(&view, Vec3::new(0.0, 1.0, 5.0), Vec3::splat(3.0)), None);
    }
}
