//! Start and goal placement: rejection-sampled drone starts near a target, and the goal
//! reference camera that sees it.
use glam::Vec3;
use sim_state::collision::LANDABLE;
use sim_state::drone::{self, box_distance};

use super::config::*;
use super::math::{Rng, quat_axis_angle, quat_mul};
use super::visibility::{View, bucket_of, crop_rect, visible_fraction};
use super::{Candidate, Ctx};
use crate::CityScene;

/// A hollow building's interior passes the clearance sweep, but no flight leaves it (the solvability
/// verifier found 17% of test starts inside suburban houses). A start is enclosed when the rays
/// straight up and in eight horizontal directions all hit geometry within ENCLOSURE_PROBE_M.
fn enclosed(scene: &CityScene, start: Vec3) -> bool {
    let blocked = |direction: Vec3| {
        scene.sweep_hits(start.to_array(), (start + direction * ENCLOSURE_PROBE_M).to_array(), 0.0, LANDABLE)
    };
    blocked(Vec3::Y) && (0..ENCLOSURE_DIRECTIONS).all(|k| {
        let angle = k as f32 * core::f32::consts::FRAC_PI_4;
        blocked(Vec3::new(angle.cos(), 0.0, angle.sin()))
    })
}

pub(super) fn attempt(ctx: &Ctx, object: u32, rng: &mut Rng) -> Option<Candidate> {
    let scene = ctx.scene;
    let plane = scene.landable.height;
    let target = &scene.objects[object as usize];
    let (center, half) = (target.center, target.half);
    let radius = (half.x * half.x + half.z * half.z).sqrt();

    // Start: landed on the plane or flying, at a box distance inside the start range.
    let landed = rng.unit() < LANDED_PROBABILITY;
    let start_y = if landed { plane + drone::RADIUS } else { plane + rng.range(FLYING_HEIGHT[0], FLYING_HEIGHT[1]) };
    let bearing = rng.range(0.0, core::f32::consts::TAU);
    let reach = rng.range(radius + ctx.start_distance[0], radius + ctx.start_distance[1]);
    let start = Vec3::new(center.x + reach * bearing.cos(), start_y, center.z + reach * bearing.sin());
    let distance = box_distance(start.to_array(), center.to_array(), half.to_array());
    if !(ctx.start_distance[0]..=ctx.start_distance[1]).contains(&distance)
        || !ctx.district.contains([start.x, start.z], DISTRICT_MARGIN) {
        return None;
    }
    let clearance = if landed { drone::RADIUS } else { FLYING_CLEARANCE };
    if scene.sweep_hits(start.to_array(), start.to_array(), clearance, LANDABLE) || enclosed(scene, start) {
        return None;
    }

    // Attitude: yaw about world up, then a tilt of at most 15 degrees about a horizontal axis.
    let yaw = quat_axis_angle(Vec3::Y, rng.range(0.0, core::f32::consts::TAU));
    let rotation = if landed {
        yaw
    } else {
        let azimuth = rng.range(0.0, core::f32::consts::TAU);
        let axis = Vec3::new(azimuth.cos(), 0.0, azimuth.sin());
        quat_mul(quat_axis_angle(axis, rng.range(0.0, START_TILT_RAD)), yaw)
    };
    let (velocity, rates) = if landed {
        (Vec3::ZERO, Vec3::ZERO)
    } else {
        (rng.in_ball(START_SPEED), rng.in_ball(START_RATE))
    };

    let (eye_offset, forward, up) = drone::camera_basis(rotation);
    let forward = Vec3::from_array(forward);
    let up = Vec3::from_array(up);
    let start_view = View { eye: start + Vec3::from_array(eye_offset), forward, up, right: forward.cross(up) };
    let fraction = visible_fraction(scene, &start_view, center, half);
    let bucket = bucket_of(fraction);

    // Goal reference: the start view (level copy) or an independent viewpoint of the object,
    // whichever gives a valid crop (the start view of a close building may not).
    let start_reference = (bucket == 0 && rng.unit() < START_REFERENCE_PROBABILITY).then(|| {
        let level = View::level(start_view.eye, start_view.forward);
        (level, visible_fraction(scene, &level, center, half))
    }).filter(|(view, visible)| *visible >= REFERENCE_MIN_VISIBLE && crop_rect(view, center, half).is_some());
    let (reference, reference_fraction) = match start_reference {
        Some(reference) => reference,
        None => reference_view(ctx, center, half, radius, rng)?,
    };
    let crop = crop_rect(&reference, center, half)?;

    Some(Candidate {
        bucket,
        episode: drone::EpisodeSpec {
            start_position: start.extend(0.0).to_array(),
            start_rotation: rotation,
            start_velocity: velocity.extend(0.0).to_array(),
            start_rates: rates.extend(0.0).to_array(),
            target: center.extend(0.0).to_array(),
            target_half: half.extend(0.0).to_array(),
            reference_eye: reference.eye.extend(0.0).to_array(),
            reference_forward: reference.forward.extend(0.0).to_array(),
            crop,
            meta: [object, bucket as u32, landed as u32, 0],
            stats: [fraction, distance, target.class as f32, reference_fraction],
        },
    })
}

/// A level camera near the object that sees at least half of its box samples and frames it
/// in a valid goal crop.
fn reference_view(ctx: &Ctx, center: Vec3, half: Vec3, radius: f32, rng: &mut Rng) -> Option<(View, f32)> {
    let scene = ctx.scene;
    let plane = scene.landable.height;
    for _ in 0..REFERENCE_ATTEMPTS {
        let bearing = rng.range(0.0, core::f32::consts::TAU);
        let reach = rng.range(radius + REFERENCE_BOX_DISTANCE[0], radius + REFERENCE_BOX_DISTANCE[1]);
        let height = plane + rng.range(REFERENCE_HEIGHT[0], REFERENCE_HEIGHT[1]);
        let eye = Vec3::new(center.x + reach * bearing.cos(), height, center.z + reach * bearing.sin());
        let distance = box_distance(eye.to_array(), center.to_array(), half.to_array());
        if !(REFERENCE_BOX_DISTANCE[0]..=REFERENCE_BOX_DISTANCE[1]).contains(&distance)
            || !ctx.district.contains([eye.x, eye.z], DISTRICT_MARGIN)
            || scene.sweep_hits(eye.to_array(), eye.to_array(), REFERENCE_CLEARANCE, LANDABLE) {
            continue;
        }
        let toward = (center - eye).normalize();
        let yaw = rng.range(-REFERENCE_JITTER_RAD, REFERENCE_JITTER_RAD);
        let pitch = (toward.y.asin() + rng.range(-REFERENCE_JITTER_RAD, REFERENCE_JITTER_RAD))
            .clamp(-MAX_REFERENCE_PITCH_RAD, MAX_REFERENCE_PITCH_RAD);
        let heading = toward.z.atan2(toward.x) + yaw;
        let forward = Vec3::new(pitch.cos() * heading.cos(), pitch.sin(), pitch.cos() * heading.sin());
        let view = View::level(eye, forward);
        let fraction = visible_fraction(scene, &view, center, half);
        if fraction >= REFERENCE_MIN_VISIBLE && crop_rect(&view, center, half).is_some() {
            return Some((view, fraction));
        }
    }
    None
}
