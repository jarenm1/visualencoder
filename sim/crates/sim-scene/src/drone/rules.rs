//! The generation rules recorded alongside each catalogue, as the JSON the trainer and reports read.
use serde_json::json;
use sim_state::drone::{self, BUCKETS, EpisodeSpec};

use super::config::*;
use super::Ctx;
use crate::CityScene;

pub(super) fn catalog_rules(scene: &CityScene, ctx: &Ctx, size: usize, counts: [usize; BUCKETS],
    episodes: &[EpisodeSpec]) -> serde_json::Value {
    let pool_sizes: serde_json::Map<_, _> = TARGET_CLASSES.iter().zip(&ctx.pools)
        .map(|(name, pool)| (name.to_string(), json!(pool.len()))).collect();
    let mut class_episodes = vec![0usize; scene.classes.len()];
    for episode in episodes {
        class_episodes[episode.stats[2] as usize] += 1;
    }
    let class_episodes: serde_json::Map<_, _> = scene.classes.iter().zip(class_episodes)
        .filter(|(_, count)| *count > 0).map(|(name, count)| (name.clone(), json!(count))).collect();
    json!({
        "style": ctx.style,
        "seed": ctx.seed,
        "candidates": size,
        "landable": { "height_m": scene.landable.height, "triangles": scene.landable.triangles,
            "non_level_triangles": scene.landable.non_level },
        "district": { "min": ctx.district.min, "max": ctx.district.max, "exclusions": ctx.district.exclusions },
        "out_of_bounds": { "margin_m": DISTRICT_MARGIN, "ceiling_y_m": drone::CEILING },
        "start": {
            "landed_fraction": LANDED_PROBABILITY,
            "landed_height_m": drone::RADIUS,
            "landed_clearance_m": drone::RADIUS,
            "flying_height_m": FLYING_HEIGHT,
            "flying_clearance_m": FLYING_CLEARANCE,
            "open_air": format!("rejected when rays up and in {ENCLOSURE_DIRECTIONS} horizontal directions all hit geometry within {ENCLOSURE_PROBE_M} m (inside a hollow building)"),
            "tilt_max_rad": START_TILT_RAD,
            "speed_max_mps": START_SPEED,
            "rate_max_rps": START_RATE,
            "box_distance_m": ctx.start_distance,
            "flying_thrust": "hover",
        },
        "target": {
            "classes": TARGET_CLASSES,
            "class_choice": "uniform over target classes present in the district, then uniform object",
            "eligible_objects": pool_sizes,
            "episodes_by_class": class_episodes,
            "min_extent_m": MIN_TARGET_EXTENT,
            "placement": "object AABB wholly inside the district minus the margin",
            "isolation": { "classes": ISOLATED_CLASSES, "min_same_class_gap_m": ISOLATION_GAP },
            "success": {
                "standoff_max_m": drone::STANDOFF_MAX,
                "hold_speed_max_mps": drone::HOLD_SPEED,
                "hold_steps": drone::HOLD_STEPS,
                "facing": "box anchor (box point nearest the camera ray) inside the frustum and unoccluded",
            },
        },
        "goal_reference": {
            "start_view_probability_if_visible": START_REFERENCE_PROBABILITY,
            "box_distance_m": REFERENCE_BOX_DISTANCE,
            "height_above_landable_m": REFERENCE_HEIGHT,
            "jitter_rad": REFERENCE_JITTER_RAD,
            "clearance_m": REFERENCE_CLEARANCE,
            "min_visible_fraction": REFERENCE_MIN_VISIBLE,
            "camera": "level (roll-free), world up",
            "crop": { "margin_per_side": CROP_MARGIN, "min_projected_extent": MIN_PROJECTED, "max_side": CROP_MAX,
                "shape": "square in normalized units (4:3 in pixels), shifted inside the frame" },
        },
        "camera": {
            "aspect": CATALOG_ASPECT,
            "vfov_rad": drone::CAMERA_VFOV_RAD,
            "near_m": drone::CAMERA_NEAR,
            "far_m": drone::CAMERA_FAR,
        },
        "visibility": {
            "box_samples": BOX_SAMPLES,
            "occlusion": "radius-0 segment eye to 2 cm before the target box, over non-landable triangles",
            "visible_min_fraction": BUCKET_EDGES[0],
            "partial_min_fraction": BUCKET_EDGES[1],
        },
        "min_bucket": MIN_BUCKET,
        "bucket_counts": counts,
    })
}
