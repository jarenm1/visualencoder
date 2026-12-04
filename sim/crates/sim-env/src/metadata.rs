//! City-drone task metadata: the JSON document returned by `sim_env_metadata`.
//! Text is kept byte-identical to the Python reader contract.

use std::{ffi::CString, path::Path};

use anyhow::Result;
use sim_scene::{CityScene, drone};
use sim_state::drone as dynamics;

use crate::task::*;
use crate::CAMERA_ASPECT;

pub(crate) fn task_metadata(city: &CityScene, catalog: &drone::Catalog, district: &drone::District, city_path: &Path,
    style: u32, control_mode: u32, lod_pixels: f32) -> Result<CString> {
    let exclusions: Vec<serde_json::Value> = district.exclusions.iter()
        .map(|(lo, hi)| serde_json::json!({"min": lo, "max": hi})).collect();
    const SPLIT_NAMES: [&str; 3] = ["train", "validation", "test"];
    let (control_mode_name, action_names, action_scales, action_map): (&str, Vec<&str>, Vec<f32>, &str) =
        if control_mode == CONTROL_RATES {
            ("rates", vec!["thrust", "roll_rate", "pitch_rate", "yaw_rate"],
                vec![dynamics::MAX_THRUST * 0.5, dynamics::MAX_RATES[2], dynamics::MAX_RATES[0], dynamics::MAX_RATES[1]],
                "thrust = (a0 + 1) / 2 * max_thrust_N; omega_cmd_body = [3.5*a2 (x, pitch, +: nose up), 2.0*a3 (y, yaw, +: nose left), -3.5*a1 (z, roll, +: right side down)]")
        } else {
            ("velocity", vec!["forward", "right", "up", "yaw_rate"],
                vec![dynamics::VELOCITY_MAX_HORIZONTAL, dynamics::VELOCITY_MAX_HORIZONTAL, dynamics::VELOCITY_MAX_VERTICAL, dynamics::YAW_RATE_MAX],
                "heading-frame command: horizontal = 4*(a0 forward + a1 right), |(a0,a1)| clamped to 1; up = 2*a2 m/s; yaw_rate = 1.5*a3 rad/s (+: nose left)")
        };
    let mut json = serde_json::json!({
        "abi_version": ABI_VERSION,
        "task": TASK_NAME,
        "city": {
            "path": city_path.display().to_string(),
            "fingerprint": city.fingerprint,
            "half_extent_m": city.half_extent,
            "classes": city.classes,
            "objects": city.objects.len(),
            "materials": city.material_count,
        },
        "action": {
            "dim": ACTION_DIM,
            "control_mode": control_mode_name,
            "order": action_names,
            "scale": action_scales,
            "range": [-1.0, 1.0],
            "map": action_map,
            "nan": "velocity: NaN -> 0; rates: NaN a0 -> -1, other NaN -> 0",
        },
        "control_hz": dynamics::CONTROL_HZ,
        "physics_hz": dynamics::PHYSICS_HZ,
        "substeps": dynamics::SUBSTEPS,
        "horizon": dynamics::HORIZON,
        "dynamics": {
            "gravity": dynamics::GRAVITY,
            "mass": dynamics::MASS,
            "inertia": dynamics::INERTIA,
            "max_thrust": dynamics::MAX_THRUST,
            "thrust_tau": dynamics::THRUST_TAU,
            "rate_tau": dynamics::RATE_TAU,
            "max_rates": dynamics::MAX_RATES,
            "max_torque": dynamics::MAX_TORQUE,
            "drag": dynamics::DRAG,
            "radius": dynamics::RADIUS,
            "hover_throttle": 2.0 * dynamics::GRAVITY * dynamics::MASS / dynamics::MAX_THRUST - 1.0,
            "quaternion_layout": "xyzw, body-to-world",
        },
        "camera": {
            "vertical_fov_rad": dynamics::CAMERA_VFOV_RAD,
            "aspect": CAMERA_ASPECT,
            "uptilt_rad": dynamics::CAMERA_UPTILT_RAD,
            "offset_body_m": dynamics::CAMERA_OFFSET,
            "near_m": dynamics::CAMERA_NEAR,
            "far_m": dynamics::CAMERA_FAR,
        },
        "success": {
            "standoff_max_m": dynamics::STANDOFF_MAX, "hold_speed_mps": dynamics::HOLD_SPEED,
            "hold_steps": dynamics::HOLD_STEPS, "arrival_steps": dynamics::ARRIVAL_STEPS,
            "timing": "success is the first three-second uninterrupted hold and ends the episode; the 40 s horizon otherwise fails it",
            "facing": "anchor (target-box point nearest the camera ray) inside the frustum, sight line clear to 2 cm before the box",
        },
        "landing": {"max_speed_mps": dynamics::LANDING_SPEED, "max_tilt_rad": dynamics::LANDING_TILT_RAD},
        "ceiling_m": dynamics::CEILING,
        "reward": {
            "terms": "search: 0.02 * new observed surface tiles until the target anchor is first in view (or with a precise hint), then (max(d_prev, 3) - max(d_box, 3)); - 0.01 per step; + 3 once on first being near; + 0.1 per holding step; + 10 success / - 10 failure; near = within 6 m of the box and facing it; holding = near and speed <= 1 m/s",
            "done": "success || crash || oob || step >= horizon; no bootstrap",
        },
        "sensors": {
            "dim": SENSOR_DIM,
            "layout": [
                "0-2 gravity direction in body frame",
                "3-5 body rates (+noise sd 0.02) / 3.5",
                "6-8 body velocity (+noise sd 0.1) / 5",
                "9 height above landable surface (+noise sd 0.03) / 10",
                "10-13 last applied action",
                "14-16 hinted target-centre offset in heading frame (x right, y up, z = -forward) / 32; 0 without a hint",
                "17 remaining horizon fraction", "18 hint available (0/1)", "19 hint's claimed radius / 32 (0 without a hint)",
            ],
        },
        "privileged": {
            "dim": PRIVILEGED_DIM,
            "layout": [
                "0-2 target centre in body frame / 32", "3 box distance / 32", "4-6 world velocity / 5",
                "7-9 body rates / 3.5", "10-13 quaternion xyzw", "14 anchor visible (0/1)",
                "15-17 one-hot bucket", "18-19 anchor NDC x,y (0 outside frustum)", "20 anchor in frustum (0/1)",
                "21-23 target half extents / 32", "24 hold progress (steps / hold_steps)",
                "25-28 target box projection [x_min, y_min, x_max, y_max] in NDC (y up) when the anchor is visible, else 0",
            ],
        },
        "diagnostics": {
            "dim": DIAGNOSTIC_DIM,
            "layout": [
                "0-2 position", "3-5 target centre", "6-9 quaternion xyzw", "10-12 world velocity",
                "13 thrust N", "14 target class (layout index)", "15 bucket", "16 catalog index", "17 step",
                "18 landed", "19 start landed", "20 initial box distance", "21 visible fraction at start",
                "22 episode (low 24 bits)", "23 hint mode (0 none, 1 precise, 2 coarse, 3 wrong)", "24-26 target half extents",
                "27 target object (layout index)",
            ],
        },
        "district": {
            "min": district.min,
            "max": district.max,
            "margin_m": DISTRICT_MARGIN,
            "exclusions": exclusions,
        },
        "landable": {
            "height_m": city.landable.height,
            "triangles": city.landable.triangles,
            "non_level": city.landable.non_level,
        },
        "catalog": {
            "size": catalog.episodes.len(),
            "bucket_ranges": catalog.bucket_ranges,
            "rules": catalog.rules,
        },
        "fields": [
            {"index": 0, "name": "rgb", "dtype": "float32", "shape": ["n", 3, "H", "W"]},
            {"index": 1, "name": "sensors", "dtype": "float32", "shape": ["n", SENSOR_DIM]},
            {"index": 2, "name": "reward", "dtype": "float32", "shape": ["n"]},
            {"index": 3, "name": "done", "dtype": "float32", "shape": ["n"]},
            {"index": 4, "name": "success", "dtype": "float32", "shape": ["n"]},
            {"index": 5, "name": "privileged", "dtype": "float32", "shape": ["n", PRIVILEGED_DIM]},
            {"index": 6, "name": "collision", "dtype": "float32", "shape": ["n"]},
            {"index": 7, "name": "episodes", "dtype": "uint64", "shape": ["n"]},
            {"index": 8, "name": "diagnostics", "dtype": "float32", "shape": ["n", DIAGNOSTIC_DIM]},
            {"index": 9, "name": "catalog_index", "dtype": "int32", "shape": ["n"]},
            {"index": 10, "name": "goal_views", "dtype": "float32", "shape": ["n", 3, "H", "W"]},
            {"index": 11, "name": "curriculum", "dtype": "float32", "shape": [CURRICULUM_LANES]},
            {"index": 12, "name": "bucket", "dtype": "float32", "shape": ["n"]},
            {"index": 13, "name": "oob", "dtype": "float32", "shape": ["n"]},
            {"index": 14, "name": "ended_hint", "dtype": "float32", "shape": ["n"]},
            {"index": 15, "name": "goal_crops", "dtype": "float32", "shape": ["n", 4]},
            {"index": 16, "name": "episode_diagnostics", "dtype": "float32", "shape": ["n", 3],
             "layout": ["current unique observed tiles", "ended episode unique observed tiles",
                        "ended episode consecutive hold steps"]},
        ],
    });
    // Flat keys consumed by learner/replay checks (inserted after the macro to
    // stay within json!'s recursion limit).
    json["style"] = style.into();
    json["split"] = SPLIT_NAMES[style as usize].into();
    json["action_dim"] = ACTION_DIM.into();
    json["control_mode"] = control_mode_name.into();
    json["action_names"] = action_names.into();
    json["action_scales"] = action_scales.into();
    json["catalog_size"] = catalog.episodes.len().into();
    json["target_classes"] = drone::TARGET_CLASSES.into();
    if control_mode != CONTROL_RATES {
        json["velocity_loop"] = serde_json::json!({
            "p_gain_per_s": dynamics::VELOCITY_GAIN,
            "drag_feedforward": "a_des = p_gain * (v_cmd - v) + rotate(q, DRAG * R(q)^T v_cmd) / mass (m/s^2); cancels the body-frame linear drag (force = -DRAG * v_body) at the commanded velocity",
            "drag_n_s_per_m": dynamics::DRAG,
            "mass_kg": dynamics::MASS,
        });
    }
    json["hints"] = serde_json::json!({
        "modes": ["none", "precise", "coarse", "wrong"],
        "sampling": "none with probability lanes[3]; else coarse with lanes[5], wrong with lanes[6], precise otherwise",
        "precise_radius_m": HINT_PRECISE_RADIUS, "coarse_radius_m": HINT_COARSE_RADIUS,
        "error": "uniform in the claimed disc (precise, coarse); wrong: HINT_WRONG_ERROR m off while claiming a precise radius",
        "wrong_error_m": HINT_WRONG_ERROR, "vertical_m": HINT_VERTICAL,
    });
    json["appearance"] = serde_json::json!({
        "strength": "curriculum lane 4 in [0, 1]; 0 = plain render",
        "key": "catalog index: an episode and its goal view share one appearance",
        "per_material": "YIQ hue +-0.35 rad, saturation x[0.6, 1.4], value x[0.75, 1.25]",
        "global": "exposure 2^+-0.6, white balance +-12% per channel, contrast +-20%, gamma 2^+-0.3, noise sd <= 0.03",
        "sky": "vertical gradient, blue/overcast top, warm horizon", "fog": "1 - exp(-k depth), k <= 0.02 per m, horizon colour",
        "unchanged": "sun direction and shadows",
    });
    if let Some(fields) = json["fields"].as_array_mut() {
        fields.push(serde_json::json!({"index": 17, "name": "patch_depth", "dtype": "float32", "shape": ["n", "P"],
            "layout": "training label, never actor input: mean planar depth (m) of the samples on the patch's object (of all hits if it names none), 0 if no geometry"}));
        fields.push(serde_json::json!({"index": 18, "name": "patch_object", "dtype": "int32", "shape": ["n", "P"],
            "layout": "training label, never actor input: layout object index hit by most samples, -1 if none"}));
        fields.push(serde_json::json!({"index": 19, "name": "next_catalog", "dtype": "int32", "shape": ["n"],
            "layout": "writable: catalog index the environment's next episode starts from (bucket from the catalog), consumed (reset to -1) at that reset; -1 samples as usual"}));
    }
    json["render"] = serde_json::json!({
        "level_of_detail_px": lod_pixels,
        "level_of_detail": "quadric levels keeping colour seams, then vertex-clustering levels; each camera \
            draws a chunk's coarsest level whose geometric error projects to at most level_of_detail_px pixels",
    });
    json["camera_effects"] = serde_json::json!({
        "scope": "monocular lens and sensor timing, each a per-episode uniform times appearance strength",
        "distortion": format!("radial, source r = r (1 + k r^2), r over the half-diagonal, k <= {LENS_DISTORTION}"),
        "vignette": format!("brightness x (1 - v r^2), v <= {LENS_VIGNETTE}"),
        "motion_blur": format!("{LENS_BLUR_TAPS} taps over exposure <= {LENS_EXPOSURE:.4} s of first-order image motion from body rates"),
        "rolling_shutter": format!("row time offset over readout <= {LENS_READOUT:.4} s, same image motion"),
        "goal_views": "same distortion and vignette, no motion",
        "labels": "patch labels follow the same distortion and rolling shutter; privileged target NDC and boxes stay undistorted",
    });
    json["patch_labels"] = serde_json::json!({
        "patch_px": PATCH, "samples": LABEL_SIDE * LABEL_SIDE, "min_hits": LABEL_MIN_HITS,
        "object_margin_m": LABEL_MARGIN,
        "object": "smallest layout box (grown by the margin) containing the depth hit point",
    });
    json["city_fingerprint"] = city.fingerprint.clone().into();
    json["city_path"] = city_path.display().to_string().into();
    Ok(CString::new(json.to_string())?)
}
