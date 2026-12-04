//! Catalogue rules: district geometry, target eligibility, start and goal placement, and visibility
//! limits. Most values are also recorded in the catalogue's `rules` JSON.

/// Layout classes that can be targets: the discrete, solid objects of the city.
pub const TARGET_CLASSES: [&str; 4] = ["building", "vehicle", "vegetation", "prop"];
/// Box-surface sample points per visibility estimate.
pub(super) const BOX_SAMPLES: usize = 64;
/// Visible fraction thresholds: bucket 0 at or above the first, bucket 1 at or above the second.
pub(super) const BUCKET_EDGES: [f32; 2] = [0.5, 0.05];
pub(super) const MIN_BUCKET: usize = 512;
pub(super) const MIN_CANDIDATES: usize = 4096;
/// Placement attempts per drawn object, and object draws per candidate.
pub(super) const MAX_ATTEMPTS: u32 = 32;
pub(super) const MAX_OBJECTS: u32 = 64;
/// Validation and test districts are 96 m squares, so their half size is 48 m.
pub(super) const DISTRICT_HALF: f32 = 48.0;
/// The validation and test squares are centred at this fraction of the city half extent.
pub(super) const SPLIT_CENTRE_FRACTION: f32 = 0.4;
pub(super) const EXCLUSION_MARGIN: f32 = 16.0;
pub(super) const DISTRICT_MARGIN: f32 = 2.0;
/// Targets need at least this extent (metres) along some axis.
pub(super) const MIN_TARGET_EXTENT: f32 = 0.5;
/// Classes whose members look alike and stand in clusters (forest trees, rocks, lamps) must
/// be at least `ISOLATION_GAP` metres (horizontal box gap) from any object of their class,
/// so a goal crop identifies one object. Buildings differ by design; vehicles stand apart.
pub(super) const ISOLATED_CLASSES: [&str; 2] = ["vegetation", "prop"];
pub(super) const ISOLATION_GAP: f32 = 2.0;
pub(super) const FLYING_HEIGHT: [f32; 2] = [1.5, 12.0];
pub(super) const FLYING_CLEARANCE: f32 = 1.0;
/// Chance that a start is landed on the plane rather than flying.
pub(super) const LANDED_PROBABILITY: f32 = 0.5;
/// 15 degrees.
pub(super) const START_TILT_RAD: f32 = core::f32::consts::PI / 12.0;
pub(super) const START_SPEED: f32 = 2.0;
pub(super) const START_RATE: f32 = 0.5;
/// Start distance from the target's box surface; always beyond the standoff band.
pub(super) const START_BOX_DISTANCE: [f32; 2] = [8.0, 30.0];
/// Probe length (metres) of the open-air test for starts.
pub(super) const ENCLOSURE_PROBE_M: f32 = 25.0;
/// Horizontal directions probed, evenly spaced, by the open-air test.
pub(super) const ENCLOSURE_DIRECTIONS: usize = 8;
/// Goal reference camera: distance from the box surface and height above the landable plane,
/// in the range the drone itself flies (bird's-eye references made unrecognizable goals).
pub(super) const REFERENCE_BOX_DISTANCE: [f32; 2] = [5.0, 25.0];
pub(super) const REFERENCE_HEIGHT: [f32; 2] = [1.5, 12.0];
/// Yaw and pitch jitter of the reference camera away from the box centre (~11 degrees).
pub(super) const REFERENCE_JITTER_RAD: f32 = 0.2;
/// Reference pitch is clamped to this magnitude (radians), keeping the view off the poles.
pub(super) const MAX_REFERENCE_PITCH_RAD: f32 = 1.3;
pub(super) const REFERENCE_CLEARANCE: f32 = 0.5;
pub(super) const REFERENCE_MIN_VISIBLE: f32 = 0.5;
pub(super) const REFERENCE_ATTEMPTS: u32 = 64;
/// Visible starts reuse the start view as the goal reference with this probability.
pub(super) const START_REFERENCE_PROBABILITY: f32 = 0.5;
/// Occlusion sight lines stop this many metres short of the target box.
pub(super) const OCCLUSION_STOP_M: f32 = 0.02;
/// Goal crop: projected box bounds grown by this fraction per side, squared in normalized
/// units (4:3 in pixels). The object must project to at least `MIN_PROJECTED` of the frame and
/// the crop may cover at most `CROP_MAX`, so every goal shows one recognizable object.
pub(super) const CROP_MARGIN: f32 = 0.15;
pub(super) const MIN_PROJECTED: f32 = 0.08;
pub(super) const CROP_MAX: f32 = 0.8;
/// Aspect ratio used by the visibility frustum and goal crops. Catalogue construction
/// takes no image size, so this is fixed here; renders must use the same aspect.
pub(super) const CATALOG_ASPECT: f32 = 4.0 / 3.0;
