//! Visual-goal task catalogue: city-object targets, split districts and seeded episodes.
//!
//! Host-side and deterministic. Each candidate draws from its own stream keyed by
//! (seed, style, index), so results are independent of the visibility thread count.
//!
//! A target is one placed asset of the city layout (building, vehicle, vegetation or
//! prop) lying wholly inside the split's district. Every episode also fixes a goal
//! reference camera that sees the object and the crop of that view the policy receives
//! as its goal: either the start view itself (the operator taps the object in the first
//! frame) or an independent nearby viewpoint.

use anyhow::{Result, bail, ensure};
use sim_state::drone::{BUCKETS, EpisodeSpec};

use crate::CityScene;
use config::*;
use math::Rng;
use placement::attempt;

mod config;
mod district;
mod math;
mod placement;
mod rules;
mod visibility;

pub use config::TARGET_CLASSES;
pub use district::{District, district, target_pools};

/// Candidate episodes for one split. `episodes` is sorted by bucket; `bucket_ranges` holds
/// `[first, count]` per bucket; `rules` records the generation rules and counts.
pub struct Catalog {
    pub episodes: Vec<EpisodeSpec>,
    pub bucket_ranges: [[u32; 2]; BUCKETS],
    pub rules: serde_json::Value,
}

struct Candidate {
    bucket: usize,
    episode: EpisodeSpec,
}

struct Ctx<'a> {
    scene: &'a CityScene,
    pools: [Vec<u32>; TARGET_CLASSES.len()],
    district: District,
    seed: u64,
    style: u32,
    start_distance: [f32; 2],
}

/// Builds the seeded catalogue of `size` candidates for one split. Errors if any bucket
/// holds fewer than 512 episodes or a candidate cannot be placed.
pub fn build_catalog(scene: &CityScene, style: u32, size: usize, seed: u64) -> Result<Catalog> {
    build_catalog_with_start_distance(scene, style, size, seed, START_BOX_DISTANCE)
}

/// Same seeded task with a configurable start-distance cohort; reference views are unchanged.
pub fn build_catalog_with_start_distance(scene: &CityScene, style: u32, size: usize, seed: u64,
    start_distance: [f32; 2]) -> Result<Catalog> {
    ensure!(start_distance[0].is_finite() && start_distance[1].is_finite()
        && start_distance[0] > sim_state::drone::STANDOFF_MAX && start_distance[1] > start_distance[0],
        "start distance must be finite, increasing, and outside the standoff band");
    ensure!(style < 3, "style must be 0, 1 or 2, got {style}");
    ensure!(size >= MIN_CANDIDATES, "catalog needs at least {MIN_CANDIDATES} candidates, got {size}");
    let district = district(style, scene.half_extent);
    let pools = target_pools(scene, &district)?;
    let ctx = Ctx { scene, pools, district, seed, style, start_distance };
    let candidates = generate(&ctx, size)?;
    let (episodes, bucket_ranges, counts) = finalize(candidates, MIN_BUCKET)?;
    let rules = rules::catalog_rules(scene, &ctx, size, counts, &episodes);
    Ok(Catalog { episodes, bucket_ranges, rules })
}

fn generate(ctx: &Ctx, size: usize) -> Result<Vec<Candidate>> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(size.max(1));
    let chunk = size.div_ceil(threads);
    let parts = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads).map(|t| {
            let lo = (t * chunk).min(size);
            let hi = ((t + 1) * chunk).min(size);
            scope.spawn(move || (lo..hi).map(|i| candidate(ctx, i)).collect::<Result<Vec<_>>>())
        }).collect();
        handles.into_iter().map(|h| h.join().expect("catalog worker panicked")).collect::<Vec<_>>()
    });
    let mut out = Vec::with_capacity(size);
    for part in parts {
        out.extend(part?);
    }
    Ok(out)
}

fn candidate(ctx: &Ctx, index: usize) -> Result<Candidate> {
    let mut rng = Rng::stream(ctx.seed, ctx.style, index as u64);
    // Classes are drawn uniformly so the thousands of forest trees do not dominate. Objects
    // without a clear start or goal view (e.g. trees deep in the forest) are re-drawn.
    let classes: Vec<&Vec<u32>> = ctx.pools.iter().filter(|pool| !pool.is_empty()).collect();
    for _ in 0..MAX_OBJECTS {
        let pool = classes[rng.below(classes.len())];
        let object = pool[rng.below(pool.len())];
        for _ in 0..MAX_ATTEMPTS {
            if let Some(candidate) = attempt(ctx, object, &mut rng) {
                return Ok(candidate);
            }
        }
    }
    bail!("candidate {index} found no placeable object in {MAX_OBJECTS} draws of {MAX_ATTEMPTS} attempts")
}

/// Sorts candidates by bucket, stamps catalogue indices, and returns per-bucket
/// `[first, count]` ranges. Errors when any bucket holds fewer than `min_bucket` episodes.
fn finalize(mut candidates: Vec<Candidate>, min_bucket: usize)
    -> Result<(Vec<EpisodeSpec>, [[u32; 2]; BUCKETS], [usize; BUCKETS])> {
    let mut counts = [0usize; BUCKETS];
    for c in &candidates {
        counts[c.bucket] += 1;
    }
    for (bucket, &count) in counts.iter().enumerate() {
        ensure!(count >= min_bucket, "bucket {bucket} holds {count} episodes; at least {min_bucket} required");
    }
    candidates.sort_by_key(|c| c.bucket);
    let mut ranges = [[0u32; 2]; BUCKETS];
    let mut first = 0usize;
    for bucket in 0..BUCKETS {
        ranges[bucket] = [first as u32, counts[bucket] as u32];
        first += counts[bucket];
    }
    let episodes = candidates.into_iter().enumerate().map(|(index, c)| {
        let mut episode = c.episode;
        episode.meta[3] = index as u32;
        episode
    }).collect();
    Ok((episodes, ranges, counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    #[test]
    fn finalize_orders_buckets_and_stamps_indices() {
        let candidate = |bucket: usize| {
            let mut episode = EpisodeSpec::zeroed();
            episode.meta[1] = bucket as u32;
            Candidate { bucket, episode }
        };
        let mut input = Vec::new();
        for _ in 0..3 { input.push(candidate(2)); }
        for _ in 0..2 { input.push(candidate(0)); }
        for _ in 0..4 { input.push(candidate(1)); }
        let (episodes, ranges, counts) = finalize(input, 2).unwrap();
        assert_eq!(counts, [2, 4, 3]);
        assert_eq!(ranges, [[0, 2], [2, 4], [6, 3]]);
        for (i, e) in episodes.iter().enumerate() {
            assert_eq!(e.meta[3] as usize, i);
        }
        assert_eq!(episodes[0].meta[1], 0);
        assert_eq!(episodes[8].meta[1], 2);
        assert!(finalize(vec![candidate(0), candidate(1), candidate(2)], 2).is_err());
    }

    #[test]
    #[ignore = "reads the real city; run with --ignored"]
    fn real_city_catalogs_fill_every_bucket_deterministically() {
        let scene = CityScene::load(std::path::Path::new("../../../assets/city")).unwrap();
        let size = 16 * MIN_CANDIDATES;
        for style in 0..3 {
            let started = std::time::Instant::now();
            let a = build_catalog(&scene, style, size, 7).unwrap();
            let elapsed = started.elapsed();
            let b = build_catalog(&scene, style, size, 7).unwrap();
            assert_eq!(a.episodes, b.episodes);
            assert_eq!(a.bucket_ranges, b.bucket_ranges);
            for range in a.bucket_ranges {
                assert!(range[1] as usize >= MIN_BUCKET);
            }
            for episode in &a.episodes {
                let crop = episode.crop;
                assert!(crop[0] >= 0.0 && crop[1] >= 0.0 && crop[2] <= 1.0 + 1e-6 && crop[3] <= 1.0 + 1e-6);
                assert!(episode.stats[1] >= START_BOX_DISTANCE[0] && episode.stats[3] >= REFERENCE_MIN_VISIBLE);
            }
            eprintln!("style {style}: {size} candidates, bucket counts {}, objects {}, by class {}, build {elapsed:?}",
                a.rules["bucket_counts"], a.rules["target"]["eligible_objects"], a.rules["target"]["episodes_by_class"]);
        }
    }
}
