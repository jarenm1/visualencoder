//! Districts (the train, validation and test regions) and target eligibility within them.
use anyhow::{Result, ensure};

use super::config::*;
use crate::{CityObject, CityScene};

/// Horizontal (x, z) region for one split. Start and target points must lie inside
/// `[min, max]` shrunk by a margin and outside every exclusion rectangle.
#[derive(Clone, Debug, PartialEq)]
pub struct District {
    pub min: [f32; 2],
    pub max: [f32; 2],
    pub exclusions: Vec<([f32; 2], [f32; 2])>,
}

impl District {
    pub fn contains(&self, p: [f32; 2], margin: f32) -> bool {
        let inside = |lo: [f32; 2], hi: [f32; 2]| p[0] >= lo[0] && p[0] <= hi[0] && p[1] >= lo[1] && p[1] <= hi[1];
        let lo = [self.min[0] + margin, self.min[1] + margin];
        let hi = [self.max[0] - margin, self.max[1] - margin];
        inside(lo, hi) && !self.exclusions.iter().any(|&(elo, ehi)| inside(elo, ehi))
    }
}

/// District for a split. `style` 0 is train, 1 validation, 2 test.
pub fn district(style: u32, half_extent: f32) -> District {
    let h = half_extent;
    let validation = [-SPLIT_CENTRE_FRACTION * h, SPLIT_CENTRE_FRACTION * h];
    let test = [SPLIT_CENTRE_FRACTION * h, SPLIT_CENTRE_FRACTION * h];
    let square = |c: [f32; 2], half: f32| ([c[0] - half, c[1] - half], [c[0] + half, c[1] + half]);
    match style {
        0 => District {
            min: [-h, -h],
            max: [h, h],
            exclusions: vec![
                square(validation, DISTRICT_HALF + EXCLUSION_MARGIN),
                square(test, DISTRICT_HALF + EXCLUSION_MARGIN),
            ],
        },
        1 => {
            let (min, max) = square(validation, DISTRICT_HALF);
            District { min, max, exclusions: Vec::new() }
        }
        2 => {
            let (min, max) = square(test, DISTRICT_HALF);
            District { min, max, exclusions: Vec::new() }
        }
        _ => panic!("style must be 0, 1 or 2, got {style}"),
    }
}

/// Target-eligible object indices of one split, grouped by `TARGET_CLASSES` order.
pub fn target_pools(scene: &CityScene, district: &District) -> Result<[Vec<u32>; TARGET_CLASSES.len()]> {
    let mut classes = [0u32; TARGET_CLASSES.len()];
    for (slot, name) in TARGET_CLASSES.iter().enumerate() {
        classes[slot] = scene.classes.iter().position(|c| c == name)
            .ok_or_else(|| anyhow::anyhow!("layout lacks target class {name}"))? as u32;
    }
    let isolated: Vec<bool> = TARGET_CLASSES.iter().map(|name| ISOLATED_CLASSES.contains(name)).collect();
    let mut pools: [Vec<u32>; TARGET_CLASSES.len()] = Default::default();
    for (index, object) in scene.objects.iter().enumerate() {
        let Some(slot) = classes.iter().position(|&c| c == object.class) else { continue };
        let (c, h) = (object.center, object.half);
        let corners = [[c.x - h.x, c.z - h.z], [c.x + h.x, c.z - h.z], [c.x - h.x, c.z + h.z], [c.x + h.x, c.z + h.z]];
        if 2.0 * h.max_element() < MIN_TARGET_EXTENT || !corners.iter().all(|&p| district.contains(p, DISTRICT_MARGIN)) {
            continue;
        }
        let crowded = isolated[slot] && scene.objects.iter().enumerate().any(|(other, neighbour)| {
            other != index && neighbour.class == object.class && horizontal_gap(object, neighbour) < ISOLATION_GAP
        });
        if !crowded {
            pools[slot].push(index as u32);
        }
    }
    ensure!(pools.iter().any(|pool| !pool.is_empty()), "district holds no target objects");
    Ok(pools)
}

/// Horizontal (x, z) gap between two objects' boxes; 0 when they overlap.
fn horizontal_gap(a: &CityObject, b: &CityObject) -> f32 {
    let gap = |ca: f32, ha: f32, cb: f32, hb: f32| ((ca - cb).abs() - ha - hb).max(0.0);
    let (x, z) = (gap(a.center.x, a.half.x, b.center.x, b.half.x), gap(a.center.z, a.half.z, b.center.z, b.half.z));
    (x * x + z * z).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn districts_match_contract_geometry() {
        let h = 245.0;
        let validation = district(1, h);
        assert!((validation.min[0] + 146.0).abs() < 1e-3 && (validation.max[0] + 50.0).abs() < 1e-3);
        assert!((validation.min[1] - 50.0).abs() < 1e-3 && (validation.max[1] - 146.0).abs() < 1e-3);
        let test = district(2, h);
        assert!((test.min[0] - 50.0).abs() < 1e-3 && (test.max[0] - 146.0).abs() < 1e-3);
        let train = district(0, h);
        assert_eq!(train.exclusions.len(), 2);
        assert!(train.contains([0.0, 0.0], DISTRICT_MARGIN));
        assert!(!train.contains([-98.0, 98.0], DISTRICT_MARGIN));
        assert!(!train.contains([-h + 1.0, 0.0], DISTRICT_MARGIN));
        assert!(validation.contains([-98.0, 98.0], DISTRICT_MARGIN));
    }
}
