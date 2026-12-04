//! Host-side label lookup tables: layout object boxes plus a grid listing, per x/z cell, the
//! objects whose grown footprint overlaps it. Pure CPU; uploaded once per environment.

use sim_scene::CityObject;

use crate::task::{LABEL_CELL, LABEL_MARGIN};

/// Floats per object box: centre xyz, class, half-extents xyz, padding.
const BOX_FLOATS: usize = 8;

/// Label lookup tables as uploaded to the device.
pub(crate) struct LabelGrid {
    /// Per object: [centre x, centre y, centre z, class, half x, half y, half z, 0].
    pub boxes: Vec<[f32; BOX_FLOATS]>,
    /// CSR offsets: cell `c` lists `cell_objects[cell_start[c]..cell_start[c + 1]]`.
    pub cell_start: Vec<u32>,
    /// Object indices per cell. Holds a single 0 when no cell lists any object, so the
    /// device buffer is never empty.
    pub cell_objects: Vec<u32>,
    /// Cells per side of the square x/z grid.
    pub cells: u32,
}

/// Build the label tables for `objects` over a square x/z extent of `[-half_extent, half_extent]`.
/// Object footprints grown by `LABEL_MARGIN` are listed in every cell they overlap; positions
/// outside the extent are clamped into the edge cells.
pub(crate) fn label_grid(objects: &[CityObject], half_extent: f32) -> LabelGrid {
    let cells = (2.0 * half_extent / LABEL_CELL).ceil() as u32;
    let cell_of = |x: f32| (((x + half_extent) / LABEL_CELL).floor().max(0.0) as u32).min(cells - 1);
    let mut lists = vec![Vec::new(); (cells * cells) as usize];
    let boxes: Vec<[f32; BOX_FLOATS]> = objects.iter().enumerate().map(|(index, object)| {
        let (lo, hi) = (object.center - object.half - LABEL_MARGIN, object.center + object.half + LABEL_MARGIN);
        for z in cell_of(lo.z)..=cell_of(hi.z) {
            for x in cell_of(lo.x)..=cell_of(hi.x) {
                lists[(z * cells + x) as usize].push(index as u32);
            }
        }
        [object.center.x, object.center.y, object.center.z, object.class as f32,
         object.half.x, object.half.y, object.half.z, 0.0]
    }).collect();
    let mut cell_start = Vec::with_capacity(lists.len() + 1);
    let mut cell_objects = Vec::new();
    for list in &lists {
        cell_start.push(cell_objects.len() as u32);
        cell_objects.extend_from_slice(list);
    }
    cell_start.push(cell_objects.len() as u32);
    if cell_objects.is_empty() {
        cell_objects.push(0);
    }
    LabelGrid { boxes, cell_start, cell_objects, cells }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn object(class: u32, center: Vec3, half: Vec3) -> CityObject {
        CityObject { class, asset: String::new(), center, half }
    }

    /// Objects listed by cell `(x, z)` of `grid`.
    fn listed(grid: &LabelGrid, x: u32, z: u32) -> &[u32] {
        let cell = (z * grid.cells + x) as usize;
        &grid.cell_objects[grid.cell_start[cell] as usize..grid.cell_start[cell + 1] as usize]
    }

    #[test]
    fn object_is_listed_in_each_cell_its_grown_footprint_overlaps() {
        // Extent [-16, 16] with 8 m cells gives 4x4 cells. Footprint [-1.2, 1.2] (half 1 plus the
        // margin) spans cell indices 1..=2 on both axes.
        let grid = label_grid(&[object(3, Vec3::ZERO, Vec3::ONE)], 16.0);
        assert_eq!(grid.cells, 4);
        for z in 0..4 {
            for x in 0..4 {
                let inside = (1..=2).contains(&x) && (1..=2).contains(&z);
                let expected: &[u32] = if inside { &[0] } else { &[] };
                assert_eq!(listed(&grid, x, z), expected, "cell ({x}, {z})");
            }
        }
    }

    #[test]
    fn boxes_carry_centre_class_and_half_extents() {
        let grid = label_grid(&[object(3, Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.5, 4.0, 6.0))], 16.0);
        assert_eq!(grid.boxes, vec![[1.0, 2.0, 3.0, 3.0, 0.5, 4.0, 6.0, 0.0]]);
    }

    #[test]
    fn positions_outside_the_extent_clamp_into_edge_cells() {
        let grid = label_grid(&[object(0, Vec3::new(100.0, 0.0, -100.0), Vec3::splat(0.5))], 16.0);
        assert_eq!(listed(&grid, 3, 0), &[0]);
        assert_eq!(listed(&grid, 0, 0), &[] as &[u32]);
    }

    #[test]
    fn empty_city_keeps_one_sentinel_entry() {
        let grid = label_grid(&[], 16.0);
        assert_eq!(grid.cell_start, vec![0; 17]);
        assert_eq!(grid.cell_objects, vec![0]);
        assert!(grid.boxes.is_empty());
    }
}
