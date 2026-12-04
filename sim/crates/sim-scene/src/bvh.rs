//! Median-split BVH over collision triangles, stored in preorder. Each node's `meta` holds
//! `[first triangle, triangle count (leaves only), escape index]`.
use glam::Vec3;
use sim_state::collision::{BvhNode, Triangle};

/// Triangles per leaf.
const LEAF_TRIANGLES: usize = 8;

/// Point with a zero fourth lane, as stored in BVH bounds and in triangle vertices `b` and `c`.
pub(crate) fn lane(p: [f32; 3]) -> [f32; 4] {
    [p[0], p[1], p[2], 0.0]
}

/// Node count of a complete tree over `triangles` triangles, rounded to a power-of-two leaf count.
pub(crate) fn node_capacity(triangles: usize) -> usize {
    let leaves = triangles.div_ceil(LEAF_TRIANGLES).next_power_of_two();
    leaves * 2 - 1
}

/// Builds the subtree over `triangles`, whose first triangle has global index `first`.
pub(crate) fn build(triangles: &mut [Triangle], first: usize, nodes: &mut Vec<BvhNode>) {
    let (min, max, centroid_min, centroid_max) = extents(triangles);
    let index = nodes.len();
    nodes.push(BvhNode {
        bounds_min: lane(min.to_array()),
        bounds_max: lane(max.to_array()),
        meta: [first as u32, 0, 0, 0],
    });
    if triangles.len() <= LEAF_TRIANGLES {
        nodes[index].meta[1] = triangles.len() as u32;
    } else {
        let axis = longest_axis(centroid_max - centroid_min);
        let mid = triangles.len() / 2;
        triangles.select_nth_unstable_by(mid, |a, b| centroid(a)[axis].total_cmp(&centroid(b)[axis]));
        let (left, right) = triangles.split_at_mut(mid);
        build(left, first, nodes);
        build(right, first + mid, nodes);
    }
    nodes[index].meta[2] = nodes.len() as u32;
}

/// Triangle bounds and centroid bounds over `triangles`.
fn extents(triangles: &[Triangle]) -> (Vec3, Vec3, Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let mut centroid_min = min;
    let mut centroid_max = max;
    for triangle in triangles {
        for point in [triangle.a, triangle.b, triangle.c].map(|p| Vec3::new(p[0], p[1], p[2])) {
            min = min.min(point);
            max = max.max(point);
        }
        let center = centroid(triangle);
        centroid_min = centroid_min.min(center);
        centroid_max = centroid_max.max(center);
    }
    (min, max, centroid_min, centroid_max)
}

/// Axis with the largest centroid extent; ties prefer X, then Y.
fn longest_axis(extent: Vec3) -> usize {
    if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    }
}

fn centroid(triangle: &Triangle) -> Vec3 {
    Vec3::new(
        (triangle.a[0] + triangle.b[0] + triangle.c[0]) / 3.0,
        (triangle.a[1] + triangle.b[1] + triangle.c[1]) / 3.0,
        (triangle.a[2] + triangle.b[2] + triangle.c[2]) / 3.0,
    )
}

/// Checks the preorder layout and that every bound encloses its children or triangles.
#[cfg(test)]
pub(crate) fn verify(nodes: &[BvhNode], triangles: &[Triangle]) {
    assert_eq!(nodes[0].meta[2] as usize, nodes.len());
    let mut next_triangle = 0usize;
    for (index, node) in nodes.iter().enumerate() {
        let escape = node.meta[2] as usize;
        assert!(escape > index && escape <= nodes.len());
        if node.meta[1] == 0 {
            let left = index + 1;
            let right = nodes[left].meta[2] as usize;
            assert!(right < escape);
            assert_eq!(nodes[right].meta[2] as usize, escape);
            for child in [&nodes[left], &nodes[right]] {
                for axis in 0..3 {
                    assert!(child.bounds_min[axis] >= node.bounds_min[axis]);
                    assert!(child.bounds_max[axis] <= node.bounds_max[axis]);
                }
            }
        } else {
            assert_eq!(escape, index + 1);
            assert_eq!(node.meta[0] as usize, next_triangle);
            assert!(node.meta[1] as usize <= LEAF_TRIANGLES);
            for triangle in &triangles[next_triangle..next_triangle + node.meta[1] as usize] {
                for point in [triangle.a, triangle.b, triangle.c] {
                    for axis in 0..3 {
                        assert!(point[axis] >= node.bounds_min[axis] && point[axis] <= node.bounds_max[axis]);
                    }
                }
            }
            next_triangle += node.meta[1] as usize;
        }
    }
    assert_eq!(next_triangle, triangles.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_preorder_has_contiguous_leaf_ranges() {
        let mut triangles = (0..35)
            .rev()
            .map(|x| Triangle {
                a: [x as f32, 0.0, 0.0, 0.0],
                b: [x as f32, 1.0, 0.0, 0.0],
                c: [x as f32, 0.0, 1.0, 0.0],
            })
            .collect::<Vec<_>>();
        let mut nodes = Vec::new();
        build(&mut triangles, 0, &mut nodes);
        verify(&nodes, &triangles);
    }
}
