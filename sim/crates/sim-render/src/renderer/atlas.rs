// SPDX-License-Identifier: MIT OR Apache-2.0
//! Camera tiling of the batch attachments, and the attachment textures themselves.
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};

/// Camera tiling of the attachments; mirrored by pack.wgsl's `Grid`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Atlas {
    pub tile_width: u32,
    pub tile_height: u32,
    pub columns: u32,
    pub cameras: u32,
}

impl Atlas {
    /// Tiles `cameras` views of `tile_width x tile_height` row-major, using as many columns as
    /// `max_dimension` allows, and fails when the stacked rows exceed `max_dimension` too.
    pub(super) fn new(tile_width: u32, tile_height: u32, cameras: u32, max_dimension: u32) -> Result<Self> {
        let columns = (max_dimension / tile_width).min(cameras);
        ensure!(columns > 0 && cameras.div_ceil(columns) * tile_height <= max_dimension,
            "{cameras} cameras of {tile_width}x{tile_height} do not fit a {max_dimension}px atlas");
        Ok(Self { tile_width, tile_height, columns, cameras })
    }

    pub(super) fn width(&self) -> u32 {
        self.columns * self.tile_width
    }

    pub(super) fn height(&self) -> u32 {
        self.cameras.div_ceil(self.columns) * self.tile_height
    }

    /// Top-left texel of camera `camera`'s tile.
    pub(super) fn origin(&self, camera: u32) -> (u32, u32) {
        ((camera % self.columns) * self.tile_width, (camera / self.columns) * self.tile_height)
    }
}

/// One 2D attachment holding every camera's image: camera `c` renders into the tile at column
/// `c % columns`, row `c / columns`, so all cameras share a single render pass.
pub(super) struct Target {
    pub view: wgpu::TextureView,
}

impl Target {
    pub(super) fn new(device: &wgpu::Device, atlas: Atlas, format: wgpu::TextureFormat) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sim-render camera atlas"),
            size: wgpu::Extent3d { width: atlas.width(), height: atlas.height(), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self { view: texture.create_view(&wgpu::TextureViewDescriptor::default()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cameras_fill_columns_then_rows() {
        let atlas = Atlas::new(320, 240, 4, 1024).unwrap();
        assert_eq!((atlas.columns, atlas.width(), atlas.height()), (3, 960, 480));
        assert_eq!(atlas.origin(0), (0, 0));
        assert_eq!(atlas.origin(2), (640, 0));
        assert_eq!(atlas.origin(3), (0, 240));
    }

    #[test]
    fn every_camera_tile_lies_inside_the_atlas_without_overlap() {
        let atlas = Atlas::new(64, 48, 7, 256).unwrap();
        let mut seen = std::collections::HashSet::new();
        for camera in 0..atlas.cameras {
            let (x, y) = atlas.origin(camera);
            assert!(x + atlas.tile_width <= atlas.width() && y + atlas.tile_height <= atlas.height());
            assert!(seen.insert((x, y)), "camera {camera} overlaps another tile");
        }
    }

    #[test]
    fn rejects_atlases_beyond_max_dimension() {
        assert!(Atlas::new(320, 240, 1, 200).is_err(), "a tile wider than the limit has no column");
        assert!(Atlas::new(320, 240, 8, 480).is_err(), "eight rows of 240 exceed 480");
    }
}
