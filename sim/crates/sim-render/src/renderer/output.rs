// SPDX-License-Identifier: MIT OR Apache-2.0
//! Byte layout of the packed output buffer: three camera-major regions of RGBA8, optical depth,
//! and object ID.
use anyhow::{Result, anyhow};

use super::abi::{OUTPUT_REGIONS, PIXEL_BYTES};
use crate::OutputLayout;

pub(super) fn output_layout(width: u32, height: u32, cameras: u32) -> Result<OutputLayout> {
    let row_stride_bytes = u64::from(width) * PIXEL_BYTES;
    let camera_stride_bytes = row_stride_bytes * u64::from(height);
    let region_bytes = camera_stride_bytes * u64::from(cameras);
    let total_bytes = region_bytes
        .checked_mul(OUTPUT_REGIONS)
        .ok_or_else(|| anyhow!("output size overflow"))?;
    Ok(OutputLayout {
        width,
        height,
        cameras,
        row_stride_bytes,
        camera_stride_bytes,
        rgba_offset_bytes: 0,
        depth_offset_bytes: region_bytes,
        object_id_offset_bytes: 2 * region_bytes,
        total_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_sit_back_to_back_after_rgba() {
        let layout = output_layout(320, 240, 2).unwrap();
        assert_eq!(layout.row_stride_bytes, 1_280);
        assert_eq!(layout.camera_stride_bytes, 307_200);
        assert_eq!(layout.rgba_offset_bytes, 0);
        assert_eq!(layout.depth_offset_bytes, 614_400);
        assert_eq!(layout.object_id_offset_bytes, 1_228_800);
        assert_eq!(layout.total_bytes, 1_843_200);
    }

    #[test]
    fn rejects_output_whose_total_overflows() {
        // Region bytes are 3 * 2^62, so one more factor of three overflows u64.
        assert!(output_layout(65_536, 65_536, 805_306_368).is_err());
    }
}
