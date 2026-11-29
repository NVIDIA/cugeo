// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native nearest point sampling in the stored default-image affine grid.
//! Coordinates and packed point-major output are borrowed CUDA allocations.
//! Stored samples are copied independently of masks, nodata and calibration.

use crate::{Error, Result};
use std::ffi::c_void;

/// Positive-stride device X/Y pairs. The caller retains storage unchanged
/// through execution close. `element_bytes` is 4 (float32) or 8 (float64).
#[derive(Clone, Copy, Debug)]
pub struct PointCoordinates {
    pub pointer: *const c_void,
    pub extent_bytes: usize,
    pub count: usize,
    pub row_stride_bytes: usize,
    pub axis_stride_bytes: usize,
    pub element_bytes: u32,
}

impl PointCoordinates {
    /// Check shape-independent alignment and the complete forward byte span.
    /// Empty inputs permit a null pointer; positive strides remain required.
    /// Unsupported element sizes return Unsupported; bad spans return Buffer.
    pub fn validate(self) -> Result<usize> {
        let item = self.element_bytes as usize;
        if !matches!(item, 4 | 8) {
            return Err(Error::Unsupported(
                "missing capability: point coordinate dtype".into(),
            ));
        }
        if self.row_stride_bytes == 0
            || self.axis_stride_bytes == 0
            || self.row_stride_bytes % item != 0
            || self.axis_stride_bytes % item != 0
            || self.pointer as usize % item != 0
        {
            return Err(Error::Buffer(
                "point coordinate strides/pointer must be positive and aligned".into(),
            ));
        }
        if self.count == 0 {
            return Ok(0);
        }
        let span = (self.count - 1)
            .checked_mul(self.row_stride_bytes)
            .and_then(|v| v.checked_add(self.axis_stride_bytes))
            .and_then(|v| v.checked_add(item))
            .filter(|&v| v <= isize::MAX as usize)
            .ok_or_else(|| Error::Buffer("point coordinate span overflows".into()))?;
        if self.pointer.is_null()
            || span > self.extent_bytes
            || (self.pointer as usize).checked_add(span).is_none()
        {
            return Err(Error::Buffer(
                "point coordinates exceed their allocation".into(),
            ));
        }
        Ok(span)
    }
}

/// Operation-local known costs. Foreign decoder allocations retain their
/// existing pool accounting and are additional to `scratch_bytes`. Decode
/// counts are final after wait. `decoded_bytes == usize::MAX` means the codec
/// does not expose that count; it never represents an unknown count as zero.
#[derive(Clone, Copy, Debug, Default)]
pub struct PointSampleReceipt {
    pub point_count: usize,
    pub point_batches: usize,
    pub decode_units: usize,
    pub decoded_bytes: usize,
    pub planning_device_to_host_bytes: usize,
    pub mapping_host_to_device_bytes: usize,
    pub scratch_bytes: usize,
    pub scratch_allocation_count: usize,
}

#[cfg(feature = "cuda")]
#[cfg_attr(not(any(feature = "nvtiff", feature = "nvjpeg2k")), allow(dead_code))]
mod point_execution;
#[cfg(feature = "cuda")]
pub use point_execution::{sample_jpeg2000, sample_tiff, PointSampleExecution};

#[cfg(test)]
mod coordinate_tests;
