// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Acquisition-timed source illumination from registered WGS84 physical nodes.
use crate::{Error, Result};

/// Packed Float64 nodal illumination scratch, eight bytes per lattice sample.
/// Empty or overflowing shapes fail before any CUDA work.
pub fn source_illumination_workspace_bytes(width: usize, height: usize) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidArgument("empty illumination lattice".into()));
    }
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(8))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("illumination scratch extent overflow".into()))
}
/// Scratch for registered field sampling: two FP64 planes and byte statuses,
/// rounded to eight bytes; rejects empty or overflowing source shapes.
pub fn source_field_workspace_bytes(width: usize, height: usize) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidArgument(
            "empty source sampling window".into(),
        ));
    }
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(17))
        .and_then(|n| n.checked_add(7))
        .map(|n| n & !7)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("source sampling scratch overflow".into()))
}
#[cfg(feature = "cuda")]
use super::device::{device, ready, Field};
#[cfg(feature = "cuda")]
use crate::geolocation::{CoordinateType, CoordinateView};
#[cfg(feature = "cuda")]
use crate::memory::{RasterViewMut, Residency};
#[cfg(feature = "cuda")]
use crate::DataType;
#[cfg(feature = "cuda")]
extern "C" {
    fn cugeo_surface_source_illumination(
        inputs: *const Field,
        output: *const Field,
        scratch: *mut f64,
        registration: *const f64,
        origin: *const usize,
        stream: usize,
    ) -> i32;
}
/// Write Float32 U*cos(SZA) at source pixel centres by bilinear interpolation of
/// Float64 nodal factors. Inputs are Float64 CUDA longitude and
/// latitude degrees, WGS84 ellipsoidal metres, then ITRS Sun X/Y/Z metres. Geometry
/// shapes match; Sun fields broadcast from one column/row. Registration is first
/// node's pixel-corner X/Y and signed nonzero X/Y steps, with source window origin.
/// Invalid contributing nodes and outside coverage yield NaN. Positive strides;
/// output and packed aligned UInt8 scratch are disjoint from all input ranges.
/// Allocates/transfers no pixels and waits only on the explicit CUDA stream.
///
/// # Safety
/// Buffers belong to the current CUDA context and remain ready/live on stream.
/// Output and scratch are mutually disjoint, have disjoint writable samples,
/// and overlap none of the coordinate or Sun inputs. Read-only inputs may share.
#[cfg(feature = "cuda")]
pub unsafe fn source_illumination_cuda(
    inputs: [CoordinateView<'_>; 6],
    output: RasterViewMut<'_>,
    mut scratch: RasterViewMut<'_>,
    registration: [f64; 4],
    origin: (usize, usize),
    stream: usize,
) -> Result<()> {
    ready(stream)?;
    let shape = inputs[0].shape();
    let required = source_illumination_workspace_bytes(shape[1], shape[0])?;
    let out = output.as_view();
    let work = scratch.as_view();
    device(out, DataType::F32)?;
    device(work, DataType::U8)?;
    if registration.iter().any(|v| !v.is_finite())
        || registration[2] == 0.0
        || registration[3] == 0.0
        || origin.0.checked_add(out.width()).is_none()
        || origin.1.checked_add(out.height()).is_none()
    {
        return Err(Error::InvalidArgument(
            "invalid source illumination registration".into(),
        ));
    }
    if work.height() != 1
        || work.pixel_stride_bytes() != 1
        || work.width() < required
        || work.as_ptr() as usize % 8 != 0
    {
        return Err(Error::Buffer(
            "illumination scratch needs packed aligned capacity".into(),
        ));
    }

    for (i, input) in inputs.iter().enumerate() {
        let s = input.shape();
        if input.dtype() != CoordinateType::F64 {
            return Err(Error::Unsupported("capability-gap: illumination requires Float64 physical coordinates and Sun vectors".into()));
        }
        if input.residency() != Residency::CudaDevice
            || (i < 3 && s != shape)
            || (i >= 3 && ((s[0] != 1 && s[0] != shape[0]) || (s[1] != 1 && s[1] != shape[1])))
        {
            return Err(Error::InvalidArgument("illumination requires matching Float64 physical coordinates and broadcast Sun vectors".into()));
        }
    }
    crate::cuda::check(
        unsafe {
            cugeo_surface_source_illumination(
                inputs.map(Field::from).as_ptr(),
                &Field::from(out),
                scratch.as_mut_ptr().cast(),
                registration.as_ptr(),
                [origin.0, origin.1].as_ptr(),
                stream,
            )
        },
        "source illumination",
    )
}
