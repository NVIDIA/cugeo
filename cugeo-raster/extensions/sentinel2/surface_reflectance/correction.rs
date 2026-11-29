// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terrain, finite-neighborhood adjacency and optional BRDF diagnostics.

use crate::{Error, Result};

/// Experimental correction ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SurfaceCorrection {
    Terrain = 0,
    Adjacency = 1,
    Sequential = 2,
    WeakBrdf = 3,
}

impl TryFrom<u32> for SurfaceCorrection {
    type Error = Error;
    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Terrain),
            1 => Ok(Self::Adjacency),
            2 => Ok(Self::Sequential),
            3 => Ok(Self::WeakBrdf),
            _ => Err(Error::InvalidArgument(
                "unknown surface-correction mode".into(),
            )),
        }
    }
}

/// Required caller-owned scratch bytes: 32 per pixel, aligned to eight bytes.
/// No allocation or CUDA context is needed; empty or overflowing grids fail.
pub fn correction_workspace_bytes(width: usize, height: usize) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidArgument(
            "surface correction needs a nonempty grid".into(),
        ));
    }
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(32))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| {
            Error::ResourceLimit(
                "surface-correction workspace overflows addressable resources".into(),
            )
        })
}

#[cfg(feature = "cuda")]
use super::device::{device, ready, validate, Field};
#[cfg(feature = "cuda")]
use crate::cuda::check;
#[cfg(feature = "cuda")]
use crate::memory::{RasterView, RasterViewMut};
#[cfg(feature = "cuda")]
use crate::DataType;
#[cfg(feature = "cuda")]
use std::ffi::{c_int, c_void};

#[cfg(feature = "cuda")]
extern "C" {
    fn cugeo_reflectance_quality(
        inputs: *const Field,
        output: *const Field,
        stream: usize,
    ) -> c_int;
    fn cugeo_reflectance_illumination(
        inputs: *const Field,
        outputs: *const Field,
        spacing: *const f64,
        horn: u32,
        stream: usize,
    ) -> c_int;
    fn cugeo_reflectance_correct(
        inputs: *const Field,
        output: *const Field,
        workspace: *mut c_void,
        parameters: *const f64,
        sizes: *const usize,
        mode: u32,
        band: u32,
        stream: usize,
    ) -> c_int;
}

/// Write UInt8 validity from nine quality planes; components 1..8 must be zero.
/// The ninth cloud component is retained. Planes match output, permit positive
/// strides, and may alias each other; output is disjoint. Waits on `stream`.
///
/// # Safety
/// All views belong to the current CUDA context, are ready on the supplied
/// CUDA stream, and remain live through this blocking call. Writable
/// output samples are disjoint and overlap none of the nine input planes;
/// read-only input planes may share storage.
#[cfg(feature = "cuda")]
pub unsafe fn quality_validity_cuda(
    inputs: [RasterView<'_>; 9],
    output: RasterViewMut<'_>,
    stream: usize,
) -> Result<()> {
    let output = output.as_view();
    device(output, DataType::U8)?;
    if output.width() == 0 || output.height() == 0 {
        return Err(Error::InvalidArgument(
            "quality grid must be nonempty".into(),
        ));
    }
    for &input in &inputs {
        device(input, DataType::U8)?;
        if (input.width(), input.height()) != (output.width(), output.height()) {
            return Err(Error::InvalidArgument(
                "quality planes must match the output grid".into(),
            ));
        }
    }

    ready(stream)?;
    check(
        unsafe {
            cugeo_reflectance_quality(
                inputs.map(Field::from).as_ptr(),
                &Field::from(output),
                stream,
            )
        },
        "quality validity",
    )
}

/// Compute terrain illumination cosine and sky factor from Float32 elevation.
/// Inputs are elevation metres, solar zenith degrees [0,70], and grid-relative
/// solar azimuth degrees. Spacing is positive (column,row) metres. Elevation
/// matches outputs; angles broadcast. `horn=false` uses central differences
/// with one-sided boundaries and requires both extents >=2; Horn uses nearest
/// boundaries and accepts singleton axes. Nonfinite gradient contributors or
/// angles yield NaN. Outputs are disjoint. No allocation/copy; waits on stream.
///
/// # Safety
/// All views and the CUDA stream belong to the current context and
/// remain live/ready through this blocking call. Azimuth is already grid-relative.
#[cfg(feature = "cuda")]
pub unsafe fn terrain_illumination_cuda(
    inputs: [RasterView<'_>; 3],
    outputs: [RasterViewMut<'_>; 2],
    spacing: [f64; 2],
    horn: bool,
    stream: usize,
) -> Result<()> {
    if spacing.iter().any(|&v| !v.is_finite() || v <= 0.) {
        return Err(Error::InvalidArgument(
            "terrain pixel spacing must be finite positive metres".into(),
        ));
    }
    let outputs = outputs.each_ref().map(|v| v.as_view());
    let grid = (outputs[0].width(), outputs[0].height());
    if grid.0 == 0
        || grid.1 == 0
        || (!horn && (grid.0 < 2 || grid.1 < 2))
        || (inputs[0].width(), inputs[0].height()) != grid
    {
        return Err(Error::InvalidArgument(
            "elevation grid must match outputs and support the gradient".into(),
        ));
    }
    validate(&inputs, &outputs, grid, DataType::F32)?;
    ready(stream)?;
    check(
        unsafe {
            cugeo_reflectance_illumination(
                inputs.map(Field::from).as_ptr(),
                outputs.map(Field::from).as_ptr(),
                spacing.as_ptr(),
                u32::from(horn),
                stream,
            )
        },
        "terrain illumination",
    )
}

/// Correct one band's TOA with three terrain iterations and optional adjacency.
///
/// Inputs are Float32 TOA, six SI radiative terms in Sen2CorLut order, solar
/// zenith degrees, terrain illumination cosine and sky factor. TOA matches the
/// output; other axes broadcast. Irradiance is finite positive W m^-2 um^-1
/// at 1 AU; pixel size is finite positive metres on a square grid. Sea-level
/// elevation and solar/view geometry enter through the already sampled terms.
/// The 500 m and 2000 m finite normalized box widths round ties to even, with
/// minimum one pixel. Boundaries use zero support, not reflection. Axis passes
/// round to Float32. Nonfinite outputs become NaN; finite negatives remain.
/// Modes select simultaneous versus sequential albedo ordering.
/// WeakBrdf is a diagnostic using exponent 1/3 for B8A and .75 otherwise,
/// clipped to [.22,1]; it performs no classification. No allocation/pixel copy.
/// Scratch is packed UInt8 [1,correction_workspace_bytes(...)] aligned to 8.
/// Every writable range is disjoint. Waits only on the supplied stream.
///
/// # Safety
/// Views and the CUDA stream belong to the current context and remain
/// live/ready through completion. Terms describe the caller's selected atmosphere.
#[cfg(feature = "cuda")]
pub unsafe fn correct_surface_cuda(
    inputs: [RasterView<'_>; 10],
    output: RasterViewMut<'_>,
    workspace: RasterViewMut<'_>,
    parameters: [f64; 2],
    band: u32,
    mode: SurfaceCorrection,
    stream: usize,
) -> Result<()> {
    let output = output.as_view();
    let work = workspace.as_view();
    let sizes = validate_correction(&inputs, &[output], work, parameters, band)?;
    ready(stream)?;
    check(
        unsafe {
            cugeo_reflectance_correct(
                inputs.map(Field::from).as_ptr(),
                &Field::from(output),
                work.as_ptr() as *mut c_void,
                parameters.as_ptr(),
                sizes.as_ptr(),
                mode as u32,
                band,
                stream,
            )
        },
        "terrain/adjacency surface correction",
    )
}

#[cfg(feature = "cuda")]
fn validate_correction(
    inputs: &[RasterView<'_>; 10],
    outputs: &[RasterView<'_>],
    work: RasterView<'_>,
    parameters: [f64; 2],
    band: u32,
) -> Result<[usize; 2]> {
    let output = outputs[0];
    if parameters.iter().any(|&v| !v.is_finite() || v <= 0.) || band > 12 || band == 10 {
        return Err(Error::InvalidArgument(
            "correction requires positive irradiance/pixel size and a surface band".into(),
        ));
    }
    let grid = (output.width(), output.height());
    let bytes = correction_workspace_bytes(grid.0, grid.1)?;
    validate(inputs, outputs, grid, DataType::F32)?;
    if (inputs[0].width(), inputs[0].height()) != grid {
        return Err(Error::InvalidArgument(
            "TOA must match the correction output grid".into(),
        ));
    }
    device(work, DataType::U8)?;
    if work.height() != 1 || work.pixel_stride_bytes() != 1 || work.as_ptr() as usize % 8 != 0 {
        return Err(Error::InvalidArgument(
            "correction workspace must be packed UInt8 [1,bytes], aligned to 8".into(),
        ));
    }
    if work.width() < bytes {
        return Err(Error::Buffer(
            "surface-correction workspace capacity is insufficient".into(),
        ));
    }

    let mut sizes = [0usize; 2];
    for (slot, metres) in sizes.iter_mut().zip([500., 2000.]) {
        let size = (metres / parameters[1]).round_ties_even().max(1.);
        if !size.is_finite() || size >= isize::MAX as f64 {
            return Err(Error::Buffer(
                "correction filter width exceeds addressable resources".into(),
            ));
        }
        *slot = size as usize;
    }
    Ok(sizes)
}
/// Produce terrain-adjusted path/transmission/albedo after three terrain
/// iterations on the provisional common-grid TOA. Uses the same geometry, 500 m
/// finite box means, scratch and invalid-value rules as terrain correction.
/// Outputs are Float32 and disjoint; no adjacency or BRDF is folded into them.
/// Allocates/transfers no pixels and waits only on the explicit caller stream.
///
/// # Safety
/// Views belong to the current CUDA context and remain ready/live through call.
#[cfg(feature = "cuda")]
pub unsafe fn terrain_coefficients_cuda(
    inputs: [RasterView<'_>; 10],
    outputs: [RasterViewMut<'_>; 3],
    workspace: RasterViewMut<'_>,
    parameters: [f64; 2],
    stream: usize,
) -> Result<()> {
    let output = outputs.each_ref().map(|v| v.as_view());
    let work = workspace.as_view();
    let sizes = validate_correction(&inputs, &output, work, parameters, 0)?;
    ready(stream)?;
    check(
        cugeo_reflectance_correct(
            inputs.map(Field::from).as_ptr(),
            output.map(Field::from).as_ptr(),
            work.as_ptr() as *mut _,
            parameters.as_ptr(),
            sizes.as_ptr(),
            4,
            0,
            stream,
        ),
        "terrain coefficient preparation",
    )
}
