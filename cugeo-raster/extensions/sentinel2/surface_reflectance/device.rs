// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::lut::{Sen2CorLut, LATTICE_FLOATS};
use crate::cuda::check;
use crate::memory::{RasterView, RasterViewMut, Residency};
use crate::{DataType, Error, Result};
use std::ffi::{c_int, c_void};

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Field {
    data: *const c_void,
    width: usize,
    height: usize,
    row_stride: usize,
    pixel_stride: usize,
}

impl From<RasterView<'_>> for Field {
    fn from(v: RasterView<'_>) -> Self {
        Self {
            data: v.as_ptr().cast(),
            width: v.width(),
            height: v.height(),
            row_stride: v.row_stride_bytes(),
            pixel_stride: v.pixel_stride_bytes(),
        }
    }
}

impl From<crate::geolocation::CoordinateView<'_>> for Field {
    fn from(v: crate::geolocation::CoordinateView<'_>) -> Self {
        Self {
            data: v.as_ptr().cast(),
            width: v.shape()[1],
            height: v.shape()[0],
            row_stride: v.strides_bytes()[0],
            pixel_stride: v.strides_bytes()[1],
        }
    }
}

extern "C" {
    fn cugeo_reflectance_invert(
        inputs: *const Field,
        outputs: *const Field,
        stream: usize,
    ) -> c_int;
    fn cugeo_reflectance_upload(
        data: *const f32,
        destination: *const Field,
        stream: usize,
    ) -> c_int;
    fn cugeo_reflectance_sample(
        table: *const Field,
        inputs: *const Field,
        outputs: *const Field,
        stream: usize,
    ) -> c_int;
    fn cugeo_reflectance_normalize(
        inputs: *const Field,
        outputs: *const Field,
        irradiance: f64,
        stream: usize,
    ) -> c_int;
    fn cugeo_reflectance_encode(
        input: *const Field,
        output: *const Field,
        quantification: f64,
        offset: f64,
        stream: usize,
    ) -> c_int;
}

/// Invert `toa = p + t * surface / (1 - s * surface)` into Float32 storage.
///
/// Single-band CUDA inputs have positive strides and coefficient axes broadcast
/// from one. Output matches TOA and overlaps no input. Nonfinite values, p < 0,
/// t <= 0, s outside [0,1), or nonpositive/nonfinite denominators produce NaN.
/// Finite negative and >1 results remain unclipped; nodata must be NaN.
/// Allocates no device memory, transfers no pixels and waits only for `stream`.
///
/// # Safety
/// Views and the CUDA stream belong to the current context, remain live
/// for this call, and are ready for access on that stream.
pub unsafe fn toa_to_surface_cuda(
    toa: RasterView<'_>,
    path: RasterView<'_>,
    transmission: RasterView<'_>,
    albedo: RasterView<'_>,
    output: RasterViewMut<'_>,
    stream: usize,
) -> Result<()> {
    let inputs = [toa, path, transmission, albedo];
    let output = output.as_view();
    validate(
        &inputs,
        &[output],
        (toa.width(), toa.height()),
        DataType::F32,
    )?;
    ready(stream)?;
    check(
        unsafe {
            cugeo_reflectance_invert(
                inputs.map(Field::from).as_ptr(),
                [Field::from(output)].as_ptr(),
                stream,
            )
        },
        "surface-reflectance inversion",
    )
}

/// Upload one parsed lattice into a packed Float32 [7168,6] device raster.
/// Copies 172032 host bytes and waits for the caller stream; owns no device memory.
/// Capture on this stream is rejected before copying. Temporarily relaxes only
/// the calling thread's capture interaction mode and restores it before return.
/// A failed mode exchange aborts if the original/restored mode is unestablished,
/// including before copying. After a copy attempt, errors return only after the
/// stream drains; uncertain host-source completion aborts the process.
///
/// # Safety
/// Destination and the CUDA stream belong to the current context and
/// destination remains writable and live through the call.
pub unsafe fn upload_lut_cuda(
    table: &Sen2CorLut,
    destination: RasterViewMut<'_>,
    stream: usize,
) -> Result<()> {
    let view = destination.as_view();
    validate_table(view)?;
    ready(stream)?;
    check(
        unsafe { cugeo_reflectance_upload(table.values().as_ptr(), &Field::from(view), stream) },
        "LUT upload",
    )
}

/// Multilinearly sample six SI radiative terms into six Float32 CUDA rasters.
///
/// Coordinates are VIS km, solar zenith degrees, elevation km above sea level,
/// view zenith degrees, relative azimuth degrees (180 is backscatter). Valid
/// domains are [5,120], [0,70], [0,infinity), [0,10], [0,180]. Heights above
/// 3.5 km use 3.5. Invalid coordinates yield NaN in every term. Coordinates
/// broadcast to the output grid; outputs are mutually disjoint and overlap
/// no input or table. No allocation or transfer occurs; waits for `stream`.
///
/// # Safety
/// The table is an unmodified lattice uploaded by `upload_lut_cuda`. All views
/// and the CUDA stream belong to the current context, remain live for
/// the call and are ready on that stream. Writable output samples are mutually
/// disjoint and overlap neither coordinate inputs nor the table. Read-only
/// inputs may share storage.
pub unsafe fn sample_lut_cuda(
    table: RasterView<'_>,
    coordinates: [RasterView<'_>; 5],
    outputs: [RasterViewMut<'_>; 6],
    stream: usize,
) -> Result<()> {
    validate_table(table)?;
    let outputs = outputs.each_ref().map(|v| v.as_view());
    validate(
        &coordinates,
        &outputs,
        (outputs[0].width(), outputs[0].height()),
        DataType::F32,
    )?;

    ready(stream)?;
    check(
        unsafe {
            cugeo_reflectance_sample(
                &Field::from(table),
                coordinates.map(Field::from).as_ptr(),
                outputs.map(Field::from).as_ptr(),
                stream,
            )
        },
        "LUT interpolation",
    )
}

/// Normalize path radiance, diffuse flux, beam flux, spherical albedo and solar
/// zenith into dimensionless path, transmission and spherical albedo fields.
/// Irradiance is positive finite W m^-2 um^-1 at 1 AU; solar zenith is [0,70]
/// degrees. Radiance/flux are SI at 1 AU. Invalid solar zenith yields NaN path
/// and transmission. Inputs broadcast to the grid; output fields are disjoint.
/// No allocation or transfer occurs; waits for the caller stream.
///
/// # Safety
/// All views and the CUDA stream belong to the current context, remain
/// live through this call and are ready on that stream.
pub unsafe fn normalize_terms_cuda(
    inputs: [RasterView<'_>; 5],
    outputs: [RasterViewMut<'_>; 3],
    irradiance: f64,
    stream: usize,
) -> Result<()> {
    if !irradiance.is_finite() || irradiance <= 0. {
        return Err(Error::InvalidArgument(
            "solar irradiance must be finite and positive".into(),
        ));
    }
    let outputs = outputs.each_ref().map(|v| v.as_view());
    validate(
        &inputs,
        &outputs,
        (outputs[0].width(), outputs[0].height()),
        DataType::F32,
    )?;
    ready(stream)?;
    check(
        unsafe {
            cugeo_reflectance_normalize(
                inputs.map(Field::from).as_ptr(),
                outputs.map(Field::from).as_ptr(),
                irradiance,
                stream,
            )
        },
        "radiative-term normalization",
    )
}

/// Quantize Float32 physical reflectance into UInt16 counts.
///
/// DN = round_ties_even(surface * quantification - offset), clamped to
/// [1,65535]; nonfinite surface becomes nodata zero. Quantification is finite
/// positive and offset finite. No TOA-specific reflectance cap is applied.
/// Output matches input and overlaps it nowhere. No allocation or transfer
/// occurs; waits for `stream`. This does not create an L2A SAFE product.
///
/// # Safety
/// Both rasters and the CUDA stream belong to the current context,
/// remain live for the call and are ready on that stream.
pub unsafe fn encode_l2a_cuda(
    surface: RasterView<'_>,
    output: RasterViewMut<'_>,
    quantification: f64,
    offset: f64,
    stream: usize,
) -> Result<()> {
    if !quantification.is_finite() || quantification <= 0. || !offset.is_finite() {
        return Err(Error::InvalidArgument(
            "quantification must be finite positive and offset finite".into(),
        ));
    }
    let output = output.as_view();
    validate(
        &[surface],
        &[output],
        (surface.width(), surface.height()),
        DataType::U16,
    )?;
    ready(stream)?;
    check(
        unsafe {
            cugeo_reflectance_encode(
                &Field::from(surface),
                &Field::from(output),
                quantification,
                offset,
                stream,
            )
        },
        "surface-reflectance encoding",
    )
}

pub(super) fn ready(stream: usize) -> Result<()> {
    crate::cuda::require_current_stream(stream)?;
    Ok(())
}

pub(super) fn validate_table(v: RasterView<'_>) -> Result<()> {
    device(v, DataType::F32)?;
    if v.width() != 6
        || v.height() != LATTICE_FLOATS / 6
        || v.pixel_stride_bytes() != 4
        || v.row_stride_bytes() != 24
    {
        return Err(Error::InvalidArgument(
            "device LUT must be packed Float32 with shape [7168,6]".into(),
        ));
    }
    Ok(())
}

pub(super) fn device(v: RasterView<'_>, dtype: DataType) -> Result<()> {
    if v.dtype() != dtype || v.bands() != 1 {
        return Err(Error::Unsupported(
            "capability-gap: surface-reflectance raster dtype or band count".into(),
        ));
    }
    if v.residency() != Residency::CudaDevice {
        return Err(Error::InvalidArgument(
            "surface-reflectance rasters must reside on CUDA".into(),
        ));
    }
    Ok(())
}

pub(super) fn validate(
    inputs: &[RasterView<'_>],
    outputs: &[RasterView<'_>],
    grid: (usize, usize),
    output_type: DataType,
) -> Result<()> {
    grid.0
        .checked_mul(grid.1)
        .ok_or_else(|| Error::ResourceLimit("surface-reflectance grid overflows usize".into()))?;
    for &v in inputs {
        device(v, DataType::F32)?;
        if (v.width() != 1 && v.width() != grid.0) || (v.height() != 1 && v.height() != grid.1) {
            return Err(Error::InvalidArgument(
                "inputs must broadcast to the output grid".into(),
            ));
        }
    }
    for &v in outputs {
        device(v, output_type)?;
        if (v.width(), v.height()) != grid {
            return Err(Error::InvalidArgument(
                "output dimensions must match the requested grid".into(),
            ));
        }
    }
    Ok(())
}

extern "C" {
    fn cugeo_reflectance_calibrate(
        inputs: *const Field,
        output: *const Field,
        parameters: *const f64,
        stream: usize,
    ) -> c_int;
}

/// Convert corrected UInt16 L1B DN to Float32 TOA reflectance.
///
/// Inputs are DN, Float32 illumination U*cos(solar zenith), and UInt8 quality
/// validity (zero invalid). Illumination and quality axes broadcast from one.
/// Parameters are physical gain, radiometric DN offset, irradiance W m^-2
/// um^-1, nodata DN, saturated DN. Gain/irradiance are finite positive, offset
/// finite and special codes integers within UInt16. Special or masked pixels
/// and nonpositive/nonfinite illumination yield NaN. Finite negative and >1
/// reflectance remains unclipped. Waits for stream; no device allocation/copy.
///
/// # Safety
/// Views and the CUDA stream belong to the current context, remain
/// live through this call, and are ready on that stream. Writable output
/// samples are disjoint and overlap no DN, illumination or quality input.
/// Read-only inputs may share storage.
pub unsafe fn l1b_to_reflectance_cuda(
    inputs: [RasterView<'_>; 3],
    output: RasterViewMut<'_>,
    parameters: [f64; 5],
    stream: usize,
) -> Result<()> {
    if !parameters.iter().all(|v| v.is_finite())
        || parameters[0] <= 0.
        || parameters[2] <= 0.
        || parameters[3] == parameters[4]
        || parameters[3..]
            .iter()
            .any(|&v| v < 0. || v > 65535. || v.fract() != 0.)
    {
        return Err(Error::InvalidArgument(
            "invalid L1B gain, offset, irradiance or UInt16 special codes".into(),
        ));
    }
    let output = output.as_view();
    let grid = (output.width(), output.height());
    device(inputs[0], DataType::U16)?;
    device(inputs[2], DataType::U8)?;
    validate(&[inputs[1]], &[output], grid, DataType::F32)?;
    if (inputs[0].width(), inputs[0].height()) != grid
        || (inputs[2].width() != 1 && inputs[2].width() != grid.0)
        || (inputs[2].height() != 1 && inputs[2].height() != grid.1)
    {
        return Err(Error::InvalidArgument(
            "L1B grid or quality mask does not match output".into(),
        ));
    }

    ready(stream)?;
    check(
        unsafe {
            cugeo_reflectance_calibrate(
                inputs.map(Field::from).as_ptr(),
                &Field::from(output),
                parameters.as_ptr(),
                stream,
            )
        },
        "L1B radiometric calibration",
    )
}

pub(super) fn upload_buffer(
    data: *const c_void,
    count: usize,
    dtype: DataType,
    context: usize,
    stream: usize,
) -> Result<crate::layout_cuda::CudaBipAllocation> {
    extern "C" {
        fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            count: usize,
            kind: c_int,
            stream: *mut c_void,
        ) -> c_int;
    }
    let bytes = count
        .checked_mul(dtype.size())
        .ok_or_else(|| Error::ResourceLimit("surface resource staging extent overflow".into()))?;
    let mut allocation = crate::layout_cuda::CudaBipAllocationPlan::new(
        context,
        count,
        1,
        1,
        dtype,
        dtype.size(),
        bytes,
    )?
    .allocate()?;
    let copied = unsafe {
        cudaMemcpyAsync(
            allocation.as_view_mut().as_mut_ptr().cast(),
            data,
            bytes,
            1,
            stream as *mut c_void,
        )
    };
    let completed = unsafe { crate::cuda::synchronize(stream as *mut c_void) };
    crate::cuda::check(copied, "upload surface resources")?;
    crate::cuda::check(completed, "complete surface surface resource staging")?;
    Ok(allocation)
}

impl From<&crate::NativeDeviceRaster<'_>> for Field {
    fn from(v: &crate::NativeDeviceRaster<'_>) -> Self {
        Self {
            data: v.as_ptr().cast(),
            width: v.width(),
            height: v.height(),
            row_stride: v.row_stride(),
            pixel_stride: v.pixel_stride(),
        }
    }
}

pub(super) fn native_float(view: &crate::NativeDeviceRaster<'_>) -> Result<()> {
    if view.bands() != 1
        || !matches!(
            view.sample_type(),
            crate::NativeSampleType::F32 | crate::NativeSampleType::F64
        )
    {
        return Err(Error::Unsupported(
            "capability-gap: atmospheric fields need one Float32/Float64 band".into(),
        ));
    }
    Ok(())
}
