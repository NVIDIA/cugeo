// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Float32/Float64 atmospheric input promotion; Float32 surface output.
use super::device::{device, native_float, ready, Field};
use crate::memory::RasterViewMut;
use crate::{DataType, Error, NativeDeviceRaster, NativeSampleType, Result};
extern "C" {
    fn cugeo_surface_invert_native(
        inputs: *const Field,
        output: *const Field,
        precision: u32,
        stream: usize,
    ) -> i32;
}
/// Invert TOA using broadcast Float32/Float64 path/transmission/albedo fields.
/// Arithmetic follows each expression's native C++ floating promotion;
/// output is Float32. Positive strides, matching TOA/output grids, no output/input
/// overlap. Invalid/nonphysical coefficients or denominator write NaN; finite
/// negative and >1 reflectance remain unclipped. No pixel transfer/allocation;
/// waits only on supplied CUDA stream in the current context.
///
/// # Safety
/// CUDA buffers belong to current context, remain ready/live through completion.
/// Writable samples are disjoint and output must not overlap inputs.
pub unsafe fn toa_to_surface_native_cuda(
    inputs: [NativeDeviceRaster<'_>; 4],
    output: RasterViewMut<'_>,
    stream: usize,
) -> Result<()> {
    ready(stream)?;
    let out = output.as_view();
    device(out, DataType::F32)?;
    let shape = (out.width(), out.height());
    let mut precision = 0;
    for (i, input) in inputs.iter().enumerate() {
        native_float(input)?;
        if (input.width() != 1 && input.width() != shape.0)
            || (input.height() != 1 && input.height() != shape.1)
            || (i == 0 && (input.width(), input.height()) != shape)
        {
            return Err(Error::InvalidArgument(
                "native atmospheric inputs must broadcast to TOA/output".into(),
            ));
        }
        precision |= u32::from(input.sample_type() == NativeSampleType::F64) << i;
    }
    crate::cuda::check(
        cugeo_surface_invert_native(
            inputs.each_ref().map(Field::from).as_ptr(),
            &Field::from(out),
            precision,
            stream,
        ),
        "native atmospheric inversion",
    )
}
