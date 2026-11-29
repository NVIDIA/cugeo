// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
#[cfg(feature = "extension-sentinel2")]
use crate::extensions::sentinel2::surface_reflectance::AtmosphericLut;
#[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
#[cfg(feature = "extension-sentinel2")]
use crate::extensions::sentinel2::surface_reflectance::AtmosphericLutPrepared as Prepared;
#[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
pub struct Prepared {
    _private: (),
}

#[cfg(feature = "extension-sentinel2")]
type LutAxis = (String, Vec<f64>);

#[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
unsafe fn mutable_device<'a>(raster: &CNativeRasterV1) -> Result<crate::NativeDeviceRasterMut<'a>> {
    let v = native_device_raster(raster)?;
    crate::NativeDeviceRasterMut::from_raw(
        v.as_ptr() as *mut _,
        v.extent_bytes(),
        v.width(),
        v.height(),
        v.bands(),
        v.row_stride(),
        v.pixel_stride(),
        v.band_stride(),
        v.sample_type(),
    )
}
#[cfg(feature = "extension-sentinel2")]
unsafe fn metadata(
    provenance: *const c_char,
    axis_count: usize,
    axis_names: *const *const c_char,
    axis_lengths: *const usize,
    axis_nodes: *const f64,
    node_count: usize,
) -> Result<(String, Vec<LutAxis>)> {
    if !(1..=6).contains(&axis_count) || provenance.is_null() {
        return Err(Error::InvalidArgument(
            "LUT provenance or axis count".into(),
        ));
    }
    ffi_byte_span(axis_names, axis_count, "LUT axis names")?;
    ffi_byte_span(axis_lengths, axis_count, "LUT axis lengths")?;
    ffi_byte_span(axis_nodes, node_count, "LUT nodes")?;
    let provenance = CStr::from_ptr(provenance)
        .to_str()
        .map_err(|_| Error::InvalidArgument("LUT provenance UTF8".into()))?
        .to_owned();
    let lengths = std::slice::from_raw_parts(axis_lengths, axis_count);
    if node_count == 0
        || lengths.iter().try_fold(0usize, |n, &v| n.checked_add(v)) != Some(node_count)
    {
        return Err(Error::InvalidArgument("LUT axis node extent".into()));
    }
    let mut axes = Vec::new();
    let mut offset = 0;
    for (i, &length) in lengths.iter().enumerate() {
        let name = *axis_names.add(i);
        if name.is_null() {
            return Err(Error::InvalidArgument("null LUT axis name".into()));
        }
        let name = CStr::from_ptr(name)
            .to_str()
            .map_err(|_| Error::InvalidArgument("LUT axis name UTF8".into()))?
            .to_owned();
        let nodes = std::slice::from_raw_parts(axis_nodes.add(offset), length).to_vec();
        offset += length;
        axes.push((name, nodes));
    }
    Ok((provenance, axes))
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_atmospheric_lut_create(
    band: u32,
    provenance: *const c_char,
    axis_count: usize,
    axis_names: *const *const c_char,
    axis_lengths: *const usize,
    axis_nodes: *const f64,
    node_count: usize,
    values: *const CNativeRasterV1,
    output: *mut *mut AtmosphericLut,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        if raw_ranges_overlap(error, 1, axis_names, axis_count)
            || raw_ranges_overlap(error, 1, axis_lengths, axis_count)
            || raw_ranges_overlap(error, 1, axis_nodes, node_count)
            || ffi_error_aliases(error, values)
            || ffi_error_aliases(error, output)
            || ffi_error_aliases(error, provenance)
        {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "atmospheric LUT output")?;
            if raw_ranges_overlap(output, 1, axis_names, axis_count)
                || raw_ranges_overlap(output, 1, axis_lengths, axis_count)
                || raw_ranges_overlap(output, 1, axis_nodes, node_count)
                || raw_ranges_overlap(output, 1, values, 1)
            {
                return Err(Error::InvalidArgument("LUT output aliases metadata".into()));
            }
            *output = std::ptr::null_mut();
            let (provenance, axes) = metadata(
                provenance,
                axis_count,
                axis_names,
                axis_lengths,
                axis_nodes,
                node_count,
            )?;
            ffi_byte_span(values, 1, "LUT coefficient values")?;
            let values = native_raster(&*values)?;
            *output = Box::into_raw(try_box(AtmosphericLut::from_host(
                band, axes, &values, provenance,
            )?)?);
            Ok(())
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if raw_ranges_overlap(error, 1, axis_names, axis_count)
            || raw_ranges_overlap(error, 1, axis_lengths, axis_count)
            || raw_ranges_overlap(error, 1, axis_nodes, node_count)
            || ffi_error_aliases(error, values)
            || ffi_error_aliases(error, output)
            || ffi_error_aliases(error, provenance)
        {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(output, 1, "extension handle output")?;
            if raw_ranges_overlap(output, 1, axis_names, axis_count)
                || raw_ranges_overlap(output, 1, axis_lengths, axis_count)
                || raw_ranges_overlap(output, 1, axis_nodes, node_count)
                || raw_ranges_overlap(output, 1, values, 1)
            {
                return Err(Error::InvalidArgument("LUT output aliases metadata".into()));
            }
            *output = ptr::null_mut();
            ffi_byte_span(values, 1, "LUT values descriptor")?;
            validate_versioned_output(values, "LUT values", |value: &CNativeRasterV1| {
                value.reserved.iter().all(|&word| word == 0)
            })?;
            let _ = (
                band,
                provenance,
                axis_count,
                axis_names,
                axis_lengths,
                axis_nodes,
                node_count,
                values,
                output,
                error,
            );
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_atmospheric_lut_release(plan: *mut AtmosphericLut) {
    #[cfg(feature = "extension-sentinel2")]
    {
        if !plan.is_null() {
            drop(Box::from_raw(plan));
        }
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        let _ = plan;
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_atmospheric_lut_staging_bytes(
    plan: *const AtmosphericLut,
    output: *mut usize,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, plan) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "LUT staging size")?;
            let plan = plan
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null LUT plan".into()))?;
            *output = plan.staging_bytes();
            Ok(())
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, plan) {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(output, 1, "extension scalar output")?;
            *output = 0;
            let _ = (plan, output, error);
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_atmospheric_lut_prepare_cuda(
    plan: *const AtmosphericLut,
    context: usize,
    stream: usize,
    output: *mut *mut Prepared,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, plan) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "prepared LUT output")?;
            *output = std::ptr::null_mut();
            let plan = plan
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null atmospheric LUT plan".into()))?;

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                *output = Box::into_raw(try_box(plan.prepare_cuda(context, stream)?)?);
                Ok(())
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            {
                let _ = (plan, context);
                Err(Error::Unsupported(
                    "missing-capability: atmospheric LUT preparation requires cuda".into(),
                ))
            }
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, plan) {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(output, 1, "extension handle output")?;
            *output = ptr::null_mut();

            let _ = (plan, context, stream, output, error);
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_atmospheric_lut_prepared_release(prepared: *mut Prepared) {
    #[cfg(feature = "extension-sentinel2")]
    {
        if !prepared.is_null() {
            drop(Box::from_raw(prepared));
        }
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        let _ = prepared;
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_atmospheric_lut_sample_cuda(
    prepared: *const Prepared,
    coordinates: *const CNativeRasterV1,
    axis_count: usize,
    outputs: *const CNativeRasterV1,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if raw_ranges_overlap(error, 1, coordinates, axis_count)
            || raw_ranges_overlap(error, 1, outputs, 3)
            || ffi_error_aliases_opaque(error, prepared)
        {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            if !(1..=6).contains(&axis_count) {
                return Err(Error::InvalidArgument("LUT coordinate axis count".into()));
            }
            ffi_byte_span(coordinates, axis_count, "LUT coordinates")?;
            ffi_byte_span(outputs, 3, "LUT outputs")?;

            let prepared = prepared
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null prepared atmospheric LUT".into()))?;
            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                let coordinates = (0..axis_count)
                    .map(|i| native_device_raster(&*coordinates.add(i)))
                    .collect::<Result<Vec<_>>>()?;
                let out = [
                    mutable_device(&*outputs)?,
                    mutable_device(&*outputs.add(1))?,
                    mutable_device(&*outputs.add(2))?,
                ];
                prepared.sample_cuda(&coordinates, out, stream)
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            {
                let _ = prepared;
                Err(Error::Unsupported(
                    "missing-capability: atmospheric LUT sampling requires cuda".into(),
                ))
            }
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if raw_ranges_overlap(error, 1, coordinates, axis_count)
            || raw_ranges_overlap(error, 1, outputs, 3)
            || ffi_error_aliases_opaque(error, prepared)
        {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(coordinates, axis_count, "extension control records")?;
            for i in 0..(axis_count) {
                let control = &*coordinates.add(i);
                abi(
                    control.abi_size,
                    std::mem::size_of::<CNativeRasterV1>(),
                    "extension control",
                )?;
                validate_flags(control.flags, 0, "extension control")?;
                validate_zero_reserved(&control.reserved, "extension control")?;
            }
            ffi_byte_span(outputs, 3, "extension control records")?;
            for i in 0..3 {
                let control = &*outputs.add(i);
                abi(
                    control.abi_size,
                    std::mem::size_of::<CNativeRasterV1>(),
                    "extension control",
                )?;
                validate_flags(control.flags, 0, "extension control")?;
                validate_zero_reserved(&control.reserved, "extension control")?;
            }

            let _ = (prepared, coordinates, axis_count, outputs, stream, error);
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_toa_to_surface_native_cuda(
    inputs: *const CNativeRasterV1,
    output: *const CRaster,
    stream: usize,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if raw_ranges_overlap(error, 1, inputs, 4) || ffi_error_aliases(error, output) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(inputs, 4, "native atmospheric inputs")?;
            super::surface_reflectance::descriptors(output, 1)?;

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                let read = |i: usize| native_device_raster(&*inputs.add(i));
                let inputs = [read(0)?, read(1)?, read(2)?, read(3)?];
                let [output] = super::surface_reflectance::outputs(output)?;
                crate::extensions::sentinel2::surface_reflectance::toa_to_surface_native_cuda(
                    inputs, output, stream,
                )
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            Err(Error::Unsupported(
                "missing-capability: native atmospheric inversion requires cuda".into(),
            ))
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if raw_ranges_overlap(error, 1, inputs, 4) || ffi_error_aliases(error, output) {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(inputs, 4, "extension control records")?;
            for i in 0..4 {
                let control = &*inputs.add(i);
                abi(
                    control.abi_size,
                    std::mem::size_of::<CNativeRasterV1>(),
                    "extension control",
                )?;
                validate_flags(control.flags, 0, "extension control")?;
                validate_zero_reserved(&control.reserved, "extension control")?;
            }
            super::surface_reflectance::descriptors(output, 1)?;

            let _ = (inputs, output, stream, error);
            Err(super::extension_unavailable())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_atmospheric_lut_prepare_device_cuda(
    band: u32,
    provenance: *const c_char,
    axis_count: usize,
    axis_names: *const *const c_char,
    axis_lengths: *const usize,
    axis_nodes: *const f64,
    node_count: usize,
    values: *const CNativeRasterV1,
    context: usize,
    stream: usize,
    output: *mut *mut Prepared,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    let _ = stream;
    #[cfg(feature = "extension-sentinel2")]
    {
        if raw_ranges_overlap(error, 1, axis_names, axis_count)
            || raw_ranges_overlap(error, 1, axis_lengths, axis_count)
            || raw_ranges_overlap(error, 1, axis_nodes, node_count)
            || ffi_error_aliases(error, values)
            || ffi_error_aliases(error, output)
            || ffi_error_aliases(error, provenance)
        {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "device LUT prepared output")?;
            if raw_ranges_overlap(output, 1, axis_names, axis_count)
                || raw_ranges_overlap(output, 1, axis_lengths, axis_count)
                || raw_ranges_overlap(output, 1, axis_nodes, node_count)
                || raw_ranges_overlap(output, 1, values, 1)
            {
                return Err(Error::InvalidArgument(
                    "device LUT output aliases metadata".into(),
                ));
            }
            *output = std::ptr::null_mut();
            let (provenance, axes) = metadata(
                provenance,
                axis_count,
                axis_names,
                axis_lengths,
                axis_nodes,
                node_count,
            )?;
            ffi_byte_span(values, 1, "device LUT values")?;

            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                let values = native_device_raster(&*values)?;
                *output = Box::into_raw(try_box(AtmosphericLut::prepare_device_cuda(
                    band, axes, &values, provenance, context, stream,
                )?)?);
                Ok(())
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            {
                let _ = (band, axes, provenance, context);
                Err(Error::Unsupported(
                    "missing-capability: device LUT preparation requires cuda".into(),
                ))
            }
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if raw_ranges_overlap(error, 1, axis_names, axis_count)
            || raw_ranges_overlap(error, 1, axis_lengths, axis_count)
            || raw_ranges_overlap(error, 1, axis_nodes, node_count)
            || ffi_error_aliases(error, values)
            || ffi_error_aliases(error, output)
            || ffi_error_aliases(error, provenance)
        {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(output, 1, "extension handle output")?;
            if raw_ranges_overlap(output, 1, axis_names, axis_count)
                || raw_ranges_overlap(output, 1, axis_lengths, axis_count)
                || raw_ranges_overlap(output, 1, axis_nodes, node_count)
                || raw_ranges_overlap(output, 1, values, 1)
            {
                return Err(Error::InvalidArgument(
                    "device LUT output aliases metadata".into(),
                ));
            }
            *output = ptr::null_mut();
            ffi_byte_span(values, 1, "LUT values descriptor")?;
            validate_versioned_output(values, "LUT values", |value: &CNativeRasterV1| {
                value.reserved.iter().all(|&word| word == 0)
            })?;

            let _ = (
                band,
                provenance,
                axis_count,
                axis_names,
                axis_lengths,
                axis_nodes,
                node_count,
                values,
                context,
                stream,
                output,
                error,
            );
            Err(super::extension_unavailable())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_atmospheric_lut_prepared_staging_bytes(
    prepared: *const Prepared,
    output: *mut usize,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "extension-sentinel2")]
    {
        if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, prepared) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            ffi_byte_span(output, 1, "prepared LUT staging size")?;
            let prepared = prepared
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null prepared LUT".into()))?;
            #[cfg(all(feature = "cuda", feature = "extension-sentinel2"))]
            {
                *output = prepared.staging_bytes();
                Ok(())
            }
            #[cfg(not(all(feature = "cuda", feature = "extension-sentinel2")))]
            {
                let _ = prepared;
                Err(Error::Unsupported(
                    "missing-capability: prepared LUT requires cuda".into(),
                ))
            }
        })
    }
    #[cfg(not(feature = "extension-sentinel2"))]
    {
        if ffi_error_aliases(error, output) || ffi_error_aliases_opaque(error, prepared) {
            return Code::InvalidArgument as u32;
        }

        call(error, || {
            ffi_byte_span(output, 1, "extension scalar output")?;
            *output = 0;
            let _ = (prepared, output, error);
            Err(super::extension_unavailable())
        })
    }
}

#[cfg(not(feature = "extension-sentinel2"))]
pub struct AtmosphericLut {
    _private: (),
}
