// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::io::masks::cuda_bridge::CMaskSampleSpec;
#[cfg(feature = "nvjpeg2k")]
use super::super::io::masks::cuda_bridge::{CMaskGrid, CMaskSamplingGrid};
use super::super::io::masks::CMaskSource;
use super::super::{call, checked_image_index, initialize_versioned_output, CError};
use crate::{Error, Jpeg2000Source};

#[cfg(test)]
include!("../../../tests/abi/generated/src_ffi_codecs_jpeg2000_masks.rs");

#[cfg(all(test, not(feature = "nvjpeg2k")))]
#[test]
fn lane_query_invalid_fields_and_missing_feature_classes() {
    let mut error: CError = unsafe { std::mem::zeroed() };
    error.abi_size = std::mem::size_of_val(&error) as u32;
    let missing = if cfg!(feature = "cuda") { 2 } else { 5 };
    unsafe {
        let mut cost: CJpeg2000RecordCost = std::mem::zeroed();
        cost.abi_size = std::mem::size_of_val(&cost) as u32;
        cost.flags = 1;
        assert_eq!(
            cugeo_raster_jpeg2000_prepared_record_cost(
                std::ptr::null(),
                std::ptr::null(),
                &mut cost,
                &mut error
            ),
            1
        );
        cost.flags = 0;
        assert_eq!(
            cugeo_raster_jpeg2000_prepared_record_cost(
                std::ptr::null(),
                std::ptr::null(),
                &mut cost,
                &mut error
            ),
            missing
        );
        assert_eq!(
            cugeo_raster_jpeg2000_affine_record_cost(
                std::ptr::null(),
                std::ptr::null(),
                &mut cost,
                &mut error
            ),
            missing
        );
        let mut spec: CMaskSampleSpec = std::mem::zeroed();
        spec.abi_size = std::mem::size_of_val(&spec) as u32;
        assert_eq!(
            cugeo_raster_jpeg2000_prepared_mask_sample_spec(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                2,
                &mut spec,
                &mut error
            ),
            1
        );
        assert_eq!(
            cugeo_raster_jpeg2000_prepared_mask_sample_spec(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                &mut spec,
                &mut error
            ),
            missing
        );
        assert_eq!(
            cugeo_raster_jpeg2000_affine_mask_sample_spec(
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                &mut spec,
                &mut error
            ),
            missing
        );
    }
}

#[cfg(test)]
#[test]
fn source_record_query_is_nonwarming_and_preserves_schema_guards() {
    let source = Jpeg2000Source::open("tests/data/jpeg2000_masks/allvalid_u8.jp2").unwrap();
    assert_eq!(source.retained_snapshot_record_cost().unwrap(), (0, 0));
    unsafe {
        let mut error: CError = std::mem::zeroed();
        error.abi_size = std::mem::size_of_val(&error) as u32;
        let mut cost: CJpeg2000RecordCost = std::mem::zeroed();
        cost.abi_size = std::mem::size_of_val(&cost) as u32;
        cost.flags = 1;
        assert_eq!(
            cugeo_raster_jpeg2000_source_record_cost(&source, &mut cost, &mut error),
            1
        );
        cost.flags = 0;
        assert_eq!(
            cugeo_raster_jpeg2000_source_record_cost(std::ptr::null(), &mut cost, &mut error),
            1
        );
        assert_eq!(
            cugeo_raster_jpeg2000_source_record_cost(&source, &mut cost, &mut error),
            0
        );
        assert_eq!((cost.source_identity, cost.source_payload_bytes), (0, 0));
        assert_eq!(
            (
                cost.plan_identity,
                cost.plan_payload_bytes,
                cost.sampling_plan_identity,
                cost.sampling_plan_payload_bytes,
                cost.prepared_payload_bytes,
                cost.execution_payload_bytes
            ),
            (0, 0, 0, 0, 0, 0)
        );
    }
    assert_eq!(source.retained_snapshot_record_cost().unwrap(), (0, 0));
}

#[repr(C)]
pub struct CJpeg2000RecordCost {
    pub abi_size: u32,
    pub flags: u32,
    pub source_identity: usize,
    pub plan_identity: usize,
    pub sampling_plan_identity: usize,
    pub source_payload_bytes: u64,
    pub plan_payload_bytes: u64,
    pub sampling_plan_payload_bytes: u64,
    pub prepared_payload_bytes: u64,
    pub execution_payload_bytes: u64,
}

unsafe fn record_cost_output(
    output: *mut CJpeg2000RecordCost,
    #[cfg(feature = "nvjpeg2k")] cost: crate::jpeg2000::mask_lanes::RecordCost,
) -> crate::Result<()> {
    #[cfg(not(feature = "nvjpeg2k"))]
    {
        let _ = output;
        Err(if cfg!(feature = "cuda") {
            Error::Unsupported("library was built without the nvjpeg2k feature".into())
        } else {
            Error::CudaUnavailable("library was built without CUDA JPEG2000 execution".into())
        })
    }
    #[cfg(feature = "nvjpeg2k")]
    {
        (*output).source_identity = cost.source_identity;
        (*output).plan_identity = cost.plan_identity;
        (*output).sampling_plan_identity = cost.sampling_plan_identity;
        (*output).source_payload_bytes = cost.source_bytes as u64;
        (*output).plan_payload_bytes = cost.plan_bytes as u64;
        (*output).sampling_plan_payload_bytes = cost.sampling_plan_bytes as u64;
        (*output).prepared_payload_bytes = cost.prepared_bytes as u64;
        (*output).execution_payload_bytes = cost.execution_bytes as u64;
        Ok(())
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_record_cost(
    source: *const Jpeg2000Source,
    output: *mut CJpeg2000RecordCost,
    error: *mut CError,
) -> u32 {
    use super::super::*;
    if ffi_error_aliases_opaque(error, source)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(source, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(output, "jpeg2000_record_cost", |v: &CJpeg2000RecordCost| {
            v.flags == 0
        })?;
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null JPEG2000 source".into()))?;
        let (identity, bytes) = source.retained_snapshot_record_cost()?;
        (*output).source_identity = identity;
        (*output).source_payload_bytes = bytes as u64;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_prepared_record_cost(
    source: *const Jpeg2000Source,
    prepared: *const super::super::Jpeg2000Prepared,
    output: *mut CJpeg2000RecordCost,
    error: *mut CError,
) -> u32 {
    use super::super::*;
    if ffi_error_aliases_opaque(error, source)
        || ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(source, output)
        || ffi_opaque_alias(prepared, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(output, "jpeg2000_record_cost", |v: &CJpeg2000RecordCost| {
            v.flags == 0
        })?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = (source, prepared);
            record_cost_output(output)
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let source = source
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null JPEG2000 source".into()))?;
            let prepared = prepared
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null JPEG2000 prepared owner".into()))?;
            record_cost_output(output, prepared.record_cost(source)?)
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_record_cost(
    source: *const Jpeg2000Source,
    prepared: *const super::super::Jpeg2000AffinePrepared,
    output: *mut CJpeg2000RecordCost,
    error: *mut CError,
) -> u32 {
    use super::super::*;
    if ffi_error_aliases_opaque(error, source)
        || ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(source, output)
        || ffi_opaque_alias(prepared, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(output, "jpeg2000_record_cost", |v: &CJpeg2000RecordCost| {
            v.flags == 0
        })?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = (source, prepared);
            record_cost_output(output)
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let source = source
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null JPEG2000 source".into()))?;
            let prepared = prepared.as_ref().ok_or_else(|| {
                Error::InvalidArgument("null JPEG2000 affine prepared owner".into())
            })?;
            record_cost_output(output, prepared.record_cost(source)?)
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_prepared_mask_sample_spec(
    source: *const Jpeg2000Source,
    prepared: *const super::super::Jpeg2000Prepared,
    selection: *const super::super::CJpeg2000SelectionV1,
    band: u64,
    coverage: u32,
    output: *mut CMaskSampleSpec,
    error: *mut CError,
) -> u32 {
    use super::super::*;
    if ffi_error_aliases_opaque(error, source)
        || ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, selection)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(source, output)
        || ffi_opaque_alias(prepared, output)
        || ffi_control_alias(selection, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(output, "mask_sample_spec", |v: &CMaskSampleSpec| {
            v.flags == 0
        })?;
        if coverage > 1 {
            return Err(Error::InvalidArgument("coverage must be 0 or 1".into()));
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = (source, prepared, selection, band);
            Err(if cfg!(feature = "cuda") {
                Error::Unsupported("library was built without the nvjpeg2k feature".into())
            } else {
                Error::CudaUnavailable("library was built without CUDA mask execution".into())
            })
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let source = source
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null JPEG2000 source".into()))?;
            let prepared = prepared
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null JPEG2000 prepared owner".into()))?;
            let selection =
                super::jpeg2000::native_selection(prepared, selection, |_, error| error)?;
            write_lane_spec(
                output,
                crate::jpeg2000::mask_lanes::direct(
                    source,
                    prepared,
                    selection,
                    checked_image_index(band)?,
                    coverage != 0,
                )?,
            )
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_mask_sample_spec(
    source: *const Jpeg2000Source,
    prepared: *const super::super::Jpeg2000AffinePrepared,
    band: u64,
    coverage: u32,
    output: *mut CMaskSampleSpec,
    error: *mut CError,
) -> u32 {
    use super::super::*;
    if ffi_error_aliases_opaque(error, source)
        || ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(source, output)
        || ffi_opaque_alias(prepared, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(output, "mask_sample_spec", |v: &CMaskSampleSpec| {
            v.flags == 0
        })?;
        if coverage > 1 {
            return Err(Error::InvalidArgument("coverage must be 0 or 1".into()));
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = (source, prepared, band);
            Err(if cfg!(feature = "cuda") {
                Error::Unsupported("library was built without the nvjpeg2k feature".into())
            } else {
                Error::CudaUnavailable("library was built without CUDA mask execution".into())
            })
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let source = source
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null JPEG2000 source".into()))?;
            let prepared = prepared.as_ref().ok_or_else(|| {
                Error::InvalidArgument("null JPEG2000 affine prepared owner".into())
            })?;
            write_lane_spec(
                output,
                crate::jpeg2000::mask_lanes::affine(
                    source,
                    prepared,
                    checked_image_index(band)?,
                    coverage != 0,
                )?,
            )
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_mask_source(
    source: *const Jpeg2000Source,
    band: u64,
    output: *mut CMaskSource,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "mask_source", |v: &CMaskSource| v.reserved0 == 0)?;
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null JPEG2000 source".into()))?;
        let facts = source.mask_source(checked_image_index(band)?)?;
        (*output).kind = facts.kind as u32;
        (*output).mask_flags = facts.flags;
        (*output).storage_image = facts.storage_image as u64;
        (*output).storage_band = facts.storage_band as u64;
        (*output).has_nodata = facts.nodata.is_some().into();
        (*output).nodata = facts.nodata.unwrap_or(0.0);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_mask_sample_spec(
    source: *const Jpeg2000Source,
    geometry: *const super::super::CReadGeometryRequest,
    interpolation: u32,
    discard_levels: u32,
    band: u64,
    output: *mut CMaskSampleSpec,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "mask_sample_spec", |_: &CMaskSampleSpec| true)?;
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null JPEG2000 source".into()))?;
        let facts = source.mask_source(checked_image_index(band)?)?;
        project_sample_spec(
            source,
            geometry,
            interpolation,
            discard_levels,
            facts,
            output,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_coverage_sample_spec(
    source: *const Jpeg2000Source,
    geometry: *const super::super::CReadGeometryRequest,
    interpolation: u32,
    discard_levels: u32,
    output: *mut CMaskSampleSpec,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "coverage_sample_spec", |_: &CMaskSampleSpec| true)?;
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null JPEG2000 source".into()))?;
        let coverage = crate::io::BandMaskInfo {
            kind: crate::io::MaskSourceKind::AllValid,
            flags: 0,
            storage_image: 0,
            storage_band: 0,
            nodata: None,
        };
        project_sample_spec(
            source,
            geometry,
            interpolation,
            discard_levels,
            coverage,
            output,
        )
    })
}

unsafe fn project_sample_spec(
    source: &Jpeg2000Source,
    geometry: *const super::super::CReadGeometryRequest,
    interpolation: u32,
    discard_levels: u32,
    facts: crate::io::BandMaskInfo,
    output: *mut CMaskSampleSpec,
) -> crate::Result<()> {
    let request = crate::ffi::io::read_geometry_request(geometry)?;
    if crate::Interpolation::from_u32(interpolation)? != crate::Interpolation::Nearest {
        return Err(Error::Unsupported(
            "missing capability: non-nearest JPEG2000 masks".into(),
        ));
    }
    if request.fill_value.is_some() {
        return Err(Error::InvalidArgument(
            "mask geometry cannot contain fill".into(),
        ));
    }
    if (request.image.width, request.image.height) != (source.info().width, source.info().height) {
        return Err(Error::InvalidArgument(
            "mask geometry does not match JPEG2000 source".into(),
        ));
    }
    let normalized = crate::normalize_read_geometry(request)?;
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (facts, normalized, discard_levels, output);
        Err(Error::CudaUnavailable(
            "library was built without CUDA mask execution".into(),
        ))
    }
    #[cfg(all(feature = "cuda", not(feature = "nvjpeg2k")))]
    {
        let _ = (facts, normalized, discard_levels, output);
        Err(Error::Unsupported(
            "library was built without the nvjpeg2k feature".into(),
        ))
    }
    #[cfg(feature = "nvjpeg2k")]
    {
        let _ = normalized;
        let image = source.info().image_spec()?;
        let plan = crate::Jpeg2000AffinePlan::for_read(
            image,
            request,
            crate::Interpolation::Nearest,
            discard_levels,
            None,
            None,
        )?;
        write_lane_spec(
            output,
            crate::jpeg2000::mask_lanes::project_affine(&plan, facts)?,
        )
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_masks_cuda_admit(
    source: *const Jpeg2000Source,
    geometry: *const super::super::CReadGeometryRequest,
    band_count: u64,
    dataset_mask: u32,
    max_compressed_bytes: u64,
    output: *const super::super::CNativeRasterV1,
    options: *const super::super::io::masks::cuda_bridge::CMaskCudaOptions,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("null JPEG2000 source".into()))?;
        let facts = source.mask_source(0)?;
        let maximum = checked_image_index(max_compressed_bytes)?;
        if maximum == 0 {
            return Err(Error::InvalidArgument(
                "maximum compressed bytes must be positive".into(),
            ));
        }
        let request = crate::ffi::io::read_geometry_request(geometry)?;
        if request.fill_value.is_some()
            || (request.image.width, request.image.height)
                != (source.info().width, source.info().height)
        {
            return Err(Error::InvalidArgument(
                "invalid JPEG2000 mask geometry".into(),
            ));
        }
        let normalized = crate::normalize_read_geometry(request)?;
        #[cfg(not(feature = "nvjpeg2k"))]
        let _ = facts;
        #[cfg(feature = "nvjpeg2k")]
        if facts.kind == crate::io::MaskSourceKind::Nodata
            && normalized.coverage[2] > 0.0
            && normalized.coverage[3] > 0.0
            && source.compressed_length_exceeds(maximum)
        {
            return Err(Error::Buffer(
                "JPEG2000 compressed source exceeds mask preparation budget".into(),
            ));
        }
        let bands = checked_image_index(band_count)?;
        let output = super::super::native_device_raster(
            output
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null mask output".into()))?,
        )?;
        if dataset_mask > 1
            || (dataset_mask == 1 && bands != 1)
            || bands == 0
            || output.bands() != bands
            || output.sample_type() != crate::NativeSampleType::U8
            || [output.height(), output.width()] != normalized.output_shape
        {
            return Err(Error::InvalidArgument(
                "JPEG2000 mask output shape or dtype mismatch".into(),
            ));
        }
        super::super::validate_versioned_output(
            options,
            "mask_cuda_options",
            |_: &super::super::io::masks::cuda_bridge::CMaskCudaOptions| true,
        )?;
        let options = &*options;
        if options.context == 0 {
            return Err(Error::InvalidArgument("mask context is null".into()));
        }
        if options.retained_device_bytes < output.extent_bytes() {
            return Err(Error::Buffer(
                "mask retained backing is below output extent".into(),
            ));
        }
        if options.retained_device_bytes > options.memory_budget_bytes {
            return Err(Error::ResourceLimit(
                "mask retained backing exceeds budget".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let samples = if dataset_mask == 1 {
                source.info().components
            } else {
                bands
            };
            let retained = samples
                .checked_add(dataset_mask as usize)
                .and_then(|count| {
                    count.checked_mul(
                        super::super::io::masks::cuda_bridge::mask_cuda_primitive_host_bytes(),
                    )
                })
                .and_then(|host| options.retained_device_bytes.checked_add(host))
                .ok_or_else(|| {
                    Error::ResourceLimit("JPEG2000 mask retained bytes overflow".into())
                })?;
            if retained > options.memory_budget_bytes {
                return Err(Error::ResourceLimit(
                    "JPEG2000 mask primitive records and backings exceed budget".into(),
                ));
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(Error::CudaUnavailable(
                "library was built without CUDA mask execution".into(),
            ))
        }
        #[cfg(all(feature = "cuda", not(feature = "nvjpeg2k")))]
        {
            Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ))
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            crate::cuda::require_device_buffer(
                options.context,
                output.as_ptr() as usize,
                output.extent_bytes(),
            )
        }
    })
}

#[cfg(feature = "nvjpeg2k")]
unsafe fn write_lane_spec(
    output: *mut CMaskSampleSpec,
    (facts, grid, sampling): crate::jpeg2000::mask_lanes::LaneMaskSpec,
) -> crate::Result<()> {
    (*output).source = CMaskSource {
        abi_size: std::mem::size_of::<CMaskSource>() as u32,
        flags: 0,
        kind: facts.kind as u32,
        mask_flags: facts.flags,
        storage_image: facts.storage_image as u64,
        storage_band: facts.storage_band as u64,
        has_nodata: facts.nodata.is_some().into(),
        reserved0: 0,
        nodata: facts.nodata.unwrap_or(0.0),
    };
    (*output).grid = CMaskGrid {
        abi_size: std::mem::size_of::<CMaskGrid>() as u32,
        flags: 0,
        width: grid.width,
        height: grid.height,
        scale: grid.scale,
        has_source: grid.source.is_some().into(),
        reserved0: 0,
        source_window: super::super::CWindow {
            abi_size: std::mem::size_of::<super::super::CWindow>() as u32,
            reserved: 0,
            x: grid.source.map_or(0, |roi| roi.x()),
            y: grid.source.map_or(0, |roi| roi.y()),
            width: grid.source.map_or(0, |roi| roi.width()),
            height: grid.source.map_or(0, |roi| roi.height()),
        },
    };
    (*output).sampling = CMaskSamplingGrid {
        abi_size: std::mem::size_of::<CMaskSamplingGrid>() as u32,
        flags: 0,
        has_source: sampling.has_source.into(),
        reserved0: 0,
        image_width: sampling.image.width,
        image_height: sampling.image.height,
        output_height: sampling.output_shape[0],
        output_width: sampling.output_shape[1],
        destination_origin: sampling.destination_origin,
        destination_to_source: sampling.destination_to_source,
        physical_bounds: sampling.physical_bounds,
    };
    Ok(())
}
