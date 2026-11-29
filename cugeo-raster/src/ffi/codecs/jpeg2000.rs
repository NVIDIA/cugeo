// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::jpeg2000_batch::CJpeg2000BatchAvailability;
unsafe fn jpeg2000_source_ref<'a>(source: *const Jpeg2000Source) -> Result<&'a Jpeg2000Source> {
    let source = source
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("JPEG2000 source is null".into()))?;
    source.require_process()?;
    Ok(source)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_get_metadata_v1(
    source: *const Jpeg2000Source,
    output: *mut *mut crate::io::catalog::OwnedCatalog,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        crate::ffi::io::catalog::copy_catalog(jpeg2000_source_ref(source)?.metadata(), output)
    })
}

fn rejected(reason: crate::Jpeg2000RejectionReason, error: Error) -> Error {
    Error::Jpeg2000Rejected {
        reason,
        message: error.to_string(),
    }
}

pub(super) unsafe fn band_map<'a>(indexes: *const u32, count: usize) -> Result<Option<&'a [u32]>> {
    if count == 0 && !indexes.is_null() {
        return Err(Error::InvalidArgument(
            "JPEG2000 band indexes are empty".into(),
        ));
    }
    Ok(ffi_byte_span(indexes, count, "JPEG2000 band map")?
        .map(|_| slice::from_raw_parts(indexes, count)))
}

fn rejection(error: &Error) -> u32 {
    match error {
        Error::Jpeg2000Rejected { reason, .. } => *reason as u32,
        _ => crate::Jpeg2000RejectionReason::BackendRejected as u32,
    }
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_open_v1(
    path: *const c_char,
    output: *mut *mut Jpeg2000Source,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 source output pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        let path = path
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 path is null".into()))?;
        let path = CStr::from_ptr(path)
            .to_str()
            .map_err(|_| Error::InvalidArgument("JPEG2000 path is not UTF-8".into()))?;
        *output = Box::into_raw(try_box(Jpeg2000Source::open(path)?)?);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_info_v1(
    source: *const Jpeg2000Source,
    output: *mut CJpeg2000InfoV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "jpeg2000_info_v1", |value: &CJpeg2000InfoV1| {
            value.resolution_levels == 0
                && value.tile_width == 0
                && value.tile_height == 0
                && value.tile_x_origin == 0
                && value.tile_y_origin == 0
                && value.tiles_x == 0
                && value.tiles_y == 0
        })?;
        let source = jpeg2000_source_ref(source)?;
        let info = source.info();
        (*output).container = info.container as u32;
        (*output).metadata_authority = source.metadata_authority() as u32;
        (*output).dtype = info.dtype as u32;
        (*output).precision = u32::from(info.precision);
        (*output).width = info.width as u64;
        (*output).height = info.height as u64;
        (*output).components = info.components as u64;
        (*output).codec = 1;
        (*output).resolution_levels = info.resolution_levels;
        (*output).tile_width = info.tile_width as u64;
        (*output).tile_height = info.tile_height as u64;
        (*output).tile_x_origin = info.tile_x_origin as u64;
        (*output).tile_y_origin = info.tile_y_origin as u64;
        (*output).tiles_x = info.tiles_x as u64;
        (*output).tiles_y = info.tiles_y as u64;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_get_block_shape(
    source: *const Jpeg2000Source,
    height: *mut u64,
    width: *mut u64,
    error: *mut CError,
) -> u32 {
    if !height.is_null() {
        *height = 0;
    }
    if !width.is_null() {
        *width = 0;
    }
    call(error, || {
        if height.is_null() || width.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 block shape outputs must be non-null".into(),
            ));
        }
        let shape = jpeg2000_source_ref(source)?.block_shape();
        *height = shape.0 as u64;
        *width = shape.1 as u64;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_get_band_extra_sample(
    source: *const Jpeg2000Source,
    band_index: u64,
    status: *mut u32,
    value: *mut u32,
    error: *mut CError,
) -> u32 {
    if !status.is_null() {
        *status = C_METADATA_ABSENT;
    }
    if !value.is_null() {
        *value = 0;
    }
    call(error, || {
        if status.is_null() || value.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 ExtraSamples outputs must be non-null".into(),
            ));
        }
        let source = jpeg2000_source_ref(source)?;
        let index = usize::try_from(band_index)
            .ok()
            .filter(|index| *index < source.info().components)
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 band index is out of range".into()))?;
        if let Some(extra) = source
            .write_metadata()
            .and_then(|metadata| metadata.bands[index].extra_sample)
        {
            *status = C_METADATA_PRESENT;
            *value = u32::from(extra);
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_georeference_v1(
    source: *const Jpeg2000Source,
    output: *mut CGeoreferenceV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "georeference_v1", |value: &CGeoreferenceV1| {
            value.reserved.iter().all(|reserved| *reserved == 0)
        })?;
        if let Some(georeference) = jpeg2000_source_ref(source)?.georeference() {
            write_georeference_v1(output, georeference);
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_get_band_info_v1(
    source: *const Jpeg2000Source,
    buffer: *mut CBandInfoV1,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    call(error, || {
        if required.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 band metadata required-count pointer is null".into(),
            ));
        }
        let source = jpeg2000_source_ref(source)?;
        let metadata = source.write_metadata();
        if metadata.is_none() && !source.has_band_color_metadata() {
            return if buffer.is_null() || capacity == 0 {
                Ok(())
            } else {
                Err(Error::InvalidArgument(
                    "JPEG2000 band metadata capacity is nonzero but the source has no band metadata".into(),
                ))
            };
        }
        let count = source.info().components;
        *required = count;
        if buffer.is_null() {
            return if capacity == 0 {
                Ok(())
            } else {
                Err(Error::InvalidArgument(
                    "JPEG2000 band metadata buffer is null with nonzero capacity".into(),
                ))
            };
        }
        if capacity < count {
            return Err(Error::Buffer(format!(
                "JPEG2000 band metadata buffer needs {} elements",
                count
            )));
        }
        for index in 0..count {
            validate_versioned_output(
                buffer.add(index),
                &format!("jpeg2000 band_info_v1[{index}]"),
                |value: &CBandInfoV1| value.reserved.iter().all(|reserved| *reserved == 0),
            )?;
        }
        let sample_type = metadata.map_or_else(
            || NativeSampleType::from(source.info().dtype),
            |value| value.sample_type,
        );
        let sample_type_code = match sample_type {
            NativeSampleType::U8 => C_SAMPLE_UINT8,
            NativeSampleType::U16 => C_SAMPLE_UINT16,
            NativeSampleType::I16 => C_SAMPLE_INT16,
            NativeSampleType::I32 => C_SAMPLE_INT32,
            NativeSampleType::F32 => C_SAMPLE_FLOAT32,
            NativeSampleType::F64 => C_SAMPLE_FLOAT64,
        };
        for index in 0..count {
            let band = metadata.map(|value| &value.bands[index]);
            let output = buffer.add(index);
            ptr::write_bytes(output, 0, 1);
            (*output).abi_size = std::mem::size_of::<CBandInfoV1>() as u32;
            (*output).band_index = index as u64;
            (*output).sample_type = sample_type_code;
            (*output).bits_per_sample = metadata.map_or(source.info().precision as u32, |value| {
                (value.sample_type.size() * 8) as u32
            });
            (*output).color_interpretation =
                super::super::io::c_color_interpretation(band.map_or_else(
                    || source.color_interpretation(index),
                    |value| value.color_interpretation,
                ));
            (*output).tiff_extra_sample = band
                .and_then(|value| value.extra_sample)
                .map_or(0, u32::from);
            if let Some(nodata) = metadata.and_then(|value| value.nodata) {
                (*output).has_nodata = 1;
                (*output).nodata = nodata;
            }
            if let Some(scale) = band.and_then(|value| value.scale) {
                (*output).scale_status = C_METADATA_PRESENT;
                (*output).scale = scale;
            }
            if let Some(offset) = band.and_then(|value| value.offset) {
                (*output).offset_status = C_METADATA_PRESENT;
                (*output).offset = offset;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_get_rpc_coefficients_v1(
    source: *const Jpeg2000Source,
    buffer: *mut f64,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    initialize_query_buffer(buffer, capacity);
    call(error, || {
        let source = jpeg2000_source_ref(source)?;
        let values = source
            .write_metadata()
            .and_then(|metadata| metadata.rpc.as_ref())
            .or_else(|| source.georeference().and_then(|value| value.rpc()))
            .and_then(crate::RpcMetadata::geotiff_tag)
            .map_or(&[][..], |values| &values[..]);
        super::super::io::copy_query_slice(
            values,
            buffer,
            capacity,
            required,
            "JPEG2000 RPC coefficients",
        )
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_read_device_v1(
    source: *const Jpeg2000Source,
    window: *const CWindow,
    destination: *const CRaster,
    stream: usize,
    band_indexes: *const u32,
    band_index_count: usize,
    output: *mut *mut NvImageCodecDecode,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 decode output pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        let indexes = band_map(band_indexes, band_index_count)?;
        #[cfg(not(feature = "nvimagecodec"))]
        {
            let _ = (source, window, destination, stream, indexes);
            return Err(Error::Unsupported(
                "library was built without the nvimagecodec feature".into(),
            ));
        }
        #[cfg(feature = "nvimagecodec")]
        {
            let source = jpeg2000_source_ref(source)?;
            let window = if window.is_null() {
                None
            } else {
                Some(c_window_value(&*window, "JPEG2000 source window")?)
            };
            let destination = destination
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 destination is null".into()))?;
            abi(
                destination.abi_size,
                std::mem::size_of::<CRaster>(),
                "JPEG2000 destination",
            )?;
            let mut destination = RasterViewMut::from_raw(
                destination.data.cast::<u8>(),
                destination.extent_bytes,
                destination.width,
                destination.height,
                destination.bands,
                destination.row_stride_bytes,
                destination.pixel_stride_bytes,
                destination.band_stride_bytes,
                DataType::from_u32(destination.dtype)?,
                Residency::CudaDevice,
            )?;
            *output = Box::into_raw(try_box(source.enqueue_device_read(
                window,
                &mut destination,
                stream,
                indexes,
            )?)?);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_release(source: *mut Jpeg2000Source) {
    release_boxed(source);
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_close_v1(
    source: *mut *mut Jpeg2000Source,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot_validated(
        source,
        error,
        "JPEG2000 source handle pointer is null",
        cugeo_raster_jpeg2000_source_release,
        |source| source.require_process(),
    )
}
use super::super::*;

#[cfg(feature = "nvjpeg2k")]
pub(super) fn scratch_limit(kind: u32, capacity: u64) -> Result<crate::Jpeg2000ScratchLimit> {
    match kind {
        0 if capacity == 0 => Ok(crate::Jpeg2000ScratchLimit::Unknown),
        1 => {
            crate::Jpeg2000ScratchLimit::explicit(usize::try_from(capacity).map_err(|_| {
                Error::Unsupported("JPEG2000 scratch capacity exceeds size_t".into())
            })?)
        }
        _ => Err(Error::InvalidArgument(
            "JPEG2000 scratch kind/capacity combination is invalid".into(),
        )),
    }
}

#[cfg(feature = "nvjpeg2k")]
pub(super) fn backend_policy(value: u32) -> Result<crate::Jpeg2000BackendPolicy> {
    match value {
        1 => Ok(crate::Jpeg2000BackendPolicy::NvImageCodec),
        2 => Ok(crate::Jpeg2000BackendPolicy::DirectNvJpeg2000),
        _ => Err(Error::InvalidArgument(
            "JPEG2000 backend policy is unknown".into(),
        )),
    }
}

#[cfg(feature = "nvjpeg2k")]
pub(super) fn write_prepare_receipt(
    output: &mut CJpeg2000PrepareReceiptV1,
    receipt: Jpeg2000PrepareReceipt,
) {
    let image = receipt.image;
    let grid = image.reference_grid();
    output.schema_version = crate::JPEG2000_PREPARED_CONTRACT_VERSION;
    output.parser = 1;
    output.container = receipt.container as u32;
    output.metadata_authority = receipt.metadata_authority as u32;
    output.codec = 1;
    output.backend_policy = receipt.backend as u32;
    output.first_rejection = 0;
    output.fallback = u32::from(receipt.fallback);
    output.source_components = image.components() as u32;
    output.source_precision = u32::from(image.precision());
    output.source_dtype = image.dtype() as u32;
    output.resolution_levels = image.resolution_levels();
    output.requested_device_scratch_kind = u32::from(receipt.device_scratch.is_known());
    output.requested_pinned_scratch_kind = u32::from(receipt.pinned_scratch.is_known());
    output.context = receipt.context;
    output.stream = receipt.stream;
    output.source_x_origin = grid.x_origin() as u64;
    output.source_y_origin = grid.y_origin() as u64;
    output.source_x_limit = grid.x_limit() as u64;
    output.source_y_limit = grid.y_limit() as u64;
    output.source_width = image.width() as u64;
    output.source_height = image.height() as u64;
    output.requested_device_scratch_capacity_bytes =
        receipt.device_scratch.capacity_bytes().unwrap_or(0) as u64;
    output.requested_pinned_scratch_capacity_bytes =
        receipt.pinned_scratch.capacity_bytes().unwrap_or(0) as u64;
    output.source_file_bytes = receipt.source_file_bytes as u64;
    output.storage_read_bytes = receipt.storage_read_bytes as u64;
    output.retained_compressed_bytes = receipt.retained_compressed_bytes as u64;
    output.compressed_host_allocation_calls = receipt.compressed_host_allocation_calls;
    output.cugeo_raster_retained_host_bytes = receipt.retained_compressed_bytes as u64;
    output.preparation_duration_ns = receipt.preparation_duration_ns;
    output.known_flags = 4
        | u64::from(receipt.device_scratch.is_known())
        | (u64::from(receipt.pinned_scratch.is_known()) << 1);
}

#[cfg(feature = "nvjpeg2k")]
pub(super) fn write_execution_receipt(
    output: &mut CJpeg2000ExecutionReceiptV1,
    receipt: Jpeg2000ExecutionReceipt,
) {
    let bounds = receipt.selection.resolution_bounds();
    let window = receipt.selection.window();
    output.backend_policy = receipt.backend as u32;
    output.first_rejection = 0;
    output.fallback = u32::from(receipt.fallback);
    output.device_completion = receipt.completion as u32;
    output.discard_levels = receipt.selection.discard_levels();
    output.resolution_x_origin = bounds.x_origin() as u64;
    output.resolution_y_origin = bounds.y_origin() as u64;
    output.resolution_x_limit = bounds.x_limit() as u64;
    output.resolution_y_limit = bounds.y_limit() as u64;
    output.resolution_width = bounds.width() as u64;
    output.resolution_height = bounds.height() as u64;
    output.source_window_x = window.x() as u64;
    output.source_window_y = window.y() as u64;
    output.source_window_width = window.width() as u64;
    output.source_window_height = window.height() as u64;
    output.logical_output_bytes = receipt.logical_output_bytes as u64;
    output.addressed_output_bytes = receipt.addressed_output_bytes as u64;
    output.caller_output_capacity_bytes = receipt.caller_output_capacity_bytes as u64;
    output.cugeo_raster_output_allocation_calls = 0;
    output.device_scratch_capacity_bytes = receipt.device_scratch_capacity_bytes.unwrap_or(0);
    output.device_scratch_high_water_bytes = receipt.device_scratch_high_water_bytes;
    output.device_scratch_allocation_calls = receipt.device_scratch_allocation_calls;
    output.pinned_scratch_capacity_bytes = receipt.pinned_scratch_capacity_bytes.unwrap_or(0);
    output.pinned_scratch_high_water_bytes = receipt.pinned_scratch_high_water_bytes;
    output.pinned_scratch_allocation_calls = receipt.pinned_scratch_allocation_calls;
    output.foreign_device_capacity_bytes = receipt.device_scratch_capacity_bytes.unwrap_or(0);
    output.foreign_device_high_water_bytes = receipt.device_scratch_high_water_bytes;
    output.foreign_pinned_capacity_bytes = receipt.pinned_scratch_capacity_bytes.unwrap_or(0);
    output.foreign_pinned_high_water_bytes = receipt.pinned_scratch_high_water_bytes;
    output.conversion_bytes = receipt.conversion_bytes;
    output.intermediate_bytes = receipt.intermediate_bytes as u64;
    output.band_map_upload_bytes = receipt.band_map_upload_bytes as u64;
    output.host_submission_ns = receipt.host_submission_ns;
    output.known_flags = (1 << 1)
        | (1 << 3)
        | (1 << 5)
        | (1 << 7)
        | u64::from(receipt.device_scratch_capacity_bytes.is_some())
        | (u64::from(receipt.pinned_scratch_capacity_bytes.is_some()) << 2)
        | (u64::from(receipt.device_scratch_capacity_bytes.is_some()) << 4)
        | (u64::from(receipt.pinned_scratch_capacity_bytes.is_some()) << 6);
}

#[cfg(feature = "nvjpeg2k")]
fn snapshot_preparation_error(error: Error) -> Error {
    match error {
        Error::Buffer(_) => rejected(
            crate::Jpeg2000RejectionReason::CompressedFileTooLarge,
            error,
        ),
        other => other,
    }
}

#[no_mangle]
#[allow(clippy::redundant_closure_call)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_prepare_device_v1(
    source: *const Jpeg2000Source,
    options: *const CJpeg2000PrepareOptionsV1,
    device_resource: *const super::super::CMemoryResource,
    pinned_resource: *const super::super::CMemoryResource,
    output: *mut *mut Jpeg2000Prepared,
    receipt: *mut CJpeg2000PrepareReceiptV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 prepared output is null".into(),
            ));
        }
        *output = ptr::null_mut();
        initialize_versioned_output(receipt, "jpeg2000_prepare_receipt_v1", |value| {
            value.flags == 0 && value.reserved.iter().all(|item| *item == 0)
        })?;
        let result = (|| {
            ffi_byte_span(options, 1, "JPEG2000 prepare options")?;
            abi(
                options.cast::<u32>().read(),
                std::mem::size_of::<CJpeg2000PrepareOptionsV1>(),
                "jpeg2000_prepare_options_v1",
            )?;
            let options = &*options;
            if options.flags != 0
                || options.reserved0 != 0
                || options.reserved.iter().any(|v| *v != 0)
            {
                return Err(Error::InvalidArgument(
                    "JPEG2000 prepare options reserved fields must be zero".into(),
                ));
            }
            (*receipt).backend_policy = options.backend_policy;
            (*receipt).context = options.context;
            (*receipt).stream = options.stream;
            let indexes = band_map(options.band_indexes, options.band_index_count)?;
            #[cfg(not(feature = "nvjpeg2k"))]
            {
                let _ = (source, device_resource, pinned_resource, indexes);
                Err(rejected(
                    crate::Jpeg2000RejectionReason::BackendUnavailable,
                    Error::Unsupported("library was built without the nvjpeg2k feature".into()),
                ))
            }
            #[cfg(feature = "nvjpeg2k")]
            {
                let source = jpeg2000_source_ref(source)?;
                let requested_pool = options.pool;
                let mut native_options = crate::Jpeg2000PrepareOptions::new(
                    options.context,
                    options.stream,
                    backend_policy(options.backend_policy)?,
                    usize::try_from(options.max_compressed_bytes).map_err(|_| {
                        rejected(
                            crate::Jpeg2000RejectionReason::CompressedFileTooLarge,
                            Error::Unsupported(
                                "JPEG2000 maximum compressed bytes exceeds size_t".into(),
                            ),
                        )
                    })?,
                    scratch_limit(
                        options.device_scratch_kind,
                        options.device_scratch_capacity_bytes,
                    )
                    .map_err(|error| {
                        rejected(crate::Jpeg2000RejectionReason::BackendRejected, error)
                    })?,
                    scratch_limit(
                        options.pinned_scratch_kind,
                        options.pinned_scratch_capacity_bytes,
                    )
                    .map_err(|error| {
                        rejected(crate::Jpeg2000RejectionReason::BackendRejected, error)
                    })?,
                )?;
                if let Some(indexes) = indexes {
                    native_options = native_options.with_band_indexes(indexes)?;
                }
                let options = if requested_pool.is_null() {
                    native_options
                } else {
                    native_options
                        .with_pool(super::jpeg2000_pool::pool_ref(requested_pool)?.clone())
                };
                let resources = match (device_resource.is_null(), pinned_resource.is_null()) {
                    (true, true) => None,
                    (false, false) => Some((
                        super::super::memory::clone_memory_resource(device_resource)?,
                        super::super::memory::clone_memory_resource(pinned_resource)?,
                    )),
                    _ => {
                        return Err(Error::InvalidArgument(
                            "JPEG2000 requires both device and pinned resources".into(),
                        ))
                    }
                };
                #[cfg(not(test))]
                let preparation = source.prepare_device_with_snapshot_error(
                    options,
                    resources,
                    snapshot_preparation_error,
                );
                #[cfg(test)]
                let preparation = tests::prepare_device(source, options, resources);
                let prepared = preparation.map_err(|error| match error {
                    Error::Buffer(_)
                    | Error::ResourceLimit(_)
                    | Error::InvalidArgument(_)
                    | Error::CudaUnavailable(_)
                    | Error::Cuda(_) => error,
                    Error::Jpeg2000Rejected { .. } => error,
                    _ => rejected(crate::Jpeg2000RejectionReason::BackendRejected, error),
                })?;
                write_prepare_receipt(&mut *receipt, prepared.receipt());
                *output = Box::into_raw(try_box(prepared)?);
                Ok(())
            }
        })();
        if let Err(ref failure) = result {
            (*receipt).first_rejection = rejection(failure);
        }
        result
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_prepared_receipt_v1(
    prepared: *const Jpeg2000Prepared,
    receipt: *mut CJpeg2000PrepareReceiptV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(receipt, "jpeg2000_prepare_receipt_v1", |value| {
            value.flags == 0 && value.reserved.iter().all(|item| *item == 0)
        })?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = prepared;
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let prepared = prepared
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 prepared owner is null".into()))?;
            write_prepare_receipt(&mut *receipt, prepared.receipt());
            Ok(())
        }
    })
}

#[cfg(feature = "nvjpeg2k")]
pub(super) unsafe fn native_selection(
    prepared: &Jpeg2000Prepared,
    selection: *const CJpeg2000SelectionV1,
    map_rejection: fn(crate::Jpeg2000RejectionReason, Error) -> Error,
) -> Result<crate::Jpeg2000Selection> {
    let selection = selection
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("JPEG2000 selection is null".into()))?;
    abi(
        selection.abi_size,
        std::mem::size_of::<CJpeg2000SelectionV1>(),
        "jpeg2000_selection_v1",
    )?;
    if selection.flags != 0
        || selection.reserved.iter().any(|v| *v != 0)
        || selection.has_window > 1
    {
        return Err(Error::InvalidArgument(
            "JPEG2000 selection fields are invalid".into(),
        ));
    }
    let window = if selection.has_window == 0 {
        None
    } else {
        Some(
            crate::Window::new(
                usize::try_from(selection.window_x)
                    .map_err(|_| Error::Unsupported("JPEG2000 window x exceeds size_t".into()))?,
                usize::try_from(selection.window_y)
                    .map_err(|_| Error::Unsupported("JPEG2000 window y exceeds size_t".into()))?,
                usize::try_from(selection.window_width).map_err(|_| {
                    Error::Unsupported("JPEG2000 window width exceeds size_t".into())
                })?,
                usize::try_from(selection.window_height).map_err(|_| {
                    Error::Unsupported("JPEG2000 window height exceeds size_t".into())
                })?,
            )
            .map_err(|error| {
                map_rejection(crate::Jpeg2000RejectionReason::WindowOutOfBounds, error)
            })?,
        )
    };
    let selection =
        crate::Jpeg2000Selection::new(prepared.image(), selection.discard_levels, window).map_err(
            |error| {
                let reason = if selection.discard_levels >= prepared.image().resolution_levels() {
                    crate::Jpeg2000RejectionReason::ResolutionUnsupported
                } else {
                    crate::Jpeg2000RejectionReason::WindowOutOfBounds
                };
                map_rejection(reason, error)
            },
        )?;
    prepared.validate_selection(selection).map_err(|error| {
        map_rejection(crate::Jpeg2000RejectionReason::ResolutionUnsupported, error)
    })?;
    Ok(selection)
}

#[no_mangle]
#[allow(clippy::redundant_closure_call)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_prepared_enqueue_v1(
    prepared: *mut Jpeg2000Prepared,
    stream: usize,
    selection: *const CJpeg2000SelectionV1,
    destination: *const CRaster,
    output: *mut *mut Jpeg2000Execution<'static>,
    availability: *mut *mut CJpeg2000BatchAvailability,
    receipt: *mut CJpeg2000ExecutionReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, availability)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases(error, receipt)
        || ffi_error_aliases(error, selection)
        || ffi_error_aliases(error, destination)
        || ffi_error_aliases_opaque(error, prepared)
        || ffi_opaque_alias(prepared, availability)
        || ffi_opaque_alias(prepared, output)
        || ffi_opaque_alias(prepared, receipt)
        || ffi_opaque_alias(prepared, selection)
        || ffi_opaque_alias(prepared, destination)
        || ffi_control_alias(availability, output)
        || ffi_control_alias(availability, receipt)
        || ffi_control_alias(availability, selection)
        || ffi_control_alias(availability, destination)
        || ffi_control_alias(output, receipt)
        || ffi_control_alias(output, selection)
        || ffi_control_alias(output, destination)
        || ffi_control_alias(receipt, selection)
        || ffi_control_alias(receipt, destination)
        || ffi_control_alias(selection, destination)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_required_handle_pair(output, availability)?;
        initialize_versioned_output(receipt, "jpeg2000_execution_receipt_v1", |value| {
            value.flags == 0
                && value.reserved0 == 0
                && value.reserved1 == 0
                && value.reserved.iter().all(|item| *item == 0)
        })?;
        let result = (|| {
            #[cfg(not(feature = "nvjpeg2k"))]
            {
                let _ = (prepared, selection, destination, stream);
                Err(rejected(
                    crate::Jpeg2000RejectionReason::BackendUnavailable,
                    Error::Unsupported("library was built without the nvjpeg2k feature".into()),
                ))
            }
            #[cfg(feature = "nvjpeg2k")]
            {
                let prepared = prepared.as_mut().ok_or_else(|| {
                    Error::InvalidArgument("JPEG2000 prepared owner is null".into())
                })?;
                let selection = native_selection(prepared, selection, rejected)?;
                let destination = destination
                    .as_ref()
                    .ok_or_else(|| Error::InvalidArgument("JPEG2000 destination is null".into()))?;
                abi(
                    destination.abi_size,
                    std::mem::size_of::<CRaster>(),
                    "JPEG2000 destination",
                )?;
                let dtype = DataType::from_u32(destination.dtype).map_err(|error| {
                    rejected(crate::Jpeg2000RejectionReason::DestinationMismatch, error)
                })?;
                let destination_spec = crate::Jpeg2000DestinationSpec::new(
                    destination.width,
                    destination.height,
                    destination.bands,
                    dtype,
                    destination.row_stride_bytes,
                    destination.pixel_stride_bytes,
                    destination.band_stride_bytes,
                    destination.extent_bytes,
                )
                .map_err(|error| {
                    rejected(
                        if matches!(error, Error::Unsupported(_))
                            && dtype == prepared.image().dtype()
                            && destination.bands
                                == prepared
                                    .band_indexes()
                                    .map_or(prepared.image().components(), <[u32]>::len)
                        {
                            crate::Jpeg2000RejectionReason::LayoutUnsupported
                        } else {
                            crate::Jpeg2000RejectionReason::DestinationMismatch
                        },
                        error,
                    )
                })?;
                let mut destination = RasterViewMut::from_raw(
                    destination.data.cast::<u8>(),
                    destination.extent_bytes,
                    destination.width,
                    destination.height,
                    destination.bands,
                    destination.row_stride_bytes,
                    destination.pixel_stride_bytes,
                    destination.band_stride_bytes,
                    dtype,
                    Residency::CudaDevice,
                )
                .map_err(|error| {
                    rejected(crate::Jpeg2000RejectionReason::DestinationMismatch, error)
                })?;
                crate::Jpeg2000PreparedReadSpec::validate_destination(
                    prepared.image(),
                    selection,
                    destination_spec,
                    prepared.band_indexes(),
                )
                .map_err(|error| {
                    rejected(crate::Jpeg2000RejectionReason::DestinationMismatch, error)
                })?;
                match prepared.enqueue(selection, &mut destination, stream)? {
                    crate::Jpeg2000Submission::Busy(available) => {
                        *availability =
                            Box::into_raw(try_box(CJpeg2000BatchAvailability { available })?);
                    }
                    crate::Jpeg2000Submission::Submitted(execution) => {
                        write_execution_receipt(&mut *receipt, execution.receipt());
                        *output = Box::into_raw(try_box(std::mem::transmute::<
                            Jpeg2000Execution<'_>,
                            Jpeg2000Execution<'static>,
                        >(execution))?);
                    }
                }
                Ok(())
            }
        })();
        if let Err(ref failure) = result {
            (*receipt).first_rejection = rejection(failure);
        }
        result
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_execution_query_v1(
    execution: *mut Jpeg2000Execution<'static>,
    complete: *mut c_int,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 query output is null".into(),
            ));
        }
        *complete = 0;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = execution;
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            *complete = c_int::from(
                execution
                    .as_mut()
                    .ok_or_else(|| Error::InvalidArgument("JPEG2000 execution is null".into()))?
                    .query()?,
            );
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_execution_wait_v1(
    execution: *mut Jpeg2000Execution<'static>,
    error: *mut CError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = execution;
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            execution
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 execution is null".into()))?
                .wait()
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_execution_get_receipt_v1(
    execution: *const Jpeg2000Execution<'static>,
    receipt: *mut CJpeg2000ExecutionReceiptV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(receipt, "jpeg2000_execution_receipt_v1", |value| {
            value.flags == 0
                && value.reserved0 == 0
                && value.reserved1 == 0
                && value.reserved.iter().all(|item| *item == 0)
        })?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = execution;
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let execution = execution
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 execution is null".into()))?;
            write_execution_receipt(&mut *receipt, execution.receipt());
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_prepared_close_v1(
    prepared: *mut *mut Jpeg2000Prepared,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if prepared.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 prepared slot is null".into(),
            ));
        }
        if (*prepared).is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            (**prepared).close()?;
            release_boxed(*prepared);
            *prepared = ptr::null_mut();
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_execution_close_v1(
    execution: *mut *mut Jpeg2000Execution<'static>,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if execution.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 execution slot is null".into(),
            ));
        }
        if (*execution).is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            (**execution).close()?;
            release_boxed(*execution);
            *execution = ptr::null_mut();
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_prepared_release(prepared: *mut Jpeg2000Prepared) {
    release_boxed(prepared);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_execution_release(
    execution: *mut Jpeg2000Execution<'static>,
) {
    release_boxed(execution);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Jpeg2000RejectionReason as Reason;

    #[test]
    fn scalar_submission_rejects_overlapping_controls_before_clearing_outputs() {
        for overlap in [0, 8] {
            let mut storage = [0u64; 64];
            let selection = storage.as_mut_ptr().cast::<CJpeg2000SelectionV1>();
            let receipt = unsafe { storage.as_mut_ptr().cast::<u8>().add(overlap) }
                .cast::<CJpeg2000ExecutionReceiptV1>();
            let before = storage;
            let mut output = 1usize as *mut Jpeg2000Execution<'static>;
            let mut availability = 2usize as *mut CJpeg2000BatchAvailability;
            let mut error: CError = unsafe { std::mem::zeroed() };
            error.abi_size = std::mem::size_of::<CError>() as u32;
            let status = unsafe {
                cugeo_raster_jpeg2000_prepared_enqueue_v1(
                    ptr::null_mut(),
                    3,
                    selection,
                    ptr::null(),
                    &mut output,
                    &mut availability,
                    receipt,
                    &mut error,
                )
            };
            assert_eq!(status, Code::InvalidArgument as u32);
            assert_eq!(
                output as usize, 1,
                "aliased controls must reject before output writes"
            );
            assert_eq!(availability as usize, 2);
            assert_eq!(storage, before);
        }
    }

    #[cfg(feature = "nvjpeg2k")]
    std::thread_local! {
        static PREPARE_STATUS: std::cell::Cell<Option<i32>> = const { std::cell::Cell::new(None) };
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(super) fn prepare_device(
        source: &Jpeg2000Source,
        options: crate::Jpeg2000PrepareOptions,
        resources: Option<(crate::MemoryResource, crate::MemoryResource)>,
    ) -> Result<Jpeg2000Prepared> {
        if let Some(status) = PREPARE_STATUS.with(|value| value.take()) {
            source
                .shared_retained_snapshot(options.max_compressed_bytes())
                .map_err(snapshot_preparation_error)?;
            return Err(crate::nvjpeg2k_error::prepare_native_error(status, &[]));
        }
        source.prepare_device_with_snapshot_error(options, resources, snapshot_preparation_error)
    }

    // On-demand via tools/test-jpeg2000-direct.sh; requires the nvJPEG2000 SDK.
    // No merge gate runs this feature suite. The native status is injected after
    // real snapshot admission; no CUDA allocation is attempted.
    #[cfg(feature = "nvjpeg2k")]
    fn prepare_failure(
        source: &Jpeg2000Source,
        maximum: u64,
        native_status: i32,
        expected_code: u32,
        expected_reason: Reason,
    ) {
        let options = CJpeg2000PrepareOptionsV1 {
            abi_size: std::mem::size_of::<CJpeg2000PrepareOptionsV1>() as u32,
            flags: 0,
            backend_policy: 2,
            device_scratch_kind: 0,
            pinned_scratch_kind: 0,
            reserved0: 0,
            context: 3,
            stream: 4,
            max_compressed_bytes: maximum,
            device_scratch_capacity_bytes: 0,
            pinned_scratch_capacity_bytes: 0,
            reserved: [0; 4],
            pool: ptr::null(),
            band_indexes: ptr::null(),
            band_index_count: 0,
        };
        let mut receipt: CJpeg2000PrepareReceiptV1 = unsafe { std::mem::zeroed() };
        receipt.abi_size = std::mem::size_of_val(&receipt) as u32;
        receipt.first_rejection = u32::MAX;
        let mut error: CError = unsafe { std::mem::zeroed() };
        error.abi_size = std::mem::size_of_val(&error) as u32;
        error.code = u32::MAX;
        let mut output = std::ptr::dangling_mut();
        PREPARE_STATUS.with(|value| assert!(value.replace(Some(native_status)).is_none()));
        let code = unsafe {
            cugeo_raster_jpeg2000_prepare_device_v1(
                source,
                &options,
                ptr::null(),
                ptr::null(),
                &mut output,
                &mut receipt,
                &mut error,
            )
        };
        assert!(PREPARE_STATUS.with(|value| value.take()).is_none());
        assert_eq!(code, expected_code, "native status {native_status}");
        assert_eq!(error.code, expected_code);
        assert!(output.is_null());
        // docs/jpeg2000-prepared-lifecycle.md: preparation failures preserve
        // the first typed rejection and never transfer a prepared owner.
        assert_eq!(receipt.first_rejection, expected_reason as u32);
        assert_eq!(receipt.backend_policy, options.backend_policy);
        assert_eq!(receipt.context, options.context);
        assert_eq!(receipt.stream, options.stream);
        assert_eq!(receipt.fallback, 0);
        assert_eq!(receipt.retained_compressed_bytes, 0);
        assert_ne!(error.message[0], 0);
    }

    #[cfg(feature = "nvjpeg2k")]
    #[test]
    fn preparation_c_boundary_preserves_allocation_scratch_and_backend_classes() {
        let path = "tests/data/jpeg2000/raw_u8_c1.j2k";
        let source = Jpeg2000Source::open(path).unwrap();
        let length = std::fs::metadata(path).unwrap().len();
        assert!(length > 0);
        for maximum in [length, length + 1] {
            prepare_failure(&source, maximum, 1002, 8, Reason::BackendRejected);
            prepare_failure(&source, maximum, 2004, 2, Reason::ScratchBoundUnavailable);
            prepare_failure(&source, maximum, 2005, 8, Reason::BackendRejected);
            prepare_failure(&source, maximum, 1001, 6, Reason::BackendRejected);
            prepare_failure(&source, maximum, 2006, 1, Reason::BackendRejected);
            prepare_failure(&source, maximum, 10003, 5, Reason::BackendRejected);
            prepare_failure(&source, maximum, 11002, 8, Reason::BackendRejected);
            prepare_failure(&source, maximum, 11001, 6, Reason::BackendRejected);
            for status in [5, 6, 2003] {
                prepare_failure(&source, maximum, status, 2, Reason::BackendRejected);
            }
        }
    }

    #[cfg(feature = "nvjpeg2k")]
    #[test]
    fn preparation_c_boundary_keeps_real_compressed_length_admission_and_rust_kind() {
        let path = "tests/data/jpeg2000/raw_u8_c1.j2k";
        let source = Jpeg2000Source::open(path).unwrap();
        let length = std::fs::metadata(path).unwrap().len();
        assert!(length > 1);
        assert!(matches!(
            source.shared_retained_snapshot(length as usize - 1),
            Err(Error::Buffer(_))
        ));
        prepare_failure(&source, length - 1, 1002, 2, Reason::CompressedFileTooLarge);
        prepare_failure(&source, length, 1002, 8, Reason::BackendRejected);
        // A cached snapshot must still obey each caller's compressed bound.
        assert!(
            matches!(
                source.shared_retained_snapshot(length as usize - 1),
                Err(Error::Buffer(_))
            ),
            "cached snapshot must reject an undersized compressed bound before native-status injection"
        );
        prepare_failure(&source, length - 1, 1002, 2, Reason::CompressedFileTooLarge);
        prepare_failure(&source, length + 1, 1002, 8, Reason::BackendRejected);
    }

    #[cfg(feature = "nvjpeg2k")]
    #[test]
    fn preparation_c_boundary_invalid_options_precede_compressed_size_admission() {
        let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c1.j2k").unwrap();
        let mut options: CJpeg2000PrepareOptionsV1 = unsafe { std::mem::zeroed() };
        options.abi_size = std::mem::size_of_val(&options) as u32;
        options.backend_policy = 2;
        options.max_compressed_bytes = 1;
        options.stream = 4;
        let mut receipt: CJpeg2000PrepareReceiptV1 = unsafe { std::mem::zeroed() };
        receipt.abi_size = std::mem::size_of_val(&receipt) as u32;
        let mut error: CError = unsafe { std::mem::zeroed() };
        error.abi_size = std::mem::size_of_val(&error) as u32;
        let mut output = std::ptr::dangling_mut();
        let code = unsafe {
            cugeo_raster_jpeg2000_prepare_device_v1(
                &source,
                &options,
                ptr::null(),
                ptr::null(),
                &mut output,
                &mut receipt,
                &mut error,
            )
        };
        assert_eq!(code, 1);
        assert_eq!(error.code, 1);
        assert!(output.is_null());
        assert_eq!(receipt.first_rejection, Reason::BackendRejected as u32);
    }

    #[test]
    fn rejection_uses_only_the_structured_reason() {
        let typed = rejected(
            Reason::WindowOutOfBounds,
            Error::Io("message deliberately mentions scratch and backend".into()),
        );
        assert_eq!(rejection(&typed), Reason::WindowOutOfBounds as u32);
        assert_eq!(
            rejection(&Error::Io("discard window scratch".into())),
            Reason::BackendRejected as u32
        );
    }
}
