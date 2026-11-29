// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::*;
use super::jpeg2000_batch::CJpeg2000BatchAvailability;

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_auto_discard_level(
    source_width: f64,
    source_height: f64,
    output_width: usize,
    output_height: usize,
    resolution_levels: u32,
    selected: *mut u32,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, selected) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if selected.is_null() {
            return Err(Error::InvalidArgument("resolution output is null".into()));
        }
        *selected = 0;
        *selected = crate::jpeg2000_prepared::auto_discard_level(
            [source_width, source_height],
            [output_width, output_height],
            resolution_levels,
        )?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_window_prepare_device(
    source: *const Jpeg2000Source,
    options: *const CJpeg2000WindowOptions,
    destination_window: *const CWindow,
    output: *mut *mut Jpeg2000AffinePrepared,
    receipt: *mut CJpeg2000AffinePrepareReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, source)
        || ffi_error_aliases(error, options)
        || ffi_error_aliases(error, destination_window)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases(error, receipt)
        || ffi_opaque_alias(source, options)
        || ffi_opaque_alias(source, destination_window)
        || ffi_opaque_alias(source, output)
        || ffi_opaque_alias(source, receipt)
        || ffi_control_alias(options, destination_window)
        || ffi_control_alias(destination_window, output)
        || ffi_control_alias(destination_window, receipt)
        || ffi_control_alias(options, output)
        || ffi_control_alias(options, receipt)
        || ffi_control_alias(output, receipt)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument("prepared output is null".into()));
        }
        *output = ptr::null_mut();
        initialize_prepare_receipt(receipt)?;
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 window options are null".into()))?;
        abi(
            options.abi_size,
            std::mem::size_of::<CJpeg2000WindowOptions>(),
            "jpeg2000_window_options",
        )?;
        if options.flags != 0 || options.reserved != 0 || options.has_source_nodata > 1 {
            return Err(Error::InvalidArgument(
                "JPEG2000 window reserved/boolean fields are invalid".into(),
            ));
        }
        reject_nested_band_map(&options.decoder)?;
        let indexes = super::jpeg2000::band_map(options.band_indexes, options.band_index_count)?;
        let destination_window = destination_window
            .as_ref()
            .map(|window| {
                let window = c_window_value(window, "JPEG2000 destination window")?;
                crate::PixelWindow::new(window.x(), window.y(), window.width(), window.height())
            })
            .transpose()?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = (source, destination_window, indexes);
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let source = source
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 source is null".into()))?;
            let geometry = crate::ffi::io::read_geometry_request(&options.geometry)?;
            let prepared = source.prepare_window_device(
                decoder_options(&options.decoder)?,
                geometry,
                Interpolation::from_u32(options.interpolation)?,
                options.discard_levels,
                (options.has_source_nodata != 0).then_some(options.source_nodata),
                destination_window,
                indexes,
            )?;
            write_prepare_receipt(&mut *receipt, &prepared);
            *output = Box::into_raw(try_box(prepared)?);
            Ok(())
        }
    })
}

#[cfg(feature = "nvjpeg2k")]
fn decoder_options(value: &CJpeg2000PrepareOptionsV1) -> Result<crate::Jpeg2000PrepareOptions> {
    abi(
        value.abi_size,
        std::mem::size_of::<CJpeg2000PrepareOptionsV1>(),
        "jpeg2000 affine decoder options",
    )?;
    if value.flags != 0 || value.reserved0 != 0 || value.reserved.iter().any(|item| *item != 0) {
        return Err(Error::InvalidArgument(
            "JPEG2000 affine decoder options reserved fields must be zero".into(),
        ));
    }
    let options = crate::Jpeg2000PrepareOptions::new(
        value.context,
        value.stream,
        super::jpeg2000::backend_policy(value.backend_policy)?,
        usize::try_from(value.max_compressed_bytes).map_err(|_| {
            Error::Unsupported("JPEG2000 maximum compressed bytes exceeds size_t".into())
        })?,
        super::jpeg2000::scratch_limit(
            value.device_scratch_kind,
            value.device_scratch_capacity_bytes,
        )?,
        super::jpeg2000::scratch_limit(
            value.pinned_scratch_kind,
            value.pinned_scratch_capacity_bytes,
        )?,
    )?;
    Ok(if value.pool.is_null() {
        options
    } else {
        options.with_pool(unsafe { super::jpeg2000_pool::pool_ref(value.pool)? }.clone())
    })
}

fn reject_nested_band_map(decoder: &CJpeg2000PrepareOptionsV1) -> Result<()> {
    crate::jpeg2000_prepared::require_unselected_sampling_decoder(
        !decoder.band_indexes.is_null() || decoder.band_index_count != 0,
    )
}

#[cfg(feature = "nvjpeg2k")]
fn warp_options(
    source: &Jpeg2000Source,
    value: &CWarpOptions,
) -> Result<(usize, usize, [f64; 6], WarpOptions)> {
    abi(
        value.abi_size,
        std::mem::size_of::<CWarpOptions>(),
        "jpeg2000 affine warp options",
    )?;
    if value.reserved != 0 || value.has_source_nodata > 1 {
        return Err(Error::InvalidArgument(
            "JPEG2000 affine warp options reserved/boolean fields are invalid".into(),
        ));
    }
    let info = source.info();
    if value.source_width != info.width
        || value.source_height != info.height
        || value.bands != info.components
        || DataType::from_u32(value.dtype)? != info.dtype
    {
        return Err(Error::InvalidArgument(
            "JPEG2000 affine warp source schema does not match the source".into(),
        ));
    }
    Ok((
        value.destination_width,
        value.destination_height,
        value.destination_to_source,
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::from_u32(value.nodata_policy)?,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::from_u32(
                value.invalid_output_policy,
            )?,
            interpolation: Interpolation::from_u32(value.interpolation)?,
            source_nodata: (value.has_source_nodata != 0).then_some(value.source_nodata),
            output_fill: value.output_fill,
        },
    ))
}

#[cfg(feature = "nvjpeg2k")]
fn zero_decoder_prepare_receipt() -> CJpeg2000PrepareReceiptV1 {
    let mut value: CJpeg2000PrepareReceiptV1 = unsafe { std::mem::zeroed() };
    value.abi_size = std::mem::size_of::<CJpeg2000PrepareReceiptV1>() as u32;
    value
}

#[cfg(feature = "nvjpeg2k")]
fn zero_decoder_execution_receipt() -> CJpeg2000ExecutionReceiptV1 {
    let mut value: CJpeg2000ExecutionReceiptV1 = unsafe { std::mem::zeroed() };
    value.abi_size = std::mem::size_of::<CJpeg2000ExecutionReceiptV1>() as u32;
    value
}

#[cfg(feature = "nvjpeg2k")]
fn destination_window_value(window: crate::PixelWindow) -> CWindow {
    CWindow {
        abi_size: std::mem::size_of::<CWindow>() as u32,
        reserved: 0,
        x: window.x,
        y: window.y,
        width: window.width,
        height: window.height,
    }
}

#[cfg(feature = "nvjpeg2k")]
fn write_prepare_receipt(
    output: &mut CJpeg2000AffinePrepareReceiptV1,
    prepared: &Jpeg2000AffinePrepared,
) {
    let receipt = prepared.receipt();
    let mut decoder = zero_decoder_prepare_receipt();
    super::jpeg2000::write_prepare_receipt(&mut decoder, receipt.decoder);
    output.decode_required = u32::from(receipt.decode_required);
    output.destination_window = destination_window_value(receipt.destination_window);
    output.discard_levels = prepared.plan().discard_levels();
    output.allocator_calls_may_block_host = u32::from(receipt.allocator_calls_may_block_host);
    output.allocator_calls_may_synchronize_device =
        u32::from(receipt.allocator_calls_may_synchronize_device);
    output.decoder = decoder;
    output.sampling = crate::ffi::io::read_sampling_grid(
        prepared.plan().geometry(),
        prepared.plan().sampling_destination_to_source(),
        prepared.plan().source_shape(),
        prepared.plan().executed_interpolation(),
    );
    let describe = |scratch: crate::DecodeSamplingScratch| CRaster {
        abi_size: std::mem::size_of::<CRaster>() as u32,
        dtype: scratch.dtype as u32,
        data: ptr::null_mut(),
        extent_bytes: scratch.required_bytes,
        width: scratch.width,
        height: scratch.height,
        bands: scratch.bands,
        row_stride_bytes: scratch.row_stride_bytes,
        pixel_stride_bytes: scratch.pixel_stride_bytes,
        band_stride_bytes: scratch.band_stride_bytes,
    };
    output.scratch = describe(receipt.scratch);
    if let Some(scratch) = receipt.sampled_scratch {
        output.sampled_scratch = describe(scratch);
    }
}

#[cfg(feature = "nvjpeg2k")]
fn write_execution_receipt(
    output: &mut CJpeg2000AffineExecutionReceiptV1,
    receipt: crate::Jpeg2000AffineExecutionReceipt,
) {
    let mut decoder = zero_decoder_execution_receipt();
    if let Some(child) = receipt.decoder {
        super::jpeg2000::write_execution_receipt(&mut decoder, child);
    }
    output.completion = receipt.completion as u32;
    output.destination_window = destination_window_value(receipt.destination_window);
    output.fallback = u32::from(receipt.fallback);
    output.decode_required = u32::from(receipt.decoder.is_some());
    output.discard_levels = receipt.discard_levels;
    output.allocator_calls_may_block_host = u32::from(receipt.allocator_calls_may_block_host);
    output.allocator_calls_may_synchronize_device =
        u32::from(receipt.allocator_calls_may_synchronize_device);
    output.decoder = decoder;
    output.compute = compute_receipt_value(&receipt.compute);
    output.sampling = crate::ffi::io::read_sampling_grid(
        receipt.geometry,
        receipt.sampling_destination_to_source,
        receipt.source_shape,
        receipt.executed_interpolation,
    );
    output.decode_scratch_capacity_bytes = receipt.decode_scratch_capacity_bytes as u64;
    output.sampled_scratch_capacity_bytes = receipt.sampled_scratch_capacity_bytes as u64;
    output.band_map_upload_bytes = receipt.band_map_upload_bytes as u64;
    output.gather_bytes = receipt.gather_bytes as u64;
    output.destination_capacity_bytes = receipt.destination_capacity_bytes as u64;
    output.status_capacity_bytes = receipt.status_capacity_bytes as u64;
    output.destination_validity_capacity_bytes = receipt.destination_validity_capacity_bytes as u64;
    output.decoded_pixel_host_round_trip_bytes = receipt.decoded_pixel_host_round_trip_bytes;
    output.public_wait_count = receipt.public_wait_count;
}

unsafe fn initialize_prepare_receipt(output: *mut CJpeg2000AffinePrepareReceiptV1) -> Result<()> {
    initialize_versioned_output(output, "jpeg2000_affine_prepare_receipt_v1", |value| {
        value.flags == 0
            && value.allocator_calls_may_synchronize_device <= 1
            && value.reserved.iter().all(|item| *item == 0)
    })
}

unsafe fn initialize_execution_receipt(
    output: *mut CJpeg2000AffineExecutionReceiptV1,
) -> Result<()> {
    initialize_versioned_output(output, "jpeg2000_affine_execution_receipt_v1", |value| {
        value.flags == 0
            && value.allocator_calls_may_synchronize_device <= 1
            && value.reserved.iter().all(|item| *item == 0)
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_prepare_device_v1(
    source: *const Jpeg2000Source,
    options: *const CJpeg2000AffineOptionsV1,
    output: *mut *mut Jpeg2000AffinePrepared,
    receipt: *mut CJpeg2000AffinePrepareReceiptV1,
    error: *mut CError,
) -> u32 {
    let error_aliases = ffi_error_aliases(error, source)
        || ffi_error_aliases(error, options)
        || ffi_error_aliases(error, output.cast_const())
        || ffi_error_aliases(error, receipt.cast_const());
    let control_aliases = ffi_control_alias(source, options)
        || ffi_control_alias(source, output.cast_const())
        || ffi_control_alias(source, receipt.cast_const())
        || ffi_control_alias(options, output.cast_const())
        || ffi_control_alias(options, receipt.cast_const())
        || ffi_control_alias(output.cast_const(), receipt.cast_const());
    if error_aliases || control_aliases {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 affine prepared output is null".into(),
            ));
        }
        *output = ptr::null_mut();
        initialize_prepare_receipt(receipt)?;
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 affine options are null".into()))?;
        abi(
            options.abi_size,
            std::mem::size_of::<CJpeg2000AffineOptionsV1>(),
            "jpeg2000_affine_options_v1",
        )?;
        if options.flags != 0
            || options.reserved0 != 0
            || options.reserved.iter().any(|item| *item != 0)
        {
            return Err(Error::InvalidArgument(
                "JPEG2000 affine options reserved fields must be zero".into(),
            ));
        }
        reject_nested_band_map(&options.decoder)?;
        let indexes = super::jpeg2000::band_map(options.band_indexes, options.band_index_count)?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = (source, indexes);
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let source = source
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 source is null".into()))?;
            let decode = decoder_options(&options.decoder)?;
            let (width, height, transform, warp) = warp_options(source, &options.warp)?;
            let prepared = source.prepare_affine_device(
                decode,
                width,
                height,
                transform,
                warp,
                options.discard_levels,
                indexes,
            )?;
            write_prepare_receipt(&mut *receipt, &prepared);
            *output = Box::into_raw(try_box(prepared)?);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_prepared_receipt_v1(
    prepared: *const Jpeg2000AffinePrepared,
    receipt: *mut CJpeg2000AffinePrepareReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, receipt.cast_const())
        || ffi_opaque_alias(prepared, receipt.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_prepare_receipt(receipt)?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = prepared;
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let prepared = prepared.as_ref().ok_or_else(|| {
                Error::InvalidArgument("JPEG2000 affine prepared owner is null".into())
            })?;
            write_prepare_receipt(&mut *receipt, prepared);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_prepared_enqueue_v1(
    prepared: *mut Jpeg2000AffinePrepared,
    stream: usize,
    io: *const CDecodeSamplingIo,
    output: *mut *mut Jpeg2000AffineExecution<'static>,
    availability: *mut *mut CJpeg2000BatchAvailability,
    receipt: *mut CJpeg2000AffineExecutionReceiptV1,
    error: *mut CError,
) -> u32 {
    let error_aliases = ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, io)
        || ffi_error_aliases(error, output.cast_const())
        || ffi_error_aliases(error, receipt.cast_const());
    let control_aliases = ffi_opaque_alias(prepared, io)
        || ffi_opaque_alias(prepared, output.cast_const())
        || ffi_opaque_alias(prepared, receipt.cast_const())
        || ffi_control_alias(io, output.cast_const())
        || ffi_control_alias(io, receipt.cast_const())
        || ffi_control_alias(output.cast_const(), receipt.cast_const());
    if error_aliases
        || control_aliases
        || ffi_error_aliases(error, availability)
        || ffi_opaque_alias(prepared, availability)
        || ffi_control_alias(availability, io)
        || ffi_control_alias(availability, output)
        || ffi_control_alias(availability, receipt)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_required_handle_pair(output, availability)?;
        initialize_execution_receipt(receipt)?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = (prepared, io, stream);
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let prepared = prepared.as_mut().ok_or_else(|| {
                Error::InvalidArgument("JPEG2000 affine prepared owner is null".into())
            })?;
            let io = io
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 affine IO is null".into()))?;
            let scratch = prepared.plan().scratch();
            let shape = prepared.plan().destination_shape();
            let io = sampling_io(
                io,
                scratch,
                [shape.0, shape.1, prepared.output_bands()],
                prepared.plan().image().dtype(),
            )?;
            let execution = prepared.enqueue(io, stream)?;
            match execution {
                crate::Jpeg2000AffineSubmission::Submitted(execution) => {
                    write_execution_receipt(&mut *receipt, execution.receipt());
                    *output = Box::into_raw(try_box(execution)?);
                }
                crate::Jpeg2000AffineSubmission::Busy(available) => {
                    *availability =
                        Box::into_raw(try_box(CJpeg2000BatchAvailability { available })?);
                }
            }
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_execution_query_v1(
    execution: *mut Jpeg2000AffineExecution<'static>,
    complete: *mut i32,
    receipt: *mut CJpeg2000AffineExecutionReceiptV1,
    error: *mut CError,
) -> u32 {
    let error_aliases = ffi_error_aliases_opaque(error, execution)
        || ffi_error_aliases(error, complete.cast_const())
        || ffi_error_aliases(error, receipt.cast_const());
    let control_aliases = ffi_opaque_alias(execution, complete.cast_const())
        || ffi_opaque_alias(execution, receipt.cast_const())
        || ffi_control_alias(complete.cast_const(), receipt.cast_const());
    if error_aliases || control_aliases {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 affine completion output is null".into(),
            ));
        }
        *complete = 0;
        initialize_execution_receipt(receipt)?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = execution;
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let execution = execution.as_mut().ok_or_else(|| {
                Error::InvalidArgument("JPEG2000 affine execution is null".into())
            })?;
            *complete = i32::from(execution.query()?);
            write_execution_receipt(&mut *receipt, execution.receipt());
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_execution_wait_v1(
    execution: *mut Jpeg2000AffineExecution<'static>,
    receipt: *mut CJpeg2000AffineExecutionReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, execution)
        || ffi_error_aliases(error, receipt.cast_const())
        || ffi_opaque_alias(execution, receipt.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_execution_receipt(receipt)?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = execution;
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let execution = execution.as_mut().ok_or_else(|| {
                Error::InvalidArgument("JPEG2000 affine execution is null".into())
            })?;
            execution.wait()?;
            write_execution_receipt(&mut *receipt, execution.receipt());
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_execution_get_receipt_v1(
    execution: *const Jpeg2000AffineExecution<'static>,
    receipt: *mut CJpeg2000AffineExecutionReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, execution)
        || ffi_error_aliases(error, receipt.cast_const())
        || ffi_opaque_alias(execution, receipt.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_execution_receipt(receipt)?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = execution;
            return Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let execution = execution.as_ref().ok_or_else(|| {
                Error::InvalidArgument("JPEG2000 affine execution is null".into())
            })?;
            write_execution_receipt(&mut *receipt, execution.receipt());
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_prepared_close_v1(
    prepared: *mut *mut Jpeg2000AffinePrepared,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, prepared.cast_const()) {
        return Code::InvalidArgument as u32;
    }
    let object = if prepared.is_null() {
        ptr::null()
    } else {
        (*prepared).cast_const()
    };
    if ffi_error_aliases_opaque(error, object)
        || ffi_opaque_alias(object, prepared.cast_const())
        || ffi_opaque_alias(prepared.cast_const(), object)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if prepared.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 affine prepared slot is null".into(),
            ));
        }
        if (*prepared).is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        return Err(Error::Unsupported(
            "library was built without the nvjpeg2k feature".into(),
        ));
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
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_execution_close_v1(
    execution: *mut *mut Jpeg2000AffineExecution<'static>,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, execution.cast_const()) {
        return Code::InvalidArgument as u32;
    }
    let object = if execution.is_null() {
        ptr::null()
    } else {
        (*execution).cast_const()
    };
    if ffi_error_aliases_opaque(error, object)
        || ffi_opaque_alias(object, execution.cast_const())
        || ffi_opaque_alias(execution.cast_const(), object)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if execution.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 affine execution slot is null".into(),
            ));
        }
        if (*execution).is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        return Err(Error::Unsupported(
            "library was built without the nvjpeg2k feature".into(),
        ));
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
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_prepared_release(
    prepared: *mut Jpeg2000AffinePrepared,
) {
    release_boxed(prepared);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_affine_execution_release(
    execution: *mut Jpeg2000AffineExecution<'static>,
) {
    release_boxed(execution);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh_error() -> CError {
        CError {
            abi_size: std::mem::size_of::<CError>() as u32,
            code: 0,
            message: [0; ERROR_CAPACITY],
        }
    }

    #[test]
    fn window_prepare_rejects_invalid_controls_before_backend_work() {
        unsafe {
            for (abi_size, flags, reserved, has_source_nodata) in [
                (0, 0, 0, 0),
                (
                    std::mem::size_of::<CJpeg2000WindowOptions>() as u32,
                    1,
                    0,
                    0,
                ),
                (
                    std::mem::size_of::<CJpeg2000WindowOptions>() as u32,
                    0,
                    1,
                    0,
                ),
                (
                    std::mem::size_of::<CJpeg2000WindowOptions>() as u32,
                    0,
                    0,
                    2,
                ),
            ] {
                let mut options: CJpeg2000WindowOptions = std::mem::zeroed();
                options.abi_size = abi_size;
                options.flags = flags;
                options.reserved = reserved;
                options.has_source_nodata = has_source_nodata;
                let mut receipt: CJpeg2000AffinePrepareReceiptV1 = std::mem::zeroed();
                receipt.abi_size = std::mem::size_of::<CJpeg2000AffinePrepareReceiptV1>() as u32;
                let mut prepared = 1usize as *mut Jpeg2000AffinePrepared;
                assert_eq!(
                    cugeo_raster_jpeg2000_window_prepare_device(
                        ptr::null(),
                        &options,
                        ptr::null(),
                        &mut prepared,
                        &mut receipt,
                        &mut fresh_error()
                    ),
                    Code::InvalidArgument as u32
                );
                assert!(prepared.is_null());
                assert_eq!(receipt.decode_required, 0);
                let pointer = &mut receipt as *mut CJpeg2000AffinePrepareReceiptV1;
                assert_eq!(
                    cugeo_raster_jpeg2000_window_prepare_device(
                        ptr::null(),
                        &options,
                        ptr::null(),
                        pointer.cast(),
                        pointer,
                        &mut fresh_error()
                    ),
                    Code::InvalidArgument as u32
                );
                assert_eq!(
                    receipt.abi_size,
                    std::mem::size_of::<CJpeg2000AffinePrepareReceiptV1>() as u32
                );
            }
        }
    }

    #[test]
    fn versioned_outputs_and_handle_slots_fail_closed_without_a_backend() {
        unsafe {
            let mut error = fresh_error();
            let mut receipt: CJpeg2000AffinePrepareReceiptV1 = std::mem::zeroed();
            let mut prepared = 1usize as *mut Jpeg2000AffinePrepared;
            let status = cugeo_raster_jpeg2000_affine_prepare_device_v1(
                ptr::null(),
                ptr::null(),
                &mut prepared,
                &mut receipt,
                &mut error,
            );
            assert_eq!(status, Code::InvalidArgument as u32);
            assert!(prepared.is_null());

            receipt.abi_size = std::mem::size_of::<CJpeg2000AffinePrepareReceiptV1>() as u32;
            error = fresh_error();
            let status = cugeo_raster_jpeg2000_affine_prepare_device_v1(
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                &mut receipt,
                &mut error,
            );
            assert_eq!(status, Code::InvalidArgument as u32);

            let mut execution_receipt: CJpeg2000AffineExecutionReceiptV1 = std::mem::zeroed();
            let mut complete = -1;
            error = fresh_error();
            let status = cugeo_raster_jpeg2000_affine_execution_query_v1(
                ptr::null_mut(),
                &mut complete,
                &mut execution_receipt,
                &mut error,
            );
            assert_eq!(status, Code::InvalidArgument as u32);
            assert_eq!(complete, 0);

            let mut null_prepared = ptr::null_mut();
            error = fresh_error();
            assert_eq!(
                cugeo_raster_jpeg2000_affine_prepared_close_v1(&mut null_prepared, &mut error),
                Code::Success as u32
            );
            cugeo_raster_jpeg2000_affine_prepared_release(ptr::null_mut());
            cugeo_raster_jpeg2000_affine_execution_release(ptr::null_mut());
        }
    }

    #[test]
    fn nested_decoder_selection_is_rejected_before_affine_preparation() {
        unsafe {
            let mut options: CJpeg2000AffineOptionsV1 = std::mem::zeroed();
            options.abi_size = std::mem::size_of_val(&options) as u32;
            options.decoder.abi_size = std::mem::size_of_val(&options.decoder) as u32;
            assert!(reject_nested_band_map(&options.decoder).is_ok());
            let identity = [1, 2, 3];
            for (indexes, count) in [
                (identity.as_ptr(), 0),
                (ptr::null(), identity.len()),
                (identity.as_ptr(), identity.len()),
            ] {
                options.decoder.band_indexes = indexes;
                options.decoder.band_index_count = count;
                let mut prepared = ptr::dangling_mut();
                let mut receipt: CJpeg2000AffinePrepareReceiptV1 = std::mem::zeroed();
                receipt.abi_size = std::mem::size_of_val(&receipt) as u32;
                let mut error = fresh_error();
                let status = cugeo_raster_jpeg2000_affine_prepare_device_v1(
                    ptr::null(),
                    &options,
                    &mut prepared,
                    &mut receipt,
                    &mut error,
                );
                assert_eq!(status, Code::InvalidArgument as u32);
                assert!(reject_nested_band_map(&options.decoder).is_err());
                assert!(prepared.is_null());
            }
        }
    }

    #[test]
    fn every_control_alias_rejects_before_output_or_handle_mutation() {
        unsafe {
            let mut error = fresh_error();
            let mut options: CJpeg2000AffineOptionsV1 = std::mem::zeroed();
            options.abi_size = std::mem::size_of::<CJpeg2000AffineOptionsV1>() as u32;
            let original_options_abi_size = options.abi_size;
            let mut prepared = ptr::null_mut();
            let mut prepare_receipt: CJpeg2000AffinePrepareReceiptV1 = std::mem::zeroed();
            prepare_receipt.abi_size =
                std::mem::size_of::<CJpeg2000AffinePrepareReceiptV1>() as u32;
            assert_eq!(
                cugeo_raster_jpeg2000_affine_prepare_device_v1(
                    ptr::null(),
                    &options,
                    &mut prepared,
                    &mut prepare_receipt,
                    (&mut options as *mut CJpeg2000AffineOptionsV1).cast(),
                ),
                Code::InvalidArgument as u32
            );
            assert_eq!(options.abi_size, original_options_abi_size);

            let aliased_prepare: *mut CJpeg2000AffinePrepareReceiptV1 = &mut prepare_receipt;
            assert_eq!(
                cugeo_raster_jpeg2000_affine_prepare_device_v1(
                    ptr::null(),
                    ptr::null(),
                    aliased_prepare.cast(),
                    aliased_prepare,
                    &mut error,
                ),
                Code::InvalidArgument as u32
            );
            assert_eq!(
                cugeo_raster_jpeg2000_affine_prepared_receipt_v1(
                    aliased_prepare.cast(),
                    aliased_prepare,
                    &mut error,
                ),
                Code::InvalidArgument as u32
            );

            let mut execution_receipt: CJpeg2000AffineExecutionReceiptV1 = std::mem::zeroed();
            execution_receipt.abi_size =
                std::mem::size_of::<CJpeg2000AffineExecutionReceiptV1>() as u32;
            let aliased_execution: *mut CJpeg2000AffineExecutionReceiptV1 = &mut execution_receipt;
            let mut execution = ptr::null_mut();
            assert_eq!(
                cugeo_raster_jpeg2000_affine_prepared_enqueue_v1(
                    aliased_execution.cast(),
                    0x2000,
                    ptr::null(),
                    &mut execution,
                    &mut ptr::null_mut(),
                    aliased_execution,
                    &mut error
                ),
                Code::InvalidArgument as u32
            );
            let mut complete = -1;
            assert_eq!(
                cugeo_raster_jpeg2000_affine_execution_query_v1(
                    aliased_execution.cast(),
                    &mut complete,
                    aliased_execution,
                    &mut error,
                ),
                Code::InvalidArgument as u32
            );
            assert_eq!(complete, -1);
            assert_eq!(
                cugeo_raster_jpeg2000_affine_execution_wait_v1(
                    aliased_execution.cast(),
                    aliased_execution,
                    &mut error,
                ),
                Code::InvalidArgument as u32
            );
            assert_eq!(
                cugeo_raster_jpeg2000_affine_execution_get_receipt_v1(
                    aliased_execution.cast(),
                    aliased_execution,
                    &mut error,
                ),
                Code::InvalidArgument as u32
            );

            let mut prepared_slot: *mut Jpeg2000AffinePrepared = ptr::null_mut();
            let prepared_slot_pointer = &mut prepared_slot as *mut *mut Jpeg2000AffinePrepared;
            assert_eq!(
                cugeo_raster_jpeg2000_affine_prepared_close_v1(
                    (&mut error as *mut CError).cast(),
                    &mut error,
                ),
                Code::InvalidArgument as u32
            );
            prepared_slot = prepared_slot_pointer.cast();
            assert_eq!(
                cugeo_raster_jpeg2000_affine_prepared_close_v1(prepared_slot_pointer, &mut error,),
                Code::InvalidArgument as u32
            );
            assert_eq!(prepared_slot, prepared_slot_pointer.cast());

            let mut execution_slot: *mut Jpeg2000AffineExecution<'static> = ptr::null_mut();
            let execution_slot_pointer =
                &mut execution_slot as *mut *mut Jpeg2000AffineExecution<'static>;
            assert_eq!(
                cugeo_raster_jpeg2000_affine_execution_close_v1(
                    (&mut error as *mut CError).cast(),
                    &mut error,
                ),
                Code::InvalidArgument as u32
            );
            execution_slot = execution_slot_pointer.cast();
            assert_eq!(
                cugeo_raster_jpeg2000_affine_execution_close_v1(execution_slot_pointer, &mut error,),
                Code::InvalidArgument as u32
            );
            assert_eq!(execution_slot, execution_slot_pointer.cast());
        }
    }
}
