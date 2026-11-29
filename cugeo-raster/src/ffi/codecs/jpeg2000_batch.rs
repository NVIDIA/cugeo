// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::*;
#[cfg(feature = "nvjpeg2k")]
use crate::Window;

pub struct CJpeg2000PendingBatch {
    #[cfg(feature = "nvjpeg2k")]
    pub(super) pending: crate::jpeg2000_batch::PendingBatch,
}

pub struct CJpeg2000BatchAvailability {
    #[cfg(feature = "nvjpeg2k")]
    pub(super) available: crate::jpeg2000_batch::BatchAvailability,
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_batch_availability_wait_v1(
    available: *const CJpeg2000BatchAvailability,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, available) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let available = available
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 availability is null".into()))?;
        #[cfg(feature = "nvjpeg2k")]
        {
            available.available.wait()
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = available;
            Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_batch_availability_close_v1(
    available: *mut *mut CJpeg2000BatchAvailability,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot_validated(
        available,
        error,
        "JPEG2000 availability slot is null",
        release_boxed,
        |value| {
            #[cfg(feature = "nvjpeg2k")]
            {
                value.available.require_process()
            }
            #[cfg(not(feature = "nvjpeg2k"))]
            {
                let _ = value;
                Ok(())
            }
        },
    )
}

#[cfg(feature = "nvjpeg2k")]
unsafe fn batch_resources(
    device: *const CMemoryResource,
    pinned: *const CMemoryResource,
) -> Result<Option<(crate::MemoryResource, crate::MemoryResource)>> {
    match (device.is_null(), pinned.is_null()) {
        (true, true) => Ok(None),
        (false, false) => Ok(Some((
            super::super::memory::clone_memory_resource(device)?,
            super::super::memory::clone_memory_resource(pinned)?,
        ))),
        _ => Err(Error::InvalidArgument(
            "JPEG2000 batch requires both device and pinned resources".into(),
        )),
    }
}

pub(super) unsafe fn validate_batch_band_map(
    options: *const CJpeg2000BatchOptionsV1,
) -> Result<bool> {
    ffi_byte_span(options, 1, "JPEG2000 batch options")?;
    abi(
        options.cast::<u32>().read(),
        std::mem::size_of::<CJpeg2000BatchOptionsV1>(),
        "jpeg2000_batch_options_v1",
    )?;
    let options = &*options;
    validate_flags(options.flags, 0, "jpeg2000_batch_options_v1")?;
    if options.reserved0 != 0 {
        return Err(Error::InvalidArgument(
            "jpeg2000_batch_options_v1.reserved0 must be zero".into(),
        ));
    }
    validate_zero_reserved(&options.reserved, "jpeg2000_batch_options_v1")?;
    match ffi_byte_span(
        options.band_indexes,
        options.band_index_count,
        "JPEG2000 batch band map",
    )? {
        Some(_) => Ok(true),
        None if options.band_indexes.is_null() => Ok(false),
        None => Err(Error::InvalidArgument(
            "JPEG2000 batch band indexes are empty".into(),
        )),
    }
}

#[cfg(feature = "nvjpeg2k")]
pub(super) unsafe fn batch_inputs<'a>(
    source: *const Jpeg2000Source,
    windows: *const CWindow,
    window_count: usize,
    output: *const CJpeg2000BatchOutputV1,
    options: *const CJpeg2000BatchOptionsV1,
) -> Result<(
    &'a Jpeg2000Source,
    Vec<Window>,
    crate::jpeg2000_batch::Jpeg2000BatchOutputSpec,
    crate::jpeg2000_batch::Jpeg2000BatchOptions,
    Option<&'a [u32]>,
)> {
    let source = source
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("JPEG2000 source is null".into()))?;
    let (windows, output, options, indexes) =
        batch_descriptors(windows, window_count, output, options)?;
    Ok((source, windows, output, options, indexes))
}

#[cfg(feature = "nvjpeg2k")]
pub(in crate::ffi) unsafe fn batch_descriptors<'a>(
    windows: *const CWindow,
    window_count: usize,
    output: *const CJpeg2000BatchOutputV1,
    options: *const CJpeg2000BatchOptionsV1,
) -> Result<(
    Vec<Window>,
    crate::jpeg2000_batch::Jpeg2000BatchOutputSpec,
    crate::jpeg2000_batch::Jpeg2000BatchOptions,
    Option<&'a [u32]>,
)> {
    ffi_byte_span(windows, window_count, "JPEG2000 batch windows")?;
    if window_count == 0 {
        return Err(Error::InvalidArgument(
            "JPEG2000 batch requires at least one window".into(),
        ));
    }
    let output = output
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("JPEG2000 batch output descriptor is null".into()))?;
    validate_v1_header(
        output.abi_size,
        std::mem::size_of::<CJpeg2000BatchOutputV1>(),
        output.flags,
        "jpeg2000_batch_output_v1",
    )?;
    validate_zero_reserved(&output.reserved, "jpeg2000_batch_output_v1")?;
    let has_map = validate_batch_band_map(options)?;
    let options = &*options;
    let indexes =
        has_map.then(|| slice::from_raw_parts(options.band_indexes, options.band_index_count));
    let raw_windows = slice::from_raw_parts(windows, window_count);
    let mut normalized = Vec::with_capacity(window_count);
    for value in raw_windows {
        abi(value.abi_size, std::mem::size_of::<CWindow>(), "window")?;
        if value.reserved != 0 {
            return Err(Error::InvalidArgument(
                "window reserved field must be zero".into(),
            ));
        }
        normalized.push(Window::new(value.x, value.y, value.width, value.height)?);
    }
    let layout = match output.layout {
        1 => crate::jpeg2000_batch::Jpeg2000BatchLayout::Bip,
        2 => crate::jpeg2000_batch::Jpeg2000BatchLayout::Bsq,
        _ => {
            return Err(Error::Unsupported(
                "JPEG2000 batch output layout must be BIP (1) or BSQ (2)".into(),
            ))
        }
    };
    let usize64 = |value: u64, name: &str| {
        usize::try_from(value).map_err(|_| Error::Unsupported(format!("{name} exceeds size_t")))
    };
    let output = crate::jpeg2000_batch::Jpeg2000BatchOutputSpec::new(
        output.data.cast(),
        usize64(output.request_count, "batch request count")?,
        usize64(output.width, "batch width")?,
        usize64(output.height, "batch height")?,
        usize64(output.bands, "batch bands")?,
        c_native_sample_type(output.dtype)?,
        usize64(output.batch_stride_bytes, "batch stride")?,
        usize64(output.row_stride_bytes, "batch row stride")?,
        usize64(output.pixel_stride_bytes, "batch pixel stride")?,
        usize64(output.band_stride_bytes, "batch band stride")?,
        usize64(output.extent_bytes, "batch extent")?,
        layout,
    )?;
    let native_options = crate::jpeg2000_batch::Jpeg2000BatchOptions {
        context: options.context,
        stream: options.stream,
        max_compressed_bytes: usize64(options.max_compressed_bytes, "maximum compressed bytes")?,
        device_scratch: super::jpeg2000::scratch_limit(
            options.device_scratch_kind,
            options.device_scratch_capacity_bytes,
        )?,
        pinned_scratch: super::jpeg2000::scratch_limit(
            options.pinned_scratch_kind,
            options.pinned_scratch_capacity_bytes,
        )?,
        decoder_lanes: options.decoder_lanes as usize,
        arena_capacity_bytes: usize64(options.arena_capacity_bytes, "batch arena capacity")?,
        native_capacity_bytes: usize64(options.native_capacity_bytes, "batch native capacity")?,
    };
    Ok((normalized, output, native_options, indexes))
}

#[cfg(feature = "nvjpeg2k")]
mod batch_known {
    pub(super) const REUSED_REQUESTS: u64 = 1 << 0;
    pub(super) const DECODED_BYTES: u64 = 1 << 1;
    pub(super) const ARENA: u64 = 1 << 2;
    pub(super) const TRANSFERS: u64 = 1 << 3;
    pub(super) const COMPRESSED_BYTES: u64 = 1 << 4;
    pub(super) const REUSE: u64 = 1 << 5;
    pub(super) const SCRATCH: u64 = 1 << 6;
    pub(super) const ALLOCATIONS: u64 = 1 << 7;
    pub(super) const NATIVE: u64 = 1 << 8;
}

#[cfg(feature = "nvjpeg2k")]
pub(in crate::ffi) fn write_receipt(
    receipt: &mut CJpeg2000BatchReceiptV1,
    result: crate::jpeg2000_batch::Jpeg2000BatchReceipt,
) {
    receipt.schema_version = 1;
    receipt.route = result.route as u32;
    receipt.decoder_lanes = result.decoder_lanes as u32;
    receipt.wave_count = result.wave_count as u32;
    receipt.blocking_wait_count = result.blocking_wait_count as u32;
    receipt.fallback = 0;
    receipt.request_count = result.request_count as u64;
    receipt.decode_count = result.decode_count as u64;
    use batch_known::*;
    receipt.known_flags =
        ARENA | TRANSFERS | COMPRESSED_BYTES | REUSE | SCRATCH | ALLOCATIONS | NATIVE;
    if let Some(reused) = result.reused_request_count {
        receipt.reused_request_count = reused as u64;
        receipt.known_flags |= REUSED_REQUESTS;
    }
    if let Some(decoded) = result.decoded_bytes {
        receipt.decoded_bytes = decoded as u64;
        receipt.known_flags |= DECODED_BYTES;
    }
    receipt.requested_bytes = result.requested_bytes as u64;
    receipt.arena_bytes = result.arena_bytes as u64;
    receipt.output_bytes = result.output_bytes as u64;
    receipt.device_to_device_bytes = result.device_to_device_bytes as u64;
    receipt.host_to_device_bytes = result.host_to_device_bytes as u64;
    receipt.retained_compressed_bytes = result.retained_compressed_bytes as u64;
    receipt.storage_read_bytes = result.storage_read_bytes as u64;
    receipt.device_scratch_high_water_bytes = result.device_scratch_high_water_bytes;
    receipt.pinned_scratch_high_water_bytes = result.pinned_scratch_high_water_bytes;
    receipt.duration_ns = result.duration_ns;
    receipt.decoder_reused = u32::from(result.decoder_reused);
    receipt.lanes_reused = u32::from(result.lanes_reused);
    receipt.device_allocation_calls = result.device_allocation_calls;
    receipt.pinned_allocation_calls = result.pinned_allocation_calls;
    receipt.native_capacity_bytes = result.native_capacity_bytes;
    receipt.native_retained_bytes = result.native_retained_bytes;
    receipt.native_peak_bytes = result.native_peak_bytes;
    receipt.mapping_bytes = result.mapping_bytes;
    receipt.conversion_bytes = result.conversion_bytes as u64;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_read_many_device_v1(
    source: *const Jpeg2000Source,
    windows: *const CWindow,
    window_count: usize,
    output: *const CJpeg2000BatchOutputV1,
    options: *const CJpeg2000BatchOptionsV1,
    device_resource: *const CMemoryResource,
    pinned_resource: *const CMemoryResource,
    receipt: *mut CJpeg2000BatchReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, device_resource)
        || ffi_error_aliases(error, pinned_resource)
        || ffi_error_aliases(error, receipt)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases(error, options)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let windows_span = ffi_byte_span(
            windows,
            if windows.is_null() { 0 } else { window_count },
            "JPEG2000 batch windows",
        )?;
        let receipt_span = ffi_byte_span(receipt, 1, "JPEG2000 batch receipt")?;
        if windows_span
            .zip(receipt_span)
            .is_some_and(|(windows, receipt)| windows.overlaps(receipt))
            || ffi_control_alias(receipt, output)
            || ffi_control_alias(receipt, device_resource)
            || ffi_control_alias(receipt, pinned_resource)
            || ffi_control_alias(receipt, options)
        {
            return Err(Error::InvalidArgument(
                "JPEG2000 batch receipt aliases an input descriptor".into(),
            ));
        }
        initialize_versioned_output(receipt, "jpeg2000_batch_receipt_v1", |value| {
            value.flags == 0 && value.reserved.iter().all(|item| *item == 0)
        })?;
        ffi_byte_span(windows, window_count, "JPEG2000 batch windows")?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            if !options.is_null() {
                validate_batch_band_map(options)?;
            }
            let _ = (
                source,
                windows,
                window_count,
                output,
                options,
                device_resource,
                pinned_resource,
            );
            Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ))
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let (source, windows, output, options, indexes) =
                batch_inputs(source, windows, window_count, output, options)?;
            let result = crate::jpeg2000_batch::read_many_device(
                source,
                &windows,
                output,
                options,
                batch_resources(device_resource, pinned_resource)?,
                indexes,
            )?;
            write_receipt(&mut *receipt, result);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_source_submit_many_device_v1(
    source: *const Jpeg2000Source,
    windows: *const CWindow,
    window_count: usize,
    output: *const CJpeg2000BatchOutputV1,
    options: *const CJpeg2000BatchOptionsV1,
    device_resource: *const CMemoryResource,
    pinned_resource: *const CMemoryResource,
    pending: *mut *mut CJpeg2000PendingBatch,
    availability: *mut *mut CJpeg2000BatchAvailability,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, device_resource)
        || ffi_error_aliases(error, pinned_resource)
        || ffi_error_aliases(error, availability)
        || ffi_error_aliases(error, source)
        || ffi_error_aliases(error, pending)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases(error, options)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let windows_span = ffi_byte_span(
            windows,
            if windows.is_null() { 0 } else { window_count },
            "JPEG2000 batch windows",
        )?;
        let pending_span = ffi_byte_span(
            pending,
            usize::from(!pending.is_null()),
            "JPEG2000 pending handle",
        )?;
        if windows_span
            .zip(pending_span)
            .is_some_and(|(a, b)| a.overlaps(b))
            || ffi_control_alias(pending, output)
            || ffi_control_alias(pending, device_resource)
            || ffi_control_alias(pending, pinned_resource)
            || ffi_control_alias(pending, options)
        {
            return Err(Error::InvalidArgument(
                "JPEG2000 pending handle aliases an input descriptor".into(),
            ));
        }
        for span in [
            ffi_byte_span(pending, usize::from(!pending.is_null()), "pending")?,
            ffi_byte_span(
                availability,
                usize::from(!availability.is_null()),
                "availability",
            )?,
        ]
        .into_iter()
        .flatten()
        {
            for input in [
                windows_span,
                ffi_byte_span(source, usize::from(!source.is_null()), "source")?,
                ffi_byte_span(output, usize::from(!output.is_null()), "output")?,
                ffi_byte_span(options, usize::from(!options.is_null()), "options")?,
                ffi_byte_span(
                    device_resource,
                    usize::from(!device_resource.is_null()),
                    "device resource",
                )?,
                ffi_byte_span(
                    pinned_resource,
                    usize::from(!pinned_resource.is_null()),
                    "pinned resource",
                )?,
            ]
            .into_iter()
            .flatten()
            {
                if span.overlaps(input) {
                    return Err(Error::InvalidArgument(
                        "JPEG2000 submit control aliases an input".into(),
                    ));
                }
            }
        }
        if ffi_control_alias(availability, pending) {
            return Err(Error::InvalidArgument(
                "JPEG2000 submit outputs overlap".into(),
            ));
        }
        initialize_required_handle_pair(pending, availability)?;
        ffi_byte_span(windows, window_count, "JPEG2000 batch windows")?;
        if source.is_null() || output.is_null() || options.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 batch descriptors are null".into(),
            ));
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            validate_batch_band_map(options)?;
            let _ = (
                source,
                windows,
                window_count,
                output,
                options,
                device_resource,
                pinned_resource,
            );
            Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ))
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let (source, windows, output, options, indexes) =
                batch_inputs(source, windows, window_count, output, options)?;
            let result = crate::jpeg2000_batch::submit_batch(
                source,
                &windows,
                output,
                options,
                batch_resources(device_resource, pinned_resource)?,
                indexes,
            );
            match result? {
                crate::jpeg2000_batch::BatchSubmission::Submitted(owner) => {
                    *pending = Box::into_raw(try_box(CJpeg2000PendingBatch { pending: owner })?);
                }
                crate::jpeg2000_batch::BatchSubmission::Busy(available) => {
                    *availability =
                        Box::into_raw(try_box(CJpeg2000BatchAvailability { available })?);
                }
            }
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_batch_complete_v1(
    pending: *mut CJpeg2000PendingBatch,
    receipt: *mut CJpeg2000BatchReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, receipt)
        || ffi_error_aliases(error, pending)
        || ffi_control_alias(receipt, pending)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(receipt, "jpeg2000_batch_receipt_v1", |value| {
            value.flags == 0 && value.reserved.iter().all(|item| *item == 0)
        })?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = pending;
            Err(Error::Unsupported(
                "library was built without the nvjpeg2k feature".into(),
            ))
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let pending = pending
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 pending batch is null".into()))?;
            let result = pending.pending.complete()?;
            write_receipt(&mut *receipt, result);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_batch_close_v1(
    pending: *mut *mut CJpeg2000PendingBatch,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pending) {
        return Code::InvalidArgument as u32;
    }
    if !pending.is_null()
        && (ffi_error_aliases(error, *pending) || ffi_control_alias(pending, *pending))
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = pending.as_mut().ok_or_else(|| {
            Error::InvalidArgument("JPEG2000 pending batch pointer is null".into())
        })?;
        if !slot.is_null() {
            #[cfg(feature = "nvjpeg2k")]
            (**slot).pending.complete()?;
            release_boxed(*slot);
            *slot = ptr::null_mut();
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_batch_query_v1(
    pending: *mut CJpeg2000PendingBatch,
    complete: *mut c_int,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pending)
        || ffi_error_aliases(error, complete)
        || ffi_control_alias(pending, complete)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let complete = complete
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 completion output is null".into()))?;
        *complete = 0;
        #[cfg(feature = "nvjpeg2k")]
        {
            let pending = pending
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 batch is null".into()))?;
            *complete = c_int::from(pending.pending.query()?);
            Ok(())
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = pending;
            Err(Error::Unsupported(
                "JPEG2000 batches require the nvjpeg2k feature".into(),
            ))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_map_checks_optional_descriptor_before_use() {
        let mut options: CJpeg2000BatchOptionsV1 = unsafe { std::mem::zeroed() };
        options.abi_size = 112;
        assert!(matches!(
            unsafe { validate_batch_band_map(&options) },
            Err(Error::InvalidArgument(_))
        ));
        options.abi_size = std::mem::size_of_val(&options) as u32;
        assert!(!unsafe { validate_batch_band_map(&options) }.unwrap());
        let indexes = [4, 1, 4];
        options.band_indexes = indexes.as_ptr();
        assert!(matches!(
            unsafe { validate_batch_band_map(&options) },
            Err(Error::InvalidArgument(_))
        ));
        options.band_index_count = indexes.len();
        assert!(unsafe { validate_batch_band_map(&options) }.unwrap());
        options.band_indexes = ptr::null();
        assert!(matches!(
            unsafe { validate_batch_band_map(&options) },
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn capacity_statuses_preserve_public_error_codes() {
        for status in [2004, 2005] {
            let error = crate::nvjpeg2k_error::batch_native_error(status, &[]);
            assert!(matches!(error, Error::ResourceLimit(_)));
            assert_eq!(error_code(&error) as u32, 8);
        }
        for status in [5, 6] {
            let codec = crate::nvjpeg2k_error::batch_native_error(status, &[]);
            assert!(matches!(codec, Error::Io(_)));
            assert_eq!(error_code(&codec) as u32, 4);
        }
        let scalar_capacity = crate::nvjpeg2k_error::execution_native_error(2005, &[]);
        assert_eq!(error_code(&scalar_capacity) as u32, 8);
        let scalar = crate::nvjpeg2k_error::prepare_native_error(2004, &[]);
        assert!(matches!(
            scalar,
            Error::Jpeg2000Rejected {
                reason: crate::Jpeg2000RejectionReason::ScratchBoundUnavailable,
                ..
            }
        ));
        assert_eq!(error_code(&scalar) as u32, 2);
    }

    fn error() -> CError {
        CError {
            abi_size: std::mem::size_of::<CError>() as u32,
            code: 0,
            message: [0; 512],
        }
    }

    #[test]
    fn submit_control_outputs_must_be_disjoint() {
        unsafe {
            let mut storage = [17usize, 19];
            let output: CJpeg2000BatchOutputV1 = std::mem::zeroed();
            let options: CJpeg2000BatchOptionsV1 = std::mem::zeroed();
            let mut error = error();
            let pending = storage.as_mut_ptr().cast::<*mut CJpeg2000PendingBatch>();
            let status = cugeo_raster_jpeg2000_source_submit_many_device_v1(
                ptr::null(),
                ptr::null(),
                0,
                &output,
                &options,
                ptr::null(),
                ptr::null(),
                pending,
                pending.cast(),
                &mut error,
            );
            assert_eq!(status, 1);
            assert_eq!(storage, [17, 19]);
        }
    }

    #[test]
    fn resource_error_aliases_reject_before_writing_the_resource() {
        for device in [false, true] {
            let mut error = error();
            error.code = 17;
            let aliased = (&error as *const CError).cast::<CMemoryResource>();
            let (device, pinned) = if device {
                (aliased, ptr::null())
            } else {
                (ptr::null(), aliased)
            };
            assert_eq!(
                unsafe {
                    cugeo_raster_jpeg2000_source_read_many_device_v1(
                        ptr::null(),
                        ptr::null(),
                        0,
                        ptr::null(),
                        ptr::null(),
                        device,
                        pinned,
                        ptr::null_mut(),
                        &mut error,
                    )
                },
                Code::InvalidArgument as u32,
            );
            assert_eq!(error.code, 17);
            assert_eq!(
                unsafe {
                    cugeo_raster_jpeg2000_source_submit_many_device_v1(
                        ptr::null(),
                        ptr::null(),
                        0,
                        ptr::null(),
                        ptr::null(),
                        device,
                        pinned,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        &mut error,
                    )
                },
                Code::InvalidArgument as u32,
            );
            assert_eq!(error.code, 17);
        }
    }

    #[test]
    fn pending_close_is_null_safe_and_idempotent() {
        let mut error = error();
        let mut pending = ptr::null_mut();
        assert_eq!(
            unsafe { cugeo_raster_jpeg2000_batch_close_v1(&mut pending, &mut error) },
            0
        );
        assert_eq!(
            unsafe { cugeo_raster_jpeg2000_batch_close_v1(&mut pending, &mut error) },
            0
        );
        assert_eq!(
            unsafe { cugeo_raster_jpeg2000_batch_close_v1(ptr::null_mut(), &mut error) },
            Code::InvalidArgument as u32
        );
    }

    #[test]
    fn submit_rejects_aliased_handle_slot_before_mutating_it() {
        let mut error = error();
        let mut window: CWindow = unsafe { std::mem::zeroed() };
        window.abi_size = std::mem::size_of::<CWindow>() as u32;
        let prior = window.abi_size;
        let pending = (&mut window as *mut CWindow).cast::<*mut CJpeg2000PendingBatch>();
        let status = unsafe {
            cugeo_raster_jpeg2000_source_submit_many_device_v1(
                ptr::null(),
                &window,
                1,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                pending,
                ptr::null_mut(),
                &mut error,
            )
        };
        assert_eq!(status, Code::InvalidArgument as u32);
        assert_eq!(window.abi_size, prior);
    }

    #[test]
    fn complete_checks_receipt_header_before_waiting() {
        let mut error = error();
        let mut receipt: CJpeg2000BatchReceiptV1 = unsafe { std::mem::zeroed() };
        receipt.abi_size = std::mem::size_of::<CJpeg2000BatchReceiptV1>() as u32;
        receipt.reserved[0] = 1;
        let status = unsafe {
            cugeo_raster_jpeg2000_batch_complete_v1(ptr::null_mut(), &mut receipt, &mut error)
        };
        assert_eq!(status, Code::InvalidArgument as u32);
        assert_eq!(receipt.schema_version, 0);
    }
}
