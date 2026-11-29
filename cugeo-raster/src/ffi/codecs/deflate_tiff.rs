// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "nvcomp")]
use super::super::memory::{clone_memory_resource, optional_memory_resource_info};
use super::super::*;

const LIMIT_PINNED: u32 = 1;
const LIMIT_DEVICE: u32 = 2;

pub struct CDeflateTiffPending {
    #[cfg(feature = "nvcomp")]
    pending: Option<crate::DeflateTiffPending>,
}

pub struct CDeflateTiffReader {
    #[cfg(feature = "nvcomp")]
    reader: crate::DeflateTiffReader,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeflateTiffReaderOptionsV1 {
    abi_size: u32,
    flags: u32,
    stream: usize,
    max_pinned_bytes: u64,
    max_device_bytes: u64,
    host_threads: u32,
    reserved0: u32,
    device_resource: *const CMemoryResource,
    pinned_resource: *const CMemoryResource,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeflateTiffRequestV1 {
    abi_size: u32,
    flags: u32,
    dataset: *const NativeRasterSource,
    image_index: u64,
    window: CWindow,
    destination: CNativeRasterV1,
    reserved: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeflateTiffResultV1 {
    abi_size: u32,
    flags: u32,
    status: u32,
    failed_tile_count: u32,
    first_failed_tile: u64,
    nvcomp_status: i32,
    has_nvcomp_status: u32,
    reserved: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeflateTiffReceiptV1 {
    abi_size: u32,
    flags: u32,
    request_count: u64,
    failed_request_count: u64,
    tile_count: u64,
    failed_tile_count: u64,
    piece_count: u64,
    storage_read_bytes: u64,
    host_to_device_bytes: u64,
    device_to_host_bytes: u64,
    decompressed_bytes: u64,
    output_bytes: u64,
    conversion_bytes: u64,
    pinned_capacity_bytes: u64,
    device_capacity_bytes: u64,
    nvcomp_temp_bytes: u64,
    host_read_ns: u64,
    host_prepare_ns: u64,
    device_ns: u64,
    total_ns: u64,
    bank_index: u64,
    bank_reused: u64,
    device_allocation_calls: u64,
    pinned_allocation_calls: u64,
    device_resource_known: u32,
    pinned_resource_known: u32,
    device_resource: CMemoryResourceInfoV1,
    pinned_resource: CMemoryResourceInfoV1,
    reserved: [u64; 4],
}

const _: [(); 88] = [(); std::mem::size_of::<CDeflateTiffReaderOptionsV1>()];
const _: [(); 192] = [(); std::mem::size_of::<CDeflateTiffRequestV1>()];
const _: [(); 48] = [(); std::mem::size_of::<CDeflateTiffResultV1>()];
const _: [(); 688] = [(); std::mem::size_of::<CDeflateTiffReceiptV1>()];

fn error_aliases_array<T>(error: *const CError, array: *const T, count: usize) -> bool {
    match (
        ffi_byte_span(error, 1, "error"),
        ffi_byte_span(array, count, "Deflate array"),
    ) {
        (Ok(a), Ok(b)) => a.zip(b).is_some_and(|(a, b)| a.overlaps(b)),
        _ => true,
    }
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_deflate_tiff_reader_create_v1(
    options: *const CDeflateTiffReaderOptionsV1,
    output: *mut *mut CDeflateTiffReader,
    error: *mut CError,
) -> u32 {
    if let Some(output) = unsafe { output.as_mut() } {
        *output = ptr::null_mut();
    }
    call(error, || {
        let options = unsafe { options.as_ref() }
            .ok_or_else(|| Error::InvalidArgument("Deflate TIFF reader options are null".into()))?;
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "Deflate TIFF reader output is null".into(),
            ));
        }
        validate_v1_header(
            options.abi_size,
            std::mem::size_of::<CDeflateTiffReaderOptionsV1>(),
            options.flags & !(LIMIT_PINNED | LIMIT_DEVICE),
            "deflate_tiff_reader_options_v1",
        )?;
        if options.reserved0 != 0 {
            return Err(Error::InvalidArgument(
                "deflate_tiff_reader_options_v1.reserved0 must be zero".into(),
            ));
        }
        validate_zero_reserved(&options.reserved, "deflate_tiff_reader_options_v1")?;
        #[cfg(not(feature = "nvcomp"))]
        {
            return Err(Error::Unsupported(
                "library was built without the nvcomp feature".into(),
            ));
        }
        #[cfg(feature = "nvcomp")]
        {
            let limit = |flag: u32, value: u64, name: &str| -> Result<Option<usize>> {
                if options.flags & flag == 0 {
                    return Ok(None);
                }
                usize::try_from(value)
                    .map(Some)
                    .map_err(|_| Error::InvalidArgument(format!("{name} exceeds size_t")))
            };
            let native = crate::DeflateTiffReaderOptions {
                stream: options.stream,
                max_pinned_bytes: limit(
                    LIMIT_PINNED,
                    options.max_pinned_bytes,
                    "max_pinned_bytes",
                )?,
                max_device_bytes: limit(
                    LIMIT_DEVICE,
                    options.max_device_bytes,
                    "max_device_bytes",
                )?,
                host_threads: options.host_threads as usize,
                device_resource: (!options.device_resource.is_null())
                    .then(|| unsafe { clone_memory_resource(options.device_resource) })
                    .transpose()?,
                pinned_resource: (!options.pinned_resource.is_null())
                    .then(|| unsafe { clone_memory_resource(options.pinned_resource) })
                    .transpose()?,
            };
            let reader = unsafe { crate::DeflateTiffReader::new(native) }?;
            unsafe { *output = Box::into_raw(try_box(CDeflateTiffReader { reader })?) };
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_deflate_tiff_reader_read_many_v1(
    reader: *mut CDeflateTiffReader,
    requests: *const CDeflateTiffRequestV1,
    request_count: usize,
    results: *mut CDeflateTiffResultV1,
    receipt: *mut CDeflateTiffReceiptV1,
    error: *mut CError,
) -> u32 {
    if error_aliases_array(error, requests, request_count)
        || error_aliases_array(error, results, request_count)
        || ffi_error_aliases(error, receipt)
        || ffi_error_aliases(error, reader)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let request_span = ffi_byte_span(requests, request_count, "Deflate TIFF requests")?;
        let result_span = ffi_byte_span(results, request_count, "Deflate TIFF results")?;
        let receipt_span = ffi_byte_span(receipt, 1, "Deflate TIFF receipt")?;
        let spans = [request_span, result_span, receipt_span];
        for (index, left) in spans.iter().enumerate() {
            for right in &spans[index + 1..] {
                if left
                    .zip(*right)
                    .is_some_and(|(left, right)| left.overlaps(right))
                {
                    return Err(Error::InvalidArgument(
                        "Deflate TIFF request, result, and receipt arrays must not alias".into(),
                    ));
                }
            }
        }
        initialize_versioned_output(receipt, "deflate_tiff_receipt_v1", |value| {
            value.reserved.iter().all(|item| *item == 0)
        })?;
        if request_count == 0 || requests.is_null() || results.is_null() {
            return Err(Error::InvalidArgument(
                "Deflate TIFF read requires non-empty request and result arrays".into(),
            ));
        }
        let c_results = unsafe { slice::from_raw_parts_mut(results, request_count) };
        for result in c_results.iter() {
            abi(
                result.abi_size,
                std::mem::size_of::<CDeflateTiffResultV1>(),
                "deflate_tiff_result_v1",
            )?;
        }
        #[cfg(not(feature = "nvcomp"))]
        {
            let _ = reader;
            return Err(Error::Unsupported(
                "library was built without the nvcomp feature".into(),
            ));
        }
        #[cfg(feature = "nvcomp")]
        {
            let reader = unsafe { reader.as_mut() }
                .ok_or_else(|| Error::InvalidArgument("Deflate TIFF reader is null".into()))?;
            let mut native = unsafe { decode_requests(requests, request_count) }?;
            let outcome = reader.reader.read_many(&mut native)?;
            write_outcome(c_results, unsafe { &mut *receipt }, &outcome);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_deflate_tiff_reader_release_v1(
    reader: *mut CDeflateTiffReader,
) {
    unsafe { release_boxed(reader) };
}

#[cfg(feature = "nvcomp")]
unsafe fn decode_requests<'a>(
    requests: *const CDeflateTiffRequestV1,
    request_count: usize,
) -> Result<Vec<crate::DeflateTiffRequest<'a, 'a>>> {
    let c_requests = unsafe { slice::from_raw_parts(requests, request_count) };
    let mut native = Vec::new();
    native
        .try_reserve_exact(request_count)
        .map_err(|_| Error::ResourceLimit("reserve Deflate TIFF requests".into()))?;
    for (index, value) in c_requests.iter().enumerate() {
        validate_v1_header(
            value.abi_size,
            std::mem::size_of::<CDeflateTiffRequestV1>(),
            value.flags,
            "deflate_tiff_request_v1",
        )?;
        validate_zero_reserved(&value.reserved, "deflate_tiff_request_v1")?;
        let source = unsafe { value.dataset.as_ref() }.ok_or_else(|| {
            Error::InvalidArgument(format!("Deflate TIFF request {index} dataset is null"))
        })?;
        if value.window.abi_size as usize != std::mem::size_of::<CWindow>()
            || value.window.reserved != 0
        {
            return Err(Error::InvalidArgument(format!(
                "Deflate TIFF request {index} window has an invalid ABI header"
            )));
        }
        let destination = unsafe { native_device_raster_mut(&value.destination)? };
        native.push(crate::DeflateTiffRequest {
            source: source.as_raster_source(),
            image_index: usize::try_from(value.image_index).map_err(|_| {
                Error::InvalidArgument("Deflate TIFF image index exceeds size_t".into())
            })?,
            window: crate::Window::new(
                value.window.x,
                value.window.y,
                value.window.width,
                value.window.height,
            )?,
            destination,
        });
    }
    Ok(native)
}

#[cfg(feature = "nvcomp")]
fn write_outcome(
    c_results: &mut [CDeflateTiffResultV1],
    receipt: &mut CDeflateTiffReceiptV1,
    outcome: &crate::DeflateTiffReceipt,
) {
    for (target, result) in c_results.iter_mut().zip(&outcome.results) {
        *target = CDeflateTiffResultV1 {
            abi_size: std::mem::size_of::<CDeflateTiffResultV1>() as u32,
            flags: 0,
            status: result.status.code(),
            failed_tile_count: result.failed_tile_count,
            first_failed_tile: result.first_failed_tile.unwrap_or(u64::MAX),
            nvcomp_status: result.nvcomp_status.unwrap_or(0),
            has_nvcomp_status: u32::from(result.nvcomp_status.is_some()),
            reserved: [0; 2],
        };
    }
    receipt.request_count = outcome.request_count as u64;
    receipt.failed_request_count = outcome.failed_request_count as u64;
    receipt.tile_count = outcome.tile_count as u64;
    receipt.failed_tile_count = outcome.failed_tile_count as u64;
    receipt.piece_count = outcome.piece_count as u64;
    receipt.storage_read_bytes = outcome.storage_read_bytes;
    receipt.host_to_device_bytes = outcome.host_to_device_bytes;
    receipt.device_to_host_bytes = outcome.device_to_host_bytes;
    receipt.decompressed_bytes = outcome.decompressed_bytes;
    receipt.output_bytes = outcome.output_bytes;
    receipt.conversion_bytes = outcome.conversion_bytes;
    receipt.pinned_capacity_bytes = outcome.pinned_capacity_bytes as u64;
    receipt.device_capacity_bytes = outcome.device_capacity_bytes as u64;
    receipt.nvcomp_temp_bytes = outcome.nvcomp_temp_bytes as u64;
    receipt.host_read_ns = outcome.host_read_ns;
    receipt.host_prepare_ns = outcome.host_prepare_ns;
    receipt.device_ns = outcome.device_ns;
    receipt.total_ns = outcome.total_ns;
    receipt.bank_index = outcome.bank_index as u64;
    receipt.bank_reused = outcome.bank_reused as u64;
    receipt.device_allocation_calls = outcome.device_allocation_calls as u64;
    receipt.pinned_allocation_calls = outcome.pinned_allocation_calls as u64;
    (receipt.device_resource_known, receipt.device_resource) =
        optional_memory_resource_info(outcome.device_resource);
    (receipt.pinned_resource_known, receipt.pinned_resource) =
        optional_memory_resource_info(outcome.pinned_resource);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_deflate_tiff_reader_submit_many_v1(
    reader: *mut CDeflateTiffReader,
    requests: *const CDeflateTiffRequestV1,
    request_count: usize,
    output: *mut *mut CDeflateTiffPending,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, output)
        || ffi_error_aliases(error, reader)
        || error_aliases_array(error, requests, request_count)
        || ffi_control_alias(output, reader)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let request_span = ffi_byte_span(requests, request_count, "Deflate TIFF requests")?;
        let output_span = ffi_byte_span(output, 1, "Deflate TIFF pending output")?;
        if request_span
            .zip(output_span)
            .is_some_and(|(a, b)| a.overlaps(b))
        {
            return Err(Error::InvalidArgument(
                "Deflate requests and pending output must not alias".into(),
            ));
        }
        let output = unsafe { output.as_mut() }
            .ok_or_else(|| Error::InvalidArgument("Deflate pending output is null".into()))?;
        *output = ptr::null_mut();
        if request_count == 0 || requests.is_null() {
            return Err(Error::InvalidArgument(
                "Deflate submission requires requests".into(),
            ));
        }
        #[cfg(not(feature = "nvcomp"))]
        {
            let _ = reader;
            Err(Error::Unsupported(
                "library was built without the nvcomp feature".into(),
            ))
        }
        #[cfg(feature = "nvcomp")]
        {
            let reader = unsafe { reader.as_mut() }
                .ok_or_else(|| Error::InvalidArgument("Deflate reader is null".into()))?;
            let mut native = unsafe { decode_requests(requests, request_count) }?;
            let mut owner = try_box(CDeflateTiffPending { pending: None })?;
            owner.pending = Some(unsafe { reader.reader.submit_many(&mut native) }?);
            *output = Box::into_raw(owner);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_deflate_tiff_batch_query_v1(
    pending: *mut CDeflateTiffPending,
    complete: *mut c_int,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pending)
        || ffi_error_aliases(error, complete)
        || ffi_control_alias(complete, pending)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let complete = unsafe { complete.as_mut() }
            .ok_or_else(|| Error::InvalidArgument("Deflate query output is null".into()))?;
        *complete = 0;
        #[cfg(not(feature = "nvcomp"))]
        {
            let _ = pending;
            Err(Error::Unsupported(
                "library was built without the nvcomp feature".into(),
            ))
        }
        #[cfg(feature = "nvcomp")]
        {
            let pending = unsafe { pending.as_mut() }
                .and_then(|p| p.pending.as_mut())
                .ok_or_else(|| Error::InvalidArgument("Deflate pending batch is null".into()))?;
            *complete = c_int::from(pending.query()?);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_deflate_tiff_batch_complete_v1(
    pending: *mut CDeflateTiffPending,
    results: *mut CDeflateTiffResultV1,
    result_count: usize,
    receipt: *mut CDeflateTiffReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pending)
        || error_aliases_array(error, results, result_count)
        || ffi_error_aliases(error, receipt)
        || ffi_control_alias(receipt, pending)
        || ffi_control_alias(results, pending)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let a = ffi_byte_span(results, result_count, "Deflate results")?;
        let b = ffi_byte_span(receipt, 1, "Deflate receipt")?;
        if a.zip(b).is_some_and(|(a, b)| a.overlaps(b)) {
            return Err(Error::InvalidArgument(
                "Deflate result and receipt arrays must not alias".into(),
            ));
        }
        initialize_versioned_output(receipt, "deflate_tiff_receipt_v1", |value| {
            value.flags == 0 && value.reserved.iter().all(|v| *v == 0)
        })?;
        #[cfg(not(feature = "nvcomp"))]
        {
            let _ = pending;
            Err(Error::Unsupported(
                "library was built without the nvcomp feature".into(),
            ))
        }
        #[cfg(feature = "nvcomp")]
        {
            let pending = unsafe { pending.as_mut() }
                .and_then(|p| p.pending.as_mut())
                .ok_or_else(|| Error::InvalidArgument("Deflate pending batch is null".into()))?;
            let count = pending.request_count();
            if results.is_null() || result_count < count {
                return Err(Error::InvalidArgument(
                    "Deflate result array is too small".into(),
                ));
            }
            let results = unsafe { slice::from_raw_parts_mut(results, count) };
            for result in results.iter() {
                validate_v1_header(
                    result.abi_size,
                    std::mem::size_of::<CDeflateTiffResultV1>(),
                    result.flags,
                    "deflate_tiff_result_v1",
                )?;
                validate_zero_reserved(&result.reserved, "deflate_tiff_result_v1")?;
            }
            write_outcome(results, unsafe { &mut *receipt }, pending.complete()?);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_deflate_tiff_batch_close_v1(
    pending: *mut *mut CDeflateTiffPending,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pending) {
        return Code::InvalidArgument as u32;
    }
    if !pending.is_null()
        && (ffi_error_aliases(error, unsafe { *pending })
            || ffi_control_alias(pending, unsafe { *pending }))
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = unsafe { pending.as_mut() }
            .ok_or_else(|| Error::InvalidArgument("Deflate pending pointer is null".into()))?;
        if !slot.is_null() {
            #[cfg(not(feature = "nvcomp"))]
            return Err(Error::Unsupported(
                "library was built without the nvcomp feature".into(),
            ));
            #[cfg(feature = "nvcomp")]
            {
                if let Some(value) = unsafe { &mut **slot }.pending.as_mut() {
                    value.close()?;
                }
                unsafe { release_boxed(*slot) };
                *slot = ptr::null_mut();
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error() -> CError {
        CError {
            abi_size: std::mem::size_of::<CError>() as u32,
            code: 0,
            message: [0; 512],
        }
    }

    #[test]
    fn pending_close_validates_slots_and_is_idempotent() {
        let mut error = error();
        let mut pending = ptr::null_mut();
        assert_eq!(
            unsafe { cugeo_raster_deflate_tiff_batch_close_v1(&mut pending, &mut error) },
            Code::Success as u32
        );
        assert_eq!(
            unsafe { cugeo_raster_deflate_tiff_batch_close_v1(&mut pending, &mut error) },
            Code::Success as u32
        );
        assert_eq!(
            unsafe { cugeo_raster_deflate_tiff_batch_close_v1(ptr::null_mut(), &mut error) },
            Code::InvalidArgument as u32
        );
    }

    #[test]
    fn submission_alias_rejects_before_mutation() {
        let mut request: CDeflateTiffRequestV1 = unsafe { std::mem::zeroed() };
        request.abi_size = std::mem::size_of::<CDeflateTiffRequestV1>() as u32;
        let before = request.abi_size;
        let mut error = error();
        let output = ptr::addr_of_mut!(request).cast();
        assert_eq!(
            unsafe {
                cugeo_raster_deflate_tiff_reader_submit_many_v1(
                    ptr::null_mut(),
                    &request,
                    1,
                    output,
                    &mut error,
                )
            },
            Code::InvalidArgument as u32
        );
        assert_eq!(request.abi_size, before);
    }

    #[test]
    fn error_alias_in_array_tail_rejects_before_mutation() {
        #[repr(C, align(8))]
        struct Storage([u8; 1024]);
        let mut storage = Storage([0xA5; 1024]);
        let before = storage.0;
        let requests = storage.0.as_ptr().cast::<CDeflateTiffRequestV1>();
        let error = unsafe {
            storage
                .0
                .as_mut_ptr()
                .add(std::mem::size_of::<CDeflateTiffRequestV1>())
                .cast::<CError>()
        };
        let mut pending = ptr::null_mut();
        assert_eq!(
            unsafe {
                cugeo_raster_deflate_tiff_reader_submit_many_v1(
                    ptr::null_mut(),
                    requests,
                    2,
                    &mut pending,
                    error,
                )
            },
            Code::InvalidArgument as u32
        );
        assert_eq!(storage.0, before);
        let error = unsafe {
            storage
                .0
                .as_mut_ptr()
                .add(std::mem::size_of::<CDeflateTiffResultV1>())
                .cast::<CError>()
        };
        let results = storage.0.as_mut_ptr().cast::<CDeflateTiffResultV1>();
        assert_eq!(
            unsafe {
                cugeo_raster_deflate_tiff_batch_complete_v1(
                    ptr::null_mut(),
                    results,
                    2,
                    ptr::null_mut(),
                    error,
                )
            },
            Code::InvalidArgument as u32
        );
        assert_eq!(storage.0, before);
    }

    #[cfg(not(feature = "nvcomp"))]
    #[test]
    fn disabled_feature_pending_symbols_are_callable() {
        let mut error = error();
        let mut request: CDeflateTiffRequestV1 = unsafe { std::mem::zeroed() };
        request.abi_size = std::mem::size_of::<CDeflateTiffRequestV1>() as u32;
        let mut output = 1usize as *mut CDeflateTiffPending;
        assert_eq!(
            unsafe {
                cugeo_raster_deflate_tiff_reader_submit_many_v1(
                    ptr::null_mut(),
                    &request,
                    1,
                    &mut output,
                    &mut error,
                )
            },
            Code::Unsupported as u32
        );
        assert!(output.is_null());
        let mut complete = 99;
        assert_eq!(
            unsafe {
                cugeo_raster_deflate_tiff_batch_query_v1(ptr::null_mut(), &mut complete, &mut error)
            },
            Code::Unsupported as u32
        );
        assert_eq!(complete, 0);
        let mut receipt: CDeflateTiffReceiptV1 = unsafe { std::mem::zeroed() };
        receipt.abi_size = std::mem::size_of::<CDeflateTiffReceiptV1>() as u32;
        assert_eq!(
            unsafe {
                cugeo_raster_deflate_tiff_batch_complete_v1(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    &mut receipt,
                    &mut error,
                )
            },
            Code::Unsupported as u32
        );
        output = 1usize as *mut CDeflateTiffPending;
        assert_eq!(
            unsafe { cugeo_raster_deflate_tiff_batch_close_v1(&mut output, &mut error) },
            Code::Unsupported as u32
        );
        assert_eq!(output as usize, 1);
    }
}

#[cfg(test)]
include!("../../../tests/abi/generated/src_ffi_codecs_deflate_tiff.rs");
