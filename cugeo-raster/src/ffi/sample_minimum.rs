// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cuda")]
use super::{
    activate_context, layout_copy_extent_span, layout_copy_raster_mut, layout_copy_raster_ref,
    try_box, validate_cuda_owner_descriptor, validate_v1_header, validate_zero_reserved,
    write_string, CudaForeignOwnerLease, Interpolation, RasterView, RasterViewMut, Residency,
};
use super::{
    call, close_owned_ffi_slot, contain_panic, ffi_byte_span, ffi_control_alias, ffi_error_aliases,
    initialize_versioned_output, owner_slot_aliases_error, release_boxed, CCudaOwnerV1, CError,
    CRaster, Code, Error, Result,
};
use std::ffi::c_char;
use std::ptr;

#[cfg(feature = "cuda")]
use crate::{
    SampleMinimumExecution, SampleMinimumPrepared, SampleMinimumReceipt, SampleMinimumSpec,
    SAMPLE_MINIMUM_SCENE_COUNT,
};

const SCENES: usize = 4;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CSampleMinimumSpecV1 {
    abi_size: u32,
    flags: u32,
    destination_width: usize,
    destination_height: usize,
    interpolation: u32,
    reserved0: u32,
    destination_to_source: [f64; SCENES * 6],
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CSampleMinimumIoV1 {
    abi_size: u32,
    flags: u32,
    sources: [CRaster; SCENES],
    source_owners: [CCudaOwnerV1; SCENES],
    destination: CRaster,
    destination_owner: CCudaOwnerV1,
    status: *mut u8,
    status_bytes: usize,
    status_owner: CCudaOwnerV1,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CSampleMinimumReceiptV1 {
    abi_size: u32,
    flags: u32,
    backend: u32,
    scene_count: u32,
    kernel_launches: u32,
    device_complete: u32,
    fallback: u32,
    reserved0: u32,
    source_addressed_bytes: u64,
    output_logical_bytes: u64,
    output_addressed_bytes: u64,
    status_bytes: u64,
    intermediate_bytes: u64,
    scratch_bytes: u64,
    known_peak_bytes: u64,
    foreign_device_bytes: u64,
    foreign_pinned_bytes: u64,
    host_to_device_transfer_bytes: u64,
    device_to_host_transfer_bytes: u64,
    device_to_device_transfer_bytes: u64,
    operation_allocation_count: u64,
    host_submission_time_ns: u64,
    reserved: [u64; 4],
}

const _: [(); 256] = [(); std::mem::size_of::<CSampleMinimumSpecV1>()];
const _: [(); 800] = [(); std::mem::size_of::<CSampleMinimumIoV1>()];
const _: [(); 176] = [(); std::mem::size_of::<CSampleMinimumReceiptV1>()];

#[cfg(feature = "cuda")]
pub struct CSampleMinimumPrepared {
    prepared: SampleMinimumPrepared,
}

#[cfg(not(feature = "cuda"))]
pub struct CSampleMinimumPrepared;

#[cfg(feature = "cuda")]
pub struct CSampleMinimumExecution {
    execution: SampleMinimumExecution<'static>,
    source_owners: Option<[CudaForeignOwnerLease; SCENES]>,
    destination_owner: Option<CudaForeignOwnerLease>,
    status_owner: Option<CudaForeignOwnerLease>,
}

#[cfg(feature = "cuda")]
impl Drop for CSampleMinimumExecution {
    fn drop(&mut self) {
        let Ok(guard) = activate_context(self.execution.context()) else {
            std::process::abort();
        };
        if self.execution.close().is_err() {
            std::process::abort();
        }
        drop(self.source_owners.take());
        drop(self.destination_owner.take());
        drop(self.status_owner.take());
        if guard.restore().is_err() {
            std::process::abort();
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub struct CSampleMinimumExecution;

#[cfg(feature = "cuda")]
fn receipt_value(receipt: SampleMinimumReceipt) -> CSampleMinimumReceiptV1 {
    CSampleMinimumReceiptV1 {
        abi_size: std::mem::size_of::<CSampleMinimumReceiptV1>() as u32,
        flags: 0,
        backend: receipt.backend() as u32,
        scene_count: receipt.scene_count() as u32,
        kernel_launches: receipt.kernel_launches() as u32,
        device_complete: u32::from(receipt.device_complete()),
        fallback: u32::from(receipt.fallback()),
        reserved0: 0,
        source_addressed_bytes: receipt.source_addressed_bytes() as u64,
        output_logical_bytes: receipt.output_logical_bytes() as u64,
        output_addressed_bytes: receipt.output_addressed_bytes() as u64,
        status_bytes: receipt.status_bytes() as u64,
        intermediate_bytes: receipt.intermediate_bytes() as u64,
        scratch_bytes: receipt.scratch_bytes() as u64,
        known_peak_bytes: receipt.known_peak_bytes() as u64,
        foreign_device_bytes: receipt.foreign_device_bytes() as u64,
        foreign_pinned_bytes: receipt.foreign_pinned_bytes() as u64,
        host_to_device_transfer_bytes: receipt.host_to_device_transfer_bytes() as u64,
        device_to_host_transfer_bytes: receipt.device_to_host_transfer_bytes() as u64,
        device_to_device_transfer_bytes: receipt.device_to_device_transfer_bytes() as u64,
        operation_allocation_count: receipt.operation_allocation_count() as u64,
        host_submission_time_ns: receipt.host_submission_time_ns(),
        reserved: [0; 4],
    }
}

unsafe fn initialize_receipt(output: *mut CSampleMinimumReceiptV1) -> Result<()> {
    unsafe {
        initialize_versioned_output(output, "sample_minimum_receipt_v1", |value| {
            value.reserved0 == 0 && value.reserved.iter().all(|reserved| *reserved == 0)
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sample_minimum_prepare_cuda_v1(
    specification: *const CSampleMinimumSpecV1,
    context: usize,
    output: *mut *mut CSampleMinimumPrepared,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, specification)
        || ffi_error_aliases(error, output.cast_const())
        || ffi_control_alias(specification, output.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    if !output.is_null() {
        unsafe { *output = ptr::null_mut() };
    }
    call(error, || {
        let output = unsafe { output.as_mut() }.ok_or_else(|| {
            Error::InvalidArgument("sample-minimum prepared output is null".into())
        })?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (specification, context, output);
            return Err(Error::CudaUnavailable(
                "sample-minimum requires the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let specification = *unsafe { specification.as_ref() }.ok_or_else(|| {
                Error::InvalidArgument("sample-minimum specification is null".into())
            })?;
            validate_v1_header(
                specification.abi_size,
                std::mem::size_of::<CSampleMinimumSpecV1>(),
                specification.flags,
                "sample_minimum_spec_v1",
            )?;
            if specification.reserved0 != 0 {
                return Err(Error::InvalidArgument(
                    "sample_minimum_spec_v1.reserved0 must be zero".into(),
                ));
            }
            validate_zero_reserved(&specification.reserved, "sample_minimum_spec_v1")?;
            let mut transforms = [[0.0; 6]; SAMPLE_MINIMUM_SCENE_COUNT];
            for (index, value) in specification.destination_to_source.iter().enumerate() {
                transforms[index / 6][index % 6] = *value;
            }
            let prepared = SampleMinimumSpec::new(
                specification.destination_width,
                specification.destination_height,
                transforms,
                Interpolation::from_u32(specification.interpolation)?,
            )?
            .prepare_cuda(context)?;
            *output = Box::into_raw(try_box(CSampleMinimumPrepared { prepared })?);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sample_minimum_prepared_release_v1(
    prepared: *mut CSampleMinimumPrepared,
) {
    release_boxed(prepared);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sample_minimum_prepared_close_v1(
    prepared: *mut *mut CSampleMinimumPrepared,
    error: *mut CError,
) -> u32 {
    unsafe {
        close_owned_ffi_slot(
            prepared,
            error,
            "sample-minimum prepared slot is null",
            release_boxed,
        )
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sample_minimum_enqueue_v1(
    prepared: *const CSampleMinimumPrepared,
    io: *const CSampleMinimumIoV1,
    stream: usize,
    receipt: *mut CSampleMinimumReceiptV1,
    output: *mut *mut CSampleMinimumExecution,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "cuda")]
    let raster_aliases_control = contain_panic(|| {
        let Some(io) = (unsafe { io.as_ref() }) else {
            return false;
        };
        let mut rasters = Vec::with_capacity(SCENES + 2);
        for (index, source) in io.sources.iter().enumerate() {
            rasters.push(layout_copy_extent_span(
                source,
                &format!("sample-minimum source {index}"),
            ));
        }
        rasters.push(layout_copy_extent_span(
            &io.destination,
            "sample-minimum destination",
        ));
        rasters.push(
            ffi_byte_span(io.status, io.status_bytes, "sample-minimum status").and_then(|span| {
                span.ok_or_else(|| Error::Buffer("sample-minimum status is empty".into()))
            }),
        );
        let controls = [
            ffi_byte_span(error, usize::from(!error.is_null()), "sample-minimum error"),
            ffi_byte_span(prepared, 1, "sample-minimum prepared"),
            ffi_byte_span(io, 1, "sample-minimum IO"),
            ffi_byte_span(receipt, 1, "sample-minimum receipt"),
            ffi_byte_span(output, 1, "sample-minimum output"),
        ]
        .into_iter()
        .flatten()
        .flatten()
        .collect::<Vec<_>>();
        rasters
            .into_iter()
            .flatten()
            .any(|raster| controls.iter().any(|control| raster.overlaps(*control)))
    })
    .unwrap_or(true);
    #[cfg(not(feature = "cuda"))]
    let raster_aliases_control = false;
    let error_aliases = ffi_error_aliases(error, prepared)
        || ffi_error_aliases(error, io)
        || ffi_error_aliases(error, receipt.cast_const())
        || ffi_error_aliases(error, output.cast_const());
    let control_aliases = ffi_control_alias(prepared, io)
        || ffi_control_alias(prepared, receipt.cast_const())
        || ffi_control_alias(prepared, output.cast_const())
        || ffi_control_alias(io, receipt.cast_const())
        || ffi_control_alias(io, output.cast_const())
        || ffi_control_alias(receipt.cast_const(), output.cast_const());
    if error_aliases || control_aliases || raster_aliases_control {
        return Code::InvalidArgument as u32;
    }
    if !output.is_null() {
        unsafe { *output = ptr::null_mut() };
    }
    call(error, || {
        unsafe { initialize_receipt(receipt)? };
        let output = unsafe { output.as_mut() }.ok_or_else(|| {
            Error::InvalidArgument("sample-minimum execution output is null".into())
        })?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (prepared, io, stream, output);
            return Err(Error::CudaUnavailable(
                "sample-minimum requires the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let prepared = unsafe { prepared.as_ref() }.ok_or_else(|| {
                Error::InvalidArgument("sample-minimum prepared handle is null".into())
            })?;
            let io_span = ffi_byte_span(io, 1, "sample-minimum IO")?.expect("one IO");
            let io = *unsafe { io.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("sample-minimum IO is null".into()))?;
            validate_v1_header(
                io.abi_size,
                std::mem::size_of::<CSampleMinimumIoV1>(),
                io.flags,
                "sample_minimum_io_v1",
            )?;
            validate_zero_reserved(&io.reserved, "sample_minimum_io_v1")?;
            for (index, owner) in io.source_owners.iter().enumerate() {
                validate_cuda_owner_descriptor(owner, &format!("source_owners[{index}]"))?;
            }
            validate_cuda_owner_descriptor(&io.destination_owner, "destination_owner")?;
            validate_cuda_owner_descriptor(&io.status_owner, "status_owner")?;

            let mut data_spans = Vec::with_capacity(SCENES + 2);
            for (index, source) in io.sources.iter().enumerate() {
                data_spans.push(layout_copy_extent_span(
                    source,
                    &format!("sample-minimum source {index}"),
                )?);
            }
            data_spans.push(layout_copy_extent_span(
                &io.destination,
                "sample-minimum destination",
            )?);
            data_spans.push(
                ffi_byte_span(io.status, io.status_bytes, "sample-minimum status")?
                    .ok_or_else(|| Error::Buffer("sample-minimum status is empty".into()))?,
            );
            let receipt_span =
                ffi_byte_span(receipt, 1, "sample-minimum receipt")?.expect("one receipt");
            let output_span =
                ffi_byte_span(output, 1, "sample-minimum output")?.expect("one output");
            if data_spans.iter().any(|span| {
                span.overlaps(io_span) || span.overlaps(receipt_span) || span.overlaps(output_span)
            }) {
                return Err(Error::Buffer(
                    "sample-minimum control records overlap raster storage".into(),
                ));
            }

            let mut checked_sources = Vec::with_capacity(SCENES);
            for (index, source) in io.sources.iter().enumerate() {
                checked_sources.push(unsafe {
                    layout_copy_raster_ref(
                        source,
                        Residency::CudaDevice,
                        &format!("sample-minimum source {index}"),
                    )?
                });
            }
            let sources: [RasterView<'static>; SCENES] = checked_sources
                .try_into()
                .map_err(|_| Error::Internal("sample-minimum source count changed".into()))?;
            let destination: RasterViewMut<'static> = unsafe {
                layout_copy_raster_mut(
                    &io.destination,
                    Residency::CudaDevice,
                    "sample-minimum destination",
                )?
            };
            // The owning CUDA context covers callbacks, submission, every
            // cleanup path, and the explicit caller-context restoration.
            let guard = activate_context(prepared.prepared.context())?;
            let created = (|| {
                let mut source_owner_values = Vec::with_capacity(SCENES);
                for (index, owner) in io.source_owners.iter().enumerate() {
                    source_owner_values.push(unsafe {
                        CudaForeignOwnerLease::retain(owner, &format!("source_owners[{index}]"))?
                    });
                }
                let source_owners: [CudaForeignOwnerLease; SCENES] = source_owner_values
                    .try_into()
                    .map_err(|_| Error::Internal("sample-minimum owner count changed".into()))?;
                let destination_owner = unsafe {
                    CudaForeignOwnerLease::retain(&io.destination_owner, "destination_owner")?
                };
                let status_owner =
                    unsafe { CudaForeignOwnerLease::retain(&io.status_owner, "status_owner")? };
                let execution = unsafe {
                    prepared.prepared.enqueue(
                        sources,
                        destination,
                        io.status,
                        io.status_bytes,
                        stream,
                    )?
                };
                let receipt = receipt_value(execution.receipt());
                let execution = try_box(CSampleMinimumExecution {
                    execution,
                    source_owners: Some(source_owners),
                    destination_owner: Some(destination_owner),
                    status_owner: Some(status_owner),
                })?;
                Ok((execution, receipt))
            })();
            match (created, guard.restore()) {
                (Ok((boxed, value)), Ok(())) => {
                    unsafe { *receipt = value };
                    *output = Box::into_raw(boxed);
                    Ok(())
                }
                (Ok((boxed, _)), Err(error)) => {
                    drop(boxed);
                    Err(error)
                }
                (Err(error), Ok(())) => Err(error),
                (Err(_), Err(error)) => Err(error),
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sample_minimum_execution_query_v1(
    execution: *mut CSampleMinimumExecution,
    complete: *mut u32,
    receipt: *mut CSampleMinimumReceiptV1,
    error: *mut CError,
) -> u32 {
    let error_aliases = ffi_error_aliases(error, execution)
        || ffi_error_aliases(error, complete.cast_const())
        || ffi_error_aliases(error, receipt.cast_const());
    let control_aliases = ffi_control_alias(execution, complete.cast_const())
        || ffi_control_alias(execution, receipt.cast_const())
        || ffi_control_alias(complete.cast_const(), receipt.cast_const());
    if error_aliases || control_aliases {
        return Code::InvalidArgument as u32;
    }
    if !complete.is_null() {
        unsafe { *complete = 0 };
    }
    call(error, || {
        unsafe { initialize_receipt(receipt)? };
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (execution, complete);
            return Err(Error::CudaUnavailable(
                "sample-minimum requires the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let execution = unsafe { execution.as_mut() }
                .ok_or_else(|| Error::InvalidArgument("sample-minimum execution is null".into()))?;
            let complete = unsafe { complete.as_mut() }.ok_or_else(|| {
                Error::InvalidArgument("sample-minimum complete output is null".into())
            })?;
            let guard = activate_context(execution.execution.context())?;
            let queried = execution.execution.query();
            let restored = guard.restore();
            *complete = u32::from(match (queried, restored) {
                (_, Err(error)) => return Err(error),
                (Err(error), Ok(())) => return Err(error),
                (Ok(complete), Ok(())) => complete,
            });
            unsafe { *receipt = receipt_value(execution.execution.receipt()) };
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sample_minimum_execution_wait_v1(
    execution: *mut CSampleMinimumExecution,
    receipt: *mut CSampleMinimumReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, execution)
        || ffi_error_aliases(error, receipt.cast_const())
        || ffi_control_alias(execution, receipt.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        unsafe { initialize_receipt(receipt)? };
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            return Err(Error::CudaUnavailable(
                "sample-minimum requires the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let execution = unsafe { execution.as_mut() }
                .ok_or_else(|| Error::InvalidArgument("sample-minimum execution is null".into()))?;
            let guard = activate_context(execution.execution.context())?;
            let waited = execution.execution.wait();
            let restored = guard.restore();
            match (waited, restored) {
                (_, Err(error)) => return Err(error),
                (Err(error), Ok(())) => return Err(error),
                (Ok(()), Ok(())) => {}
            }
            unsafe { *receipt = receipt_value(execution.execution.receipt()) };
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sample_minimum_execution_explain_v1(
    execution: *const CSampleMinimumExecution,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    let aliases = contain_panic(|| {
        let controls = [
            ffi_byte_span(error, usize::from(!error.is_null()), "sample-minimum error"),
            ffi_byte_span(execution, 1, "sample-minimum execution"),
            ffi_byte_span(required, 1, "sample-minimum required size"),
        ]
        .into_iter()
        .flatten()
        .flatten()
        .collect::<Vec<_>>();
        let buffer = ffi_byte_span(buffer, capacity, "sample-minimum explain buffer")
            .ok()
            .flatten();
        controls.iter().enumerate().any(|(left, left_span)| {
            controls[left + 1..]
                .iter()
                .any(|right_span| left_span.overlaps(*right_span))
        }) || buffer.is_some_and(|buffer| controls.iter().any(|control| buffer.overlaps(*control)))
    })
    .unwrap_or(true);
    if aliases {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (execution, buffer, capacity, required);
            return Err(Error::CudaUnavailable(
                "sample-minimum requires the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let execution = unsafe { execution.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("sample-minimum execution is null".into()))?;
            unsafe {
                write_string(
                    &execution.execution.receipt().explain_json(),
                    buffer,
                    capacity,
                    required,
                )
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sample_minimum_execution_release_v1(
    execution: *mut CSampleMinimumExecution,
) {
    release_boxed(execution);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sample_minimum_execution_close_v1(
    execution: *mut *mut CSampleMinimumExecution,
    error: *mut CError,
) -> u32 {
    if unsafe { owner_slot_aliases_error(execution, error) } {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = unsafe { execution.as_mut() }.ok_or_else(|| {
            Error::InvalidArgument("sample-minimum execution slot is null".into())
        })?;
        if slot.is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "cuda"))]
        return Err(Error::CudaUnavailable(
            "sample-minimum requires the cuda feature".into(),
        ));
        #[cfg(feature = "cuda")]
        {
            let value = unsafe { &mut **slot };
            let guard = activate_context(value.execution.context())?;
            let closed = value.execution.close();
            guard.restore()?;
            closed?;
            unsafe { release_boxed(*slot) };
            *slot = ptr::null_mut();
            Ok(())
        }
    })
}

#[cfg(test)]
include!("../../tests/abi/generated/src_ffi_sample_minimum.rs");
