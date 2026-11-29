// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn scalar_record_bytes() -> Result<usize> {
    let mut bytes = 0;
    let status = unsafe { cugeo_raster_nvtiff_scalar_record_bytes_impl(&mut bytes) };
    if status == 0 {
        Ok(bytes)
    } else {
        Err(Error::Internal(format!(
            "nvTIFF scalar record size query failed with status {status}"
        )))
    }
}

pub(crate) fn check_nvtiff_status(status: c_int, error: &[c_char], operation: &str) -> Result<()> {
    match check_status(status, error, operation) {
        Err(Error::Io(message))
            if status == NVTIFF_STATUS_ALLOCATOR_FAILURE
                || status == NVTIFF_SCALAR_RECORD_BUDGET_EXCEEDED =>
        {
            Err(Error::ResourceLimit(message))
        }
        Err(Error::Io(message))
            if matches!(
                status,
                NVTIFF_ALLOCATOR_GENERATION_EXHAUSTED | NVTIFF_ALLOCATOR_GENERATION_MISMATCH
            ) =>
        {
            Err(Error::Internal(message))
        }
        Err(Error::Io(message)) if status >= 1000 => Err(Error::Cuda(message)),
        result => result,
    }
}

fn with_resource_failures<T>(
    resources: Option<&(MemoryResource, MemoryResource)>,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let counters = || {
        resources
            .map(|(d, p)| crate::device_read::resource_failure_counters(d, p))
            .transpose()
    };
    let before = counters()?;
    let result = operation();
    match result {
        Err(Error::Io(message))
            if before
                .zip(counters()?)
                .is_some_and(|(before, after)| after.rejection_grew_since(before)) =>
        {
            Err(Error::ResourceLimit(message))
        }
        result => result,
    }
}

impl Drop for NvTiffSlot {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let Ok(guard) = crate::cuda::activate_context(self.context) else {
                std::process::abort();
            };
            unsafe { cugeo_raster_nvtiff_prepared_release_impl(self.handle) };
            self.handle = std::ptr::null_mut();
            if guard.restore().is_err() {
                std::process::abort();
            }
        }
    }
}

fn prepared_allocator_stats(handle: *mut c_void) -> Result<NativeAllocatorStats> {
    let mut output = NativeAllocatorStats::default();
    let status = unsafe { cugeo_raster_nvtiff_prepared_allocator_stats_impl(handle, &mut output) };
    if status == 0 {
        Ok(output)
    } else {
        Err(Error::Internal(format!(
            "query prepared nvTIFF allocator stats failed with status {status}"
        )))
    }
}

fn decode_allocator_stats(handle: *mut c_void) -> Result<NativeAllocatorStats> {
    let mut output = NativeAllocatorStats::default();
    let status = unsafe { cugeo_raster_nvtiff_decode_allocator_stats_impl(handle, &mut output) };
    if status == 0 {
        Ok(output)
    } else {
        Err(Error::Internal(format!(
            "query nvTIFF execution allocator stats failed with status {status}"
        )))
    }
}

#[cfg(test)]
fn validate_allocator_free_contract(
    prepared: &NvTiffPrepared,
    pinned: bool,
) -> Result<NativeAllocatorStats> {
    crate::cuda::require_context(prepared.context)?;
    let mut output = NativeAllocatorStats::default();
    let status = unsafe {
        cugeo_raster_nvtiff_prepared_allocator_free_validation_impl(
            prepared.test_handle()?,
            c_int::from(pinned),
            &mut output,
        )
    };
    if status == 0 {
        Ok(output)
    } else {
        Err(Error::Internal(format!(
            "validate nvTIFF allocator free contract failed with status {status}"
        )))
    }
}

#[cfg(test)]
fn set_allocator_generation_for_test(
    prepared: &NvTiffPrepared,
    next_generation: u64,
) -> Result<()> {
    crate::cuda::require_context(prepared.context)?;
    let status = unsafe {
        cugeo_raster_nvtiff_prepared_set_generation_for_test_impl(
            prepared.test_handle()?,
            next_generation,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Internal(format!(
            "set nvTIFF allocator generation failed with status {status}"
        )))
    }
}

#[cfg(test)]
fn probe_ifd_offsets_for_test(prepared: &NvTiffPrepared, ifd_offsets: &[usize]) -> Result<c_int> {
    crate::cuda::require_context(prepared.context)?;
    let count = u32::try_from(ifd_offsets.len())
        .map_err(|_| Error::InvalidArgument("nvTIFF test IFD count exceeds uint32_t".into()))?;
    let status = unsafe {
        cugeo_raster_nvtiff_prepared_probe_ifd_offsets_for_test_impl(
            prepared.test_handle()?,
            ifd_offsets.as_ptr(),
            count,
        )
    };
    Ok(status)
}

impl Drop for NvTiffDecode {
    fn drop(&mut self) {
        crate::process_affinity::abort_if_inherited(self.creator_pid);
        if !self.handle.is_null() {
            let Ok(guard) = crate::cuda::activate_context(self.context) else {
                std::process::abort();
            };
            if self.close().is_err() || guard.restore().is_err() {
                std::process::abort();
            }
        }
    }
}

#[cfg(test)]
mod record_cost_tests;

#[derive(Debug)]
pub(crate) struct NvTiffSubmissionError {
    pub(crate) source: Error,
    pub(crate) raw_status: Option<i32>,
}

impl From<Error> for NvTiffSubmissionError {
    fn from(source: Error) -> Self {
        Self {
            source,
            raw_status: None,
        }
    }
}

fn batch_submission_result(
    status: c_int,
    raw_status: c_int,
    allocator_rejected: bool,
    error: &[c_char],
) -> std::result::Result<(), NvTiffSubmissionError> {
    let result = if status == NVTIFF_DECODER_WOULD_BLOCK {
        Err(Error::WouldBlock)
    } else {
        check_nvtiff_status(status, error, "prepared nvTIFF batch")
    };
    result.map_err(|source| {
        let source = match source {
            Error::Io(message) | Error::Cuda(message) if allocator_rejected => {
                Error::ResourceLimit(message)
            }
            Error::Io(message) if raw_status == NVTIFF_STATUS_BATCH_INCOMPATIBLE => {
                Error::Unsupported(message)
            }
            source => source,
        };
        NvTiffSubmissionError {
            source,
            raw_status: (raw_status != 0).then_some(raw_status),
        }
    })
}

#[cfg(test)]
mod submission_status_tests {
    use super::*;
    use crate::device_read::classify_nvtiff_submission_error;

    // Merge: injected SDK failures cross the production native error helper,
    // Rust adapter translation and device-read classifier without device work.
    #[test]
    fn adapter_failures_retain_native_status_without_diagnostics() {
        for (native, expected) in [
            (5, DeviceReadStatus::CapacityExhausted),
            (14, DeviceReadStatus::BatchIncompatible),
            (6, DeviceReadStatus::DecodeFailed),
        ] {
            for capacity in [0, 1, 512] {
                let mut raw_status = 0;
                let mut message = [0; 512];
                let status = unsafe {
                    cugeo_raster_nvtiff_error_for_test_impl(
                        native,
                        &mut raw_status,
                        message.as_mut_ptr(),
                        capacity,
                    )
                };
                let failure =
                    batch_submission_result(status, raw_status, false, &message).unwrap_err();
                let failure = classify_nvtiff_submission_error(failure);
                assert_eq!(failure.status(), expected);
                assert_eq!(failure.raw_backend_status(), Some(native));
            }
        }
    }

    #[test]
    fn allocator_rejection_retains_the_native_failure() {
        for (status, raw_status, expected_raw) in [(6, 6, Some(6)), (1002, 0, None)] {
            let failure = batch_submission_result(status, raw_status, true, &[0]).unwrap_err();
            let failure = classify_nvtiff_submission_error(failure);
            assert_eq!(failure.status(), DeviceReadStatus::CapacityExhausted);
            assert_eq!(failure.raw_backend_status(), expected_raw);
            assert!(matches!(failure.source_error(), Error::ResourceLimit(_)));
        }
    }

    #[test]
    fn adapter_backpressure_and_cuda_errors_have_no_native_status() {
        for (status, expected) in [
            (2004, DeviceReadStatus::WouldBlock),
            (1002, DeviceReadStatus::DecodeFailed),
        ] {
            let failure = batch_submission_result(status, 0, false, &[0]).unwrap_err();
            let failure = classify_nvtiff_submission_error(failure);
            assert_eq!(failure.status(), expected);
            assert_eq!(failure.raw_backend_status(), None);
        }
    }
}
