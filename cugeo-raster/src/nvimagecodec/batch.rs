// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(dead_code)]
impl NvImageCodecBatchDecode<'_> {
    pub(crate) fn receipt(&self) -> &NvImageCodecBatchReceipt {
        &self.receipt
    }

    pub(crate) fn requests(&self) -> &[NvImageCodecBatchRequest<'_>] {
        &self.requests
    }

    pub(crate) fn native_metadata(&self) -> &DatasetInfo {
        self.prepared.native_dataset.info()
    }

    pub(crate) const fn stream(&self) -> usize {
        self.stream
    }

    pub(crate) fn query(&mut self) -> Result<bool> {
        crate::cuda::require_context(self.context)?;
        let mut complete = 0;
        let status = unsafe {
            cugeo_raster_nvimagecodec_batch_decode_query_impl(self.handle, &mut complete)
        };
        if status != 0 {
            self.receipt.mark_device_completion_failed();
            return Err(Error::Cuda(format!(
                "query nvImageCodec batch failed with CUDA status {status}"
            )));
        }
        if complete != 0 {
            self.receipt.device_complete = true;
        }
        Ok(complete != 0)
    }

    pub(crate) fn wait(&mut self) -> Result<()> {
        crate::cuda::require_context(self.context)?;
        let status = unsafe { cugeo_raster_nvimagecodec_batch_decode_wait_impl(self.handle) };
        if status != 0 {
            self.receipt.mark_device_completion_failed();
            return Err(Error::Cuda(format!(
                "wait for nvImageCodec batch failed with CUDA status {status}"
            )));
        }
        self.receipt.device_complete = true;
        let completion = self.refresh_processing_statuses();
        if !self.receipt.enqueue_to_wait_time_known {
            self.receipt.enqueue_to_wait_time_ns =
                self.submission_completed_at
                    .elapsed()
                    .as_nanos()
                    .min(u128::from(u64::MAX)) as u64;
            self.receipt.enqueue_to_wait_time_known = true;
        }
        completion
    }

    /// Fallibly completes and destroys the execution. A CUDA close failure
    /// retains the native handle and all borrowed destinations for retry.
    pub(crate) fn close(&mut self) -> Result<()> {
        crate::cuda::require_context(self.context)?;
        let completion = self.wait();
        let status = unsafe { cugeo_raster_nvimagecodec_batch_decode_close_impl(self.handle) };
        if status != 0 {
            if status >= NVIMAGECODEC_CLOSE_STATUS_BASE {
                return Err(Error::Io(format!(
                    "close nvImageCodec batch failed while observing the retained future with nvImageCodec status {}",
                    status - NVIMAGECODEC_CLOSE_STATUS_BASE
                )));
            }
            return Err(Error::Cuda(format!(
                "close nvImageCodec batch failed with CUDA status {status}"
            )));
        }
        self.handle = std::ptr::null_mut();
        completion
    }

    fn refresh_processing_statuses(&mut self) -> Result<()> {
        if !self.processing_statuses_observed {
            let mut statuses = Vec::new();
            statuses
                .try_reserve_exact(self.receipt.results.len())
                .map_err(|_| {
                    Error::ResourceLimit("nvImageCodec processing-status array is too large".into())
                })?;
            statuses.resize(self.receipt.results.len(), 0_u32);
            let mut count = statuses.len();
            let status = unsafe {
                cugeo_raster_nvimagecodec_batch_processing_statuses_impl(
                    self.handle,
                    statuses.as_mut_ptr(),
                    &mut count,
                )
            };
            if status != 0 || count != statuses.len() {
                self.receipt.mark_processing_status_unavailable();
                return Err(Error::Io(format!(
                    "nvImageCodec batch completion returned API status {status}, status count {count}, expected {}",
                    statuses.len()
                )));
            }
            for (result, processing_status) in self.receipt.results.iter_mut().zip(statuses) {
                result.processing_status = Some(processing_status);
                result.status = if processing_status == 1 {
                    NvImageCodecBatchRequestStatus::Completed
                } else {
                    NvImageCodecBatchRequestStatus::DecodeFailed
                };
            }
            self.processing_statuses_observed = true;
            self.receipt.processing_status_observation =
                NvImageCodecProcessingStatusObservation::Observed;
        }
        let failures = self
            .receipt
            .results
            .iter()
            .filter(|result| result.processing_status != Some(1))
            .map(|result| {
                format!(
                    "{}=0x{:x}",
                    result.request_index,
                    result.processing_status.unwrap_or(0)
                )
            })
            .collect::<Vec<_>>();
        if failures.is_empty() {
            Ok(())
        } else {
            Err(Error::Io(format!(
                "nvImageCodec batch processing failures: {}",
                failures.join(",")
            )))
        }
    }
}

impl Drop for NvImageCodecBatchDecode<'_> {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        let Ok(guard) = crate::cuda::activate_context(self.context) else {
            // Returning would end exclusive destination borrows while codec
            // work could still reach them.
            std::process::abort();
        };
        let status = unsafe { cugeo_raster_nvimagecodec_batch_decode_close_impl(self.handle) };
        if status != 0 {
            std::process::abort();
        }
        self.handle = std::ptr::null_mut();
        if guard.restore().is_err() {
            std::process::abort();
        }
    }
}

impl Drop for NvImageCodecPrepared {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        let Ok(guard) = crate::cuda::activate_context(self.context) else {
            std::process::abort();
        };
        unsafe { cugeo_raster_nvimagecodec_prepared_release_impl(self.handle) };
        self.handle = std::ptr::null_mut();
        if guard.restore().is_err() {
            std::process::abort();
        }
    }
}
