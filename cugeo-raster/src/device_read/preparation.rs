// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

enum DeviceReadPreparedBackend {
    #[cfg(feature = "nvtiff")]
    NvTiff(crate::nvtiff::NvTiffBatchPrepared),
    #[cfg(not(feature = "nvtiff"))]
    #[allow(dead_code)]
    Unavailable,
}

/// Prepared generic device-read owner. One prepared decoder accepts one
/// in-flight execution; use distinct prepared objects for concurrency.
pub struct DeviceReadPrepared {
    plan: Arc<DeviceReadPlan>,
    backend: Option<DeviceReadPreparedBackend>,
    device_resource: MemoryResource,
    pinned_resource: MemoryResource,
    admission_bytes: usize,
    admission_alignment: usize,
}

impl DeviceReadPrepared {
    pub fn plan(&self) -> &DeviceReadPlan {
        self.plan.as_ref()
    }

    pub fn context(&self) -> usize {
        match self.backend.as_ref() {
            #[cfg(feature = "nvtiff")]
            Some(DeviceReadPreparedBackend::NvTiff(prepared)) => prepared.context(),
            #[cfg(not(feature = "nvtiff"))]
            Some(DeviceReadPreparedBackend::Unavailable) => 0,
            None => 0,
        }
    }

    pub fn stream(&self) -> usize {
        match self.backend.as_ref() {
            #[cfg(feature = "nvtiff")]
            Some(DeviceReadPreparedBackend::NvTiff(prepared)) => prepared.stream(),
            #[cfg(not(feature = "nvtiff"))]
            Some(DeviceReadPreparedBackend::Unavailable) => 0,
            None => 0,
        }
    }

    pub fn memory_resource_info(&self) -> Result<(MemoryResourceInfo, MemoryResourceInfo)> {
        Ok((self.device_resource.info()?, self.pinned_resource.info()?))
    }

    pub const fn admission_bytes(&self) -> usize {
        self.admission_bytes
    }

    pub const fn admission_alignment_bytes(&self) -> usize {
        self.admission_alignment
    }

    pub fn backend_prepare_time_ns(&self) -> u64 {
        match self.backend.as_ref() {
            #[cfg(feature = "nvtiff")]
            Some(DeviceReadPreparedBackend::NvTiff(prepared)) => prepared.backend_prepare_time_ns(),
            #[cfg(not(feature = "nvtiff"))]
            Some(DeviceReadPreparedBackend::Unavailable) | None => 0,
            #[cfg(feature = "nvtiff")]
            None => 0,
        }
    }

    /// Submit the complete ordered request array through the selected backend.
    ///
    /// # Safety
    /// Request destinations must remain valid in this object's CUDA context
    /// until the returned execution is successfully closed and dropped.
    pub unsafe fn enqueue<'a>(
        &self,
        requests: Vec<DeviceReadRequest<'a>>,
    ) -> std::result::Result<DeviceReadExecution<'a>, DeviceReadSubmissionError> {
        self.enqueue_reserved(requests, None)
    }

    unsafe fn enqueue_reserved<'a>(
        &self,
        requests: Vec<DeviceReadRequest<'a>>,
        claim: Option<DeviceReadPoolSlotLease>,
    ) -> std::result::Result<DeviceReadExecution<'a>, DeviceReadSubmissionError> {
        let started = Instant::now();
        #[cfg(not(feature = "nvtiff"))]
        let _ = &requests;
        if let Err(error) = validate_request_array(&requests, self.plan.specifications()) {
            return Err(classify_submission_error(self.plan.backend_policy, error));
        }
        #[cfg(feature = "nvtiff")]
        let resource_failures_before =
            resource_failure_counters(&self.device_resource, &self.pinned_resource).ok();
        let result = match self.backend.as_ref() {
            #[cfg(feature = "nvtiff")]
            Some(DeviceReadPreparedBackend::NvTiff(prepared)) => prepared
                .enqueue_reserved(requests, claim)
                .map(DeviceReadExecutionBackend::NvTiff)
                .map_err(classify_nvtiff_submission_error),
            #[cfg(not(feature = "nvtiff"))]
            Some(DeviceReadPreparedBackend::Unavailable) => Err(classify_submission_error(
                self.plan.backend_policy,
                Error::Unsupported("device-read backend is unavailable".into()),
            )),
            None => Err(classify_submission_error(
                self.plan.backend_policy,
                Error::InvalidArgument("prepared device-read owner is already closed".into()),
            )),
        };
        match result {
            Ok(backend) => Ok(DeviceReadExecution {
                operation_id: OnceLock::new(),
                backend,
                admission_bytes: self.admission_bytes,
                admission_alignment: self.admission_alignment,
                host_submission_time_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX))
                    as u64,
                pool_selection: None,
            }),
            Err(error) => {
                let submission = error;
                #[cfg(feature = "nvtiff")]
                let mut submission = submission;
                #[cfg(feature = "nvtiff")]
                if resource_failures_before
                    .zip(
                        resource_failure_counters(&self.device_resource, &self.pinned_resource)
                            .ok(),
                    )
                    .is_some_and(|(before, after)| after.rejection_grew_since(before))
                {
                    submission.status = DeviceReadStatus::CapacityExhausted;
                }
                Err(submission)
            }
        }
    }

    /// Fallibly release the prepared backend under its captured CUDA context.
    /// Activation or cleanup failure leaves this owner valid for retry;
    /// failure to restore the caller's prior context terminates the process.
    pub fn close(&mut self) -> Result<()> {
        let Some(backend) = self.backend.as_mut() else {
            return Ok(());
        };
        match backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadPreparedBackend::NvTiff(prepared) => prepared.close()?,
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadPreparedBackend::Unavailable => {}
        }
        self.backend = None;
        Ok(())
    }

    pub const fn is_closed(&self) -> bool {
        self.backend.is_none()
    }
}
