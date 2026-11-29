// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Source/plan binding to shared nvTIFF slots, current CUDA context,
/// explicit caller stream and hard-capped callback resources.
pub struct NvTiffBatchPrepared {
    plan: Arc<NvTiffBatchPlan>,
    prepared: Option<NvTiffPrepared>,
    backend_prepare_time_ns: u64,
    admission: Option<Arc<PoolAdmission>>,
}

impl NvTiffBatchPrepared {
    unsafe fn new(
        plan: Arc<NvTiffBatchPlan>,
        stream: usize,
        options: NvTiffBatchPrepareOptions,
    ) -> Result<Self> {
        let started = Instant::now();
        let prepared = NvTiffPrepared::new_bounded(
            plan.native_dataset.path().to_string_lossy().as_ref(),
            stream,
            options.device_capacity_bytes,
            options.pinned_capacity_bytes,
            options.allocation_record_capacity,
        )?;
        if prepared.retained_dataset().info() != plan.native_dataset.info() {
            return Err(Error::Io(
                "native TIFF metadata changed between nvTIFF planning and preparation".into(),
            ));
        }
        Ok(Self {
            plan,
            prepared: Some(prepared),
            admission: None,
            backend_prepare_time_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
        })
    }

    unsafe fn new_resources(
        plan: Arc<NvTiffBatchPlan>,
        stream: usize,
        device_resource: MemoryResource,
        pinned_resource: MemoryResource,
    ) -> Result<Self> {
        let started = Instant::now();
        let prepared = NvTiffPrepared::new_resources(
            plan.native_dataset.path().to_string_lossy().as_ref(),
            stream,
            device_resource,
            pinned_resource,
        )?;
        if prepared.retained_dataset().info() != plan.native_dataset.info() {
            return Err(Error::Io(
                "native TIFF metadata changed between nvTIFF planning and preparation".into(),
            ));
        }
        Ok(Self {
            plan,
            prepared: Some(prepared),
            admission: None,
            backend_prepare_time_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
        })
    }

    pub(crate) fn attach_admission(&mut self, admission: &crate::MemoryAdmission) -> Result<()> {
        self.admission = Some(
            self.prepared
                .as_ref()
                .unwrap()
                .pool
                .as_ref()
                .unwrap()
                .attach_admission(admission)?,
        );
        Ok(())
    }

    pub fn plan(&self) -> &NvTiffBatchPlan {
        self.plan.as_ref()
    }

    pub fn context(&self) -> usize {
        self.prepared
            .as_ref()
            .map_or(0, |prepared| prepared.context)
    }

    pub fn stream(&self) -> usize {
        self.prepared.as_ref().map_or(0, |prepared| prepared.stream)
    }

    pub const fn backend_prepare_time_ns(&self) -> u64 {
        self.backend_prepare_time_ns
    }

    /// Validate the complete ordered destination array against the immutable
    /// plan, then submit exactly one support probe and one nvTIFF decode.
    ///
    /// # Safety
    /// Each destination must be an exclusively writable CUDA allocation in
    /// the preparation context. Allocations must remain alive until execution
    /// close; the caller stream until completion and prepared close.
    pub unsafe fn enqueue<'a>(
        &self,
        requests: Vec<NvTiffBatchRequest<'a>>,
    ) -> Result<NvTiffBatchExecution<'a>> {
        self.enqueue_reserved(requests, None)
            .map_err(|failure| failure.source)
    }

    pub(crate) unsafe fn enqueue_reserved<'a>(
        &self,
        requests: Vec<NvTiffBatchRequest<'a>>,
        claim: Option<crate::device_read::DeviceReadPoolSlotLease>,
    ) -> std::result::Result<NvTiffBatchExecution<'a>, NvTiffSubmissionError> {
        let prepared = self.prepared.as_ref().ok_or_else(|| {
            Error::InvalidArgument("prepared nvTIFF batch is already closed".into())
        })?;
        if requests.len() != self.plan.specifications.len() {
            return Err(Error::InvalidArgument(format!(
                "nvTIFF batch has {} requests but its plan requires {}",
                requests.len(),
                self.plan.specifications.len()
            ))
            .into());
        }
        for (index, (request, planned)) in
            requests.iter().zip(&self.plan.specifications).enumerate()
        {
            if request.specification() != *planned {
                return Err(Error::InvalidArgument(format!(
                    "nvTIFF batch request {index} does not match its immutable plan"
                ))
                .into());
            }
        }
        prepared.enqueue_batch_reserved(
            requests,
            self.plan.planning_time_ns,
            self.backend_prepare_time_ns,
            claim,
        )
    }

    /// Fallibly release the prepared owner under its captured CUDA context.
    /// Executions remain valid because each retains the native decoder state.
    /// Activation or cleanup failure leaves this object valid for retry;
    /// failure to restore the caller's prior context terminates the process.
    pub fn close(&mut self) -> Result<()> {
        let Some(prepared) = self.prepared.as_mut() else {
            return Ok(());
        };
        prepared.close()?;
        self.prepared = None;
        self.admission = None;
        Ok(())
    }

    pub const fn is_closed(&self) -> bool {
        self.prepared.is_none()
    }
}

impl Drop for NvTiffBatchPrepared {
    fn drop(&mut self) {
        let Some(prepared) = self.prepared.as_mut() else {
            return;
        };
        let Ok(guard) = crate::cuda::activate_context(prepared.context) else {
            std::process::abort();
        };
        if prepared.close().is_err() || guard.restore().is_err() {
            std::process::abort();
        }
        self.prepared = None;
    }
}
