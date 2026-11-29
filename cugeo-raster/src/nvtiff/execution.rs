// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub struct NvTiffBatchExecution<'a> {
    // Drop the native execution before releasing the destination borrows and
    // native metadata owner retained by the fields below.
    decode: NvTiffDecode,
    requests: Vec<NvTiffBatchRequest<'a>>,
    native_dataset: Arc<Dataset>,
    external_resources: Option<(MemoryResource, MemoryResource)>,
    external_resource_snapshot: ExternalResourceSnapshot,
    submitted_at: Instant,
    receipt: NvTiffBatchReceipt,
}

#[derive(Default)]
struct ExternalResourceSnapshot {
    value: Option<(MemoryResourceInfo, MemoryResourceInfo)>,
}

impl ExternalResourceSnapshot {
    const fn get(&self) -> Option<(MemoryResourceInfo, MemoryResourceInfo)> {
        self.value
    }

    const fn is_frozen(&self) -> bool {
        self.value.is_some()
    }

    fn freeze(&mut self, value: (MemoryResourceInfo, MemoryResourceInfo)) {
        if self.value.is_none() {
            self.value = Some(value);
        }
    }
}

impl NvTiffBatchExecution<'_> {
    pub fn receipt(&self) -> &NvTiffBatchReceipt {
        &self.receipt
    }

    pub fn requests(&self) -> &[NvTiffBatchRequest<'_>] {
        &self.requests
    }

    pub fn native_metadata(&self) -> &DatasetInfo {
        self.native_dataset.info()
    }

    pub(crate) fn memory_resource_info(
        &self,
    ) -> Result<Option<(MemoryResourceInfo, MemoryResourceInfo)>> {
        if let Some(snapshot) = self.external_resource_snapshot.get() {
            return Ok(Some(snapshot));
        }
        self.external_resources
            .as_ref()
            .map(|(device, pinned)| Ok((device.info()?, pinned.info()?)))
            .transpose()
    }

    pub fn query(&mut self) -> Result<bool> {
        if self.decode.handle.is_null() || self.receipt.device_complete {
            return Ok(true);
        }
        match self.decode.query() {
            Ok(complete) => {
                if complete {
                    self.refresh_allocator()?;
                    self.mark(NvTiffBatchRequestStatus::Completed);
                }
                Ok(complete)
            }
            Err(error) => {
                if matches!(&error, Error::Cuda(_)) {
                    self.mark(NvTiffBatchRequestStatus::DecodeFailed);
                }
                Err(error)
            }
        }
    }

    pub fn wait(&mut self) -> Result<()> {
        if self.decode.handle.is_null() || self.receipt.device_complete {
            return Ok(());
        }
        match self.decode.wait() {
            Ok(()) => {
                self.refresh_allocator()?;
                self.mark(NvTiffBatchRequestStatus::Completed);
                Ok(())
            }
            Err(error) => {
                if matches!(&error, Error::Cuda(_)) {
                    self.mark(NvTiffBatchRequestStatus::DecodeFailed);
                }
                Err(error)
            }
        }
    }

    /// Fallibly completes and destroys the native execution. Any context,
    /// completion, or event-destruction failure leaves the handle and every
    /// retained owner intact so the caller can restore the context and retry.
    pub fn close(&mut self) -> Result<()> {
        if self.decode.handle.is_null() {
            return Ok(());
        }
        self.wait()?;
        self.decode.close()
    }

    fn mark(&mut self, status: NvTiffBatchRequestStatus) {
        self.receipt.device_complete = status == NvTiffBatchRequestStatus::Completed;
        if self.receipt.device_complete && self.receipt.enqueue_to_wait_time_ns.is_none() {
            self.receipt.enqueue_to_wait_time_ns = Some(
                self.submitted_at
                    .elapsed()
                    .as_nanos()
                    .min(u128::from(u64::MAX)) as u64,
            );
        }
        for result in &mut self.receipt.results {
            result.status = status;
        }
    }

    fn refresh_allocator(&mut self) -> Result<()> {
        let stats = decode_allocator_stats(self.decode.handle)?;
        if stats.bounded != 1
            || stats.context != self.receipt.context as u64
            || stats.stream != self.receipt.allocator.stream
            || stats.device_ordinal != self.receipt.allocator.device_ordinal
            || stats.generation != self.receipt.allocator.execution_generation
            || stats.active_generation != 0
            || stats.completion_snapshot != 1
        {
            return Err(Error::Internal(
                "nvTIFF allocator identity changed during execution".into(),
            ));
        }
        self.receipt.allocator.update_completion(stats);
        if !self.external_resource_snapshot.is_frozen() {
            if let Some((device, pinned)) = &self.external_resources {
                let snapshot = (device.info()?, pinned.info()?);
                self.external_resource_snapshot.freeze(snapshot);
            }
        }
        Ok(())
    }
}

impl Drop for NvTiffBatchExecution<'_> {
    fn drop(&mut self) {
        if self.decode.handle.is_null() {
            return;
        }
        if self.close().is_err() {
            // Unlike the raw-pointer scalar API, this safe Rust owner ends
            // exclusive destination borrows when Drop returns. If completion
            // cannot be proven, returning would let the caller reclaim memory
            // still reachable by nvTIFF. Match the CUDA layout-copy precedent
            // and abort rather than permit that use-after-free boundary.
            std::process::abort();
        }
        // Rust drops fields in declaration order after this method: the now
        // null native handle, then request/destination borrows, native Dataset
        // metadata, and finally the receipt. Native close has already waited,
        // destroyed the event, released the decoder lease, and deleted all
        // retained region/output descriptors before any Rust owner is freed.
    }
}

pub(crate) fn validate_external_resources(
    device_resource: &MemoryResource,
    pinned_resource: &MemoryResource,
) -> Result<(MemoryResourceInfo, MemoryResourceInfo)> {
    MemoryResource::require_pair_binding(
        "nvTIFF",
        device_resource,
        pinned_resource,
        current_context()?,
    )
}
