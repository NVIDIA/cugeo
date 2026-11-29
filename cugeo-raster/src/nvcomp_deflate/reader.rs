// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct PendingData {
    plan: Plan,
    host_tile_results: usize,
    host_request_results: usize,
    host_read_ns: u64,
    host_prepare_ns: u64,
    upload_bytes: usize,
    pinned_results_bytes: usize,
    temp_bytes: usize,
    total_start: Instant,
}

struct BankPool {
    banks: [Option<DeflateTiffBank>; 2],
    pinned: [usize; 2],
    device: [usize; 2],
}

/// Two reusable staging banks bound to one explicit CUDA stream.
pub struct DeflateTiffReader {
    binding: Arc<crate::cuda::StreamBinding>,
    pool: Arc<Mutex<BankPool>>,
    context: usize,
    options: DeflateTiffReaderOptions,
    input_alignment: usize,
}

/// In-flight device work retaining its bank independently of reader closure.
pub struct DeflateTiffPending {
    pool: Arc<Mutex<BankPool>>,
    bank: Option<DeflateTiffBank>,
    index: usize,
    data: PendingData,
    receipt: Option<DeflateTiffReceipt>,
}

impl DeflateTiffReader {
    /// Create a reader in the current context.
    ///
    /// Fails with [`Error::InvalidArgument`] when a supplied memory resource
    /// is closed, has the wrong residency, is bound to another context or
    /// device, or guarantees too weak an alignment.
    ///
    /// # Safety
    /// The stream must be valid in the current CUDA context and remain valid
    /// until the reader and its last pending execution are released. Default
    /// tokens are admitted through an ordered managed stream.
    pub unsafe fn new(mut options: DeflateTiffReaderOptions) -> Result<Self> {
        let context = crate::cuda::current_context()?;
        let binding = Arc::new(crate::cuda::StreamBinding::new(context, options.stream)?);
        options.stream = binding.raw();
        let first = unsafe { DeflateTiffBank::new(options.clone(), Arc::clone(&binding)) }?;
        let second = unsafe { DeflateTiffBank::new(options.clone(), Arc::clone(&binding)) }?;
        Ok(Self {
            binding,
            context: first.context,
            input_alignment: first.input_alignment,
            options,
            pool: Arc::new(Mutex::new(BankPool {
                banks: [Some(first), Some(second)],
                pinned: [0; 2],
                device: [0; 2],
            })),
        })
    }

    pub fn stream(&self) -> usize {
        self.binding.selected()
    }
    pub const fn input_alignment(&self) -> usize {
        self.input_alignment
    }
    pub fn pinned_capacity_bytes(&self) -> usize {
        self.pool
            .lock()
            .unwrap_or_else(|_| std::process::abort())
            .pinned
            .iter()
            .sum()
    }
    pub fn device_capacity_bytes(&self) -> usize {
        self.pool
            .lock()
            .unwrap_or_else(|_| std::process::abort())
            .device
            .iter()
            .sum()
    }

    /// Submit a batch without waiting for device completion.
    ///
    /// Fails with [`Error::ResourceLimit`] before any file read or destination
    /// write when a byte cap, or a memory resource's capacity, cannot hold
    /// the batch's retained scratch.
    ///
    /// # Safety
    /// Destinations and the stream must outlive successful pending close. No
    /// destination may alias another pending batch or be accessed while pending.
    pub unsafe fn submit_many(
        &mut self,
        requests: &mut [DeflateTiffRequest<'_, '_>],
    ) -> Result<DeflateTiffPending> {
        crate::cuda::with_context(self.context, || {
            let submission = self.binding.submission()?;
            let mut pool = self
                .pool
                .lock()
                .map_err(|_| Error::Internal("Deflate bank pool poisoned".into()))?;
            let index = pool.banks.iter().position(Option::is_some).ok_or_else(|| {
                Error::InvalidArgument("Deflate reader already has two pending batches".into())
            })?;
            let mut bank = pool.banks[index].take().unwrap();
            bank.options.max_pinned_bytes = self
                .options
                .max_pinned_bytes
                .map(|cap| cap.saturating_sub(pool.pinned[1 - index]));
            bank.options.max_device_bytes = self
                .options
                .max_device_bytes
                .map(|cap| cap.saturating_sub(pool.device[1 - index]));
            let outcome = bank.submit_current(requests);
            pool.pinned[index] = bank.pinned_capacity_bytes();
            pool.device[index] = bank.device_capacity_bytes();
            match outcome {
                Ok(data) => {
                    let pending = DeflateTiffPending {
                        pool: Arc::clone(&self.pool),
                        bank: Some(bank),
                        index,
                        data,
                        receipt: None,
                    };
                    drop(pool);
                    submission.finish()?;
                    Ok(pending)
                }
                Err(error) => {
                    pool.banks[index] = Some(bank);
                    Err(error)
                }
            }
        })
    }

    pub fn read_many(
        &mut self,
        requests: &mut [DeflateTiffRequest<'_, '_>],
    ) -> Result<DeflateTiffReceipt> {
        let mut pending = unsafe { self.submit_many(requests) }?;
        let receipt = pending.complete()?.clone();
        pending.close()?;
        Ok(receipt)
    }
}

impl DeflateTiffPending {
    pub fn request_count(&self) -> usize {
        self.data.plan.requests.len()
    }

    pub fn query(&mut self) -> Result<bool> {
        if self.receipt.is_some() {
            return Ok(true);
        }
        let bank = self
            .bank
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("Deflate batch is closed".into()))?;
        crate::cuda::with_context(bank.context, || {
            match unsafe { cudaEventQuery(bank.finished) } {
                0 => Ok(true),
                CUDA_ERROR_NOT_READY => Ok(false),
                status => Err(Error::Cuda(format!(
                    "Deflate batch query failed with {status}"
                ))),
            }
        })
    }

    pub fn complete(&mut self) -> Result<&DeflateTiffReceipt> {
        if self.receipt.is_none() {
            let bank = self
                .bank
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("Deflate batch is closed".into()))?;
            let receipt = crate::cuda::with_context(bank.context, || {
                let status = unsafe { cudaEventSynchronize(bank.finished) };
                if status != 0 {
                    return Err(Error::Cuda(format!(
                        "Deflate batch wait failed with {status}"
                    )));
                }
                bank.in_flight = false;
                bank.receipt(&self.data)
            })?;
            let mut receipt = receipt;
            receipt.bank_index = self.index;
            let pool = self
                .pool
                .lock()
                .map_err(|_| Error::Internal("Deflate bank pool poisoned".into()))?;
            receipt.pinned_capacity_bytes = pool.pinned.iter().sum();
            receipt.device_capacity_bytes = pool.device.iter().sum();
            self.receipt = Some(receipt);
        }
        Ok(self.receipt.as_ref().unwrap())
    }

    pub fn close(&mut self) -> Result<()> {
        if self.bank.is_none() {
            return Ok(());
        }
        self.complete()?;
        let mut pool = self
            .pool
            .lock()
            .map_err(|_| Error::Internal("Deflate bank pool poisoned".into()))?;
        pool.banks[self.index] = self.bank.take();
        Ok(())
    }
}

impl Drop for DeflateTiffPending {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}
