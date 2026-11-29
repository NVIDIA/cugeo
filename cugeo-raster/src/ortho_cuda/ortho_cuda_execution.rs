// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl Event {
    fn new(context: usize) -> Result<Self> {
        Ok(Self {
            inner: cuda::CudaEvent::create(context, "create orthorectification completion event")?,
            complete: false,
        })
    }

    fn record(&mut self, stream: usize) -> Result<()> {
        self.inner
            .record(stream, "record orthorectification completion event")
    }

    fn query(&mut self) -> Result<bool> {
        if self.complete {
            return Ok(true);
        }
        self.complete = self
            .inner
            .query("query orthorectification completion event")?;
        Ok(self.complete)
    }

    fn wait(&mut self) -> Result<()> {
        if !self.complete {
            self.inner
                .wait("wait for orthorectification completion event")?;
            self.complete = true;
        }
        Ok(())
    }

    fn close_current(&mut self) -> Result<()> {
        if self.inner.is_closed() {
            return Ok(());
        }
        self.complete = true;
        self.inner.close_current(
            "wait for orthorectification completion event",
            "destroy orthorectification completion event",
        )
    }
}

impl OrthorectifyCudaExecution {
    /// Bytes copied device-to-host for the fixed final status result.
    pub const fn result_transfer_bytes() -> usize {
        size_of::<SampleStatusResult>()
    }

    /// Sampling route and byte accounting for this bound execution. The route
    /// is available at enqueue; transfer counters include only copies that
    /// have actually been scheduled and can therefore change during `query`
    /// or `wait`.
    pub const fn compute_receipt(&self) -> &ComputeReceipt {
        &self.compute_receipt
    }

    pub fn query(&mut self) -> Result<bool> {
        self.finish_sample(false)
    }

    pub fn wait(&mut self) -> Result<()> {
        self.finish_sample(true).map(|_| ())
    }

    /// Fallibly finish this execution under the caller's current CUDA context
    /// and materialize its host result.
    ///
    /// On a synchronization or destruction failure the execution retains its
    /// owners and the prepared lease remains closed, so callers may retry.
    pub fn close(&mut self) -> Result<()> {
        self.wait()
    }

    /// Drain and release this execution without materializing its optional
    /// host result. C/Python release paths use this boundary so discarding an
    /// unread execution does not schedule a device-to-host result copy.
    pub(crate) fn release_without_result(&mut self) -> Result<()> {
        if self.complete {
            return Ok(());
        }
        self.drain_sample()
    }

    /// Return the host-compatible final receipt after `query` reports true or
    /// `wait` succeeds. Counts come from a bounded device status reduction.
    pub fn result(&self) -> Result<OrthorectifyReceipt> {
        self.result.clone().ok_or_else(|| {
            Error::InvalidArgument("orthorectification sample result is not complete".into())
        })
    }

    fn finish_sample(&mut self, wait: bool) -> Result<bool> {
        if self.complete {
            return Ok(true);
        }
        let context = self.context()?;
        cuda::require_context(context)?;
        let event = self.result_event.as_mut().ok_or_else(|| {
            Error::Internal("pending orthorectification sample has no result event".into())
        })?;
        let completion = if wait {
            event.wait().map(|()| true)
        } else {
            event.query()
        };
        let complete = match completion {
            Ok(complete) => complete,
            Err(error) => {
                let _ = self.drain_sample();
                return Err(error);
            }
        };
        if !complete {
            return Ok(false);
        }

        if let Some(sampler) = self.sampler.as_mut() {
            if let Err(error) = sampler.wait() {
                let _ = self.drain_sample();
                return Err(error);
            }
        } else {
            return Err(Error::Internal(
                "pending orthorectification sample has no execution".into(),
            ));
        }
        let sample_result = match self.read_sample_result() {
            Ok(result) => result,
            Err(error) => {
                let _ = self.drain_sample();
                return Err(error);
            }
        };
        let receipt = match self.validate_sample_result(sample_result) {
            Ok(receipt) => receipt,
            Err(error) => {
                let _ = self.drain_sample();
                return Err(error);
            }
        };
        if let Some(event) = self.result_event.as_mut() {
            event.close_current()?;
        }
        if let Some(sampler) = self.sampler.as_mut() {
            sampler.close_current()?;
        }
        self.sample_result = Some(sample_result);
        self.result = Some(receipt);
        self.result_event.take();
        self.sampler.take();
        self.finish_geometry_owner(GeometryState::Complete);
        Ok(true)
    }

    fn context(&self) -> Result<usize> {
        self.geometry
            .as_ref()
            .ok_or_else(|| Error::Internal("CUDA sample lost its geometry owner".into()))
            .map(|geometry| geometry.borrow().prepared.context)
    }

    fn read_sample_result(&mut self) -> Result<SampleStatusResult> {
        let (device, stream) = {
            let geometry = self
                .geometry
                .as_ref()
                .ok_or_else(|| Error::Internal("CUDA sample lost its geometry owner".into()))?
                .borrow();
            (
                offset_const_pointer::<c_void>(geometry.scratch, geometry.layout.result_offset)?,
                geometry.stream,
            )
        };
        let mut result = SampleStatusResult {
            abi_size: 0,
            flags: 0,
            status_counts: [0; 6],
            reserved: 0,
        };
        cuda::check(
            unsafe {
                cudaMemcpyAsync(
                    ptr::from_mut(&mut result).cast(),
                    device,
                    size_of::<SampleStatusResult>(),
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream as *mut c_void,
                )
            },
            "read final orthorectification status result",
        )?;
        // The runtime has now accepted this exact copy. Record it before the
        // completion boundary so a later synchronization error cannot erase a
        // transfer that was already scheduled.
        self.compute_receipt.device_to_host_transfer_bytes = Self::result_transfer_bytes();
        cuda::check(
            unsafe { cuda::synchronize(stream as *mut c_void) },
            "complete final orthorectification status result copy",
        )?;
        Ok(result)
    }

    fn validate_sample_result(&self, result: SampleStatusResult) -> Result<OrthorectifyReceipt> {
        let geometry = self
            .geometry
            .as_ref()
            .ok_or_else(|| Error::Internal("CUDA sample lost its geometry owner".into()))?
            .borrow();
        validate_sample_status_result(result, geometry.result()?, geometry.layout.pixels)
    }

    fn finish_geometry_owner(&mut self, state: GeometryState) {
        let Some(geometry) = self.geometry.as_ref() else {
            self.complete = true;
            return;
        };
        let mut geometry = geometry.borrow_mut();
        geometry.state = state;
        geometry.prepared.busy.set(false);
        self.complete = true;
    }

    /// Drain every same-stream dependency. The prepared lease is reopened only
    /// when all synchronization succeeds under the stored context.
    fn drain_sample(&mut self) -> Result<()> {
        let context = self.context()?;
        let guard = cuda::activate_context(context)?;
        let drained = self.drain_sample_current();
        let restored = guard.restore();
        match (drained, restored) {
            (_, Err(error)) => Err(error),
            (result, Ok(())) => result,
        }
    }

    fn drain_sample_current(&mut self) -> Result<()> {
        if self.complete {
            return Ok(());
        }
        let context = self.context()?;
        cuda::require_context(context)?;
        if let Some(event) = self.result_event.as_mut() {
            event.wait()?;
        }
        if let Some(sampler) = self.sampler.as_mut() {
            sampler.wait()?;
        }
        let stream = match self.geometry.as_ref() {
            Some(geometry) => geometry.borrow().stream,
            None => {
                return Err(Error::Internal(
                    "CUDA sample lost its geometry owner".into(),
                ))
            }
        };
        cuda::check(
            unsafe { cuda::synchronize(stream as *mut c_void) },
            "drain final orthorectification stream",
        )?;
        if let Some(event) = self.result_event.as_mut() {
            event.close_current()?;
        }
        if let Some(sampler) = self.sampler.as_mut() {
            sampler.close_current()?;
        }
        self.result_event.take();
        self.sampler.take();
        self.finish_geometry_owner(GeometryState::Failed);
        Ok(())
    }
}

impl Drop for OrthorectifyCudaExecution {
    fn drop(&mut self) {
        if self.complete {
            return;
        }
        let Ok(context) = self.context() else {
            std::process::abort();
        };
        let Ok(guard) = cuda::activate_context(context) else {
            std::process::abort();
        };
        if self.drain_sample_current().is_err() || guard.restore().is_err() {
            std::process::abort();
        }
    }
}
