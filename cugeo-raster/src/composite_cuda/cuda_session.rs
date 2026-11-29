// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl CudaSession {
    pub const fn state(&self) -> CudaSessionState {
        self.lifecycle
    }

    pub fn tile(&self) -> CompositeTile {
        self.lease
            .as_ref()
            .expect("an unreleased session retains its lease")
            .tile
    }

    pub const fn current_pass(&self) -> usize {
        self.current_pass
    }

    pub const fn accumulated_candidates(&self) -> usize {
        self.candidates_this_pass
    }

    pub const fn candidate_submissions(&self) -> u64 {
        self.candidate_submissions
    }

    /// Additive layout/route/resource receipt. Stable v1 status records remain
    /// unchanged.
    pub fn dispatch_receipt(&self) -> CompositeDispatchReceipt {
        self.dispatch_receipt.clone()
    }

    /// Number of passes that reached a pass boundary. The final pass becomes
    /// complete only after finalization was successfully enqueued.
    pub const fn completed_passes(&self) -> usize {
        if matches!(self.lifecycle, CudaSessionState::Finalized) {
            self.current_pass + 1
        } else {
            self.current_pass
        }
    }

    pub fn state_extent(&self) -> usize {
        self.lease_ref().state_extent
    }

    pub fn required_passes(&self) -> usize {
        self.prepared().inner.plan.reducer().pass_count()
    }

    pub fn stream(&self) -> usize {
        self.lease_ref().binding.selected()
    }

    /// Enqueues one candidate after validating all host-visible metadata.
    ///
    /// # Safety
    ///
    /// The candidate device allocations must obey [`CudaCandidate`]'s safety
    /// contract and remain live until this stream has consumed them.
    pub unsafe fn accumulate(&mut self, candidate: &CudaCandidate) -> Result<()> {
        self.require_accumulating("accumulate")?;
        let binding = Arc::clone(&self.lease_ref().binding);
        let submission = binding.submission()?;
        self.accumulate_routed(candidate, false)?;
        submission.finish()
    }

    #[cfg(test)]
    unsafe fn accumulate_generic_reference(&mut self, candidate: &CudaCandidate) -> Result<()> {
        self.accumulate_routed(candidate, true)
    }

    unsafe fn accumulate_routed(
        &mut self,
        candidate: &CudaCandidate,
        force_generic_reference: bool,
    ) -> Result<()> {
        self.require_accumulating("accumulate")?;
        self.require_context()?;
        let (native, signature) = self.validate_candidate(candidate)?;
        let source_layout = self.candidate_layout(candidate)?;
        let program = self.prepared().inner.program;
        let bands = self.prepared().inner.plan.candidate().bands;
        let mut source_route = cuda_route_for_layout(
            source_layout.layout,
            source_specialization_supported(program, bands),
        );
        if force_generic_reference {
            source_route = generic_cuda_route(source_layout.layout);
        }
        let mut next_dispatch = self.dispatch_receipt_after_source(
            source_layout,
            source_route,
            self.prepared().inner.program.converts_candidate_to_f64(),
            candidate.validity.is_null()
                && candidate.status.is_null()
                && self.prepared().inner.plan.candidate().dtype != DataType::F32,
        )?;
        self.validate_order(candidate.provenance)?;
        let digest = if self.required_passes() > 1 {
            candidate.replay_digest.ok_or_else(|| {
                Error::InvalidArgument(
                    "multipass CUDA candidates require a caller-recomputed replay digest".into(),
                )
            })?
        } else {
            candidate.replay_digest.unwrap_or([0; 4])
        };
        let token = ReplayToken {
            provenance: candidate.provenance,
            signature,
            digest,
        };
        self.validate_replay(token)?;
        let next_candidates_this_pass = self
            .candidates_this_pass
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("candidate count overflows size_t".into()))?;
        let next_candidate_submissions =
            self.candidate_submissions.checked_add(1).ok_or_else(|| {
                Error::ResourceLimit("candidate submission count overflows uint64".into())
            })?;
        self.seen_scene_ids.try_reserve(1).map_err(|_| {
            Error::ResourceLimit("CUDA scene-order ledger allocation failed".into())
        })?;
        if self.current_pass == 0 {
            self.replay
                .try_reserve(1)
                .map_err(|_| Error::ResourceLimit("CUDA replay ledger allocation failed".into()))?;
        }

        let enqueue_started = Instant::now();
        if !candidate.status.is_null() {
            if let Err(error) = self.enqueue_status_validation(candidate.status) {
                self.lifecycle = CudaSessionState::Failed;
                return Err(error);
            }
        }

        let lease = self.lease_ref();
        let plan = &lease.prepared.inner.plan;
        let program = lease.prepared.inner.program;
        let launch = match program {
            Program::Accumulate {
                reducer,
                ties,
                qa_direction,
                score_direction,
                metric_direction,
                target_timestamp,
                ..
            } => {
                let params = AccumulateParams {
                    state: self.state,
                    candidate: native,
                    width: lease.tile.width,
                    height: lease.tile.height,
                    bands: plan.reducer().bands(),
                    dtype: plan.reducer().dtype() as u32,
                    reducer,
                    time_tie: time_tie(ties.time),
                    ordinal_tie: ordinal_tie(ties.ordinal),
                    qa_direction: direction(qa_direction),
                    score_direction: direction(score_direction),
                    metric_direction: direction(metric_direction),
                    has_target_timestamp: u32::from(target_timestamp.is_some()),
                    dispatch: kernel_dispatch(source_route),
                    target_timestamp: target_timestamp.unwrap_or_default(),
                    validation_error: lease.validation_error as *const u32,
                };
                cugeo_raster_composite_cuda_accumulate(&params, lease.stream)
            }
            Program::Radix { quantile, .. } => {
                let params = self.radix_params(native, quantile)?;
                cugeo_raster_composite_cuda_radix_histogram(&params, lease.stream)
            }
            Program::Medoid { ties, .. } if self.current_pass == 0 => {
                // Medoid pass zero is sum accumulation. The retained `mean`
                // pointer names the later medoid center, but moments dispatch
                // interprets a non-null mean as Welford state and therefore
                // requires M2. Hide the center only from this pass-zero call;
                // begin_medoid_selection receives the complete state.
                let mut sum_state = self.state;
                sum_state.mean = ptr::null_mut();
                let params = AccumulateParams {
                    state: sum_state,
                    candidate: native,
                    width: lease.tile.width,
                    height: lease.tile.height,
                    bands: plan.reducer().bands(),
                    dtype: plan.reducer().dtype() as u32,
                    reducer: CUDA_REDUCER_MOMENTS,
                    time_tie: time_tie(ties.time),
                    ordinal_tie: ordinal_tie(ties.ordinal),
                    qa_direction: direction(KeyDirection::Minimize),
                    score_direction: direction(KeyDirection::Minimize),
                    metric_direction: direction(KeyDirection::Minimize),
                    has_target_timestamp: 0,
                    dispatch: kernel_dispatch(source_route),
                    target_timestamp: 0,
                    validation_error: lease.validation_error as *const u32,
                };
                cugeo_raster_composite_cuda_accumulate(&params, lease.stream)
            }
            Program::Medoid { ties, .. } => {
                let params = MedoidParams {
                    state: self.state,
                    candidate: native,
                    width: lease.tile.width,
                    height: lease.tile.height,
                    bands: plan.reducer().bands(),
                    dtype: plan.reducer().dtype() as u32,
                    time_tie: time_tie(ties.time),
                    ordinal_tie: ordinal_tie(ties.ordinal),
                    dispatch: kernel_dispatch(source_route),
                    validation_error: lease.validation_error as *const u32,
                };
                cugeo_raster_composite_cuda_medoid_accumulate(&params, lease.stream)
            }
        };
        if let Err(error) = cuda::check(launch, "accumulate composite candidate") {
            self.lifecycle = CudaSessionState::Failed;
            return Err(error);
        }

        self.commit_order(candidate.provenance);
        self.commit_replay(token);
        self.candidates_this_pass = next_candidates_this_pass;
        self.candidate_submissions = next_candidate_submissions;
        next_dispatch.enqueue_time_ns = next_dispatch
            .enqueue_time_ns
            .saturating_add(duration_ns(enqueue_started.elapsed()));
        self.dispatch_receipt = next_dispatch;
        Ok(())
    }

    /// Completes the current reducer pass and begins its replay pass.
    ///
    /// # Safety
    ///
    /// The caller-owned session state and stream supplied to `begin` must
    /// remain live and belong to the current prepared context.
    pub unsafe fn next_pass(&mut self) -> Result<()> {
        self.require_accumulating("advance pass")?;
        let binding = Arc::clone(&self.lease_ref().binding);
        let submission = binding.submission()?;
        self.next_pass_current()?;
        submission.finish()
    }

    unsafe fn next_pass_current(&mut self) -> Result<()> {
        self.require_accumulating("advance pass")?;
        self.require_context()?;
        if self.current_pass + 1 >= self.required_passes() {
            return Err(Error::InvalidArgument(
                "composite reducer has no next CUDA pass".into(),
            ));
        }
        self.validate_pass_complete()?;
        if let Err(error) = self.check_status_validation() {
            self.lifecycle = CudaSessionState::Failed;
            return Err(error);
        }

        let enqueue_started = Instant::now();
        let program = self.prepared().inner.program;
        let result = match program {
            Program::Radix { quantile, .. } => {
                let params = self.radix_params(empty_native_candidate(), quantile)?;
                cugeo_raster_composite_cuda_radix_select(&params, self.lease_ref().stream)
            }
            Program::Medoid { .. } if self.current_pass == 0 => {
                let lease = self.lease_ref();
                let params = InitializeParams {
                    state: self.state,
                    width: lease.tile.width,
                    height: lease.tile.height,
                    bands: lease.prepared.inner.plan.reducer().bands(),
                    dtype: lease.prepared.inner.plan.reducer().dtype() as u32,
                    reserved: 0,
                };
                cugeo_raster_composite_cuda_begin_medoid_selection(&params, lease.stream)
            }
            _ => {
                return Err(Error::Internal(
                    "unexpected multipass CUDA reducer program".into(),
                ));
            }
        };
        if let Err(error) = cuda::check(result, "advance composite CUDA pass") {
            self.lifecycle = CudaSessionState::Failed;
            return Err(error);
        }

        if self.current_pass == 0 {
            self.first_pass_candidates = Some(self.candidates_this_pass);
        }
        self.current_pass += 1;
        self.candidates_this_pass = 0;
        self.replay_cursor = 0;
        self.seen_scene_ids.clear();
        self.last_ordinal = None;
        self.dispatch_receipt.enqueue_time_ns = self
            .dispatch_receipt
            .enqueue_time_ns
            .saturating_add(duration_ns(enqueue_started.elapsed()));
        Ok(())
    }

    /// Enqueues finalization and records an event on the session stream.
    /// Validation failure leaves the session accumulating and the outputs
    /// untouched. A submission failure transitions the session to `Failed`.
    ///
    /// # Safety
    ///
    /// All output pointers must name writable device allocations satisfying
    /// their declared extents. They must remain live until execution completes.
    /// Writable output samples are mutually disjoint and overlap neither session
    /// state nor scratch nor any other live operation's inputs or outputs.
    pub unsafe fn finalize(&mut self, output: &CudaOutput) -> Result<Execution> {
        self.require_accumulating("finalize")?;
        let binding = Arc::clone(&self.lease_ref().binding);
        let submission = binding.submission()?;
        let execution = self.finalize_current(output)?;
        submission.finish()?;
        Ok(execution)
    }

    unsafe fn finalize_current(&mut self, output: &CudaOutput) -> Result<Execution> {
        self.require_accumulating("finalize")?;
        self.require_context()?;
        self.validate_pass_complete()?;
        if self.current_pass + 1 != self.required_passes() {
            return Err(Error::InvalidArgument(format!(
                "CUDA finalization requires pass {} but session is on pass {}",
                self.required_passes(),
                self.current_pass + 1
            )));
        }
        if let Err(error) = self.check_status_validation() {
            self.lifecycle = CudaSessionState::Failed;
            return Err(error);
        }
        let native_output = self.validate_output(output)?;
        let program = self.prepared().inner.program;
        let (_, output_element_bytes) = program.output_dtype(&self.prepared().inner.plan);
        let output_layout = layout_receipt_from_validated_strides(
            self.tile().width,
            self.tile().height,
            self.prepared().inner.plan.output().bands,
            output.value_row_stride,
            output.value_pixel_stride,
            output.value_band_stride,
            output_element_bytes,
            CompositeDispatchRoute::CudaGeneralGeneric,
        )?;
        let output_bands = self.prepared().inner.plan.output().bands;
        // The identical-semantics benchmark qualifies the new C8 candidate
        // accumulation route only. Retain the existing C1/C3/C4 finalize
        // templates, and report C8 finalization truthfully as recognized
        // generic until it is independently measured.
        let output_route =
            cuda_route_for_layout(output_layout.layout, matches!(output_bands, 1 | 3 | 4));
        let mut next_dispatch = self.dispatch_receipt.clone();
        let mut routed_output_layout = output_layout;
        routed_output_layout.route = output_route;
        next_dispatch.destination = Some(routed_output_layout);
        if program.result() != CUDA_RESULT_SELECTED
            && program.output_precision(&self.prepared().inner.plan) == OutputPrecision::Native
        {
            let output_bytes = u64::try_from(routed_output_layout.logical_bytes)
                .map_err(|_| Error::ResourceLimit("CUDA output bytes exceed uint64".into()))?;
            let samples = self
                .tile()
                .pixel_count()?
                .checked_mul(self.prepared().inner.plan.output().bands)
                .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    Error::ResourceLimit("CUDA output semantic conversion bytes overflow".into())
                })?;
            next_dispatch.accumulator_to_native_input_bytes = samples;
            next_dispatch.accumulator_to_native_output_bytes = output_bytes;
        }

        let enqueue_started = Instant::now();
        let mut event = ptr::null_mut();
        if let Err(error) = cuda::check(
            cudaEventCreateWithFlags(&mut event, CUDA_EVENT_DISABLE_TIMING),
            "create composite completion event",
        ) {
            if !event.is_null() && unsafe { cudaEventDestroy(event) } != 0 {
                std::process::abort();
            }
            return Err(error);
        }
        crate::cuda::require_submission_postcondition_or_abort(!event.is_null());

        let lease = Arc::clone(self.lease_ref());
        let mut submission = FinalizeSubmissionGuard {
            stream: lease.stream,
            event,
            armed: true,
        };
        if let Program::Radix { quantile, .. } = program {
            let params = self.radix_params(empty_native_candidate(), quantile)?;
            if let Err(error) = cuda::check(
                cugeo_raster_composite_cuda_radix_select(&params, lease.stream),
                "select final composite radix digit",
            ) {
                self.fail_and_drain();
                submission.destroy_after_drain();
                return Err(error);
            }
        }

        let params = FinalizeParams {
            state: self.state,
            output: native_output,
            width: lease.tile.width,
            height: lease.tile.height,
            bands: lease.prepared.inner.plan.reducer().bands(),
            dtype: lease.prepared.inner.plan.reducer().dtype() as u32,
            output_dtype: program.output_dtype(&lease.prepared.inner.plan).0,
            result: program.result(),
            dispatch: kernel_dispatch(output_route),
            fill: lease.prepared.inner.plan.reducer().fill(),
        };
        if let Err(error) = cuda::check(
            cugeo_raster_composite_cuda_finalize(&params, lease.stream),
            "finalize composite output",
        ) {
            self.fail_and_drain();
            submission.destroy_after_drain();
            return Err(error);
        }
        if let Err(error) = cuda::check(
            cudaEventRecord(submission.event, lease.stream as *mut c_void),
            "record composite completion event",
        ) {
            self.fail_and_drain();
            submission.destroy_after_drain();
            return Err(error);
        }

        next_dispatch.cuda_event_count = 1;
        next_dispatch.enqueue_time_ns = next_dispatch
            .enqueue_time_ns
            .saturating_add(duration_ns(enqueue_started.elapsed()));
        self.lifecycle = CudaSessionState::Finalized;
        self.dispatch_receipt = next_dispatch.clone();
        Ok(Execution {
            event: Some(CudaEvent::new(
                submission.into_event(),
                lease.prepared.inner.context,
            )),
            lease: Some(lease),
            released: false,
            dispatch_receipt: next_dispatch,
        })
    }

    /// Stops accepting candidates and drains only this session's stream.
    /// # Safety
    ///
    /// The stream and caller-owned state supplied to `begin` must still be
    /// valid while cancellation drains the submitted work.
    pub unsafe fn cancel(&mut self) -> Result<()> {
        self.require_accumulating("cancel")?;
        self.lifecycle = CudaSessionState::Cancelled;
        let result = self.drain();
        if result.is_err() {
            self.lifecycle = CudaSessionState::Failed;
        }
        result
    }

    /// Releases this session. Active/failed work is drained; finalized work is
    /// retained by its execution and is not synchronized a second time here.
    /// # Safety
    ///
    /// The stream and caller-owned state supplied to `begin` must remain valid
    /// until this method has drained active or failed work.
    pub unsafe fn release(&mut self) -> Result<()> {
        if self.lifecycle == CudaSessionState::Released {
            return Ok(());
        }
        let result = match self.lifecycle {
            CudaSessionState::Finalized | CudaSessionState::Cancelled => Ok(()),
            CudaSessionState::Accumulating | CudaSessionState::Failed => self.drain(),
            CudaSessionState::Released => Ok(()),
        };
        if let Err(error) = result {
            self.lifecycle = CudaSessionState::Failed;
            return Err(error);
        }
        self.lifecycle = CudaSessionState::Released;
        self.lease.take();
        Ok(())
    }
}

impl Drop for CudaSession {
    fn drop(&mut self) {
        let Some(lease) = self.lease.take() else {
            return;
        };
        if self.lifecycle != CudaSessionState::Finalized && !lease.is_complete() {
            // Drop has no error or retry channel.  Switching contexts here
            // would silently turn a caller context-lifetime violation into a
            // successful release.  Instead, retain the lease (and therefore
            // every borrowed owner) forever when completion cannot be proven
            // in the prepared context.
            if lease.prepared.require_context().is_err() {
                std::mem::forget(lease);
                return;
            }
            if unsafe { cuda::synchronize(lease.stream as *mut c_void) } != 0 {
                std::mem::forget(lease);
                return;
            }
            lease.complete();
        }
    }
}

impl Execution {
    pub fn dispatch_receipt(&self) -> CompositeDispatchReceipt {
        self.dispatch_receipt.clone()
    }

    pub fn query(&mut self) -> Result<bool> {
        if self.released || self.event.is_none() {
            return Err(Error::InvalidArgument(
                "composite execution has been released".into(),
            ));
        }
        let completion_started = Instant::now();
        let complete = self
            .event
            .as_mut()
            .expect("checked above")
            .query("query composite execution")?;
        if complete {
            let lease = self.lease_ref()?;
            lease.complete();
            self.dispatch_receipt.completion_observed = true;
            self.dispatch_receipt.completion_time_ns = self
                .dispatch_receipt
                .completion_time_ns
                .saturating_add(duration_ns(completion_started.elapsed()));
        }
        Ok(complete)
    }

    pub fn wait(&mut self) -> Result<()> {
        if self.released || self.event.is_none() {
            return Err(Error::InvalidArgument(
                "composite execution has been released".into(),
            ));
        }
        let completion_started = Instant::now();
        self.event
            .as_mut()
            .expect("checked above")
            .wait("wait for composite execution")?;
        let lease = Arc::clone(self.lease_ref()?);
        lease.complete();
        self.dispatch_receipt.completion_observed = true;
        self.dispatch_receipt.completion_time_ns = self
            .dispatch_receipt
            .completion_time_ns
            .saturating_add(duration_ns(completion_started.elapsed()));
        Ok(())
    }

    /// Waits for this event, destroys it, and releases the retained session.
    /// This operation never performs a device-wide synchronization.
    pub fn release(&mut self) -> Result<()> {
        if self.released {
            return Ok(());
        }
        self.wait()?;
        self.event
            .as_mut()
            .expect("wait requires an event")
            .close_current(
                "wait for composite execution",
                "destroy composite execution event",
            )?;
        self.event.take();
        self.lease.take();
        self.released = true;
        self.dispatch_receipt.cuda_event_count = 0;
        Ok(())
    }

    pub fn stream(&self) -> Result<usize> {
        Ok(self.lease_ref()?.binding.selected())
    }

    fn lease_ref(&self) -> Result<&Arc<SessionLease>> {
        self.lease
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("composite execution has no session".into()))
    }
}

impl Drop for Execution {
    fn drop(&mut self) {
        let Some(lease) = self.lease.as_ref() else {
            self.released = true;
            return;
        };
        if lease.prepared.require_context().is_err() {
            // The event and lease are context-affine and retain caller-owned
            // buffers.  With no retry channel, leaking both is the only
            // fail-closed outcome that neither frees them under the wrong
            // context nor falsely makes the prepared object reusable.
            if let Some(event) = self.event.take() {
                std::mem::forget(event);
            }
            if let Some(lease) = self.lease.take() {
                std::mem::forget(lease);
            }
            self.released = true;
            return;
        }
        if self.release().is_err() {
            if let Some(event) = self.event.take() {
                std::mem::forget(event);
            }
            if let Some(lease) = self.lease.take() {
                std::mem::forget(lease);
            }
            self.released = true;
        }
    }
}

impl SessionLease {
    fn is_complete(&self) -> bool {
        self.complete.load(Ordering::Acquire)
    }

    fn complete(&self) {
        if !self.complete.swap(true, Ordering::AcqRel) {
            self.prepared.inner.busy.release();
        }
    }
}

impl Drop for SessionLease {
    fn drop(&mut self) {
        if !self.is_complete() {
            let Ok(guard) = crate::cuda::activate_context(self.prepared.inner.context) else {
                std::process::abort();
            };
            if unsafe { cuda::synchronize(self.stream as *mut c_void) } != 0 {
                std::process::abort();
            }
            self.complete();
            if guard.restore().is_err() {
                std::process::abort();
            }
        }
    }
}
