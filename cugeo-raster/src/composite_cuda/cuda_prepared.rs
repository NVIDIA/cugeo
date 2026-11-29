// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl CompositePrepared {
    pub fn new(plan: Arc<CompositePlan>, context: usize) -> Result<Self> {
        if context == 0 {
            return Err(Error::InvalidArgument("CUDA context is null".into()));
        }
        crate::cuda::require_context(context)?;
        let program = Program::from_plan(&plan)?;
        Ok(Self {
            inner: Arc::new(PreparedInner {
                plan,
                context,
                busy: OneInFlight::new(),
                program,
            }),
        })
    }

    pub fn plan(&self) -> &Arc<CompositePlan> {
        &self.inner.plan
    }

    pub fn context(&self) -> usize {
        self.inner.context
    }

    pub fn state_layout(&self, tile: CompositeTile) -> Result<CompositeStateLayout> {
        self.inner.plan.state_layout(tile)
    }

    pub fn scratch_layout(&self, tile: CompositeTile) -> Result<CudaScratchLayout> {
        self.state_layout(tile)?;
        Ok(CudaScratchLayout {
            bytes: STATUS_VALIDATION_SCRATCH_BYTES,
            alignment: STATUS_VALIDATION_SCRATCH_ALIGNMENT,
        })
    }

    /// Starts one session over caller-owned device state.
    ///
    /// The complete `state_extent` remains caller-owned and must stay live
    /// through cancellation/release or completion of the returned execution.
    ///
    /// # Safety
    ///
    /// `state` must designate a writable device allocation of `state_extent`
    /// bytes in this preparation's CUDA context. The allocation and `stream`
    /// must remain live until the session is drained or execution completes.
    pub unsafe fn begin(
        &self,
        tile: CompositeTile,
        state: *mut c_void,
        state_extent: usize,
        stream: usize,
    ) -> Result<CudaSession> {
        self.begin_impl(tile, state, state_extent, ptr::null_mut(), 0, stream)
    }

    /// Starts a session with caller-owned scratch for on-device validation of
    /// every supplied candidate-status byte. The scratch allocation is reset
    /// on `stream` before state initialization and must remain live through
    /// drain or final execution completion.
    ///
    /// # Safety
    ///
    /// `scratch` must designate writable device memory in the prepared CUDA
    /// context satisfying [`Self::scratch_layout`]. It must not overlap state,
    /// any candidate view, or any output.
    pub unsafe fn begin_with_scratch(
        &self,
        tile: CompositeTile,
        state: *mut c_void,
        state_extent: usize,
        scratch: *mut c_void,
        scratch_extent: usize,
        stream: usize,
    ) -> Result<CudaSession> {
        self.begin_impl(tile, state, state_extent, scratch, scratch_extent, stream)
    }

    unsafe fn begin_impl(
        &self,
        tile: CompositeTile,
        state: *mut c_void,
        state_extent: usize,
        scratch: *mut c_void,
        scratch_extent: usize,
        stream: usize,
    ) -> Result<CudaSession> {
        let enqueue_started = Instant::now();
        self.require_context()?;
        let binding = Arc::new(crate::cuda::StreamBinding::new(self.inner.context, stream)?);
        let submission = binding.submission()?;
        let stream = binding.raw();
        let layout = self.inner.plan.state_layout(tile)?;
        validate_state_allocation(state, state_extent, &layout)?;
        let validation_error = if scratch.is_null() {
            if scratch_extent != 0 {
                return Err(Error::Buffer(
                    "null composite CUDA scratch must have zero extent".into(),
                ));
            }
            ptr::null_mut()
        } else {
            validate_scratch_allocation(scratch, scratch_extent)?;

            scratch.cast::<u32>()
        };
        let native_state = map_state(state, &layout, self.inner.plan.reducer().bands())?;
        validate_state_for_program(
            native_state,
            self.inner.program,
            self.inner.plan.policy().upstream_failures == UpstreamFailurePolicy::RetainInReceipt,
        )?;

        self.acquire_session()?;

        let lease = Arc::new(SessionLease {
            prepared: self.clone(),
            binding: Arc::clone(&binding),
            tile,
            layout,

            state_extent,
            validation_error: validation_error as usize,

            scratch_extent,
            stream,
            complete: AtomicBool::new(false),
        });
        if !validation_error.is_null() {
            if let Err(error) = cuda::check(
                cudaMemsetAsync(
                    validation_error.cast(),
                    0,
                    STATUS_VALIDATION_SCRATCH_BYTES,
                    stream as *mut c_void,
                ),
                "initialize composite status-validation scratch",
            ) {
                if drain_and_complete(&lease).is_err() {
                    std::process::abort();
                }
                return Err(error);
            }
        }
        let initialize = InitializeParams {
            state: native_state,
            width: tile.width,
            height: tile.height,
            bands: self.inner.plan.reducer().bands(),
            dtype: self.inner.plan.reducer().dtype() as u32,
            reserved: 0,
        };
        if let Err(error) = cuda::check(
            cugeo_raster_composite_cuda_initialize(&initialize, stream),
            "initialize composite state",
        ) {
            if drain_and_complete(&lease).is_err() {
                std::process::abort();
            }
            return Err(error);
        }

        let dispatch_receipt = match CompositeDispatchReceipt::cuda(
            &lease.prepared.inner.plan,
            &lease.layout,
            if validation_error.is_null() {
                0
            } else {
                STATUS_VALIDATION_SCRATCH_BYTES
            },
            lease.state_extent,
            lease.scratch_extent,
            duration_ns(enqueue_started.elapsed()),
        ) {
            Ok(receipt) => receipt,
            Err(error) => {
                if drain_and_complete(&lease).is_err() {
                    std::process::abort();
                }
                return Err(error);
            }
        };
        submission.finish()?;
        Ok(CudaSession {
            lease: Some(lease),
            state: native_state,
            lifecycle: CudaSessionState::Accumulating,
            current_pass: 0,
            candidates_this_pass: 0,
            first_pass_candidates: None,
            replay: Vec::new(),
            replay_cursor: 0,
            seen_scene_ids: HashSet::new(),
            last_ordinal: None,
            candidate_submissions: 0,
            dispatch_receipt,
        })
    }

    fn require_context(&self) -> Result<()> {
        crate::cuda::require_context(self.inner.context)
    }

    fn acquire_session(&self) -> Result<()> {
        self.inner
            .busy
            .try_acquire("the prepared composite already has an in-flight session")
    }
}

impl Program {
    fn from_plan(plan: &CompositePlan) -> Result<Self> {
        let no_ties = TiePolicy::default();
        let simple = |reducer, result, ties| Self::Accumulate {
            reducer,
            result,
            ties,
            qa_direction: KeyDirection::Minimize,
            score_direction: KeyDirection::Minimize,
            metric_direction: KeyDirection::Minimize,
            target_timestamp: None,
        };
        Ok(match plan.reducer().spec() {
            ReducerSpec::FirstValid => simple(CUDA_REDUCER_FIRST, CUDA_RESULT_SELECTED, no_ties),
            ReducerSpec::LastValid => simple(CUDA_REDUCER_LAST, CUDA_RESULT_SELECTED, no_ties),
            ReducerSpec::PerBandMin => simple(CUDA_REDUCER_MIN, CUDA_RESULT_SELECTED, no_ties),
            ReducerSpec::PerBandMax => simple(CUDA_REDUCER_MAX, CUDA_RESULT_SELECTED, no_ties),
            ReducerSpec::Sum { .. } => simple(CUDA_REDUCER_MOMENTS, CUDA_RESULT_SUM, no_ties),
            ReducerSpec::Count { .. } => simple(CUDA_REDUCER_MOMENTS, CUDA_RESULT_COUNT, no_ties),
            ReducerSpec::Mean { .. } => simple(CUDA_REDUCER_MOMENTS, CUDA_RESULT_MEAN, no_ties),
            ReducerSpec::Variance { mode, .. } => simple(
                CUDA_REDUCER_MOMENTS,
                match mode {
                    VarianceMode::Population => CUDA_RESULT_VARIANCE,
                    VarianceMode::Sample => CUDA_RESULT_SAMPLE_VARIANCE,
                },
                no_ties,
            ),
            ReducerSpec::StandardDeviation { mode, .. } => simple(
                CUDA_REDUCER_MOMENTS,
                match mode {
                    VarianceMode::Population => CUDA_RESULT_STDDEV,
                    VarianceMode::Sample => CUDA_RESULT_SAMPLE_STDDEV,
                },
                no_ties,
            ),
            ReducerSpec::ArgMin { ties } => {
                simple(CUDA_REDUCER_ARGBEST_MIN, CUDA_RESULT_SELECTED, *ties)
            }
            ReducerSpec::ArgMax { ties } | ReducerSpec::MaximumIndex { ties } => {
                simple(CUDA_REDUCER_ARGBEST_MAX, CUDA_RESULT_SELECTED, *ties)
            }
            ReducerSpec::ExactQuantile(spec) => Self::Radix {
                quantile: spec.quantile,
                result: CUDA_RESULT_RADIX,
            },
            ReducerSpec::Medoid { ties } => Self::Medoid {
                ties: *ties,
                result: CUDA_RESULT_SELECTED,
            },
            ReducerSpec::BestPixel(best) => Self::Accumulate {
                reducer: CUDA_REDUCER_BEST_PIXEL,
                result: CUDA_RESULT_SELECTED,
                ties: best.ties,
                qa_direction: best.qa_class,
                score_direction: best.score,
                metric_direction: best.metric,
                target_timestamp: None,
            },
            ReducerSpec::GapFill(gap) => Self::Accumulate {
                reducer: CUDA_REDUCER_GAP_FILL,
                result: CUDA_RESULT_SELECTED,
                ties: gap.ties,
                qa_direction: gap.class,
                score_direction: KeyDirection::Minimize,
                metric_direction: KeyDirection::Minimize,
                target_timestamp: gap.target_timestamp,
            },
        })
    }

    fn output_precision(self, plan: &CompositePlan) -> OutputPrecision {
        match plan.reducer().spec() {
            ReducerSpec::Sum { output, .. }
            | ReducerSpec::Count { output }
            | ReducerSpec::Mean { output, .. }
            | ReducerSpec::Variance { output, .. }
            | ReducerSpec::StandardDeviation { output, .. } => *output,
            ReducerSpec::ExactQuantile(spec) => spec.output,
            _ => OutputPrecision::Native,
        }
    }

    fn output_dtype(self, plan: &CompositePlan) -> (u32, usize) {
        match self.output_precision(plan) {
            OutputPrecision::Native => (plan.output().dtype as u32, plan.output().dtype.size()),
            OutputPrecision::F64 => (CUDA_DTYPE_F64, std::mem::size_of::<f64>()),
        }
    }

    fn result(self) -> u32 {
        match self {
            Self::Accumulate { result, .. }
            | Self::Radix { result, .. }
            | Self::Medoid { result, .. } => result,
        }
    }

    fn converts_candidate_to_f64(self) -> bool {
        match self {
            Self::Accumulate {
                reducer: CUDA_REDUCER_MOMENTS,
                result,
                ..
            } => result != CUDA_RESULT_COUNT,
            Self::Medoid { .. } => true,
            Self::Accumulate { .. } | Self::Radix { .. } => false,
        }
    }
}
