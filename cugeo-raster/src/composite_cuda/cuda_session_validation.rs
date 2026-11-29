// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl CudaSession {
    fn require_accumulating(&self, operation: &str) -> Result<()> {
        if self.lifecycle == CudaSessionState::Accumulating && self.lease.is_some() {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!(
                "cannot {operation} a {:?} composite CUDA session",
                self.lifecycle
            )))
        }
    }

    fn prepared(&self) -> &CompositePrepared {
        &self.lease_ref().prepared
    }

    fn lease_ref(&self) -> &Arc<SessionLease> {
        self.lease
            .as_ref()
            .expect("an unreleased session retains its lease")
    }

    fn require_context(&self) -> Result<()> {
        self.prepared().require_context()
    }

    unsafe fn enqueue_status_validation(&self, status: *const u8) -> Result<()> {
        let lease = self.lease_ref();
        if lease.validation_error == 0 {
            return Err(Error::Buffer(
                "candidate status requires caller-owned CUDA validation scratch".into(),
            ));
        }
        let params = StatusValidationParams {
            status,
            pixels: lease.tile.pixel_count()?,
            error: lease.validation_error as *mut u32,
        };
        cuda::check(
            cugeo_raster_composite_cuda_validate_status(&params, lease.stream),
            "validate composite candidate status",
        )
    }

    unsafe fn check_status_validation(&mut self) -> Result<()> {
        let validation_error = self.lease_ref().validation_error;
        let stream = self.lease_ref().stream;
        if validation_error == 0 {
            return Ok(());
        }
        let mut invalid = 0_u32;
        let completion_started = Instant::now();
        cuda::check(
            cudaMemcpyAsync(
                (&mut invalid as *mut u32).cast(),
                validation_error as *const c_void,
                STATUS_VALIDATION_SCRATCH_BYTES,
                CUDA_MEMCPY_DEVICE_TO_HOST,
                stream as *mut c_void,
            ),
            "read composite candidate-status validation result",
        )?;
        self.dispatch_receipt.device_to_host_transfer_bytes = add_u64(
            self.dispatch_receipt.device_to_host_transfer_bytes,
            STATUS_VALIDATION_SCRATCH_BYTES as u64,
            "CUDA D2H transfer bytes",
        )?;
        cuda::check(
            cuda::synchronize(stream as *mut c_void),
            "wait for composite candidate-status validation",
        )?;
        self.dispatch_receipt.completion_time_ns = self
            .dispatch_receipt
            .completion_time_ns
            .saturating_add(duration_ns(completion_started.elapsed()));
        if invalid == 0 {
            Ok(())
        } else {
            Err(Error::InvalidArgument(
                "candidate status contains a byte outside the frozen range 0..=7".into(),
            ))
        }
    }

    fn candidate_layout(&self, candidate: &CudaCandidate) -> Result<CompositeRasterLayoutReceipt> {
        let plan = &self.prepared().inner.plan;
        let tile = self.tile();
        layout_receipt_from_validated_strides(
            tile.width,
            tile.height,
            plan.candidate().bands,
            candidate.value_row_stride,
            candidate.value_pixel_stride,
            candidate.value_band_stride,
            plan.candidate().dtype.size(),
            CompositeDispatchRoute::CudaGeneralGeneric,
        )
    }

    fn dispatch_receipt_after_source(
        &self,
        mut source: CompositeRasterLayoutReceipt,
        route: CompositeDispatchRoute,
        converts_to_f64: bool,
        conversion_exact: bool,
    ) -> Result<CompositeDispatchReceipt> {
        source.route = route;
        let mut receipt = self.dispatch_receipt.clone();
        receipt.last_source = Some(source);
        let counter = match source.layout {
            Layout::SingleBandPacked => &mut receipt.single_band_submissions,
            Layout::TightlyPackedBip | Layout::PitchedBip => &mut receipt.bip_submissions,
            Layout::TightlyPackedBsq | Layout::PitchedBsq => &mut receipt.bsq_submissions,
            Layout::TightlyPackedBil | Layout::PitchedBil => &mut receipt.bil_submissions,
            Layout::GeneralStrided => &mut receipt.general_submissions,
        };
        *counter = add_u64(*counter, 1, "CUDA candidate route count")?;
        if converts_to_f64 {
            receipt.native_to_f64_input_bytes = add_u64(
                receipt.native_to_f64_input_bytes,
                u64::try_from(source.logical_bytes).map_err(|_| {
                    Error::ResourceLimit("CUDA candidate bytes exceed uint64".into())
                })?,
                "CUDA native conversion input bytes",
            )?;
            let converted = self
                .tile()
                .pixel_count()?
                .checked_mul(self.prepared().inner.plan.candidate().bands)
                .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    Error::ResourceLimit("CUDA native conversion bytes overflow uint64".into())
                })?;
            receipt.native_to_f64_output_bytes = add_u64(
                receipt.native_to_f64_output_bytes,
                converted,
                "CUDA native conversion output bytes",
            )?;
            // A validity/status device raster makes the exact number of
            // executed conversions data-dependent. Keep the submitted
            // logical byte bound but expose that it is not an exact count.
            receipt.semantic_conversion_bytes_exact &= conversion_exact;
        }
        Ok(receipt)
    }

    fn validate_candidate(
        &self,
        candidate: &CudaCandidate,
    ) -> Result<(NativeCandidate, CandidateSignature)> {
        let lease = self.lease_ref();
        let plan = &lease.prepared.inner.plan;
        let tile = lease.tile;
        validate_raster_range(
            candidate.values as usize,
            candidate.values_extent,
            tile.width,
            tile.height,
            plan.candidate().bands,
            candidate.value_row_stride,
            candidate.value_pixel_stride,
            candidate.value_band_stride,
            plan.candidate().dtype,
            "candidate values",
        )?;
        validate_optional_linear(
            candidate.validity as usize,
            candidate.validity_extent,
            tile.pixel_count()?.div_ceil(8),
            1,
            "candidate validity",
        )?;
        validate_optional_linear(
            candidate.status as usize,
            candidate.status_extent,
            tile.pixel_count()?,
            1,
            "candidate status",
        )?;
        if candidate.provenance.scene_id == NO_SCENE_ID
            || candidate.provenance.scene_ordinal == NO_SCENE_ORDINAL
            || candidate.provenance.timestamp == NO_TIMESTAMP
        {
            return Err(Error::InvalidArgument(
                "candidate provenance uses a reserved no-selection sentinel".into(),
            ));
        }

        let key_required = matches!(
            plan.reducer().spec(),
            ReducerSpec::ArgMin { .. }
                | ReducerSpec::ArgMax { .. }
                | ReducerSpec::MaximumIndex { .. }
        );
        let has_key = !candidate.key.is_null();
        if key_required && !has_key {
            return Err(Error::Buffer(
                "selection candidate requires a scalar key device raster".into(),
            ));
        }
        if has_key {
            validate_strided_scalar_range(
                candidate.key as usize,
                candidate.key_extent,
                tile.width,
                tile.height,
                candidate.key_row_stride,
                candidate.key_pixel_stride,
                std::mem::size_of::<f64>(),
                "candidate key",
            )?;
        } else if candidate.key_extent != 0
            || candidate.key_row_stride != 0
            || candidate.key_pixel_stride != 0
        {
            return Err(Error::Buffer(
                "null candidate key must have zero extent and strides".into(),
            ));
        }

        let qa_required = matches!(
            plan.reducer().spec(),
            ReducerSpec::BestPixel(_) | ReducerSpec::GapFill(_)
        );
        let has_qa_class = !candidate.qa_class.is_null();
        if qa_required && !has_qa_class {
            return Err(Error::Buffer(
                "selection candidate requires a QA-class device raster".into(),
            ));
        }
        validate_optional_strided_scalar(
            candidate.qa_class as usize,
            candidate.qa_class_extent,
            tile.width,
            tile.height,
            candidate.qa_row_stride,
            candidate.qa_pixel_stride,
            std::mem::size_of::<u32>(),
            "candidate QA class",
        )?;

        let best_pixel = matches!(plan.reducer().spec(), ReducerSpec::BestPixel(_));
        let has_score = !candidate.score.is_null();
        if best_pixel && !has_score {
            return Err(Error::Buffer(
                "best-pixel candidate requires a score device raster".into(),
            ));
        }
        validate_optional_strided_scalar(
            candidate.score as usize,
            candidate.score_extent,
            tile.width,
            tile.height,
            candidate.score_row_stride,
            candidate.score_pixel_stride,
            std::mem::size_of::<f64>(),
            "candidate score",
        )?;

        let has_metric = !candidate.metric.is_null();
        if best_pixel && !has_metric {
            return Err(Error::Buffer(
                "best-pixel candidate requires a metric device raster".into(),
            ));
        }
        validate_optional_strided_scalar(
            candidate.metric as usize,
            candidate.metric_extent,
            tile.width,
            tile.height,
            candidate.metric_row_stride,
            candidate.metric_pixel_stride,
            std::mem::size_of::<f64>(),
            "candidate metric",
        )?;

        let native = NativeCandidate {
            values: candidate.values,
            validity: candidate.validity,
            status: candidate.status,
            key: candidate.key,
            qa_class: candidate.qa_class,
            score: candidate.score,
            metric: candidate.metric,
            value_row_stride_bytes: candidate.value_row_stride,
            value_pixel_stride_bytes: candidate.value_pixel_stride,
            value_band_stride_bytes: candidate.value_band_stride,
            key_row_stride_bytes: candidate.key_row_stride,
            key_pixel_stride_bytes: candidate.key_pixel_stride,
            qa_row_stride_bytes: candidate.qa_row_stride,
            qa_pixel_stride_bytes: candidate.qa_pixel_stride,
            score_row_stride_bytes: candidate.score_row_stride,
            score_pixel_stride_bytes: candidate.score_pixel_stride,
            metric_row_stride_bytes: candidate.metric_row_stride,
            metric_pixel_stride_bytes: candidate.metric_pixel_stride,
            ordinal: candidate.provenance.scene_ordinal,
            scene_id: candidate.provenance.scene_id,
            timestamp: candidate.provenance.timestamp,
        };
        let signature = CandidateSignature {
            value_row_stride: candidate.value_row_stride,
            value_pixel_stride: candidate.value_pixel_stride,
            value_band_stride: candidate.value_band_stride,
            has_validity: !candidate.validity.is_null(),
            has_status: !candidate.status.is_null(),
            has_key,
            key_row_stride: candidate.key_row_stride,
            key_pixel_stride: candidate.key_pixel_stride,
            has_qa_class,
            qa_row_stride: candidate.qa_row_stride,
            qa_pixel_stride: candidate.qa_pixel_stride,
            has_score,
            score_row_stride: candidate.score_row_stride,
            score_pixel_stride: candidate.score_pixel_stride,
            has_metric,
            metric_row_stride: candidate.metric_row_stride,
            metric_pixel_stride: candidate.metric_pixel_stride,
        };
        Ok((native, signature))
    }

    fn validate_output(&self, output: &CudaOutput) -> Result<NativeOutput> {
        let lease = self.lease_ref();
        let plan = &lease.prepared.inner.plan;
        let tile = lease.tile;
        let pixels = tile.pixel_count()?;
        let (_, output_element_bytes) = lease.prepared.inner.program.output_dtype(plan);
        validate_raster_range_element(
            output.values as usize,
            output.values_extent,
            tile.width,
            tile.height,
            plan.output().bands,
            output.value_row_stride,
            output.value_pixel_stride,
            output.value_band_stride,
            output_element_bytes,
            "composite output values",
        )?;
        validate_required_linear(
            output.validity as usize,
            output.validity_extent,
            pixels.div_ceil(8),
            1,
            "composite output validity",
        )?;
        validate_required_linear(
            output.status as usize,
            output.status_extent,
            pixels,
            1,
            "composite output status",
        )?;
        validate_required_linear(
            output.count as usize,
            output.count_extent,
            pixels,
            std::mem::size_of::<u64>(),
            "composite output count",
        )?;

        validate_product(
            output.scene_id as usize,
            output.scene_id_extent,
            plan.products().scene_id,
            pixels,
            std::mem::size_of::<u64>(),
            "selected scene ID",
        )?;
        validate_product(
            output.timestamp as usize,
            output.timestamp_extent,
            plan.products().timestamp,
            pixels,
            std::mem::size_of::<i64>(),
            "selected timestamp",
        )?;
        validate_product(
            output.scene_ordinal as usize,
            output.scene_ordinal_extent,
            plan.products().scene_ordinal,
            pixels,
            std::mem::size_of::<u64>(),
            "selected scene ordinal",
        )?;
        validate_product(
            output.selected_key as usize,
            output.selected_key_extent,
            plan.products().selected_key,
            pixels,
            std::mem::size_of::<f64>(),
            "selected key",
        )?;
        let uncertainty_elements = pixels.checked_mul(plan.output().bands).ok_or_else(|| {
            Error::ResourceLimit("uncertainty element count overflows size_t".into())
        })?;
        validate_product(
            output.uncertainty as usize,
            output.uncertainty_extent,
            plan.products().uncertainty,
            uncertainty_elements,
            std::mem::size_of::<f64>(),
            "uncertainty",
        )?;

        Ok(NativeOutput {
            values: output.values,
            value_row_stride_bytes: output.value_row_stride,
            value_pixel_stride_bytes: output.value_pixel_stride,
            value_band_stride_bytes: output.value_band_stride,
            validity: output.validity,
            status: output.status,
            count: output.count,
            selected_ordinal: output.scene_ordinal,
            selected_scene_id: output.scene_id,
            selected_timestamp: output.timestamp,
            quality: output.selected_key,
            uncertainty: output.uncertainty,
        })
    }

    fn validate_order(&self, provenance: Provenance) -> Result<()> {
        if self.seen_scene_ids.contains(&provenance.scene_id) {
            return Err(Error::InvalidArgument(format!(
                "duplicate scene ID {} in CUDA composite pass {}",
                provenance.scene_id, self.current_pass
            )));
        }
        if self
            .last_ordinal
            .is_some_and(|previous| provenance.scene_ordinal <= previous)
        {
            return Err(Error::InvalidArgument(format!(
                "scene ordinal {} is not strictly greater than the previous ordinal {}",
                provenance.scene_ordinal,
                self.last_ordinal.expect("checked present")
            )));
        }
        Ok(())
    }

    fn commit_order(&mut self, provenance: Provenance) {
        self.seen_scene_ids.insert(provenance.scene_id);
        self.last_ordinal = Some(provenance.scene_ordinal);
    }

    fn validate_replay(&self, token: ReplayToken) -> Result<()> {
        if self.current_pass == 0 {
            return Ok(());
        }
        let expected = self.replay.get(self.replay_cursor).ok_or_else(|| {
            Error::InvalidArgument(
                "CUDA replay contains more candidates than the first pass".into(),
            )
        })?;
        if expected.provenance != token.provenance {
            return Err(Error::InvalidArgument(format!(
                "CUDA replay candidate {} identity/order does not match the first pass",
                self.replay_cursor
            )));
        }
        if expected.signature != token.signature {
            return Err(Error::InvalidArgument(format!(
                "CUDA replay candidate {} device schema does not match the first pass",
                self.replay_cursor
            )));
        }
        if expected.digest != token.digest {
            return Err(Error::InvalidArgument(format!(
                "CUDA replay candidate {} content/layout digest does not match the first pass",
                self.replay_cursor
            )));
        }
        Ok(())
    }

    fn commit_replay(&mut self, token: ReplayToken) {
        if self.current_pass == 0 {
            self.replay.push(token);
        } else {
            self.replay_cursor += 1;
        }
    }

    fn validate_pass_complete(&self) -> Result<()> {
        if self.current_pass > 0
            && (self.replay_cursor != self.replay.len()
                || Some(self.candidates_this_pass) != self.first_pass_candidates)
        {
            return Err(Error::InvalidArgument(format!(
                "CUDA replay pass {} consumed {} candidates but the first pass contained {}",
                self.current_pass,
                self.candidates_this_pass,
                self.first_pass_candidates.unwrap_or(self.replay.len())
            )));
        }
        Ok(())
    }

    fn radix_params(&self, candidate: NativeCandidate, quantile: f64) -> Result<RadixParams> {
        let plan = &self.prepared().inner.plan;
        let total_bits: usize = match plan.reducer().dtype() {
            DataType::U8 => 8,
            DataType::U16 => 16,
            DataType::F32 => 32,
        };
        let consumed = 4usize
            .checked_mul(self.current_pass + 1)
            .ok_or_else(|| Error::Internal("radix pass index overflows size_t".into()))?;
        let shift = total_bits.checked_sub(consumed).ok_or_else(|| {
            Error::Internal("radix pass exceeds the candidate dtype width".into())
        })?;
        Ok(RadixParams {
            state: self.state,
            candidate,
            width: self.tile().width,
            height: self.tile().height,
            dtype: plan.reducer().dtype() as u32,
            shift: shift as u32,
            first_pass: u32::from(self.current_pass == 0),
            reserved: 0,
            quantile,
            validation_error: self.lease_ref().validation_error as *const u32,
        })
    }

    fn fail_and_drain(&mut self) {
        self.lifecycle = CudaSessionState::Failed;
        if self.drain().is_err() {
            std::process::abort();
        }
    }

    fn drain(&mut self) -> Result<()> {
        let lease = Arc::clone(self.lease_ref());
        lease.prepared.require_context()?;
        let result = unsafe { cuda::synchronize(lease.stream as *mut c_void) };
        cuda::check(result, "drain composite CUDA stream")?;
        lease.complete();
        Ok(())
    }
}
