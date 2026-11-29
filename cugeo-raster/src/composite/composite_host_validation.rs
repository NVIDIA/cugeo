// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl CompositeHostSession<'_> {
    fn require_accumulating(&self, operation: &str) -> Result<()> {
        if self.lifecycle == HostSessionState::Accumulating && self.reducer_session.is_some() {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!(
                "cannot {operation} a {:?} composite host session",
                self.lifecycle
            )))
        }
    }

    fn validate_candidate(&self, candidate: &CompositeCandidate<'_>) -> Result<()> {
        let pixels = self.layout.pixel_count;
        let values = pixels
            .checked_mul(self.plan.candidate.bands)
            .ok_or_else(|| {
                Error::ResourceLimit("composite candidate value count overflows size_t".into())
            })?;
        match candidate.values {
            CompositeCandidateValues::F64(candidate_values) => {
                require_len(candidate_values.len(), values, "candidate values")?;
            }
            CompositeCandidateValues::Raster(candidate_values) => {
                if candidate_values.width != self.layout.tile.width
                    || candidate_values.height != self.layout.tile.height
                    || candidate_values.bands != self.plan.candidate.bands
                    || candidate_values.dtype != self.plan.candidate.dtype
                {
                    return Err(Error::InvalidArgument(format!(
                        "candidate raster {}x{}x{} {:?} does not match tile/schema {}x{}x{} {:?}",
                        candidate_values.width,
                        candidate_values.height,
                        candidate_values.bands,
                        candidate_values.dtype,
                        self.layout.tile.width,
                        self.layout.tile.height,
                        self.plan.candidate.bands,
                        self.plan.candidate.dtype
                    )));
                }
            }
        }
        if let Some(validity) = candidate.validity {
            require_extent(validity.len(), pixels.div_ceil(8), "candidate validity")?;
        }
        if let Some(status) = candidate.status {
            require_len(status.len(), pixels, "candidate status")?;
        }
        if let Some(key) = candidate.key {
            require_len(key.len(), pixels, "candidate key")?;
        }
        if let Some(qa_class) = candidate.qa_class {
            require_len(qa_class.len(), pixels, "candidate QA class")?;
        }
        if let Some(score) = candidate.score {
            require_len(score.len(), pixels, "candidate score")?;
        }
        if let Some(metric) = candidate.metric {
            require_len(metric.len(), pixels, "candidate metric")?;
        }
        if candidate.provenance.scene_id == NO_SCENE_ID
            || candidate.provenance.timestamp == NO_TIMESTAMP
            || candidate.provenance.scene_ordinal == NO_SCENE_ORDINAL
        {
            return Err(Error::InvalidArgument(
                "candidate provenance uses a reserved no-selection sentinel".into(),
            ));
        }
        match self.plan.reducer.spec() {
            ReducerSpec::ArgMin { .. }
            | ReducerSpec::ArgMax { .. }
            | ReducerSpec::MaximumIndex { .. }
                if candidate.key.is_none() =>
            {
                return Err(Error::InvalidArgument(
                    "selection candidate requires a scalar key raster".into(),
                ));
            }
            ReducerSpec::BestPixel(_)
                if candidate.qa_class.is_none()
                    || candidate.score.is_none()
                    || candidate.metric.is_none() =>
            {
                return Err(Error::InvalidArgument(
                    "best-pixel candidate requires QA class, score, and metric rasters".into(),
                ));
            }
            ReducerSpec::GapFill(_) if candidate.qa_class.is_none() => {
                return Err(Error::InvalidArgument(
                    "gap-fill candidate requires an ordered class raster".into(),
                ));
            }
            _ => {}
        }
        Ok(())
    }

    fn dispatch_after_candidate(
        &self,
        candidate: &CompositeCandidate<'_>,
        accepted_pixels: u64,
    ) -> Result<CompositeDispatchReceipt> {
        let mut receipt = self.dispatch_receipt.clone();
        match candidate.values {
            CompositeCandidateValues::F64(_) => {
                receipt.f64_source_submissions = checked_add(
                    receipt.f64_source_submissions,
                    1,
                    "f64 candidate route count",
                )?;
                let element = std::mem::size_of::<f64>();
                let pixel_stride =
                    self.plan
                        .candidate
                        .bands
                        .checked_mul(element)
                        .ok_or_else(|| {
                            Error::ResourceLimit(
                                "composite f64 pixel stride overflows size_t".into(),
                            )
                        })?;
                let row_stride = self
                    .layout
                    .tile
                    .width
                    .checked_mul(pixel_stride)
                    .ok_or_else(|| {
                        Error::ResourceLimit("composite f64 row stride overflows size_t".into())
                    })?;
                receipt.last_source = Some(layout_receipt_from_validated_strides(
                    self.layout.tile.width,
                    self.layout.tile.height,
                    self.plan.candidate.bands,
                    row_stride,
                    pixel_stride,
                    element,
                    element,
                    CompositeDispatchRoute::HostF64Generic,
                )?);
            }
            CompositeCandidateValues::Raster(values) => {
                let layout = values.layout()?;
                let descriptor = native_layout_receipt(&values, host_route_for_layout(layout))?;
                receipt.last_source = Some(descriptor);
                let counter = match layout {
                    Layout::SingleBandPacked => &mut receipt.single_band_submissions,
                    Layout::TightlyPackedBip | Layout::PitchedBip => &mut receipt.bip_submissions,
                    Layout::TightlyPackedBsq | Layout::PitchedBsq => &mut receipt.bsq_submissions,
                    Layout::TightlyPackedBil | Layout::PitchedBil => &mut receipt.bil_submissions,
                    Layout::GeneralStrided => &mut receipt.general_submissions,
                };
                *counter = checked_add(*counter, 1, "candidate route count")?;
                let accepted = usize::try_from(accepted_pixels).map_err(|_| {
                    Error::ResourceLimit("accepted candidate count exceeds size_t".into())
                })?;
                let converted_input = accepted
                    .checked_mul(self.plan.candidate.bands)
                    .and_then(|value| value.checked_mul(self.plan.candidate.dtype.size()))
                    .and_then(|value| u64::try_from(value).ok())
                    .ok_or_else(|| {
                        Error::ResourceLimit("native conversion input bytes overflow uint64".into())
                    })?;
                receipt.native_to_f64_input_bytes = checked_add(
                    receipt.native_to_f64_input_bytes,
                    converted_input,
                    "native conversion input bytes",
                )?;
                let converted = accepted
                    .checked_mul(self.plan.candidate.bands)
                    .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
                    .and_then(|value| u64::try_from(value).ok())
                    .ok_or_else(|| {
                        Error::ResourceLimit(
                            "native conversion output bytes overflow uint64".into(),
                        )
                    })?;
                receipt.native_to_f64_output_bytes = checked_add(
                    receipt.native_to_f64_output_bytes,
                    converted,
                    "native conversion output bytes",
                )?;
                // Float32 non-finite rejection can short-circuit a band's
                // native-to-f64 accessor sequence. The byte totals remain a
                // conservative submitted logical bound, but are not exact
                // dynamic conversion counts in that case.
                if self.plan.candidate.dtype == DataType::F32 && accepted_pixels != 0 {
                    receipt.semantic_conversion_bytes_exact = false;
                }
            }
        }
        Ok(receipt)
    }

    fn validate_order(&self, provenance: Provenance) -> Result<()> {
        if self.plan.policy.duplicate_scenes == DuplicateScenePolicy::Reject
            && self.seen_scene_ids.contains(&provenance.scene_id)
        {
            return Err(Error::InvalidArgument(format!(
                "duplicate scene ID {} in composite pass {}",
                provenance.scene_id,
                self.current_pass(),
            )));
        }
        if self.plan.policy.scene_order == SceneOrderPolicy::StrictlyIncreasingOrdinal
            && self
                .last_ordinal
                .is_some_and(|previous| provenance.scene_ordinal <= previous)
        {
            return Err(Error::InvalidArgument(format!(
                "scene ordinal {} is not strictly greater than the previous ordinal {}",
                provenance.scene_ordinal,
                self.last_ordinal.expect("checked present"),
            )));
        }
        Ok(())
    }

    fn commit_order(&mut self, provenance: Provenance) {
        if self.plan.policy.duplicate_scenes == DuplicateScenePolicy::Reject {
            self.seen_scene_ids.insert(provenance.scene_id);
        }
        self.last_ordinal = Some(provenance.scene_ordinal);
    }

    fn validate_replay(&self, token: CompositeReplayToken) -> Result<()> {
        if self.current_pass() == 0 {
            return Ok(());
        }
        let expected = self.replay.get(self.replay_cursor).ok_or_else(|| {
            Error::InvalidArgument(
                "composite replay contains more candidates than the first pass".into(),
            )
        })?;
        if expected.provenance != token.provenance {
            return Err(Error::InvalidArgument(format!(
                "composite replay candidate {} identity/order does not match the first pass",
                self.replay_cursor
            )));
        }
        if expected.content_hash != token.content_hash {
            return Err(Error::InvalidArgument(format!(
                "composite replay candidate {} content does not match the first pass",
                self.replay_cursor
            )));
        }
        Ok(())
    }

    fn commit_replay(&mut self, token: CompositeReplayToken) {
        if self.current_pass() == 0 {
            if self.plan.reducer.pass_count() > 1 {
                self.replay.push(token);
            }
        } else {
            self.replay_cursor += 1;
        }
    }

    fn prepare_effective_validity(
        &mut self,
        candidate: &CompositeCandidate<'_>,
    ) -> Result<(bool, u64, RejectionCounts)> {
        let pixels = self.layout.pixel_count;
        if candidate.validity.is_none() && candidate.status.is_none() {
            return Ok((false, pixels_as_u64(pixels)?, RejectionCounts::default()));
        }
        let upstream_policy = self.plan.policy.upstream_failures;
        let bitmap = self.effective_validity.as_mut_slice();
        let mut retained_upstream_status = self
            .retained_upstream_status
            .as_mut()
            .map(CompositeScratch::as_mut_slice);
        bitmap.fill(0);
        let mut accepted = 0u64;
        let mut rejected = RejectionCounts::default();
        for index in 0..pixels {
            let status = candidate
                .status
                .map_or(CandidateStatus::Valid, |values| values[index]);
            let validity = candidate
                .validity
                .is_none_or(|values| get_bit(values, index));
            if status == CandidateStatus::Valid && validity {
                set_bit(bitmap, index);
                accepted = checked_add(accepted, 1, "accepted candidate pixel count")?;
            } else if status != CandidateStatus::Valid {
                if let Some(retained) = retained_upstream_status.as_deref_mut() {
                    if retained[index] == CandidateStatus::Valid as u8 {
                        retained[index] = CompositePixelStatus::from(status) as u8;
                    }
                }
                record_status_rejection(&mut rejected, status, upstream_policy)?;
            } else {
                rejected.validity_mask = checked_add(
                    rejected.validity_mask,
                    1,
                    "candidate validity rejection count",
                )?;
            }
        }
        Ok((true, accepted, rejected))
    }

    fn receipt_after_accumulation(
        &self,
        accepted: u64,
        rejected: RejectionCounts,
    ) -> Result<CompositeReceipt> {
        let pixels = pixels_as_u64(self.layout.pixel_count)?;
        let current_pass = self.active_session()?.current_pass();
        let next_submissions = checked_add(
            self.receipt.candidate_submissions,
            1,
            "candidate submission count",
        )?;
        let next_primary = if current_pass == 0 {
            checked_add(
                self.receipt.primary_candidates,
                1,
                "primary candidate count",
            )?
        } else {
            self.receipt.primary_candidates
        };
        let next_replay = if current_pass == 0 {
            self.receipt.replay_candidates
        } else {
            checked_add(self.receipt.replay_candidates, 1, "replay candidate count")?
        };
        let next_pixels = checked_add(
            self.receipt.candidate_pixel_submissions,
            pixels,
            "candidate pixel submission count",
        )?;
        let next_accepted = checked_add(
            self.receipt.accepted_candidate_pixels,
            accepted,
            "accepted candidate pixel count",
        )?;
        let next_rejections = add_rejections(self.receipt.rejections, rejected)?;
        let mut receipt = self.receipt.clone();
        receipt.candidate_submissions = next_submissions;
        receipt.primary_candidates = next_primary;
        receipt.replay_candidates = next_replay;
        receipt.candidate_pixel_submissions = next_pixels;
        receipt.accepted_candidate_pixels = next_accepted;
        receipt.rejections = next_rejections;
        Ok(receipt)
    }

    fn validate_complete_replay(&self) -> Result<()> {
        let session = self.active_session()?;
        if session.current_pass() + 1 != self.receipt.required_passes {
            return Err(Error::InvalidArgument(format!(
                "composite reducer needs {} passes but finalization was requested during pass {}",
                self.receipt.required_passes,
                session.current_pass(),
            )));
        }
        if session.current_pass() > 0
            && (Some(session.accumulated_candidates()) != self.first_pass_candidates
                || self.replay_cursor != self.replay.len())
        {
            return Err(Error::InvalidArgument(format!(
                "composite replay is incomplete: saw {} candidates, expected {}",
                session.accumulated_candidates(),
                self.first_pass_candidates.expect("set after first pass"),
            )));
        }
        Ok(())
    }

    fn validate_output(&self, output: &CompositeOutputMut<'_>) -> Result<()> {
        let pixels = self.layout.pixel_count;
        let values = pixels.checked_mul(self.plan.output.bands).ok_or_else(|| {
            Error::ResourceLimit("composite output value count overflows size_t".into())
        })?;
        require_extent(output.values.len(), values, "composite output values")?;
        require_extent(
            output.validity.len(),
            pixels.div_ceil(8),
            "composite output validity",
        )?;
        require_extent(output.status.len(), pixels, "composite output status")?;
        require_extent(output.count.len(), pixels, "composite output count")?;
        validate_optional_output(
            output.scene_id.as_deref(),
            self.plan.products.scene_id,
            pixels,
            "selected scene ID",
        )?;
        validate_optional_output(
            output.timestamp.as_deref(),
            self.plan.products.timestamp,
            pixels,
            "selected timestamp",
        )?;
        validate_optional_output(
            output.scene_ordinal.as_deref(),
            self.plan.products.scene_ordinal,
            pixels,
            "selected scene ordinal",
        )?;
        validate_optional_output(
            output.selected_key.as_deref(),
            self.plan.products.selected_key,
            pixels,
            "selected key",
        )?;
        validate_optional_output(
            output.uncertainty.as_deref(),
            self.plan.products.uncertainty,
            values,
            "uncertainty",
        )?;
        Ok(())
    }

    fn validate_raster_output(&self, output: &CompositeRasterOutputMut<'_>) -> Result<()> {
        if self.plan.reducer.output_precision() != OutputPrecision::Native {
            return Err(Error::InvalidArgument(
                "native raster finalization requires native reducer output precision".into(),
            ));
        }
        self.validate_output_raster(&output.values, "composite output values")?;
        let pixels = self.layout.pixel_count;
        require_extent(
            output.validity.len(),
            pixels.div_ceil(8),
            "composite output validity",
        )?;
        require_extent(output.status.len(), pixels, "composite output status")?;
        require_extent(output.count.len(), pixels, "composite output count")?;
        validate_optional_output(
            output.scene_id.as_deref(),
            self.plan.products.scene_id,
            pixels,
            "selected scene ID",
        )?;
        validate_optional_output(
            output.timestamp.as_deref(),
            self.plan.products.timestamp,
            pixels,
            "selected timestamp",
        )?;
        validate_optional_output(
            output.scene_ordinal.as_deref(),
            self.plan.products.scene_ordinal,
            pixels,
            "selected scene ordinal",
        )?;
        validate_optional_output(
            output.selected_key.as_deref(),
            self.plan.products.selected_key,
            pixels,
            "selected key",
        )?;
        match (self.plan.products.uncertainty, output.uncertainty.as_ref()) {
            (true, Some(values)) => self.validate_output_raster(values, "uncertainty")?,
            (true, None) => {
                return Err(Error::Buffer(
                    "composite plan requires an uncertainty output raster".into(),
                ));
            }
            (false, Some(_)) => {
                return Err(Error::InvalidArgument(
                    "composite plan did not request an uncertainty output".into(),
                ));
            }
            (false, None) => {}
        }
        Ok(())
    }

    fn validate_output_raster(&self, output: &RasterMut<'_>, name: &str) -> Result<()> {
        if output.width != self.layout.tile.width
            || output.height != self.layout.tile.height
            || output.bands != self.plan.output.bands
            || output.dtype != self.plan.output.dtype
        {
            return Err(Error::InvalidArgument(format!(
                "{name} {}x{}x{} {:?} does not match tile/schema {}x{}x{} {:?}",
                output.width,
                output.height,
                output.bands,
                output.dtype,
                self.layout.tile.width,
                self.layout.tile.height,
                self.plan.output.bands,
                self.plan.output.dtype
            )));
        }
        Ok(())
    }
}
