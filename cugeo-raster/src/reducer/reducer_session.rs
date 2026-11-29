// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl<'a> ReducerHostSession<'a> {
    fn initialize(
        reducer: Reducer,
        pixel_count: usize,
        layout: ReducerStateLayout,
        mut workspace: Workspace<'a>,
    ) -> Result<Self> {
        workspace.as_mut_slice()[..layout.bytes].fill(0);
        let status = layout
            .region(StateRegionKind::Status)
            .ok_or_else(|| Error::Internal("reducer status region is missing".into()))?;
        workspace.as_mut_slice()[status.offset..status.offset + status.bytes]
            .fill(ReducerStatus::NoObservations as u8);
        Ok(Self {
            reducer,
            pixel_count,
            layout,
            workspace,
            current_pass: 0,
            candidates_this_pass: 0,
            replay_cursor: 0,
            replay: Vec::new(),
            seen_scene_ids: HashSet::new(),
            last_scene_ordinal: None,
        })
    }

    pub fn reducer(&self) -> &Reducer {
        &self.reducer
    }

    pub fn pixel_count(&self) -> usize {
        self.pixel_count
    }

    pub fn current_pass(&self) -> usize {
        self.current_pass
    }

    pub fn accumulated_candidates(&self) -> usize {
        self.candidates_this_pass
    }

    pub fn workspace(&self) -> &[u8] {
        &self.workspace.as_slice()[..self.layout.bytes]
    }

    pub fn workspace_mut(&mut self) -> &mut [u8] {
        let bytes = self.layout.bytes;
        &mut self.workspace.as_mut_slice()[..bytes]
    }

    pub fn layout(&self) -> &ReducerStateLayout {
        &self.layout
    }

    pub fn accumulate(&mut self, candidate: &ReducerCandidate<'_>) -> Result<()> {
        self.validate_candidate(candidate)?;
        let content_hash = if self.reducer.pass_count() > 1 {
            candidate_fingerprint(candidate, self.pixel_count)
        } else {
            0
        };
        self.accumulate_validated(candidate, content_hash)
    }

    /// Accumulate a candidate whose replay digest was computed by the owning
    /// composite session. This keeps multipass validation authoritative while
    /// avoiding a second full candidate scan.
    pub(crate) fn accumulate_prehashed(
        &mut self,
        candidate: &ReducerCandidate<'_>,
        content_hash: u64,
    ) -> Result<()> {
        self.validate_candidate(candidate)?;
        self.accumulate_validated(candidate, content_hash)
    }

    fn accumulate_validated(
        &mut self,
        candidate: &ReducerCandidate<'_>,
        content_hash: u64,
    ) -> Result<()> {
        let next_candidates = self.candidates_this_pass.checked_add(1).ok_or_else(|| {
            Error::ResourceLimit("candidate submission count overflows size_t".into())
        })?;
        let next_replay_cursor = if self.current_pass > 0 {
            Some(
                self.replay_cursor
                    .checked_add(1)
                    .ok_or_else(|| Error::ResourceLimit("replay cursor overflows size_t".into()))?,
            )
        } else {
            None
        };
        let token = ReplayToken {
            provenance: candidate.provenance,
            content_hash,
        };
        self.validate_replay_token(token)?;

        let implementation = self.reducer.0.implementation.clone();
        match implementation {
            ReducerImpl::FirstLast { last } => self.accumulate_first_last(candidate, last),
            ReducerImpl::MinMax { maximum } => self.accumulate_min_max(candidate, maximum),
            ReducerImpl::Moments(moment) => self.accumulate_moments(candidate, &moment),
            ReducerImpl::ArgBest(argument) => self.accumulate_arg_best(candidate, &argument),
            ReducerImpl::RadixQuantile(spec) => self.accumulate_quantile(candidate, spec),
            ReducerImpl::Medoid { ties } => self.accumulate_medoid(candidate, ties),
            ReducerImpl::GapFill(spec) => self.accumulate_gap_fill(candidate, spec),
        }
        self.candidates_this_pass = next_candidates;
        if let Some(cursor) = next_replay_cursor {
            self.replay_cursor = cursor;
        }
        Ok(())
    }

    pub fn next_pass(&mut self) -> Result<()> {
        if self.current_pass + 1 >= self.reducer.pass_count() {
            return Err(Error::InvalidArgument(
                "reducer has no remaining replay pass".into(),
            ));
        }
        self.validate_pass_complete()?;
        let implementation = self.reducer.0.implementation.clone();
        match implementation {
            ReducerImpl::RadixQuantile(_) => self.select_radix_digit()?,
            ReducerImpl::Medoid { .. } if self.current_pass == 0 => self.prepare_medoid_replay(),
            _ => {}
        }
        self.current_pass += 1;
        self.candidates_this_pass = 0;
        self.replay_cursor = 0;
        Ok(())
    }

    pub fn finalize(mut self) -> Result<ReducerOutput> {
        self.prepare_finalize()?;
        self.build_output()
    }

    /// Finalize directly into caller-owned binary64 buffers. All extents and
    /// optional-product contracts are validated before output or reducer state
    /// is modified.
    pub fn finalize_into(mut self, output: &mut ReducerOutputMut<'_>) -> Result<()> {
        self.validate_f64_output(output)?;
        self.prepare_finalize()?;
        self.write_f64_output(output);
        Ok(())
    }

    /// Finalize directly into a caller-owned positive-stride native raster.
    /// F64-output reducers must use [`Self::finalize_into`] instead.
    pub fn finalize_into_raster(mut self, output: &mut ReducerRasterOutputMut<'_>) -> Result<()> {
        self.validate_raster_output(output)?;
        self.prepare_finalize()?;
        self.write_raster_output(output);
        Ok(())
    }

    fn prepare_finalize(&mut self) -> Result<()> {
        if self.current_pass + 1 != self.reducer.pass_count() {
            return Err(Error::InvalidArgument(format!(
                "reducer finalization requires pass {} but session is on pass {}",
                self.reducer.pass_count(),
                self.current_pass + 1
            )));
        }
        self.validate_pass_complete()?;
        if matches!(self.reducer.0.implementation, ReducerImpl::RadixQuantile(_)) {
            self.select_radix_digit()?;
        }
        Ok(())
    }

    fn validate_candidate(&self, candidate: &ReducerCandidate<'_>) -> Result<()> {
        let expected_values = self
            .pixel_count
            .checked_mul(self.reducer.bands())
            .ok_or_else(|| {
                Error::ResourceLimit("candidate value length overflows size_t".into())
            })?;
        match candidate.values {
            ReducerCandidateValues::F64(values) if values.len() != expected_values => {
                return Err(Error::InvalidArgument(format!(
                    "candidate needs {expected_values} pixel-major values but has {}",
                    values.len()
                )));
            }
            ReducerCandidateValues::Raster(values) => {
                let pixels = values.width.checked_mul(values.height).ok_or_else(|| {
                    Error::ResourceLimit("candidate raster pixel count overflows size_t".into())
                })?;
                if pixels != self.pixel_count
                    || values.bands != self.reducer.bands()
                    || values.dtype != self.reducer.dtype()
                {
                    return Err(Error::InvalidArgument(format!(
                        "candidate raster shape/schema {}x{}x{} {:?} does not match {}/{} {:?}",
                        values.width,
                        values.height,
                        values.bands,
                        values.dtype,
                        self.pixel_count,
                        self.reducer.bands(),
                        self.reducer.dtype()
                    )));
                }
            }
            _ => {}
        }
        if candidate
            .validity
            .is_some_and(|bits| bits.len() < self.pixel_count.div_ceil(8))
        {
            return Err(Error::Buffer(
                "candidate validity bitmap is too small".into(),
            ));
        }
        for (name, values) in [
            ("key", candidate.key.map(|values| values.len())),
            ("QA class", candidate.qa_class.map(|values| values.len())),
            ("score", candidate.score.map(|values| values.len())),
            ("metric", candidate.metric.map(|values| values.len())),
        ] {
            if values.is_some_and(|length| length != self.pixel_count) {
                return Err(Error::InvalidArgument(format!(
                    "candidate {name} raster must contain exactly {} values",
                    self.pixel_count
                )));
            }
        }
        match &self.reducer.0.implementation {
            ReducerImpl::ArgBest(ArgBestImpl::Scalar { .. }) if candidate.key.is_none() => {
                return Err(Error::InvalidArgument(
                    "argmin/argmax/maximum-index candidate needs a scalar key raster".into(),
                ));
            }
            ReducerImpl::ArgBest(ArgBestImpl::Lexicographic(_))
                if candidate.qa_class.is_none()
                    || candidate.score.is_none()
                    || candidate.metric.is_none() =>
            {
                return Err(Error::InvalidArgument(
                    "best-pixel candidate needs QA class, score, and metric rasters".into(),
                ));
            }
            ReducerImpl::GapFill(_) if candidate.qa_class.is_none() => {
                return Err(Error::InvalidArgument(
                    "gap-fill candidate needs an ordered class raster".into(),
                ));
            }
            _ => {}
        }
        if candidate.provenance.scene_id == NO_SCENE_ID
            || candidate.provenance.timestamp == NO_TIMESTAMP
            || candidate.provenance.scene_ordinal == NO_SCENE_ORDINAL
        {
            return Err(Error::InvalidArgument(
                "candidate provenance uses a reserved no-selection sentinel".into(),
            ));
        }
        Ok(())
    }

    fn validate_replay_token(&mut self, token: ReplayToken) -> Result<()> {
        if self.current_pass == 0 {
            if self
                .last_scene_ordinal
                .is_some_and(|last| token.provenance.scene_ordinal <= last)
            {
                return Err(Error::InvalidArgument(
                    "candidate scene ordinals must be strictly increasing".into(),
                ));
            }
            if self.seen_scene_ids.contains(&token.provenance.scene_id) {
                return Err(Error::InvalidArgument(format!(
                    "duplicate stable scene ID {}",
                    token.provenance.scene_id
                )));
            }
            self.seen_scene_ids.insert(token.provenance.scene_id);
            self.last_scene_ordinal = Some(token.provenance.scene_ordinal);
            if self.reducer.pass_count() > 1 {
                self.replay.push(token);
            }
            return Ok(());
        }
        let expected = self.replay.get(self.replay_cursor).ok_or_else(|| {
            Error::InvalidArgument("replay contains more candidates than the first pass".into())
        })?;
        if expected.provenance != token.provenance {
            return Err(Error::InvalidArgument(format!(
                "replay candidate {} identity/order does not match first pass",
                self.replay_cursor
            )));
        }
        if expected.content_hash != token.content_hash {
            return Err(Error::InvalidArgument(format!(
                "replay candidate {} content does not match first pass",
                self.replay_cursor
            )));
        }
        Ok(())
    }

    fn validate_pass_complete(&self) -> Result<()> {
        if self.current_pass > 0 && self.replay_cursor != self.replay.len() {
            return Err(Error::InvalidArgument(format!(
                "replay pass consumed {} candidates but first pass contained {}",
                self.replay_cursor,
                self.replay.len()
            )));
        }
        Ok(())
    }

    fn candidate_valid(&self, candidate: &ReducerCandidate<'_>, pixel: usize) -> bool {
        candidate
            .validity
            .is_none_or(|bits| bit_is_set(bits, pixel))
    }

    fn imagery_finite_and_representable(
        &self,
        candidate: &ReducerCandidate<'_>,
        pixel: usize,
    ) -> bool {
        (0..self.reducer.bands()).all(|band| {
            input_value_valid(
                self.reducer.dtype(),
                candidate.values.value(pixel, band, self.reducer.bands()),
            )
        })
    }

    fn record_observation(&mut self, pixel: usize) -> bool {
        // Numerical failure is terminal for this pixel. Later candidates must
        // not mutate counts or any reducer state; CUDA follows the same rule.
        if self.failed(pixel) {
            return false;
        }
        let count = self.read_u32(StateRegionKind::ObservationCount, pixel);
        if count == u32::MAX {
            self.mark_numerical_failure(pixel);
            return false;
        }
        self.write_u32(StateRegionKind::ObservationCount, pixel, count + 1);
        self.set_flag(StateRegionKind::Validity, pixel, true);
        self.write_u8(StateRegionKind::Status, pixel, ReducerStatus::Valid as u8);
        true
    }

    fn mark_numerical_failure(&mut self, pixel: usize) {
        self.set_flag(StateRegionKind::NumericalFailure, pixel, true);
        self.set_flag(StateRegionKind::Validity, pixel, false);
        if self.layout.region(StateRegionKind::Selected).is_some() {
            self.set_flag(StateRegionKind::Selected, pixel, false);
        }
        self.write_u8(
            StateRegionKind::Status,
            pixel,
            ReducerStatus::NumericalFailure as u8,
        );
    }

    fn failed(&self, pixel: usize) -> bool {
        self.flag(StateRegionKind::NumericalFailure, pixel)
    }

    fn selected(&self, pixel: usize) -> bool {
        self.flag(StateRegionKind::Selected, pixel)
    }

    fn accumulate_first_last(&mut self, candidate: &ReducerCandidate<'_>, last: bool) {
        for pixel in 0..self.pixel_count {
            if !self.candidate_valid(candidate, pixel) {
                continue;
            }
            if !self.imagery_finite_and_representable(candidate, pixel) {
                self.mark_numerical_failure(pixel);
                continue;
            }
            if !self.record_observation(pixel) {
                continue;
            }
            if last || !self.selected(pixel) {
                self.store_candidate_values(candidate, pixel);
                self.store_provenance(pixel, candidate.provenance);
                self.set_flag(StateRegionKind::Selected, pixel, true);
            }
        }
    }

    fn accumulate_min_max(&mut self, candidate: &ReducerCandidate<'_>, maximum: bool) {
        for pixel in 0..self.pixel_count {
            if !self.candidate_valid(candidate, pixel) {
                continue;
            }
            if !self.imagery_finite_and_representable(candidate, pixel) {
                self.mark_numerical_failure(pixel);
                continue;
            }
            let first = self.read_u32(StateRegionKind::ObservationCount, pixel) == 0;
            if !self.record_observation(pixel) {
                continue;
            }
            for band in 0..self.reducer.bands() {
                let logical = pixel * self.reducer.bands() + band;
                let candidate_value = candidate.values.value(pixel, band, self.reducer.bands());
                let replace = first || {
                    let current = self.read_native(logical);
                    if maximum {
                        candidate_value > current
                    } else {
                        candidate_value < current
                    }
                };
                if replace {
                    self.write_native(logical, candidate_value);
                }
            }
        }
    }
}
