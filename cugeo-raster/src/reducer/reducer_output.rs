// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl ReducerHostSession<'_> {
    fn build_output(&mut self) -> Result<ReducerOutput> {
        let value_len = self
            .pixel_count
            .checked_mul(self.reducer.bands())
            .ok_or_else(|| Error::ResourceLimit("reducer output length overflows size_t".into()))?;
        let mut values = vec![self.reducer.fill(); value_len];
        let mut validity = vec![0_u8; self.pixel_count.div_ceil(8)];
        let mut status = vec![ReducerStatus::NoObservations; self.pixel_count];
        let mut count = vec![0_u64; self.pixel_count];
        let mut scene_id = self
            .reducer
            .supports_provenance()
            .then(|| vec![NO_SCENE_ID; self.pixel_count]);
        let mut timestamp = self
            .reducer
            .supports_provenance()
            .then(|| vec![NO_TIMESTAMP; self.pixel_count]);
        let mut scene_ordinal = self
            .reducer
            .supports_provenance()
            .then(|| vec![NO_SCENE_ORDINAL; self.pixel_count]);
        let mut selected_key = self
            .reducer
            .supports_selected_key()
            .then(|| vec![f64::NAN; self.pixel_count]);
        let mut uncertainty = self
            .reducer
            .supports_uncertainty()
            .then(|| vec![self.reducer.fill(); value_len]);

        {
            let mut output =
                ReducerOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
            output.scene_id = scene_id.as_deref_mut();
            output.timestamp = timestamp.as_deref_mut();
            output.scene_ordinal = scene_ordinal.as_deref_mut();
            output.selected_key = selected_key.as_deref_mut();
            output.uncertainty = uncertainty.as_deref_mut();
            self.write_f64_output(&mut output);
        }

        Ok(ReducerOutput {
            pixel_count: self.pixel_count,
            bands: self.reducer.bands(),
            values,
            validity,
            status,
            count,
            scene_id,
            timestamp,
            scene_ordinal,
            selected_key,
            uncertainty,
        })
    }

    fn validate_f64_output(&self, output: &ReducerOutputMut<'_>) -> Result<()> {
        let values = self
            .pixel_count
            .checked_mul(self.reducer.bands())
            .ok_or_else(|| Error::ResourceLimit("reducer output length overflows size_t".into()))?;
        require_output_extent(output.values.len(), values, "reducer output values")?;
        require_output_extent(
            output.validity.len(),
            self.pixel_count.div_ceil(8),
            "reducer output validity",
        )?;
        require_output_extent(
            output.status.len(),
            self.pixel_count,
            "reducer output status",
        )?;
        require_output_extent(output.count.len(), self.pixel_count, "reducer output count")?;
        validate_output_product(
            output.scene_id.as_deref(),
            self.reducer.supports_provenance(),
            self.pixel_count,
            "selected scene ID",
        )?;
        validate_output_product(
            output.timestamp.as_deref(),
            self.reducer.supports_provenance(),
            self.pixel_count,
            "selected timestamp",
        )?;
        validate_output_product(
            output.scene_ordinal.as_deref(),
            self.reducer.supports_provenance(),
            self.pixel_count,
            "selected scene ordinal",
        )?;
        validate_output_product(
            output.selected_key.as_deref(),
            self.reducer.supports_selected_key(),
            self.pixel_count,
            "selected key",
        )?;
        validate_output_product(
            output.uncertainty.as_deref(),
            self.reducer.supports_uncertainty(),
            values,
            "uncertainty",
        )
    }

    fn validate_raster_output(&self, output: &ReducerRasterOutputMut<'_>) -> Result<()> {
        if self.reducer.output_precision() != OutputPrecision::Native {
            return Err(Error::InvalidArgument(
                "native raster finalization requires native reducer output precision".into(),
            ));
        }
        self.validate_output_raster(&output.values, "reducer output values")?;
        require_output_extent(
            output.validity.len(),
            self.pixel_count.div_ceil(8),
            "reducer output validity",
        )?;
        require_output_extent(
            output.status.len(),
            self.pixel_count,
            "reducer output status",
        )?;
        require_output_extent(output.count.len(), self.pixel_count, "reducer output count")?;
        validate_output_product(
            output.scene_id.as_deref(),
            self.reducer.supports_provenance(),
            self.pixel_count,
            "selected scene ID",
        )?;
        validate_output_product(
            output.timestamp.as_deref(),
            self.reducer.supports_provenance(),
            self.pixel_count,
            "selected timestamp",
        )?;
        validate_output_product(
            output.scene_ordinal.as_deref(),
            self.reducer.supports_provenance(),
            self.pixel_count,
            "selected scene ordinal",
        )?;
        validate_output_product(
            output.selected_key.as_deref(),
            self.reducer.supports_selected_key(),
            self.pixel_count,
            "selected key",
        )?;
        if let Some(uncertainty) = output.uncertainty.as_ref() {
            if !self.reducer.supports_uncertainty() {
                return Err(Error::InvalidArgument(
                    "reducer does not produce uncertainty".into(),
                ));
            }
            self.validate_output_raster(uncertainty, "uncertainty")?;
        }
        Ok(())
    }

    fn validate_output_raster(&self, output: &RasterMut<'_>, name: &str) -> Result<()> {
        let pixels = output
            .width
            .checked_mul(output.height)
            .ok_or_else(|| Error::ResourceLimit(format!("{name} pixel count overflows size_t")))?;
        if pixels != self.pixel_count
            || output.bands != self.reducer.bands()
            || output.dtype != self.reducer.dtype()
        {
            return Err(Error::InvalidArgument(format!(
                "{name} shape/schema {}x{}x{} {:?} does not match {}/{} {:?}",
                output.width,
                output.height,
                output.bands,
                output.dtype,
                self.pixel_count,
                self.reducer.bands(),
                self.reducer.dtype()
            )));
        }
        Ok(())
    }

    fn write_f64_output(&mut self, output: &mut ReducerOutputMut<'_>) {
        for pixel in 0..self.pixel_count {
            set_bit(output.validity, pixel, false);
            output.status.set(pixel, ReducerStatus::NoObservations);
            let observations = self.read_u32(StateRegionKind::ObservationCount, pixel);
            output.count[pixel] = u64::from(observations);
            let start = pixel * self.reducer.bands();
            output.values[start..start + self.reducer.bands()].fill(self.reducer.fill());
            if let Some(values) = output.scene_id.as_deref_mut() {
                values[pixel] = NO_SCENE_ID;
            }
            if let Some(values) = output.timestamp.as_deref_mut() {
                values[pixel] = NO_TIMESTAMP;
            }
            if let Some(values) = output.scene_ordinal.as_deref_mut() {
                values[pixel] = NO_SCENE_ORDINAL;
            }
            if let Some(values) = output.selected_key.as_deref_mut() {
                values[pixel] = f64::NAN;
            }
            if let Some(values) = output.uncertainty.as_deref_mut() {
                values[start..start + self.reducer.bands()].fill(self.reducer.fill());
            }
            if !self.prepare_output_pixel(pixel, observations) {
                if self.failed(pixel) {
                    output.status.set(pixel, ReducerStatus::NumericalFailure);
                }
                continue;
            }
            for band in 0..self.reducer.bands() {
                let value = self
                    .final_value(pixel, band, observations)
                    .expect("output pixel was validated");
                output.values[start + band] = value;
                if let Some(values) = output.uncertainty.as_deref_mut() {
                    values[start + band] = value;
                }
            }
            self.write_common_valid_outputs(
                pixel,
                output.validity,
                &mut output.status,
                output.scene_id.as_deref_mut(),
                output.timestamp.as_deref_mut(),
                output.scene_ordinal.as_deref_mut(),
                output.selected_key.as_deref_mut(),
            );
        }
    }

    fn write_raster_output(&mut self, output: &mut ReducerRasterOutputMut<'_>) {
        for pixel in 0..self.pixel_count {
            let row = pixel / output.values.width;
            let column = pixel % output.values.width;
            set_bit(output.validity, pixel, false);
            output.status.set(pixel, ReducerStatus::NoObservations);
            let observations = self.read_u32(StateRegionKind::ObservationCount, pixel);
            output.count[pixel] = u64::from(observations);
            for band in 0..self.reducer.bands() {
                // Output raster construction validated every written element.
                unsafe {
                    output.values.set(row, column, band, self.reducer.fill());
                }
            }
            if let Some(values) = output.scene_id.as_deref_mut() {
                values[pixel] = NO_SCENE_ID;
            }
            if let Some(values) = output.timestamp.as_deref_mut() {
                values[pixel] = NO_TIMESTAMP;
            }
            if let Some(values) = output.scene_ordinal.as_deref_mut() {
                values[pixel] = NO_SCENE_ORDINAL;
            }
            if let Some(values) = output.selected_key.as_deref_mut() {
                values[pixel] = f64::NAN;
            }
            if let Some(uncertainty) = output.uncertainty.as_mut() {
                for band in 0..self.reducer.bands() {
                    unsafe { uncertainty.set(row, column, band, self.reducer.fill()) };
                }
            }
            if !self.prepare_output_pixel(pixel, observations) {
                if self.failed(pixel) {
                    output.status.set(pixel, ReducerStatus::NumericalFailure);
                }
                continue;
            }
            for band in 0..self.reducer.bands() {
                let value = self
                    .final_value(pixel, band, observations)
                    .expect("output pixel was validated");
                unsafe { output.values.set(row, column, band, value) };
                if let Some(uncertainty) = output.uncertainty.as_mut() {
                    unsafe { uncertainty.set(row, column, band, value) };
                }
            }
            self.write_common_valid_outputs(
                pixel,
                output.validity,
                &mut output.status,
                output.scene_id.as_deref_mut(),
                output.timestamp.as_deref_mut(),
                output.scene_ordinal.as_deref_mut(),
                output.selected_key.as_deref_mut(),
            );
        }
    }

    fn prepare_output_pixel(&mut self, pixel: usize, observations: u32) -> bool {
        if self.failed(pixel) || observations == 0 {
            return false;
        }
        if self.reducer.supports_provenance() && !self.selected(pixel) {
            self.mark_numerical_failure(pixel);
            return false;
        }
        if (0..self.reducer.bands())
            .any(|band| self.final_value(pixel, band, observations).is_none())
        {
            self.mark_numerical_failure(pixel);
            return false;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn write_common_valid_outputs(
        &self,
        pixel: usize,
        validity: &mut [u8],
        status: &mut ReducerStatusOutputMut<'_>,
        scene_id: Option<&mut [u64]>,
        timestamp: Option<&mut [i64]>,
        scene_ordinal: Option<&mut [u64]>,
        selected_key: Option<&mut [f64]>,
    ) {
        set_bit(validity, pixel, true);
        status.set(pixel, ReducerStatus::Valid);
        if scene_id.is_some() || timestamp.is_some() || scene_ordinal.is_some() {
            let provenance = self.read_provenance(pixel);
            if let Some(ids) = scene_id {
                ids[pixel] = provenance.scene_id;
            }
            if let Some(times) = timestamp {
                times[pixel] = provenance.timestamp;
            }
            if let Some(ordinals) = scene_ordinal {
                ordinals[pixel] = provenance.scene_ordinal;
            }
        }
        if let Some(keys) = selected_key {
            keys[pixel] = self.final_selected_key(pixel);
        }
    }

    fn final_value(&self, pixel: usize, band: usize, count: u32) -> Option<f64> {
        match &self.reducer.0.implementation {
            ReducerImpl::FirstLast { .. }
            | ReducerImpl::MinMax { .. }
            | ReducerImpl::ArgBest(_)
            | ReducerImpl::Medoid { .. }
            | ReducerImpl::GapFill(_) => {
                Some(self.read_native(pixel * self.reducer.bands() + band))
            }
            ReducerImpl::Moments(moment) => {
                let output_precision = match moment {
                    MomentsImpl::Sum { output, .. }
                    | MomentsImpl::Count { output }
                    | MomentsImpl::Mean { output, .. }
                    | MomentsImpl::Variance { output, .. } => *output,
                };
                let logical = pixel * self.reducer.bands() + band;
                let value = match moment {
                    MomentsImpl::Sum { accumulation, .. } => match accumulation {
                        AccumulationPrecision::CheckedU64 => {
                            self.read_u64(StateRegionKind::IntegerSum, logical) as f64
                        }
                        AccumulationPrecision::F64 => self.read_f64(StateRegionKind::Sum, logical),
                    },
                    MomentsImpl::Count { .. } => f64::from(count),
                    MomentsImpl::Mean { accumulation, .. } => {
                        let sum = match accumulation {
                            AccumulationPrecision::CheckedU64 => {
                                self.read_u64(StateRegionKind::IntegerSum, logical) as f64
                            }
                            AccumulationPrecision::F64 => {
                                self.read_f64(StateRegionKind::Sum, logical)
                            }
                        };
                        sum / f64::from(count)
                    }
                    MomentsImpl::Variance {
                        mode,
                        standard_deviation,
                        ..
                    } => {
                        let denominator = match mode {
                            VarianceMode::Population => f64::from(count),
                            VarianceMode::Sample if count > 1 => f64::from(count - 1),
                            VarianceMode::Sample => return None,
                        };
                        let variance = self.read_f64(StateRegionKind::M2, logical) / denominator;
                        if *standard_deviation {
                            variance.sqrt()
                        } else {
                            variance
                        }
                    }
                };
                convert_output(value, output_precision, self.reducer.dtype())
            }
            ReducerImpl::RadixQuantile(spec) => {
                debug_assert_eq!(band, 0);
                let key = self.read_u32(StateRegionKind::QuantileKey, pixel);
                let value = decode_ordered_key(
                    spec.key_dtype,
                    key,
                    self.layout
                        .region(StateRegionKind::QuantileZeroWitness)
                        .map(|_| self.read_u8(StateRegionKind::QuantileZeroWitness, pixel)),
                );
                convert_output(value, spec.output, self.reducer.dtype())
            }
        }
    }

    fn final_selected_key(&self, pixel: usize) -> f64 {
        match &self.reducer.0.implementation {
            ReducerImpl::ArgBest(_) | ReducerImpl::GapFill(_) => {
                self.read_f64(StateRegionKind::SelectedKey, pixel)
            }
            ReducerImpl::Medoid { .. } => self.read_f64(StateRegionKind::MedoidDistance, pixel),
            ReducerImpl::RadixQuantile(spec) => decode_ordered_key(
                spec.key_dtype,
                self.read_u32(StateRegionKind::QuantileKey, pixel),
                self.layout
                    .region(StateRegionKind::QuantileZeroWitness)
                    .map(|_| self.read_u8(StateRegionKind::QuantileZeroWitness, pixel)),
            ),
            _ => f64::NAN,
        }
    }

    fn region(&self, kind: StateRegionKind) -> StateRegion {
        self.layout
            .region(kind)
            .unwrap_or_else(|| panic!("missing reducer state region {kind:?}"))
    }

    fn flag(&self, kind: StateRegionKind, index: usize) -> bool {
        let region = self.region(kind);
        self.workspace.as_slice()[region.offset + index] != 0
    }

    fn set_flag(&mut self, kind: StateRegionKind, index: usize, value: bool) {
        let region = self.region(kind);
        self.workspace.as_mut_slice()[region.offset + index] = u8::from(value);
    }

    fn read_u8(&self, kind: StateRegionKind, index: usize) -> u8 {
        let region = self.region(kind);
        self.workspace.as_slice()[region.offset + index]
    }

    fn write_u8(&mut self, kind: StateRegionKind, index: usize, value: u8) {
        let region = self.region(kind);
        self.workspace.as_mut_slice()[region.offset + index] = value;
    }

    fn read_u32(&self, kind: StateRegionKind, index: usize) -> u32 {
        let region = self.region(kind);
        let offset = region.offset + index * 4;
        u32::from_ne_bytes(
            self.workspace.as_slice()[offset..offset + 4]
                .try_into()
                .expect("u32 state extent"),
        )
    }

    fn write_u32(&mut self, kind: StateRegionKind, index: usize, value: u32) {
        let region = self.region(kind);
        let offset = region.offset + index * 4;
        self.workspace.as_mut_slice()[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
    }

    fn read_u64(&self, kind: StateRegionKind, index: usize) -> u64 {
        let region = self.region(kind);
        let offset = region.offset + index * 8;
        u64::from_ne_bytes(
            self.workspace.as_slice()[offset..offset + 8]
                .try_into()
                .expect("u64 state extent"),
        )
    }

    fn write_u64(&mut self, kind: StateRegionKind, index: usize, value: u64) {
        let region = self.region(kind);
        let offset = region.offset + index * 8;
        self.workspace.as_mut_slice()[offset..offset + 8].copy_from_slice(&value.to_ne_bytes());
    }

    fn read_i64(&self, kind: StateRegionKind, index: usize) -> i64 {
        let region = self.region(kind);
        let offset = region.offset + index * 8;
        i64::from_ne_bytes(
            self.workspace.as_slice()[offset..offset + 8]
                .try_into()
                .expect("i64 state extent"),
        )
    }

    fn write_i64(&mut self, kind: StateRegionKind, index: usize, value: i64) {
        let region = self.region(kind);
        let offset = region.offset + index * 8;
        self.workspace.as_mut_slice()[offset..offset + 8].copy_from_slice(&value.to_ne_bytes());
    }

    fn read_f64(&self, kind: StateRegionKind, index: usize) -> f64 {
        f64::from_bits(self.read_u64(kind, index))
    }

    fn write_f64(&mut self, kind: StateRegionKind, index: usize, value: f64) {
        self.write_u64(kind, index, value.to_bits());
    }

    fn read_native(&self, logical: usize) -> f64 {
        let region = self.region(StateRegionKind::Values);
        let offset = region.offset + logical * self.reducer.dtype().size();
        match self.reducer.dtype() {
            DataType::U8 => f64::from(self.workspace.as_slice()[offset]),
            DataType::U16 => f64::from(u16::from_ne_bytes(
                self.workspace.as_slice()[offset..offset + 2]
                    .try_into()
                    .expect("u16 state extent"),
            )),
            DataType::F32 => f64::from(f32::from_bits(u32::from_ne_bytes(
                self.workspace.as_slice()[offset..offset + 4]
                    .try_into()
                    .expect("f32 state extent"),
            ))),
        }
    }

    fn write_native(&mut self, logical: usize, value: f64) {
        let region = self.region(StateRegionKind::Values);
        let offset = region.offset + logical * self.reducer.dtype().size();
        match self.reducer.dtype() {
            DataType::U8 => self.workspace.as_mut_slice()[offset] = value as u8,
            DataType::U16 => self.workspace.as_mut_slice()[offset..offset + 2]
                .copy_from_slice(&(value as u16).to_ne_bytes()),
            DataType::F32 => self.workspace.as_mut_slice()[offset..offset + 4]
                .copy_from_slice(&(value as f32).to_bits().to_ne_bytes()),
        }
    }

    fn store_candidate_values(&mut self, candidate: &ReducerCandidate<'_>, pixel: usize) {
        for band in 0..self.reducer.bands() {
            let logical = pixel * self.reducer.bands() + band;
            self.write_native(
                logical,
                candidate.values.value(pixel, band, self.reducer.bands()),
            );
        }
    }

    fn store_provenance(&mut self, pixel: usize, provenance: Provenance) {
        self.write_u64(StateRegionKind::SelectedSceneId, pixel, provenance.scene_id);
        self.write_i64(
            StateRegionKind::SelectedTimestamp,
            pixel,
            provenance.timestamp,
        );
        self.write_u64(
            StateRegionKind::SelectedSceneOrdinal,
            pixel,
            provenance.scene_ordinal,
        );
    }

    fn read_provenance(&self, pixel: usize) -> Provenance {
        Provenance {
            scene_id: self.read_u64(StateRegionKind::SelectedSceneId, pixel),
            timestamp: self.read_i64(StateRegionKind::SelectedTimestamp, pixel),
            scene_ordinal: self.read_u64(StateRegionKind::SelectedSceneOrdinal, pixel),
        }
    }
}
