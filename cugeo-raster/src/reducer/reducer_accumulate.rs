// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl ReducerHostSession<'_> {
    fn accumulate_moments(&mut self, candidate: &ReducerCandidate<'_>, moment: &MomentsImpl) {
        for pixel in 0..self.pixel_count {
            if !self.candidate_valid(candidate, pixel) {
                continue;
            }
            if !self.imagery_finite_and_representable(candidate, pixel) {
                self.mark_numerical_failure(pixel);
                continue;
            }
            let old_count = self.read_u32(StateRegionKind::ObservationCount, pixel);
            if !self.record_observation(pixel) {
                continue;
            }
            if matches!(moment, MomentsImpl::Count { .. }) {
                continue;
            }
            let new_count = old_count + 1;
            for band in 0..self.reducer.bands() {
                let logical = pixel * self.reducer.bands() + band;
                let value = candidate.values.value(pixel, band, self.reducer.bands());
                match moment {
                    MomentsImpl::Sum { accumulation, .. }
                    | MomentsImpl::Mean { accumulation, .. } => match accumulation {
                        AccumulationPrecision::CheckedU64 => {
                            let current = self.read_u64(StateRegionKind::IntegerSum, logical);
                            let addend = value as u64;
                            if let Some(sum) = current.checked_add(addend) {
                                self.write_u64(StateRegionKind::IntegerSum, logical, sum);
                            } else {
                                self.mark_numerical_failure(pixel);
                                break;
                            }
                        }
                        AccumulationPrecision::F64 => {
                            let current = self.read_f64(StateRegionKind::Sum, logical);
                            let sum = current + value;
                            if sum.is_finite() {
                                self.write_f64(StateRegionKind::Sum, logical, sum);
                            } else {
                                self.mark_numerical_failure(pixel);
                                break;
                            }
                        }
                    },
                    MomentsImpl::Variance { .. } => {
                        let mean = self.read_f64(StateRegionKind::Mean, logical);
                        let m2 = self.read_f64(StateRegionKind::M2, logical);
                        let (next_mean, next_m2) = if new_count == 1 {
                            (value, 0.0)
                        } else {
                            let delta = value - mean;
                            let next_mean = mean + delta / f64::from(new_count);
                            let delta2 = value - next_mean;
                            (next_mean, m2 + delta * delta2)
                        };
                        if next_mean.is_finite() && next_m2.is_finite() && next_m2 >= 0.0 {
                            self.write_f64(StateRegionKind::Mean, logical, next_mean);
                            self.write_f64(StateRegionKind::M2, logical, next_m2);
                        } else {
                            self.mark_numerical_failure(pixel);
                            break;
                        }
                    }
                    MomentsImpl::Count { .. } => unreachable!(),
                }
            }
        }
    }

    fn accumulate_arg_best(&mut self, candidate: &ReducerCandidate<'_>, argument: &ArgBestImpl) {
        for pixel in 0..self.pixel_count {
            if !self.candidate_valid(candidate, pixel) {
                continue;
            }
            if !self.imagery_finite_and_representable(candidate, pixel) {
                self.mark_numerical_failure(pixel);
                continue;
            }
            let candidate_key = match argument {
                ArgBestImpl::Scalar { .. } => candidate.key.expect("validated key")[pixel],
                ArgBestImpl::Lexicographic(_) => candidate.score.expect("validated score")[pixel],
            };
            let candidate_metric = match argument {
                ArgBestImpl::Lexicographic(_) => candidate.metric.expect("validated metric")[pixel],
                ArgBestImpl::Scalar { .. } => 0.0,
            };
            if !candidate_key.is_finite() || !candidate_metric.is_finite() {
                self.mark_numerical_failure(pixel);
                continue;
            }
            if !self.record_observation(pixel) {
                continue;
            }
            let replace = if !self.selected(pixel) {
                true
            } else {
                match argument {
                    ArgBestImpl::Scalar {
                        direction, ties, ..
                    } => {
                        let current = self.read_f64(StateRegionKind::SelectedKey, pixel);
                        scalar_better(candidate_key, current, *direction).unwrap_or_else(|| {
                            provenance_better(
                                candidate.provenance,
                                self.read_provenance(pixel),
                                *ties,
                            )
                        })
                    }
                    ArgBestImpl::Lexicographic(spec) => {
                        let qa = candidate.qa_class.expect("validated QA class")[pixel];
                        let current_qa = self.read_u32(StateRegionKind::SelectedQaClass, pixel);
                        scalar_better_u32(qa, current_qa, spec.qa_class)
                            .or_else(|| {
                                scalar_better(
                                    candidate_key,
                                    self.read_f64(StateRegionKind::SelectedScore, pixel),
                                    spec.score,
                                )
                            })
                            .or_else(|| {
                                scalar_better(
                                    candidate_metric,
                                    self.read_f64(StateRegionKind::SelectedMetric, pixel),
                                    spec.metric,
                                )
                            })
                            .unwrap_or_else(|| {
                                provenance_better(
                                    candidate.provenance,
                                    self.read_provenance(pixel),
                                    spec.ties,
                                )
                            })
                    }
                }
            };
            if replace {
                self.store_candidate_values(candidate, pixel);
                self.write_f64(StateRegionKind::SelectedKey, pixel, candidate_key);
                if let ArgBestImpl::Lexicographic(_) = argument {
                    self.write_u32(
                        StateRegionKind::SelectedQaClass,
                        pixel,
                        candidate.qa_class.expect("validated QA class")[pixel],
                    );
                    self.write_f64(StateRegionKind::SelectedScore, pixel, candidate_key);
                    self.write_f64(StateRegionKind::SelectedMetric, pixel, candidate_metric);
                }
                self.store_provenance(pixel, candidate.provenance);
                self.set_flag(StateRegionKind::Selected, pixel, true);
            }
        }
    }

    fn accumulate_quantile(&mut self, candidate: &ReducerCandidate<'_>, spec: QuantileSpec) {
        let total_bits = dtype_bits(spec.key_dtype);
        let shift = total_bits - 4 * (self.current_pass + 1);
        for pixel in 0..self.pixel_count {
            if !self.candidate_valid(candidate, pixel) {
                continue;
            }
            if !self.imagery_finite_and_representable(candidate, pixel) {
                self.mark_numerical_failure(pixel);
                continue;
            }
            let value = candidate.key.map_or_else(
                || candidate.values.value(pixel, 0, self.reducer.bands()),
                |keys| keys[pixel],
            );
            if !input_value_valid(spec.key_dtype, value) {
                self.mark_numerical_failure(pixel);
                continue;
            }
            if self.current_pass == 0 && !self.record_observation(pixel) {
                continue;
            }
            if self.failed(pixel) {
                continue;
            }
            let ordered = ordered_key(spec.key_dtype, value);
            if self.current_pass > 0 {
                let prefix = self.read_u32(StateRegionKind::RadixPrefix, pixel);
                let prefix_mask = relevant_mask(total_bits, self.current_pass * 4);
                if ordered & prefix_mask != prefix & prefix_mask {
                    continue;
                }
            }
            if spec.key_dtype == DataType::F32 && value == 0.0 && self.current_pass == 0 {
                let witness = self.read_u8(StateRegionKind::QuantileZeroWitness, pixel);
                if witness == 0 {
                    self.write_u8(
                        StateRegionKind::QuantileZeroWitness,
                        pixel,
                        if value.is_sign_negative() { 2 } else { 1 },
                    );
                }
            }
            let digit = ((ordered >> shift) & 0xf) as usize;
            let histogram_index = pixel * 16 + digit;
            let count = self.read_u32(StateRegionKind::RadixHistogram, histogram_index);
            if count == u32::MAX {
                self.mark_numerical_failure(pixel);
            } else {
                self.write_u32(StateRegionKind::RadixHistogram, histogram_index, count + 1);
            }
        }
    }

    fn select_radix_digit(&mut self) -> Result<()> {
        let ReducerImpl::RadixQuantile(spec) = self.reducer.0.implementation else {
            return Err(Error::Internal(
                "radix digit selection used by a non-quantile reducer".into(),
            ));
        };
        let total_bits = dtype_bits(spec.key_dtype);
        let shift = total_bits - 4 * (self.current_pass + 1);
        let final_digit = self.current_pass + 1 == self.reducer.pass_count();
        for pixel in 0..self.pixel_count {
            let count = self.read_u32(StateRegionKind::ObservationCount, pixel);
            if count == 0 || self.failed(pixel) {
                continue;
            }
            let rank = if self.current_pass == 0 {
                (spec.quantile * f64::from(count - 1)).floor() as u32
            } else {
                self.read_u32(StateRegionKind::RadixRank, pixel)
            };
            let mut lower = 0_u32;
            let mut selected = None;
            for digit in 0..16_usize {
                let bin = self.read_u32(StateRegionKind::RadixHistogram, pixel * 16 + digit);
                let upper = lower.checked_add(bin).ok_or_else(|| {
                    Error::Internal("radix histogram count unexpectedly overflowed".into())
                })?;
                if rank < upper {
                    selected = Some((digit as u32, rank - lower));
                    break;
                }
                lower = upper;
            }
            let Some((digit, residual_rank)) = selected else {
                self.mark_numerical_failure(pixel);
                continue;
            };
            let prefix = self.read_u32(StateRegionKind::RadixPrefix, pixel) | (digit << shift);
            self.write_u32(StateRegionKind::RadixPrefix, pixel, prefix);
            self.write_u32(StateRegionKind::RadixRank, pixel, residual_rank);
            if final_digit {
                self.write_u32(StateRegionKind::QuantileKey, pixel, prefix);
            }
        }
        if !final_digit {
            let histogram = self.region(StateRegionKind::RadixHistogram);
            self.workspace.as_mut_slice()[histogram.offset..histogram.offset + histogram.bytes]
                .fill(0);
        }
        Ok(())
    }

    fn accumulate_medoid(&mut self, candidate: &ReducerCandidate<'_>, ties: TiePolicy) {
        if self.current_pass == 0 {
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
                for band in 0..self.reducer.bands() {
                    let logical = pixel * self.reducer.bands() + band;
                    let sum = self.read_f64(StateRegionKind::Sum, logical)
                        + candidate.values.value(pixel, band, self.reducer.bands());
                    if sum.is_finite() {
                        self.write_f64(StateRegionKind::Sum, logical, sum);
                    } else {
                        self.mark_numerical_failure(pixel);
                        break;
                    }
                }
            }
            return;
        }
        for pixel in 0..self.pixel_count {
            if !self.candidate_valid(candidate, pixel) || self.failed(pixel) {
                continue;
            }
            if !self.imagery_finite_and_representable(candidate, pixel) {
                self.mark_numerical_failure(pixel);
                continue;
            }
            let mut distance = 0.0;
            for band in 0..self.reducer.bands() {
                let logical = pixel * self.reducer.bands() + band;
                let delta = candidate.values.value(pixel, band, self.reducer.bands())
                    - self.read_f64(StateRegionKind::MedoidCenter, logical);
                distance += delta * delta;
            }
            if !distance.is_finite() {
                self.mark_numerical_failure(pixel);
                continue;
            }
            let replace = if !self.selected(pixel) {
                true
            } else {
                scalar_better(
                    distance,
                    self.read_f64(StateRegionKind::MedoidDistance, pixel),
                    KeyDirection::Minimize,
                )
                .unwrap_or_else(|| {
                    provenance_better(candidate.provenance, self.read_provenance(pixel), ties)
                })
            };
            if replace {
                self.store_candidate_values(candidate, pixel);
                self.write_f64(StateRegionKind::MedoidDistance, pixel, distance);
                self.store_provenance(pixel, candidate.provenance);
                self.set_flag(StateRegionKind::Selected, pixel, true);
            }
        }
    }

    fn prepare_medoid_replay(&mut self) {
        for pixel in 0..self.pixel_count {
            let count = self.read_u32(StateRegionKind::ObservationCount, pixel);
            if count == 0 || self.failed(pixel) {
                continue;
            }
            for band in 0..self.reducer.bands() {
                let logical = pixel * self.reducer.bands() + band;
                let center = self.read_f64(StateRegionKind::Sum, logical) / f64::from(count);
                if center.is_finite() {
                    self.write_f64(StateRegionKind::MedoidCenter, logical, center);
                } else {
                    self.mark_numerical_failure(pixel);
                    break;
                }
            }
            self.set_flag(StateRegionKind::Selected, pixel, false);
        }
    }

    fn accumulate_gap_fill(&mut self, candidate: &ReducerCandidate<'_>, spec: GapFillSpec) {
        let classes = candidate.qa_class.expect("validated gap-fill class");
        for (pixel, &class) in classes.iter().enumerate() {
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
            let replace = if !self.selected(pixel) {
                true
            } else {
                scalar_better_u32(
                    class,
                    self.read_u32(StateRegionKind::SelectedQaClass, pixel),
                    spec.class,
                )
                .or_else(|| {
                    spec.target_timestamp.and_then(|target| {
                        let candidate_distance = candidate.provenance.timestamp.abs_diff(target);
                        let current_distance = self
                            .read_i64(StateRegionKind::SelectedTimestamp, pixel)
                            .abs_diff(target);
                        (candidate_distance != current_distance)
                            .then_some(candidate_distance < current_distance)
                    })
                })
                .unwrap_or_else(|| {
                    provenance_better(candidate.provenance, self.read_provenance(pixel), spec.ties)
                })
            };
            if replace {
                self.store_candidate_values(candidate, pixel);
                self.write_u32(StateRegionKind::SelectedQaClass, pixel, class);
                self.write_f64(StateRegionKind::SelectedKey, pixel, f64::from(class));
                self.store_provenance(pixel, candidate.provenance);
                self.set_flag(StateRegionKind::Selected, pixel, true);
            }
        }
    }
}
