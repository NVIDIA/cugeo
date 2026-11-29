// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl Reducer {
    pub fn new(bands: usize, dtype: DataType, fill: f64, spec: ReducerSpec) -> Result<Self> {
        if bands == 0 {
            return Err(Error::InvalidArgument(
                "reducer band count must be nonzero".into(),
            ));
        }
        dtype.validate_nodata(fill)?;
        let implementation = match &spec {
            ReducerSpec::FirstValid => ReducerImpl::FirstLast { last: false },
            ReducerSpec::LastValid => ReducerImpl::FirstLast { last: true },
            ReducerSpec::PerBandMin => ReducerImpl::MinMax { maximum: false },
            ReducerSpec::PerBandMax => ReducerImpl::MinMax { maximum: true },
            ReducerSpec::Sum {
                accumulation,
                output,
            } => {
                validate_accumulation(dtype, *accumulation)?;
                ReducerImpl::Moments(MomentsImpl::Sum {
                    accumulation: *accumulation,
                    output: *output,
                })
            }
            ReducerSpec::Count { output } => {
                ReducerImpl::Moments(MomentsImpl::Count { output: *output })
            }
            ReducerSpec::Mean {
                accumulation,
                output,
            } => {
                validate_accumulation(dtype, *accumulation)?;
                ReducerImpl::Moments(MomentsImpl::Mean {
                    accumulation: *accumulation,
                    output: *output,
                })
            }
            ReducerSpec::Variance { mode, output } => ReducerImpl::Moments(MomentsImpl::Variance {
                mode: *mode,
                output: *output,
                standard_deviation: false,
            }),
            ReducerSpec::StandardDeviation { mode, output } => {
                ReducerImpl::Moments(MomentsImpl::Variance {
                    mode: *mode,
                    output: *output,
                    standard_deviation: true,
                })
            }
            ReducerSpec::ArgMin { ties } => ReducerImpl::ArgBest(ArgBestImpl::Scalar {
                direction: KeyDirection::Minimize,
                ties: *ties,
            }),
            ReducerSpec::ArgMax { ties } => ReducerImpl::ArgBest(ArgBestImpl::Scalar {
                direction: KeyDirection::Maximize,
                ties: *ties,
            }),
            ReducerSpec::MaximumIndex { ties } => ReducerImpl::ArgBest(ArgBestImpl::Scalar {
                direction: KeyDirection::Maximize,
                ties: *ties,
            }),
            ReducerSpec::BestPixel(best) => ReducerImpl::ArgBest(ArgBestImpl::Lexicographic(*best)),
            ReducerSpec::ExactQuantile(quantile) => {
                if bands != 1 {
                    return Err(Error::InvalidArgument(
                        "exact quantile is scalar and requires one output band".into(),
                    ));
                }
                if !quantile.quantile.is_finite() || !(0.0..=1.0).contains(&quantile.quantile) {
                    return Err(Error::InvalidArgument(
                        "quantile must be finite and in [0, 1]".into(),
                    ));
                }
                if quantile.key_dtype != dtype {
                    return Err(Error::InvalidArgument(
                        "scalar quantile key dtype must match the reducer dtype".into(),
                    ));
                }
                ReducerImpl::RadixQuantile(*quantile)
            }
            ReducerSpec::Medoid { ties } => ReducerImpl::Medoid { ties: *ties },
            ReducerSpec::GapFill(gap) => ReducerImpl::GapFill(*gap),
        };
        Ok(Self(Arc::new(ReducerDefinition {
            bands,
            dtype,
            fill,
            spec,
            implementation,
        })))
    }

    pub fn first_valid(bands: usize, dtype: DataType, fill: f64) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::FirstValid)
    }

    pub fn last_valid(bands: usize, dtype: DataType, fill: f64) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::LastValid)
    }

    pub fn per_band_min(bands: usize, dtype: DataType, fill: f64) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::PerBandMin)
    }

    pub fn per_band_max(bands: usize, dtype: DataType, fill: f64) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::PerBandMax)
    }

    pub fn sum(
        bands: usize,
        dtype: DataType,
        fill: f64,
        accumulation: AccumulationPrecision,
        output: OutputPrecision,
    ) -> Result<Self> {
        Self::new(
            bands,
            dtype,
            fill,
            ReducerSpec::Sum {
                accumulation,
                output,
            },
        )
    }

    pub fn count(
        bands: usize,
        dtype: DataType,
        fill: f64,
        output: OutputPrecision,
    ) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::Count { output })
    }

    pub fn mean(
        bands: usize,
        dtype: DataType,
        fill: f64,
        accumulation: AccumulationPrecision,
        output: OutputPrecision,
    ) -> Result<Self> {
        Self::new(
            bands,
            dtype,
            fill,
            ReducerSpec::Mean {
                accumulation,
                output,
            },
        )
    }

    pub fn variance(
        bands: usize,
        dtype: DataType,
        fill: f64,
        output: OutputPrecision,
    ) -> Result<Self> {
        Self::new(
            bands,
            dtype,
            fill,
            ReducerSpec::Variance {
                mode: VarianceMode::Population,
                output,
            },
        )
    }

    pub fn standard_deviation(
        bands: usize,
        dtype: DataType,
        fill: f64,
        output: OutputPrecision,
    ) -> Result<Self> {
        Self::new(
            bands,
            dtype,
            fill,
            ReducerSpec::StandardDeviation {
                mode: VarianceMode::Population,
                output,
            },
        )
    }

    pub fn argmin(bands: usize, dtype: DataType, fill: f64, ties: TiePolicy) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::ArgMin { ties })
    }

    pub fn argmax(bands: usize, dtype: DataType, fill: f64, ties: TiePolicy) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::ArgMax { ties })
    }

    pub fn best_pixel(
        bands: usize,
        dtype: DataType,
        fill: f64,
        best: BestPixelSpec,
    ) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::BestPixel(best))
    }

    pub fn maximum_index(
        bands: usize,
        dtype: DataType,
        fill: f64,
        ties: TiePolicy,
    ) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::MaximumIndex { ties })
    }

    pub fn exact_quantile(dtype: DataType, fill: f64, quantile: QuantileSpec) -> Result<Self> {
        Self::new(1, dtype, fill, ReducerSpec::ExactQuantile(quantile))
    }

    pub fn medoid(bands: usize, dtype: DataType, fill: f64, ties: TiePolicy) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::Medoid { ties })
    }

    pub fn gap_fill(bands: usize, dtype: DataType, fill: f64, gap: GapFillSpec) -> Result<Self> {
        Self::new(bands, dtype, fill, ReducerSpec::GapFill(gap))
    }

    pub fn bands(&self) -> usize {
        self.0.bands
    }

    pub fn dtype(&self) -> DataType {
        self.0.dtype
    }

    pub fn fill(&self) -> f64 {
        self.0.fill
    }

    pub fn spec(&self) -> &ReducerSpec {
        &self.0.spec
    }

    pub fn kind(&self) -> ReducerKind {
        match self.spec() {
            ReducerSpec::FirstValid => ReducerKind::FirstValid,
            ReducerSpec::LastValid => ReducerKind::LastValid,
            ReducerSpec::PerBandMin => ReducerKind::PerBandMin,
            ReducerSpec::PerBandMax => ReducerKind::PerBandMax,
            ReducerSpec::Sum { .. } => ReducerKind::Sum,
            ReducerSpec::Count { .. } => ReducerKind::Count,
            ReducerSpec::Mean { .. } => ReducerKind::Mean,
            ReducerSpec::Variance { .. } => ReducerKind::Variance,
            ReducerSpec::StandardDeviation { .. } => ReducerKind::StandardDeviation,
            ReducerSpec::ArgMin { .. } => ReducerKind::ArgMin,
            ReducerSpec::ArgMax { .. } => ReducerKind::ArgMax,
            ReducerSpec::BestPixel(_) => ReducerKind::BestPixel,
            ReducerSpec::MaximumIndex { .. } => ReducerKind::MaximumIndex,
            ReducerSpec::ExactQuantile(_) => ReducerKind::ExactQuantile,
            ReducerSpec::Medoid { .. } => ReducerKind::Medoid,
            ReducerSpec::GapFill(_) => ReducerKind::GapFill,
        }
    }

    pub fn pass_count(&self) -> usize {
        match &self.0.implementation {
            ReducerImpl::RadixQuantile(quantile) => match quantile.key_dtype {
                DataType::U8 => 2,
                DataType::U16 => 4,
                DataType::F32 => 8,
            },
            ReducerImpl::Medoid { .. } => 2,
            _ => 1,
        }
    }

    pub fn supports_provenance(&self) -> bool {
        matches!(
            self.0.implementation,
            ReducerImpl::FirstLast { .. }
                | ReducerImpl::ArgBest(_)
                | ReducerImpl::Medoid { .. }
                | ReducerImpl::GapFill(_)
        )
    }

    pub fn supports_selected_key(&self) -> bool {
        matches!(
            self.0.implementation,
            ReducerImpl::ArgBest(_)
                | ReducerImpl::RadixQuantile(_)
                | ReducerImpl::Medoid { .. }
                | ReducerImpl::GapFill(_)
        )
    }

    pub fn supports_uncertainty(&self) -> bool {
        matches!(
            self.0.implementation,
            ReducerImpl::Moments(MomentsImpl::Variance { .. })
        )
    }

    pub fn output_precision(&self) -> OutputPrecision {
        match &self.0.implementation {
            ReducerImpl::Moments(moment) => match moment {
                MomentsImpl::Sum { output, .. }
                | MomentsImpl::Count { output }
                | MomentsImpl::Mean { output, .. }
                | MomentsImpl::Variance { output, .. } => *output,
            },
            ReducerImpl::RadixQuantile(spec) => spec.output,
            ReducerImpl::FirstLast { .. }
            | ReducerImpl::MinMax { .. }
            | ReducerImpl::ArgBest(_)
            | ReducerImpl::Medoid { .. }
            | ReducerImpl::GapFill(_) => OutputPrecision::Native,
        }
    }

    pub fn state_alignment(&self) -> usize {
        REDUCER_STATE_ALIGNMENT
    }

    pub fn state_layout(&self, pixel_count: usize) -> Result<ReducerStateLayout> {
        self.state_layout_internal(pixel_count, false)
    }

    /// Query reducer state with the optional composite-owned byte-per-pixel
    /// upstream status region appended after the core reducer state.
    pub fn state_layout_with_retained_upstream_status(
        &self,
        pixel_count: usize,
    ) -> Result<ReducerStateLayout> {
        self.state_layout_internal(pixel_count, true)
    }

    fn state_layout_internal(
        &self,
        pixel_count: usize,
        retain_upstream_status: bool,
    ) -> Result<ReducerStateLayout> {
        if pixel_count == 0 {
            return Err(Error::InvalidArgument(
                "reducer pixel count must be nonzero".into(),
            ));
        }
        let mut builder = LayoutBuilder::new(pixel_count);
        builder.flags(StateRegionKind::Validity)?;
        if self.supports_provenance() {
            builder.flags(StateRegionKind::Selected)?;
        }
        builder.flags(StateRegionKind::NumericalFailure)?;
        builder.array(StateRegionKind::Status, pixel_count, 1, 1)?;
        builder.array(StateRegionKind::ObservationCount, pixel_count, 4, 4)?;

        let band_elements = pixel_count
            .checked_mul(self.bands())
            .ok_or_else(|| Error::ResourceLimit("reducer band state overflows size_t".into()))?;
        match &self.0.implementation {
            ReducerImpl::FirstLast { .. } | ReducerImpl::MinMax { .. } => {
                builder.array(
                    StateRegionKind::Values,
                    band_elements,
                    self.dtype().size(),
                    self.dtype().size(),
                )?;
                if self.supports_provenance() {
                    add_provenance_regions(&mut builder, pixel_count)?;
                }
            }
            ReducerImpl::Moments(moment) => match moment {
                MomentsImpl::Sum { accumulation, .. } | MomentsImpl::Mean { accumulation, .. } => {
                    match accumulation {
                        AccumulationPrecision::CheckedU64 => {
                            builder.array(StateRegionKind::IntegerSum, band_elements, 8, 8)?
                        }
                        AccumulationPrecision::F64 => {
                            builder.array(StateRegionKind::Sum, band_elements, 8, 8)?
                        }
                    }
                }
                MomentsImpl::Variance { .. } => {
                    builder.array(StateRegionKind::Mean, band_elements, 8, 8)?;
                    builder.array(StateRegionKind::M2, band_elements, 8, 8)?;
                }
                MomentsImpl::Count { .. } => {}
            },
            ReducerImpl::ArgBest(argument) => {
                builder.array(
                    StateRegionKind::Values,
                    band_elements,
                    self.dtype().size(),
                    self.dtype().size(),
                )?;
                builder.array(StateRegionKind::SelectedKey, pixel_count, 8, 8)?;
                if matches!(argument, ArgBestImpl::Lexicographic(_)) {
                    builder.array(StateRegionKind::SelectedQaClass, pixel_count, 4, 4)?;
                    builder.array(StateRegionKind::SelectedScore, pixel_count, 8, 8)?;
                    builder.array(StateRegionKind::SelectedMetric, pixel_count, 8, 8)?;
                }
                add_provenance_regions(&mut builder, pixel_count)?;
            }
            ReducerImpl::RadixQuantile(quantile) => {
                let histogram_elements = pixel_count.checked_mul(16).ok_or_else(|| {
                    Error::ResourceLimit("radix histogram state overflows size_t".into())
                })?;
                builder.array(StateRegionKind::RadixHistogram, histogram_elements, 4, 4)?;
                builder.array(StateRegionKind::RadixPrefix, pixel_count, 4, 4)?;
                builder.array(StateRegionKind::RadixRank, pixel_count, 4, 4)?;
                builder.array(StateRegionKind::QuantileKey, pixel_count, 4, 4)?;
                if quantile.key_dtype == DataType::F32 {
                    builder.array(StateRegionKind::QuantileZeroWitness, pixel_count, 1, 1)?;
                }
            }
            ReducerImpl::Medoid { .. } => {
                builder.array(StateRegionKind::Sum, band_elements, 8, 8)?;
                builder.array(StateRegionKind::MedoidCenter, band_elements, 8, 8)?;
                builder.array(
                    StateRegionKind::Values,
                    band_elements,
                    self.dtype().size(),
                    self.dtype().size(),
                )?;
                builder.array(StateRegionKind::MedoidDistance, pixel_count, 8, 8)?;
                add_provenance_regions(&mut builder, pixel_count)?;
            }
            ReducerImpl::GapFill(_) => {
                builder.array(
                    StateRegionKind::Values,
                    band_elements,
                    self.dtype().size(),
                    self.dtype().size(),
                )?;
                builder.array(StateRegionKind::SelectedQaClass, pixel_count, 4, 4)?;
                builder.array(StateRegionKind::SelectedKey, pixel_count, 8, 8)?;
                add_provenance_regions(&mut builder, pixel_count)?;
            }
        }
        if retain_upstream_status {
            // Keep every core reducer offset identical to `state_layout` and
            // append the composite-owned status bytes after its aligned end.
            builder.cursor = align_up(
                builder.cursor,
                REDUCER_STATE_ALIGNMENT,
                STATE_ALIGNMENT_OVERFLOW,
            )?;
            builder.array(StateRegionKind::RetainedUpstreamStatus, pixel_count, 1, 1)?;
        }
        builder.finish()
    }

    pub fn state_bytes(&self, pixel_count: usize) -> Result<usize> {
        Ok(self.state_layout(pixel_count)?.bytes)
    }

    pub fn begin_host(&self, pixel_count: usize) -> Result<ReducerHostSession<'static>> {
        let layout = self.state_layout(pixel_count)?;
        let workspace = vec![0; layout.bytes];
        ReducerHostSession::initialize(
            self.clone(),
            pixel_count,
            layout,
            Workspace::Owned(workspace),
        )
    }

    pub fn begin_host_in<'a>(
        &self,
        pixel_count: usize,
        workspace: &'a mut [u8],
    ) -> Result<ReducerHostSession<'a>> {
        let layout = self.state_layout(pixel_count)?;
        if workspace.len() < layout.bytes {
            return Err(Error::Buffer(format!(
                "reducer state needs {} bytes but workspace extent is {}",
                layout.bytes,
                workspace.len()
            )));
        }
        ReducerHostSession::initialize(
            self.clone(),
            pixel_count,
            layout,
            Workspace::Borrowed(workspace),
        )
    }

    pub fn explain_json(&self) -> String {
        format!(
            concat!(
                "{{\"schema_version\":1,\"kind\":\"{:?}\",\"bands\":{},",
                "\"dtype\":\"{:?}\",\"fill\":{},\"passes\":{},",
                "\"candidate_order\":\"strictly-increasing-scene-ordinal\",",
                "\"invalid_policy\":\"does-not-update\",",
                "\"nonfinite_policy\":\"per-pixel-numerical-failure\",",
                "\"signed_zero\":\"numeric-equality-stable-tie\",",
                "\"integer_rounding\":\"clamp-ties-to-even\",",
                "\"count_storage\":\"checked-u32\",",
                "\"replay_validation\":\"identity+content-fingerprint\"}}"
            ),
            self.kind(),
            self.bands(),
            self.dtype(),
            json_number(self.fill()),
            self.pass_count()
        )
    }
}

fn validate_accumulation(dtype: DataType, accumulation: AccumulationPrecision) -> Result<()> {
    if accumulation == AccumulationPrecision::CheckedU64 && dtype == DataType::F32 {
        return Err(Error::InvalidArgument(
            "checked u64 accumulation requires UInt8 or UInt16 input".into(),
        ));
    }
    Ok(())
}

fn add_provenance_regions(builder: &mut LayoutBuilder, pixel_count: usize) -> Result<()> {
    builder.array(StateRegionKind::SelectedSceneId, pixel_count, 8, 8)?;
    builder.array(StateRegionKind::SelectedTimestamp, pixel_count, 8, 8)?;
    builder.array(StateRegionKind::SelectedSceneOrdinal, pixel_count, 8, 8)
}

struct LayoutBuilder {
    pixel_count: usize,
    cursor: usize,
    regions: Vec<StateRegion>,
}

impl LayoutBuilder {
    fn new(pixel_count: usize) -> Self {
        Self {
            pixel_count,
            cursor: 0,
            regions: Vec::new(),
        }
    }

    fn flags(&mut self, kind: StateRegionKind) -> Result<()> {
        self.array(kind, self.pixel_count, 1, 1)
    }

    fn array(
        &mut self,
        kind: StateRegionKind,
        elements: usize,
        element_bytes: usize,
        alignment: usize,
    ) -> Result<()> {
        self.cursor = align_up(self.cursor, alignment, STATE_ALIGNMENT_OVERFLOW)?;
        let bytes = elements.checked_mul(element_bytes).ok_or_else(|| {
            Error::ResourceLimit("reducer state byte size overflows size_t".into())
        })?;
        let offset = self.cursor;
        self.cursor = self.cursor.checked_add(bytes).ok_or_else(|| {
            Error::ResourceLimit("reducer state byte size overflows size_t".into())
        })?;
        self.regions.push(StateRegion {
            kind,
            offset,
            bytes,
            element_bytes,
        });
        Ok(())
    }

    fn finish(self) -> Result<ReducerStateLayout> {
        Ok(ReducerStateLayout {
            pixel_count: self.pixel_count,
            alignment: REDUCER_STATE_ALIGNMENT,
            bytes: align_up(
                self.cursor,
                REDUCER_STATE_ALIGNMENT,
                STATE_ALIGNMENT_OVERFLOW,
            )?,
            regions: self.regions,
        })
    }
}

fn json_number(value: f64) -> String {
    if value.is_nan() {
        "\"NaN\"".into()
    } else {
        value.to_string()
    }
}
