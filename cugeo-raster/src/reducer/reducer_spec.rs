// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Alignment guaranteed by [`Reducer::state_layout`].
pub const REDUCER_STATE_ALIGNMENT: usize = 8;
pub const NO_SCENE_ID: u64 = u64::MAX;
pub const NO_TIMESTAMP: i64 = i64::MIN;
pub const NO_SCENE_ORDINAL: u64 = u64::MAX;
const STATE_ALIGNMENT_OVERFLOW: &str = "reducer state alignment overflows size_t";

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReducerStatus {
    Valid = 0,
    NoObservations = 1,
    NumericalFailure = 2,
}

/// Safe destination adapter for reducer status. The raw form is intended for
/// C ABI buffers and receives only explicitly encoded bytes; it never creates
/// an enum reference from caller-provided storage.
#[derive(Debug)]
pub enum ReducerStatusOutputMut<'a> {
    Typed(&'a mut [ReducerStatus]),
    Raw(&'a mut [u8]),
}

impl ReducerStatusOutputMut<'_> {
    pub fn len(&self) -> usize {
        match self {
            Self::Typed(values) => values.len(),
            Self::Raw(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn code(&self, index: usize) -> u8 {
        match self {
            Self::Typed(values) => values[index] as u8,
            Self::Raw(values) => values[index],
        }
    }

    pub(crate) fn set(&mut self, index: usize, value: ReducerStatus) {
        match self {
            Self::Typed(values) => values[index] = value,
            Self::Raw(values) => values[index] = value as u8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Provenance {
    pub scene_id: u64,
    pub timestamp: i64,
    pub scene_ordinal: u64,
}

impl Provenance {
    pub const fn new(scene_id: u64, timestamp: i64, scene_ordinal: u64) -> Self {
        Self {
            scene_id,
            timestamp,
            scene_ordinal,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyDirection {
    Minimize,
    Maximize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimePreference {
    Earlier,
    Later,
    Ignore,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrdinalPreference {
    Lower,
    Higher,
}

/// Selection ties are resolved by time, then ordinal, then the lowest scene ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TiePolicy {
    pub time: TimePreference,
    pub ordinal: OrdinalPreference,
}

impl Default for TiePolicy {
    fn default() -> Self {
        Self {
            time: TimePreference::Earlier,
            ordinal: OrdinalPreference::Lower,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccumulationPrecision {
    /// Exact checked accumulation for UInt8/UInt16 input. Never wraps.
    CheckedU64,
    /// Deterministic scene-order binary64 accumulation.
    F64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputPrecision {
    /// Convert to the reducer's input dtype. Integers clamp and round ties-even.
    Native,
    /// Preserve the binary64 host reference result.
    F64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarianceMode {
    /// Welford M2 / count. A single observation has variance zero.
    Population,
    /// Welford M2 / (count - 1). Fewer than two observations have no result.
    Sample,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantileSpec {
    pub quantile: f64,
    pub key_dtype: DataType,
    pub output: OutputPrecision,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BestPixelSpec {
    pub qa_class: KeyDirection,
    pub score: KeyDirection,
    pub metric: KeyDirection,
    pub ties: TiePolicy,
}

impl Default for BestPixelSpec {
    fn default() -> Self {
        Self {
            qa_class: KeyDirection::Minimize,
            score: KeyDirection::Maximize,
            metric: KeyDirection::Minimize,
            ties: TiePolicy::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GapFillSpec {
    pub class: KeyDirection,
    /// When present, acquisition time distance is compared after class.
    pub target_timestamp: Option<i64>,
    pub ties: TiePolicy,
}

impl Default for GapFillSpec {
    fn default() -> Self {
        Self {
            class: KeyDirection::Minimize,
            target_timestamp: None,
            ties: TiePolicy::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ReducerSpec {
    FirstValid,
    LastValid,
    PerBandMin,
    PerBandMax,
    Sum {
        accumulation: AccumulationPrecision,
        output: OutputPrecision,
    },
    Count {
        output: OutputPrecision,
    },
    Mean {
        accumulation: AccumulationPrecision,
        output: OutputPrecision,
    },
    Variance {
        mode: VarianceMode,
        output: OutputPrecision,
    },
    StandardDeviation {
        mode: VarianceMode,
        output: OutputPrecision,
    },
    ArgMin {
        ties: TiePolicy,
    },
    ArgMax {
        ties: TiePolicy,
    },
    BestPixel(BestPixelSpec),
    MaximumIndex {
        ties: TiePolicy,
    },
    ExactQuantile(QuantileSpec),
    Medoid {
        ties: TiePolicy,
    },
    GapFill(GapFillSpec),
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReducerKind {
    FirstValid = 1,
    LastValid = 2,
    PerBandMin = 3,
    PerBandMax = 4,
    Sum = 5,
    Count = 6,
    Mean = 7,
    Variance = 8,
    StandardDeviation = 9,
    ArgMin = 10,
    ArgMax = 11,
    BestPixel = 12,
    MaximumIndex = 13,
    ExactQuantile = 14,
    Medoid = 15,
    GapFill = 16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateRegionKind {
    Validity,
    Selected,
    NumericalFailure,
    Status,
    RetainedUpstreamStatus,
    ObservationCount,
    Values,
    IntegerSum,
    Sum,
    Mean,
    M2,
    SelectedKey,
    SelectedQaClass,
    SelectedScore,
    SelectedMetric,
    SelectedSceneId,
    SelectedTimestamp,
    SelectedSceneOrdinal,
    RadixHistogram,
    RadixPrefix,
    RadixRank,
    QuantileKey,
    QuantileZeroWitness,
    MedoidCenter,
    MedoidDistance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateRegion {
    pub kind: StateRegionKind,
    pub offset: usize,
    pub bytes: usize,
    pub element_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReducerStateLayout {
    pub pixel_count: usize,
    pub alignment: usize,
    pub bytes: usize,
    pub regions: Vec<StateRegion>,
}

impl ReducerStateLayout {
    pub fn region(&self, kind: StateRegionKind) -> Option<StateRegion> {
        self.regions
            .iter()
            .copied()
            .find(|region| region.kind == kind)
    }
}

#[derive(Clone, Debug)]
pub struct Reducer(Arc<ReducerDefinition>);

#[derive(Clone, Debug)]
enum ReducerImpl {
    FirstLast { last: bool },
    MinMax { maximum: bool },
    Moments(MomentsImpl),
    ArgBest(ArgBestImpl),
    RadixQuantile(QuantileSpec),
    Medoid { ties: TiePolicy },
    GapFill(GapFillSpec),
}

#[derive(Clone, Debug)]
enum MomentsImpl {
    Sum {
        accumulation: AccumulationPrecision,
        output: OutputPrecision,
    },
    Count {
        output: OutputPrecision,
    },
    Mean {
        accumulation: AccumulationPrecision,
        output: OutputPrecision,
    },
    Variance {
        mode: VarianceMode,
        output: OutputPrecision,
        standard_deviation: bool,
    },
}

#[derive(Clone, Debug)]
enum ArgBestImpl {
    Scalar {
        direction: KeyDirection,
        ties: TiePolicy,
    },
    Lexicographic(BestPixelSpec),
}

#[derive(Clone, Debug)]
struct ReducerDefinition {
    bands: usize,
    dtype: DataType,
    fill: f64,
    spec: ReducerSpec,
    implementation: ReducerImpl,
}

/// Borrowed imagery for one reducer candidate. `F64` preserves the original
/// logical convenience API; `Raster` reads a validated native U8/U16/F32 view
/// directly, including planar, interleaved, and padded positive-stride layouts.
#[derive(Clone, Copy, Debug)]
pub enum ReducerCandidateValues<'a> {
    F64(&'a [f64]),
    Raster(Raster<'a>),
}

impl ReducerCandidateValues<'_> {
    fn value(self, pixel: usize, band: usize, bands: usize) -> f64 {
        match self {
            Self::F64(values) => values[pixel * bands + band],
            Self::Raster(values) => {
                let row = pixel / values.width;
                let column = pixel % values.width;
                // Raster construction validated the positive-stride byte
                // extent, and candidate validation checked shape and bands.
                unsafe { values.get(row, column, band) }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ReducerCandidate<'a> {
    pub values: ReducerCandidateValues<'a>,
    pub validity: Option<&'a [u8]>,
    pub key: Option<&'a [f64]>,
    pub qa_class: Option<&'a [u32]>,
    pub score: Option<&'a [f64]>,
    pub metric: Option<&'a [f64]>,
    pub provenance: Provenance,
}

impl<'a> ReducerCandidate<'a> {
    pub const fn new(values: &'a [f64], provenance: Provenance) -> Self {
        Self {
            values: ReducerCandidateValues::F64(values),
            validity: None,
            key: None,
            qa_class: None,
            score: None,
            metric: None,
            provenance,
        }
    }

    pub const fn from_raster(values: Raster<'a>, provenance: Provenance) -> Self {
        Self {
            values: ReducerCandidateValues::Raster(values),
            validity: None,
            key: None,
            qa_class: None,
            score: None,
            metric: None,
            provenance,
        }
    }

    pub const fn with_validity(mut self, validity: &'a [u8]) -> Self {
        self.validity = Some(validity);
        self
    }

    pub const fn with_key(mut self, key: &'a [f64]) -> Self {
        self.key = Some(key);
        self
    }

    pub const fn with_qa_class(mut self, qa_class: &'a [u32]) -> Self {
        self.qa_class = Some(qa_class);
        self
    }

    pub const fn with_score(mut self, score: &'a [f64]) -> Self {
        self.score = Some(score);
        self
    }

    pub const fn with_metric(mut self, metric: &'a [f64]) -> Self {
        self.metric = Some(metric);
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReducerOutput {
    pub pixel_count: usize,
    pub bands: usize,
    pub values: Vec<f64>,
    pub validity: Vec<u8>,
    pub status: Vec<ReducerStatus>,
    pub count: Vec<u64>,
    pub scene_id: Option<Vec<u64>>,
    pub timestamp: Option<Vec<i64>>,
    pub scene_ordinal: Option<Vec<u64>>,
    pub selected_key: Option<Vec<f64>>,
    pub uncertainty: Option<Vec<f64>>,
}

/// Caller-owned binary64 output buffers. Buffers may be larger than required;
/// only the authoritative prefix is modified.
pub struct ReducerOutputMut<'a> {
    pub values: &'a mut [f64],
    pub validity: &'a mut [u8],
    pub status: ReducerStatusOutputMut<'a>,
    pub count: &'a mut [u64],
    pub scene_id: Option<&'a mut [u64]>,
    pub timestamp: Option<&'a mut [i64]>,
    pub scene_ordinal: Option<&'a mut [u64]>,
    pub selected_key: Option<&'a mut [f64]>,
    pub uncertainty: Option<&'a mut [f64]>,
}

impl<'a> ReducerOutputMut<'a> {
    pub fn new(
        values: &'a mut [f64],
        validity: &'a mut [u8],
        status: &'a mut [ReducerStatus],
        count: &'a mut [u64],
    ) -> Self {
        Self {
            values,
            validity,
            status: ReducerStatusOutputMut::Typed(status),
            count,
            scene_id: None,
            timestamp: None,
            scene_ordinal: None,
            selected_key: None,
            uncertainty: None,
        }
    }

    pub fn new_raw(
        values: &'a mut [f64],
        validity: &'a mut [u8],
        status: &'a mut [u8],
        count: &'a mut [u64],
    ) -> Self {
        Self {
            values,
            validity,
            status: ReducerStatusOutputMut::Raw(status),
            count,
            scene_id: None,
            timestamp: None,
            scene_ordinal: None,
            selected_key: None,
            uncertainty: None,
        }
    }
}

/// Caller-owned native output rasters. This path is available for reducers
/// whose declared output precision is [`OutputPrecision::Native`].
pub struct ReducerRasterOutputMut<'a> {
    pub values: RasterMut<'a>,
    pub validity: &'a mut [u8],
    pub status: ReducerStatusOutputMut<'a>,
    pub count: &'a mut [u64],
    pub scene_id: Option<&'a mut [u64]>,
    pub timestamp: Option<&'a mut [i64]>,
    pub scene_ordinal: Option<&'a mut [u64]>,
    pub selected_key: Option<&'a mut [f64]>,
    pub uncertainty: Option<RasterMut<'a>>,
}

impl<'a> ReducerRasterOutputMut<'a> {
    pub fn new(
        values: RasterMut<'a>,
        validity: &'a mut [u8],
        status: &'a mut [ReducerStatus],
        count: &'a mut [u64],
    ) -> Self {
        Self {
            values,
            validity,
            status: ReducerStatusOutputMut::Typed(status),
            count,
            scene_id: None,
            timestamp: None,
            scene_ordinal: None,
            selected_key: None,
            uncertainty: None,
        }
    }

    pub fn new_raw(
        values: RasterMut<'a>,
        validity: &'a mut [u8],
        status: &'a mut [u8],
        count: &'a mut [u64],
    ) -> Self {
        Self {
            values,
            validity,
            status: ReducerStatusOutputMut::Raw(status),
            count,
            scene_id: None,
            timestamp: None,
            scene_ordinal: None,
            selected_key: None,
            uncertainty: None,
        }
    }
}

enum Workspace<'a> {
    Owned(Vec<u8>),
    Borrowed(&'a mut [u8]),
}

impl Workspace<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Borrowed(bytes) => bytes,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Borrowed(bytes) => bytes,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReplayToken {
    provenance: Provenance,
    content_hash: u64,
}

pub struct ReducerHostSession<'a> {
    reducer: Reducer,
    pixel_count: usize,
    layout: ReducerStateLayout,
    workspace: Workspace<'a>,
    current_pass: usize,
    candidates_this_pass: usize,
    replay_cursor: usize,
    replay: Vec<ReplayToken>,
    seen_scene_ids: HashSet<u64>,
    last_scene_ordinal: Option<u64>,
}
