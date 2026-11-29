// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Status from alignment, source validity, or terrain preparation. Every
/// non-valid value prevents the pixel from reaching the reducer.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateStatus {
    Valid = 0,
    Masked = 1,
    OutsideSource = 2,
    SourceNodata = 3,
    CoordinateFailure = 4,
    TerrainFailure = 5,
    SensorFailure = 6,
    SourceFailure = 7,
}

/// Final composite status encoding. Upstream rejection reasons are deliberately
/// disjoint from the reducer's valid/no-observation/numerical-failure codes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositePixelStatus {
    Valid = 0,
    NoObservations = 1,
    NumericalFailure = 2,
    Masked = 16,
    OutsideSource = 17,
    SourceNodata = 18,
    CoordinateFailure = 19,
    TerrainFailure = 20,
    SensorFailure = 21,
    SourceFailure = 22,
}

impl From<CandidateStatus> for CompositePixelStatus {
    fn from(value: CandidateStatus) -> Self {
        match value {
            CandidateStatus::Valid => Self::Valid,
            CandidateStatus::Masked => Self::Masked,
            CandidateStatus::OutsideSource => Self::OutsideSource,
            CandidateStatus::SourceNodata => Self::SourceNodata,
            CandidateStatus::CoordinateFailure => Self::CoordinateFailure,
            CandidateStatus::TerrainFailure => Self::TerrainFailure,
            CandidateStatus::SensorFailure => Self::SensorFailure,
            CandidateStatus::SourceFailure => Self::SourceFailure,
        }
    }
}

impl From<PixelStatus> for CandidateStatus {
    fn from(value: PixelStatus) -> Self {
        match value {
            PixelStatus::Valid => Self::Valid,
            PixelStatus::OutsideSource => Self::OutsideSource,
            PixelStatus::SourceNodata => Self::SourceNodata,
            PixelStatus::CoordinateFailure => Self::CoordinateFailure,
            PixelStatus::TerrainFailure => Self::TerrainFailure,
            PixelStatus::SensorFailure => Self::SensorFailure,
        }
    }
}

/// One streamed, already-aligned observation.
#[derive(Clone, Copy, Debug)]
pub enum CompositeCandidateValues<'a> {
    F64(&'a [f64]),
    Raster(Raster<'a>),
}

#[derive(Clone, Copy, Debug)]
pub struct CompositeCandidate<'a> {
    pub values: CompositeCandidateValues<'a>,
    pub validity: Option<&'a [u8]>,
    pub status: Option<&'a [CandidateStatus]>,
    pub key: Option<&'a [f64]>,
    pub qa_class: Option<&'a [u32]>,
    pub score: Option<&'a [f64]>,
    pub metric: Option<&'a [f64]>,
    pub provenance: Provenance,
}

impl<'a> CompositeCandidate<'a> {
    pub const fn new(values: &'a [f64], provenance: Provenance) -> Self {
        Self {
            values: CompositeCandidateValues::F64(values),
            validity: None,
            status: None,
            key: None,
            qa_class: None,
            score: None,
            metric: None,
            provenance,
        }
    }

    /// Construct a candidate over an already-validated native raster view.
    /// Session accumulation additionally checks exact tile shape and schema.
    pub const fn from_raster(values: Raster<'a>, provenance: Provenance) -> Self {
        Self {
            values: CompositeCandidateValues::Raster(values),
            validity: None,
            status: None,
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

    pub const fn with_status(mut self, status: &'a [CandidateStatus]) -> Self {
        self.status = Some(status);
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

/// Caller-owned output buffers for one finalized tile.
#[derive(Debug)]
pub enum CompositeStatusOutputMut<'a> {
    /// Backward-compatible reducer-only status view. Upstream reasons remain
    /// `NoObservations` because they cannot be represented by this enum.
    Reducer(&'a mut [ReducerStatus]),
    Composite(&'a mut [CompositePixelStatus]),
    Raw(&'a mut [u8]),
}

impl CompositeStatusOutputMut<'_> {
    pub fn len(&self) -> usize {
        match self {
            Self::Reducer(values) => values.len(),
            Self::Composite(values) => values.len(),
            Self::Raw(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn code(&self, index: usize) -> u8 {
        match self {
            Self::Reducer(values) => values[index] as u8,
            Self::Composite(values) => values[index] as u8,
            Self::Raw(values) => values[index],
        }
    }

    fn reducer_reborrow(&mut self) -> ReducerStatusOutputMut<'_> {
        match self {
            Self::Reducer(values) => ReducerStatusOutputMut::Typed(values),
            Self::Composite(values) => {
                // CompositePixelStatus is repr(u8). Reducer finalization writes
                // only 0/1/2, all valid CompositePixelStatus discriminants.
                let raw = unsafe {
                    std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), values.len())
                };
                ReducerStatusOutputMut::Raw(raw)
            }
            Self::Raw(values) => ReducerStatusOutputMut::Raw(values),
        }
    }

    fn replace_no_observations(&mut self, index: usize, value: CompositePixelStatus) {
        match self {
            Self::Reducer(_) => {}
            Self::Composite(values) => {
                if values[index] == CompositePixelStatus::NoObservations {
                    values[index] = value;
                }
            }
            Self::Raw(values) => {
                if values[index] == CompositePixelStatus::NoObservations as u8 {
                    values[index] = value as u8;
                }
            }
        }
    }
}

pub struct CompositeOutputMut<'a> {
    pub values: &'a mut [f64],
    pub validity: &'a mut [u8],
    pub status: CompositeStatusOutputMut<'a>,
    pub count: &'a mut [u64],
    pub scene_id: Option<&'a mut [u64]>,
    pub timestamp: Option<&'a mut [i64]>,
    pub scene_ordinal: Option<&'a mut [u64]>,
    pub selected_key: Option<&'a mut [f64]>,
    pub uncertainty: Option<&'a mut [f64]>,
}

impl<'a> CompositeOutputMut<'a> {
    pub fn new(
        values: &'a mut [f64],
        validity: &'a mut [u8],
        status: &'a mut [ReducerStatus],
        count: &'a mut [u64],
    ) -> Self {
        Self {
            values,
            validity,
            status: CompositeStatusOutputMut::Reducer(status),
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
            status: CompositeStatusOutputMut::Raw(status),
            count,
            scene_id: None,
            timestamp: None,
            scene_ordinal: None,
            selected_key: None,
            uncertainty: None,
        }
    }

    pub fn new_with_composite_status(
        values: &'a mut [f64],
        validity: &'a mut [u8],
        status: &'a mut [CompositePixelStatus],
        count: &'a mut [u64],
    ) -> Self {
        Self {
            values,
            validity,
            status: CompositeStatusOutputMut::Composite(status),
            count,
            scene_id: None,
            timestamp: None,
            scene_ordinal: None,
            selected_key: None,
            uncertainty: None,
        }
    }
}

/// Caller-owned positive-stride native output rasters. Reducers configured for
/// binary64 output use [`CompositeOutputMut`] instead.
pub struct CompositeRasterOutputMut<'a> {
    pub values: RasterMut<'a>,
    pub validity: &'a mut [u8],
    pub status: CompositeStatusOutputMut<'a>,
    pub count: &'a mut [u64],
    pub scene_id: Option<&'a mut [u64]>,
    pub timestamp: Option<&'a mut [i64]>,
    pub scene_ordinal: Option<&'a mut [u64]>,
    pub selected_key: Option<&'a mut [f64]>,
    pub uncertainty: Option<RasterMut<'a>>,
}

impl<'a> CompositeRasterOutputMut<'a> {
    pub fn new(
        values: RasterMut<'a>,
        validity: &'a mut [u8],
        status: &'a mut [ReducerStatus],
        count: &'a mut [u64],
    ) -> Self {
        Self {
            values,
            validity,
            status: CompositeStatusOutputMut::Reducer(status),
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
            status: CompositeStatusOutputMut::Raw(status),
            count,
            scene_id: None,
            timestamp: None,
            scene_ordinal: None,
            selected_key: None,
            uncertainty: None,
        }
    }

    pub fn new_with_composite_status(
        values: RasterMut<'a>,
        validity: &'a mut [u8],
        status: &'a mut [CompositePixelStatus],
        count: &'a mut [u64],
    ) -> Self {
        Self {
            values,
            validity,
            status: CompositeStatusOutputMut::Composite(status),
            count,
            scene_id: None,
            timestamp: None,
            scene_ordinal: None,
            selected_key: None,
            uncertainty: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RejectionCounts {
    pub validity_mask: u64,
    pub masked_status: u64,
    pub outside_source: u64,
    pub source_nodata: u64,
    pub coordinate_failure: u64,
    pub terrain_failure: u64,
    pub sensor_failure: u64,
    pub source_failure: u64,
    pub collapsed_upstream_failure: u64,
}
