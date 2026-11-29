// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scene identity, schema, and immutable registration primitives for compositing.
//!
//! Registries retain source and geometry handles without user callbacks.
//! Sealing freezes scene registration and orders scenes by ordinal.

use crate::{AffinePlan, DataType, Error, Interpolation, RasterSource, Result};
use std::fmt;
use std::sync::Arc;

/// Stable, caller-assigned scene identity used for replay and provenance.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SceneId(u64);

impl SceneId {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for SceneId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// Stable caller-assigned position in the composite candidate sequence.
///
/// Ordinals need only be unique; gaps are allowed. A registry sorts ascending
/// by ordinal when sealed and never derives order from insertion timing.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SceneOrdinal(u64);

impl SceneOrdinal {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Acquisition time as signed nanoseconds from the Unix epoch.
///
/// The unit and epoch are part of the type contract so ordering does not
/// depend on locale, parsing, or host clock conventions.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SceneTimestamp(i64);

impl SceneTimestamp {
    pub const fn from_unix_nanoseconds(value: i64) -> Self {
        Self(value)
    }

    pub const fn unix_nanoseconds(self) -> i64 {
        self.0
    }
}

/// Raster fields presented by every aligned candidate to a reducer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateRasterSchema {
    pub imagery_dtype: DataType,
    pub imagery_bands: usize,
    pub has_validity: bool,
    pub has_status: bool,
    pub qa_dtype: Option<DataType>,
    pub quality_dtype: Option<DataType>,
    pub index_dtype: Option<DataType>,
}

impl CandidateRasterSchema {
    pub fn new(imagery_dtype: DataType, imagery_bands: usize) -> Result<Self> {
        let schema = Self {
            imagery_dtype,
            imagery_bands,
            has_validity: false,
            has_status: false,
            qa_dtype: None,
            quality_dtype: None,
            index_dtype: None,
        };
        schema.validate()?;
        Ok(schema)
    }

    pub fn validate(self) -> Result<()> {
        if self.imagery_bands == 0 {
            return Err(Error::InvalidArgument(
                "candidate imagery band count must be nonzero".into(),
            ));
        }
        Ok(())
    }
}

/// A non-empty, half-open rectangle in destination pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PixelBounds {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl PixelBounds {
    pub fn new(x: usize, y: usize, width: usize, height: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "pixel bounds width and height must be nonzero".into(),
            ));
        }
        x.checked_add(width)
            .and_then(|_| y.checked_add(height))
            .ok_or_else(|| Error::InvalidArgument("pixel bounds overflow size_t".into()))?;
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }

    pub fn end_x(self) -> usize {
        self.x + self.width
    }

    pub fn end_y(self) -> usize {
        self.y + self.height
    }

    pub fn intersection(self, other: Self) -> Option<Self> {
        let x = self.x.max(other.x);
        let y = self.y.max(other.y);
        let end_x = self.end_x().min(other.end_x());
        let end_y = self.end_y().min(other.end_y());
        if x < end_x && y < end_y {
            Some(Self {
                x,
                y,
                width: end_x - x,
                height: end_y - y,
            })
        } else {
            None
        }
    }

    pub fn contains(self, other: Self) -> bool {
        self.x <= other.x
            && self.y <= other.y
            && self.end_x() >= other.end_x()
            && self.end_y() >= other.end_y()
    }

    pub fn pixel_count(self) -> Result<usize> {
        self.width
            .checked_mul(self.height)
            .ok_or_else(|| Error::ResourceLimit("footprint pixel count overflows size_t".into()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FootprintPrecision {
    /// Every pixel in the rectangle is covered.
    ExactRectangle,
    /// The rectangle is conservative and geometry may reject pixels inside it.
    ConservativeEnvelope,
}

/// Declared and output-clipped spatial metadata retained for tile selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneFootprint {
    pub declared: PixelBounds,
    pub output_overlap: PixelBounds,
    pub precision: FootprintPrecision,
}

impl SceneFootprint {
    fn clipped(
        declared: PixelBounds,
        output: PixelBounds,
        precision: FootprintPrecision,
    ) -> Result<Self> {
        let output_overlap = declared.intersection(output).ok_or_else(|| {
            Error::InvalidArgument("scene footprint does not overlap the output grid".into())
        })?;
        Ok(Self {
            declared,
            output_overlap,
            precision,
        })
    }

    pub fn overlaps(self, tile: PixelBounds) -> bool {
        self.output_overlap.intersection(tile).is_some()
    }

    pub fn overlap_with(self, tile: PixelBounds) -> Option<PixelBounds> {
        self.output_overlap.intersection(tile)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    NativeTiff,
}

enum SourceHandleInner {
    NativeTiff {
        source: Arc<RasterSource>,
        image_index: usize,
    },
    NativeTiffFields(SceneImagerySource),
    #[cfg(test)]
    Test {
        dtype: DataType,
        bands: usize,
    },
}

/// A retained single-band native TIFF source for imagery or candidate metadata.
#[derive(Clone)]
pub struct SceneRasterFieldSource {
    source: Arc<RasterSource>,
    image_index: usize,
    mapped_interpolation: Option<Interpolation>,
}

impl SceneRasterFieldSource {
    pub fn native_tiff(source: Arc<RasterSource>, image_index: usize) -> Result<Self> {
        let image = source.info().images.get(image_index).ok_or_else(|| {
            Error::InvalidArgument(format!("TIFF image index {image_index} is out of range"))
        })?;
        if image.bands != 1 {
            return Err(Error::InvalidArgument(
                "prepared candidate scalar source must contain exactly one band".into(),
            ));
        }
        if image.dtype.is_none() {
            return Err(Error::Unsupported(
                "prepared candidate scalar source has no supported native dtype".into(),
            ));
        }
        Ok(Self {
            source,
            image_index,
            mapped_interpolation: None,
        })
    }

    /// Construct a scalar field with an explicit resampling policy for mapped
    /// scene geometry. Validity and QA fields are restricted to nearest by
    /// registry validation; score/index fields may also declare bilinear.
    pub fn native_tiff_mapped(
        source: Arc<RasterSource>,
        image_index: usize,
        interpolation: Interpolation,
    ) -> Result<Self> {
        let mut field = Self::native_tiff(source, image_index)?;
        field.mapped_interpolation = Some(interpolation);
        Ok(field)
    }

    pub fn as_native_tiff(&self) -> (&Arc<RasterSource>, usize) {
        (&self.source, self.image_index)
    }

    pub fn dtype(&self) -> DataType {
        self.source.info().images[self.image_index]
            .dtype
            .expect("prepared scalar dtype was validated")
    }

    pub fn shape(&self) -> (usize, usize) {
        let image = &self.source.info().images[self.image_index];
        (image.width, image.height)
    }

    pub const fn mapped_interpolation(&self) -> Option<Interpolation> {
        self.mapped_interpolation
    }
}

impl fmt::Debug for SceneRasterFieldSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SceneRasterFieldSource")
            .field("path", &self.source.path())
            .field("image_index", &self.image_index)
            .field("dtype", &self.dtype())
            .field("mapped_interpolation", &self.mapped_interpolation)
            .finish()
    }
}

/// A non-empty, ordered set of single-band fields forming one imagery raster.
///
/// Every field has the same shape and dtype. Field order is band order and is
/// retained verbatim when a registry is sealed; the files never need to share
/// a container or IFD.
#[derive(Clone, Debug)]
pub struct SceneImagerySource {
    fields: Arc<[SceneRasterFieldSource]>,
    dtype: DataType,
    shape: (usize, usize),
}

impl SceneImagerySource {
    pub fn ordered_fields(fields: Vec<SceneRasterFieldSource>) -> Result<Self> {
        let first = fields.first().ok_or_else(|| {
            Error::InvalidArgument("ordered imagery fields must be non-empty".into())
        })?;
        let dtype = first.dtype();
        let shape = first.shape();
        if fields
            .iter()
            .any(|field| field.dtype() != dtype || field.shape() != shape)
        {
            return Err(Error::InvalidArgument(
                "ordered imagery fields must have identical shapes and dtypes".into(),
            ));
        }
        Ok(Self {
            fields: fields.into(),
            dtype,
            shape,
        })
    }

    pub fn fields(&self) -> &[SceneRasterFieldSource] {
        &self.fields
    }

    pub const fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn bands(&self) -> usize {
        self.fields.len()
    }

    pub const fn shape(&self) -> (usize, usize) {
        self.shape
    }
}

/// Explicit interpretation of a scalar validity raster. No bit, polarity, or
/// valid value is inferred from TIFF metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneValidityRule {
    ZeroIsValid,
    NonZeroIsValid,
    BitSetIsValid { bit: u8 },
    BitClearIsValid { bit: u8 },
    MaskedBitsClearAreValid { mask: u16 },
}

impl SceneValidityRule {
    fn validate(self, dtype: DataType) -> Result<()> {
        if dtype == DataType::F32 {
            return Err(Error::Unsupported(
                "validity rules require an integer UInt8 or UInt16 scalar source".into(),
            ));
        }
        if let Self::BitSetIsValid { bit } | Self::BitClearIsValid { bit } = self {
            let bits = dtype.size() * 8;
            if usize::from(bit) >= bits {
                return Err(Error::InvalidArgument(format!(
                    "validity bit {bit} is outside the {bits}-bit source dtype"
                )));
            }
        }
        if let Self::MaskedBitsClearAreValid { mask } = self {
            let maximum = match dtype {
                DataType::U8 => u16::from(u8::MAX),
                DataType::U16 => u16::MAX,
                DataType::F32 => unreachable!("floating validity was rejected"),
            };
            if mask == 0 || mask > maximum {
                return Err(Error::InvalidArgument(format!(
                    "validity mask {mask:#x} is empty or outside the source dtype"
                )));
            }
        }
        Ok(())
    }

    pub fn accepts(self, value: u16) -> bool {
        match self {
            Self::ZeroIsValid => value == 0,
            Self::NonZeroIsValid => value != 0,
            Self::BitSetIsValid { bit } => value & (1u16 << bit) != 0,
            Self::BitClearIsValid { bit } => value & (1u16 << bit) == 0,
            Self::MaskedBitsClearAreValid { mask } => value & mask == 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SceneValiditySource {
    field: SceneRasterFieldSource,
    rule: SceneValidityRule,
}

impl SceneValiditySource {
    pub fn new(field: SceneRasterFieldSource, rule: SceneValidityRule) -> Result<Self> {
        rule.validate(field.dtype())?;
        Ok(Self { field, rule })
    }

    pub const fn field(&self) -> &SceneRasterFieldSource {
        &self.field
    }

    pub const fn rule(&self) -> SceneValidityRule {
        self.rule
    }
}

/// Optional retained scalar fields presented to a reducer. Semantics are
/// explicit: `qa` is the raw QA class, `quality` is the score, and `index` is
/// the scalar selection key (or the third best-pixel metric).
#[derive(Clone, Debug, Default)]
pub struct SceneCandidateSources {
    pub validity: Option<SceneValiditySource>,
    pub qa: Option<SceneRasterFieldSource>,
    pub quality: Option<SceneRasterFieldSource>,
    pub index: Option<SceneRasterFieldSource>,
}

/// Retained, closed source handle. New backends require an enum variant rather
/// than a callback with unconstrained lifetime or error behavior.
#[derive(Clone)]
pub struct SceneSource {
    imagery: Arc<SourceHandleInner>,
    candidates: Arc<SceneCandidateSources>,
}

impl SceneSource {
    pub fn native_tiff(source: Arc<RasterSource>, image_index: usize) -> Result<Self> {
        if image_index >= source.info().images.len() {
            return Err(Error::InvalidArgument(format!(
                "TIFF image index {image_index} is out of range"
            )));
        }
        Ok(Self {
            imagery: Arc::new(SourceHandleInner::NativeTiff {
                source,
                image_index,
            }),
            candidates: Arc::new(SceneCandidateSources::default()),
        })
    }

    /// Retain independent single-band TIFF fields as one ordered imagery
    /// raster. This is a source/view primitive rather than a file-workflow
    /// special case, and does not materialize a scene cube.
    pub fn native_tiff_fields(imagery: SceneImagerySource) -> Self {
        Self {
            imagery: Arc::new(SourceHandleInner::NativeTiffFields(imagery)),
            candidates: Arc::new(SceneCandidateSources::default()),
        }
    }

    #[cfg(test)]
    fn test(dtype: DataType, bands: usize) -> Self {
        Self {
            imagery: Arc::new(SourceHandleInner::Test { dtype, bands }),
            candidates: Arc::new(SceneCandidateSources::default()),
        }
    }

    pub fn with_candidate_sources(mut self, sources: SceneCandidateSources) -> Self {
        self.candidates = Arc::new(sources);
        self
    }

    pub fn candidate_sources(&self) -> &SceneCandidateSources {
        &self.candidates
    }

    fn validate_candidate_sources(
        &self,
        schema: CandidateRasterSchema,
        imagery_shape: (usize, usize),
        mapped: bool,
    ) -> Result<()> {
        let sources = self.candidate_sources();
        if schema.has_validity != sources.validity.is_some() {
            return Err(Error::InvalidArgument(
                "scene validity source presence does not match the candidate schema".into(),
            ));
        }
        for (label, expected, actual) in [
            ("QA", schema.qa_dtype, sources.qa.as_ref()),
            ("quality", schema.quality_dtype, sources.quality.as_ref()),
            ("index", schema.index_dtype, sources.index.as_ref()),
        ] {
            if expected != actual.map(SceneRasterFieldSource::dtype) {
                return Err(Error::InvalidArgument(format!(
                    "scene {label} source dtype/presence does not match the candidate schema"
                )));
            }
        }
        if sources
            .qa
            .as_ref()
            .is_some_and(|source| source.dtype() == DataType::F32)
        {
            return Err(Error::Unsupported(
                "raw QA classes require an integer UInt8 or UInt16 source".into(),
            ));
        }
        if mapped {
            let all = [
                sources.validity.as_ref().map(SceneValiditySource::field),
                sources.qa.as_ref(),
                sources.quality.as_ref(),
                sources.index.as_ref(),
            ];
            if all
                .into_iter()
                .flatten()
                .any(|field| field.mapped_interpolation().is_none())
            {
                return Err(Error::InvalidArgument(
                    "mapped candidate scalar sources require an explicit interpolation policy"
                        .into(),
                ));
            }
            if sources.validity.as_ref().is_some_and(|source| {
                source.field().mapped_interpolation() != Some(Interpolation::Nearest)
            }) || sources
                .qa
                .as_ref()
                .is_some_and(|source| source.mapped_interpolation() != Some(Interpolation::Nearest))
            {
                return Err(Error::InvalidArgument(
                    "mapped validity and QA sources require nearest interpolation".into(),
                ));
            }
        }
        let mut fields = [
            sources.validity.as_ref().map(SceneValiditySource::field),
            sources.qa.as_ref(),
            sources.quality.as_ref(),
            sources.index.as_ref(),
        ]
        .into_iter()
        .flatten();
        if fields.any(|source| source.shape() != imagery_shape) {
            return Err(Error::InvalidArgument(
                "candidate scalar source shape does not match scene imagery".into(),
            ));
        }
        Ok(())
    }

    pub fn kind(&self) -> SourceKind {
        match self.imagery.as_ref() {
            SourceHandleInner::NativeTiff { .. } | SourceHandleInner::NativeTiffFields(_) => {
                SourceKind::NativeTiff
            }
            #[cfg(test)]
            SourceHandleInner::Test { .. } => SourceKind::NativeTiff,
        }
    }

    pub fn image_index(&self) -> usize {
        match self.imagery.as_ref() {
            SourceHandleInner::NativeTiff { image_index, .. } => *image_index,
            SourceHandleInner::NativeTiffFields(_) => 0,
            #[cfg(test)]
            SourceHandleInner::Test { .. } => 0,
        }
    }

    fn raster_schema(&self) -> Result<(DataType, usize, usize, usize)> {
        match self.imagery.as_ref() {
            SourceHandleInner::NativeTiff {
                source,
                image_index,
            } => {
                let image = &source.info().images[*image_index];
                let dtype = image.dtype.ok_or_else(|| {
                    Error::Unsupported(format!(
                        "TIFF image {image_index} has no supported raster dtype"
                    ))
                })?;
                Ok((dtype, image.bands, image.width, image.height))
            }
            SourceHandleInner::NativeTiffFields(imagery) => Ok((
                imagery.dtype(),
                imagery.bands(),
                imagery.shape().0,
                imagery.shape().1,
            )),
            #[cfg(test)]
            SourceHandleInner::Test { dtype, bands } => Ok((*dtype, *bands, 8, 8)),
        }
    }

    pub fn as_native_tiff(&self) -> Option<(&Arc<RasterSource>, usize)> {
        match self.imagery.as_ref() {
            SourceHandleInner::NativeTiff {
                source,
                image_index,
            } => Some((source, *image_index)),
            SourceHandleInner::NativeTiffFields(_) => None,
            #[cfg(test)]
            SourceHandleInner::Test { .. } => None,
        }
    }

    pub fn as_native_tiff_fields(&self) -> Option<&SceneImagerySource> {
        match self.imagery.as_ref() {
            SourceHandleInner::NativeTiffFields(imagery) => Some(imagery),
            SourceHandleInner::NativeTiff { .. } => None,
            #[cfg(test)]
            SourceHandleInner::Test { .. } => None,
        }
    }
}

impl fmt::Debug for SceneSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SceneSource")
            .field("kind", &self.kind())
            .field("image_index", &self.image_index())
            .field("candidate_sources", &self.candidates)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryKind {
    AlreadyAligned,
    Affine,

    Reproject,
    #[cfg(feature = "orthorect")]
    Orthorectify,
}

enum GeometryHandleInner {
    AlreadyAligned,
    Affine(Arc<AffinePlan>),

    Reproject(Arc<crate::ReprojectPlan>),
    #[cfg(feature = "orthorect")]
    Orthorectify(Arc<crate::OrthorectifyPlan>),
}

/// Retained, closed geometry handle used to prepare aligned candidate tiles.
#[derive(Clone)]
pub struct SceneGeometry(Arc<GeometryHandleInner>);

impl SceneGeometry {
    pub fn already_aligned() -> Self {
        Self(Arc::new(GeometryHandleInner::AlreadyAligned))
    }

    pub fn affine(plan: Arc<AffinePlan>) -> Self {
        Self(Arc::new(GeometryHandleInner::Affine(plan)))
    }

    pub fn reproject(plan: Arc<crate::ReprojectPlan>) -> Self {
        Self(Arc::new(GeometryHandleInner::Reproject(plan)))
    }

    #[cfg(feature = "orthorect")]
    pub fn orthorectify(plan: Arc<crate::OrthorectifyPlan>) -> Self {
        Self(Arc::new(GeometryHandleInner::Orthorectify(plan)))
    }

    pub fn kind(&self) -> GeometryKind {
        match self.0.as_ref() {
            GeometryHandleInner::AlreadyAligned => GeometryKind::AlreadyAligned,
            GeometryHandleInner::Affine(_) => GeometryKind::Affine,

            GeometryHandleInner::Reproject(_) => GeometryKind::Reproject,
            #[cfg(feature = "orthorect")]
            GeometryHandleInner::Orthorectify(_) => GeometryKind::Orthorectify,
        }
    }

    pub fn as_affine(&self) -> Option<&Arc<AffinePlan>> {
        match self.0.as_ref() {
            GeometryHandleInner::Affine(plan) => Some(plan),
            _ => None,
        }
    }

    pub fn as_reproject(&self) -> Option<&Arc<crate::ReprojectPlan>> {
        match self.0.as_ref() {
            GeometryHandleInner::Reproject(plan) => Some(plan),
            _ => None,
        }
    }

    #[cfg(feature = "orthorect")]
    pub fn as_orthorectify(&self) -> Option<&Arc<crate::OrthorectifyPlan>> {
        match self.0.as_ref() {
            GeometryHandleInner::Orthorectify(plan) => Some(plan),
            _ => None,
        }
    }

    fn validate(
        &self,
        source_shape: (usize, usize),
        candidate_schema: CandidateRasterSchema,
        output: PixelBounds,
    ) -> Result<()> {
        match self.0.as_ref() {
            GeometryHandleInner::AlreadyAligned => {
                if source_shape != (output.width, output.height) {
                    return Err(Error::InvalidArgument(format!(
                        "already-aligned source shape {}x{} does not match output shape {}x{}",
                        source_shape.0, source_shape.1, output.width, output.height
                    )));
                }
            }
            GeometryHandleInner::Affine(plan) => {
                if (plan.source_width, plan.source_height) != source_shape
                    || (plan.destination_width, plan.destination_height)
                        != (output.width, output.height)
                    || (plan.dtype, plan.bands)
                        != (
                            candidate_schema.imagery_dtype,
                            candidate_schema.imagery_bands,
                        )
                {
                    return Err(Error::InvalidArgument(
                        "affine geometry does not match source, output, or candidate schema".into(),
                    ));
                }
            }

            GeometryHandleInner::Reproject(plan) => {
                if plan.source_shape() != source_shape
                    || plan.destination_shape() != (output.width, output.height)
                    || plan.raster_schema()
                        != (
                            candidate_schema.imagery_dtype,
                            candidate_schema.imagery_bands,
                        )
                {
                    return Err(Error::InvalidArgument(
                        "reproject geometry does not match source, output, or candidate schema"
                            .into(),
                    ));
                }
            }
            #[cfg(feature = "orthorect")]
            GeometryHandleInner::Orthorectify(plan) => {
                let options = plan.options();
                if (options.source_width(), options.source_height()) != source_shape
                    || (
                        options.destination().width(),
                        options.destination().height(),
                    ) != (output.width, output.height)
                    || (options.dtype(), options.bands())
                        != (
                            candidate_schema.imagery_dtype,
                            candidate_schema.imagery_bands,
                        )
                {
                    return Err(Error::InvalidArgument(
                        "orthorectification geometry does not match source, output, or candidate schema"
                            .into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

impl fmt::Debug for SceneGeometry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("SceneGeometry")
            .field(&self.kind())
            .finish()
    }
}

#[derive(Clone, Debug)]
pub struct SceneRegistration {
    pub id: SceneId,
    pub ordinal: SceneOrdinal,
    pub acquisition_time: Option<SceneTimestamp>,
    pub source: SceneSource,
    pub geometry: SceneGeometry,
    pub footprint: PixelBounds,
    pub footprint_precision: FootprintPrecision,
}

#[derive(Clone, Debug)]
pub struct RegisteredScene {
    id: SceneId,
    ordinal: SceneOrdinal,
    acquisition_time: Option<SceneTimestamp>,
    source: SceneSource,
    geometry: SceneGeometry,
    footprint: SceneFootprint,
}

impl RegisteredScene {
    pub fn id(&self) -> SceneId {
        self.id
    }

    pub fn ordinal(&self) -> SceneOrdinal {
        self.ordinal
    }

    pub fn acquisition_time(&self) -> Option<SceneTimestamp> {
        self.acquisition_time
    }

    pub fn source(&self) -> &SceneSource {
        &self.source
    }

    pub fn geometry(&self) -> &SceneGeometry {
        &self.geometry
    }

    pub fn footprint(&self) -> SceneFootprint {
        self.footprint
    }
}

/// Mutable registration phase. `seal` consumes the builder, preventing later
/// additions from changing a sequence already used by a composite session.
#[derive(Debug)]
pub struct SceneRegistryBuilder {
    candidate_schema: CandidateRasterSchema,
    output_bounds: PixelBounds,
    scenes: Vec<SceneRegistration>,
}

impl SceneRegistryBuilder {
    pub fn new(
        candidate_schema: CandidateRasterSchema,
        output_width: usize,
        output_height: usize,
    ) -> Result<Self> {
        candidate_schema.validate()?;
        Ok(Self {
            candidate_schema,
            output_bounds: PixelBounds::new(0, 0, output_width, output_height)?,
            scenes: Vec::new(),
        })
    }

    pub fn add(&mut self, scene: SceneRegistration) -> Result<()> {
        let (dtype, bands, width, height) = scene.source.raster_schema()?;
        if (dtype, bands)
            != (
                self.candidate_schema.imagery_dtype,
                self.candidate_schema.imagery_bands,
            )
        {
            return Err(Error::InvalidArgument(format!(
                "scene {} source schema {dtype:?}/{bands} does not match candidate schema {:?}/{}",
                scene.id, self.candidate_schema.imagery_dtype, self.candidate_schema.imagery_bands
            )));
        }
        scene.source.validate_candidate_sources(
            self.candidate_schema,
            (width, height),
            scene.geometry.kind() != GeometryKind::AlreadyAligned,
        )?;
        scene
            .geometry
            .validate((width, height), self.candidate_schema, self.output_bounds)?;
        // Detect these at registration for a useful local error; seal repeats
        // validation after sorting so its immutable result is self-contained.
        if self.scenes.iter().any(|existing| existing.id == scene.id) {
            return Err(Error::InvalidArgument(format!(
                "duplicate scene ID {}",
                scene.id
            )));
        }
        if self
            .scenes
            .iter()
            .any(|existing| existing.ordinal == scene.ordinal)
        {
            return Err(Error::InvalidArgument(format!(
                "duplicate scene ordinal {}",
                scene.ordinal.get()
            )));
        }
        SceneFootprint::clipped(
            scene.footprint,
            self.output_bounds,
            scene.footprint_precision,
        )?;
        self.scenes.push(scene);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.scenes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.scenes.is_empty()
    }

    pub fn seal(mut self) -> Result<SceneRegistry> {
        self.scenes.sort_by_key(|scene| scene.ordinal);
        for pair in self.scenes.windows(2) {
            if pair[0].ordinal == pair[1].ordinal {
                return Err(Error::InvalidArgument(format!(
                    "duplicate scene ordinal {}",
                    pair[0].ordinal.get()
                )));
            }
        }
        let mut ids = self.scenes.iter().map(|scene| scene.id).collect::<Vec<_>>();
        ids.sort_unstable();
        if let Some(pair) = ids.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::InvalidArgument(format!(
                "duplicate scene ID {}",
                pair[0]
            )));
        }
        let scenes = self
            .scenes
            .into_iter()
            .map(|scene| {
                Ok(RegisteredScene {
                    id: scene.id,
                    ordinal: scene.ordinal,
                    acquisition_time: scene.acquisition_time,
                    source: scene.source,
                    geometry: scene.geometry,
                    footprint: SceneFootprint::clipped(
                        scene.footprint,
                        self.output_bounds,
                        scene.footprint_precision,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SceneRegistry {
            candidate_schema: self.candidate_schema,
            output_bounds: self.output_bounds,
            scenes: scenes.into(),
        })
    }
}

/// Immutable, ordinal-ordered scene sequence shared by pipeline executions.
#[derive(Clone, Debug)]
pub struct SceneRegistry {
    candidate_schema: CandidateRasterSchema,
    output_bounds: PixelBounds,
    scenes: Arc<[RegisteredScene]>,
}

impl SceneRegistry {
    pub fn candidate_schema(&self) -> CandidateRasterSchema {
        self.candidate_schema
    }

    pub fn output_bounds(&self) -> PixelBounds {
        self.output_bounds
    }

    pub fn scenes(&self) -> &[RegisteredScene] {
        &self.scenes
    }

    pub fn len(&self) -> usize {
        self.scenes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.scenes.is_empty()
    }

    /// Returns scenes in the same stable ordinal order as `scenes()`.
    pub fn scenes_overlapping(&self, tile: PixelBounds) -> Result<Vec<&RegisteredScene>> {
        if !self.output_bounds.contains(tile) {
            return Err(Error::InvalidArgument(
                "overlap query tile is outside the output grid".into(),
            ));
        }
        Ok(self
            .scenes
            .iter()
            .filter(|scene| scene.footprint.overlaps(tile))
            .collect())
    }

    /// Validates the identity and order portion of a reducer replay.
    pub fn validate_replay<I>(&self, sequence: I) -> Result<()>
    where
        I: IntoIterator<Item = SceneId>,
    {
        let mut actual = sequence.into_iter();
        for expected in self.scenes.iter() {
            match actual.next() {
                Some(id) if id == expected.id => {}
                Some(id) => {
                    return Err(Error::InvalidArgument(format!(
                        "scene replay order mismatch: expected {}, got {id}",
                        expected.id
                    )))
                }
                None => {
                    return Err(Error::InvalidArgument(format!(
                        "scene replay is incomplete: expected scene {}",
                        expected.id
                    )))
                }
            }
        }
        if let Some(id) = actual.next() {
            return Err(Error::InvalidArgument(format!(
                "scene replay contains unexpected scene {id}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_are_half_open_and_checked() {
        let a = PixelBounds::new(2, 3, 4, 5).unwrap();
        let b = PixelBounds::new(5, 1, 4, 4).unwrap();
        assert_eq!(a.intersection(b), PixelBounds::new(5, 3, 1, 2).ok());
        assert!(a
            .intersection(PixelBounds::new(6, 3, 1, 1).unwrap())
            .is_none());
        assert!(PixelBounds::new(usize::MAX, 0, 2, 1).is_err());
    }

    #[test]
    fn schema_rejects_zero_bands() {
        assert!(CandidateRasterSchema::new(DataType::U16, 0).is_err());
    }

    #[test]
    fn stable_identity_and_time_are_unambiguous() {
        assert_eq!(SceneId::new(42).get(), 42);
        assert_eq!(SceneOrdinal::new(7).get(), 7);
        assert_eq!(
            SceneTimestamp::from_unix_nanoseconds(-1).unix_nanoseconds(),
            -1
        );
    }

    // Registry tests that need a source use the TIFF fixtures through the
    // crate integration tests; the pure ordering validator can be exercised
    // without constructing a backend handle.
    #[test]
    fn replay_validation_checks_complete_exact_order() {
        let registry = SceneRegistry {
            candidate_schema: CandidateRasterSchema::new(DataType::U16, 1).unwrap(),
            output_bounds: PixelBounds::new(0, 0, 8, 8).unwrap(),
            scenes: vec![
                dummy_registered(10, 1),
                dummy_registered(20, 2),
                dummy_registered(30, 3),
            ]
            .into(),
        };
        assert!(registry
            .validate_replay([SceneId::new(10), SceneId::new(20), SceneId::new(30)])
            .is_ok());
        assert!(registry
            .validate_replay([SceneId::new(10), SceneId::new(30), SceneId::new(20)])
            .is_err());
        assert!(registry
            .validate_replay([SceneId::new(10), SceneId::new(20)])
            .is_err());
        assert!(registry
            .validate_replay([
                SceneId::new(10),
                SceneId::new(20),
                SceneId::new(30),
                SceneId::new(40),
            ])
            .is_err());
    }

    #[test]
    fn seal_sorts_ordinals_and_preserves_overlap_order() {
        let mut builder = test_builder();
        builder.add(test_registration(30, 30, 4)).unwrap();
        builder.add(test_registration(10, 10, 0)).unwrap();
        builder.add(test_registration(20, 20, 2)).unwrap();
        let registry = builder.seal().unwrap();
        assert_eq!(
            registry
                .scenes()
                .iter()
                .map(|scene| scene.id().get())
                .collect::<Vec<_>>(),
            [10, 20, 30]
        );
        let overlap = registry
            .scenes_overlapping(PixelBounds::new(3, 0, 2, 8).unwrap())
            .unwrap();
        assert_eq!(
            overlap
                .iter()
                .map(|scene| scene.id().get())
                .collect::<Vec<_>>(),
            [10, 20, 30]
        );
    }

    #[test]
    fn registration_rejects_duplicate_identity_and_ordinal() {
        let mut builder = test_builder();
        builder.add(test_registration(10, 1, 0)).unwrap();
        let duplicate_id = builder.add(test_registration(10, 2, 0)).unwrap_err();
        assert!(duplicate_id.to_string().contains("duplicate scene ID 10"));
        let duplicate_ordinal = builder.add(test_registration(20, 1, 0)).unwrap_err();
        assert!(duplicate_ordinal
            .to_string()
            .contains("duplicate scene ordinal 1"));
    }

    #[test]
    fn registration_rejects_nonoverlap_and_schema_mismatch() {
        let mut builder = test_builder();
        let mut outside = test_registration(10, 1, 8);
        outside.footprint = PixelBounds::new(8, 0, 1, 1).unwrap();
        assert!(builder.add(outside).is_err());

        let mut builder = test_builder();
        let mut wrong_schema = test_registration(10, 1, 0);
        wrong_schema.source = SceneSource::test(DataType::U8, 1);
        assert!(builder.add(wrong_schema).is_err());
    }

    fn test_builder() -> SceneRegistryBuilder {
        SceneRegistryBuilder::new(CandidateRasterSchema::new(DataType::U16, 1).unwrap(), 8, 8)
            .unwrap()
    }

    fn test_registration(id: u64, ordinal: u64, x: usize) -> SceneRegistration {
        SceneRegistration {
            id: SceneId::new(id),
            ordinal: SceneOrdinal::new(ordinal),
            acquisition_time: Some(SceneTimestamp::from_unix_nanoseconds(id as i64)),
            source: SceneSource::test(DataType::U16, 1),
            geometry: SceneGeometry::already_aligned(),
            footprint: PixelBounds::new(x, 0, 4, 8).unwrap(),
            footprint_precision: FootprintPrecision::ConservativeEnvelope,
        }
    }

    fn dummy_registered(id: u64, ordinal: u64) -> RegisteredScene {
        RegisteredScene {
            id: SceneId::new(id),
            ordinal: SceneOrdinal::new(ordinal),
            acquisition_time: None,
            source: SceneSource::test(DataType::U16, 1),
            geometry: SceneGeometry::already_aligned(),
            footprint: SceneFootprint {
                declared: PixelBounds::new(0, 0, 8, 8).unwrap(),
                output_overlap: PixelBounds::new(0, 0, 8, 8).unwrap(),
                precision: FootprintPrecision::ExactRectangle,
            },
        }
    }
}
