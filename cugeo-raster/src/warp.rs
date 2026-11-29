// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Affine sampling, source-window planning, and optional CRS reprojection.
//!
//! Raster memory is described by [`crate::memory`]; this module owns only the
//! geometry, sampling policy, execution route, and their observable receipts.

use crate::diagnostics::elapsed_ns;
use crate::memory::{ComputeLayout, Layout, Residency};
use crate::runtime_facts::{AllocationFacts, ByteFacts, RouteDecision, TimingFacts, TransferFacts};
use crate::{DataType, Error, Raster, RasterMut, Result};
use std::time::Instant;

pub(crate) mod bilinear_sample;
pub(crate) mod source_map;

/// Higham's `gamma(8)` bound using binary64 unit roundoff. The determinant
/// predicate below performs at most eight rounded arithmetic operations after
/// choosing exact row maxima.
pub(crate) const AFFINE_DETERMINANT_GAMMA_8: f64 = {
    const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;
    (8.0 * UNIT_ROUNDOFF) / (1.0 - 8.0 * UNIT_ROUNDOFF)
};

#[derive(Clone, Copy)]
struct ScaledDeterminant {
    row_x_scale: f64,
    row_y_scale: f64,
    a: f64,
    b: f64,
    d: f64,
    e: f64,
    determinant: f64,
    permanent: f64,
}

fn determinant_is_resolved(determinant: f64, permanent: f64) -> bool {
    determinant.abs() > AFFINE_DETERMINANT_GAMMA_8 * permanent
}

fn scaled_determinant(transform: [f64; 6], label: &str) -> Result<ScaledDeterminant> {
    if transform.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidArgument(format!(
            "{label} coefficients must be finite"
        )));
    }
    let row_x_scale = transform[1].abs().max(transform[2].abs());
    let row_y_scale = transform[4].abs().max(transform[5].abs());
    if row_x_scale == 0.0 || row_y_scale == 0.0 {
        return Err(Error::InvalidArgument(format!(
            "{label} linear part is singular"
        )));
    }
    let a = transform[1] / row_x_scale;
    let b = transform[2] / row_x_scale;
    let d = transform[4] / row_y_scale;
    let e = transform[5] / row_y_scale;
    let left = a * e;
    let right = b * d;
    let determinant = left - right;
    let permanent = left.abs() + right.abs();
    Ok(ScaledDeterminant {
        row_x_scale,
        row_y_scale,
        a,
        b,
        d,
        e,
        determinant,
        permanent,
    })
}

pub(crate) fn validate_affine_transform(transform: [f64; 6], label: &str) -> Result<()> {
    let scaled = scaled_determinant(transform, label)?;
    if !determinant_is_resolved(scaled.determinant, scaled.permanent) {
        return Err(Error::InvalidArgument(format!(
            "{label} linear part is singular or near-singular: scaled determinant {} must exceed its binary64 cancellation bound {}",
            scaled.determinant.abs(),
            AFFINE_DETERMINANT_GAMMA_8 * scaled.permanent,
        )));
    }
    Ok(())
}

pub(crate) fn invert_affine_transform(transform: [f64; 6], label: &str) -> Result<[f64; 6]> {
    validate_affine_transform(transform, label)?;
    let scaled = scaled_determinant(transform, label)?;
    let inverse_a = (scaled.e / scaled.determinant) / scaled.row_x_scale;
    let inverse_b = (-scaled.b / scaled.determinant) / scaled.row_y_scale;
    let inverse_d = (-scaled.d / scaled.determinant) / scaled.row_x_scale;
    let inverse_e = (scaled.a / scaled.determinant) / scaled.row_y_scale;
    // Direct diagonal intercept divisions avoid reciprocal double rounding at
    // strict border-recovery thresholds.
    let inverse = if transform[2] == 0.0 && transform[4] == 0.0 {
        [
            -transform[0] / transform[1],
            1.0 / transform[1],
            0.0,
            -transform[3] / transform[5],
            0.0,
            1.0 / transform[5],
        ]
    } else {
        [
            -(inverse_a * transform[0] + inverse_b * transform[3]),
            inverse_a,
            inverse_b,
            -(inverse_d * transform[0] + inverse_e * transform[3]),
            inverse_d,
            inverse_e,
        ]
    };
    if inverse.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidArgument(format!(
            "{label} inverse coefficients are not finite"
        )));
    }
    Ok(inverse)
}

pub use crate::cugeo_proj::{ReprojectHostCoordinates, ReprojectHostScratchLayout, ReprojectPlan};
pub use crate::raster_grid::GeoGrid;
pub use crate::window::{
    conservative_coordinate_window, exact_coordinate_window, CoordinateBounds,
    CoordinateWindowAccumulator, CoordinateWindowReduction, PixelWindow, RasterExtent,
    SamplingFootprint,
};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Nearest = 1,
    Bilinear = 2,
}

impl Interpolation {
    pub fn from_u32(value: u32) -> Result<Self> {
        match value {
            1 => Ok(Self::Nearest),
            2 => Ok(Self::Bilinear),
            _ => Err(Error::Unsupported(format!("interpolation code {value}"))),
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelStatus {
    Valid = 0,
    OutsideSource = 1,
    SourceNodata = 2,
    CoordinateFailure = 3,
    TerrainFailure = 4,
    SensorFailure = 5,
}

/// Scalar nodata comparison across the bands of one source pixel.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodataPolicy {
    AnyBand = 0,
    AllBands = 1,
}

impl NodataPolicy {
    pub fn from_u32(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::AnyBand),
            1 => Ok(Self::AllBands),
            _ => Err(Error::InvalidArgument(format!(
                "unknown nodata policy {value}"
            ))),
        }
    }
}

/// Invalid samples retain status/validity classification under either policy.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidOutputPolicy {
    Fill = 0,
    Preserve = 1,
}

impl InvalidOutputPolicy {
    pub fn from_u32(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Fill),
            1 => Ok(Self::Preserve),
            _ => Err(Error::InvalidArgument(format!(
                "unknown invalid output policy {value}"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WarpOptions {
    pub nodata_policy: NodataPolicy,
    pub invalid_output_policy: InvalidOutputPolicy,
    pub interpolation: Interpolation,
    pub source_nodata: Option<f64>,
    pub output_fill: f64,
}

/// Direct compute route selected from the validated source strides.
///
/// Destination layout remains independently observable because a direct BSQ
/// source to BIP destination is sampling, not a layout conversion.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeRoute {
    SingleBand = 1,
    Bip = 2,
    Bsq = 3,
    Generic = 4,
    IdentityCopy = 5,
}

impl ComputeRoute {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleBand => "single-band-direct",
            Self::Bip => "bip-direct",
            Self::Bsq => "bsq-direct",
            Self::Generic => "generic-direct",
            Self::IdentityCopy => "identity-copy",
        }
    }
}

impl From<ComputeLayout> for ComputeRoute {
    fn from(value: ComputeLayout) -> Self {
        match value {
            ComputeLayout::SingleBand => Self::SingleBand,
            ComputeLayout::Bip => Self::Bip,
            ComputeLayout::Bsq => Self::Bsq,
            ComputeLayout::Generic => Self::Generic,
        }
    }
}

/// Backend that actually executed one bound compute operation.
///
/// This advanced diagnostics enum is non-exhaustive so new observable backend
/// paths can be added without breaking downstream wildcard matches.
#[repr(u32)]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeBackend {
    HostGeneric = 1,
    CudaGeneric = 2,
    CudaMemcpy2D = 3,
    /// Owned CUDA sampler with stride-derived direct BIP source addressing.
    CudaBipSpecialized = 4,
    /// Owned one-output-pixel-per-thread binary64 UInt16 BIP nearest leaf.
    CudaU16BipPixelDouble = 5,
    /// Owned one-output-pixel-per-thread binary32 UInt16 BIP quarter-translation leaf.
    CudaU16BipQuarterFloat = 6,
    /// Optional NPP UInt16 BIP nearest leaf for its fully interior domain.
    NppU16BipNearest = 7,
}

impl ComputeBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostGeneric => "host-generic-strided",
            Self::CudaGeneric => "cuda-generic-strided",
            Self::CudaMemcpy2D => "cuda-memcpy2d",
            Self::CudaBipSpecialized => "cuda-pitched-bip-specialized",
            Self::CudaU16BipPixelDouble => "cuda-u16-bip-pixel-double",
            Self::CudaU16BipQuarterFloat => "cuda-u16-bip-quarter-float",
            Self::NppU16BipNearest => "npp-u16-bip-nearest",
        }
    }
}

/// Additive, bound-operation accounting for affine-family sampling.
///
/// `preparation_time_ns` and `execution_time_ns` use host monotonic time. For
/// host execution, preparation covers validation/dispatch and execution covers
/// the sampling loop. For CUDA, preparation covers Rust validation and route
/// binding, execution is unavailable without synchronizing the caller stream,
/// and `submission_time_ns` covers the native enqueue call only.
/// `allocated_bytes` counts operation-owned requested payload bytes, not
/// allocator metadata or a caller-owned source/destination/status allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeReceipt {
    pub source_layout: Option<Layout>,
    pub destination_layout: Layout,
    pub route: ComputeRoute,
    pub backend: ComputeBackend,
    pub logical_bytes: usize,
    pub output_bytes: usize,
    pub copy_bytes: usize,
    pub layout_conversion_bytes: usize,
    pub allocation_count: usize,
    pub allocated_bytes: usize,
    pub host_to_device_transfer_bytes: usize,
    pub device_to_host_transfer_bytes: usize,
    pub device_to_device_transfer_bytes: usize,
    pub preparation_time_ns: u64,
    pub submission_time_ns: Option<u64>,
    pub execution_time_ns: Option<u64>,
    pub total_time_ns: u64,
}

pub(crate) fn checked_logical_bytes(
    width: usize,
    height: usize,
    bands: usize,
    dtype: DataType,
) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|value| value.checked_mul(bands))
        .and_then(|value| value.checked_mul(dtype.size()))
        .ok_or_else(|| Error::ResourceLimit("compute logical byte count overflows size_t".into()))
}

pub(crate) fn exact_layout(raster: &Raster<'_>) -> Result<Layout> {
    Layout::classify(
        raster.width,
        raster.height,
        raster.bands,
        raster.row_stride,
        raster.pixel_stride,
        raster.band_stride,
        raster.dtype,
    )
}

pub(crate) fn exact_mut_layout(raster: &RasterMut<'_>) -> Result<Layout> {
    Layout::classify(
        raster.width,
        raster.height,
        raster.bands,
        raster.row_stride,
        raster.pixel_stride,
        raster.band_stride,
        raster.dtype,
    )
}

pub(crate) fn direct_route(layout: Layout) -> ComputeRoute {
    ComputeLayout::from_layout(layout).into()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_receipt(
    source_layout: Option<Layout>,
    destination_layout: Layout,
    route: ComputeRoute,
    backend: ComputeBackend,
    logical_bytes: usize,
    output_bytes: usize,
    copy_bytes: usize,
    allocation_count: usize,
    allocated_bytes: usize,
    preparation_time_ns: u64,
    submission_time_ns: Option<u64>,
    execution_time_ns: Option<u64>,
    total_time_ns: u64,
) -> ComputeReceipt {
    let bytes = ByteFacts {
        logical: logical_bytes,
        output: output_bytes,
        copied: copy_bytes,
    };
    let residency = if backend == ComputeBackend::HostGeneric {
        Residency::Host
    } else {
        Residency::CudaDevice
    };
    let decision = RouteDecision {
        operation: "affine-warp",
        semantic_key: "affine-v1",
        source_layout,
        destination_layout,
        source_residency: residency,
        destination_residency: residency,
        backend_eligible: true,
        first_rejection: None,
        memory: AllocationFacts::requested(allocation_count, allocated_bytes),
        transfers: TransferFacts::default(),
        conversion_bytes: 0,
        tiles: 1,
        subbatches: 1,
        workers: 1,
        concurrency: 1,
        fallback_allowed: false,
        selected: route,
    };
    decision.verify();
    let timings = TimingFacts {
        preparation_ns: preparation_time_ns,
        submission_ns: submission_time_ns,
        execution_ns: execution_time_ns,
        total_ns: total_time_ns,
    };
    ComputeReceipt {
        source_layout: decision.source_layout,
        destination_layout: decision.destination_layout,
        route: decision.selected,
        backend,
        logical_bytes: bytes.logical,
        output_bytes: bytes.output,
        copy_bytes: bytes.copied,
        // Direct sampling never converts layout, including BSQ-to-BIP.
        layout_conversion_bytes: 0,
        allocation_count: decision.memory.count,
        allocated_bytes: decision.memory.requested,
        host_to_device_transfer_bytes: decision.transfers.host_to_device,
        device_to_host_transfer_bytes: decision.transfers.device_to_host,
        device_to_device_transfer_bytes: decision.transfers.device_to_device,
        preparation_time_ns: timings.preparation_ns,
        submission_time_ns: timings.submission_ns,
        execution_time_ns: timings.execution_ns,
        total_time_ns: timings.total_ns,
    }
}

#[derive(Clone, Debug)]
pub struct AffinePlan {
    pub(crate) source_width: usize,
    pub(crate) source_height: usize,
    pub(crate) destination_width: usize,
    pub(crate) destination_height: usize,
    pub(crate) bands: usize,
    pub(crate) dtype: DataType,
    pub(crate) destination_to_source: [f64; 6],
    pub(crate) options: WarpOptions,
    sampling: Interpolation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceWindow {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tile {
    pub destination_x: usize,
    pub destination_y: usize,
    pub destination_width: usize,
    pub destination_height: usize,
    pub source: Option<SourceWindow>,
    pub estimated_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct TileSchedule {
    pub tile_width: usize,
    pub tile_height: usize,
    pub peak_estimated_bytes: usize,
    pub tiles: Vec<Tile>,
}

impl AffinePlan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source_width: usize,
        source_height: usize,
        destination_width: usize,
        destination_height: usize,
        bands: usize,
        dtype: DataType,
        destination_to_source: [f64; 6],
        options: WarpOptions,
    ) -> Result<Self> {
        if source_width == 0
            || source_height == 0
            || destination_width == 0
            || destination_height == 0
            || bands == 0
        {
            return Err(Error::InvalidArgument(
                "source/destination dimensions and bands must be nonzero".into(),
            ));
        }
        validate_affine_transform(destination_to_source, "affine transform")?;
        if let Some(value) = options.source_nodata {
            dtype.validate_nodata(value)?;
        }
        dtype.validate_nodata(options.output_fill)?;
        Ok(Self {
            source_width,
            source_height,
            destination_width,
            destination_height,
            bands,
            dtype,
            destination_to_source,
            sampling: imagery_interpolation(options.interpolation, source_width, source_height),
            options,
        })
    }

    pub(crate) fn sampling(&self) -> Interpolation {
        self.sampling
    }

    pub fn destination_shape(&self) -> (usize, usize, usize) {
        (self.destination_height, self.destination_width, self.bands)
    }

    pub fn source_window(
        &self,
        destination_origin: (usize, usize),
        destination_size: (usize, usize),
    ) -> Result<Option<SourceWindow>> {
        if destination_size.0 == 0
            || destination_size.1 == 0
            || destination_origin
                .0
                .checked_add(destination_size.0)
                .is_none()
            || destination_origin
                .1
                .checked_add(destination_size.1)
                .is_none()
            || destination_origin.0 + destination_size.0 > self.destination_width
            || destination_origin.1 + destination_size.1 > self.destination_height
        {
            return Err(Error::InvalidArgument(
                "destination tile is empty or outside the planned grid".into(),
            ));
        }
        let x0 = destination_origin.0 as f64 + 0.5;
        let y0 = destination_origin.1 as f64 + 0.5;
        let x1 = (destination_origin.0 + destination_size.0 - 1) as f64 + 0.5;
        let y1 = (destination_origin.1 + destination_size.1 - 1) as f64 + 0.5;
        let mapped = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)].map(|(x, y)| {
            (
                self.destination_to_source[0]
                    + self.destination_to_source[1] * x
                    + self.destination_to_source[2] * y,
                self.destination_to_source[3]
                    + self.destination_to_source[4] * x
                    + self.destination_to_source[5] * y,
            )
        });
        if mapped.iter().any(|(x, y)| !x.is_finite() || !y.is_finite()) {
            return Err(Error::InvalidArgument(
                "affine source-window calculation overflowed".into(),
            ));
        }
        let (mut minimum_x, mut maximum_x, mut minimum_y, mut maximum_y) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for (x, y) in mapped {
            minimum_x = minimum_x.min(x);
            maximum_x = maximum_x.max(x);
            minimum_y = minimum_y.min(y);
            maximum_y = maximum_y.max(y);
        }
        if self.options.interpolation == Interpolation::Bilinear {
            minimum_x -= 0.5;
            maximum_x += 0.5;
            minimum_y -= 0.5;
            maximum_y += 0.5;
        }
        clipped_window(
            minimum_x.floor(),
            maximum_x.floor(),
            minimum_y.floor(),
            maximum_y.floor(),
            self.source_width,
            self.source_height,
        )
    }

    pub fn tile_schedule(
        &self,
        preferred_size: (usize, usize),
        device_budget_bytes: usize,
    ) -> Result<TileSchedule> {
        if preferred_size.0 == 0 || preferred_size.1 == 0 || device_budget_bytes == 0 {
            return Err(Error::InvalidArgument(
                "preferred tile dimensions and device budget must be nonzero".into(),
            ));
        }
        let mut tile_width = preferred_size.0.min(self.destination_width);
        let mut tile_height = preferred_size.1.min(self.destination_height);
        loop {
            let schedule = self.schedule_for_size(tile_width, tile_height)?;
            if schedule.peak_estimated_bytes <= device_budget_bytes {
                return Ok(schedule);
            }
            if tile_width == 1 && tile_height == 1 {
                return Err(Error::ResourceLimit(format!(
                    "minimum 1x1 tile needs {} device bytes but budget is {device_budget_bytes}",
                    schedule.peak_estimated_bytes
                )));
            }
            if tile_width >= tile_height && tile_width > 1 {
                tile_width = tile_width.div_ceil(2);
            } else {
                tile_height = tile_height.div_ceil(2);
            }
        }
    }

    pub fn local_plan(&self, tile: &Tile) -> Result<Option<Self>> {
        let Some(source) = tile.source else {
            return Ok(None);
        };
        let mut local = Self::new(
            source.width,
            source.height,
            self.destination_width,
            self.destination_height,
            self.bands,
            self.dtype,
            [
                self.destination_to_source[0] - source.x as f64,
                self.destination_to_source[1],
                self.destination_to_source[2],
                self.destination_to_source[3] - source.y as f64,
                self.destination_to_source[4],
                self.destination_to_source[5],
            ],
            self.options,
        )?;
        local.sampling = self.sampling;
        Ok(Some(local))
    }

    fn schedule_for_size(&self, tile_width: usize, tile_height: usize) -> Result<TileSchedule> {
        let mut tiles = Vec::new();
        let mut peak = 0;
        for destination_y in (0..self.destination_height).step_by(tile_height) {
            for destination_x in (0..self.destination_width).step_by(tile_width) {
                let width = tile_width.min(self.destination_width - destination_x);
                let height = tile_height.min(self.destination_height - destination_y);
                let source = self.source_window((destination_x, destination_y), (width, height))?;
                let estimated_bytes = self.estimate_tile_bytes(source, width, height)?;
                peak = peak.max(estimated_bytes);
                tiles.push(Tile {
                    destination_x,
                    destination_y,
                    destination_width: width,
                    destination_height: height,
                    source,
                    estimated_bytes,
                });
            }
        }
        Ok(TileSchedule {
            tile_width,
            tile_height,
            peak_estimated_bytes: peak,
            tiles,
        })
    }

    fn estimate_tile_bytes(
        &self,
        source: Option<SourceWindow>,
        destination_width: usize,
        destination_height: usize,
    ) -> Result<usize> {
        let pixel_bytes = self
            .bands
            .checked_mul(self.dtype.size())
            .ok_or_else(|| Error::ResourceLimit("pixel byte size overflows size_t".into()))?;
        let source_pixels = source
            .map(|window| {
                window
                    .width
                    .checked_mul(window.height)
                    .ok_or_else(|| Error::ResourceLimit("source tile size overflows size_t".into()))
            })
            .transpose()?
            .unwrap_or(0);
        let destination_pixels = destination_width
            .checked_mul(destination_height)
            .ok_or_else(|| Error::ResourceLimit("destination tile size overflows size_t".into()))?;
        source_pixels
            .checked_mul(pixel_bytes)
            .and_then(|value| value.checked_add(source_pixels.div_ceil(8)))
            .and_then(|value| value.checked_add(destination_pixels.checked_mul(pixel_bytes)?))
            .and_then(|value| value.checked_add(destination_pixels))
            .and_then(|value| value.checked_add(destination_pixels.div_ceil(8)))
            .ok_or_else(|| Error::ResourceLimit("tile memory estimate overflows size_t".into()))
    }

    pub fn explain_json(&self) -> String {
        let interpolation = match self.options.interpolation {
            Interpolation::Nearest => "nearest",
            Interpolation::Bilinear => "bilinear",
        };
        let nodata_policy = match self.options.nodata_policy {
            NodataPolicy::AnyBand => "any-band",
            NodataPolicy::AllBands => "all-bands",
        };
        let invalid_output_policy = match self.options.invalid_output_policy {
            InvalidOutputPolicy::Fill => "fill",
            InvalidOutputPolicy::Preserve => "preserve",
        };
        let nodata = self
            .options
            .source_nodata
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".into());
        format!(
            concat!(
                "{{\"schema_version\":1,\"mapping\":\"destination-pixel-corner-to-source-pixel-corner\",",
                "\"pixel_evaluation\":\"center\",\"boundary\":\"source-coverage-normalized-edges\",",
                "\"nodata_policy\":\"{}\",\"invalid_output_policy\":\"{}\",",
                "\"bilinear_validity\":\"mapped-pixel-valid-normalized-neighbors\",\"integer_rounding\":\"ties-to-even\",",
                "\"source_shape\":[{},{},{}],\"destination_shape\":[{},{},{}],",
                "\"dtype\":\"{:?}\",\"interpolation\":\"{}\",\"source_nodata\":{},",
                "\"output_fill\":{},\"destination_to_source\":[{},{},{},{},{},{}]}}"
            ),
            nodata_policy,
            invalid_output_policy,
            self.source_height,
            self.source_width,
            self.bands,
            self.destination_height,
            self.destination_width,
            self.bands,
            self.dtype,
            interpolation,
            nodata,
            self.options.output_fill,
            self.destination_to_source[0],
            self.destination_to_source[1],
            self.destination_to_source[2],
            self.destination_to_source[3],
            self.destination_to_source[4],
            self.destination_to_source[5]
        )
    }

    pub fn warp_host(
        &self,
        source: Raster<'_>,
        destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
        destination_origin: (usize, usize),
    ) -> Result<()> {
        self.warp_host_with_receipt(
            source,
            destination,
            source_validity,
            destination_validity,
            status,
            destination_origin,
        )
        .map(|_| ())
    }

    /// Execute a host warp and return the route/accounting bound to the actual
    /// validated source and destination views.
    pub fn warp_host_with_receipt(
        &self,
        source: Raster<'_>,
        mut destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
        destination_origin: (usize, usize),
    ) -> Result<ComputeReceipt> {
        let total_started = Instant::now();
        self.validate_io(
            &source,
            &destination,
            source_validity,
            destination_validity.as_deref(),
            status,
            destination_origin,
        )?;
        let source_layout = exact_layout(&source)?;
        let destination_layout = exact_mut_layout(&destination)?;
        let route = direct_route(source_layout);
        let logical_bytes =
            checked_logical_bytes(source.width, source.height, source.bands, source.dtype)?;
        let output_bytes = checked_logical_bytes(
            destination.width,
            destination.height,
            destination.bands,
            destination.dtype,
        )?;
        let preparation_time_ns = elapsed_ns(total_started);
        let execution_started = Instant::now();
        let mut destination_validity = destination_validity;
        for row in 0..destination.height {
            for column in 0..destination.width {
                let destination_index = row * destination.width + column;
                let global_x = (destination_origin.0 + column) as f64 + 0.5;
                let global_y = (destination_origin.1 + row) as f64 + 0.5;
                let source_x = self.destination_to_source[0]
                    + self.destination_to_source[1] * global_x
                    + self.destination_to_source[2] * global_y;
                let source_y = self.destination_to_source[3]
                    + self.destination_to_source[4] * global_x
                    + self.destination_to_source[5] * global_y;

                let pixel_status = unsafe {
                    match self.sampling() {
                        Interpolation::Nearest => self.sample_nearest(
                            &source,
                            &mut destination,
                            source_validity,
                            (row, column),
                            (source_x, source_y),
                        ),
                        Interpolation::Bilinear => self.sample_bilinear(
                            &source,
                            &mut destination,
                            source_validity,
                            (row, column),
                            (source_x, source_y),
                        ),
                    }
                };
                status[destination_index] = pixel_status;
                if let Some(bits) = destination_validity.as_deref_mut() {
                    set_bit(bits, destination_index, pixel_status == PixelStatus::Valid);
                }
            }
        }
        let execution_time_ns = elapsed_ns(execution_started);
        Ok(compute_receipt(
            Some(source_layout),
            destination_layout,
            route,
            ComputeBackend::HostGeneric,
            logical_bytes,
            output_bytes,
            0,
            0,
            0,
            preparation_time_ns,
            None,
            Some(execution_time_ns),
            elapsed_ns(total_started),
        ))
    }

    pub(crate) fn validate_io(
        &self,
        source: &Raster<'_>,
        destination: &RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&[u8]>,
        status: &[PixelStatus],
        origin: (usize, usize),
    ) -> Result<()> {
        if (source.width, source.height, source.bands, source.dtype)
            != (
                self.source_width,
                self.source_height,
                self.bands,
                self.dtype,
            )
        {
            return Err(Error::InvalidArgument(
                "source raster does not match the affine plan".into(),
            ));
        }
        if destination.bands != self.bands || destination.dtype != self.dtype {
            return Err(Error::InvalidArgument(
                "destination band count or dtype does not match the affine plan".into(),
            ));
        }
        if origin.0.checked_add(destination.width).is_none()
            || origin.1.checked_add(destination.height).is_none()
            || origin.0 + destination.width > self.destination_width
            || origin.1 + destination.height > self.destination_height
        {
            return Err(Error::InvalidArgument(
                "destination tile is outside the planned grid".into(),
            ));
        }
        let source_pixels = source
            .width
            .checked_mul(source.height)
            .ok_or_else(|| Error::Buffer("source validity length overflows size_t".into()))?;
        let destination_pixels = destination
            .width
            .checked_mul(destination.height)
            .ok_or_else(|| Error::Buffer("destination validity length overflows size_t".into()))?;
        if source_validity.is_some_and(|bits| bits.len() < source_pixels.div_ceil(8)) {
            return Err(Error::Buffer("source validity bitmap is too small".into()));
        }
        if destination_validity.is_some_and(|bits| bits.len() < destination_pixels.div_ceil(8)) {
            return Err(Error::Buffer(
                "destination validity bitmap is too small".into(),
            ));
        }
        if status.len() < destination_pixels {
            return Err(Error::Buffer("status buffer is too small".into()));
        }
        Ok(())
    }

    pub(crate) unsafe fn sample_nearest(
        &self,
        source: &Raster<'_>,
        destination: &mut RasterMut<'_>,
        validity: Option<&[u8]>,
        output: (usize, usize),
        source_coordinate: (f64, f64),
    ) -> PixelStatus {
        let (output_row, output_column) = output;
        let (x, y) = source_coordinate;
        if !x.is_finite() || !y.is_finite() {
            self.fill(destination, output_row, output_column);
            return PixelStatus::OutsideSource;
        }
        let source_column = crate::window::floor_coordinate(x) as isize;
        let source_row = crate::window::floor_coordinate(y) as isize;
        if source_column < 0
            || source_row < 0
            || source_column >= source.width as isize
            || source_row >= source.height as isize
        {
            self.fill(destination, output_row, output_column);
            return PixelStatus::OutsideSource;
        }
        let source_column = source_column as usize;
        let source_row = source_row as usize;
        if !source_pixel_valid(
            source,
            validity,
            source_row,
            source_column,
            self.options.source_nodata,
            self.options.nodata_policy,
        ) {
            self.fill(destination, output_row, output_column);
            return PixelStatus::SourceNodata;
        }
        for band in 0..source.bands {
            destination.set(
                output_row,
                output_column,
                band,
                source.get(source_row, source_column, band),
            );
        }
        PixelStatus::Valid
    }

    pub(crate) unsafe fn sample_bilinear(
        &self,
        source: &Raster<'_>,
        destination: &mut RasterMut<'_>,
        validity: Option<&[u8]>,
        output: (usize, usize),
        source_coordinate: (f64, f64),
    ) -> PixelStatus {
        let status = bilinear_sample::sample(
            source.width,
            source.height,
            source.bands,
            source_coordinate,
            |row, column| {
                source_pixel_valid(
                    source,
                    validity,
                    row,
                    column,
                    self.options.source_nodata,
                    self.options.nodata_policy,
                )
            },
            |row, column, band| source.get(row, column, band),
            |band, value| destination.set(output.0, output.1, band, value),
        );
        if status != PixelStatus::Valid {
            self.fill(destination, output.0, output.1);
        }
        status
    }

    pub(crate) unsafe fn fill(&self, destination: &mut RasterMut<'_>, row: usize, column: usize) {
        if self.options.invalid_output_policy == InvalidOutputPolicy::Preserve {
            return;
        }
        for band in 0..destination.bands {
            destination.set(row, column, band, self.options.output_fill);
        }
    }
}

pub(crate) fn imagery_interpolation(
    interpolation: Interpolation,
    width: usize,
    height: usize,
) -> Interpolation {
    if width == 1 || height == 1 {
        Interpolation::Nearest
    } else {
        interpolation
    }
}

pub(crate) fn bilinear_axis(coordinate: f64, extent: usize) -> Option<(usize, usize, f64)> {
    if !coordinate.is_finite() || coordinate < 0.0 || coordinate >= extent as f64 {
        return None;
    }
    // Clipping center indices normalizes the surviving weights at image edges.
    let index = (coordinate - 0.5).clamp(0.0, (extent - 1) as f64);
    let lower = index.floor() as usize;
    let weight = index - lower as f64;
    let upper = if weight == 0.0 { lower } else { lower + 1 };
    Some((lower, upper, weight))
}

impl TileSchedule {
    pub fn explain_json(&self) -> String {
        let tiles = self
            .tiles
            .iter()
            .map(|tile| {
                let source = tile.source.map_or_else(
                    || "null".into(),
                    |window| {
                        format!(
                            "[{}, {}, {}, {}]",
                            window.x, window.y, window.width, window.height
                        )
                    },
                );
                format!(
                    concat!(
                        "{{\"destination\":[{},{},{},{}],\"source\":{},",
                        "\"estimated_bytes\":{}}}"
                    ),
                    tile.destination_x,
                    tile.destination_y,
                    tile.destination_width,
                    tile.destination_height,
                    source,
                    tile.estimated_bytes
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            concat!(
                "{{\"schema_version\":1,\"memory_model\":\"decoded-source+destination+status+bitmaps\",",
                "\"tile_size\":[{},{}],\"peak_estimated_bytes\":{},\"tiles\":[{}]}}"
            ),
            self.tile_width, self.tile_height, self.peak_estimated_bytes, tiles
        )
    }
}

fn clipped_window(
    minimum_x: f64,
    maximum_x: f64,
    minimum_y: f64,
    maximum_y: f64,
    width: usize,
    height: usize,
) -> Result<Option<SourceWindow>> {
    if maximum_x < 0.0 || maximum_y < 0.0 || minimum_x >= width as f64 || minimum_y >= height as f64
    {
        return Ok(None);
    }
    let x0 = minimum_x.max(0.0) as usize;
    let y0 = minimum_y.max(0.0) as usize;
    let x1 = maximum_x.min(width as f64 - 1.0) as usize;
    let y1 = maximum_y.min(height as f64 - 1.0) as usize;
    let window_width = x1
        .checked_sub(x0)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| Error::Internal("invalid clipped source x range".into()))?;
    let window_height = y1
        .checked_sub(y0)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| Error::Internal("invalid clipped source y range".into()))?;
    Ok(Some(SourceWindow {
        x: x0,
        y: y0,
        width: window_width,
        height: window_height,
    }))
}

fn get_bit(bits: &[u8], index: usize) -> bool {
    bits[index / 8] & (1 << (index % 8)) != 0
}

pub(crate) fn set_bit(bits: &mut [u8], index: usize, value: bool) {
    let mask = 1 << (index % 8);
    if value {
        bits[index / 8] |= mask;
    } else {
        bits[index / 8] &= !mask;
    }
}

unsafe fn source_pixel_valid(
    source: &Raster<'_>,
    validity: Option<&[u8]>,
    row: usize,
    column: usize,
    nodata: Option<f64>,
    policy: NodataPolicy,
) -> bool {
    if validity.is_some_and(|bits| !get_bit(bits, row * source.width + column)) {
        return false;
    }
    if let Some(nodata) = nodata {
        let matches = |band| {
            let value = source.get(row, column, band);
            (nodata.is_nan() && value.is_nan()) || value == nodata
        };
        return !match policy {
            NodataPolicy::AnyBand => (0..source.bands).any(matches),
            NodataPolicy::AllBands => (0..source.bands).all(matches),
        };
    }
    true
}

#[cfg(feature = "cuda")]
pub(crate) fn pixel_status_from_u8(value: u8) -> Result<PixelStatus> {
    match value {
        0 => Ok(PixelStatus::Valid),
        1 => Ok(PixelStatus::OutsideSource),
        2 => Ok(PixelStatus::SourceNodata),
        3 => Ok(PixelStatus::CoordinateFailure),
        4 => Ok(PixelStatus::TerrainFailure),
        5 => Ok(PixelStatus::SensorFailure),
        _ => Err(Error::Internal(format!(
            "CUDA sampler returned invalid pixel status {value}"
        ))),
    }
}

#[cfg(test)]
mod affine_validation_tests {
    use super::*;

    fn apply(transform: [f64; 6], x: f64, y: f64) -> (f64, f64) {
        (
            transform[0] + transform[1] * x + transform[2] * y,
            transform[3] + transform[4] * x + transform[5] * y,
        )
    }

    #[test]
    fn cancellation_bound_is_strict_at_the_exact_threshold() {
        assert!(!determinant_is_resolved(AFFINE_DETERMINANT_GAMMA_8, 1.0));
        let next = f64::from_bits(AFFINE_DETERMINANT_GAMMA_8.to_bits() + 1);
        assert!(determinant_is_resolved(next, 1.0));
        assert!(determinant_is_resolved(-next, 1.0));
    }

    #[test]
    fn first_representable_accepted_near_parallel_boundary_round_trips() {
        let one = 1.0f64.to_bits();
        let rejected = f64::from_bits(one + 8);
        let accepted = f64::from_bits(one + 9);
        assert!(validate_affine_transform([0.0, 1.0, 1.0, 0.0, 1.0, rejected], "test").is_err());
        let transform = [0.0, 1.0, 1.0, 0.0, 1.0, accepted];
        let inverse = invert_affine_transform(transform, "test").unwrap();
        for point in [(1.0, 0.0), (0.0, 1.0)] {
            let mapped = apply(transform, point.0, point.1);
            let round_trip = apply(inverse, mapped.0, mapped.1);
            assert!((round_trip.0 - point.0).abs() <= 0.125);
            assert!((round_trip.1 - point.1).abs() <= 0.125);
        }
    }

    #[test]
    fn anisotropic_and_negative_determinants_are_resolved_by_direction() {
        validate_affine_transform([0.0, 1.0, 0.0, 0.0, 0.0, 1.0e-15], "test").unwrap();
        validate_affine_transform([0.0, -1.0, 0.0, 0.0, 0.0, 1.0e-15], "test").unwrap();
        validate_affine_transform([0.0, 1.0e300, 0.0, 0.0, 0.0, 1.0e-300], "test").unwrap();
    }

    #[test]
    fn representable_extreme_uniform_inverses_round_trip() {
        for scale in [1.0e-300, 1.0e300] {
            let transform = [0.0, scale, 0.0, 0.0, 0.0, -scale];
            let inverse = invert_affine_transform(transform, "test").unwrap();
            let mapped = apply(transform, 0.25, -0.75);
            let round_trip = apply(inverse, mapped.0, mapped.1);
            assert!((round_trip.0 - 0.25).abs() <= 4.0 * f64::EPSILON);
            assert!((round_trip.1 + 0.75).abs() <= 4.0 * f64::EPSILON);
        }
    }

    #[test]
    fn finite_forward_map_can_have_an_unrepresentable_inverse() {
        let transform = [0.0, 1.0e-310, 0.0, 0.0, 0.0, 1.0e-310];
        validate_affine_transform(transform, "test").unwrap();
        assert!(invert_affine_transform(transform, "test").is_err());
    }
}
