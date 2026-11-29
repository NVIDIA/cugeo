// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Friendly name for the immutable orthorectification plan.
///
/// [`OrthorectifyPlan`] remains available at both its original root path and
/// this module path for source compatibility.
pub type OrthorectificationPlan = OrthorectifyPlan;

const WGS84_CRS: &str = "EPSG:4326";

/// A non-empty destination grid using pixel-corner coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct OrthorectifyGrid {
    width: usize,
    height: usize,
    transform: [f64; 6],
    crs: String,
}

impl OrthorectifyGrid {
    pub fn new(width: usize, height: usize, transform: [f64; 6], crs: &str) -> Result<Self> {
        RasterExtent::new(width, height)?;
        if transform.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidArgument(
                "destination grid transform coefficients must be finite".into(),
            ));
        }
        crate::crs::NativeCrs::new(crs)?;
        Ok(Self {
            width,
            height,
            transform,
            crs: crs.to_owned(),
        })
    }

    pub const fn width(&self) -> usize {
        self.width
    }

    pub const fn height(&self) -> usize {
        self.height
    }

    pub const fn transform(&self) -> &[f64; 6] {
        &self.transform
    }

    pub fn crs(&self) -> &str {
        &self.crs
    }

    fn coordinate(&self, column: f64, row: f64) -> (f64, f64) {
        (
            self.transform[0] + self.transform[1] * column + self.transform[2] * row,
            self.transform[3] + self.transform[4] * column + self.transform[5] * row,
        )
    }
}

/// Immutable source schema, destination grid, and image-sampling policy.
#[derive(Clone, Debug)]
pub struct OrthorectifyOptions {
    source: RasterExtent,
    bands: usize,
    dtype: DataType,
    destination: OrthorectifyGrid,
    image: WarpOptions,
}

impl OrthorectifyOptions {
    /// Validate imagery schema and sampling policy before host or CUDA planning.
    ///
    /// Invalid orthorectification pixels are filled in every band. Preserve
    /// returns [`Error::Unsupported`]; either imagery nodata policy is accepted.
    pub fn new(
        source_width: usize,
        source_height: usize,
        bands: usize,
        dtype: DataType,
        destination: OrthorectifyGrid,
        image: WarpOptions,
    ) -> Result<Self> {
        if image.invalid_output_policy == crate::warp::InvalidOutputPolicy::Preserve {
            return Err(Error::Unsupported(
                "orthorectification requires invalid-output fill".into(),
            ));
        }
        let source = RasterExtent::new(source_width, source_height)?;
        if bands == 0 {
            return Err(Error::InvalidArgument(
                "source image band count must be nonzero".into(),
            ));
        }
        if let Some(nodata) = image.source_nodata {
            dtype.validate_nodata(nodata)?;
        }
        dtype.validate_nodata(image.output_fill)?;
        Ok(Self {
            source,
            bands,
            dtype,
            destination,
            image,
        })
    }

    pub const fn source_width(&self) -> usize {
        self.source.width
    }

    pub const fn source_height(&self) -> usize {
        self.source.height
    }

    pub const fn bands(&self) -> usize {
        self.bands
    }

    pub const fn dtype(&self) -> DataType {
        self.dtype
    }

    pub const fn destination(&self) -> &OrthorectifyGrid {
        &self.destination
    }

    pub(crate) fn image_sampling(&self) -> Interpolation {
        crate::warp::imagery_interpolation(
            self.image.interpolation,
            self.source.width,
            self.source.height,
        )
    }

    pub const fn image_options(&self) -> &WarpOptions {
        &self.image
    }
}

/// A non-empty destination tile within an [`OrthorectifyGrid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrthorectifyTile {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl OrthorectifyTile {
    pub fn new(x: usize, y: usize, width: usize, height: usize) -> Result<Self> {
        PixelWindow::new(x, y, width, height)?;
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }

    fn validate(self, grid: &OrthorectifyGrid) -> Result<()> {
        let window = PixelWindow::new(self.x, self.y, self.width, self.height)?;
        let extent = RasterExtent::new(grid.width, grid.height)?;
        if !window.is_within(extent) {
            return Err(Error::InvalidArgument(
                "destination tile is outside the orthorectification grid".into(),
            ));
        }
        Ok(())
    }

    fn pixels(self) -> Result<usize> {
        self.width
            .checked_mul(self.height)
            .ok_or_else(|| Error::ResourceLimit("destination tile size overflows size_t".into()))
    }
}

/// Detailed first-failure stage retained by host geometry.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrthorectifyDetailedStatus {
    Valid = 0,
    TerrainCoordinateFailure = 1,
    TerrainOutsideCoverage = 2,
    TerrainMasked = 3,
    TerrainNodata = 4,
    TerrainNonFiniteSample = 5,
    TerrainNonFiniteHeight = 6,
    TerrainViewMismatch = 7,
    HorizontalCoordinateFailure = 8,
    RpcOutsideFootprint = 9,
    RpcNumericalFailure = 10,
    SourceOutsideCoverage = 11,
}

/// Orthorectification uses the shared pixel-status contract, including codes 4
/// and 5 for terrain and sensor failure.
pub type OrthorectifyPixelStatus = PixelStatus;

impl OrthorectifyDetailedStatus {
    pub const fn public_status(self) -> OrthorectifyPixelStatus {
        match self {
            Self::Valid => OrthorectifyPixelStatus::Valid,
            Self::SourceOutsideCoverage => OrthorectifyPixelStatus::OutsideSource,
            Self::HorizontalCoordinateFailure => OrthorectifyPixelStatus::CoordinateFailure,
            Self::TerrainCoordinateFailure
            | Self::TerrainOutsideCoverage
            | Self::TerrainMasked
            | Self::TerrainNodata
            | Self::TerrainNonFiniteSample
            | Self::TerrainNonFiniteHeight
            | Self::TerrainViewMismatch => OrthorectifyPixelStatus::TerrainFailure,
            Self::RpcOutsideFootprint | Self::RpcNumericalFailure => {
                OrthorectifyPixelStatus::SensorFailure
            }
        }
    }
}

/// Stage-specific failure accounting. Each failed pixel increments one field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrthorectifyFailureCounts {
    pub horizontal_coordinate: u64,
    pub terrain_coordinate: u64,
    pub terrain_coverage: u64,
    pub terrain_nodata: u64,
    pub terrain_vertical: u64,
    pub sensor_footprint: u64,
    pub sensor_numerical: u64,
    pub source_coverage: u64,
    pub source_nodata: u64,
}

impl OrthorectifyFailureCounts {
    fn record(&mut self, status: OrthorectifyDetailedStatus) {
        let counter = match status {
            OrthorectifyDetailedStatus::Valid => return,
            OrthorectifyDetailedStatus::HorizontalCoordinateFailure => {
                &mut self.horizontal_coordinate
            }
            OrthorectifyDetailedStatus::TerrainCoordinateFailure => &mut self.terrain_coordinate,
            OrthorectifyDetailedStatus::TerrainOutsideCoverage => &mut self.terrain_coverage,
            OrthorectifyDetailedStatus::TerrainMasked
            | OrthorectifyDetailedStatus::TerrainNodata
            | OrthorectifyDetailedStatus::TerrainNonFiniteSample => &mut self.terrain_nodata,
            OrthorectifyDetailedStatus::TerrainNonFiniteHeight => &mut self.terrain_vertical,
            OrthorectifyDetailedStatus::TerrainViewMismatch => &mut self.terrain_coordinate,
            OrthorectifyDetailedStatus::RpcOutsideFootprint => &mut self.sensor_footprint,
            OrthorectifyDetailedStatus::RpcNumericalFailure => &mut self.sensor_numerical,
            OrthorectifyDetailedStatus::SourceOutsideCoverage => &mut self.source_coverage,
        };
        *counter += 1;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyGeometryReceipt {
    pub tile: OrthorectifyTile,
    pub source_window: Option<PixelWindow>,
    pub eligible_pixels: u64,
    pub failures: OrthorectifyFailureCounts,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyReceipt {
    pub tile: OrthorectifyTile,
    pub source_window: Option<PixelWindow>,
    pub source_origin: Option<(usize, usize)>,
    pub valid_pixels: u64,
    pub failures: OrthorectifyFailureCounts,
}

/// Packed caller-owned storage required by [`OrthorectifyPlan::geometry_host_into`].
///
/// The layout retains the final source coordinate arrays and detailed status
/// through sampling. Height and coordinate-status regions are work storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrthorectifyHostScratchLayout {
    pub pixels: usize,
    pub source_x_offset: usize,
    pub source_y_offset: usize,
    pub heights_offset: usize,
    pub coordinate_status_offset: usize,
    pub detailed_status_offset: usize,
    pub bytes: usize,
    pub alignment: usize,
}

pub(crate) fn terrain_window_host_from_scratch(
    plan: &OrthorectifyPlan,
    tile: OrthorectifyTile,
    layout: OrthorectifyHostScratchLayout,
    scratch: &mut [u8],
) -> Result<Option<PixelWindow>> {
    if scratch.len() < layout.bytes {
        return Err(Error::Buffer(
            "orthorectification terrain-window scratch is smaller than its layout".into(),
        ));
    }
    let base = scratch.as_mut_ptr();
    if (base as usize + layout.source_x_offset) % std::mem::align_of::<f64>() != 0
        || (base as usize + layout.source_y_offset) % std::mem::align_of::<f64>() != 0
    {
        return Err(Error::Buffer(
            "orthorectification terrain-window scratch is not f64 aligned".into(),
        ));
    }
    let x = unsafe {
        std::slice::from_raw_parts_mut(
            base.add(layout.source_x_offset).cast::<f64>(),
            layout.pixels,
        )
    };
    let y = unsafe {
        std::slice::from_raw_parts_mut(
            base.add(layout.source_y_offset).cast::<f64>(),
            layout.pixels,
        )
    };
    let status = unsafe {
        std::slice::from_raw_parts_mut(base.add(layout.coordinate_status_offset), layout.pixels)
    };
    plan.terrain_window_host_into(tile, x, y, status)
}

/// Materialized, immutable host geometry for exactly one destination tile.
pub struct OrthorectifyGeometry {
    plan: Arc<OrthorectifyPlan>,
    tile: OrthorectifyTile,
    source_x: Vec<f64>,
    source_y: Vec<f64>,
    detailed_status: Vec<OrthorectifyDetailedStatus>,
    receipt: OrthorectifyGeometryReceipt,
}

impl OrthorectifyGeometry {
    pub const fn tile(&self) -> OrthorectifyTile {
        self.tile
    }

    pub const fn source_window(&self) -> Option<PixelWindow> {
        self.receipt.source_window
    }

    pub fn detailed_status(&self) -> &[OrthorectifyDetailedStatus] {
        &self.detailed_status
    }

    /// Immutable source pixel coordinates tied to this geometry's lifetime.
    /// No coordinate storage is copied or exposed mutably.
    pub fn source_coordinates(&self) -> (&[f64], &[f64]) {
        (&self.source_x, &self.source_y)
    }

    pub const fn receipt(&self) -> &OrthorectifyGeometryReceipt {
        &self.receipt
    }
}

/// Geometry backed by one exclusively borrowed caller scratch allocation.
///
/// The complete scratch borrow is retained even though only coordinates and
/// detailed status are read during sampling. This makes the geometry-to-sample
/// lifetime explicit and prevents work regions from being reused too early.
pub struct OrthorectifyGeometryView<'a> {
    plan: Arc<OrthorectifyPlan>,
    tile: OrthorectifyTile,
    scratch: &'a mut [u8],
    layout: OrthorectifyHostScratchLayout,
    receipt: OrthorectifyGeometryReceipt,
}

impl OrthorectifyGeometryView<'_> {
    pub const fn tile(&self) -> OrthorectifyTile {
        self.tile
    }

    pub const fn source_window(&self) -> Option<PixelWindow> {
        self.receipt.source_window
    }

    pub const fn receipt(&self) -> &OrthorectifyGeometryReceipt {
        &self.receipt
    }

    pub fn detailed_status(&self) -> &[OrthorectifyDetailedStatus] {
        // SAFETY: geometry_host_into zero-initializes this region (Valid) and
        // geometry_host_core writes only declared enum discriminants before a
        // view is returned. The enum is repr(u8), so size/alignment are one.
        unsafe {
            std::slice::from_raw_parts(
                self.scratch
                    .as_ptr()
                    .add(self.layout.detailed_status_offset)
                    .cast::<OrthorectifyDetailedStatus>(),
                self.layout.pixels,
            )
        }
    }

    /// Immutable source pixel coordinates tied to the borrowed scratch view.
    /// The slices cannot outlive the geometry or escape its exclusive scratch
    /// borrow.
    pub fn source_coordinates(&self) -> (&[f64], &[f64]) {
        (self.source_x(), self.source_y())
    }

    fn source_x(&self) -> &[f64] {
        // SAFETY: the constructor validates base alignment and layout extent,
        // and retains the complete scratch allocation for this view's lifetime.
        unsafe {
            std::slice::from_raw_parts(
                self.scratch
                    .as_ptr()
                    .add(self.layout.source_x_offset)
                    .cast::<f64>(),
                self.layout.pixels,
            )
        }
    }

    fn source_y(&self) -> &[f64] {
        // SAFETY: same layout and retained-allocation invariant as source_x.
        unsafe {
            std::slice::from_raw_parts(
                self.scratch
                    .as_ptr()
                    .add(self.layout.source_y_offset)
                    .cast::<f64>(),
                self.layout.pixels,
            )
        }
    }
}

trait HostGeometry {
    fn plan(&self) -> &Arc<OrthorectifyPlan>;
    fn tile(&self) -> OrthorectifyTile;
    fn source_x(&self) -> &[f64];
    fn source_y(&self) -> &[f64];
    fn detailed_status(&self) -> &[OrthorectifyDetailedStatus];
    fn receipt(&self) -> &OrthorectifyGeometryReceipt;
}

impl HostGeometry for OrthorectifyGeometry {
    fn plan(&self) -> &Arc<OrthorectifyPlan> {
        &self.plan
    }

    fn tile(&self) -> OrthorectifyTile {
        self.tile
    }

    fn source_x(&self) -> &[f64] {
        &self.source_x
    }

    fn source_y(&self) -> &[f64] {
        &self.source_y
    }

    fn detailed_status(&self) -> &[OrthorectifyDetailedStatus] {
        &self.detailed_status
    }

    fn receipt(&self) -> &OrthorectifyGeometryReceipt {
        &self.receipt
    }
}

impl HostGeometry for OrthorectifyGeometryView<'_> {
    fn plan(&self) -> &Arc<OrthorectifyPlan> {
        &self.plan
    }

    fn tile(&self) -> OrthorectifyTile {
        self.tile
    }

    fn source_x(&self) -> &[f64] {
        self.source_x()
    }

    fn source_y(&self) -> &[f64] {
        self.source_y()
    }

    fn detailed_status(&self) -> &[OrthorectifyDetailedStatus] {
        self.detailed_status()
    }

    fn receipt(&self) -> &OrthorectifyGeometryReceipt {
        &self.receipt
    }
}
