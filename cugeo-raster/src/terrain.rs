// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::io::MetadataValue;
use crate::warp::{invert_affine_transform, validate_affine_transform};
#[cfg(feature = "orthorect")]
use crate::window::PixelWindow;
use crate::{Error, Interpolation, Result};
use crate::{ImageInfo, NativeRasterMut, NativeSampleType, RasterSource};
use std::marker::PhantomData;

pub(crate) mod ray;

#[cfg(feature = "orthorect")]
pub(crate) fn validate_declared_nodata(
    label: &str,
    file: Option<f64>,
    planned: Option<f64>,
) -> Result<()> {
    if let Some(file) = file {
        let represented =
            planned.is_some_and(|planned| (file.is_nan() && planned.is_nan()) || file == planned);
        if !represented {
            return Err(Error::InvalidArgument(format!(
                "{label} TIFF nodata metadata is not represented by the semantic plan"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "orthorect")]
pub(crate) fn packed_window_view<'a>(
    terrain: &TerrainPlan,
    window: PixelWindow,
    bytes: &'a [u8],
) -> Result<TerrainView<'a>> {
    let dtype = terrain.options().dtype;
    let row_stride = window
        .width
        .checked_mul(dtype.size())
        .ok_or_else(|| Error::Buffer("terrain view row stride overflows size_t".into()))?;
    let view = unsafe {
        TerrainView::from_raw_window(
            bytes.as_ptr(),
            bytes.len(),
            window.x,
            window.y,
            window.width,
            window.height,
            row_stride,
            dtype.size(),
            dtype,
            None,
        )?
    };
    terrain.validate_view(&view)?;
    Ok(view)
}

pub(crate) fn dem_scale_offset(image: &ImageInfo, scale: f64, offset: f64) -> Result<(f64, f64)> {
    fn value(metadata: Option<&MetadataValue<f64>>, default: f64, label: &str) -> Result<f64> {
        match metadata.copied().unwrap_or(MetadataValue::Absent) {
            MetadataValue::Absent => Ok(default),
            MetadataValue::Present(value) if value.is_finite() => Ok(value),
            _ => Err(Error::Unsupported(format!(
                "DEM TIFF {label} metadata is present but unsupported"
            ))),
        }
    }
    Ok((
        value(image.band_scales.first(), scale, "scale")?,
        value(image.band_offsets.first(), offset, "offset")?,
    ))
}

fn native_nodata(image: &ImageInfo) -> Result<Option<f64>> {
    image
        .nodata
        .map(|value| {
            // An out-of-range sentinel cannot match a finite native sample.
            if image.sample_type == Some(NativeSampleType::F32)
                && (value.is_nan() || (value.is_finite() && (value as f32).is_finite()))
            {
                TerrainDataType::F32.canonical_nodata(value)
            } else {
                Ok(value)
            }
        })
        .transpose()
}

#[cfg(feature = "orthorect")]
pub(crate) fn validate_dem_crs(source: &RasterSource, planned: &str) -> Result<()> {
    let stored = source
        .dataset_info()
        .georeference()
        .crs()
        .ok_or_else(|| Error::Unsupported("DEM TIFF has no complete CRS definition".into()))?
        .scoped_definition()?;
    if !crate::crs::NativeCrs::new(&stored)?
        .equivalent(&crate::crs::NativeCrs::new(planned)?, true)?
    {
        return Err(Error::InvalidArgument(
            "DEM TIFF CRS differs from the terrain plan".into(),
        ));
    }
    Ok(())
}

#[cfg(feature = "orthorect")]
pub(crate) fn validate_dem_nodata(image: &ImageInfo, planned: Option<f64>) -> Result<()> {
    validate_declared_nodata("DEM", native_nodata(image)?, planned)
}

impl RasterSource {
    /// Decode the first single-band native image to binary64 terrain nodes.
    /// Raw nodata is compared in the source dtype before scale, offset and
    /// `metres_per_unit` are applied. Invalid nodes become NaN. Heights retain
    /// the declared vertical reference; no geoid conversion is performed.
    /// Reads and allocation complete on the host; no CUDA stream is used.
    pub fn read_terrain_nodes(
        &self,
        metres_per_unit: f64,
        vertical_reference: TerrainVerticalReference,
    ) -> Result<Vec<f64>> {
        if !metres_per_unit.is_finite() || metres_per_unit <= 0.0 {
            return Err(Error::InvalidArgument(
                "terrain needs positive explicit height units".into(),
            ));
        }
        if vertical_reference == TerrainVerticalReference::Unknown {
            return Err(Error::Unsupported(
                "terrain needs an explicit vertical reference".into(),
            ));
        }
        let image = self
            .info()
            .images
            .first()
            .ok_or_else(|| Error::InvalidArgument("terrain has no image".into()))?;
        if image.bands != 1 || self.info().images.iter().any(ImageInfo::is_mask) {
            return Err(Error::Unsupported(
                "terrain needs one band without a TIFF mask IFD".into(),
            ));
        }
        let sample = image
            .sample_type
            .ok_or_else(|| Error::Unsupported("native terrain sample type".into()))?;
        let unit = sample.size();
        let extent = image
            .width
            .checked_mul(image.height)
            .and_then(|n| n.checked_mul(unit))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| Error::Buffer("terrain byte extent overflow".into()))?;
        let mut storage = vec![0u64; extent.div_ceil(8)];
        let mut destination = unsafe {
            NativeRasterMut::from_raw(
                storage.as_mut_ptr().cast(),
                extent,
                image.width,
                image.height,
                1,
                image.width * unit,
                unit,
                unit,
                sample,
            )?
        };
        self.read_native_host(0, [0, 0, image.width, image.height], &mut destination)?;
        let (scale, offset) = dem_scale_offset(image, 1.0, 0.0)?;
        let nodata = native_nodata(image)?;
        let options = TerrainOptions {
            dtype: TerrainDataType::F64,
            scale,
            offset,
            nodata,
            units: TerrainUnit::Metre,
            vertical_reference,
            ..TerrainOptions::default()
        };
        let bytes = unsafe { std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), extent) };
        Ok(bytes
            .chunks_exact(unit)
            .map(|b| {
                let raw = match sample {
                    NativeSampleType::U8 => b[0] as f64,
                    NativeSampleType::U16 => u16::from_ne_bytes(b.try_into().unwrap()) as f64,
                    NativeSampleType::I16 => i16::from_ne_bytes(b.try_into().unwrap()) as f64,
                    NativeSampleType::I32 => i32::from_ne_bytes(b.try_into().unwrap()) as f64,
                    NativeSampleType::F32 => f32::from_ne_bytes(b.try_into().unwrap()) as f64,
                    NativeSampleType::F64 => f64::from_ne_bytes(b.try_into().unwrap()),
                };
                options
                    .height(raw)
                    .map(|v| v * metres_per_unit)
                    .ok()
                    .filter(|v| v.is_finite())
                    .unwrap_or(f64::NAN)
            })
            .collect())
    }
}

/// Native sample types accepted by the raster terrain path.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainDataType {
    I16 = 1,
    I32 = 2,
    F32 = 3,
    F64 = 4,
}

impl TerrainDataType {
    pub fn from_u32(value: u32) -> Result<Self> {
        match value {
            1 => Ok(Self::I16),
            2 => Ok(Self::I32),
            3 => Ok(Self::F32),
            4 => Ok(Self::F64),
            _ => Err(Error::Unsupported(format!("terrain dtype code {value}"))),
        }
    }

    pub const fn size(self) -> usize {
        match self {
            Self::I16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn canonical_nodata(self, value: f64) -> Result<f64> {
        let value = match self {
            Self::I16
                if value.is_finite()
                    && value.fract() == 0.0
                    && (i16::MIN as f64..=i16::MAX as f64).contains(&value) =>
            {
                value
            }
            Self::I32
                if value.is_finite()
                    && value.fract() == 0.0
                    && (i32::MIN as f64..=i32::MAX as f64).contains(&value) =>
            {
                value
            }
            Self::F32 if value.is_nan() => f64::NAN,
            Self::F32 if value.is_finite() && (value as f32).is_finite() => (value as f32) as f64,
            Self::F64 if value.is_nan() || value.is_finite() => value,
            _ => {
                return Err(Error::InvalidArgument(format!(
                    "terrain nodata {value} is not representable as {self:?}"
                )))
            }
        };
        Ok(value)
    }
}

/// Units of the physical heights produced by a terrain plan.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainUnit {
    Unknown = 0,
    Metre = 1,
    Foot = 2,
}

impl TerrainUnit {
    pub fn from_u32(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Unknown),
            1 => Ok(Self::Metre),
            2 => Ok(Self::Foot),
            _ => Err(Error::Unsupported(format!(
                "terrain height-unit code {value}"
            ))),
        }
    }
}

/// Compatibility alias for callers that use the plural spelling.
pub type TerrainUnits = TerrainUnit;

/// Declared vertical reference of the sampled heights.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainVerticalReference {
    Unknown = 0,
    Wgs84Ellipsoid = 1,
    Orthometric = 2,
}

impl TerrainVerticalReference {
    pub fn from_u32(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Unknown),
            1 => Ok(Self::Wgs84Ellipsoid),
            2 => Ok(Self::Orthometric),
            _ => Err(Error::Unsupported(format!(
                "terrain vertical-reference code {value}"
            ))),
        }
    }
}

/// Pixel-corner grid and complete CRS for a raster terrain model.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainGrid {
    pub width: usize,
    pub height: usize,
    pub transform: [f64; 6],
    pub crs: String,
}

impl TerrainGrid {
    pub fn new(width: usize, height: usize, transform: [f64; 6], crs: &str) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "terrain grid width and height must be nonzero".into(),
            ));
        }
        crate::crs::NativeCrs::new(crs)?;
        validate_affine_transform(transform, "terrain grid transform")?;
        inverse_transform(transform)?;
        Ok(Self {
            width,
            height,
            transform,
            crs: crs.to_owned(),
        })
    }

    /// Convert a pixel-corner coordinate to this grid's horizontal CRS.
    pub fn coordinate(&self, column: f64, row: f64) -> (f64, f64) {
        apply_transform(self.transform, column, row)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainOptions {
    pub interpolation: Interpolation,
    pub dtype: TerrainDataType,
    /// Applied in binary64 after loading each native sample.
    pub scale: f64,
    /// Applied in binary64 after `scale`.
    pub offset: f64,
    /// A raw, unscaled sample value. NaN matches any NaN sample.
    pub nodata: Option<f64>,
    pub units: TerrainUnit,
    pub vertical_reference: TerrainVerticalReference,
}

impl Default for TerrainOptions {
    fn default() -> Self {
        Self {
            interpolation: Interpolation::Bilinear,
            dtype: TerrainDataType::F32,
            scale: 1.0,
            offset: 0.0,
            nodata: None,
            units: TerrainUnit::Metre,
            vertical_reference: TerrainVerticalReference::Wgs84Ellipsoid,
        }
    }
}

impl TerrainOptions {
    fn height(&self, raw: f64) -> TerrainSampleResult {
        if self
            .nodata
            .is_some_and(|nodata| (nodata.is_nan() && raw.is_nan()) || raw == nodata)
        {
            return Err(TerrainFailure::Nodata);
        }
        if !raw.is_finite() {
            return Err(TerrainFailure::NonFiniteSample);
        }
        let height = raw * self.scale + self.offset;
        if height.is_finite() {
            Ok(height)
        } else {
            Err(TerrainFailure::NonFiniteHeight)
        }
    }
}

/// A validated, immutable raster-terrain sampling plan.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainPlan {
    grid: TerrainGrid,
    options: TerrainOptions,
    inverse_grid: [f64; 6],
}

/// A caller-owned, positive-stride single-band DEM view.
#[derive(Clone, Copy, Debug)]
pub struct TerrainView<'a> {
    data: *const u8,
    pub origin_x: usize,
    pub origin_y: usize,
    pub width: usize,
    pub height: usize,
    pub row_stride: usize,
    pub pixel_stride: usize,
    pub dtype: TerrainDataType,
    validity: Option<&'a [u8]>,
    _owner: PhantomData<&'a [u8]>,
}

/// Detailed terrain-stage failure. All variants collapse to public pixel status
/// 4, but remain separate for execution receipts and diagnostics.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerrainFailure {
    Coordinate = 1,
    OutsideCoverage = 2,
    Masked = 3,
    Nodata = 4,
    NonFiniteSample = 5,
    NonFiniteHeight = 6,
    ViewMismatch = 7,
}

pub type TerrainSampleResult = std::result::Result<f64, TerrainFailure>;
pub type TerrainCoordinateResult = std::result::Result<(f64, f64), TerrainFailure>;

/// Caller-queryable storage for a materialized terrain stage.
///
/// Heights are binary64 followed by one detailed-status byte per pixel. A
/// valid height has status zero; a failed height uses its `TerrainFailure`
/// discriminant. Coordinate arrays belong to the surrounding geometry plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TerrainScratchLayout {
    pub pixels: usize,
    pub heights_offset: usize,
    pub status_offset: usize,
    pub bytes: usize,
    pub alignment: usize,
}

impl TerrainPlan {
    /// Construct the qualified W1 raster terrain path.
    pub fn raster(grid: TerrainGrid, mut options: TerrainOptions) -> Result<Self> {
        // Recheck because callers may construct the public grid fields directly.
        if grid.width == 0 || grid.height == 0 {
            return Err(Error::InvalidArgument(
                "terrain grid width and height must be nonzero".into(),
            ));
        }
        crate::crs::NativeCrs::new(&grid.crs)?;
        if grid.transform.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidArgument(
                "terrain grid transform coefficients must be finite".into(),
            ));
        }
        let inverse_grid = inverse_transform(grid.transform)?;
        if !options.scale.is_finite() || !options.offset.is_finite() {
            return Err(Error::InvalidArgument(
                "terrain scale and offset must be finite".into(),
            ));
        }
        if options.units != TerrainUnit::Metre {
            return Err(Error::Unsupported(
                "W1 terrain heights must be declared in metres".into(),
            ));
        }
        if options.vertical_reference == TerrainVerticalReference::Unknown {
            return Err(Error::Unsupported(
                "terrain heights must declare a WGS84 ellipsoidal or orthometric reference".into(),
            ));
        }
        options.nodata = options
            .nodata
            .map(|value| options.dtype.canonical_nodata(value))
            .transpose()?;
        Ok(Self {
            grid,
            options,
            inverse_grid,
        })
    }

    pub const fn grid(&self) -> &TerrainGrid {
        &self.grid
    }

    pub const fn options(&self) -> &TerrainOptions {
        &self.options
    }

    pub fn crs(&self) -> &str {
        &self.grid.crs
    }

    /// Convert a horizontal coordinate in `crs()` to a pixel-corner coordinate.
    pub fn coordinate_to_pixel(&self, x: f64, y: f64) -> TerrainCoordinateResult {
        if !x.is_finite() || !y.is_finite() {
            return Err(TerrainFailure::Coordinate);
        }
        let coordinate = apply_transform(self.inverse_grid, x, y);
        if coordinate.0.is_finite() && coordinate.1.is_finite() {
            Ok(coordinate)
        } else {
            Err(TerrainFailure::Coordinate)
        }
    }

    pub fn validate_view(&self, view: &TerrainView<'_>) -> Result<()> {
        let end_x = view.origin_x.checked_add(view.width);
        let end_y = view.origin_y.checked_add(view.height);
        if view.dtype != self.options.dtype
            || end_x.is_none_or(|end| end > self.grid.width)
            || end_y.is_none_or(|end| end > self.grid.height)
        {
            return Err(Error::InvalidArgument(
                "terrain view window or dtype does not match the terrain plan".into(),
            ));
        }
        Ok(())
    }

    /// Sample at a horizontal coordinate expressed in `crs()`.
    ///
    /// This low-level hot path performs no allocation. Call `validate_view`
    /// once before a sampling loop when a mismatched view should be reported as
    /// a structural `Error` rather than `TerrainFailure::ViewMismatch`.
    pub fn sample(&self, view: &TerrainView<'_>, x: f64, y: f64) -> TerrainSampleResult {
        if self.validate_view(view).is_err() {
            return Err(TerrainFailure::ViewMismatch);
        }
        let (global_x, global_y) = self.coordinate_to_pixel(x, y)?;
        let x = global_x - view.origin_x as f64;
        let y = global_y - view.origin_y as f64;
        unsafe {
            match self.options.interpolation {
                Interpolation::Nearest => self.sample_nearest(view, x, y),
                Interpolation::Bilinear => self.sample_bilinear(view, x, y),
            }
        }
    }

    /// Query caller-owned height/status storage without allocating it.
    pub fn scratch_layout(&self, width: usize, height: usize) -> Result<TerrainScratchLayout> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "terrain scratch width and height must be nonzero".into(),
            ));
        }
        let pixels = width.checked_mul(height).ok_or_else(|| {
            Error::ResourceLimit("terrain scratch pixel count overflows size_t".into())
        })?;
        let status_offset = pixels
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| {
                Error::ResourceLimit("terrain height scratch overflows size_t".into())
            })?;
        let bytes = status_offset
            .checked_add(pixels)
            .ok_or_else(|| Error::ResourceLimit("terrain scratch size overflows size_t".into()))?;
        Ok(TerrainScratchLayout {
            pixels,
            heights_offset: 0,
            status_offset,
            bytes,
            alignment: std::mem::align_of::<f64>(),
        })
    }

    pub fn explain_json(&self) -> String {
        let interpolation = match self.options.interpolation {
            Interpolation::Nearest => "nearest",
            Interpolation::Bilinear => "bilinear",
        };
        let nodata = self
            .options
            .nodata
            .map(|value| {
                if value.is_nan() {
                    "\"NaN\"".into()
                } else {
                    value.to_string()
                }
            })
            .unwrap_or_else(|| "null".into());
        format!(
            concat!(
                "{{\"schema_version\":2,\"kind\":\"raster\",\"grid_convention\":\"pixel-corner\",",
                "\"shape\":[{},{}],\"crs\":{},\"dtype\":\"{:?}\",",
                "\"interpolation\":\"{}\",\"boundary\":\"strict-contributing-neighbors\",",
                "\"scale\":{},\"offset\":{},\"nodata\":{},\"units\":\"metre\",",
                "\"vertical_reference\":\"{}\"}}"
            ),
            self.grid.height,
            self.grid.width,
            serde_json::to_string(&self.grid.crs).expect("serialize terrain CRS"),
            self.options.dtype,
            interpolation,
            self.options.scale,
            self.options.offset,
            nodata,
            match self.options.vertical_reference {
                TerrainVerticalReference::Unknown => "unknown",
                TerrainVerticalReference::Wgs84Ellipsoid => "wgs84_ellipsoid",
                TerrainVerticalReference::Orthometric => "orthometric",
            }
        )
    }

    unsafe fn sample_nearest(&self, view: &TerrainView<'_>, x: f64, y: f64) -> TerrainSampleResult {
        if x < 0.0 || y < 0.0 || x >= view.width as f64 || y >= view.height as f64 {
            return Err(TerrainFailure::OutsideCoverage);
        }
        self.height(view, y.floor() as usize, x.floor() as usize)
    }

    unsafe fn sample_bilinear(
        &self,
        view: &TerrainView<'_>,
        x: f64,
        y: f64,
    ) -> TerrainSampleResult {
        let index_x = x - 0.5;
        let index_y = y - 0.5;
        if !index_x.is_finite() || !index_y.is_finite() {
            return Err(TerrainFailure::Coordinate);
        }
        let x0 = index_x.floor();
        let y0 = index_y.floor();
        let wx = index_x - x0;
        let wy = index_y - y0;
        if x0 < 0.0
            || y0 < 0.0
            || x0 >= view.width as f64
            || y0 >= view.height as f64
            || (wx != 0.0 && x0 + 1.0 >= view.width as f64)
            || (wy != 0.0 && y0 + 1.0 >= view.height as f64)
        {
            return Err(TerrainFailure::OutsideCoverage);
        }
        let (x0, y0) = (x0 as usize, y0 as usize);
        let x1 = if wx == 0.0 { x0 } else { x0 + 1 };
        let y1 = if wy == 0.0 { y0 } else { y0 + 1 };

        // Zero-weight neighbors are represented by the contributing index,
        // so they are never read or checked for mask/nodata.
        let top_left = self.height(view, y0, x0)?;
        let top_right = if x1 == x0 {
            top_left
        } else {
            self.height(view, y0, x1)?
        };
        let bottom_left = if y1 == y0 {
            top_left
        } else {
            self.height(view, y1, x0)?
        };
        let bottom_right = if x1 == x0 && y1 == y0 {
            top_left
        } else if x1 == x0 {
            bottom_left
        } else if y1 == y0 {
            top_right
        } else {
            self.height(view, y1, x1)?
        };
        let top = top_left * (1.0 - wx) + top_right * wx;
        let bottom = bottom_left * (1.0 - wx) + bottom_right * wx;
        let height = top * (1.0 - wy) + bottom * wy;
        if height.is_finite() {
            Ok(height)
        } else {
            Err(TerrainFailure::NonFiniteHeight)
        }
    }

    unsafe fn height(
        &self,
        view: &TerrainView<'_>,
        row: usize,
        column: usize,
    ) -> TerrainSampleResult {
        let index = row * view.width + column;
        if view
            .validity
            .is_some_and(|bits| bits[index / 8] & (1 << (index % 8)) == 0)
        {
            return Err(TerrainFailure::Masked);
        }
        let raw = view.get(row, column);
        self.options.height(raw)
    }
}

impl<'a> TerrainView<'a> {
    /// Construct a borrowed DEM view after validating its entire address range.
    ///
    /// # Safety
    /// The described byte range must remain readable for `'a` and must not be
    /// mutated concurrently while sampling uses it.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw(
        data: *const u8,
        extent: usize,
        width: usize,
        height: usize,
        row_stride: usize,
        pixel_stride: usize,
        dtype: TerrainDataType,
        validity: Option<&'a [u8]>,
    ) -> Result<Self> {
        Self::from_raw_window(
            data,
            extent,
            0,
            0,
            width,
            height,
            row_stride,
            pixel_stride,
            dtype,
            validity,
        )
    }

    /// Construct a borrowed DEM window whose origin is expressed in the full
    /// terrain grid's pixel coordinates.
    ///
    /// # Safety
    /// The described byte range must remain readable for `'a` and must not be
    /// mutated concurrently while sampling uses it.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw_window(
        data: *const u8,
        extent: usize,
        origin_x: usize,
        origin_y: usize,
        width: usize,
        height: usize,
        row_stride: usize,
        pixel_stride: usize,
        dtype: TerrainDataType,
        validity: Option<&'a [u8]>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "terrain view width and height must be nonzero".into(),
            ));
        }
        origin_x
            .checked_add(width)
            .and_then(|_| origin_y.checked_add(height))
            .ok_or_else(|| Error::Buffer("terrain view window overflows size_t".into()))?;
        if data.is_null() {
            return Err(Error::Buffer("null terrain pointer".into()));
        }
        let element = dtype.size();
        if row_stride < element || pixel_stride < element {
            return Err(Error::Buffer(
                "terrain strides must be positive and at least one element".into(),
            ));
        }
        let address = data as usize;
        if address % element != 0 || row_stride % element != 0 || pixel_stride % element != 0 {
            return Err(Error::Buffer(
                "terrain pointer or stride is misaligned".into(),
            ));
        }
        let required = Self::required_bytes(width, height, row_stride, pixel_stride, dtype)?;
        if required > extent {
            return Err(Error::Buffer(format!(
                "terrain layout needs {required} bytes but extent is {extent}"
            )));
        }
        address
            .checked_add(required)
            .ok_or_else(|| Error::Buffer("terrain address range overflows size_t".into()))?;
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| Error::Buffer("terrain validity length overflows size_t".into()))?;
        if validity.is_some_and(|bits| bits.len() < pixels.div_ceil(8)) {
            return Err(Error::Buffer("terrain validity bitmap is too small".into()));
        }
        Ok(Self {
            data,
            origin_x,
            origin_y,
            width,
            height,
            row_stride,
            pixel_stride,
            dtype,
            validity,
            _owner: PhantomData,
        })
    }

    pub fn required_bytes(
        width: usize,
        height: usize,
        row_stride: usize,
        pixel_stride: usize,
        dtype: TerrainDataType,
    ) -> Result<usize> {
        if width == 0 || height == 0 {
            return Ok(0);
        }
        (height - 1)
            .checked_mul(row_stride)
            .and_then(|value| value.checked_add((width - 1).checked_mul(pixel_stride)?))
            .and_then(|value| value.checked_add(dtype.size()))
            .ok_or_else(|| Error::Buffer("terrain byte range overflows size_t".into()))
    }

    pub const fn validity(&self) -> Option<&'a [u8]> {
        self.validity
    }

    pub const fn origin(&self) -> (usize, usize) {
        (self.origin_x, self.origin_y)
    }

    unsafe fn get(&self, row: usize, column: usize) -> f64 {
        let offset = row * self.row_stride + column * self.pixel_stride;
        match self.dtype {
            TerrainDataType::I16 => *(self.data.add(offset) as *const i16) as f64,
            TerrainDataType::I32 => *(self.data.add(offset) as *const i32) as f64,
            TerrainDataType::F32 => *(self.data.add(offset) as *const f32) as f64,
            TerrainDataType::F64 => *(self.data.add(offset) as *const f64),
        }
    }
}

fn inverse_transform(transform: [f64; 6]) -> Result<[f64; 6]> {
    invert_affine_transform(transform, "terrain grid transform")
}

fn apply_transform(transform: [f64; 6], x: f64, y: f64) -> (f64, f64) {
    (
        transform[0] + transform[1] * x + transform[2] * y,
        transform[3] + transform[4] * x + transform[5] * y,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(width: usize, height: usize) -> TerrainGrid {
        TerrainGrid::new(
            width,
            height,
            [100.0, 2.0, 0.5, 200.0, -0.25, -3.0],
            "EPSG:32631",
        )
        .unwrap()
    }

    fn options(dtype: TerrainDataType, interpolation: Interpolation) -> TerrainOptions {
        TerrainOptions {
            interpolation,
            dtype,
            ..TerrainOptions::default()
        }
    }

    unsafe fn view<'a, T>(
        values: &'a [T],
        width: usize,
        height: usize,
        dtype: TerrainDataType,
        validity: Option<&'a [u8]>,
    ) -> TerrainView<'a> {
        TerrainView::from_raw(
            values.as_ptr().cast(),
            std::mem::size_of_val(values),
            width,
            height,
            width * dtype.size(),
            dtype.size(),
            dtype,
            validity,
        )
        .unwrap()
    }

    #[test]
    fn grid_inverse_round_trips_rotated_coordinates() {
        let plan = TerrainPlan::raster(
            grid(3, 2),
            options(TerrainDataType::F32, Interpolation::Nearest),
        )
        .unwrap();
        let coordinate = plan.grid().coordinate(1.25, 0.75);
        let pixel = plan
            .coordinate_to_pixel(coordinate.0, coordinate.1)
            .unwrap();
        assert!((pixel.0 - 1.25).abs() < 1e-12);
        assert!((pixel.1 - 0.75).abs() < 1e-12);
    }

    #[test]
    fn samples_every_dtype_with_binary64_scale_and_offset() {
        macro_rules! check {
            ($values:expr, $dtype:expr, $expected:expr) => {{
                let mut terrain_options = options($dtype, Interpolation::Nearest);
                terrain_options.scale = 0.25;
                terrain_options.offset = -2.0;
                let plan = TerrainPlan::raster(grid(2, 1), terrain_options).unwrap();
                let coordinate = plan.grid().coordinate(1.5, 0.5);
                let terrain_view = unsafe { view(&$values, 2, 1, $dtype, None) };
                assert_eq!(
                    plan.sample(&terrain_view, coordinate.0, coordinate.1),
                    Ok($expected)
                );
            }};
        }
        check!([4i16, -8], TerrainDataType::I16, -4.0);
        check!([4i32, 40], TerrainDataType::I32, 8.0);
        check!([4.0f32, 12.0], TerrainDataType::F32, 1.0);
        check!([4.0f64, 20.0], TerrainDataType::F64, 3.0);
    }

    #[test]
    fn bilinear_uses_only_nonzero_weight_neighbors_and_has_strict_edges() {
        let plan = TerrainPlan::raster(
            TerrainGrid::new(2, 2, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "EPSG:4326").unwrap(),
            options(TerrainDataType::F32, Interpolation::Bilinear),
        )
        .unwrap();
        let values = [10.0f32, 20.0, 30.0, 40.0];
        let validity = [0b0000_0001];
        let terrain_view = unsafe { view(&values, 2, 2, TerrainDataType::F32, Some(&validity)) };

        let exact = plan.grid().coordinate(0.5, 0.5);
        assert_eq!(plan.sample(&terrain_view, exact.0, exact.1), Ok(10.0));
        let between = plan.grid().coordinate(1.0, 0.5);
        assert_eq!(
            plan.sample(&terrain_view, between.0, between.1),
            Err(TerrainFailure::Masked)
        );
        let outside = plan.grid().coordinate(1.500_001, 0.5);
        assert_eq!(
            plan.sample(&terrain_view, outside.0, outside.1),
            Err(TerrainFailure::OutsideCoverage)
        );
    }

    #[test]
    fn separates_mask_nodata_and_nonfinite_failures() {
        let mut terrain_options = options(TerrainDataType::F64, Interpolation::Nearest);
        terrain_options.nodata = Some(f64::NAN);
        let plan = TerrainPlan::raster(grid(2, 1), terrain_options).unwrap();
        let values = [f64::NAN, 2.0];
        let coordinate = plan.grid().coordinate(0.5, 0.5);
        let all_valid = unsafe { view(&values, 2, 1, TerrainDataType::F64, None) };
        assert_eq!(
            plan.sample(&all_valid, coordinate.0, coordinate.1),
            Err(TerrainFailure::Nodata)
        );
        let masked_bits = [0b0000_0010];
        let masked = unsafe { view(&values, 2, 1, TerrainDataType::F64, Some(&masked_bits)) };
        assert_eq!(
            plan.sample(&masked, coordinate.0, coordinate.1),
            Err(TerrainFailure::Masked)
        );

        let no_nodata = TerrainPlan::raster(
            grid(2, 1),
            options(TerrainDataType::F64, Interpolation::Nearest),
        )
        .unwrap();
        assert_eq!(
            no_nodata.sample(&all_valid, coordinate.0, coordinate.1),
            Err(TerrainFailure::NonFiniteSample)
        );
    }

    #[test]
    fn accepts_positive_strided_views_and_rejects_bad_extents() {
        let values = [7i16, 99, 8, 99];
        let terrain_view = unsafe {
            TerrainView::from_raw(
                values.as_ptr().cast(),
                std::mem::size_of_val(&values),
                2,
                1,
                8,
                4,
                TerrainDataType::I16,
                None,
            )
            .unwrap()
        };
        let plan = TerrainPlan::raster(
            TerrainGrid::new(2, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "EPSG:4326").unwrap(),
            options(TerrainDataType::I16, Interpolation::Nearest),
        )
        .unwrap();
        assert_eq!(plan.sample(&terrain_view, 1.5, 0.5), Ok(8.0));

        let too_short = unsafe {
            TerrainView::from_raw(
                values.as_ptr().cast(),
                5,
                2,
                1,
                8,
                4,
                TerrainDataType::I16,
                None,
            )
        };
        assert!(too_short.is_err());
        assert!(TerrainView::required_bytes(
            usize::MAX,
            2,
            usize::MAX,
            usize::MAX,
            TerrainDataType::F64
        )
        .is_err());
    }

    #[test]
    fn construction_qualifies_grid_and_vertical_metadata() {
        assert!(TerrainGrid::new(1, 1, [0.0; 6], "EPSG:4326").is_err());
        let threshold = crate::warp::AFFINE_DETERMINANT_GAMMA_8;
        assert!(TerrainGrid::new(
            1,
            1,
            [0.0, 1.0, 1.0, 0.0, 1.0, 1.0 + threshold],
            "EPSG:4326",
        )
        .is_err());
        assert!(TerrainGrid::new(
            1,
            1,
            [0.0, 1.0, 1.0, 0.0, 1.0, 1.0 + threshold * 8.0],
            "EPSG:4326",
        )
        .is_ok());
        assert!(TerrainGrid::new(1, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0e-15], "EPSG:4326").is_ok());
        assert!(TerrainGrid::new(1, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "EPSG:0").is_err());
        let valid_grid =
            TerrainGrid::new(1, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "EPSG:4326").unwrap();
        let mut terrain_options = options(TerrainDataType::F32, Interpolation::Bilinear);
        terrain_options.vertical_reference = TerrainVerticalReference::Unknown;
        assert!(matches!(
            TerrainPlan::raster(valid_grid.clone(), terrain_options),
            Err(Error::Unsupported(_))
        ));
        terrain_options.vertical_reference = TerrainVerticalReference::Orthometric;
        assert!(TerrainPlan::raster(valid_grid.clone(), terrain_options).is_ok());
        terrain_options.vertical_reference = TerrainVerticalReference::Wgs84Ellipsoid;
        terrain_options.units = TerrainUnit::Foot;
        assert!(matches!(
            TerrainPlan::raster(valid_grid.clone(), terrain_options),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn host_terrain_consumer_accepts_extreme_representable_uniform_scales() {
        for scale in [1.0e-300, 1.0e300] {
            let grid =
                TerrainGrid::new(1, 1, [0.0, scale, 0.0, 0.0, 0.0, -scale], "EPSG:4326").unwrap();
            TerrainPlan::raster(grid, options(TerrainDataType::F64, Interpolation::Nearest))
                .unwrap();
        }
    }

    #[test]
    fn scratch_layout_is_exact_and_checked() {
        let plan = TerrainPlan::raster(
            grid(2, 2),
            options(TerrainDataType::F32, Interpolation::Bilinear),
        )
        .unwrap();
        assert_eq!(
            plan.scratch_layout(3, 2).unwrap(),
            TerrainScratchLayout {
                pixels: 6,
                heights_offset: 0,
                status_offset: 48,
                bytes: 54,
                alignment: 8,
            }
        );
        assert!(plan.scratch_layout(usize::MAX, 2).is_err());
    }

    #[test]
    fn window_view_samples_in_full_grid_coordinates() {
        let plan = TerrainPlan::raster(
            TerrainGrid::new(4, 3, [10.0, 2.0, 0.0, 20.0, 0.0, -2.0], "EPSG:4326").unwrap(),
            options(TerrainDataType::F32, Interpolation::Nearest),
        )
        .unwrap();
        let values = [6.0f32, 7.0, 10.0, 11.0];
        let terrain_view = unsafe {
            TerrainView::from_raw_window(
                values.as_ptr().cast(),
                std::mem::size_of_val(&values),
                2,
                1,
                2,
                2,
                2 * std::mem::size_of::<f32>(),
                std::mem::size_of::<f32>(),
                TerrainDataType::F32,
                None,
            )
            .unwrap()
        };

        let coordinate = plan.grid().coordinate(3.5, 2.5);
        assert_eq!(
            plan.sample(&terrain_view, coordinate.0, coordinate.1),
            Ok(11.0)
        );
        assert_eq!(terrain_view.origin(), (2, 1));

        let outside = unsafe {
            TerrainView::from_raw_window(
                values.as_ptr().cast(),
                std::mem::size_of_val(&values),
                3,
                2,
                2,
                2,
                2 * std::mem::size_of::<f32>(),
                std::mem::size_of::<f32>(),
                TerrainDataType::F32,
                None,
            )
            .unwrap()
        };
        assert!(plan.validate_view(&outside).is_err());
    }
}
