// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::tiff::NativeSampleType;
use crate::{Error, Result};

/// A validated, non-empty pixel window in `(x, y, width, height)` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Window {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl Window {
    /// Creates a non-empty window and checks that both exclusive ends fit in
    /// `usize`. Bounds against a particular image are checked while planning
    /// or reading.
    pub fn new(x: usize, y: usize, width: usize, height: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "dataset window width and height must be nonzero".into(),
            ));
        }
        x.checked_add(width)
            .ok_or_else(|| Error::InvalidArgument("dataset window x extent overflows".into()))?;
        y.checked_add(height)
            .ok_or_else(|| Error::InvalidArgument("dataset window y extent overflows".into()))?;
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }

    pub const fn x(self) -> usize {
        self.x
    }

    pub const fn y(self) -> usize {
        self.y
    }

    pub const fn width(self) -> usize {
        self.width
    }

    pub const fn height(self) -> usize {
        self.height
    }

    pub const fn as_array(self) -> [usize; 4] {
        [self.x, self.y, self.width, self.height]
    }
}

impl TryFrom<[usize; 4]> for Window {
    type Error = Error;

    fn try_from([x, y, width, height]: [usize; 4]) -> Result<Self> {
        Self::new(x, y, width, height)
    }
}

/// On-disk byte order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteOrder {
    Little,
    Big,
}

impl ByteOrder {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Little => "little",
            Self::Big => "big",
        }
    }

    pub const fn is_native(self) -> bool {
        matches!(self, Self::Little) == cfg!(target_endian = "little")
    }
}

/// TIFF container offset format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerFormat {
    ClassicTiff,
    BigTiff,
}

impl ContainerFormat {
    pub const fn name(self) -> &'static str {
        match self {
            Self::ClassicTiff => "tiff",
            Self::BigTiff => "bigtiff",
        }
    }
}

/// Role of an image directory within the opened dataset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageRole {
    Base,
    Overview,
    Mask,
    Image,
}

impl ImageRole {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Overview => "overview",
            Self::Mask => "mask",
            Self::Image => "image",
        }
    }
}

/// Homogeneous scalar representation declared by an image.
///
/// `Unsupported` is distinct from metadata absence. TIFF supplies defaults
/// for omitted BitsPerSample and SampleFormat tags, so an inspected image
/// always has a semantic sample declaration even when cugeo-raster cannot read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleType {
    U8,
    U16,
    I16,
    I32,
    F32,
    F64,
    Unsupported,
}

impl SampleType {
    pub const fn name(self) -> &'static str {
        match self {
            Self::U8 => "uint8",
            Self::U16 => "uint16",
            Self::I16 => "int16",
            Self::I32 => "int32",
            Self::F32 => "float32",
            Self::F64 => "float64",
            Self::Unsupported => "unsupported",
        }
    }

    pub const fn native(self) -> Option<NativeSampleType> {
        match self {
            Self::U8 => Some(NativeSampleType::U8),
            Self::U16 => Some(NativeSampleType::U16),
            Self::I16 => Some(NativeSampleType::I16),
            Self::I32 => Some(NativeSampleType::I32),
            Self::F32 => Some(NativeSampleType::F32),
            Self::F64 => Some(NativeSampleType::F64),
            Self::Unsupported => None,
        }
    }
}

impl From<Option<NativeSampleType>> for SampleType {
    fn from(value: Option<NativeSampleType>) -> Self {
        match value {
            Some(NativeSampleType::U8) => Self::U8,
            Some(NativeSampleType::U16) => Self::U16,
            Some(NativeSampleType::I16) => Self::I16,
            Some(NativeSampleType::I32) => Self::I32,
            Some(NativeSampleType::F32) => Self::F32,
            Some(NativeSampleType::F64) => Self::F64,
            None => Self::Unsupported,
        }
    }
}

/// TIFF SampleFormat value for one band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    UnsignedInteger,
    SignedInteger,
    IeeeFloatingPoint,
    Undefined,
    Other(u16),
}

impl SampleFormat {
    pub const fn from_tiff(value: u16) -> Self {
        match value {
            1 => Self::UnsignedInteger,
            2 => Self::SignedInteger,
            3 => Self::IeeeFloatingPoint,
            4 => Self::Undefined,
            value => Self::Other(value),
        }
    }

    pub const fn tiff_value(self) -> u16 {
        match self {
            Self::UnsignedInteger => 1,
            Self::SignedInteger => 2,
            Self::IeeeFloatingPoint => 3,
            Self::Undefined => 4,
            Self::Other(value) => value,
        }
    }
}

/// TIFF planar configuration. Unknown numeric values remain inspectable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanarConfiguration {
    Contiguous,
    Separate,
    Other(u16),
}

impl PlanarConfiguration {
    pub const fn from_tiff(value: u16) -> Self {
        match value {
            1 => Self::Contiguous,
            2 => Self::Separate,
            value => Self::Other(value),
        }
    }

    pub const fn tiff_value(self) -> u16 {
        match self {
            Self::Contiguous => 1,
            Self::Separate => 2,
            Self::Other(value) => value,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Contiguous => "contiguous",
            Self::Separate => "separate",
            Self::Other(_) => "unknown",
        }
    }
}

/// TIFF compression method. Unknown numeric values remain inspectable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    None,
    Lzw,
    Jpeg,
    Deflate,
    Jpeg2000,
    Zstd,
    Other(u16),
}

impl Compression {
    pub const fn from_tiff(value: u16) -> Self {
        match value {
            1 => Self::None,
            5 => Self::Lzw,
            7 => Self::Jpeg,
            8 | 32946 => Self::Deflate,
            34712 => Self::Jpeg2000,
            50000 | 50001 => Self::Zstd,
            value => Self::Other(value),
        }
    }

    pub const fn tiff_value(self) -> u16 {
        match self {
            Self::None => 1,
            Self::Lzw => 5,
            Self::Jpeg => 7,
            Self::Deflate => 8,
            Self::Jpeg2000 => 34712,
            Self::Zstd => 50000,
            Self::Other(value) => value,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lzw => "lzw",
            Self::Jpeg => "jpeg",
            Self::Deflate => "deflate",
            Self::Jpeg2000 => "jpeg2000",
            Self::Zstd => "zstd",
            Self::Other(_) => "unknown",
        }
    }
}

/// Physical TIFF image storage organization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockLayout {
    Strips,
    Tiles,
}

impl BlockLayout {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Strips => "strips",
            Self::Tiles => "tiles",
        }
    }
}

/// TIFF PhotometricInterpretation value without any implicit color conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhotometricInterpretation {
    WhiteIsZero,
    BlackIsZero,
    Rgb,
    Palette,
    TransparencyMask,
    Cmyk,
    YCbCr,
    CieLab,
    IccLab,
    ItuLab,
    ColorFilterArray,
    LogL,
    LogLuv,
    Other(u16),
}

/// Per-band color meaning inferred only from explicit TIFF photometric and
/// ExtraSamples metadata. This never changes band order or pixel values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorInterpretation {
    Unknown,
    Gray,
    Red,
    Green,
    Blue,
    Alpha,
    Palette,
    Undefined,
}

/// Presence and parser support for one optional metadata value.
///
/// `Unsupported` means that metadata was present but used a representation
/// that this parser cannot associate safely with the band. It is deliberately
/// distinct from a missing value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MetadataValue<T> {
    Absent,
    Present(T),
    Unsupported,
}

impl<T: Copy> MetadataValue<T> {
    pub const fn value(self) -> Option<T> {
        match self {
            Self::Present(value) => Some(value),
            Self::Absent | Self::Unsupported => None,
        }
    }

    pub const fn is_present(self) -> bool {
        matches!(self, Self::Present(_))
    }
}

/// Typed metadata for one source-order band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandInfo {
    pub(super) index: usize,
    pub(super) bits_per_sample: u16,
    pub(super) sample_format: SampleFormat,
    pub(super) color_interpretation: ColorInterpretation,
    pub(super) extra_sample: Option<u16>,
    pub(super) nodata: Option<f64>,
    pub(super) scale: MetadataValue<f64>,
    pub(super) offset: MetadataValue<f64>,
}

impl BandInfo {
    /// Zero-based native band index. No GIS band reordering is applied.
    pub const fn index(self) -> usize {
        self.index
    }

    pub const fn bits_per_sample(self) -> u16 {
        self.bits_per_sample
    }

    pub const fn sample_format(self) -> SampleFormat {
        self.sample_format
    }

    pub const fn color_interpretation(self) -> ColorInterpretation {
        self.color_interpretation
    }

    /// Raw TIFF ExtraSamples value for this band, when it is an extra sample.
    pub const fn extra_sample(self) -> Option<u16> {
        self.extra_sample
    }

    /// The GDAL_NODATA declaration on this image's IFD applies to its bands;
    /// it is never inherited from another image. A present NaN remains
    /// distinguishable from absence.
    pub const fn nodata(self) -> Option<f64> {
        self.nodata
    }

    /// Explicit per-band scale, when present in the supported GDAL metadata
    /// representation. This compatibility accessor returns `None` for both
    /// absent and unsupported representations; use [`Self::scale_metadata`]
    /// to distinguish them.
    pub const fn scale(self) -> Option<f64> {
        self.scale.value()
    }

    pub const fn scale_metadata(self) -> MetadataValue<f64> {
        self.scale
    }

    /// Explicit per-band offset. This compatibility accessor returns `None`
    /// for both absent and unsupported representations; use
    /// [`Self::offset_metadata`] to distinguish them.
    pub const fn offset(self) -> Option<f64> {
        self.offset.value()
    }

    pub const fn offset_metadata(self) -> MetadataValue<f64> {
        self.offset
    }
}

impl PhotometricInterpretation {
    pub const fn from_tiff(value: u16) -> Self {
        match value {
            0 => Self::WhiteIsZero,
            1 => Self::BlackIsZero,
            2 => Self::Rgb,
            3 => Self::Palette,
            4 => Self::TransparencyMask,
            5 => Self::Cmyk,
            6 => Self::YCbCr,
            8 => Self::CieLab,
            9 => Self::IccLab,
            10 => Self::ItuLab,
            32803 => Self::ColorFilterArray,
            32844 => Self::LogL,
            32845 => Self::LogLuv,
            value => Self::Other(value),
        }
    }

    pub const fn tiff_value(self) -> u16 {
        match self {
            Self::WhiteIsZero => 0,
            Self::BlackIsZero => 1,
            Self::Rgb => 2,
            Self::Palette => 3,
            Self::TransparencyMask => 4,
            Self::Cmyk => 5,
            Self::YCbCr => 6,
            Self::CieLab => 8,
            Self::IccLab => 9,
            Self::ItuLab => 10,
            Self::ColorFilterArray => 32803,
            Self::LogL => 32844,
            Self::LogLuv => 32845,
            Self::Other(value) => value,
        }
    }
}

/// GeoTIFF raster interpretation. Missing and unsupported keys are distinct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelInterpretation {
    Absent,
    Area,
    Point,
    Unsupported(u16),
}

impl PixelInterpretation {
    pub const fn name(self) -> Option<&'static str> {
        match self {
            Self::Absent | Self::Unsupported(_) => None,
            Self::Area => Some("Area"),
            Self::Point => Some("Point"),
        }
    }

    pub const fn raw_value(self) -> Option<u16> {
        match self {
            Self::Absent => None,
            Self::Area => Some(1),
            Self::Point => Some(2),
            Self::Unsupported(value) => Some(value),
        }
    }
}
