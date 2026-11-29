// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::tiff::NativeSampleType;
use crate::DataType;

use super::values::{
    BandInfo, BlockLayout, ColorInterpretation, Compression, ImageRole, MetadataValue,
    PhotometricInterpretation, PlanarConfiguration, SampleFormat, SampleType,
};

/// Whether the current native host reader can execute an image read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupportStatus {
    Supported,
    Unsupported,
}

/// Owned typed metadata for one image directory.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageInfo {
    pub(super) index: usize,
    pub(super) role: ImageRole,
    pub(super) ifd_offset: u64,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) bands: usize,
    pub(super) sample_type: SampleType,
    pub(super) legacy_dtype: Option<DataType>,
    pub(super) bits_per_sample: Vec<u16>,
    pub(super) sample_formats: Vec<SampleFormat>,
    pub(super) raw_sample_formats: Vec<u16>,
    pub(super) compression: Compression,
    pub(super) raw_compression: u16,
    pub(super) photometric: PhotometricInterpretation,
    pub(super) raw_photometric: u16,
    pub(super) planar_configuration: PlanarConfiguration,
    pub(super) raw_planar_configuration: u16,
    pub(super) orientation: u16,
    pub(super) predictor: u16,
    pub(super) new_subfile_type: u32,
    pub(super) block_layout: BlockLayout,
    pub(super) tile_width: Option<usize>,
    pub(super) tile_height: Option<usize>,
    pub(super) rows_per_strip: Option<usize>,
    pub(super) chunk_offsets: Vec<u64>,
    pub(super) chunk_byte_counts: Vec<u64>,
    pub(super) extra_samples: Vec<u16>,
    pub(super) sub_ifd_offsets: Vec<u64>,
    pub(super) overview_image_indices: Vec<usize>,
    pub(super) host_read_status: SupportStatus,
    pub(super) host_read_unsupported_reason: Option<String>,
    pub(super) band_nodata: Option<f64>,
    pub(super) band_scales: Vec<MetadataValue<f64>>,
    pub(super) band_offsets: Vec<MetadataValue<f64>>,
    pub(super) metadata: super::MetadataCatalog,
}

impl ImageInfo {
    pub fn metadata(&self) -> &super::MetadataCatalog {
        &self.metadata
    }

    pub const fn index(&self) -> usize {
        self.index
    }

    pub const fn role(&self) -> ImageRole {
        self.role
    }

    pub const fn ifd_offset(&self) -> u64 {
        self.ifd_offset
    }

    pub const fn width(&self) -> usize {
        self.width
    }

    pub const fn height(&self) -> usize {
        self.height
    }

    pub const fn bands(&self) -> usize {
        self.bands
    }

    pub const fn sample_type(&self) -> SampleType {
        self.sample_type
    }

    pub const fn native_sample_type(&self) -> Option<NativeSampleType> {
        self.sample_type.native()
    }

    /// Compatibility dtype for the original UInt8/UInt16/Float32 imagery ABI.
    pub const fn legacy_dtype(&self) -> Option<DataType> {
        self.legacy_dtype
    }

    pub fn bits_per_sample(&self) -> &[u16] {
        &self.bits_per_sample
    }

    pub fn sample_formats(&self) -> &[SampleFormat] {
        &self.sample_formats
    }

    pub fn raw_sample_formats(&self) -> &[u16] {
        &self.raw_sample_formats
    }

    pub fn band_info(&self, index: usize) -> Option<BandInfo> {
        if index >= self.bands {
            return None;
        }
        let color_components = match self.photometric {
            PhotometricInterpretation::Rgb
            | PhotometricInterpretation::YCbCr
            | PhotometricInterpretation::CieLab
            | PhotometricInterpretation::IccLab
            | PhotometricInterpretation::ItuLab => 3,
            PhotometricInterpretation::Cmyk => 4,
            PhotometricInterpretation::WhiteIsZero
            | PhotometricInterpretation::BlackIsZero
            | PhotometricInterpretation::Palette
            | PhotometricInterpretation::TransparencyMask => 1,
            PhotometricInterpretation::ColorFilterArray
            | PhotometricInterpretation::LogL
            | PhotometricInterpretation::LogLuv
            | PhotometricInterpretation::Other(_) => {
                self.bands.saturating_sub(self.extra_samples.len())
            }
        }
        .min(self.bands);
        let extra_sample = index
            .checked_sub(color_components)
            .and_then(|extra| self.extra_samples.get(extra))
            .copied();
        let color_interpretation = if let Some(value) = extra_sample {
            match value {
                1 | 2 => ColorInterpretation::Alpha,
                _ => ColorInterpretation::Undefined,
            }
        } else {
            match (self.photometric, index) {
                (
                    PhotometricInterpretation::WhiteIsZero | PhotometricInterpretation::BlackIsZero,
                    0,
                ) => ColorInterpretation::Gray,
                (PhotometricInterpretation::Rgb, 0) => ColorInterpretation::Red,
                (PhotometricInterpretation::Rgb, 1) => ColorInterpretation::Green,
                (PhotometricInterpretation::Rgb, 2) => ColorInterpretation::Blue,
                (PhotometricInterpretation::Palette, 0) => ColorInterpretation::Palette,
                _ => ColorInterpretation::Unknown,
            }
        };
        Some(BandInfo {
            index,
            bits_per_sample: self.bits_per_sample[index],
            sample_format: self.sample_formats[index],
            color_interpretation,
            extra_sample,
            nodata: self.band_nodata,
            scale: self.band_scales[index],
            offset: self.band_offsets[index],
        })
    }

    pub fn band_infos(&self) -> impl ExactSizeIterator<Item = BandInfo> + '_ {
        (0..self.bands).map(|index| {
            self.band_info(index)
                .expect("band iterator only selects available bands")
        })
    }

    pub const fn compression(&self) -> Compression {
        self.compression
    }

    pub const fn raw_compression(&self) -> u16 {
        self.raw_compression
    }

    pub const fn photometric(&self) -> PhotometricInterpretation {
        self.photometric
    }

    pub const fn raw_photometric(&self) -> u16 {
        self.raw_photometric
    }

    pub const fn planar_configuration(&self) -> PlanarConfiguration {
        self.planar_configuration
    }

    pub const fn raw_planar_configuration(&self) -> u16 {
        self.raw_planar_configuration
    }

    pub const fn orientation(&self) -> u16 {
        self.orientation
    }

    pub const fn predictor(&self) -> u16 {
        self.predictor
    }

    pub const fn new_subfile_type(&self) -> u32 {
        self.new_subfile_type
    }

    pub const fn block_layout(&self) -> BlockLayout {
        self.block_layout
    }

    pub const fn is_tiled(&self) -> bool {
        matches!(self.block_layout, BlockLayout::Tiles)
    }

    pub const fn tile_width(&self) -> Option<usize> {
        self.tile_width
    }

    pub const fn tile_height(&self) -> Option<usize> {
        self.tile_height
    }

    pub const fn rows_per_strip(&self) -> Option<usize> {
        self.rows_per_strip
    }

    pub fn chunk_offsets(&self) -> &[u64] {
        &self.chunk_offsets
    }

    pub fn chunk_byte_counts(&self) -> &[u64] {
        &self.chunk_byte_counts
    }

    pub fn chunks(&self) -> impl ExactSizeIterator<Item = (u64, u64)> + '_ {
        self.chunk_offsets
            .iter()
            .copied()
            .zip(self.chunk_byte_counts.iter().copied())
    }

    pub fn extra_samples(&self) -> &[u16] {
        &self.extra_samples
    }

    pub fn sub_ifd_offsets(&self) -> &[u64] {
        &self.sub_ifd_offsets
    }

    /// Dataset image indices of this image's overviews, in GDAL's overview
    /// order. Image 0 has its reduced-resolution SubIFD children, then the
    /// reduced-resolution images of the first-IFD chain that carry no SubIFDs
    /// tag; any other image has only its reduced-resolution SubIFD children.
    /// An overview is a reduced-resolution image that is not a mask and has
    /// this image's band count. The same list backs
    /// `cugeo_raster_dataset_get_overview_indices_v1`.
    pub fn overview_image_indices(&self) -> &[usize] {
        &self.overview_image_indices
    }

    pub const fn host_read_status(&self) -> SupportStatus {
        self.host_read_status
    }

    pub fn host_read_unsupported_reason(&self) -> Option<&str> {
        self.host_read_unsupported_reason.as_deref()
    }

    /// Preserves the diagnostic scalar spelling for unsupported homogeneous
    /// and mixed TIFF sample declarations.
    pub fn sample_type_name(&self) -> String {
        if self.sample_type != SampleType::Unsupported {
            return self.sample_type.name().into();
        }
        if self.bits_per_sample.is_empty() || self.raw_sample_formats.is_empty() {
            return "unsupported".into();
        }
        if self
            .bits_per_sample
            .iter()
            .all(|value| *value == self.bits_per_sample[0])
            && self
                .raw_sample_formats
                .iter()
                .all(|value| *value == self.raw_sample_formats[0])
        {
            let prefix = match self.raw_sample_formats[0] {
                1 => "uint",
                2 => "int",
                3 => "float",
                _ => "sample",
            };
            format!("{prefix}{}", self.bits_per_sample[0])
        } else {
            "mixed".into()
        }
    }
}
