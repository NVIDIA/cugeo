// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::tiff::writer_session::{writer_copy, writer_vec, WriterVec};
use crate::tiff::SourceInfo;
use crate::{MemoryAdmissionLease, Result};
use std::path::{Path, PathBuf};

use super::georef::{
    Crs, CrsKind, Georeference, GEO_KEY_GEOGRAPHIC_TYPE, GEO_KEY_PROJECTED_CS_TYPE,
    GEO_KEY_RASTER_TYPE, USER_DEFINED_GEO_KEY,
};
use super::image::{ImageInfo, SupportStatus};
use super::values::{
    BlockLayout, ByteOrder, Compression, ContainerFormat, ImageRole, PhotometricInterpretation,
    PixelInterpretation, PlanarConfiguration, SampleFormat,
};

/// Owned typed metadata for an opened dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetInfo {
    path: PathBuf,
    file_size: u64,
    container: ContainerFormat,
    byte_order: ByteOrder,
    images: Vec<ImageInfo>,
    mask_image_indices: Vec<usize>,
    georeference: Georeference,
    geo_key_directory: Vec<u16>,
    geo_double_params: Vec<f64>,
    geo_ascii_params: String,
}

pub(crate) struct ParsedDatasetInfo {
    pub(crate) info: DatasetInfo,
    pub(crate) leases: WriterVec<MemoryAdmissionLease>,
}
impl std::ops::Deref for ParsedDatasetInfo {
    type Target = DatasetInfo;
    fn deref(&self) -> &DatasetInfo {
        &self.info
    }
}

fn copy_values<T: Clone>(
    source: &[T],
    leases: &mut WriterVec<MemoryAdmissionLease>,
) -> Result<Vec<T>> {
    writer_copy(source)?.into_retained(leases)
}

fn copy_text(source: &str, leases: &mut WriterVec<MemoryAdmissionLease>) -> Result<String> {
    String::from_utf8(copy_values(source.as_bytes(), leases)?)
        .map_err(|_| crate::Error::Internal("copied UTF-8 metadata became invalid".into()))
}

impl DatasetInfo {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub const fn file_size(&self) -> u64 {
        self.file_size
    }

    pub const fn container(&self) -> ContainerFormat {
        self.container
    }

    pub const fn byte_order(&self) -> ByteOrder {
        self.byte_order
    }

    pub fn images(&self) -> &[ImageInfo] {
        &self.images
    }

    pub fn image(&self, index: usize) -> Option<&ImageInfo> {
        self.images.get(index)
    }

    /// Overviews of image 0, the dataset GDAL opens by default; see
    /// [`ImageInfo::overview_image_indices`].
    pub fn overview_image_indices(&self) -> &[usize] {
        self.images
            .first()
            .map_or(&[], |image| image.overview_image_indices())
    }

    pub fn mask_image_indices(&self) -> &[usize] {
        &self.mask_image_indices
    }

    pub fn georeference(&self) -> &Georeference {
        &self.georeference
    }

    pub fn geo_key_directory(&self) -> &[u16] {
        &self.geo_key_directory
    }

    pub fn geo_double_params(&self) -> &[f64] {
        &self.geo_double_params
    }

    pub fn geo_ascii_params(&self) -> &str {
        &self.geo_ascii_params
    }

    pub(crate) fn from_source(
        path: &Path,
        file_size: u64,
        source: &SourceInfo,
    ) -> Result<ParsedDatasetInfo> {
        let mut leases = writer_vec(0)?;
        let mut images = writer_vec(source.images.len())?;
        for ((index, image), overview_image_indices) in source
            .images
            .iter()
            .enumerate()
            .zip(associate_overviews(&source.images)?)
        {
            let role = if image.is_mask() {
                ImageRole::Mask
            } else if image.is_reduced_resolution() {
                ImageRole::Overview
            } else if index == 0 {
                ImageRole::Base
            } else {
                ImageRole::Image
            };
            let unsupported_reason = crate::tiff::host_read_unsupported_reason(image);
            let mut formats = writer_vec(image.sample_format.len())?;
            for value in &image.sample_format {
                formats.push(SampleFormat::from_tiff(*value))?;
            }
            images.push(ImageInfo {
                index,
                role,
                ifd_offset: image.ifd_offset,
                width: image.width,
                height: image.height,
                bands: image.bands,
                sample_type: image.sample_type.into(),
                legacy_dtype: image.dtype,
                bits_per_sample: copy_values(&image.bits_per_sample, &mut leases)?,
                sample_formats: formats.into_retained(&mut leases)?,
                raw_sample_formats: copy_values(&image.sample_format, &mut leases)?,
                compression: Compression::from_tiff(image.compression),
                raw_compression: image.compression,
                photometric: PhotometricInterpretation::from_tiff(image.photometric),
                raw_photometric: image.photometric,
                planar_configuration: PlanarConfiguration::from_tiff(image.planar_configuration),
                raw_planar_configuration: image.planar_configuration,
                orientation: image.orientation,
                predictor: image.predictor,
                new_subfile_type: image.new_subfile_type,
                block_layout: if image.is_tiled() {
                    BlockLayout::Tiles
                } else {
                    BlockLayout::Strips
                },
                tile_width: image.tile_width,
                tile_height: image.tile_height,
                rows_per_strip: image.rows_per_strip,
                chunk_offsets: copy_values(&image.chunk_offsets, &mut leases)?,
                chunk_byte_counts: copy_values(&image.chunk_byte_counts, &mut leases)?,
                extra_samples: copy_values(&image.extra_samples, &mut leases)?,
                sub_ifd_offsets: copy_values(&image.sub_ifd_offsets, &mut leases)?,
                overview_image_indices: overview_image_indices.into_retained(&mut leases)?,
                host_read_status: if unsupported_reason.is_some() {
                    SupportStatus::Unsupported
                } else {
                    SupportStatus::Supported
                },
                host_read_unsupported_reason: unsupported_reason,
                band_nodata: image.nodata,
                band_scales: copy_values(&image.band_scales, &mut leases)?,
                band_offsets: copy_values(&image.band_offsets, &mut leases)?,
                metadata: super::catalog::GuardedCatalog::copy(&image.metadata)?
                    .finish(&mut leases)?,
            })?;
        }
        let mut mask_image_indices = writer_vec(0)?;
        for image in &images {
            if image.role == ImageRole::Mask {
                mask_image_indices.push(image.index)?;
            }
        }
        let pixel_interpretation =
            match geo_key_value(&source.geo_key_directory, GEO_KEY_RASTER_TYPE) {
                None => PixelInterpretation::Absent,
                Some(1) => PixelInterpretation::Area,
                Some(2) => PixelInterpretation::Point,
                Some(value) => PixelInterpretation::Unsupported(value),
            };
        let crs = typed_crs(
            &source.geo_key_directory,
            &source.geo_ascii_params,
            &mut leases,
        )?;
        let (owned_path, path_lease) = crate::tiff::writer_session::writer_path(path)?;
        if let Some(lease) = path_lease {
            leases.push(lease)?;
        }
        let info = DatasetInfo {
            path: owned_path,
            file_size,
            container: if source.bigtiff {
                ContainerFormat::BigTiff
            } else {
                ContainerFormat::ClassicTiff
            },
            byte_order: if source.byte_order == "little" {
                ByteOrder::Little
            } else {
                ByteOrder::Big
            },
            images: images.into_retained(&mut leases)?,
            mask_image_indices: mask_image_indices.into_retained(&mut leases)?,
            georeference: Georeference {
                transform: source.transform,
                crs,
                pixel_interpretation,
                nodata: source.nodata,
                rpc: source.rpc.clone(),
            },
            geo_key_directory: copy_values(&source.geo_key_directory, &mut leases)?,
            geo_double_params: copy_values(&source.geo_double_params, &mut leases)?,
            geo_ascii_params: copy_text(&source.geo_ascii_params, &mut leases)?,
        };
        Ok(ParsedDatasetInfo { info, leases })
    }
}

/// Overview list of every image, indexed like `images`, by GDAL 3.8.4's GTiff
/// rule: opening the file opens image 0, whose overviews are its SubIFD
/// children and then the first-IFD chain images that carry no SubIFDs tag;
/// opening any other image alone (`GTIFF_DIR`) reads only its SubIFD
/// children. Each candidate is reduced-resolution, not a mask, and has the
/// owner's band count.
fn associate_overviews(images: &[crate::tiff::ImageInfo]) -> Result<WriterVec<WriterVec<usize>>> {
    let mut index_by_offset = writer_vec(images.len())?;
    for (index, image) in images.iter().enumerate() {
        index_by_offset.push((image.ifd_offset, index))?;
    }
    index_by_offset.sort_unstable_by_key(|entry| entry.0);
    let lookup = |offset: &u64| {
        index_by_offset
            .binary_search_by_key(offset, |entry| entry.0)
            .ok()
            .map(|i| index_by_offset[i].1)
    };
    let is_overview_of = |candidate: &crate::tiff::ImageInfo, owner: &crate::tiff::ImageInfo| {
        candidate.is_reduced_resolution() && !candidate.is_mask() && candidate.bands == owner.bands
    };
    let mut overviews = writer_vec(images.len())?;
    for owner in images {
        let mut children = writer_vec(0)?;
        for offset in &owner.sub_ifd_offsets {
            if let Some(child) = lookup(offset) {
                if is_overview_of(&images[child], owner) {
                    children.push(child)?;
                }
            }
        }
        overviews.push(children)?;
    }
    if let Some(first) = images.first() {
        // The parser rejects revisited offsets, so the chain is acyclic.
        let mut next = first.next_ifd_offset;
        while let Some(index) = lookup(&next) {
            let image = &images[index];
            if image.sub_ifd_offsets.is_empty() && is_overview_of(image, first) {
                overviews[0].push(index)?;
            }
            next = image.next_ifd_offset;
        }
    }
    Ok(overviews)
}

fn typed_crs(
    directory: &[u16],
    text: &str,
    leases: &mut WriterVec<MemoryAdmissionLease>,
) -> Result<Option<Crs>> {
    let text = if text.is_empty() {
        None
    } else {
        Some(copy_text(text, leases)?)
    };
    if directory.get(4..).is_some_and(|entries| {
        entries
            .chunks_exact(4)
            .take(usize::from(directory[3]))
            .any(|entry| (4096..=4099).contains(&entry[0]))
    }) {
        return Ok(Some(Crs {
            kind: CrsKind::Unsupported,
            epsg: None,
            text,
            definition: None,
        }));
    }
    if let Some(code) = geo_key_value(directory, GEO_KEY_PROJECTED_CS_TYPE) {
        let (kind, epsg) = if code == USER_DEFINED_GEO_KEY {
            (CrsKind::UserDefined, None)
        } else if code == 0 {
            (CrsKind::Unsupported, Some(0))
        } else {
            (CrsKind::ProjectedEpsg, Some(u32::from(code)))
        };
        return Ok(Some(Crs {
            kind,
            epsg,
            text,
            definition: None,
        }));
    }
    if let Some(code) = geo_key_value(directory, GEO_KEY_GEOGRAPHIC_TYPE) {
        let (kind, epsg) = if code == USER_DEFINED_GEO_KEY {
            (CrsKind::UserDefined, None)
        } else if code == 0 {
            (CrsKind::Unsupported, Some(0))
        } else {
            (CrsKind::GeographicEpsg, Some(u32::from(code)))
        };
        return Ok(Some(Crs {
            kind,
            epsg,
            text,
            definition: None,
        }));
    }
    if directory.is_empty() && text.is_none() {
        Ok(None)
    } else {
        Ok(Some(Crs {
            kind: CrsKind::Unsupported,
            epsg: None,
            text,
            definition: None,
        }))
    }
}

fn geo_key_value(directory: &[u16], key: u16) -> Option<u16> {
    if directory.len() < 4 {
        return None;
    }
    let declared = usize::from(directory[3]);
    directory[4..]
        .chunks_exact(4)
        .take(declared)
        .find(|entry| entry[0] == key && entry[1] == 0 && entry[2] == 1)
        .map(|entry| entry[3])
}
