// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Physical mask block and its intersection with a checked storage ROI.
/// Crop coordinates are in the storage image; destination coordinates are ROI-local.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MaskStorageBlock {
    pub(crate) chunk: usize,
    pub(crate) file_offset: u64,
    pub(crate) stored_bytes: usize,
    pub(crate) origin: [usize; 2],
    pub(crate) width: usize,
    pub(crate) rows: usize,
    pub(crate) row_bytes: usize,
    pub(crate) decoded_bytes: usize,
    pub(crate) crop: [usize; 4],
    pub(crate) destination: [usize; 2],
    pub(crate) fill_order: u16,
    #[cfg(feature = "cuda")]
    pub(crate) plane: usize,
    #[cfg(feature = "cuda")]
    pub(crate) pixel_bits: usize,
}

impl MaskStorageBlock {
    pub(crate) fn validate_workspace(
        &self,
        output_bytes: usize,
        codec_owner_bytes: usize,
        budget: usize,
    ) -> Result<usize> {
        let workspace = output_bytes
            .checked_add(self.stored_bytes)
            .and_then(|v| {
                v.checked_add(if self.fill_order == 2 {
                    self.stored_bytes
                } else {
                    0
                })
            })
            .and_then(|v| v.checked_add(self.decoded_bytes))
            .and_then(|v| v.checked_add(1))
            .and_then(|v| v.checked_add(codec_owner_bytes))
            .ok_or_else(|| Error::ResourceLimit("mask workspace overflow".into()))?;
        if workspace > budget {
            return Err(Error::ResourceLimit(
                "mask workspace exceeds resource budget".into(),
            ));
        }
        self.validate_lengths()?;
        Ok(workspace)
    }

    pub(crate) fn validate_lengths(&self) -> Result<()> {
        if self.decoded_bytes > MAX_CHUNK_BYTES || self.stored_bytes > MAX_CHUNK_BYTES {
            return Err(Error::ResourceLimit(
                "mask workspace exceeds resource budget".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct MaskStorageBlocks<'source> {
    image: &'source ImageInfo,
    window: Window,
    width: usize,
    height: usize,
    across: usize,
    first_x: usize,
    end_x: usize,
    end_y: usize,
    next_x: usize,
    next_y: usize,
    plane: usize,
    planes: usize,
    chunks_per_plane: usize,
    pixel_bits: usize,
}

impl RasterSource {
    pub(crate) fn mask_storage_blocks(
        &self,
        index: usize,
        window: Window,
        kind: crate::io::MaskSourceKind,
    ) -> Result<MaskStorageBlocks<'_>> {
        use crate::io::MaskSourceKind;
        let image = self.image(index)?;
        match kind {
            MaskSourceKind::Internal => self.validate_internal_mask(index)?,
            MaskSourceKind::External => {
                if image.sample_type != Some(NativeSampleType::U8)
                    || image.bands == 0
                    || image.bits_per_sample.iter().any(|bits| *bits != 8)
                    || image.sample_format.iter().any(|format| *format != 1)
                    || image.compression != 1
                    || image.predictor != 1
                    || image.orientation != 1
                    || image.fill_order != 1
                    || !matches!(image.planar_configuration, 1 | 2)
                {
                    return Err(Error::Unsupported(
                        "missing capability: external CUDA byte mask storage profile".into(),
                    ));
                }
            }
            _ => {
                return Err(Error::InvalidArgument(
                    "mask block source is not explicit storage".into(),
                ))
            }
        }
        let planes = if image.planar_configuration == 2 {
            image.bands
        } else {
            1
        };
        let pixel_bits = if kind == MaskSourceKind::Internal {
            1
        } else if planes == 1 {
            image
                .bands
                .checked_mul(8)
                .ok_or_else(|| Error::Io("mask pixel geometry overflow".into()))?
        } else {
            8
        };
        let width = image.tile_width.unwrap_or(image.width);
        let height = image
            .tile_height
            .or(image.rows_per_strip)
            .unwrap_or(image.height);
        if width == 0 || height == 0 {
            return Err(Error::Io("mask blocks have zero dimensions".into()));
        }
        let across = image.width.div_ceil(width);
        let down = image.height.div_ceil(height);
        let count = across
            .checked_mul(down)
            .ok_or_else(|| Error::Io("mask chunk geometry overflow".into()))?;
        let total = count
            .checked_mul(planes)
            .ok_or_else(|| Error::Io("mask plane geometry overflow".into()))?;
        if image.chunk_offsets.len() != total || image.chunk_byte_counts.len() != total {
            return Err(Error::Io(
                "mask chunk table disagrees with block geometry".into(),
            ));
        }
        let first_x = window.x() / width;
        Ok(MaskStorageBlocks {
            image,
            window,
            width,
            height,
            across,
            first_x,
            end_x: (window.x() + window.width() - 1) / width,
            end_y: (window.y() + window.height() - 1) / height,
            next_x: first_x,
            next_y: window.y() / height,
            plane: 0,
            planes,
            chunks_per_plane: count,
            pixel_bits,
        })
    }
}

impl Iterator for MaskStorageBlocks<'_> {
    type Item = Result<MaskStorageBlock>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.plane == self.planes {
            return None;
        }
        let plane = self.plane;
        let bx = self.next_x;
        let by = self.next_y;
        if bx == self.end_x {
            self.next_x = self.first_x;
            self.next_y += 1;
            if self.next_y > self.end_y {
                self.next_y = self.window.y() / self.height;
                self.plane += 1;
            }
        } else {
            self.next_x += 1;
        }
        Some((|| {
            let chunk = plane * self.chunks_per_plane + by * self.across + bx;
            let rows = if self.image.is_tiled() {
                self.height
            } else {
                self.height.min(self.image.height - by * self.height)
            };
            let row_bytes = self
                .width
                .checked_mul(self.pixel_bits)
                .ok_or_else(|| Error::Io("mask row geometry overflow".into()))?
                .div_ceil(8);
            let decoded_bytes = row_bytes
                .checked_mul(rows)
                .ok_or_else(|| Error::Io("packed mask geometry overflow".into()))?;
            let stored_bytes = usize::try_from(self.image.chunk_byte_counts[chunk])
                .map_err(|_| Error::ResourceLimit("mask chunk exceeds size_t".into()))?;
            let origin = [bx * self.width, by * self.height];
            let start = [
                origin[0].max(self.window.x()),
                origin[1].max(self.window.y()),
            ];
            let end = [
                (origin[0] + self.width).min(self.window.x() + self.window.width()),
                (origin[1] + rows).min(self.window.y() + self.window.height()),
            ];
            Ok(MaskStorageBlock {
                chunk,
                file_offset: self.image.chunk_offsets[chunk],
                stored_bytes,
                origin,
                width: self.width,
                rows,
                row_bytes,
                decoded_bytes,
                crop: [start[0], start[1], end[0] - start[0], end[1] - start[1]],
                destination: [start[0] - self.window.x(), start[1] - self.window.y()],
                fill_order: self.image.fill_order,
                #[cfg(feature = "cuda")]
                plane,
                #[cfg(feature = "cuda")]
                pixel_bits: self.pixel_bits,
            })
        })())
    }
}

#[cfg(test)]
include!("packed_tests.rs");
