// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl RasterSource {
    /// Canonical safe typed read into a validated mutable host view.
    pub fn read_into(
        &self,
        image_index: usize,
        window: Window,
        destination: &mut RasterViewMut<'_>,
    ) -> Result<()> {
        let plan = self.plan_read_into(image_index, window, destination)?;
        if !plan.is_executable() {
            return Err(Error::Unsupported(
                plan.unsupported_reason()
                    .unwrap_or("native TIFF read is unavailable")
                    .to_owned(),
            ));
        }
        let mut destination = destination.as_raster_mut();
        self.read_host(image_index, window.as_array(), &mut destination)
    }

    pub fn read_host(
        &self,
        image_index: usize,
        window: [usize; 4],
        destination: &mut RasterMut<'_>,
    ) -> Result<()> {
        let image = self.image(image_index)?;
        validate_window(image, window)?;
        let [_, _, width, height] = window;
        let dtype = image.dtype.ok_or_else(|| {
            Error::Unsupported(format!(
                "native host reads do not support TIFF sample layout bits={:?} formats={:?}",
                image.bits_per_sample, image.sample_format
            ))
        })?;
        if (
            destination.width,
            destination.height,
            destination.bands,
            destination.dtype,
        ) != (width, height, image.bands, dtype)
        {
            return Err(Error::InvalidArgument(
                "destination shape, bands, or dtype does not match the TIFF window".into(),
            ));
        }
        if let Some(reason) = host_read_unsupported_reason(image) {
            return Err(Error::Unsupported(reason));
        }
        let mut native_destination = NativeRasterMut {
            data: destination.data,
            extent: native_required_extent(
                destination.width,
                destination.height,
                destination.bands,
                destination.row_stride,
                destination.pixel_stride,
                destination.band_stride,
                dtype.into(),
            )?,
            width: destination.width,
            height: destination.height,
            bands: destination.bands,
            row_stride: destination.row_stride,
            pixel_stride: destination.pixel_stride,
            band_stride: destination.band_stride,
            sample_type: dtype.into(),
            _owner: PhantomData,
        };
        self.read_pixels(image, window, &mut native_destination)
    }

    /// Reads one TIFF window into caller-owned native scalar storage without
    /// widening or full-window staging. Compressed execution uses at most one
    /// compressed chunk plus one decoded chunk of scratch at a time.
    pub fn read_native_host(
        &self,
        image_index: usize,
        window: [usize; 4],
        destination: &mut NativeRasterMut<'_>,
    ) -> Result<()> {
        let image = self.image(image_index)?;
        validate_window(image, window)?;
        let [_, _, width, height] = window;
        let sample_type = image.sample_type.ok_or_else(|| {
            Error::Unsupported(format!(
                "native host reads do not support TIFF sample layout bits={:?} formats={:?}",
                image.bits_per_sample, image.sample_format
            ))
        })?;
        if (
            destination.width,
            destination.height,
            destination.bands,
            destination.sample_type,
        ) != (width, height, image.bands, sample_type)
        {
            return Err(Error::InvalidArgument(
                "destination shape, bands, or sample type does not match the TIFF window".into(),
            ));
        }
        if let Some(reason) = host_read_unsupported_reason(image) {
            return Err(Error::Unsupported(reason));
        }
        self.read_pixels(image, window, destination)
    }

    fn image(&self, image_index: usize) -> Result<&ImageInfo> {
        self.info.images.get(image_index).ok_or_else(|| {
            Error::InvalidArgument(format!("TIFF image index {image_index} is unavailable"))
        })
    }

    fn read_pixels(
        &self,
        image: &ImageInfo,
        [window_x, window_y, window_width, window_height]: [usize; 4],
        destination: &mut NativeRasterMut<'_>,
    ) -> Result<()> {
        let sample_type = image
            .sample_type
            .expect("host read validated the native sample type");
        let block_width = image.tile_width.unwrap_or(image.width);
        let block_height = image.tile_height.unwrap_or_else(|| {
            image
                .rows_per_strip
                .unwrap_or(image.height)
                .min(image.height)
        });
        if block_width == 0 || block_height == 0 {
            return Err(Error::Io("TIFF chunk dimensions are zero".into()));
        }
        let blocks_across = image.width.div_ceil(block_width);
        let blocks_down = image.height.div_ceil(block_height);
        let blocks_per_plane = blocks_across
            .checked_mul(blocks_down)
            .ok_or_else(|| Error::Io("TIFF chunk grid overflows size_t".into()))?;
        let expected_chunks = if image.planar_configuration == 2 {
            blocks_per_plane
                .checked_mul(image.bands)
                .ok_or_else(|| Error::Io("TIFF planar chunk count overflows".into()))?
        } else {
            blocks_per_plane
        };
        if image.chunk_offsets.len() != expected_chunks
            || image.chunk_byte_counts.len() != expected_chunks
        {
            return Err(Error::Io(format!(
                "TIFF declares {} offsets and {} byte counts; expected {expected_chunks}",
                image.chunk_offsets.len(),
                image.chunk_byte_counts.len()
            )));
        }

        if image.compression != 1 {
            return self.read_compressed_chunks(
                image,
                [window_x, window_y, window_width, window_height],
                destination,
                block_width,
                block_height,
                blocks_across,
                blocks_down,
                blocks_per_plane,
            );
        }

        // Validate the complete selected storage layout before the first
        // caller byte is touched. This prevents a later malformed tile or
        // strip from leaving a partially written destination.
        validate_selected_chunk_layout(
            image,
            [window_x, window_y, window_width, window_height],
            block_width,
            block_height,
            blocks_across,
            blocks_down,
            blocks_per_plane,
            sample_type,
        )?;

        let planes = if image.planar_configuration == 2 {
            image.bands
        } else {
            1
        };
        let mut row_staging = Vec::new();
        for plane in 0..planes {
            for block_y in 0..blocks_down {
                let source_y = block_y * block_height;
                let actual_height = block_height.min(image.height - source_y);
                let intersect_y0 = source_y.max(window_y);
                let intersect_y1 = (source_y + actual_height).min(window_y + window_height);
                if intersect_y0 >= intersect_y1 {
                    continue;
                }
                for block_x in 0..blocks_across {
                    let source_x = block_x * block_width;
                    let actual_width = block_width.min(image.width - source_x);
                    let intersect_x0 = source_x.max(window_x);
                    let intersect_x1 = (source_x + actual_width).min(window_x + window_width);
                    if intersect_x0 >= intersect_x1 {
                        continue;
                    }
                    let block_index = block_y * blocks_across + block_x;
                    let chunk_index = plane * blocks_per_plane + block_index;
                    let stored_width = if image.is_tiled() {
                        block_width
                    } else {
                        image.width
                    };
                    let native_endian = is_native_endian(sample_type, self.endian);
                    let element = sample_type.size();
                    if image.planar_configuration == 1
                        && native_endian
                        && destination.band_stride == element
                        && destination.pixel_stride == image.bands * element
                        && intersect_x0 == source_x
                        && intersect_x1 - intersect_x0 == stored_width
                        && self.try_read_direct_rows(
                            image,
                            chunk_index,
                            source_x,
                            source_y,
                            intersect_y0,
                            intersect_y1,
                            window_x,
                            window_y,
                            stored_width,
                            destination,
                        )?
                    {
                        continue;
                    }
                    if !self.should_materialize_chunk(
                        image.chunk_offsets[chunk_index],
                        image.chunk_byte_counts[chunk_index],
                    ) {
                        let stored_samples_per_pixel = if image.planar_configuration == 2 {
                            1
                        } else {
                            image.bands
                        };
                        let row_samples = (intersect_x1 - intersect_x0)
                            .checked_mul(stored_samples_per_pixel)
                            .ok_or_else(|| Error::Io("TIFF row sample count overflows".into()))?;
                        let row_bytes = row_samples
                            .checked_mul(element)
                            .ok_or_else(|| Error::Io("TIFF row byte count overflows".into()))?;
                        row_staging.resize(row_bytes, 0);
                        for source_row in intersect_y0..intersect_y1 {
                            let first_sample = (source_row - source_y)
                                .checked_mul(stored_width)
                                .and_then(|value| value.checked_add(intersect_x0 - source_x))
                                .and_then(|value| value.checked_mul(stored_samples_per_pixel))
                                .ok_or_else(|| {
                                    Error::Io("TIFF source row offset overflows".into())
                                })?;
                            let source_offset =
                                first_sample.checked_mul(element).ok_or_else(|| {
                                    Error::Io("TIFF source byte offset overflows".into())
                                })?;
                            let file_offset = image.chunk_offsets[chunk_index]
                                .checked_add(source_offset as u64)
                                .ok_or_else(|| {
                                    Error::Io("TIFF row file offset overflows".into())
                                })?;
                            self.file
                                .read_exact_at(&mut row_staging, file_offset)
                                .map_err(|error| {
                                    Error::Io(format!(
                                        "read TIFF row at offset {file_offset}: {error}"
                                    ))
                                })?;
                            for source_column in intersect_x0..intersect_x1 {
                                let bands = if image.planar_configuration == 2 {
                                    plane..plane + 1
                                } else {
                                    0..image.bands
                                };
                                for band in bands {
                                    let sample_index = (source_column - intersect_x0)
                                        .checked_mul(stored_samples_per_pixel)
                                        .and_then(|value| {
                                            if image.planar_configuration == 2 {
                                                Some(value)
                                            } else {
                                                value.checked_add(band)
                                            }
                                        })
                                        .ok_or_else(|| {
                                            Error::Io("TIFF row sample index overflows".into())
                                        })?;
                                    copy_native_sample(
                                        &row_staging,
                                        sample_index,
                                        self.endian,
                                        destination,
                                        source_row - window_y,
                                        source_column - window_x,
                                        band,
                                    )?;
                                }
                            }
                        }
                        continue;
                    }
                    let chunk = self.read_chunk(
                        image.chunk_offsets[chunk_index],
                        image.chunk_byte_counts[chunk_index],
                    )?;
                    let chunk = chunk.as_ref();
                    if image.planar_configuration == 1
                        && native_endian
                        && destination.band_stride == element
                        && destination.pixel_stride == image.bands * element
                    {
                        let copy_bytes = (intersect_x1 - intersect_x0)
                            .checked_mul(destination.pixel_stride)
                            .ok_or_else(|| Error::Buffer("TIFF row copy size overflows".into()))?;
                        for source_row in intersect_y0..intersect_y1 {
                            let source_offset = (source_row - source_y)
                                .checked_mul(stored_width)
                                .and_then(|value| value.checked_add(intersect_x0 - source_x))
                                .and_then(|value| value.checked_mul(destination.pixel_stride))
                                .ok_or_else(|| {
                                    Error::Io("TIFF source row offset overflows".into())
                                })?;
                            let source_end = source_offset
                                .checked_add(copy_bytes)
                                .ok_or_else(|| Error::Io("TIFF source row end overflows".into()))?;
                            let destination_offset = (source_row - window_y)
                                .checked_mul(destination.row_stride)
                                .and_then(|value| {
                                    (intersect_x0 - window_x)
                                        .checked_mul(destination.pixel_stride)
                                        .and_then(|column| value.checked_add(column))
                                })
                                .ok_or_else(|| {
                                    Error::Buffer("TIFF destination row offset overflows".into())
                                })?;
                            if source_end > chunk.len() {
                                return Err(Error::Io(
                                    "TIFF chunk is shorter than its declared row layout".into(),
                                ));
                            }
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    chunk.as_ptr().add(source_offset),
                                    destination.data.add(destination_offset),
                                    copy_bytes,
                                );
                            }
                        }
                        continue;
                    }
                    for source_row in intersect_y0..intersect_y1 {
                        for source_column in intersect_x0..intersect_x1 {
                            let bands = if image.planar_configuration == 2 {
                                plane..plane + 1
                            } else {
                                0..image.bands
                            };
                            for band in bands {
                                let pixel_index = (source_row - source_y)
                                    .checked_mul(stored_width)
                                    .and_then(|value| value.checked_add(source_column - source_x))
                                    .ok_or_else(|| {
                                        Error::Io("TIFF source pixel index overflows".into())
                                    })?;
                                let sample_index = if image.planar_configuration == 2 {
                                    pixel_index
                                } else {
                                    pixel_index
                                        .checked_mul(image.bands)
                                        .and_then(|value| value.checked_add(band))
                                        .ok_or_else(|| {
                                            Error::Io("TIFF source sample index overflows".into())
                                        })?
                                };
                                copy_native_sample(
                                    chunk,
                                    sample_index,
                                    self.endian,
                                    destination,
                                    source_row - window_y,
                                    source_column - window_x,
                                    band,
                                )?;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl RasterSource {
    /// Maximum transient row owned by the cache-disabled native reader for this
    /// exact window. Packed complete storage rows in host byte order use direct
    /// positional I/O and need no staging; every other lane stages only one
    /// intersecting storage row at a time.
    pub(crate) fn native_window_temporary_bytes(
        &self,
        image_index: usize,
        window: crate::PixelWindow,
    ) -> Result<usize> {
        let image = self.image(image_index)?;
        validate_window(image, [window.x, window.y, window.width, window.height])?;
        if image.compression != 1 {
            return Err(Error::Unsupported(
                "packed file staging requires uncompressed native TIFF".into(),
            ));
        }
        let sample_type = image.sample_type.ok_or_else(|| {
            Error::Unsupported(format!(
            "native TIFF temporary-byte planning does not support bits={:?}, sample_format={:?}",
            image.bits_per_sample, image.sample_format
        ))
        })?;
        let block_width = image.tile_width.unwrap_or(image.width);
        if block_width == 0 {
            return Err(Error::Io("TIFF block width is zero".into()));
        }
        let block_x0 = window.x / block_width;
        let block_x1 = (window.x + window.width - 1) / block_width;
        if image.planar_configuration == 1 && is_native_endian(sample_type, self.endian) {
            let mut all_rows_direct = true;
            for block_x in block_x0..=block_x1 {
                let source_x = block_x * block_width;
                let actual_width = block_width.min(image.width - source_x);
                let intersect_x0 = source_x.max(window.x);
                let intersect_x1 = (source_x + actual_width).min(window.x + window.width);
                let stored_width = if image.is_tiled() {
                    block_width
                } else {
                    image.width
                };
                all_rows_direct &=
                    intersect_x0 == source_x && intersect_x1 - intersect_x0 == stored_width;
            }
            if all_rows_direct {
                return Ok(0);
            }
        }
        let samples_per_pixel = if image.planar_configuration == 2 {
            1
        } else {
            image.bands
        };
        let mut maximum = 0usize;
        for block_x in block_x0..=block_x1 {
            let source_x = block_x * block_width;
            let actual_width = block_width.min(image.width - source_x);
            let intersect_x0 = source_x.max(window.x);
            let intersect_x1 = (source_x + actual_width).min(window.x + window.width);
            let row_bytes = (intersect_x1 - intersect_x0)
                .checked_mul(samples_per_pixel)
                .and_then(|value| value.checked_mul(sample_type.size()))
                .ok_or_else(|| Error::Io("TIFF row staging bytes overflow size_t".into()))?;
            maximum = maximum.max(row_bytes);
        }
        Ok(maximum)
    }
}
