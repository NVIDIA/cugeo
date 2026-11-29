// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl RasterSource {
    #[allow(clippy::too_many_arguments)]
    fn read_compressed_chunks(
        &self,
        image: &ImageInfo,
        [window_x, window_y, window_width, window_height]: [usize; 4],
        destination: &mut NativeRasterMut<'_>,
        block_width: usize,
        block_height: usize,
        blocks_across: usize,
        blocks_down: usize,
        blocks_per_plane: usize,
    ) -> Result<()> {
        let sample_type = image
            .sample_type
            .expect("host read validated the native sample type");
        let planes = if image.planar_configuration == 2 {
            image.bands
        } else {
            1
        };

        // Establish every selected decoded extent before touching caller
        // memory. Stream integrity is necessarily an execute-time property;
        // a later corrupt chunk may follow earlier successful writes, but an
        // error is always returned and completion is never reported.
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
                    if source_x.max(window_x)
                        >= (source_x + actual_width).min(window_x + window_width)
                    {
                        continue;
                    }
                    let stored_width = if image.is_tiled() {
                        block_width
                    } else {
                        image.width
                    };
                    let stored_height = if image.is_tiled() {
                        block_height
                    } else {
                        actual_height
                    };
                    let decoded = decoded_chunk_bytes(image, stored_width, stored_height)?;
                    if decoded > MAX_CHUNK_BYTES
                        || portable_codec_payload_bytes(image, decoded, stored_width).is_err()
                    {
                        return Err(Error::Unsupported(format!(
                            "TIFF decoded chunk is {decoded} bytes; limit is {MAX_CHUNK_BYTES}"
                        )));
                    }
                    let chunk_index = plane * blocks_per_plane + block_y * blocks_across + block_x;
                    if image.chunk_byte_counts[chunk_index] == 0 {
                        return Err(Error::Io(format!(
                            "TIFF compressed chunk {chunk_index} has zero stored bytes"
                        )));
                    }
                }
            }
        }

        let mut codecs = PortableTiffCodecs::new(PortableCodecRequirements::for_compression(
            image.compression,
        ));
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
                    let stored_width = if image.is_tiled() {
                        block_width
                    } else {
                        image.width
                    };
                    let stored_height = if image.is_tiled() {
                        block_height
                    } else {
                        actual_height
                    };
                    let chunk_index = plane * blocks_per_plane + block_y * blocks_across + block_x;
                    let compressed = self.read_chunk(
                        image.chunk_offsets[chunk_index],
                        image.chunk_byte_counts[chunk_index],
                    )?;
                    let decoded_len = decoded_chunk_bytes(image, stored_width, stored_height)?;
                    let decoded = codecs.decode_chunk(
                        image,
                        chunk_index,
                        compressed.as_ref(),
                        decoded_len,
                        stored_width,
                        stored_height,
                        self.endian,
                    )?;
                    let native_endian = is_native_endian(sample_type, self.endian);
                    let element = sample_type.size();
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
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    decoded.as_ptr().add(source_offset),
                                    destination.data.add(destination_offset),
                                    source_end - source_offset,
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
                                    &decoded,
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

    fn should_materialize_chunk(&self, offset: u64, byte_count: u64) -> bool {
        let cache = self
            .chunk_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.entries.contains_key(&(offset, byte_count))
            || usize::try_from(byte_count)
                .is_ok_and(|length| length <= cache.capacity_bytes && length != 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_read_direct_rows(
        &self,
        image: &ImageInfo,
        chunk_index: usize,
        source_x: usize,
        source_y: usize,
        row_y0: usize,
        row_y1: usize,
        window_x: usize,
        window_y: usize,
        stored_width: usize,
        destination: &mut NativeRasterMut<'_>,
    ) -> Result<bool> {
        let packed_row_bytes = destination
            .width
            .checked_mul(destination.pixel_stride)
            .ok_or_else(|| Error::Buffer("TIFF packed destination row overflows".into()))?;
        if destination.row_stride < packed_row_bytes {
            return Ok(false);
        }
        let source_row_bytes = stored_width
            .checked_mul(destination.pixel_stride)
            .ok_or_else(|| Error::Io("TIFF storage row size overflows".into()))?;
        let row_count = row_y1 - row_y0;
        let chunk_start = (row_y0 - source_y)
            .checked_mul(source_row_bytes)
            .ok_or_else(|| Error::Io("TIFF direct-read offset overflows".into()))?;
        let byte_count = row_count
            .checked_mul(source_row_bytes)
            .ok_or_else(|| Error::Io("TIFF direct-read length overflows".into()))?;
        let chunk_end = chunk_start
            .checked_add(byte_count)
            .ok_or_else(|| Error::Io("TIFF direct-read range overflows".into()))?;
        let declared = usize::try_from(image.chunk_byte_counts[chunk_index])
            .map_err(|_| Error::Io("TIFF chunk byte count exceeds size_t".into()))?;
        if chunk_end > declared {
            return Err(Error::Io(
                "TIFF chunk is shorter than its declared row layout".into(),
            ));
        }
        let file_offset = image.chunk_offsets[chunk_index]
            .checked_add(chunk_start as u64)
            .ok_or_else(|| Error::Io("TIFF direct file offset overflows".into()))?;
        let destination_x = source_x - window_x;
        let destination_y = row_y0 - window_y;
        let destination_offset = destination_y
            .checked_mul(destination.row_stride)
            .and_then(|value| {
                destination_x
                    .checked_mul(destination.pixel_stride)
                    .and_then(|column| value.checked_add(column))
            })
            .ok_or_else(|| Error::Buffer("TIFF direct destination offset overflows".into()))?;

        if destination.row_stride == source_row_bytes {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(destination.data.add(destination_offset), byte_count)
            };
            self.file
                .read_exact_at(bytes, file_offset)
                .map_err(|error| {
                    Error::Io(format!("read TIFF pixels at offset {file_offset}: {error}"))
                })?;
            return Ok(true);
        }

        #[cfg(target_os = "linux")]
        {
            let mut direct_rows = [IoVec {
                base: std::ptr::null_mut(),
                length: 0,
            }; MAX_IO_VECTORS_PER_CALL];
            let mut first_row = 0usize;
            while first_row < row_count {
                let batch_rows = (row_count - first_row).min(MAX_IO_VECTORS_PER_CALL);
                for (batch_row, vector) in direct_rows[..batch_rows].iter_mut().enumerate() {
                    let row = first_row.checked_add(batch_row).ok_or_else(|| {
                        Error::Buffer("TIFF direct destination row overflows".into())
                    })?;
                    let offset = destination_offset
                        .checked_add(row.checked_mul(destination.row_stride).ok_or_else(|| {
                            Error::Buffer("TIFF direct destination row overflows".into())
                        })?)
                        .ok_or_else(|| {
                            Error::Buffer("TIFF direct destination row offset overflows".into())
                        })?;
                    *vector = IoVec {
                        base: unsafe { destination.data.add(offset).cast() },
                        length: source_row_bytes,
                    };
                }
                let batch_byte_offset = first_row
                    .checked_mul(source_row_bytes)
                    .and_then(|value| u64::try_from(value).ok())
                    .ok_or_else(|| Error::Io("TIFF direct-read offset overflows".into()))?;
                let batch_file_offset = file_offset
                    .checked_add(batch_byte_offset)
                    .ok_or_else(|| Error::Io("TIFF direct file offset overflows".into()))?;
                unsafe {
                    preadv_exact(
                        &self.file,
                        &mut direct_rows[..batch_rows],
                        batch_file_offset,
                    )?
                };
                first_row += batch_rows;
            }
            Ok(true)
        }

        #[cfg(not(target_os = "linux"))]
        {
            Ok(false)
        }
    }

    fn read_chunk(&self, offset: u64, byte_count: u64) -> Result<ChunkData> {
        let length = usize::try_from(byte_count)
            .map_err(|_| Error::Io("TIFF chunk byte count exceeds size_t".into()))?;
        if length > MAX_CHUNK_BYTES {
            return Err(Error::Unsupported(format!(
                "TIFF chunk is {length} bytes; limit is {MAX_CHUNK_BYTES}"
            )));
        }
        let key = (offset, byte_count);
        if let Some(bytes) = self
            .chunk_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(key)
        {
            return Ok(ChunkData::Cached(bytes));
        }
        let bytes = read_exact_at(&self.file, offset, length, self.file_length)?;
        Ok(self
            .chunk_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(key, bytes))
    }
}
