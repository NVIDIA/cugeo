// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Debug)]
struct CogLevel {
    factor: usize,
    width: usize,
    height: usize,
    spool_offset: u64,
    byte_counts: WriterVec<u64>,
    output_offsets: WriterVec<u64>,
}

#[derive(Debug)]
struct CogLayout {
    variant: TiffWriteVariant,
    ifd_offsets: WriterVec<u64>,
    data_offset: u64,
    file_bytes: u64,
}

impl RasterWritePlan {
    fn write_temporary_cog<S: WriterBlockSource>(
        &self,
        temporary: &Path,
        file: &mut File,
        source: S,
    ) -> Result<RasterWriteReceipt> {
        let (spool_path, mut spool, _spool_path_lease) = create_atomic_temp(temporary)?;
        let result = self.build_cog(temporary, file, &mut spool, source);
        let disk_result = writer_session::writer_note_spool(&spool);
        let result = match (result, disk_result) {
            (Ok(receipt), Ok(())) => Ok(receipt),
            (Err(error), _) | (_, Err(error)) => Err(error),
        };
        drop(spool);
        let cleanup_error = std::fs::remove_file(&spool_path)
            .err()
            .filter(|error| error.kind() != std::io::ErrorKind::NotFound);
        match (result, cleanup_error) {
            (Ok(receipt), None) => Ok(receipt),
            (Ok(_), Some(error)) => Err(Error::Io(format!(
                "remove COG tile spool {}: {error}",
                spool_path.display()
            ))),
            (Err(error), _) => Err(error),
        }
    }

    fn build_cog<S: WriterBlockSource>(
        &self,
        _temporary: &Path,
        file: &mut File,
        spool: &mut File,
        mut source: S,
    ) -> Result<RasterWriteReceipt> {
        let mut physical_factors = writer_copy(&self.profile.overview_factors)?;
        physical_factors.push(1)?;
        physical_factors.sort_unstable_by(|left, right| right.cmp(left));

        let mut levels = writer_vec(physical_factors.len())?;
        let mut encoded_payload_bytes = 0_u64;
        let mut peak_host_staging_bytes = 0_usize;
        let mut layout_conversion_bytes = 0_usize;
        let mut encoded_logical_bytes = 0_usize;
        let mut codec_encode_ns = 0_u64;
        let mut encoded_write_ns = 0_u64;
        for &factor in physical_factors.iter() {
            let width = self.profile.width.div_ceil(factor);
            let height = self.profile.height.div_ceil(factor);
            let grid = block_grid_for_dimensions(&self.profile, width, height)?;
            let spool_offset = spool
                .stream_position()
                .map_err(|error| Error::Io(format!("query COG spool offset: {error}")))?;
            let mut byte_counts = writer_vec(grid.across * grid.down)?;
            for block_y in 0..grid.down {
                for block_x in 0..grid.across {
                    let packed = gather_nearest_overview_tile(
                        &mut source,
                        &self.profile,
                        factor,
                        width,
                        height,
                        grid,
                        block_x,
                        block_y,
                    )?;
                    layout_conversion_bytes = layout_conversion_bytes
                        .checked_add(packed.source_bytes)
                        .ok_or_else(|| {
                            Error::ResourceLimit(
                                "COG layout conversion byte count overflows".into(),
                            )
                        })?;
                    encoded_logical_bytes = encoded_logical_bytes
                        .checked_add(packed.bytes.len())
                        .ok_or_else(|| {
                        Error::ResourceLimit("COG logical byte count overflows".into())
                    })?;
                    let encoded =
                        write_encoded_chunk(spool, self.profile.compression, &packed.bytes)?;
                    encoded_payload_bytes = encoded_payload_bytes
                        .checked_add(encoded.byte_count)
                        .ok_or_else(|| {
                        Error::ResourceLimit("COG payload byte count overflows".into())
                    })?;
                    peak_host_staging_bytes =
                        peak_host_staging_bytes.max(encoded.peak_staging_bytes);
                    codec_encode_ns = codec_encode_ns.saturating_add(encoded.codec_encode_ns);
                    encoded_write_ns = encoded_write_ns.saturating_add(encoded.encoded_write_ns);
                    byte_counts.push(encoded.byte_count)?;
                }
            }
            levels.push(CogLevel {
                factor,
                width,
                height,
                spool_offset,
                output_offsets: writer_zeroed(byte_counts.len())?,
                byte_counts,
            })?;
        }
        spool
            .flush()
            .map_err(|error| Error::Io(format!("flush COG tile spool: {error}")))?;

        let container_assembly_started = Instant::now();
        levels.sort_unstable_by_key(|level| level.factor);
        let layout = match self.profile.tiff_variant {
            TiffWriteVariant::Classic => {
                self.plan_cog_layout(TiffWriteVariant::Classic, &levels, encoded_payload_bytes)?
            }
            TiffWriteVariant::Big => {
                self.plan_cog_layout(TiffWriteVariant::Big, &levels, encoded_payload_bytes)?
            }
            TiffWriteVariant::Auto => match self.plan_cog_layout(
                TiffWriteVariant::Classic,
                &levels,
                encoded_payload_bytes,
            ) {
                Ok(layout) => layout,
                Err(Error::Unsupported(_)) => {
                    self.plan_cog_layout(TiffWriteVariant::Big, &levels, encoded_payload_bytes)?
                }
                Err(error) => return Err(error),
            },
        };

        let mut cursor = layout.data_offset;
        for level in levels.iter_mut().rev() {
            for (offset, byte_count) in level.output_offsets.iter_mut().zip(&level.byte_counts) {
                *offset = cursor;
                cursor = cursor
                    .checked_add(*byte_count)
                    .ok_or_else(|| Error::ResourceLimit("COG output offset overflows".into()))?;
            }
        }
        if cursor != layout.file_bytes {
            return Err(Error::Internal(
                "COG planned file size disagrees with tile layout".into(),
            ));
        }

        write_tiff_header(file, layout.variant)?;
        patch_first_ifd(file, layout.variant, layout.ifd_offsets[0])?;
        for (index, level) in levels.iter().enumerate() {
            align_file_to(file, layout.ifd_offsets[index])?;
            let next = layout.ifd_offsets.get(index + 1).copied().unwrap_or(0);
            let tags = self.tags_for_image(
                layout.variant,
                (level.width, level.height),
                &level.output_offsets,
                &level.byte_counts,
                1,
                level.factor != 1,
            )?;
            let bytes = serialize_ifd(layout.variant, layout.ifd_offsets[index], tags, next)?;
            file.write_all(&bytes)
                .map_err(|error| Error::Io(format!("write COG image directory: {error}")))?;
        }
        align_file_to(file, layout.data_offset)?;

        for level in levels.iter().rev() {
            spool
                .seek(SeekFrom::Start(level.spool_offset))
                .map_err(|error| Error::Io(format!("seek COG tile spool: {error}")))?;
            let level_bytes = level.byte_counts.iter().try_fold(0_u64, |sum, value| {
                sum.checked_add(*value)
                    .ok_or_else(|| Error::ResourceLimit("COG level byte count overflows".into()))
            })?;
            copy_encoded_spool(spool, file, level_bytes)?;
        }
        let container_assembly_ns = elapsed_ns(container_assembly_started);
        let file_sync_started = Instant::now();
        file.flush()
            .map_err(|error| Error::Io(format!("flush COG output: {error}")))?;
        file.sync_all()
            .map_err(|error| Error::Io(format!("sync COG output: {error}")))?;
        let file_sync_ns = elapsed_ns(file_sync_started);
        let file_bytes = file
            .metadata()
            .map_err(|error| Error::Io(format!("inspect COG output: {error}")))?
            .len();
        if file_bytes != layout.file_bytes {
            return Err(Error::Internal(format!(
                "COG output size {file_bytes} differs from planned {}",
                layout.file_bytes
            )));
        }

        Ok(RasterWriteReceipt {
            path: PathBuf::new(),
            driver: RasterWriteDriver::Cog,
            backend: RasterWriteBackend::PortableHost,
            variant: layout.variant,
            compression: self.profile.compression,
            block_layout: self.profile.block_layout,
            logical_bytes: encoded_logical_bytes,
            encoded_payload_bytes,
            metadata_bytes: file_bytes.saturating_sub(encoded_payload_bytes),
            file_bytes,
            chunk_count: levels.iter().map(|level| level.byte_counts.len()).sum(),
            mask_payload_bytes: 0,
            mask_chunk_count: 0,
            mask_device_to_host_bytes: 0,
            mask_completion_host_waits: 0,
            mask_resource_host_waits: 0,
            peak_host_staging_bytes,
            layout_conversion_bytes,
            host_to_device_bytes: 0,
            device_to_host_bytes: 0,
            device_to_device_bytes: 0,
            overview_count: self.profile.overview_factors.len(),
            overview_resampling: self.profile.overview_resampling,
            reopened: false,
            atomically_published: false,
            budget: writer_session::RasterWriteBudget::default(),
            timings: RasterWriteTimings {
                codec_encode_ns,
                encoded_write_ns,
                container_assembly_ns,
                file_sync_ns,
                ..RasterWriteTimings::default()
            },
        })
    }

    fn plan_cog_layout(
        &self,
        variant: TiffWriteVariant,
        levels: &[CogLevel],
        payload_bytes: u64,
    ) -> Result<CogLayout> {
        let header_bytes = match variant {
            TiffWriteVariant::Classic => 8_u64,
            TiffWriteVariant::Big => 16_u64,
            TiffWriteVariant::Auto => unreachable!(),
        };
        let alignment = variant.inline_size() as u64;
        let mut cursor = align_u64(header_bytes, alignment)?;
        let mut ifd_offsets = writer_vec(levels.len())?;
        for level in levels {
            ifd_offsets.push(cursor)?;
            let zeros = writer_zeroed(level.byte_counts.len())?;
            let tags = self.tags_for_image(
                variant,
                (level.width, level.height),
                &zeros,
                &level.byte_counts,
                1,
                level.factor != 1,
            )?;
            let bytes = serialize_ifd(variant, cursor, tags, 0)?;
            cursor = cursor
                .checked_add(bytes.len() as u64)
                .ok_or_else(|| Error::ResourceLimit("COG IFD region overflows".into()))?;
            cursor = align_u64(cursor, alignment)?;
        }
        let data_offset = align_u64(cursor, 8)?;
        let file_bytes = data_offset
            .checked_add(payload_bytes)
            .ok_or_else(|| Error::ResourceLimit("COG file size overflows".into()))?;
        check_variant_offset(variant, file_bytes, "COG file size")?;
        Ok(CogLayout {
            variant,
            ifd_offsets,
            data_offset,
            file_bytes,
        })
    }
}

fn block_grid_for_dimensions(
    profile: &RasterWriteProfile,
    width: usize,
    height: usize,
) -> Result<BlockGrid> {
    let TiffWriteBlockLayout::Tiles {
        width: tile_width,
        height: tile_height,
    } = profile.block_layout
    else {
        return Err(Error::Internal("validated COG is not tiled".into()));
    };
    let across = width.div_ceil(tile_width);
    let down = height.div_ceil(tile_height);
    across
        .checked_mul(down)
        .ok_or_else(|| Error::ResourceLimit("COG tile count overflows size_t".into()))?;
    Ok(BlockGrid {
        width: tile_width,
        height: tile_height,
        across,
        down,
        tiled: true,
    })
}

#[allow(clippy::too_many_arguments)]
fn gather_nearest_overview_tile<S: WriterBlockSource>(
    mut source: S,
    profile: &RasterWriteProfile,
    factor: usize,
    overview_width: usize,
    overview_height: usize,
    blocks: BlockGrid,
    block_x: usize,
    block_y: usize,
) -> Result<PackedBlock> {
    let x = block_x
        .checked_mul(blocks.width)
        .ok_or_else(|| Error::ResourceLimit("COG tile x origin overflows".into()))?;
    let y = block_y
        .checked_mul(blocks.height)
        .ok_or_else(|| Error::ResourceLimit("COG tile y origin overflows".into()))?;
    let actual_width = blocks.width.min(overview_width - x);
    let actual_height = blocks.height.min(overview_height - y);
    let element = profile.sample_type.size();
    let bytes = blocks
        .width
        .checked_mul(blocks.height)
        .and_then(|value| value.checked_mul(profile.bands.len()))
        .and_then(|value| value.checked_mul(element))
        .ok_or_else(|| Error::ResourceLimit("COG tile byte count overflows size_t".into()))?;
    if bytes > MAX_CHUNK_BYTES {
        return Err(Error::Unsupported(format!(
            "COG tile requires {bytes} bytes; limit is {MAX_CHUNK_BYTES}"
        )));
    }
    let mut packed = writer_zeroed(bytes)?;
    let stored_row_bytes = blocks.width * profile.bands.len() * element;
    let actual_row_bytes = actual_width * profile.bands.len() * element;
    for row in 0..actual_height {
        let source_y = ((y + row) * factor).min(profile.height - 1);
        let source_x = (x * factor).min(profile.width - 1);
        let start = row * stored_row_bytes;
        let destination = &mut packed[start..start + actual_row_bytes];
        source.copy_sampled_row(source_y, source_x, factor, actual_width, destination)?;
        writer_samples_to_little_endian(destination, profile.sample_type);
    }
    let source_bytes = actual_width
        .checked_mul(actual_height)
        .and_then(|value| value.checked_mul(profile.bands.len()))
        .and_then(|value| value.checked_mul(element))
        .ok_or_else(|| Error::ResourceLimit("COG source byte count overflows".into()))?;
    Ok(PackedBlock {
        bytes: packed,
        source_bytes,
    })
}

fn copy_encoded_spool(spool: &mut File, output: &mut File, bytes: u64) -> Result<()> {
    // Unbuffered io::copy retains kernel offload and can fall back to one
    // 8 KiB stack buffer: rust-lang/rust library/std/src/io/copy.rs,
    // https://github.com/rust-lang/rust/blob/1.85.1/library/std/src/io/copy.rs.
    let _workspace = writer_session::writer_workspace(8 * 1024)?;
    let copied = std::io::copy(&mut spool.take(bytes), output)
        .map_err(|error| Error::Io(format!("copy COG tile payload: {error}")))?;
    if copied != bytes {
        return Err(Error::Io(
            "COG tile spool ended before the planned level".into(),
        ));
    }
    Ok(())
}

fn align_u64(value: u64, alignment: u64) -> Result<u64> {
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - remainder)
            .ok_or_else(|| Error::ResourceLimit("COG alignment overflows".into()))
    }
}

fn align_file_to(file: &mut File, target: u64) -> Result<()> {
    let position = file
        .stream_position()
        .map_err(|error| Error::Io(format!("query COG output offset: {error}")))?;
    if position > target {
        return Err(Error::Internal(format!(
            "COG writer passed planned offset {target} at {position}"
        )));
    }
    let padding = target - position;
    if padding != 0 {
        file.write_all(&writer_zeroed(padding as usize)?)
            .map_err(|error| Error::Io(format!("write COG alignment padding: {error}")))?;
    }
    Ok(())
}

fn verify_cog_overviews(path: &Path, profile: &RasterWriteProfile) -> Result<()> {
    let dataset = crate::io::Dataset::open(path).map_err(|error| match error {
        Error::Buffer(_) | Error::ResourceLimit(_) => error,
        _ => Error::Io(format!("reopen finalized COG {}: {error}", path.display())),
    })?;
    let info = dataset.info();
    if info.overview_image_indices().len() != profile.overview_factors.len() {
        return Err(Error::Internal(
            "reopened COG overview count differs from the write profile".into(),
        ));
    }
    for (&image_index, &factor) in info
        .overview_image_indices()
        .iter()
        .zip(&profile.overview_factors)
    {
        let image = info
            .image(image_index)
            .ok_or_else(|| Error::Internal("reopened COG is missing an overview image".into()))?;
        if image.width() != profile.width.div_ceil(factor)
            || image.height() != profile.height.div_ceil(factor)
            || !image.is_tiled()
            || image.new_subfile_type() & 1 == 0
            || image.raw_compression() != profile.compression.tiff_value()
        {
            return Err(Error::Internal(format!(
                "reopened COG overview factor {factor} differs from the write profile"
            )));
        }
    }
    Ok(())
}
