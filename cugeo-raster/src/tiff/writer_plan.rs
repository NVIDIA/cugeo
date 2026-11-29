// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl RasterWritePlan {
    pub fn new(profile: RasterWriteProfile, source: &NativeRaster<'_>) -> Result<Self> {
        Self::new_for_source(
            profile,
            source.width(),
            source.height(),
            source.bands(),
            source.sample_type(),
            source.row_stride(),
            source.pixel_stride(),
            source.band_stride(),
            WriteSourceResidency::Host,
        )
    }

    pub fn new_device(
        profile: RasterWriteProfile,
        source: &NativeDeviceRaster<'_>,
    ) -> Result<Self> {
        Self::new_for_source(
            profile,
            source.width(),
            source.height(),
            source.bands(),
            source.sample_type(),
            source.row_stride(),
            source.pixel_stride(),
            source.band_stride(),
            WriteSourceResidency::CudaDevice,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_for_source(
        profile: RasterWriteProfile,
        source_width: usize,
        source_height: usize,
        source_bands: usize,
        source_sample_type: NativeSampleType,
        source_row_stride: usize,
        source_pixel_stride: usize,
        source_band_stride: usize,
        source_residency: WriteSourceResidency,
    ) -> Result<Self> {
        let mut plan = Self::new_for_profile(profile)?;
        validate_source_schema(
            &plan.profile,
            source_width,
            source_height,
            source_bands,
            source_sample_type,
        )?;
        if source_residency == WriteSourceResidency::CudaDevice {
            validate_device_profile(&plan.profile)?;
        }
        plan.source_sample_type = source_sample_type;
        plan.source_row_stride = source_row_stride;
        plan.source_pixel_stride = source_pixel_stride;
        plan.source_band_stride = source_band_stride;
        plan.source_residency = source_residency;
        Ok(plan)
    }

    /// Admits an immutable output profile without borrowing sample storage.
    fn new_for_profile(profile: RasterWriteProfile) -> Result<Self> {
        let mut profile = profile;
        profile.rpc = profile
            .rpc
            .as_ref()
            .map(crate::RpcMetadata::serialized)
            .transpose()?;
        profile.crs = profile.crs.as_ref().map(Crs::writer_crs).transpose()?;
        writer_session::initialization_sample(profile.sample_type, profile.nodata)?;
        validate_write_profile(&profile)?;
        validate_creation_metadata(&profile)?;
        let (photometric, extra_samples) = output_photometric(&profile.bands)?;
        let logical_bytes = profile
            .width
            .checked_mul(profile.height)
            .and_then(|value| value.checked_mul(profile.bands.len()))
            .and_then(|value| value.checked_mul(profile.sample_type.size()))
            .ok_or_else(|| {
                Error::ResourceLimit("output logical byte count overflows size_t".into())
            })?;
        let selected_variant = match profile.tiff_variant {
            TiffWriteVariant::Auto if profile.driver == RasterWriteDriver::Cog => {
                TiffWriteVariant::Auto
            }
            TiffWriteVariant::Auto if logical_bytes <= (u32::MAX as usize) / 2 => {
                TiffWriteVariant::Classic
            }
            TiffWriteVariant::Auto => TiffWriteVariant::Big,
            explicit => explicit,
        };
        let mut _allocation_leases = writer_vec(0)?;
        let extra_samples = extra_samples.into_retained(&mut _allocation_leases)?;
        Ok(Self {
            source_sample_type: profile.sample_type,
            profile,
            source_row_stride: 0,
            source_pixel_stride: 0,
            source_band_stride: 0,
            logical_bytes,
            photometric,
            extra_samples,
            selected_variant,
            source_residency: WriteSourceResidency::Host,
            _allocation_leases,
        })
    }

    pub fn profile(&self) -> &RasterWriteProfile {
        &self.profile
    }

    pub const fn selected_variant(&self) -> TiffWriteVariant {
        self.selected_variant
    }

    pub const fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    pub fn write(
        &self,
        path: impl AsRef<Path>,
        source: &NativeRaster<'_>,
        backing_bytes: usize,
    ) -> Result<RasterWriteReceipt> {
        if self.source_residency != WriteSourceResidency::Host {
            return Err(Error::InvalidArgument(
                "a CUDA-device write plan cannot execute with host input".into(),
            ));
        }
        validate_source_matches(&self.profile, source)?;
        if source.sample_type() != self.source_sample_type
            || source.row_stride() != self.source_row_stride
            || source.pixel_stride() != self.source_pixel_stride
            || source.band_stride() != self.source_band_stride
        {
            return Err(Error::InvalidArgument(
                "source dtype or strides differ from the immutable write plan".into(),
            ));
        }
        let target = path.as_ref();
        let admission =
            writer_session::RasterWriteSession::automatic_admission(&self.profile, backing_bytes)?;
        let blocks = block_grid(&self.profile)?;
        let buffer_bytes = blocks
            .width
            .checked_mul(self.profile.bands.len())
            .and_then(|n| n.checked_mul(self.profile.sample_type.size()))
            .and_then(|n| n.checked_add(7))
            .map(|n| n / 8 * 8)
            .ok_or_else(|| Error::ResourceLimit("writer staging row extent overflows".into()))?;
        let mut session = writer_session::RasterWriteSession::copy_profile(
            &self.profile,
            target,
            admission,
            buffer_bytes.max(8),
        )?;
        if session.write_full(source, backing_bytes).is_err() {
            return Err(session.into_error());
        }
        session.finish()
    }

    pub fn write_device(
        &self,
        path: impl AsRef<Path>,
        source: &NativeDeviceRaster<'_>,
        backing_bytes: usize,
        stream: usize,
    ) -> Result<RasterWriteReceipt> {
        if self.source_residency != WriteSourceResidency::CudaDevice {
            return Err(Error::InvalidArgument(
                "a host write plan cannot execute with CUDA-device input".into(),
            ));
        }
        validate_device_source_matches(&self.profile, source)?;
        if source.sample_type() != self.source_sample_type
            || source.row_stride() != self.source_row_stride
            || source.pixel_stride() != self.source_pixel_stride
            || source.band_stride() != self.source_band_stride
        {
            return Err(Error::InvalidArgument(
                "CUDA source dtype or strides differ from the immutable write plan".into(),
            ));
        }
        let admission = writer_session::RasterWriteSession::automatic_admission(&self.profile, 0)?;
        let buffer_bytes = self
            .profile
            .width
            .checked_mul(self.profile.bands.len())
            .and_then(|n| n.checked_mul(self.profile.sample_type.size()))
            .ok_or_else(|| Error::ResourceLimit("writer staging row extent overflows".into()))?;
        let mut session = writer_session::RasterWriteSession::copy_profile(
            &self.profile,
            path.as_ref(),
            admission,
            buffer_bytes.max(8),
        )?;
        if session
            .write_device_full(source, backing_bytes, stream)
            .is_err()
        {
            return Err(session.into_error());
        }
        session.finish()
    }

    fn write_temporary<S: WriterBlockSource>(
        &self,
        _temporary: &Path,
        file: &mut File,
        mut source: S,
    ) -> Result<RasterWriteReceipt> {
        let variant = self.selected_variant;
        write_tiff_header(file, variant)?;
        let blocks = block_grid(&self.profile)?;
        let mut chunk_offsets = writer_vec(blocks.across * blocks.down)?;
        let mut chunk_byte_counts = writer_vec(blocks.across * blocks.down)?;
        let mut encoded_payload_bytes = 0_u64;
        let mut peak_host_staging_bytes = 0_usize;
        let mut layout_conversion_bytes = 0_usize;
        let mut codec_encode_ns = 0_u64;
        let mut encoded_write_ns = 0_u64;
        for block_y in 0..blocks.down {
            for block_x in 0..blocks.across {
                let packed = gather_block(&mut source, &self.profile, blocks, block_x, block_y)?;
                layout_conversion_bytes = layout_conversion_bytes
                    .checked_add(packed.source_bytes)
                    .ok_or_else(|| {
                        Error::ResourceLimit("layout conversion byte count overflows".into())
                    })?;
                let offset = file
                    .stream_position()
                    .map_err(|error| Error::Io(format!("query TIFF output offset: {error}")))?;
                check_variant_offset(variant, offset, "TIFF chunk offset")?;
                let encoded = write_encoded_chunk(file, self.profile.compression, &packed.bytes)?;
                check_variant_offset(variant, encoded.byte_count, "TIFF chunk byte count")?;
                peak_host_staging_bytes = peak_host_staging_bytes.max(encoded.peak_staging_bytes);
                codec_encode_ns = codec_encode_ns.saturating_add(encoded.codec_encode_ns);
                encoded_write_ns = encoded_write_ns.saturating_add(encoded.encoded_write_ns);
                encoded_payload_bytes = encoded_payload_bytes
                    .checked_add(encoded.byte_count)
                    .ok_or_else(|| {
                        Error::ResourceLimit("encoded payload byte count overflows".into())
                    })?;
                chunk_offsets.push(offset)?;
                chunk_byte_counts.push(encoded.byte_count)?;
            }
        }

        let container_assembly_started = Instant::now();
        align_file(file, variant.inline_size() as u64)?;
        let ifd_offset = file
            .stream_position()
            .map_err(|error| Error::Io(format!("query TIFF IFD offset: {error}")))?;
        check_variant_offset(variant, ifd_offset, "TIFF IFD offset")?;
        let tags = self.tags(variant, &chunk_offsets, &chunk_byte_counts)?;
        let ifd = serialize_ifd(variant, ifd_offset, tags, 0)?;
        file.write_all(&ifd)
            .map_err(|error| Error::Io(format!("write TIFF image directory: {error}")))?;
        patch_first_ifd(file, variant, ifd_offset)?;
        let container_assembly_ns = elapsed_ns(container_assembly_started);
        let file_sync_started = Instant::now();
        file.flush()
            .map_err(|error| Error::Io(format!("flush TIFF output: {error}")))?;
        file.sync_all()
            .map_err(|error| Error::Io(format!("sync TIFF output: {error}")))?;
        let file_sync_ns = elapsed_ns(file_sync_started);
        let file_bytes = file
            .metadata()
            .map_err(|error| Error::Io(format!("inspect TIFF output: {error}")))?
            .len();
        check_variant_offset(variant, file_bytes, "TIFF file size")?;
        Ok(RasterWriteReceipt {
            path: PathBuf::new(),
            driver: self.profile.driver,
            backend: RasterWriteBackend::PortableHost,
            variant,
            compression: self.profile.compression,
            block_layout: self.profile.block_layout,
            logical_bytes: self.logical_bytes,
            encoded_payload_bytes,
            metadata_bytes: file_bytes.saturating_sub(encoded_payload_bytes),
            file_bytes,
            chunk_count: chunk_offsets.len(),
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
            overview_count: 0,
            overview_resampling: None,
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

    fn tags(
        &self,
        variant: TiffWriteVariant,
        chunk_offsets: &[u64],
        chunk_byte_counts: &[u64],
    ) -> Result<WriterVec<WriteTag>> {
        self.tags_for_image(
            variant,
            (self.profile.width, self.profile.height),
            chunk_offsets,
            chunk_byte_counts,
            1,
            false,
        )
    }

    fn tags_for_image(
        &self,
        variant: TiffWriteVariant,
        (image_width, image_height): (usize, usize),
        chunk_offsets: &[u64],
        chunk_byte_counts: &[u64],
        predictor: u16,
        reduced_resolution: bool,
    ) -> Result<WriterVec<WriteTag>> {
        let profile = &self.profile;
        let bands = u16::try_from(profile.bands.len())
            .map_err(|_| Error::Unsupported("TIFF band count exceeds uint16".into()))?;
        let width = u32::try_from(image_width)
            .map_err(|_| Error::Unsupported("TIFF width exceeds uint32".into()))?;
        let height = u32::try_from(image_height)
            .map_err(|_| Error::Unsupported("TIFF height exceeds uint32".into()))?;
        let bits = u16::try_from(profile.sample_type.size() * 8)
            .map_err(|_| Error::Internal("native sample bit width exceeds uint16".into()))?;
        let sample_format = match profile.sample_type {
            NativeSampleType::U8 | NativeSampleType::U16 => 1,
            NativeSampleType::I16 | NativeSampleType::I32 => 2,
            NativeSampleType::F32 | NativeSampleType::F64 => 3,
        };
        let mut tags = writer_vec(10)?;
        tags.push(WriteTag::long(TAG_IMAGE_WIDTH, &[width])?)?;
        tags.push(WriteTag::long(TAG_IMAGE_LENGTH, &[height])?)?;
        tags.push(WriteTag::short_repeat(
            TAG_BITS_PER_SAMPLE,
            bits,
            usize::from(bands),
        )?)?;
        tags.push(WriteTag::short(
            TAG_COMPRESSION,
            &[profile.compression.tiff_value()],
        )?)?;
        tags.push(WriteTag::short(TAG_PHOTOMETRIC, &[self.photometric])?)?;
        tags.push(WriteTag::short(TAG_SAMPLES_PER_PIXEL, &[bands])?)?;
        tags.push(WriteTag::short(TAG_PLANAR_CONFIGURATION, &[1])?)?;
        tags.push(WriteTag::short(TAG_PREDICTOR, &[predictor])?)?;
        tags.push(WriteTag::short_repeat(
            TAG_SAMPLE_FORMAT,
            sample_format,
            usize::from(bands),
        )?)?;
        if reduced_resolution {
            tags.push(WriteTag::long(TAG_NEW_SUBFILE_TYPE, &[1])?)?;
        }
        match profile.block_layout {
            TiffWriteBlockLayout::Strips { rows_per_strip } => {
                tags.push(offset_tag(variant, TAG_STRIP_OFFSETS, chunk_offsets)?)?;
                tags.push(WriteTag::long(
                    TAG_ROWS_PER_STRIP,
                    &[u32::try_from(rows_per_strip)
                        .map_err(|_| Error::Unsupported("rows per strip exceeds uint32".into()))?],
                )?)?;
                tags.push(offset_tag(
                    variant,
                    TAG_STRIP_BYTE_COUNTS,
                    chunk_byte_counts,
                )?)?;
            }
            TiffWriteBlockLayout::Tiles { width, height } => {
                tags.push(WriteTag::long(
                    TAG_TILE_WIDTH,
                    &[u32::try_from(width)
                        .map_err(|_| Error::Unsupported("tile width exceeds uint32".into()))?],
                )?)?;
                tags.push(WriteTag::long(
                    TAG_TILE_LENGTH,
                    &[u32::try_from(height)
                        .map_err(|_| Error::Unsupported("tile height exceeds uint32".into()))?],
                )?)?;
                tags.push(offset_tag(variant, TAG_TILE_OFFSETS, chunk_offsets)?)?;
                tags.push(offset_tag(
                    variant,
                    TAG_TILE_BYTE_COUNTS,
                    chunk_byte_counts,
                )?)?;
            }
        }
        if !self.extra_samples.is_empty() {
            tags.push(WriteTag::short(TAG_EXTRA_SAMPLES, &self.extra_samples)?)?;
        }
        self.append_metadata_tags(&mut tags, reduced_resolution)?;
        Ok(tags)
    }

    fn append_metadata_tags(
        &self,
        tags: &mut WriterVec<WriteTag>,
        reduced_resolution: bool,
    ) -> Result<()> {
        let profile = &self.profile;
        tags.push(WriteTag::short(TAG_ORIENTATION, &[1])?)?;
        if !reduced_resolution {
            append_georeference_tags(profile, tags)?;
        }
        if let Some(nodata) = profile.nodata {
            let text = if nodata.is_nan() {
                writer_copy(b"nan")?
            } else {
                writer_format(format_args!("{nodata}"))?
            };
            tags.push(WriteTag::ascii(TAG_GDAL_NODATA, &text)?)?;
        }
        if let Some(xml) = gdal_metadata_xml(profile, !reduced_resolution)? {
            tags.push(WriteTag::ascii(TAG_GDAL_METADATA, &xml)?)?;
        }
        if !reduced_resolution {
            if let Some(rpc) = profile.rpc.as_ref() {
                tags.push(WriteTag::double(
                    TAG_RPC_COEFFICIENTS,
                    rpc.geotiff_tag().expect("tag RPC"),
                )?)?;
            }
        }
        Ok(())
    }
}
