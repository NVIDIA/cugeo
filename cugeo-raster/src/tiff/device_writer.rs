// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cuda")]
struct WriterDeviceInput {
    resource: crate::MemoryResource,
    pointer: *mut std::ffi::c_void,
    bytes: usize,
    context: usize,
    stream: usize,
    prepared: Option<crate::CudaLayoutCopyPrepared>,
    destination_type: NativeSampleType,
    _controls: Option<crate::MemoryAdmissionLease>,
}

#[cfg(feature = "cuda")]
fn direct_device_source(source: &NativeDeviceRaster<'_>, driver: RasterWriteDriver) -> bool {
    let sample = source.sample_type().size();
    let interleaved = (source.bands() == 1 || source.band_stride() == sample)
        && source.pixel_stride() == source.bands() * sample;
    match driver {
        RasterWriteDriver::GeoTiff => {
            interleaved && source.row_stride() == source.width() * source.bands() * sample
        }
        RasterWriteDriver::Jp2 => {
            (interleaved && source.row_stride() >= source.width() * source.bands() * sample)
                || (source.pixel_stride() == sample
                    && source.row_stride() >= source.width() * sample)
        }
        RasterWriteDriver::Cog => false,
    }
}

#[cfg(feature = "cuda")]
#[repr(C)]
struct WriterPackParams {
    source: *const u8,
    destination: *mut u8,
    width: usize,
    bands: usize,
    samples: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    source_type: u32,
    destination_type: u32,
}

#[cfg(feature = "cuda")]
extern "C" {
    fn cugeo_raster_writer_pack_cast_impl(
        params: &WriterPackParams,
        stream: usize,
    ) -> std::ffi::c_int;
}

#[cfg(feature = "cuda")]
fn writer_cuda_sample_code(sample_type: NativeSampleType) -> u32 {
    match sample_type {
        NativeSampleType::U8 => 1,
        NativeSampleType::U16 => 2,
        NativeSampleType::I16 => 3,
        NativeSampleType::I32 => 4,
        NativeSampleType::F32 => 5,
        NativeSampleType::F64 => 6,
    }
}

#[cfg(feature = "cuda")]
impl WriterDeviceInput {
    fn prepare(
        source: &NativeDeviceRaster<'_>,
        driver: RasterWriteDriver,
        destination_type: NativeSampleType,
        stream: usize,
    ) -> Result<Option<Self>> {
        let exact_dtype = source.sample_type() == destination_type;
        if exact_dtype && direct_device_source(source, driver) {
            return Ok(None);
        }
        let context = crate::cuda::current_context()?;
        let facts = crate::cuda::device_allocation_facts(context, source.as_ptr() as usize)?;
        let bytes = source
            .width()
            .checked_mul(source.height())
            .and_then(|n| n.checked_mul(source.bands()))
            .and_then(|n| n.checked_mul(destination_type.size()))
            .ok_or_else(|| Error::ResourceLimit("writer packing extent overflows".into()))?;
        let records = writer_session::writer_resource_records()?;
        let layout_controls = if exact_dtype {
            crate::CudaLayoutCopyPrepared::control_bytes()
        } else {
            0
        };
        let controls = crate::MemoryResource::control_bytes(records)?
            .checked_add(layout_controls)
            .ok_or_else(|| Error::ResourceLimit("writer packing controls overflow".into()))?;
        let lease = writer_session::writer_workspace(controls)?;
        let prepared = if exact_dtype {
            let dtype = match destination_type {
                NativeSampleType::U8 => crate::DataType::U8,
                NativeSampleType::U16 => crate::DataType::U16,
                NativeSampleType::F32 => crate::DataType::F32,
                _ => unreachable!("device profile validates destination type"),
            };
            Some(crate::CudaLayoutCopyPrepared::new(
                context,
                source.width(),
                source.height(),
                source.bands(),
                dtype,
                None,
            )?)
        } else {
            None
        };
        let options = unsafe {
            crate::MemoryResourceOptions::new(
                crate::MemoryResourceKind::CudaAsyncPool,
                crate::memory::Residency::CudaDevice,
                context,
                facts.device,
                256,
                bytes,
                records,
            )?
        };
        let mut input = Self {
            resource: crate::MemoryResource::cuda_async_pool(options)?,
            pointer: std::ptr::null_mut(),
            bytes,
            context,
            stream,
            prepared,
            destination_type,
            _controls: lease,
        };
        input.pointer = input.resource.allocate(bytes, 256, stream)?;
        writer_session::writer_backend_resource(controls, input.resource.info()?)?;
        Ok(Some(input))
    }

    fn with_source<T>(
        &mut self,
        source: &NativeDeviceRaster<'_>,
        encode: impl FnOnce(&NativeDeviceRaster<'_>) -> Result<T>,
    ) -> Result<T> {
        use crate::memory::{RasterView, RasterViewMut, Residency};
        let element = self.destination_type.size();
        let packed = unsafe {
            NativeDeviceRaster::from_raw(
                self.pointer.cast(),
                self.bytes,
                source.width(),
                source.height(),
                source.bands(),
                source.width() * source.bands() * element,
                source.bands() * element,
                element,
                self.destination_type,
            )?
        };
        let Some(prepared) = &mut self.prepared else {
            let params = WriterPackParams {
                source: source.as_ptr(),
                destination: self.pointer.cast(),
                width: source.width(),
                bands: source.bands(),
                samples: self.bytes / element,
                row_stride: source.row_stride(),
                pixel_stride: source.pixel_stride(),
                band_stride: source.band_stride(),
                source_type: writer_cuda_sample_code(source.sample_type()),
                destination_type: writer_cuda_sample_code(self.destination_type),
            };
            // The session validates the source extent and the stream. This
            // owner allocates the packed destination and drains before release.
            crate::cuda::check(
                unsafe { cugeo_raster_writer_pack_cast_impl(&params, self.stream) },
                "pack and cast writer samples",
            )?;
            return encode(&packed);
        };
        let (source, destination) = unsafe {
            (
                RasterView::from_raw(
                    source.as_ptr(),
                    source.extent_bytes(),
                    source.width(),
                    source.height(),
                    source.bands(),
                    source.row_stride(),
                    source.pixel_stride(),
                    source.band_stride(),
                    prepared.dtype(),
                    Residency::CudaDevice,
                )?,
                RasterViewMut::from_raw(
                    self.pointer.cast(),
                    self.bytes,
                    packed.width(),
                    packed.height(),
                    packed.bands(),
                    packed.row_stride(),
                    packed.pixel_stride(),
                    packed.band_stride(),
                    prepared.dtype(),
                    Residency::CudaDevice,
                )?,
            )
        };
        let mut packing = prepared.enqueue(source, destination, self.stream)?;
        let result = encode(&packed);
        packing.release()?;
        result
    }
}

#[cfg(feature = "cuda")]
impl Drop for WriterDeviceInput {
    fn drop(&mut self) {
        if crate::cuda::with_context(self.context, || {
            crate::cuda::check(
                unsafe { crate::cuda::synchronize(self.stream as *mut _) },
                "drain writer packing",
            )?;
            if !self.pointer.is_null() {
                unsafe {
                    self.resource
                        .free(self.pointer, self.bytes, 256, self.stream)?;
                }
                self.pointer = std::ptr::null_mut();
            }
            crate::cuda::check(
                unsafe { crate::cuda::synchronize(self.stream as *mut _) },
                "complete writer packing release",
            )?;
            self.resource.close()
        })
        .is_err()
        {
            std::process::abort();
        }
    }
}

#[cfg(feature = "nvtiff")]
#[repr(C)]
#[derive(Default)]
struct NvTiffEncodeTimings {
    codec_setup_ns: u64,
    codec_encode_ns: u64,
    codec_finalize_ns: u64,
    encoded_write_ns: u64,
    codec_cleanup_ns: u64,
}

#[cfg(feature = "nvtiff")]
#[repr(C)]
struct NvTiffEncodeTag {
    id: u16,
    field_type: u16,
    count: u32,
    values: *const std::ffi::c_void,
}

#[cfg(feature = "nvtiff")]
extern "C" {
    fn cugeo_raster_nvtiff_encode_device_file_impl(
        path: *const std::ffi::c_char,
        source: *const std::ffi::c_void,
        source_bytes: usize,
        width: u32,
        height: u32,
        bands: u32,
        sample_type: u32,
        compression: u32,
        block_layout: u32,
        block_width: u32,
        block_height: u32,
        rows_per_strip: u32,
        variant: u32,
        tags: *const NvTiffEncodeTag,
        tag_count: usize,
        stream: usize,
        timings: *mut NvTiffEncodeTimings,
        error: *mut std::ffi::c_char,
        error_capacity: usize,
    ) -> std::ffi::c_int;
}

#[cfg(feature = "nvtiff")]
impl RasterWritePlan {
    fn write_temporary_nvtiff_device(
        &self,
        temporary: &Path,
        file: &mut File,
        source: &NativeDeviceRaster<'_>,
        stream: usize,
    ) -> Result<RasterWriteReceipt> {
        let container_assembly_started = Instant::now();
        let variant = self.selected_variant;
        let ifd_offset = match variant {
            TiffWriteVariant::Classic => 8,
            TiffWriteVariant::Big => 16,
            TiffWriteVariant::Auto => unreachable!(),
        };
        let grid = block_grid(&self.profile)?;
        let chunk_count = grid
            .across
            .checked_mul(grid.down)
            .ok_or_else(|| Error::ResourceLimit("nvTIFF chunk count overflows size_t".into()))?;
        let placeholders = writer_zeroed::<u64>(chunk_count)?;
        let tags = self.tags_for_image(
            variant,
            (self.profile.width, self.profile.height),
            &placeholders,
            &placeholders,
            1,
            false,
        )?;
        // Offset values and predictor do not change the serialized directory's size.
        // A temporary private tag reserves its capacity before encoding any pixels.
        let reservation = serialize_ifd(variant, ifd_offset, tags, 0)?;
        let native_tags = [NvTiffEncodeTag {
            id: 65000,
            field_type: 7,
            count: u32::try_from(reservation.len()).map_err(|_| {
                Error::Unsupported("nvTIFF directory reservation exceeds uint32".into())
            })?,
            values: reservation.as_ptr().cast(),
        }];
        let container_assembly_ns = elapsed_ns(container_assembly_started);
        let mut codec_timings = NvTiffEncodeTimings::default();
        encode_nvtiff_direct_file(
            temporary,
            source,
            &self.profile,
            self.selected_variant,
            &native_tags,
            stream,
            &mut codec_timings,
        )?;
        let staging_parse_started = Instant::now();
        let encoded = RasterSource::open(temporary)?;
        let staging_parse_ns = elapsed_ns(staging_parse_started);
        let result = (|| {
            if encoded.info().images.len() != 1 {
                return Err(Error::Internal(
                    "nvTIFF output did not contain exactly one image".into(),
                ));
            }
            let image = &encoded.info().images[0];
            let expected_compression = self.profile.compression.tiff_value();
            let predictor_is_compatible = matches!(
                (
                    self.profile.compression,
                    self.profile.sample_type,
                    image.predictor,
                ),
                (RasterWriteCompression::None, _, 1)
                    | (
                        RasterWriteCompression::Lzw | RasterWriteCompression::Deflate,
                        NativeSampleType::U8 | NativeSampleType::U16 | NativeSampleType::F32,
                        1 | 2,
                    )
                    | (
                        RasterWriteCompression::Lzw | RasterWriteCompression::Deflate,
                        NativeSampleType::F32,
                        3,
                    )
            );
            if image.width != self.profile.width
                || image.height != self.profile.height
                || image.bands != self.profile.bands.len()
                || image.sample_type != Some(self.profile.sample_type)
                || image.compression != expected_compression
                || image.planar_configuration != 1
                || !predictor_is_compatible
            {
                return Err(Error::Internal(format!(
                    "nvTIFF output schema differs from the device write profile: \
                     got {}x{}x{} {:?} compression={} planar={} predictor={}, \
                     expected {}x{}x{} {:?} compression={} planar=1 and a compatible predictor",
                    image.width,
                    image.height,
                    image.bands,
                    image.sample_type,
                    image.compression,
                    image.planar_configuration,
                    image.predictor,
                    self.profile.width,
                    self.profile.height,
                    self.profile.bands.len(),
                    Some(self.profile.sample_type),
                    expected_compression,
                )));
            }
            match self.profile.block_layout {
                TiffWriteBlockLayout::Strips { rows_per_strip }
                    if image.rows_per_strip == Some(rows_per_strip) => {}
                TiffWriteBlockLayout::Tiles { width, height }
                    if image.tile_width == Some(width) && image.tile_height == Some(height) => {}
                _ => {
                    return Err(Error::Internal(
                        "nvTIFF output block geometry differs from the write profile".into(),
                    ))
                }
            }
            let grid = block_grid(&self.profile)?;
            let expected_chunks = grid.across.checked_mul(grid.down).ok_or_else(|| {
                Error::ResourceLimit("nvTIFF chunk count overflows size_t".into())
            })?;
            if image.chunk_offsets.len() != expected_chunks
                || image.chunk_byte_counts.len() != expected_chunks
            {
                return Err(Error::Internal(
                    "nvTIFF output chunk count differs from the write profile".into(),
                ));
            }

            let encoded_payload_bytes =
                image
                    .chunk_byte_counts
                    .iter()
                    .try_fold(0_u64, |sum, count| {
                        sum.checked_add(*count).ok_or_else(|| {
                            Error::ResourceLimit("encoded payload byte count overflows".into())
                        })
                    })?;
            let container_assembly_started = Instant::now();
            self.rewrite_nvtiff_directory(file, image)?;
            let peak_host_staging_bytes = 0;
            let container_assembly_ns =
                container_assembly_ns + elapsed_ns(container_assembly_started);
            let file_sync_started = Instant::now();
            file.flush()
                .map_err(|error| Error::Io(format!("flush GeoTIFF output: {error}")))?;
            file.sync_all()
                .map_err(|error| Error::Io(format!("sync GeoTIFF output: {error}")))?;
            let file_sync_ns = elapsed_ns(file_sync_started);
            let file_bytes = file
                .metadata()
                .map_err(|error| Error::Io(format!("inspect GeoTIFF output: {error}")))?
                .len();
            Ok(RasterWriteReceipt {
                path: PathBuf::new(),
                driver: RasterWriteDriver::GeoTiff,
                backend: RasterWriteBackend::NvTiff,
                variant: self.selected_variant,
                compression: self.profile.compression,
                block_layout: self.profile.block_layout,
                logical_bytes: self.logical_bytes,
                encoded_payload_bytes,
                metadata_bytes: file_bytes.saturating_sub(encoded_payload_bytes),
                file_bytes,
                chunk_count: expected_chunks,
                mask_payload_bytes: 0,
                mask_chunk_count: 0,
                mask_device_to_host_bytes: 0,
                mask_completion_host_waits: 0,
                mask_resource_host_waits: 0,
                peak_host_staging_bytes,
                layout_conversion_bytes: 0,
                host_to_device_bytes: 0,
                device_to_host_bytes: encoded_payload_bytes,
                device_to_device_bytes: 0,
                overview_count: 0,
                overview_resampling: None,
                reopened: false,
                atomically_published: false,
                budget: writer_session::RasterWriteBudget::default(),
                timings: RasterWriteTimings {
                    codec_setup_ns: codec_timings.codec_setup_ns,
                    codec_encode_ns: codec_timings.codec_encode_ns,
                    codec_finalize_ns: codec_timings.codec_finalize_ns,
                    encoded_write_ns: codec_timings.encoded_write_ns,
                    codec_cleanup_ns: codec_timings.codec_cleanup_ns,
                    staging_parse_ns,
                    container_assembly_ns,
                    file_sync_ns,
                    verification_ns: 0,
                    publication_ns: 0,
                },
            })
        })();
        result
    }

    fn rewrite_nvtiff_directory(&self, file: &mut File, image: &ImageInfo) -> Result<()> {
        let variant = self.selected_variant;
        let ifd_offset = match variant {
            TiffWriteVariant::Classic => 8,
            TiffWriteVariant::Big => 16,
            TiffWriteVariant::Auto => unreachable!(),
        };
        let tags = self.tags_for_image(
            variant,
            (self.profile.width, self.profile.height),
            &image.chunk_offsets,
            &image.chunk_byte_counts,
            image.predictor,
            false,
        )?;
        let ifd = serialize_ifd(variant, ifd_offset, tags, 0)?;
        let data_start = image
            .chunk_offsets
            .iter()
            .copied()
            .min()
            .ok_or_else(|| Error::Internal("nvTIFF output has no image blocks".into()))?;
        let metadata_end = ifd_offset
            .checked_add(ifd.len() as u64)
            .ok_or_else(|| Error::ResourceLimit("nvTIFF metadata extent overflows".into()))?;
        if image.ifd_offset >= data_start || metadata_end > data_start {
            return Err(Error::Unsupported(
                "missing capability: nvTIFF output lacks reserved metadata space before pixels"
                    .into(),
            ));
        }
        file.write_all_at(&ifd, ifd_offset)
            .map_err(|error| Error::Io(format!("write nvTIFF image directory: {error}")))?;
        patch_first_ifd(file, variant, ifd_offset)
    }
}

#[cfg(feature = "nvtiff")]
fn encode_nvtiff_direct_file(
    path: &Path,
    source: &NativeDeviceRaster<'_>,
    profile: &RasterWriteProfile,
    variant: TiffWriteVariant,
    tags: &[NvTiffEncodeTag],
    stream: usize,
    timings: &mut NvTiffEncodeTimings,
) -> Result<()> {
    let path = path
        .to_str()
        .ok_or_else(|| Error::InvalidArgument("nvTIFF output path is not UTF-8".into()))?;
    if path.as_bytes().contains(&0) {
        return Err(Error::InvalidArgument(
            "nvTIFF output path contains NUL".into(),
        ));
    }
    let mut path = writer_session::writer_copy(path.as_bytes())?;
    path.push(0)?;
    let (block_layout, block_width, block_height, rows_per_strip) = match profile.block_layout {
        TiffWriteBlockLayout::Strips { rows_per_strip } => (1, 0, 0, rows_per_strip),
        TiffWriteBlockLayout::Tiles { width, height } => (2, width, height, 0),
    };
    let sample_type = writer_cuda_sample_code(profile.sample_type);
    let compression = match profile.compression {
        RasterWriteCompression::None => 1,
        RasterWriteCompression::Lzw => 5,
        RasterWriteCompression::Deflate => 8,
        _ => unreachable!(),
    };
    let mut error = [0 as std::ffi::c_char; 512];
    let status = unsafe {
        cugeo_raster_nvtiff_encode_device_file_impl(
            path.as_ptr().cast(),
            source.as_ptr().cast(),
            profile.width * profile.height * profile.bands.len() * profile.sample_type.size(),
            u32::try_from(profile.width)
                .map_err(|_| Error::Unsupported("nvTIFF width exceeds uint32".into()))?,
            u32::try_from(profile.height)
                .map_err(|_| Error::Unsupported("nvTIFF height exceeds uint32".into()))?,
            u32::try_from(profile.bands.len())
                .map_err(|_| Error::Unsupported("nvTIFF band count exceeds uint32".into()))?,
            sample_type,
            compression,
            block_layout,
            u32::try_from(block_width)
                .map_err(|_| Error::Unsupported("nvTIFF block width exceeds uint32".into()))?,
            u32::try_from(block_height)
                .map_err(|_| Error::Unsupported("nvTIFF block height exceeds uint32".into()))?,
            u32::try_from(rows_per_strip)
                .map_err(|_| Error::Unsupported("nvTIFF rows per strip exceeds uint32".into()))?,
            match variant {
                TiffWriteVariant::Classic => 1,
                TiffWriteVariant::Big => 2,
                TiffWriteVariant::Auto => unreachable!(),
            },
            tags.as_ptr(),
            tags.len(),
            stream,
            timings,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    crate::nvtiff::check_nvtiff_status(status, &error, "nvTIFF device encode")?;
    Ok(())
}

#[cfg(all(test, feature = "nvtiff"))]
mod writer_status_tests {
    use super::*;

    #[test]
    fn nvtiff_writer_preserves_sdk_allocator_generation_and_cuda_classes() {
        let error = [0; 16];
        let classify = |status| crate::nvtiff::check_nvtiff_status(status, &error, "writer encode");
        assert!(classify(0).is_ok());
        assert!(matches!(classify(5), Err(Error::ResourceLimit(_))));
        assert!(matches!(classify(6), Err(Error::Io(_))));
        for status in [2001, 2002] {
            assert!(matches!(classify(status), Err(Error::Internal(_))));
        }
        for status in [1001, 1002, 1719, 1999, 11001] {
            assert!(
                matches!(classify(status), Err(Error::Cuda(_))),
                "status {status}"
            );
        }
    }
}
