// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "nvjpeg2k")]
struct EncodedJ2k {
    bytes: WriterVec<u8>,
    host_to_device_bytes: u64,
}

#[cfg(feature = "nvjpeg2k")]
struct EncodedAllocation {
    bytes: Option<WriterVec<u8>>,
    error: Option<Error>,
}

#[cfg(feature = "nvjpeg2k")]
struct HostDeviceInput {
    resource: Option<crate::MemoryResource>,
    pointer: *mut std::ffi::c_void,
    bytes: usize,
    records: usize,
    control_bytes: usize,
    controls: Option<crate::MemoryAdmissionLease>,
    error: Option<Error>,
}

#[cfg(feature = "nvjpeg2k")]
impl HostDeviceInput {
    fn new(records: usize) -> Result<Self> {
        let control_bytes = crate::MemoryResource::control_bytes(records)?;
        Ok(Self {
            resource: None,
            pointer: std::ptr::null_mut(),
            bytes: 0,
            records,
            control_bytes,
            controls: writer_session::writer_workspace(control_bytes)?,
            error: None,
        })
    }
}

#[cfg(feature = "nvjpeg2k")]
unsafe extern "C" fn allocate_host_device_input(
    owner: *mut std::ffi::c_void,
    bytes: usize,
    stream: usize,
    device: i32,
) -> *mut std::ffi::c_void {
    let owner = &mut *owner.cast::<HostDeviceInput>();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<_> {
        let context = crate::cuda::current_context()?;
        crate::cuda::require_stream(context, stream)?;
        let options = crate::MemoryResourceOptions::new(
            crate::MemoryResourceKind::CudaAsyncPool,
            crate::memory::Residency::CudaDevice,
            context,
            device,
            256,
            bytes,
            owner.records,
        )?;
        owner.resource = Some(crate::MemoryResource::cuda_async_pool(options)?);
        let resource = owner.resource.as_ref().expect("created encoder resource");
        owner.pointer = resource.allocate(bytes, 256, stream)?;
        owner.bytes = bytes;
        writer_session::writer_backend_resource(owner.control_bytes, resource.info()?)?;
        Ok(owner.pointer)
    }));
    match result {
        Ok(Ok(pointer)) => pointer,
        Ok(Err(error)) => {
            owner.error = Some(error);
            std::ptr::null_mut()
        }
        Err(_) => {
            owner.error = Some(Error::Internal("encoder device allocation panicked".into()));
            std::ptr::null_mut()
        }
    }
}

#[cfg(feature = "nvjpeg2k")]
unsafe extern "C" fn release_host_device_input(
    owner: *mut std::ffi::c_void,
    pointer: *mut std::ffi::c_void,
    stream: usize,
) -> i32 {
    let owner = &mut *owner.cast::<HostDeviceInput>();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
        if let Some(mut resource) = owner.resource.take() {
            if !pointer.is_null() && pointer != owner.pointer {
                return Err(Error::Internal(
                    "encoder device input ownership differs".into(),
                ));
            }
            if !owner.pointer.is_null() {
                resource.free(owner.pointer, owner.bytes, 256, stream)?;
            }
            crate::cuda::check(
                crate::cuda::synchronize(stream as *mut std::ffi::c_void),
                "complete encoder device input release",
            )?;
            resource.close()?;
            owner.pointer = std::ptr::null_mut();
        }
        owner.controls.take();
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        result => {
            if owner.error.is_none() {
                owner.error = Some(match result {
                    Ok(Err(error)) => error,
                    _ => Error::Internal("encoder device release panicked".into()),
                });
            }
            1
        }
    }
}

#[cfg(feature = "nvjpeg2k")]
impl EncodedAllocation {
    fn finish(mut self, output: *mut u8, length: usize) -> Result<WriterVec<u8>> {
        let mut bytes = self
            .bytes
            .take()
            .ok_or_else(|| Error::Internal("encoder returned no owned codestream".into()))?;
        if output != bytes.as_mut_ptr() || length == 0 || length > bytes.len() {
            return Err(Error::Internal(
                "encoder returned invalid owned codestream extent".into(),
            ));
        }
        bytes.truncate(length);
        Ok(bytes)
    }
}

#[cfg(feature = "nvjpeg2k")]
unsafe extern "C" fn allocate_encoded_output(
    owner: *mut std::ffi::c_void,
    bytes: usize,
) -> *mut u8 {
    let owner = &mut *owner.cast::<EncodedAllocation>();
    let allocated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| writer_zeroed(bytes)));
    match allocated {
        Ok(Ok(mut bytes)) if owner.bytes.is_none() => {
            let pointer = bytes.as_mut_ptr();
            owner.bytes = Some(bytes);
            pointer
        }
        Ok(Err(error)) => {
            owner.error = Some(error);
            std::ptr::null_mut()
        }
        _ => {
            owner.error = Some(Error::Internal("encoder output allocation failed".into()));
            std::ptr::null_mut()
        }
    }
}

#[cfg(feature = "nvjpeg2k")]
extern "C" {
    fn cugeo_raster_nvjpeg2k_encode_host_impl(
        source: *const std::ffi::c_void,
        source_bytes: usize,
        width: u32,
        height: u32,
        components: u32,
        sample_bytes: u32,
        output: *mut *mut u8,
        output_bytes: *mut usize,
        device_input_bytes: *mut u64,
        output_owner: *mut std::ffi::c_void,
        allocate_output: unsafe extern "C" fn(*mut std::ffi::c_void, usize) -> *mut u8,
        input_owner: *mut std::ffi::c_void,
        allocate_input: unsafe extern "C" fn(
            *mut std::ffi::c_void,
            usize,
            usize,
            i32,
        ) -> *mut std::ffi::c_void,
        release_input: unsafe extern "C" fn(
            *mut std::ffi::c_void,
            *mut std::ffi::c_void,
            usize,
        ) -> i32,
        error: *mut std::ffi::c_char,
        error_capacity: usize,
    ) -> std::ffi::c_int;
    fn cugeo_raster_nvjpeg2k_encode_device_impl(
        source: *const std::ffi::c_void,
        source_bytes: usize,
        width: u32,
        height: u32,
        components: u32,
        sample_bytes: u32,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        stream: usize,
        output: *mut *mut u8,
        output_bytes: *mut usize,
        output_owner: *mut std::ffi::c_void,
        allocate_output: unsafe extern "C" fn(*mut std::ffi::c_void, usize) -> *mut u8,
        error: *mut std::ffi::c_char,
        error_capacity: usize,
    ) -> std::ffi::c_int;
}

#[cfg(feature = "nvjpeg2k")]
impl RasterWritePlan {
    fn write_temporary_jp2<S: WriterBlockSource>(
        &self,
        _temporary: &Path,
        file: &mut File,
        source: S,
    ) -> Result<RasterWriteReceipt> {
        let packed = gather_complete_bip(source, &self.profile)?;
        let codec_encode_started = Instant::now();
        let encoded = encode_j2k_host(&packed, &self.profile)?;
        let codec_encode_ns = elapsed_ns(codec_encode_started);
        let container_assembly_started = Instant::now();
        let geojp2_tiff = self.geojp2_tiff()?;
        let owned_metadata = encode_cugeo_raster_jp2_metadata(&self.profile)?;
        let jp2 = assemble_jp2(&self.profile, &geojp2_tiff, &owned_metadata, &encoded.bytes)?;
        let container_assembly_ns = elapsed_ns(container_assembly_started);
        let encoded_write_started = Instant::now();
        file.write_all(&jp2)
            .map_err(|error| Error::Io(format!("write JP2 output: {error}")))?;
        let encoded_write_ns = elapsed_ns(encoded_write_started);
        let file_sync_started = Instant::now();
        file.flush()
            .map_err(|error| Error::Io(format!("flush JP2 output: {error}")))?;
        file.sync_all()
            .map_err(|error| Error::Io(format!("sync JP2 output: {error}")))?;
        let file_sync_ns = elapsed_ns(file_sync_started);
        Ok(RasterWriteReceipt {
            path: PathBuf::new(),
            driver: RasterWriteDriver::Jp2,
            backend: RasterWriteBackend::NvJpeg2000,
            variant: TiffWriteVariant::Auto,
            compression: RasterWriteCompression::Jpeg2000Lossless,
            block_layout: self.profile.block_layout,
            logical_bytes: self.logical_bytes,
            encoded_payload_bytes: encoded.bytes.len() as u64,
            metadata_bytes: (jp2.len() - encoded.bytes.len()) as u64,
            file_bytes: jp2.len() as u64,
            chunk_count: 1,
            mask_payload_bytes: 0,
            mask_chunk_count: 0,
            mask_device_to_host_bytes: 0,
            mask_completion_host_waits: 0,
            mask_resource_host_waits: 0,
            peak_host_staging_bytes: packed
                .len()
                .saturating_add(encoded.bytes.len())
                .saturating_add(jp2.len())
                .saturating_add(geojp2_tiff.len())
                .saturating_add(owned_metadata.len()),
            layout_conversion_bytes: packed.len(),
            host_to_device_bytes: encoded.host_to_device_bytes,
            device_to_host_bytes: encoded.bytes.len() as u64,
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

    fn geojp2_tiff(&self) -> Result<WriterVec<u8>> {
        let variant = TiffWriteVariant::Classic;
        let pixel_bytes = self
            .profile
            .bands
            .len()
            .checked_mul(self.profile.sample_type.size())
            .ok_or_else(|| Error::ResourceLimit("GeoJP2 pixel byte count overflows".into()))?;
        let ifd_offset = align_u64(8 + pixel_bytes as u64, 4)?;
        if self.profile.transform.is_none() {
            return writer_vec(0);
        }
        let mut leases = writer_vec(0)?;
        let mut metadata_profile = writer_session::copy_profile_values(&self.profile, &mut leases)?;
        metadata_profile.driver = RasterWriteDriver::GeoTiff;
        metadata_profile.compression = RasterWriteCompression::None;
        metadata_profile.block_layout = TiffWriteBlockLayout::Strips { rows_per_strip: 1 };
        metadata_profile.tiff_variant = variant;
        metadata_profile.overview_factors.clear();
        metadata_profile.overview_resampling = None;
        metadata_profile.metadata = None;
        for band in &mut metadata_profile.bands {
            band.description = None;
            band.unit = None;
        }
        let metadata_plan = RasterWritePlan {
            source_sample_type: metadata_profile.sample_type,
            profile: metadata_profile,
            source_row_stride: 0,
            source_pixel_stride: 0,
            source_band_stride: 0,
            logical_bytes: pixel_bytes,
            photometric: self.photometric,
            extra_samples: writer_session::writer_copy(&self.extra_samples)?
                .into_retained(&mut leases)?,
            selected_variant: variant,
            source_residency: WriteSourceResidency::Host,
            _allocation_leases: leases,
        };
        let tags =
            metadata_plan.tags_for_image(variant, (1, 1), &[8], &[pixel_bytes as u64], 1, false)?;
        let ifd = serialize_ifd(variant, ifd_offset, tags, 0)?;
        let mut bytes = writer_zeroed(ifd_offset as usize)?;
        bytes[..8].copy_from_slice(&[b'I', b'I', 42, 0, 0, 0, 0, 0]);
        bytes[4..8].copy_from_slice(&(ifd_offset as u32).to_le_bytes());
        bytes.extend_from_slice(&ifd)?;
        Ok(bytes)
    }

    fn write_temporary_jp2_device(
        &self,
        _temporary: &Path,
        file: &mut File,
        source: &NativeDeviceRaster<'_>,
        stream: usize,
    ) -> Result<RasterWriteReceipt> {
        let codec_encode_started = Instant::now();
        let encoded = encode_j2k_device(source, &self.profile, stream)?;
        let codec_encode_ns = elapsed_ns(codec_encode_started);
        let container_assembly_started = Instant::now();
        let geojp2_tiff = self.geojp2_tiff()?;
        let owned_metadata = encode_cugeo_raster_jp2_metadata(&self.profile)?;
        let jp2 = assemble_jp2(&self.profile, &geojp2_tiff, &owned_metadata, &encoded.bytes)?;
        let container_assembly_ns = elapsed_ns(container_assembly_started);
        let encoded_write_started = Instant::now();
        file.write_all(&jp2)
            .map_err(|error| Error::Io(format!("write JP2 output: {error}")))?;
        let encoded_write_ns = elapsed_ns(encoded_write_started);
        let file_sync_started = Instant::now();
        file.flush()
            .map_err(|error| Error::Io(format!("flush JP2 output: {error}")))?;
        file.sync_all()
            .map_err(|error| Error::Io(format!("sync JP2 output: {error}")))?;
        let file_sync_ns = elapsed_ns(file_sync_started);
        Ok(RasterWriteReceipt {
            path: PathBuf::new(),
            driver: RasterWriteDriver::Jp2,
            backend: RasterWriteBackend::NvJpeg2000,
            variant: TiffWriteVariant::Auto,
            compression: RasterWriteCompression::Jpeg2000Lossless,
            block_layout: self.profile.block_layout,
            logical_bytes: self.logical_bytes,
            encoded_payload_bytes: encoded.bytes.len() as u64,
            metadata_bytes: (jp2.len() - encoded.bytes.len()) as u64,
            file_bytes: jp2.len() as u64,
            chunk_count: 1,
            mask_payload_bytes: 0,
            mask_chunk_count: 0,
            mask_device_to_host_bytes: 0,
            mask_completion_host_waits: 0,
            mask_resource_host_waits: 0,
            peak_host_staging_bytes: encoded
                .bytes
                .len()
                .saturating_add(jp2.len())
                .saturating_add(geojp2_tiff.len())
                .saturating_add(owned_metadata.len()),
            layout_conversion_bytes: 0,
            host_to_device_bytes: 0,
            device_to_host_bytes: encoded.bytes.len() as u64,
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
}

#[cfg(feature = "nvjpeg2k")]
fn validate_jp2_write_profile(profile: &RasterWriteProfile) -> Result<()> {
    if !matches!(
        profile.sample_type,
        NativeSampleType::U8 | NativeSampleType::U16
    ) {
        return Err(Error::Unsupported(
            "lossless JP2 output currently supports UInt8 and UInt16".into(),
        ));
    }
    let color_ok = profile.bands.len() == 1
        && profile.bands[0].color_interpretation == ColorInterpretation::Gray
        && profile.bands[0].extra_sample.is_none()
        || profile.bands.len() == 3
            && profile
                .bands
                .iter()
                .map(|band| band.color_interpretation)
                .eq([
                    ColorInterpretation::Red,
                    ColorInterpretation::Green,
                    ColorInterpretation::Blue,
                ])
            && profile.bands.iter().all(|band| band.extra_sample.is_none());
    if !color_ok {
        return Err(Error::Unsupported(
            "lossless JP2 output currently requires Gray or RGB source-order bands".into(),
        ));
    }
    if profile.compression != RasterWriteCompression::Jpeg2000Lossless {
        return Err(Error::InvalidArgument(
            "JP2 output requires the jpeg2000-lossless codec".into(),
        ));
    }
    if !matches!(profile.block_layout, TiffWriteBlockLayout::Strips { .. }) {
        return Err(Error::InvalidArgument(
            "JP2 output does not accept TIFF tile layout options".into(),
        ));
    }
    if profile.tiff_variant != TiffWriteVariant::Auto {
        return Err(Error::InvalidArgument(
            "JP2 output does not accept a TIFF offset-width policy".into(),
        ));
    }
    if !profile.overview_factors.is_empty() || profile.overview_resampling.is_some() {
        return Err(Error::Unsupported(
            "explicit JP2 overview policy is not implemented; codestream resolutions are derived"
                .into(),
        ));
    }
    if profile.transform.is_some()
        || profile.crs.is_some()
        || profile.pixel_interpretation != PixelInterpretation::Absent
    {
        let transform = profile.transform.ok_or_else(|| {
            Error::InvalidArgument("georeferenced JP2 output requires a transform".into())
        })?;
        validate_output_transform(transform)?;
        let crs = profile.crs.as_ref().ok_or_else(|| {
            Error::InvalidArgument("georeferenced JP2 output requires a CRS".into())
        })?;
        validate_output_crs(crs)?;
        if !matches!(
            profile.pixel_interpretation,
            PixelInterpretation::Area | PixelInterpretation::Point
        ) {
            return Err(Error::InvalidArgument(
                "georeferenced JP2 output requires area or point pixel interpretation".into(),
            ));
        }
    }
    for band in &profile.bands {
        if band.scale.is_some_and(|value| !value.is_finite())
            || band.offset.is_some_and(|value| !value.is_finite())
        {
            return Err(Error::InvalidArgument(
                "JP2 band scale and offset must be finite".into(),
            ));
        }
    }
    if profile.nodata.is_some_and(f64::is_infinite) {
        return Err(Error::Unsupported(
            "unsupported meaning: infinite JP2 nodata".into(),
        ));
    }
    if profile.width < 2 || profile.height < 2 {
        return Err(Error::Unsupported(
            "nvJPEG2000 JP2 output requires width and height of at least two pixels".into(),
        ));
    }
    Ok(())
}

#[cfg(feature = "nvjpeg2k")]
fn gather_complete_bip<S: WriterBlockSource>(
    mut source: S,
    profile: &RasterWriteProfile,
) -> Result<WriterVec<u8>> {
    let row_bytes = profile
        .width
        .checked_mul(profile.bands.len())
        .and_then(|value| value.checked_mul(profile.sample_type.size()))
        .ok_or_else(|| Error::ResourceLimit("JP2 packed row extent overflows".into()))?;
    let bytes = row_bytes
        .checked_mul(profile.height)
        .ok_or_else(|| Error::ResourceLimit("JP2 packed source byte count overflows".into()))?;
    let mut packed = writer_zeroed(bytes)?;
    for (row, destination) in packed.chunks_exact_mut(row_bytes).enumerate() {
        source.copy_sampled_row(row, 0, 1, profile.width, destination)?;
        writer_samples_to_little_endian(destination, profile.sample_type);
    }
    Ok(packed)
}

#[cfg(feature = "nvjpeg2k")]
fn encode_j2k_host(packed: &[u8], profile: &RasterWriteProfile) -> Result<EncodedJ2k> {
    let records = writer_session::writer_resource_records()?;
    let mut input = HostDeviceInput::new(records)?;
    let _input_record = writer_session::writer_workspace(std::mem::size_of::<HostDeviceInput>())?;
    let mut allocation = EncodedAllocation {
        bytes: None,
        error: None,
    };
    let _allocation_record =
        writer_session::writer_workspace(std::mem::size_of::<EncodedAllocation>())?;
    let mut output = std::ptr::null_mut();
    let mut output_bytes = 0_usize;
    let mut device_input_bytes = 0_u64;
    let mut error = [0 as std::ffi::c_char; 512];
    let status = unsafe {
        cugeo_raster_nvjpeg2k_encode_host_impl(
            packed.as_ptr().cast(),
            packed.len(),
            u32::try_from(profile.width)
                .map_err(|_| Error::Unsupported("JP2 width exceeds uint32".into()))?,
            u32::try_from(profile.height)
                .map_err(|_| Error::Unsupported("JP2 height exceeds uint32".into()))?,
            u32::try_from(profile.bands.len())
                .map_err(|_| Error::Unsupported("JP2 component count exceeds uint32".into()))?,
            u32::try_from(profile.sample_type.size()).unwrap(),
            &mut output,
            &mut output_bytes,
            &mut device_input_bytes,
            (&mut allocation as *mut EncodedAllocation).cast(),
            allocate_encoded_output,
            (&mut input as *mut HostDeviceInput).cast(),
            allocate_host_device_input,
            release_host_device_input,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if let Some(error) = allocation.error.take() {
        return Err(error);
    }
    if let Some(error) = input.error.take() {
        return Err(error);
    }
    if status != 0 {
        return Err(crate::nvjpeg2k_error::native_error(
            status,
            "encode writer JPEG2000",
            &error,
        ));
    }
    if output.is_null() || output_bytes == 0 {
        return Err(Error::Internal(
            "direct nvJPEG2000 encoder returned an empty codestream".into(),
        ));
    }
    let bytes = allocation.finish(output, output_bytes)?;
    Ok(EncodedJ2k {
        bytes,
        host_to_device_bytes: device_input_bytes,
    })
}

#[cfg(feature = "nvjpeg2k")]
fn encode_j2k_device(
    source: &NativeDeviceRaster<'_>,
    profile: &RasterWriteProfile,
    stream: usize,
) -> Result<EncodedJ2k> {
    let mut allocation = EncodedAllocation {
        bytes: None,
        error: None,
    };
    let _allocation_record =
        writer_session::writer_workspace(std::mem::size_of::<EncodedAllocation>())?;
    let mut output = std::ptr::null_mut();
    let mut output_bytes = 0_usize;
    let mut error = [0 as std::ffi::c_char; 512];
    let status = unsafe {
        cugeo_raster_nvjpeg2k_encode_device_impl(
            source.as_ptr().cast(),
            source.extent_bytes(),
            u32::try_from(profile.width)
                .map_err(|_| Error::Unsupported("JP2 width exceeds uint32".into()))?,
            u32::try_from(profile.height)
                .map_err(|_| Error::Unsupported("JP2 height exceeds uint32".into()))?,
            u32::try_from(profile.bands.len())
                .map_err(|_| Error::Unsupported("JP2 component count exceeds uint32".into()))?,
            u32::try_from(profile.sample_type.size()).unwrap(),
            source.row_stride(),
            source.pixel_stride(),
            source.band_stride(),
            stream,
            &mut output,
            &mut output_bytes,
            (&mut allocation as *mut EncodedAllocation).cast(),
            allocate_encoded_output,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if let Some(error) = allocation.error.take() {
        return Err(error);
    }
    if status != 0 {
        return Err(crate::nvjpeg2k_error::native_error(
            status,
            "encode writer JPEG2000",
            &error,
        ));
    }
    if output.is_null() || output_bytes == 0 {
        return Err(Error::Internal(
            "direct device nvJPEG2000 encoder returned an empty codestream".into(),
        ));
    }
    let bytes = allocation.finish(output, output_bytes)?;
    Ok(EncodedJ2k {
        bytes,
        host_to_device_bytes: 0,
    })
}

#[cfg(feature = "nvjpeg2k")]
fn assemble_jp2(
    profile: &RasterWriteProfile,
    geojp2_tiff: &[u8],
    owned_metadata: &[u8],
    codestream: &[u8],
) -> Result<WriterVec<u8>> {
    let mut output = writer_vec(0)?;
    output.extend_from_slice(&[0, 0, 0, 12, b'j', b'P', b' ', b' ', 0x0d, 0x0a, 0x87, 0x0a])?;
    output.extend_from_slice(&jp2_box(
        *b"ftyp",
        &[b'j', b'p', b'2', b' ', 0, 0, 0, 0, b'j', b'p', b'2', b' '],
    )?)?;
    let mut header = writer_vec(0)?;
    let mut ihdr = writer_vec(14)?;
    ihdr.extend_from_slice(
        &u32::try_from(profile.height)
            .map_err(|_| Error::Unsupported("JP2 height exceeds uint32".into()))?
            .to_be_bytes(),
    )?;
    ihdr.extend_from_slice(
        &u32::try_from(profile.width)
            .map_err(|_| Error::Unsupported("JP2 width exceeds uint32".into()))?
            .to_be_bytes(),
    )?;
    ihdr.extend_from_slice(&(profile.bands.len() as u16).to_be_bytes())?;
    ihdr.push((profile.sample_type.size() * 8 - 1) as u8)?;
    ihdr.extend_from_slice(&[7, 0, 0])?;
    header.extend_from_slice(&jp2_box(*b"ihdr", &ihdr)?)?;
    let colorspace = if profile.bands.len() == 1 {
        17_u32
    } else {
        16_u32
    };
    let mut colr = writer_session::writer_copy(&[1, 0, 0])?;
    colr.extend_from_slice(&colorspace.to_be_bytes())?;
    header.extend_from_slice(&jp2_box(*b"colr", &colr)?)?;
    output.extend_from_slice(&jp2_box(*b"jp2h", &header)?)?;
    if !geojp2_tiff.is_empty() {
        let mut geojp2 = writer_session::writer_copy(&crate::jpeg2000::GEOJP2_UUID)?;
        geojp2.extend_from_slice(geojp2_tiff)?;
        output.extend_from_slice(&jp2_box(*b"uuid", &geojp2)?)?;
    }
    let mut owned = writer_session::writer_copy(&crate::jpeg2000::CUGEO_RASTER_JP2_METADATA_UUID)?;
    owned.extend_from_slice(owned_metadata)?;
    output.extend_from_slice(&jp2_box(*b"uuid", &owned)?)?;
    if let Some(xml) = jp2_metadata_xml(profile)? {
        output.extend_from_slice(&jp2_box(*b"xml ", &xml)?)?;
    }
    output.extend_from_slice(&jp2_box(*b"jp2c", codestream)?)?;
    Ok(output)
}

#[cfg(feature = "nvjpeg2k")]
fn jp2_box(kind: [u8; 4], payload: &[u8]) -> Result<WriterVec<u8>> {
    let short_length = payload
        .len()
        .checked_add(8)
        .ok_or_else(|| Error::ResourceLimit("JP2 box length overflows".into()))?;
    if let Ok(length) = u32::try_from(short_length) {
        let mut output = writer_vec(short_length)?;
        output.extend_from_slice(&length.to_be_bytes())?;
        output.extend_from_slice(&kind)?;
        output.extend_from_slice(payload)?;
        Ok(output)
    } else {
        let length = u64::try_from(payload.len())
            .ok()
            .and_then(|value| value.checked_add(16))
            .ok_or_else(|| Error::ResourceLimit("extended JP2 box length overflows".into()))?;
        let mut output =
            writer_vec(payload.len().checked_add(16).ok_or_else(|| {
                Error::ResourceLimit("JP2 extended box extent overflows".into())
            })?)?;
        output.extend_from_slice(&1_u32.to_be_bytes())?;
        output.extend_from_slice(&kind)?;
        output.extend_from_slice(&length.to_be_bytes())?;
        output.extend_from_slice(payload)?;
        Ok(output)
    }
}

#[cfg(feature = "nvjpeg2k")]
fn encode_cugeo_raster_jp2_metadata(profile: &RasterWriteProfile) -> Result<WriterVec<u8>> {
    let mut output = writer_vec(0)?;
    output.extend_from_slice(crate::jpeg2000::CUGEO_RASTER_JP2_METADATA_MAGIC)?;
    output.extend_from_slice(&1_u32.to_le_bytes())?;
    let sample_type = match profile.sample_type {
        NativeSampleType::U8 => 1_u32,
        NativeSampleType::U16 => 2_u32,
        _ => return Err(Error::Internal("validated JP2 sample type changed".into())),
    };
    output.extend_from_slice(&sample_type.to_le_bytes())?;
    output.extend_from_slice(&(profile.bands.len() as u32).to_le_bytes())?;
    output.extend_from_slice(&u32::from(profile.nodata.is_some()).to_le_bytes())?;
    output.extend_from_slice(&profile.nodata.unwrap_or(0.0).to_bits().to_le_bytes())?;
    output.extend_from_slice(&u32::from(profile.rpc.is_some()).to_le_bytes())?;
    output.extend_from_slice(&0_u32.to_le_bytes())?;
    for band in &profile.bands {
        let color = match band.color_interpretation {
            ColorInterpretation::Gray => 1_u32,
            ColorInterpretation::Red => 2_u32,
            ColorInterpretation::Green => 3_u32,
            ColorInterpretation::Blue => 4_u32,
            ColorInterpretation::Alpha => 5_u32,
            ColorInterpretation::Undefined => 7_u32,
            _ => return Err(Error::Internal("validated JP2 band meaning changed".into())),
        };
        output.extend_from_slice(&color.to_le_bytes())?;
        output.extend_from_slice(&u32::from(band.extra_sample.is_some()).to_le_bytes())?;
        output.extend_from_slice(&u32::from(band.extra_sample.unwrap_or(0)).to_le_bytes())?;
        output.extend_from_slice(&u32::from(band.scale.is_some()).to_le_bytes())?;
        output.extend_from_slice(&band.scale.unwrap_or(0.0).to_bits().to_le_bytes())?;
        output.extend_from_slice(&u32::from(band.offset.is_some()).to_le_bytes())?;
        output.extend_from_slice(&band.offset.unwrap_or(0.0).to_bits().to_le_bytes())?;
    }
    if let Some(rpc) = profile.rpc.as_ref() {
        for value in rpc.geotiff_tag().expect("tag RPC") {
            output.extend_from_slice(&value.to_bits().to_le_bytes())?;
        }
    }
    Ok(output)
}

#[cfg(feature = "nvjpeg2k")]
fn verify_jp2_profile(path: &Path, profile: &RasterWriteProfile) -> Result<()> {
    let source = crate::Jpeg2000Source::open_metadata(path)?;
    let info = source.info();
    if info.width != profile.width
        || info.height != profile.height
        || info.components != profile.bands.len()
        || usize::from(info.precision) != profile.sample_type.size() * 8
        || info.container != crate::Jpeg2000ContainerKind::Jp2
        || source.metadata_authority()
            != if profile.transform.is_some() {
                crate::Jpeg2000MetadataAuthority::GeoJp2
            } else {
                crate::Jpeg2000MetadataAuthority::None
            }
    {
        return Err(Error::Internal(
            "reopened JP2 schema differs from the write profile".into(),
        ));
    }
    match (source.georeference(), profile.transform) {
        (None, None) => {}
        (Some(actual), Some(transform)) => {
            if actual.transform() != Some(transform)
                || actual.pixel_interpretation() != profile.pixel_interpretation
                || !same_optional_float(actual.nodata(), profile.nodata)
                || actual.rpc() != profile.rpc.as_ref()
                || !matches!((actual.crs(),profile.crs.as_ref()), (Some(a),Some(b)) if a.kind()==b.kind() && a.epsg()==b.epsg())
            {
                return Err(Error::Internal(
                    "reopened JP2 geospatial metadata differs from the write profile".into(),
                ));
            }
        }
        _ => {
            return Err(Error::Internal(
                "reopened JP2 georeference presence differs".into(),
            ))
        }
    }
    let owned = source
        .write_metadata()
        .ok_or_else(|| Error::Internal("reopened JP2 has no cugeo-raster metadata box".into()))?;
    if owned.sample_type != profile.sample_type
        || !same_optional_float(owned.nodata, profile.nodata)
        || owned.rpc.as_ref() != profile.rpc.as_ref()
        || owned.bands.len() != profile.bands.len()
    {
        return Err(Error::Internal(
            "reopened JP2 owned metadata differs from the write profile".into(),
        ));
    }
    for (actual, expected) in owned.bands.iter().zip(&profile.bands) {
        if actual.color_interpretation != expected.color_interpretation
            || actual.extra_sample != expected.extra_sample
            || !same_optional_float(actual.scale, expected.scale)
            || !same_optional_float(actual.offset, expected.offset)
        {
            return Err(Error::Internal(
                "reopened JP2 band metadata differs from the write profile".into(),
            ));
        }
    }
    verify_creation_metadata(profile, source.metadata())?;
    Ok(())
}

#[cfg(all(test, feature = "nvjpeg2k"))]
mod jp2_writer_tests {
    use super::*;
    use std::process::Command;

    #[test]
    #[ignore = "external GDAL/OpenJPEG oracle"]
    fn assembled_geojp2_reopens_with_exact_pixels_and_owned_metadata() {
        let source_pixels = vec![0_u8; 32 * 24];
        let source = unsafe {
            NativeRaster::from_raw(
                source_pixels.as_ptr(),
                source_pixels.len(),
                32,
                24,
                1,
                32,
                1,
                1,
                NativeSampleType::U8,
            )
            .unwrap()
        };
        let profile = RasterWriteProfile::new(
            RasterWriteDriver::Jp2,
            32,
            24,
            NativeSampleType::U8,
            vec![WriteBandMetadata::new(ColorInterpretation::Gray)
                .with_scale(0.5)
                .unwrap()
                .with_offset(1.0)
                .unwrap()],
        )
        .unwrap()
        .with_georeference(
            [590_590.0, 10.0, 0.0, 5_790_520.0, 0.0, -10.0],
            Crs::from_epsg(32631).unwrap(),
            PixelInterpretation::Area,
        )
        .unwrap()
        .with_nodata(255.0)
        .unwrap();
        let plan = RasterWritePlan::new(profile.clone(), &source).unwrap();
        let jp2 = assemble_jp2(
            &profile,
            &plan.geojp2_tiff().unwrap(),
            &encode_cugeo_raster_jp2_metadata(&profile).unwrap(),
            include_bytes!("../../tests/data/jpeg2000/raw_u8_c1.j2k"),
        )
        .unwrap();
        let base = std::env::temp_dir().join(format!(
            "cugeo-raster-jp2-container-oracle-{}",
            std::process::id()
        ));
        let path = base.with_extension("jp2");
        let raw = base.with_extension("bin");
        std::fs::write(&path, &*jp2).unwrap();
        verify_jp2_profile(&path, &profile).unwrap();

        let info = Command::new("gdalinfo")
            .args(["-json", path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            info.status.success(),
            "{}",
            String::from_utf8_lossy(&info.stderr)
        );
        let json = String::from_utf8(info.stdout).unwrap();
        assert!(json.contains("32631"));
        assert!(json.contains("590590.0"));

        let translated = Command::new("gdal_translate")
            .args([
                "-q",
                "-of",
                "ENVI",
                path.to_str().unwrap(),
                raw.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            translated.status.success(),
            "{}",
            String::from_utf8_lossy(&translated.stderr)
        );
        assert_eq!(
            std::fs::read(&raw).unwrap(),
            include_bytes!("../../tests/data/jpeg2000/raw_u8_c1.oracle.bip")
        );
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(raw);
        let _ = std::fs::remove_file(base.with_extension("hdr"));
        let _ = std::fs::remove_file(base.with_extension("bin.aux.xml"));
    }
}

#[cfg(all(test, feature = "nvjpeg2k"))]
mod jp2_resource_tests {
    use super::*;

    #[test]
    fn resource_control_admission_precedes_native_construction() {
        for records in [1, 3, 19] {
            let required = crate::MemoryResource::control_bytes(records).unwrap();
            for (capacity, accepts) in [(required - 1, false), (required, true)] {
                let gate = crate::MemoryAdmission::try_new(capacity, records).unwrap();
                let _scope = writer_session::AdmissionScope::enter(&gate);
                let result = HostDeviceInput::new(records);
                if accepts {
                    let input = result.unwrap();
                    assert!(input.resource.is_none());
                    assert!(input.pointer.is_null());
                    // The writer contract charges known owned controls before allocation.
                    assert_eq!(gate.info().unwrap().current_bytes, required);
                    drop(input);
                } else {
                    assert!(matches!(result, Err(Error::ResourceLimit(_))));
                }
                assert_eq!(gate.info().unwrap().current_bytes, 0);
            }
        }
    }
}
