// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn write_color_interpretation(value: u32) -> Result<ColorInterpretation> {
    match value {
        C_COLOR_UNKNOWN => Ok(ColorInterpretation::Unknown),
        C_COLOR_GRAY => Ok(ColorInterpretation::Gray),
        C_COLOR_RED => Ok(ColorInterpretation::Red),
        C_COLOR_GREEN => Ok(ColorInterpretation::Green),
        C_COLOR_BLUE => Ok(ColorInterpretation::Blue),
        C_COLOR_ALPHA => Ok(ColorInterpretation::Alpha),
        C_COLOR_PALETTE => Ok(ColorInterpretation::Palette),
        C_COLOR_UNDEFINED => Ok(ColorInterpretation::Undefined),
        value => Err(Error::InvalidArgument(format!(
            "unknown output color interpretation code {value}"
        ))),
    }
}

fn optional_write_f64(status: u32, value: f64, name: &str) -> Result<Option<f64>> {
    match status {
        C_METADATA_ABSENT => {
            if value.to_bits() != 0 {
                return Err(Error::InvalidArgument(format!(
                    "{name} value must be zero when absent"
                )));
            }
            Ok(None)
        }
        C_METADATA_PRESENT => Ok(Some(value)),
        C_METADATA_UNSUPPORTED => Err(Error::Unsupported(format!(
            "{name} cannot be marked unsupported in a write profile"
        ))),
        value => Err(Error::InvalidArgument(format!(
            "unknown {name} metadata status {value}"
        ))),
    }
}

unsafe fn write_band_metadata(
    value: &CWriteBandMetadataV1,
    retained: &mut crate::tiff::writer_session::WriterVec<MemoryAdmissionLease>,
) -> Result<WriteBandMetadata> {
    validate_v1_header(
        value.abi_size,
        std::mem::size_of::<CWriteBandMetadataV1>(),
        value.flags,
        "write_band_metadata_v1",
    )?;
    if value.reserved0 != 0 || value.reserved.iter().any(|reserved| *reserved != 0) {
        return Err(Error::InvalidArgument(
            "write_band_metadata_v1.reserved fields must be zero".into(),
        ));
    }
    let mut metadata =
        WriteBandMetadata::new(write_color_interpretation(value.color_interpretation)?);
    match value.extra_sample_status {
        C_METADATA_ABSENT => {
            if value.extra_sample != 0 {
                return Err(Error::InvalidArgument(
                    "extra_sample must be zero when absent".into(),
                ));
            }
        }
        C_METADATA_PRESENT => {
            metadata =
                metadata.with_extra_sample(u16::try_from(value.extra_sample).map_err(|_| {
                    Error::InvalidArgument("TIFF ExtraSamples value exceeds uint16".into())
                })?);
        }
        C_METADATA_UNSUPPORTED => {
            return Err(Error::Unsupported(
                "ExtraSamples cannot be marked unsupported in a write profile".into(),
            ))
        }
        status => {
            return Err(Error::InvalidArgument(format!(
                "unknown ExtraSamples metadata status {status}"
            )))
        }
    }
    if let Some(scale) = optional_write_f64(value.scale_status, value.scale, "band scale")? {
        metadata = metadata.with_scale(scale)?;
    }
    if let Some(offset) = optional_write_f64(value.offset_status, value.offset, "band offset")? {
        metadata = metadata.with_offset(offset)?;
    }
    for (unit, value) in [(false, value.description), (true, value.unit)] {
        if !value.is_null() {
            let value = CStr::from_ptr(value)
                .to_str()
                .map_err(|_| Error::InvalidArgument("writer band text is not UTF-8".into()))?;
            let value = crate::tiff::writer_session::writer_text(value)?.into_retained(retained)?;
            metadata = if unit {
                metadata.with_unit(value)
            } else {
                metadata.with_description(value)
            };
        }
    }
    Ok(metadata)
}

pub(super) unsafe fn raster_write_profile(
    value: *const CRasterWriteProfileV1,
    retained: &mut crate::tiff::writer_session::WriterVec<MemoryAdmissionLease>,
    crs_retained: &mut crate::tiff::writer_session::WriterVec<MemoryAdmissionLease>,
) -> Result<RasterWriteProfile> {
    let value = value
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("raster write profile is null".into()))?;
    validate_v1_header(
        value.abi_size,
        std::mem::size_of::<CRasterWriteProfileV1>(),
        value.flags,
        "raster_write_profile_v1",
    )?;
    if value.reserved0 != 0 {
        return Err(Error::InvalidArgument(
            "raster_write_profile_v1.reserved0 must be zero".into(),
        ));
    }
    validate_zero_reserved(&value.reserved, "raster_write_profile_v1")?;
    let driver = match value.driver {
        C_WRITE_DRIVER_GEOTIFF => RasterWriteDriver::GeoTiff,
        C_WRITE_DRIVER_COG => RasterWriteDriver::Cog,
        C_WRITE_DRIVER_JP2 => RasterWriteDriver::Jp2,
        driver => {
            return Err(Error::InvalidArgument(format!(
                "unknown raster write driver code {driver}"
            )))
        }
    };
    let width = usize::try_from(value.width)
        .map_err(|_| Error::InvalidArgument("write width exceeds size_t".into()))?;
    let height = usize::try_from(value.height)
        .map_err(|_| Error::InvalidArgument("write height exceeds size_t".into()))?;
    let band_count =
        checked_ffi_count::<CWriteBandMetadataV1>(value.band_count, "write band metadata count")?;
    let mut bands = crate::tiff::writer_session::writer_vec(band_count)?;
    for band in ffi_input_slice(value.band_metadata, band_count, "write band metadata")? {
        bands.push(write_band_metadata(band, retained)?)?;
    }
    let bands = bands.into_retained(retained)?;
    let mut profile = RasterWriteProfile::new(
        driver,
        width,
        height,
        c_native_sample_type(value.sample_type)?,
        bands,
    )?;
    if let Some(catalog) = value.metadata.as_ref() {
        let catalog = crate::io::catalog::GuardedCatalog::copy(catalog)?.finish(retained)?;
        profile = profile.with_metadata(catalog)?;
    }
    match value.transform_present {
        0 => {
            if value
                .transform
                .iter()
                .any(|coefficient| coefficient.to_bits() != 0)
                || !value.crs.is_null()
                || value.pixel_interpretation != C_PIXEL_ABSENT
            {
                return Err(Error::InvalidArgument(
                    "absent output transform requires zero CRS, EPSG, pixel interpretation, and coefficients".into(),
                ));
            }
        }
        1 => {
            let crs = if value.crs.is_null() {
                None
            } else {
                let definition = CStr::from_ptr(value.crs)
                    .to_str()
                    .map_err(|_| Error::InvalidArgument("output CRS is not UTF-8".into()))?;
                Some(Crs::scoped_from_definition(definition, crs_retained)?)
            };
            let pixel = match value.pixel_interpretation {
                C_PIXEL_ABSENT if crs.is_none() => None,
                C_PIXEL_AREA => Some(PixelInterpretation::Area),
                C_PIXEL_POINT => Some(PixelInterpretation::Point),
                pixel => {
                    return Err(Error::InvalidArgument(format!(
                        "output pixel interpretation code {pixel} is invalid"
                    )))
                }
            };
            profile = profile.with_creation_grid(Some(value.transform), crs, pixel)?;
        }
        present => {
            return Err(Error::InvalidArgument(format!(
                "transform_present must be zero or one, found {present}"
            )))
        }
    }
    if let Some(nodata) = optional_write_f64(value.nodata_status, value.nodata, "nodata")? {
        profile = profile.with_nodata(nodata)?;
    }
    let compression = match value.compression {
        C_COMPRESSION_NONE => RasterWriteCompression::None,
        C_COMPRESSION_LZW => RasterWriteCompression::Lzw,
        C_COMPRESSION_DEFLATE => RasterWriteCompression::Deflate,
        C_COMPRESSION_JPEG2000 => RasterWriteCompression::Jpeg2000Lossless,
        compression => {
            return Err(Error::Unsupported(format!(
                "output compression code {compression} is not supported"
            )))
        }
    };
    profile = profile.with_compression(compression);
    let block_width = usize::try_from(value.block_width)
        .map_err(|_| Error::InvalidArgument("write block width exceeds size_t".into()))?;
    let block_height = usize::try_from(value.block_height)
        .map_err(|_| Error::InvalidArgument("write block height exceeds size_t".into()))?;
    let rows_per_strip = usize::try_from(value.rows_per_strip)
        .map_err(|_| Error::InvalidArgument("rows per strip exceeds size_t".into()))?;
    let block_layout = match value.block_layout {
        C_BLOCK_STRIPS => {
            if block_width != 0 || block_height != 0 {
                return Err(Error::InvalidArgument(
                    "strip output requires zero block width and height".into(),
                ));
            }
            TiffWriteBlockLayout::Strips { rows_per_strip }
        }
        C_BLOCK_TILES => {
            if rows_per_strip != 0 {
                return Err(Error::InvalidArgument(
                    "tiled output requires zero rows_per_strip".into(),
                ));
            }
            TiffWriteBlockLayout::Tiles {
                width: block_width,
                height: block_height,
            }
        }
        layout => {
            return Err(Error::InvalidArgument(format!(
                "unknown output block layout code {layout}"
            )))
        }
    };
    profile = profile.with_block_layout(block_layout);
    profile = profile.with_tiff_variant(match value.tiff_variant {
        C_TIFF_WRITE_VARIANT_AUTO => TiffWriteVariant::Auto,
        C_TIFF_WRITE_VARIANT_CLASSIC => TiffWriteVariant::Classic,
        C_TIFF_WRITE_VARIANT_BIG => TiffWriteVariant::Big,
        variant => {
            return Err(Error::InvalidArgument(format!(
                "unknown TIFF output variant code {variant}"
            )))
        }
    });
    let rpc_count = checked_ffi_count::<f64>(value.rpc_coefficient_count, "RPC coefficient count")?;
    let rpc_values = ffi_input_slice(value.rpc_coefficients, rpc_count, "RPC coefficients")?;
    if !rpc_values.is_empty() {
        profile = profile.with_rpc(crate::RpcMetadata::from_geotiff_tag(rpc_values)?);
    }
    let overview_count =
        checked_ffi_count::<u64>(value.overview_factor_count, "overview factor count")?;
    let overview_values =
        ffi_input_slice(value.overview_factors, overview_count, "overview factors")?;
    if overview_values.is_empty() {
        if value.overview_resampling != 0 {
            return Err(Error::InvalidArgument(
                "overview_resampling must be zero when no overview factors are supplied".into(),
            ));
        }
    } else {
        let mut factors = crate::tiff::writer_session::writer_vec(overview_values.len())?;
        for &factor in overview_values {
            factors
                .push(usize::try_from(factor).map_err(|_| {
                    Error::ResourceLimit("overview factor exceeds size_t".into())
                })?)?;
        }
        let factors = factors.into_retained(retained)?;
        let resampling = match value.overview_resampling {
            C_OVERVIEW_RESAMPLING_NEAREST => OverviewResampling::Nearest,
            resampling => {
                return Err(Error::InvalidArgument(format!(
                    "unknown overview resampling code {resampling}"
                )))
            }
        };
        profile = profile.with_overviews(factors, resampling)?;
    }
    Ok(profile)
}

unsafe fn raster_write_plan_ref<'a>(plan: *const CRasterWritePlan) -> Result<&'a RasterWritePlan> {
    plan.as_ref()
        .map(|plan| &plan.plan)
        .ok_or_else(|| Error::InvalidArgument("raster write plan is null".into()))
}

pub(super) fn fill_raster_write_receipt(
    output: *mut CRasterWriteReceiptV1,
    receipt: &RasterWriteReceipt,
) -> Result<()> {
    unsafe {
        (*output).driver = match receipt.driver() {
            RasterWriteDriver::GeoTiff => C_WRITE_DRIVER_GEOTIFF,
            RasterWriteDriver::Cog => C_WRITE_DRIVER_COG,
            RasterWriteDriver::Jp2 => C_WRITE_DRIVER_JP2,
        };
        (*output).backend = match receipt.backend() {
            RasterWriteBackend::PortableHost => C_WRITE_BACKEND_PORTABLE_HOST,
            RasterWriteBackend::NvTiff => C_WRITE_BACKEND_NVTIFF,
            RasterWriteBackend::NvJpeg2000 => C_WRITE_BACKEND_NVJPEG2000,
        };
        (*output).tiff_variant = match receipt.variant() {
            TiffWriteVariant::Auto => C_TIFF_WRITE_VARIANT_AUTO,
            TiffWriteVariant::Classic => C_TIFF_WRITE_VARIANT_CLASSIC,
            TiffWriteVariant::Big => C_TIFF_WRITE_VARIANT_BIG,
        };
        (*output).compression = match receipt.compression() {
            RasterWriteCompression::None => C_COMPRESSION_NONE,
            RasterWriteCompression::Lzw => C_COMPRESSION_LZW,
            RasterWriteCompression::Deflate => C_COMPRESSION_DEFLATE,
            RasterWriteCompression::Jpeg2000Lossless => C_COMPRESSION_JPEG2000,
        };
        (*output).block_layout = match receipt.block_layout() {
            TiffWriteBlockLayout::Strips { .. } => C_BLOCK_STRIPS,
            TiffWriteBlockLayout::Tiles { .. } => C_BLOCK_TILES,
        };
        (*output).reopened = u32::from(receipt.reopened());
        (*output).atomically_published = u32::from(receipt.atomically_published());
        (*output).logical_bytes = receipt.logical_bytes() as u64;
        (*output).encoded_payload_bytes = receipt.encoded_payload_bytes();
        (*output).metadata_bytes = receipt.metadata_bytes();
        (*output).file_bytes = receipt.file_bytes();
        (*output).chunk_count = receipt.chunk_count() as u64;
        (*output).mask_payload_bytes = receipt.mask_payload_bytes();
        (*output).mask_chunk_count = receipt.mask_chunk_count() as u64;
        (*output).mask_device_to_host_bytes = receipt.mask_device_to_host_bytes();
        (*output).mask_completion_host_waits = receipt.mask_completion_host_waits();
        (*output).mask_resource_host_waits = receipt.mask_resource_host_waits();
        (*output).peak_host_staging_bytes = receipt.peak_host_staging_bytes() as u64;
        (*output).layout_conversion_bytes = receipt.layout_conversion_bytes() as u64;
        (*output).host_to_device_bytes = receipt.host_to_device_bytes();
        (*output).device_to_host_bytes = receipt.device_to_host_bytes();
        (*output).device_to_device_bytes = receipt.device_to_device_bytes();
        (*output).overview_count = receipt.overview_count() as u64;
        (*output).overview_resampling = match receipt.overview_resampling() {
            None => 0,
            Some(OverviewResampling::Nearest) => C_OVERVIEW_RESAMPLING_NEAREST,
        };
        let timings = receipt.timings();
        (*output).codec_setup_ns = timings.codec_setup_ns();
        (*output).codec_encode_ns = timings.codec_encode_ns();
        (*output).codec_finalize_ns = timings.codec_finalize_ns();
        (*output).encoded_write_ns = timings.encoded_write_ns();
        (*output).codec_cleanup_ns = timings.codec_cleanup_ns();
        (*output).staging_parse_ns = timings.staging_parse_ns();
        (*output).container_assembly_ns = timings.container_assembly_ns();
        (*output).file_sync_ns = timings.file_sync_ns();
        (*output).verification_ns = timings.verification_ns();
        (*output).publication_ns = timings.publication_ns();
        super::writer_session::fill_writer_budget(&mut (*output).budget, receipt.budget());
    }
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_raster_write_plan_create_v1(
    profile: *const CRasterWriteProfileV1,
    source: *const CNativeRasterV1,
    output: *mut *mut CRasterWritePlan,
    error: *mut CError,
) -> u32 {
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "raster write plan output is null".into(),
            ));
        }
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("write source raster is null".into()))?;
        let profile = raster_write_profile(
            profile,
            &mut crate::tiff::writer_session::WriterVec::empty(),
            &mut crate::tiff::writer_session::WriterVec::empty(),
        )?;
        let plan = match source.residency {
            C_RESIDENCY_HOST => {
                let source = native_raster(source)?;
                RasterWritePlan::new(profile, &source)?
            }
            C_RESIDENCY_CUDA_DEVICE => {
                let source = native_device_raster(source)?;
                RasterWritePlan::new_device(profile, &source)?
            }
            residency => {
                return Err(Error::Unsupported(format!(
                    "write source residency code {residency} is unsupported"
                )))
            }
        };
        *output = Box::into_raw(try_box(CRasterWritePlan { plan })?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_raster_write_plan_execute_v1(
    plan: *const CRasterWritePlan,
    path: *const c_char,
    source: *const CNativeRasterV1,
    backing_bytes: u64,
    stream: usize,
    receipt: *mut CRasterWriteReceiptV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(
            receipt,
            "raster_write_receipt_v1",
            |value: &CRasterWriteReceiptV1| {
                value.backend == 0 && value.reserved.iter().all(|reserved| *reserved == 0)
            },
        )?;
        if path.is_null() {
            return Err(Error::InvalidArgument("raster write path is null".into()));
        }
        let path = CStr::from_ptr(path)
            .to_str()
            .map_err(|_| Error::InvalidArgument("raster write path is not UTF-8".into()))?;
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("write source raster is null".into()))?;
        let completed = match source.residency {
            C_RESIDENCY_HOST => {
                if stream != 0 {
                    return Err(Error::InvalidArgument(
                        "host raster writing requires a zero CUDA stream".into(),
                    ));
                }
                let source = native_raster(source)?;
                raster_write_plan_ref(plan)?.write(
                    path,
                    &source,
                    usize::try_from(backing_bytes)
                        .map_err(|_| Error::Buffer("source backing exceeds size_t".into()))?,
                )?
            }
            C_RESIDENCY_CUDA_DEVICE => {
                let source = native_device_raster(source)?;
                raster_write_plan_ref(plan)?.write_device(
                    path,
                    &source,
                    usize::try_from(backing_bytes)
                        .map_err(|_| Error::Buffer("source backing exceeds size_t".into()))?,
                    stream,
                )?
            }
            residency => {
                return Err(Error::Unsupported(format!(
                    "write source residency code {residency} is unsupported"
                )))
            }
        };
        fill_raster_write_receipt(receipt, &completed)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_raster_write_plan_close_v1(
    plan: *mut *mut CRasterWritePlan,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let slot = plan
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("raster write plan owner slot is null".into()))?;
        if !slot.is_null() {
            release_boxed(*slot);
            *slot = ptr::null_mut();
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_raster_write_plan_release_v1(plan: *mut CRasterWritePlan) {
    release_boxed(plan);
}
