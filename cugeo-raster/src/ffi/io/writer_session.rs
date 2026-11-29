// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::tiff::writer_session::{writer_vec, writer_workspace, AdmissionScope};
use crate::{RasterWriteOption, RasterWriteSession, RasterWriteValue};
use std::path::Path;

unsafe fn text<'a>(value: *const c_char) -> Result<&'a str> {
    if value.is_null() {
        return Err(Error::InvalidArgument("writer text is null".into()));
    }
    CStr::from_ptr(value)
        .to_str()
        .map_err(|_| Error::InvalidArgument("writer text is not UTF-8".into()))
}

unsafe fn session_ref<'a>(value: *const CWriterSession) -> Result<&'a CWriterSession> {
    let value = value
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("writer session is null".into()))?;
    crate::process_affinity::require_creator_process(value.creator_pid, "writer session")?;
    Ok(value)
}

unsafe fn session_mut<'a>(value: *mut CWriterSession) -> Result<&'a mut CWriterSession> {
    session_ref(value)?;
    Ok(&mut *value)
}

fn retained_call(error: *mut CError, function: impl FnOnce() -> Result<u32>) -> u32 {
    let mut status = 0;
    let outer = call(error, || {
        status = function()?;
        Ok(())
    });
    if outer == 0 {
        status
    } else {
        outer
    }
}

unsafe fn creation_value<'a>(value: &CWriterValue) -> Result<RasterWriteValue<'a>> {
    if value.reserved != 0 {
        return Err(Error::InvalidArgument(
            "writer value reserved field is nonzero".into(),
        ));
    }
    let valid = match value.kind {
        0 => value.integer == 0 && value.number.to_bits() == 0 && value.text.is_null(),
        1 => matches!(value.integer, 0 | 1) && value.number.to_bits() == 0 && value.text.is_null(),
        2 => value.number.to_bits() == 0 && value.text.is_null(),
        3 => value.integer == 0 && value.text.is_null(),
        4 => value.integer == 0 && value.number.to_bits() == 0 && !value.text.is_null(),
        _ => false,
    };
    if !valid {
        return Err(Error::InvalidArgument(
            "invalid writer primitive value payload".into(),
        ));
    }
    Ok(match value.kind {
        0 => RasterWriteValue::None,
        1 => RasterWriteValue::Boolean(value.integer != 0),
        2 => RasterWriteValue::Integer(value.integer),
        3 => RasterWriteValue::Number(value.number),
        4 => RasterWriteValue::Text(text(value.text)?),
        _ => unreachable!(),
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_normalize_driver(
    name: *const c_char,
    driver: *mut u32,
    error: *mut CError,
) -> u32 {
    if let Some(driver) = driver.as_mut() {
        *driver = 0;
    }
    call(error, || {
        let driver = driver
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("writer driver output is null".into()))?;
        *driver = match RasterWriteDriver::from_name(Some(text(name)?))? {
            RasterWriteDriver::GeoTiff => C_WRITE_DRIVER_GEOTIFF,
            RasterWriteDriver::Cog => C_WRITE_DRIVER_COG,
            RasterWriteDriver::Jp2 => C_WRITE_DRIVER_JP2,
        };
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_device_facts(
    pointer: u64,
    base: *mut u64,
    backing_bytes: *mut u64,
    device: *mut i32,
    available_bytes: *mut u64,
    error: *mut CError,
) -> u32 {
    if let Some(base) = base.as_mut() {
        *base = 0;
    }
    if let Some(backing) = backing_bytes.as_mut() {
        *backing = 0;
    }
    if let Some(device) = device.as_mut() {
        *device = -1;
    }
    if let Some(available) = available_bytes.as_mut() {
        *available = 0;
    }
    call(error, || {
        if base.is_null()
            || backing_bytes.is_null()
            || device.is_null()
            || available_bytes.is_null()
        {
            return Err(Error::InvalidArgument(
                "writer allocation-fact output is null".into(),
            ));
        }
        let pointer = usize::try_from(pointer)
            .map_err(|_| Error::InvalidArgument("CUDA pointer exceeds size_t".into()))?;
        #[cfg(feature = "cuda")]
        {
            let context = crate::cuda::current_context()?;
            let facts = crate::cuda::device_allocation_facts(context, pointer)?;
            *base = facts.base as u64;
            *backing_bytes = facts.bytes as u64;
            *device = facts.device;
            *available_bytes = facts.available_bytes as u64;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = pointer;
            Err(Error::CudaUnavailable(
                "CUDA allocation facts require the cuda feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_create(
    path: *const c_char,
    profile: *const CRasterWriteProfileV1,
    creation: *const CWriterOption,
    creation_count: u64,
    options: *const CWriterSessionOptions,
    output: *mut *mut CWriterSession,
    error: *mut CError,
) -> u32 {
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument("writer output is null".into()));
        }
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("writer options are null".into()))?;
        validate_v1_header(
            options.abi_size,
            std::mem::size_of::<CWriterSessionOptions>(),
            options.flags,
            "writer_session_options",
        )?;
        validate_zero_reserved(&options.reserved, "writer_session_options")?;
        if !profile.is_null() && (!creation.is_null() || creation_count != 0) {
            return Err(Error::InvalidArgument(
                "typed writer profile conflicts with creation options".into(),
            ));
        }
        let path = Path::new(text(path)?);
        let admission = if let Some(owner) = options.admission.as_ref() {
            owner.owner.admission.clone()
        } else {
            let count = checked_ffi_count::<CWriterOption>(creation_count, "writer option count")?;
            let values = if let Some(profile) = profile.as_ref() {
                profile
                    .band_count
                    .checked_add(profile.overview_factor_count)
                    .ok_or_else(|| {
                        Error::ResourceLimit("writer creation extent overflows".into())
                    })?
            } else {
                ffi_input_slice(creation, count, "writer options")?
                    .iter()
                    .try_fold(0u64, |count, row| {
                        count.checked_add(row.value_count).ok_or_else(|| {
                            Error::ResourceLimit("writer creation value extent overflows".into())
                        })
                    })?
            };
            RasterWriteSession::automatic_admission_for_values(
                usize::try_from(values).map_err(|_| {
                    Error::ResourceLimit("writer creation extent exceeds size_t".into())
                })?,
                0,
            )?
        };
        let _scope = AdmissionScope::enter(&admission);
        let mut retained = writer_vec(0)?;
        let mut crs_retained = writer_vec(0)?;
        let profile = if profile.is_null() {
            let count = checked_ffi_count::<CWriterOption>(creation_count, "writer option count")?;
            let rows = ffi_input_slice(creation, count, "writer options")?;
            let mut data = writer_vec(rows.len())?;
            for row in rows {
                let count =
                    checked_ffi_count::<CWriterValue>(row.value_count, "writer value count")?;
                let mut values = writer_vec(count)?;
                for value in ffi_input_slice(row.values, count, "writer values")? {
                    values.push(creation_value(value)?)?;
                }
                data.push(values)?;
            }
            let mut values = writer_vec(rows.len())?;
            for (row, data) in rows.iter().zip(data.iter()) {
                values.push(RasterWriteOption {
                    key: text(row.key)?,
                    values: data,
                })?;
            }
            RasterWriteProfile::parse_options(&values, &mut retained, &mut crs_retained)?
        } else {
            super::write::raster_write_profile(profile, &mut retained, &mut crs_retained)?
        };
        let requested = usize::try_from(options.staging_buffer_bytes)
            .map_err(|_| Error::ResourceLimit("writer staging capacity exceeds size_t".into()))?;
        let buffer = if requested == 0 {
            let width = match profile.block_layout() {
                TiffWriteBlockLayout::Strips { .. } => profile.width(),
                TiffWriteBlockLayout::Tiles { width, .. } => width,
            };
            width
                .checked_mul(profile.bands().len())
                .and_then(|n| n.checked_mul(profile.sample_type().size()))
                .and_then(|n| n.checked_add(7))
                .map(|n| n / 8 * 8)
                .ok_or_else(|| Error::ResourceLimit("writer staging row extent overflows".into()))?
                .max(8)
        } else {
            requested
        };
        let session = RasterWriteSession::create_retained(
            profile,
            path,
            admission,
            buffer,
            retained,
            crs_retained,
        )?;
        let handle_bytes = std::mem::size_of::<CWriterSession>()
            .checked_sub(std::mem::size_of::<RasterWriteSession>())
            .ok_or_else(|| Error::ResourceLimit("writer handle extent overflows".into()))?;
        let lease = writer_workspace(handle_bytes)?;
        *output = Box::into_raw(try_box(CWriterSession {
            session,
            creator_pid: std::process::id(),
            _handle_lease: lease,
        })?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_write(
    session: *mut CWriterSession,
    source: *const CNativeRasterV1,
    backing_bytes: u64,
    stream: usize,
    error: *mut CError,
) -> u32 {
    retained_call(error, || {
        let session = &mut session_mut(session)?.session;
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("writer source is null".into()))?;
        let backing = usize::try_from(backing_bytes)
            .map_err(|_| Error::ResourceLimit("source backing exceeds size_t".into()))?;
        let result = match source.residency {
            C_RESIDENCY_HOST => {
                if stream != 0 {
                    return Err(Error::InvalidArgument(
                        "host mutation requires a zero CUDA stream".into(),
                    ));
                }
                session.write_full(&native_raster(source)?, backing)
            }
            C_RESIDENCY_CUDA_DEVICE => {
                session.write_device_full(&native_device_raster(source)?, backing, stream)
            }
            _ => {
                return Err(Error::Unsupported(
                    "unsupported meaning: writer source residency".into(),
                ))
            }
        };
        Ok(match result {
            Ok(()) => 0,
            Err(value) => write_error(error, value),
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_write_mask(
    session: *mut CWriterSession,
    source: *const CNativeRasterV1,
    backing_bytes: u64,
    window: *const CReadGeometryRequest,
    stream: usize,
    error: *mut CError,
) -> u32 {
    retained_call(error, || {
        let session = &mut session_mut(session)?.session;
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("writer mask source is null".into()))?;
        let backing = usize::try_from(backing_bytes)
            .map_err(|_| Error::ResourceLimit("mask backing exceeds size_t".into()))?;
        let window = if window.is_null() {
            None
        } else {
            Some(writer_window_request(window, session.profile())?)
        };
        let result = match source.residency {
            C_RESIDENCY_HOST => {
                if stream != 0 {
                    return Err(Error::InvalidArgument(
                        "host mask mutation requires a zero CUDA stream".into(),
                    ));
                }
                session.write_mask(&native_raster(source)?, backing, window)
            }
            C_RESIDENCY_CUDA_DEVICE => {
                session.write_device_mask(&native_device_raster(source)?, backing, window, stream)
            }
            _ => {
                return Err(Error::Unsupported(
                    "unsupported meaning: mask source residency".into(),
                ))
            }
        };
        Ok(match result {
            Ok(()) => 0,
            Err(value) => write_error(error, value),
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_close(
    session: *mut CWriterSession,
    error: *mut CError,
) -> u32 {
    retained_call(error, || {
        Ok(match session_mut(session)?.session.close() {
            Ok(_) => 0,
            Err(value) => write_error(error, value),
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_abort(
    session: *mut CWriterSession,
    error: *mut CError,
) -> u32 {
    call(error, || {
        session_mut(session)?.session.abort();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_release(session: *mut CWriterSession) {
    let _ = contain_panic(|| {
        if let Some(owner) = session.as_ref() {
            if crate::process_affinity::require_creator_process(owner.creator_pid, "writer session")
                .is_ok()
            {
                release_boxed(session);
            }
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_get_receipt(
    session: *const CWriterSession,
    output: *mut CRasterWriteReceiptV1,
    present: *mut u32,
    error: *mut CError,
) -> u32 {
    if let Some(present) = present.as_mut() {
        *present = 0;
    }
    call(error, || {
        if present.is_null() {
            return Err(Error::InvalidArgument(
                "receipt presence output is null".into(),
            ));
        }
        initialize_versioned_output(
            output,
            "raster_write_receipt_v1",
            |value: &CRasterWriteReceiptV1| value.reserved.iter().all(|n| *n == 0),
        )?;
        if let Some(receipt) = session_ref(session)?.session.receipt() {
            super::write::fill_raster_write_receipt(output, receipt)?;
            *present = 1;
        }
        Ok(())
    })
}

pub(super) unsafe fn fill_writer_budget(
    output: *mut CWriterBudget,
    budget: &crate::RasterWriteBudget,
) {
    (*output).abi_size = std::mem::size_of::<CWriterBudget>() as u32;
    (*output).flags = 0;
    (*output).resource_capacity_bytes = budget.resource_capacity_bytes as u64;
    (*output).resource_record_capacity = budget.resource_record_capacity as u64;
    (*output).admission_control_known_bytes = budget.admission_control_known_bytes as u64;
    (*output).admission_peak_bytes = budget.admission_peak_bytes as u64;
    (*output).codec_workspace_reservation_peak_bytes =
        budget.codec_workspace_reservation_peak_bytes as u64;
    (*output).codec_stack_record_peak_bytes = budget.codec_stack_record_peak_bytes as u64;
    (*output).backend_resource_control_peak_bytes =
        budget.backend_resource_control_peak_bytes as u64;
    (*output).backend_device_capacity_bytes = budget.backend_device_capacity_bytes as u64;
    (*output).backend_device_peak_bytes = budget.backend_device_peak_bytes as u64;
    (*output).borrowed_host_backing_peak_bytes = budget.borrowed_host_backing_peak_bytes as u64;
    (*output).borrowed_device_backing_peak_bytes = budget.borrowed_device_backing_peak_bytes as u64;
    (*output).sample_disk_bytes = budget.sample_disk_bytes;
    (*output).sample_allocated_bytes = budget.sample_allocated_bytes;
    (*output).mask_disk_bytes = budget.mask_disk_bytes;
    (*output).mask_allocated_bytes = budget.mask_allocated_bytes;
    (*output).mask_resource_control_peak_bytes = budget.mask_resource_control_peak_bytes as u64;
    (*output).mask_device_capacity_bytes = budget.mask_device_capacity_bytes as u64;
    (*output).mask_pinned_capacity_bytes = budget.mask_pinned_capacity_bytes as u64;
    (*output).output_disk_available = u32::from(budget.output_disk_bytes.is_some());
    (*output).encoded_spool_available = u32::from(budget.encoded_spool_bytes.is_some());
    (*output).output_disk_bytes = budget.output_disk_bytes.unwrap_or(0);
    (*output).output_allocated_bytes = budget.output_allocated_bytes.unwrap_or(0);
    (*output).encoded_spool_bytes = budget.encoded_spool_bytes.unwrap_or(0);
    (*output).encoded_spool_allocated_bytes = budget.encoded_spool_allocated_bytes.unwrap_or(0);
    (*output).reserved = [0; 4];
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_get_budget(
    session: *const CWriterSession,
    output: *mut CWriterBudget,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "writer_budget", |value: &CWriterBudget| {
            value.reserved.iter().all(|n| *n == 0)
        })?;
        fill_writer_budget(output, &session_ref(session)?.session.budget()?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_get_profile(
    session: *const CWriterSession,
    output: *mut CWriterProfileInfo,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(
            output,
            "writer_profile_info",
            |value: &CWriterProfileInfo| value.reserved.iter().all(|n| *n == 0),
        )?;
        let session = &session_ref(session)?.session;
        let profile = session.profile();
        (*output).driver = match profile.driver() {
            RasterWriteDriver::GeoTiff => C_WRITE_DRIVER_GEOTIFF,
            RasterWriteDriver::Cog => C_WRITE_DRIVER_COG,
            RasterWriteDriver::Jp2 => C_WRITE_DRIVER_JP2,
        };
        (*output).sample_type = native_sample_type(Some(profile.sample_type()).into());
        (*output).width = profile.width() as u64;
        (*output).height = profile.height() as u64;
        (*output).band_count = profile.bands().len() as u64;
        (*output).is_open = u32::from(session.is_open());
        (*output).transform_present = u32::from(profile.transform().is_some());
        (*output).transform = profile.transform().unwrap_or([0.; 6]);
        (*output).crs_kind = profile
            .crs()
            .map(|crs| c_crs_kind(crs.kind()))
            .unwrap_or(C_CRS_NONE);
        (*output).epsg = profile.crs().and_then(Crs::epsg).unwrap_or(0);
        (*output).pixel_interpretation = c_pixel_interpretation(profile.pixel_interpretation());
        (*output).nodata_status = if profile.nodata().is_some() {
            C_METADATA_PRESENT
        } else {
            C_METADATA_ABSENT
        };
        (*output).nodata = profile.nodata().unwrap_or(0.);
        (*output).compression = match profile.compression() {
            RasterWriteCompression::None => C_COMPRESSION_NONE,
            RasterWriteCompression::Lzw => C_COMPRESSION_LZW,
            RasterWriteCompression::Deflate => C_COMPRESSION_DEFLATE,
            RasterWriteCompression::Jpeg2000Lossless => C_COMPRESSION_JPEG2000,
        };
        match profile.block_layout() {
            TiffWriteBlockLayout::Strips { rows_per_strip } => {
                (*output).block_layout = C_BLOCK_STRIPS;
                (*output).block_width = profile.width() as u64;
                (*output).block_height = rows_per_strip as u64;
                (*output).rows_per_strip = rows_per_strip as u64;
            }
            TiffWriteBlockLayout::Tiles { width, height } => {
                (*output).block_layout = C_BLOCK_TILES;
                (*output).block_width = width as u64;
                (*output).block_height = height as u64;
            }
        }
        (*output).tiff_variant = match profile.tiff_variant() {
            TiffWriteVariant::Auto => C_TIFF_WRITE_VARIANT_AUTO,
            TiffWriteVariant::Classic => C_TIFF_WRITE_VARIANT_CLASSIC,
            TiffWriteVariant::Big => C_TIFF_WRITE_VARIANT_BIG,
        };
        (*output).overview_resampling = match profile.overview_resampling() {
            None => 0,
            Some(OverviewResampling::Nearest) => C_OVERVIEW_RESAMPLING_NEAREST,
        };
        (*output).overview_factor_count = profile.overview_factors().len() as u64;
        (*output).rpc_coefficient_count = profile
            .rpc()
            .map_or(0, |rpc| rpc.geotiff_tag().expect("tag RPC").len() as u64);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_get_band(
    session: *const CWriterSession,
    index: u64,
    output: *mut CWriteBandMetadataV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(
            output,
            "write_band_metadata_v1",
            |value: &CWriteBandMetadataV1| {
                value.reserved0 == 0 && value.reserved.iter().all(|n| *n == 0)
            },
        )?;
        let band = session_ref(session)?
            .session
            .profile()
            .bands()
            .get(
                usize::try_from(index)
                    .map_err(|_| Error::InvalidArgument("writer band exceeds size_t".into()))?,
            )
            .ok_or_else(|| Error::InvalidArgument("writer band index is out of range".into()))?;
        (*output).color_interpretation = c_color_interpretation(band.color_interpretation());
        (*output).extra_sample_status = if band.extra_sample().is_some() {
            C_METADATA_PRESENT
        } else {
            C_METADATA_ABSENT
        };
        (*output).extra_sample = u32::from(band.extra_sample().unwrap_or(0));
        (*output).scale_status = if band.scale().is_some() {
            C_METADATA_PRESENT
        } else {
            C_METADATA_ABSENT
        };
        (*output).offset_status = if band.offset().is_some() {
            C_METADATA_PRESENT
        } else {
            C_METADATA_ABSENT
        };
        (*output).scale = band.scale().unwrap_or(0.);
        (*output).offset = band.offset().unwrap_or(0.);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_get_overviews(
    session: *const CWriterSession,
    buffer: *mut u64,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if let Some(required) = required.as_mut() {
        *required = 0;
    }
    call(error, || {
        if required.is_null() {
            return Err(Error::InvalidArgument(
                "overview required count is null".into(),
            ));
        }
        let values = session_ref(session)?.session.profile().overview_factors();
        *required = values.len();
        if buffer.is_null() {
            return if capacity == 0 {
                Ok(())
            } else {
                Err(Error::InvalidArgument(
                    "overview buffer is null with capacity".into(),
                ))
            };
        }
        if capacity < values.len() {
            return Err(Error::Buffer(
                "overview output capacity is too small".into(),
            ));
        }
        for (index, value) in values.iter().enumerate() {
            buffer.add(index).write(*value as u64);
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_get_rpc(
    session: *const CWriterSession,
    buffer: *mut f64,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if let Some(required) = required.as_mut() {
        *required = 0;
    }
    call(error, || {
        let values = session_ref(session)?
            .session
            .profile()
            .rpc()
            .map(|rpc| rpc.geotiff_tag().expect("tag RPC").as_slice())
            .unwrap_or(&[]);
        copy_query_slice(
            values,
            buffer,
            capacity,
            required,
            "writer RPC coefficients",
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_preflight_device(
    session: *const CWriterSession,
    error: *mut CError,
) -> u32 {
    call(error, || session_ref(session)?.session.preflight_device())
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_preflight_bands(
    session: *const CWriterSession,
    indexes: *const u64,
    count: u64,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let count = checked_ffi_count::<u64>(count, "writer index count")?;
        session_ref(session)?
            .session
            .preflight_bands(ffi_input_slice(indexes, count, "writer indexes")?)
    })
}

unsafe fn writer_window_request(
    request: *const CReadGeometryRequest,
    profile: &crate::RasterWriteProfile,
) -> Result<[f64; 4]> {
    let request = request
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("writer geometry request is null".into()))?;
    validate_v1_header(
        request.abi_size,
        std::mem::size_of::<CReadGeometryRequest>(),
        request.flags,
        "read_geometry_request",
    )?;
    validate_zero_reserved(&request.reserved, "read_geometry_request")?;
    if request.image_width != profile.width() || request.image_height != profile.height() {
        return Err(Error::InvalidArgument(
            "writer geometry image differs from creation".into(),
        ));
    }
    if request.boundless > 1
        || request.has_fill_value > 1
        || request.has_fill_value == 0 && request.fill_value.to_bits() != 0
    {
        return Err(Error::InvalidArgument(
            "invalid writer geometry flags or unused fill".into(),
        ));
    }
    if request.boundless != 0
        || request.has_fill_value != 0
        || request.output_width != 0
        || request.output_height != 0
    {
        return Err(Error::Unsupported(
            "unsupported meaning: boundless/fill/resizing writer geometry".into(),
        ));
    }
    Ok(request.window)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_preflight_window(
    session: *const CWriterSession,
    request: *const CReadGeometryRequest,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let session = &session_ref(session)?.session;
        let window = writer_window_request(request, session.profile())?;
        session.preflight_window(window)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_writer_session_get_metadata(
    session: *const CWriterSession,
    output: *mut *mut crate::io::catalog::OwnedCatalog,
    error: *mut CError,
) -> u32 {
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "writer metadata output is null".into(),
            ));
        }
        let profile = session_ref(session)?.session.profile();
        let mut catalog = match profile.metadata() {
            Some(value) => crate::io::catalog::GuardedCatalog::copy(value)?,
            None => crate::io::catalog::GuardedCatalog::new(profile.bands().len())?,
        };
        if let Some(rpc) = profile.rpc() {
            rpc.catalog(&mut catalog)?;
        }
        for (index, band) in profile.bands().iter().enumerate() {
            for (unit, value) in [(false, band.description()), (true, band.unit())] {
                if let Some(value) = value {
                    catalog.band_text(
                        index,
                        unit,
                        MetadataValue::Present(crate::tiff::writer_session::writer_text(value)?),
                    )?;
                }
            }
        }
        *output = Box::into_raw(try_box(catalog.into_owned()?)?);
        Ok(())
    })
}
