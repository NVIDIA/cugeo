// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) unsafe fn sensor_model_ref<'a>(
    model: *const SensorModelHandle,
) -> Result<&'a SensorModelHandle> {
    model
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("sensor model is null".into()))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sensor_model_create_rpc(
    descriptor: *const CRpcModelV1,
    correction: *const f64,
    output: *mut *mut SensorModelHandle,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output sensor-model pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        let descriptor = descriptor
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("RPC model descriptor is null".into()))?;
        abi(
            descriptor.abi_size,
            std::mem::size_of::<CRpcModelV1>(),
            "rpc_model",
        )?;
        if descriptor.flags & !1 != 0 {
            return Err(Error::InvalidArgument(format!(
                "RPC model flags contain unknown bits: 0x{:08x}",
                descriptor.flags
            )));
        }
        if descriptor.reserved.iter().any(|value| *value != 0) {
            return Err(Error::InvalidArgument(
                "RPC model reserved fields must be zero".into(),
            ));
        }
        let model = if descriptor.flags & 1 != 0 {
            crate::RpcMetadata::from_geotiff_tag(&descriptor.values)?.model()?
        } else {
            RpcModel::from_geotiff_tag(&descriptor.values)?
        };
        let correction = super::rpc_points_abi::image_correction(correction)?;
        *output = Box::into_raw(Box::new(SensorModelHandle::corrected_rpc(
            model, correction,
        )));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sensor_model_release(model: *mut SensorModelHandle) {
    release_boxed(model);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sensor_model_rpc_values(
    model: *const SensorModelHandle,
    values: *mut f64,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    call(error, || {
        let tag = sensor_model_ref(model)?.rpc_geotiff_tag()?;
        copy_query_slice(tag, values, capacity, required, "RPC values")
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sensor_model_close_v1(
    model: *mut *mut SensorModelHandle,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        model,
        error,
        "sensor model handle pointer is null",
        cugeo_raster_sensor_model_release,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sensor_model_explain(
    model: *const SensorModelHandle,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if let Some(required) = required.as_mut() {
        *required = 0;
    }
    if capacity != 0 {
        if let Some(first) = buffer.as_mut() {
            *first = 0;
        }
    }
    call(error, || {
        let receipt = sensor_model_ref(model)?.explain();
        let explanation = format!(
            concat!(
                "{{\"schema_version\":1,\"kind\":\"{}\",",
                "\"coefficient_count\":{},\"has_explicit_footprint\":{},",
                "\"input_order\":[\"longitude\",\"latitude\",\"height\"],",
                "\"output_coordinates\":\"pixel-corner\",\"image_correction\":{:?}}}"
            ),
            receipt.kind().name(),
            receipt.coefficient_count(),
            receipt.has_explicit_footprint(),
            sensor_model_ref(model)?.rpc_correction().parameters(),
        );
        write_string(&explanation, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sensor_model_ground_to_pixel(
    model: *const SensorModelHandle,
    longitude: f64,
    latitude: f64,
    height: f64,
    sample: *mut f64,
    line: *mut f64,
    result: *mut u32,
    error: *mut CError,
) -> u32 {
    if let Some(sample) = sample.as_mut() {
        *sample = f64::NAN;
    }
    if let Some(line) = line.as_mut() {
        *line = f64::NAN;
    }
    if let Some(result) = result.as_mut() {
        *result = CSensorResult::NumericalFailure as u32;
    }
    call(error, || {
        if sample.is_null() || line.is_null() || result.is_null() {
            return Err(Error::InvalidArgument(
                "sensor sample, line, and result output pointers must be non-null".into(),
            ));
        }
        match sensor_model_ref(model)?.ground_to_pixel(longitude, latitude, height) {
            SensorResult::Pixel {
                sample: output_sample,
                line: output_line,
            } => {
                *sample = output_sample;
                *line = output_line;
                *result = CSensorResult::Success as u32;
            }
            SensorResult::OutsideFootprint => {
                *result = CSensorResult::OutsideFootprint as u32;
            }
            SensorResult::NumericalFailure => {
                *result = CSensorResult::NumericalFailure as u32;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_plan_create(
    options: *const CWarpOptions,
    output: *mut *mut Arc<AffinePlan>,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument("output plan pointer is null".into()));
        }
        *output = ptr::null_mut();
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("plan options are null".into()))?;
        abi(
            options.abi_size,
            std::mem::size_of::<CWarpOptions>(),
            "options",
        )?;
        if options.reserved != 0 || options.has_source_nodata > 1 {
            return Err(Error::InvalidArgument(
                "reserved must be zero and has_source_nodata must be zero or one".into(),
            ));
        }
        let plan = AffinePlan::new(
            options.source_width,
            options.source_height,
            options.destination_width,
            options.destination_height,
            options.bands,
            DataType::from_u32(options.dtype)?,
            options.destination_to_source,
            WarpOptions {
                nodata_policy: crate::warp::NodataPolicy::from_u32(options.nodata_policy)?,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::from_u32(
                    options.invalid_output_policy,
                )?,
                interpolation: Interpolation::from_u32(options.interpolation)?,
                source_nodata: (options.has_source_nodata == 1).then_some(options.source_nodata),
                output_fill: options.output_fill,
            },
        )?;
        *output = Box::into_raw(Box::new(Arc::new(plan)));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_plan_release(plan: *mut Arc<AffinePlan>) {
    release_boxed(plan);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_plan_close_v1(
    plan: *mut *mut Arc<AffinePlan>,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        plan,
        error,
        "affine plan handle pointer is null",
        cugeo_raster_plan_release,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_plan_explain(
    plan: *const Arc<AffinePlan>,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        write_string(&plan_ref(plan)?.explain_json(), buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_plan_tiles(
    plan: *const Arc<AffinePlan>,
    preferred_width: usize,
    preferred_height: usize,
    device_budget_bytes: usize,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let schedule = plan_ref(plan)?
            .tile_schedule((preferred_width, preferred_height), device_budget_bytes)?;
        write_string(&schedule.explain_json(), buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_warp_host(
    plan: *const Arc<AffinePlan>,
    io: *const CWarpIo,
    error: *mut CError,
) -> u32 {
    call(error, || warp_host_ffi(plan, io).map(|_| ()))
}

unsafe fn warp_host_ffi(
    plan: *const Arc<AffinePlan>,
    io: *const CWarpIo,
) -> Result<ComputeReceipt> {
    let plan = plan_ref(plan)?;
    let io = io
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("warp IO is null".into()))?;
    abi(io.abi_size, std::mem::size_of::<CWarpIo>(), "io")?;
    if io.reserved != 0 {
        return Err(Error::InvalidArgument("io.reserved must be zero".into()));
    }
    let source = raster_ref(&io.source)?;
    let destination = raster_mut(&io.destination)?;
    let source_validity = optional_slice(
        io.source_validity,
        io.source_validity_bytes,
        "source validity",
    )?;
    let destination_validity = optional_slice_mut(
        io.destination_validity,
        io.destination_validity_bytes,
        "destination validity",
    )?;
    if io.status.is_null() {
        return Err(Error::Buffer("status pointer is null".into()));
    }
    let pixel_count = io
        .destination
        .width
        .checked_mul(io.destination.height)
        .ok_or_else(|| Error::Buffer("status length overflows size_t".into()))?;
    if io.status_bytes < pixel_count {
        return Err(Error::Buffer("status buffer is too small".into()));
    }
    let mut status = vec![PixelStatus::Valid; pixel_count];
    let mut receipt = plan.warp_host_with_receipt(
        source,
        destination,
        source_validity,
        destination_validity,
        &mut status,
        (io.destination_x, io.destination_y),
    )?;
    for (index, value) in status.into_iter().enumerate() {
        *io.status.add(index) = value as u8;
    }
    add_ffi_allocation(&mut receipt, pixel_count)?;
    Ok(receipt)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_warp_host_with_receipt_v1(
    plan: *const Arc<AffinePlan>,
    io: *const CWarpIo,
    receipt: *mut CComputeReceiptV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        validate_compute_receipt_output(receipt)?;
        let value = warp_host_ffi(plan, io)?;
        *receipt = compute_receipt_value(&value);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_parse_gdal_field(
    key: *const c_char,
    text: *const c_char,
    buffer: *mut f64,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    initialize_query_buffer(buffer, capacity);
    call(error, || {
        if key.is_null() || text.is_null() {
            return Err(Error::InvalidArgument(
                "RPC field name and value must be nonnull".into(),
            ));
        }
        let key = CStr::from_ptr(key)
            .to_str()
            .map_err(|_| Error::InvalidArgument("RPC key is not UTF-8".into()))?;
        let text = CStr::from_ptr(text)
            .to_str()
            .map_err(|_| Error::InvalidArgument("RPC value is not UTF-8".into()))?;
        let values = crate::rpc_metadata::parse_gdal_field(key, text)?;
        copy_query_slice(&values, buffer, capacity, required, "RPC field values")
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_metadata_from_gdal(
    keys: *const *const c_char,
    texts: *const *const c_char,
    count: usize,
    buffer: *mut f64,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_count_output(required);
    initialize_query_buffer(buffer, capacity);
    call(error, || {
        let keys = ffi_input_slice(keys, count, "RPC keys")?;
        let texts = ffi_input_slice(texts, count, "RPC values")?;
        let mut items = crate::tiff::writer_session::writer_vec(count)?;
        for (key, text) in keys.iter().zip(texts) {
            if key.is_null() || text.is_null() {
                return Err(Error::InvalidArgument("RPC key/value is null".into()));
            }
            let key = CStr::from_ptr(*key)
                .to_str()
                .map_err(|_| Error::InvalidArgument("RPC key is not UTF-8".into()))?;
            let text = CStr::from_ptr(*text)
                .to_str()
                .map_err(|_| Error::InvalidArgument("RPC value is not UTF-8".into()))?;
            items.push((key, text))?;
        }
        let value = crate::RpcMetadata::from_gdal(&items)?;
        copy_query_slice(
            value.geotiff_tag().expect("extracted RPC tag"),
            buffer,
            capacity,
            required,
            "RPC tag",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_ffi_copies_disjoint_views_of_one_backing() {
        let plan = Arc::new(
            AffinePlan::new(
                2,
                2,
                2,
                2,
                1,
                DataType::U8,
                [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                WarpOptions {
                    nodata_policy: crate::warp::NodataPolicy::AnyBand,
                    invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                    interpolation: Interpolation::Nearest,
                    source_nodata: None,
                    output_fill: 0.0,
                },
            )
            .unwrap(),
        );
        let mut pixels = [1u8, 2, 3, 4, 0, 0, 0, 0];
        let before = pixels;
        let raster = CRaster {
            abi_size: std::mem::size_of::<CRaster>() as u32,
            dtype: DataType::U8 as u32,
            data: pixels.as_mut_ptr().cast(),
            extent_bytes: 4,
            width: 2,
            height: 2,
            bands: 1,
            row_stride_bytes: 2,
            pixel_stride_bytes: 1,
            band_stride_bytes: 1,
        };
        let mut status = [PixelStatus::SensorFailure as u8; 4];
        let io = CWarpIo {
            abi_size: std::mem::size_of::<CWarpIo>() as u32,
            reserved: 0,
            source: raster,
            destination: CRaster {
                data: unsafe { pixels.as_mut_ptr().add(4).cast() },
                ..raster
            },
            source_validity: ptr::null(),
            source_validity_bytes: 0,
            destination_validity: ptr::null_mut(),
            destination_validity_bytes: 0,
            status: status.as_mut_ptr(),
            status_bytes: status.len(),
            destination_x: 0,
            destination_y: 0,
        };
        unsafe { warp_host_ffi(&plan, &io) }.unwrap();
        assert_eq!(&pixels[..4], &before[..4]);
        assert_eq!(&pixels[4..], &before[..4]);
        assert_eq!(status, [PixelStatus::Valid as u8; 4]);
    }
}
