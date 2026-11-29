// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_file_source_get_facts(
    dataset: *const CFileSource,
    output: *mut CFileSourceFacts,
    crs: *mut c_char,
    capacity: usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, dataset)
        || ffi_error_aliases(error, output)
        || raw_ranges_overlap(dataset, 1, output, 1)
        || raw_ranges_overlap(output, 1, crs, capacity)
        || raw_ranges_overlap(error, 1, crs, capacity)
        || raw_ranges_overlap(dataset, 1, crs, capacity)
        || super::super::file_warp_abi::source_aliases(dataset, error, 1)
        || super::super::file_warp_abi::source_aliases(dataset, output, 1)
        || super::super::file_warp_abi::source_aliases(dataset, crs, capacity)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let value = output
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("file facts output is null".into()))?;
        abi(
            value.abi_size,
            std::mem::size_of::<CFileSourceFacts>(),
            "file source facts",
        )?;
        let flags = value.flags;
        let budget = value.budget_bytes;
        let retained = value.retained_input_bytes;
        if flags & !7 != 0 || value.reserved != 0 {
            return Err(Error::InvalidArgument(
                "invalid file source facts flags or reserved".into(),
            ));
        }
        ptr::write_bytes(output, 0, 1);
        (*output).abi_size = std::mem::size_of::<CFileSourceFacts>() as u32;
        (*output).flags = flags;
        (*output).budget_bytes = budget;
        (*output).retained_input_bytes = retained;
        let source = super::super::file_warp_abi::source_ref(dataset)?;
        let georeference = match &source {
            crate::FileWarpSource::Tiff(source) => {
                let source = source.as_raster_source();
                let image = native_image(source, 0)?;
                (*output).width = image.width();
                (*output).height = image.height();
                (*output).bands = image.bands();
                (*output).sample_type = native_sample_type(image.sample_type());
                if flags & 1 != 0 {
                    if let Some(nodata) = image.band_infos().next().and_then(|band| band.nodata()) {
                        (*output).has_nodata = 1;
                        (*output).nodata = nodata;
                    }
                }
                if let Some(info) = source.source_memory_info()? {
                    (*output).retained_bytes = info.retained_bytes;
                    (*output).opening_peak_bytes = info.known_peak_bytes;
                }
                Some(source.dataset_info().georeference())
            }
            crate::FileWarpSource::Jpeg2000(source) => {
                let info = source.info();
                (*output).width = info.width;
                (*output).height = info.height;
                (*output).bands = info.components;
                (*output).sample_type =
                    native_sample_type(SampleType::from(Some(NativeSampleType::from(info.dtype))));
                if flags & 1 != 0 {
                    if let Some(nodata) = source.mask_source(0)?.nodata {
                        (*output).has_nodata = 1;
                        (*output).nodata = nodata;
                    }
                }
                (*output).retained_bytes = source.retained_snapshot_record_cost()?.1;
                source.georeference()
            }
        };
        if flags & 2 != 0 {
            let mut georef: CGeoreferenceV1 = std::mem::zeroed();
            if let Some(value) = georeference {
                write_georeference_v1(&mut georef, value);
            }
            (*output).has_transform = georef.has_transform;
            (*output).transform = georef.transform;
        }
        if flags & 4 != 0 {
            let retained = crate::io::host_memory::add(retained, (*output).retained_bytes)?;
            let (_, admission) =
                crate::io::host_memory::HostAdmission::prepare(budget, retained, 0, 0, |_, _| {
                    let definition = georeference
                        .and_then(Georeference::crs)
                        .map(Crs::scoped_definition)
                        .transpose()?;
                    let required = definition.as_ref().map_or(0, |text| text.len() + 1);
                    (*output).crs_bytes = required;
                    let bytes = required.max(capacity).checked_mul(6).ok_or_else(|| {
                        Error::ResourceLimit("file CRS presentation extent overflows".into())
                    })?;
                    let _presentation = crate::tiff::writer_session::writer_workspace(bytes)?;
                    write_optional_string(
                        definition.as_deref(),
                        crs,
                        capacity,
                        &mut (*output).crs_bytes,
                    )
                })?;
            (*output).query_peak_bytes = admission.info()?.known_peak_bytes;
        } else if !crs.is_null() || capacity != 0 {
            return Err(Error::InvalidArgument(
                "CRS buffer requires demanded CRS facts".into(),
            ));
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_open_bounded(
    path: *const c_char,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    output: *mut *mut NativeRasterSource,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output raster-source pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        if path.is_null() {
            return Err(Error::InvalidArgument("raster-source path is null".into()));
        }
        let path = CStr::from_ptr(path)
            .to_str()
            .map_err(|_| Error::InvalidArgument("raster-source path is not UTF-8".into()))?;
        let dataset = crate::io::Dataset::open_with_memory_budget(
            path,
            memory_budget_bytes,
            retained_input_bytes,
        )?;
        *output = Box::into_raw(try_box(std::sync::Arc::new(dataset))?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_memory_info(
    dataset: *const NativeRasterSource,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        super::super::common::write_json(
            &raster_source_ref(dataset)?.source_memory_info()?,
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_open_v1(
    path: *const c_char,
    output: *mut *mut NativeRasterSource,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output raster-source pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        if path.is_null() {
            return Err(Error::InvalidArgument("raster-source path is null".into()));
        }
        let path = CStr::from_ptr(path)
            .to_str()
            .map_err(|_| Error::InvalidArgument("raster-source path is not UTF-8".into()))?;
        *output = Box::into_raw(try_box(std::sync::Arc::new(crate::io::Dataset::open(
            path,
        )?))?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_open_cached_v1(
    path: *const c_char,
    cache_capacity_bytes: usize,
    output: *mut *mut NativeRasterSource,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output raster-source pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        if path.is_null() {
            return Err(Error::InvalidArgument("raster-source path is null".into()));
        }
        let path = CStr::from_ptr(path)
            .to_str()
            .map_err(|_| Error::InvalidArgument("raster-source path is not UTF-8".into()))?;
        *output = Box::into_raw(try_box(std::sync::Arc::new(
            crate::io::Dataset::open_with_cache_capacity(path, cache_capacity_bytes)?,
        ))?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_release_v1(source: *mut NativeRasterSource) {
    release_boxed(source);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_info_v1(
    dataset: *const NativeRasterSource,
    output: *mut CDatasetInfoV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "dataset_info_v1", |value: &CDatasetInfoV1| {
            value.reserved.iter().all(|reserved| *reserved == 0)
        })?;
        let info = raster_source_ref(dataset)?.dataset_info();
        (*output).container = match info.container() {
            ContainerFormat::ClassicTiff => C_CONTAINER_CLASSIC_TIFF,
            ContainerFormat::BigTiff => C_CONTAINER_BIG_TIFF,
        };
        (*output).byte_order = match info.byte_order() {
            ByteOrder::Little => C_BYTE_ORDER_LITTLE,
            ByteOrder::Big => C_BYTE_ORDER_BIG,
        };
        (*output).file_size_bytes = info.file_size();
        (*output).image_count = info.images().len() as u64;
        (*output).path_bytes = info.path().to_string_lossy().len() as u64 + 1;
        (*output).geo_key_count = info.geo_key_directory().len() as u64;
        (*output).geo_double_count = info.geo_double_params().len() as u64;
        (*output).geo_ascii_bytes = if info.geo_ascii_params().is_empty() {
            0
        } else {
            info.geo_ascii_params().len() as u64 + 1
        };
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_image_info_v1(
    dataset: *const NativeRasterSource,
    image_index: u64,
    output: *mut CImageInfoV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "image_info_v1", |value: &CImageInfoV1| {
            value.reserved.iter().all(|reserved| *reserved == 0)
        })?;
        let source = raster_source_ref(dataset)?;
        let image = native_image(source, image_index)?;
        let mut properties = 0;
        if image.new_subfile_type() & 1 != 0 {
            properties |= C_IMAGE_REDUCED_RESOLUTION;
        }
        if image.new_subfile_type() & 4 != 0 {
            properties |= C_IMAGE_MASK;
        }
        if image.is_tiled() {
            properties |= C_IMAGE_TILED;
        }
        if image.host_read_status() == SupportStatus::Supported {
            properties |= C_IMAGE_HOST_READ_SUPPORTED;
        }
        (*output).image_index = image.index() as u64;
        (*output).role = image_role(image.role());
        (*output).sample_type = native_sample_type(image.sample_type());
        (*output).width = image.width() as u64;
        (*output).height = image.height() as u64;
        (*output).bands = image.bands() as u64;
        (*output).ifd_offset = image.ifd_offset();
        (*output).compression = compression(image.compression());
        (*output).tiff_compression = u32::from(image.raw_compression());
        (*output).photometric = photometric(image.photometric());
        (*output).tiff_photometric = u32::from(image.raw_photometric());
        (*output).planar_configuration = planar_configuration(image.planar_configuration());
        (*output).tiff_planar_configuration = u32::from(image.raw_planar_configuration());
        (*output).orientation = u32::from(image.orientation());
        (*output).predictor = u32::from(image.predictor());
        (*output).properties = properties;
        (*output).block_layout = block_layout(image.block_layout());
        (*output).block_width = image.tile_width().unwrap_or(image.width()) as u64;
        (*output).block_height = image
            .tile_height()
            .or(image.rows_per_strip())
            .unwrap_or(image.height()) as u64;
        (*output).rows_per_strip = image.rows_per_strip().map_or(0, |value| value as u64);
        (*output).chunk_count = image.chunk_offsets().len() as u64;
        (*output).sub_ifd_count = image.sub_ifd_offsets().len() as u64;
        (*output).overview_count = overview_indices(image).len() as u64;
        (*output).band_metadata_count = image.band_infos().len() as u64;
        (*output).extra_sample_count = image.extra_samples().len() as u64;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_georeference_v1(
    dataset: *const NativeRasterSource,
    output: *mut CGeoreferenceV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "georeference_v1", |value: &CGeoreferenceV1| {
            value.reserved.iter().all(|reserved| *reserved == 0)
        })?;
        let info = raster_source_ref(dataset)?.dataset_info();
        let georeference = info.georeference();
        write_georeference_v1(output, georeference);
        (*output).geo_key_count = info.geo_key_directory().len() as u64;
        (*output).geo_double_count = info.geo_double_params().len() as u64;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_plan_read_v1(
    dataset: *const NativeRasterSource,
    image_index: u64,
    window: *const CWindow,
    destination: *const CNativeRasterV1,
    output: *mut CReadPlanV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "read_plan_v1", |value: &CReadPlanV1| {
            value.reserved.iter().all(|reserved| *reserved == 0)
        })?;
        let [x, y, width, height] = c_window(window)?;
        let window = DatasetWindow::new(x, y, width, height)?;
        let destination = destination
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("destination raster is null".into()))?;
        let destination = native_raster_mut(destination)?;
        let plan = raster_source_ref(dataset)?.plan_read_native_into(
            checked_image_index(image_index)?,
            window,
            &destination,
        )?;
        fill_read_plan(output, &plan);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_read_host_v1(
    dataset: *const NativeRasterSource,
    image_index: u64,
    window: *const CWindow,
    destination: *const CNativeRasterV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let [x, y, width, height] = c_window(window)?;
        let window = DatasetWindow::new(x, y, width, height)?;
        let destination = destination
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("destination raster is null".into()))?;
        let mut destination = native_raster_mut(destination)?;
        raster_source_ref(dataset)?.read_native_host(
            checked_image_index(image_index)?,
            window.as_array(),
            &mut destination,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_plan_reads_v1(
    dataset: *const NativeRasterSource,
    specifications: *const CReadRequestSpecV1,
    specification_count: u64,
    policy: *const CReadPolicyV1,
    output: *mut *mut CReadBatchPlan,
    error: *mut CError,
) -> u32 {
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "read batch plan output is null".into(),
            ));
        }
        let count = checked_ffi_count::<CReadRequestSpecV1>(
            specification_count,
            "read request specification count",
        )?;
        let specifications = c_read_request_specs(specifications, count)?;
        let policy = c_read_policy(policy)?;
        let plan = raster_source_ref(dataset)?.plan_reads(&specifications, policy)?;
        *output = Box::into_raw(try_box(CReadBatchPlan { plan })?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_read_batch_plan_get_info_v1(
    plan: *const CReadBatchPlan,
    output: *mut CReadBatchPlanInfoV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(
            output,
            "read_batch_plan_info_v1",
            |value: &CReadBatchPlanInfoV1| {
                value.reserved_memory0 == 0
                    && value.reserved1 == 0
                    && value.reserved.iter().all(|reserved| *reserved == 0)
            },
        )?;
        fill_read_batch_plan_info(output, &read_batch_plan_ref(plan)?.plan);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_read_batch_plan_worker_decision_v1(
    plan: *const CReadBatchPlan,
    output: *mut CReadWorkerDecisionV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(
            output,
            "read_worker_decision_v1",
            |value: &CReadWorkerDecisionV1| value.reserved.iter().all(|reserved| *reserved == 0),
        )?;
        let plan = &read_batch_plan_ref(plan)?.plan;
        (*output).selection = plan.worker_selection() as u32;
        (*output).worker_count = plan.worker_count() as u32;
        (*output).output_bytes = plan.output_bytes() as u64;
        (*output).automatic_threshold_bytes = plan.automatic_worker_threshold_bytes() as u64;
        (*output).candidate_jobs = plan.worker_candidate_jobs() as u64;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_read_batch_plan_release_v1(plan: *mut CReadBatchPlan) {
    release_boxed(plan);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_read_batch_plan_close_v1(
    plan: *mut *mut CReadBatchPlan,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        plan,
        error,
        "read batch plan owner slot is null",
        release_boxed,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_read_batch_cancellation_create_v1(
    output: *mut *mut CReadBatchCancellation,
    error: *mut CError,
) -> u32 {
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "read batch cancellation output is null".into(),
            ));
        }
        *output = Box::into_raw(try_box(CReadBatchCancellation {
            cancellation: ReadCancellation::new(),
        })?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_read_batch_cancellation_cancel_v1(
    cancellation: *mut CReadBatchCancellation,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let cancellation = cancellation
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("read batch cancellation is null".into()))?;
        cancellation.cancellation.cancel();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_read_batch_cancellation_release_v1(
    cancellation: *mut CReadBatchCancellation,
) {
    release_boxed(cancellation);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_read_batch_cancellation_close_v1(
    cancellation: *mut *mut CReadBatchCancellation,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        cancellation,
        error,
        "read batch cancellation handle pointer is null",
        cugeo_raster_read_batch_cancellation_release_v1,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_read_many_v1(
    dataset: *const NativeRasterSource,
    plan: *const CReadBatchPlan,
    requests: *const CReadRequestV1,
    request_count: u64,
    results: *mut CReadResultV1,
    result_capacity: u64,
    cancellation: *const CReadBatchCancellation,
    receipt: *mut CReadBatchReceiptV1,
    error: *mut CError,
) -> u32 {
    let mut preflight = match contain_panic(|| {
        preflight_c_read_many(
            dataset,
            plan,
            requests,
            request_count,
            results,
            result_capacity,
            cancellation,
            receipt,
            error,
        )
    }) {
        Some(Ok(preflight)) => preflight,
        Some(Err(failure)) => {
            if failure.initialize_receipt {
                ptr::write_bytes(receipt, 0, 1);
                ptr::write(
                    receipt.cast::<u32>(),
                    std::mem::size_of::<CReadBatchReceiptV1>() as u32,
                );
            }
            if failure.initialize_results {
                for index in 0..failure.result_count {
                    let result = results.add(index);
                    ptr::write_bytes(result, 0, 1);
                    ptr::write(
                        result.cast::<u32>(),
                        std::mem::size_of::<CReadResultV1>() as u32,
                    );
                }
            }
            return if failure.error_output_safe {
                write_error(error, &failure.error)
            } else {
                error_code(&failure.error) as u32
            };
        }
        None => return Code::Internal as u32,
    };
    let mut runtime_failed = false;
    let code = call(error, || {
        ptr::write_bytes(receipt, 0, 1);
        ptr::write(
            receipt.cast::<u32>(),
            std::mem::size_of::<CReadBatchReceiptV1>() as u32,
        );
        let count = preflight.storage.count;
        for index in 0..count {
            let result = results.add(index);
            ptr::write_bytes(result, 0, 1);
            ptr::write(
                result.cast::<u32>(),
                std::mem::size_of::<CReadResultV1>() as u32,
            );
        }
        let plan = &read_batch_plan_ref(plan)?.plan;
        let batch_receipt = {
            let (rust_requests, rust_results) = preflight.storage.execution_slices();
            raster_source_ref(dataset)?.read_many_into(
                plan,
                rust_requests,
                rust_results,
                read_batch_cancellation_ref(cancellation),
            )?
        };
        for (index, result) in preflight.storage.results().iter().enumerate() {
            fill_read_result(results.add(index), result);
        }
        fill_read_batch_receipt(receipt, &batch_receipt);
        (*receipt).transient_host_high_water_bytes = (*receipt)
            .transient_host_high_water_bytes
            .saturating_add(preflight.execution_live_requested_bytes as u64)
            .max(preflight.transient_high_water_bytes as u64);
        (*receipt).execution_allocation_count = (*receipt)
            .execution_allocation_count
            .saturating_add(preflight.allocation_count as u64);
        (*receipt).execution_allocation_bytes = (*receipt)
            .execution_allocation_bytes
            .saturating_add(preflight.allocation_requested_bytes as u64);
        (*receipt).execution_memory_resource = C_READ_BATCH_MEMORY_RUST_GLOBAL_ALLOCATOR;
        (*receipt).execution_requested_byte_accounting_is_exact = 1;
        (*receipt).execution_allocator_bytes_are_exact = 0;
        (*receipt).execution_allocator_bytes_are_measured = 0;
        if batch_receipt.completion() == ReadBatchCompletion::Failed {
            runtime_failed = true;
            write_error_message(
                error,
                Code::Io,
                batch_receipt
                    .failure_message()
                    .unwrap_or("native read-many execution failed"),
            );
        }
        Ok(())
    });
    if runtime_failed && code == Code::Success as u32 {
        Code::Io as u32
    } else {
        code
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_get_read_unsupported_reason_v1(
    dataset: *const NativeRasterSource,
    image_index: u64,
    window: *const CWindow,
    destination: *const CNativeRasterV1,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        let [x, y, width, height] = c_window(window)?;
        let destination = destination
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("destination raster is null".into()))?;
        let destination = native_raster_mut(destination)?;
        let plan = raster_source_ref(dataset)?.plan_read_native_into(
            checked_image_index(image_index)?,
            DatasetWindow::new(x, y, width, height)?,
            &destination,
        )?;
        write_optional_string(plan.unsupported_reason(), buffer, capacity, required)
    })
}

pub(in crate::ffi) unsafe fn raster_source_ref<'a>(
    source: *const NativeRasterSource,
) -> Result<&'a crate::RasterSource> {
    Ok(raster_dataset_ref(source)?.as_raster_source())
}

pub(in crate::ffi) unsafe fn raster_dataset_ref<'a>(
    source: *const NativeRasterSource,
) -> Result<&'a NativeRasterSource> {
    source
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("raster source is null".into()))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_raster_source_close_v1(
    source: *mut *mut NativeRasterSource,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        source,
        error,
        "raster source handle pointer is null",
        cugeo_raster_dataset_release_v1,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_raster_source_explain(
    source: *const NativeRasterSource,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        write_string(
            &raster_source_ref(source)?.explain_json(),
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_raster_source_plan_read(
    source: *const NativeRasterSource,
    image_index: usize,
    window: *const CWindow,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        let window = window
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("source window is null".into()))?;
        abi(window.abi_size, std::mem::size_of::<CWindow>(), "window")?;
        if window.reserved != 0 {
            return Err(Error::InvalidArgument(
                "window.reserved must be zero".into(),
            ));
        }
        let explanation = raster_source_ref(source)?.plan_read_json(
            image_index,
            [window.x, window.y, window.width, window.height],
        )?;
        write_string(&explanation, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_raster_source_read_host(
    source: *const NativeRasterSource,
    image_index: usize,
    window: *const CWindow,
    destination: *const CRaster,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let window = window
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("source window is null".into()))?;
        abi(window.abi_size, std::mem::size_of::<CWindow>(), "window")?;
        if window.reserved != 0 {
            return Err(Error::InvalidArgument(
                "window.reserved must be zero".into(),
            ));
        }
        let destination = destination
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("destination raster is null".into()))?;
        let mut destination = raster_mut(destination)?;
        raster_source_ref(source)?.read_host(
            image_index,
            [window.x, window.y, window.width, window.height],
            &mut destination,
        )
    })
}
