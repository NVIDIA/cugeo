// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn typed_c_records_match_the_lp64_header_layout() {
    assert_layout!(CNativeRasterV1, 112, {
        abi_size: 0, flags: 4, sample_type: 8, residency: 12, data: 16,
        extent_bytes: 24, width: 32, height: 40, bands: 48,
        row_stride_bytes: 56, pixel_stride_bytes: 64, band_stride_bytes: 72,
        reserved: 80,
    });
    assert_layout!(CDatasetInfoV1, 96, {
        abi_size: 0, flags: 4, container: 8, byte_order: 12,
        file_size_bytes: 16, image_count: 24, path_bytes: 32,
        geo_key_count: 40, geo_double_count: 48, geo_ascii_bytes: 56,
        reserved: 64,
    });
    assert_layout!(CImageInfoV1, 192, {
        abi_size: 0, flags: 4, image_index: 8, role: 16, sample_type: 20,
        width: 24, height: 32, bands: 40, ifd_offset: 48, compression: 56,
        tiff_compression: 60, photometric: 64, tiff_photometric: 68,
        planar_configuration: 72, tiff_planar_configuration: 76,
        orientation: 80, predictor: 84, properties: 88, block_layout: 92,
        block_width: 96, block_height: 104, rows_per_strip: 112,
        chunk_count: 120, sub_ifd_count: 128, overview_count: 136,
        band_metadata_count: 144, extra_sample_count: 152, reserved: 160,
    });
    assert_layout!(CBandInfoV1, 104, {
        abi_size: 0, flags: 4, band_index: 8, sample_type: 16,
        bits_per_sample: 20, tiff_sample_format: 24,
        color_interpretation: 28, tiff_extra_sample: 32, has_nodata: 36,
        scale_status: 40, offset_status: 44, nodata: 48, scale: 56, offset: 64,
        reserved: 72,
    });
    assert_layout!(CGdsReadReceiptV1, 344, {
        abi_size: 0, flags: 4, backend: 8, dtype: 12,
        image_index: 16, chunk_index: 24, block_x: 32, block_y: 40,
        file_offset: 48, storage_read_bytes: 56, logical_output_bytes: 64,
        caller_output_capacity_bytes: 72, width: 80, height: 88, bands: 96,
        cufile_driver_major: 104, cufile_driver_minor: 108,
        cufile_driver_control_flags: 112, device_complete: 116,
        host_blocking_waits: 120, fallback: 124, source_open_flags: 128,
        reserved0: 132, source_device: 136, source_inode: 144,
        cufile_allow_compat_mode: 152, cufile_force_compat_mode: 156,
        cufile_prefer_io_uring: 160, destination_buffer_registered: 164,
        cufile_driver_shared: 168, destination_device: 172,
        context_switched: 176, reserved1: 180,
        destination_context: 184, route_total_reads_delta: 192,
        route_read_bytes_delta: 200, route_nvfs_reads_delta: 208,
        route_p2p_reads_delta: 216, route_posix_reads_delta: 224,
        route_error_reads_delta: 232, route_unaligned_reads_delta: 240,
        route_dynamic_reads_delta: 248, route_sparse_regions_delta: 256,
        route_inline_regions_delta: 264, global_read_ok_delta: 272,
        global_read_error_delta: 280, global_read_bytes_delta: 288,
        destination_gpu_uuid: 296, reserved: 312,
    });
    assert_layout!(CGeoreferenceV1, 160, {
        abi_size: 0, flags: 4, has_transform: 8, crs_kind: 12,
        pixel_interpretation: 16, geotiff_raster_type: 20, has_epsg: 24,
        epsg: 28, has_nodata: 32, has_rpc: 36, transform: 40, nodata: 88,
        crs_text_bytes: 96, geo_key_count: 104, geo_double_count: 112,
        rpc_coefficient_count: 120, reserved: 128,
    });
    assert_layout!(CReadPlanV1, 240, {
        abi_size: 0, flags: 4, executable: 8, backend: 12,
        output_residency: 16, storage_layout: 20, compression: 24,
        io_strategy: 28, destination_layout: 32, conversions: 36,
        image_index: 40, window: 48, sample_type: 88,
        has_decoded_bytes: 92, has_read_amplification: 96,
        destination_layout_detail: 100, block_width: 104, block_height: 112,
        selected_chunks: 120, selected_bytes: 128, decoded_bytes: 136,
        temporary_bytes: 144, cached_selected_chunks: 152,
        chunk_cache_capacity_bytes: 160, chunk_cache_resident_bytes: 168,
        chunk_cache_high_water_bytes: 176, working_memory_high_water_bytes: 184,
        read_amplification: 192, unsupported_reason_bytes: 200, reserved: 208,
    });
    assert_layout!(CReadPolicyV1, 64, {
        abi_size: 0, flags: 4, backend: 8, allow_sub_batches: 12,
        max_workers: 16, reserved0: 20, memory_budget_bytes: 24, reserved: 32,
    });
    assert_layout!(CReadRequestSpecV1, 160, {
        abi_size: 0, flags: 4, request_id: 8, image_index: 16, window: 24,
        destination_sample_type: 64, destination_residency: 68,
        destination_width: 72, destination_height: 80,
        destination_bands: 88, destination_row_stride_bytes: 96,
        destination_pixel_stride_bytes: 104, destination_band_stride_bytes: 112,
        minimum_extent_bytes: 120, reserved: 128,
    });
    assert_layout!(CReadRequestV1, 208, {
        abi_size: 0, flags: 4, request_id: 8, image_index: 16, window: 24,
        destination: 64, reserved: 176,
    });
    assert_layout!(CReadBatchPlanInfoV1, 368, {
        abi_size: 0, flags: 4, plan_id: 8, request_count: 16,
        backend_policy: 24, planned_backend: 28, planned_io_strategy: 32,
        allow_sub_batches: 36, max_workers: 40, worker_count: 44,
        memory_budget_bytes: 48, payload_arena_required_bytes: 56,
        payload_arena_alignment_bytes: 64, peak_encoded_staging_bytes: 72,
        peak_endian_conversion_scratch_bytes: 80, schedule_bytes: 88,
        workspace_io_scratch_bytes: 96, worker_stack_count: 104,
        worker_stack_bytes: 112, worker_queue_requested_bytes: 120,
        worker_queue_capacity: 128, total_retained_host_requested_bytes: 136,
        retained_allocation_count: 144, retained_heap_memory_resource: 152,
        worker_stack_memory_resource: 156, requested_byte_accounting_is_exact: 160,
        allocator_bytes_are_exact: 164, allocator_bytes_are_measured: 168,
        reserved_memory0: 172, chunk_cache_capacity_bytes: 176,
        chunk_cache_resident_bytes: 184, chunk_cache_high_water_bytes: 192,
        device_bytes: 200, pinned_host_bytes: 208, host_to_device_transfer_bytes: 216,
        device_to_host_transfer_bytes: 224, codec_scratch_bytes: 232,
        planned_subbatch_count: 240, unique_blocks: 248, duplicate_blocks: 256,
        requested_bytes: 264, stored_bytes: 272, decoded_bytes: 280,
        output_bytes: 288, conversion_bytes: 296, minimum_required_bytes: 304,
        peak_planned_live_bytes: 312, has_read_amplification: 320,
        reserved1: 324, read_amplification: 328, reserved: 336,
    });
    assert_layout!(CReadResultV1, 112, {
        abi_size: 0, flags: 4, request_id: 8, status: 16,
        actual_backend: 20, actual_io_strategy: 24, reserved0: 28,
        selected_blocks: 32, requested_bytes: 40, stored_bytes: 48,
        decoded_bytes: 56, output_bytes: 64, conversion_bytes: 72,
        reserved: 80,
    });
    assert_layout!(CReadBatchReceiptV1, 336, {
        abi_size: 0, flags: 4, plan_id: 8, completion: 16,
        actual_backend: 20, actual_io_strategy: 24, worker_count: 28,
        request_count: 32, completed_requests: 40, completed_prefix: 48,
        cancelled_requests: 56, failed_requests: 64, system_calls: 72,
        storage_read_time_ns: 80, decode_endian_predictor_time_ns: 88,
        scatter_conversion_time_ns: 96, unique_blocks: 104,
        duplicate_blocks: 112, requested_bytes: 120, stored_bytes: 128,
        decoded_bytes: 136, output_bytes: 144, conversion_bytes: 152,
        cache_hits: 160, subbatch_count: 168, peak_planned_live_bytes: 176,
        active_payload_high_water_bytes: 184, transient_host_high_water_bytes: 192,
        retained_plan_requested_bytes: 200, execution_allocation_count: 208,
        execution_allocation_bytes: 216, execution_memory_resource: 224,
        execution_requested_byte_accounting_is_exact: 228,
        execution_allocator_bytes_are_exact: 232,
        execution_allocator_bytes_are_measured: 236,
        physical_storage_range_count: 240, device_bytes: 248,
        pinned_host_bytes: 256, host_to_device_transfer_bytes: 264,
        device_to_host_transfer_bytes: 272, codec_scratch_bytes: 280,
        has_read_amplification: 288, reserved1: 292,
        read_amplification: 296, reserved: 304,
    });
}

#[test]
fn typed_c_metadata_status_preserves_all_rust_states() {
    assert_eq!(
        c_metadata_status(MetadataValue::<f64>::Absent),
        C_METADATA_ABSENT
    );
    assert_eq!(
        c_metadata_status(MetadataValue::Present(2.5_f64)),
        C_METADATA_PRESENT
    );
    assert_eq!(
        c_metadata_status(MetadataValue::<f64>::Unsupported),
        C_METADATA_UNSUPPORTED
    );
}

#[test]
fn overview_query_includes_only_reduced_sub_ifds() {
    let path = std::env::temp_dir().join(format!(
        "cugeo-raster-ffi-mixed-subifds-{}.tif",
        std::process::id()
    ));
    fs::write(&path, mixed_role_sub_ifd_tiff()).unwrap();
    let c_path = CString::new(path.to_string_lossy().as_bytes()).unwrap();
    let mut dataset = ptr::null_mut();
    let mut error = c_error();
    unsafe {
        assert_eq!(
            cugeo_raster_dataset_open_v1(c_path.as_ptr(), &mut dataset, &mut error),
            Code::Success as u32
        );
        let mut base: CImageInfoV1 = std::mem::zeroed();
        base.abi_size = std::mem::size_of::<CImageInfoV1>() as u32;
        assert_eq!(
            cugeo_raster_dataset_get_image_info_v1(dataset, 0, &mut base, &mut error),
            Code::Success as u32
        );
        assert_eq!(base.role, C_IMAGE_ROLE_BASE);
        assert_eq!(base.sub_ifd_count, 2);
        assert_eq!(base.overview_count, 1);

        let mut overview_count = usize::MAX;
        assert_eq!(
            cugeo_raster_dataset_get_overview_indices_v1(
                dataset,
                0,
                ptr::null_mut(),
                0,
                &mut overview_count,
                &mut error,
            ),
            Code::Success as u32
        );
        assert_eq!(overview_count as u64, base.overview_count);
        let mut overview_index = u64::MAX;
        assert_eq!(
            cugeo_raster_dataset_get_overview_indices_v1(
                dataset,
                0,
                &mut overview_index,
                1,
                &mut overview_count,
                &mut error,
            ),
            Code::Success as u32
        );
        assert_eq!(overview_count, 1);
        assert_eq!(overview_index, 1);

        let mut overview: CImageInfoV1 = std::mem::zeroed();
        overview.abi_size = std::mem::size_of::<CImageInfoV1>() as u32;
        assert_eq!(
            cugeo_raster_dataset_get_image_info_v1(
                dataset,
                overview_index,
                &mut overview,
                &mut error,
            ),
            Code::Success as u32
        );
        assert_eq!(overview.role, C_IMAGE_ROLE_OVERVIEW);
        let mut mask: CImageInfoV1 = std::mem::zeroed();
        mask.abi_size = std::mem::size_of::<CImageInfoV1>() as u32;
        assert_eq!(
            cugeo_raster_dataset_get_image_info_v1(dataset, 2, &mut mask, &mut error),
            Code::Success as u32
        );
        assert_eq!(mask.role, C_IMAGE_ROLE_MASK);
        assert_ne!(overview_index, 2);

        let mut sub_ifd_count = 0;
        let mut sub_ifd_offsets = [0_u64; 2];
        assert_eq!(
            cugeo_raster_dataset_get_sub_ifd_offsets_v1(
                dataset,
                0,
                sub_ifd_offsets.as_mut_ptr(),
                sub_ifd_offsets.len(),
                &mut sub_ifd_count,
                &mut error,
            ),
            Code::Success as u32
        );
        assert_eq!(sub_ifd_count, 2);
        assert_ne!(sub_ifd_offsets[0], sub_ifd_offsets[1]);
        cugeo_raster_dataset_release_v1(dataset);
    }
    fs::remove_file(path).unwrap();
}

/// Asserts that the C per-image query and `overview_count`, the Rust
/// per-image list and the Rust dataset list name the same overviews, and
/// returns image 0's. GDAL parity is checked in
/// `python_tests/test_overview_association.py`.
fn overview_surfaces_agree(path: &std::path::Path) -> Vec<usize> {
    let info = crate::io::Dataset::open(path).unwrap().info().clone();
    let c_path = CString::new(path.to_string_lossy().as_bytes()).unwrap();
    let mut dataset = ptr::null_mut();
    let mut error = c_error();
    unsafe {
        assert_eq!(
            cugeo_raster_dataset_open_v1(c_path.as_ptr(), &mut dataset, &mut error),
            Code::Success as u32
        );
        for image in info.images() {
            let index = image.index() as u64;
            let mut record: CImageInfoV1 = std::mem::zeroed();
            record.abi_size = std::mem::size_of::<CImageInfoV1>() as u32;
            assert_eq!(
                cugeo_raster_dataset_get_image_info_v1(dataset, index, &mut record, &mut error),
                Code::Success as u32
            );
            let mut required = usize::MAX;
            let mut indices = vec![u64::MAX; info.images().len()];
            assert_eq!(
                cugeo_raster_dataset_get_overview_indices_v1(
                    dataset,
                    index,
                    indices.as_mut_ptr(),
                    indices.len(),
                    &mut required,
                    &mut error,
                ),
                Code::Success as u32
            );
            indices.truncate(required);
            let rust = image
                .overview_image_indices()
                .iter()
                .map(|&value| value as u64)
                .collect::<Vec<_>>();
            assert_eq!(indices, rust, "image {index}");
            assert_eq!(record.overview_count, rust.len() as u64, "image {index}");
        }
        cugeo_raster_dataset_release_v1(dataset);
    }
    assert_eq!(
        info.overview_image_indices(),
        info.image(0).unwrap().overview_image_indices()
    );
    info.overview_image_indices().to_vec()
}

#[test]
fn overview_surfaces_agree_for_sub_ifd_and_next_ifd_pyramids() {
    let sub_ifd = std::env::temp_dir().join(format!(
        "cugeo-raster-ffi-overview-sub-ifd-{}.tif",
        std::process::id()
    ));
    fs::write(&sub_ifd, mixed_role_sub_ifd_tiff()).unwrap();
    assert_eq!(overview_surfaces_agree(&sub_ifd), [1]);
    fs::remove_file(sub_ifd).unwrap();

    let (width, height) = (257, 129);
    let values = (0..width * height)
        .map(|value| value as u16)
        .collect::<Vec<_>>();
    let source = unsafe {
        crate::NativeRaster::from_raw(
            values.as_ptr().cast(),
            std::mem::size_of_val(values.as_slice()),
            width,
            height,
            1,
            width * 2,
            2,
            2,
            crate::NativeSampleType::U16,
        )
        .unwrap()
    };
    let factors = vec![2, 4, 8];
    let profile = crate::RasterWriteProfile::new(
        crate::RasterWriteDriver::Cog,
        width,
        height,
        crate::NativeSampleType::U16,
        vec![crate::WriteBandMetadata::new(ColorInterpretation::Gray)],
    )
    .unwrap()
    .with_block_layout(crate::TiffWriteBlockLayout::Tiles {
        width: 64,
        height: 64,
    })
    .with_overviews(factors.clone(), crate::OverviewResampling::Nearest)
    .unwrap();
    let next_ifd = std::env::temp_dir().join(format!(
        "cugeo-raster-ffi-overview-next-ifd-{}.tif",
        std::process::id()
    ));
    crate::RasterWritePlan::new(profile, &source)
        .unwrap()
        .write(&next_ifd, &source, values.capacity() * 2)
        .unwrap();
    let overviews = overview_surfaces_agree(&next_ifd);
    let info = crate::io::Dataset::open(&next_ifd).unwrap().info().clone();
    let widths = overviews
        .iter()
        .map(|&index| info.image(index).unwrap().width())
        .collect::<Vec<_>>();
    let expected = factors
        .iter()
        .map(|factor| width.div_ceil(*factor))
        .collect::<Vec<_>>();
    assert_eq!(widths, expected);
    fs::remove_file(next_ifd).unwrap();
}

#[test]
fn c_read_plan_preserves_ordered_memory_high_water_semantics() {
    for (label, counts, temporary_bytes, working_bytes) in [
        ("cache-then-row", [8, 16, 8, 8], 8, 12),
        ("row-then-cache", [16, 8, 8, 8], 10, 10),
    ] {
        let path = std::env::temp_dir().join(format!(
            "cugeo-raster-ffi-{label}-{}.tif",
            std::process::id()
        ));
        fs::write(&path, mixed_cache_i16_tiled_tiff(counts)).unwrap();
        let c_path = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let mut dataset = ptr::null_mut();
        let mut error = c_error();
        let mut pixels = [i16::MIN; 16];
        let destination = CNativeRasterV1 {
            abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
            flags: 0,
            sample_type: C_SAMPLE_INT16,
            residency: C_RESIDENCY_HOST,
            data: pixels.as_mut_ptr().cast(),
            extent_bytes: std::mem::size_of_val(&pixels),
            width: 3,
            height: 2,
            bands: 1,
            row_stride_bytes: 16,
            pixel_stride_bytes: 4,
            band_stride_bytes: 2,
            reserved: [0; 4],
        };
        let window = CWindow {
            abi_size: std::mem::size_of::<CWindow>() as u32,
            reserved: 0,
            x: 1,
            y: 0,
            width: 3,
            height: 2,
        };
        let mut plan: CReadPlanV1 = unsafe { std::mem::zeroed() };
        plan.abi_size = std::mem::size_of::<CReadPlanV1>() as u32;
        unsafe {
            assert_eq!(
                cugeo_raster_dataset_open_cached_v1(c_path.as_ptr(), 8, &mut dataset, &mut error,),
                Code::Success as u32
            );
            let safe_destination = native_raster_mut(&destination).unwrap();
            let safe = (*dataset)
                .plan_read_native_into(
                    0,
                    DatasetWindow::new(1, 0, 3, 2).unwrap(),
                    &safe_destination,
                )
                .unwrap();
            assert_eq!(
                cugeo_raster_dataset_plan_read_v1(
                    dataset,
                    0,
                    &window,
                    &destination,
                    &mut plan,
                    &mut error,
                ),
                Code::Success as u32
            );
            assert_eq!(plan.temporary_bytes, temporary_bytes);
            assert_eq!(plan.chunk_cache_high_water_bytes, 8);
            assert_eq!(plan.working_memory_high_water_bytes, working_bytes);
            assert_eq!(
                plan.temporary_bytes,
                safe.temporary_bytes() as u64,
                "{label} transient parity"
            );
            assert_eq!(
                plan.chunk_cache_high_water_bytes,
                safe.chunk_cache_high_water_bytes() as u64,
                "{label} retained parity"
            );
            assert_eq!(
                plan.working_memory_high_water_bytes,
                safe.working_memory_high_water_bytes() as u64,
                "{label} working parity"
            );
            cugeo_raster_dataset_release_v1(dataset);
        }
        fs::remove_file(path).unwrap();
    }
}

#[test]
fn typed_dataset_queries_match_the_safe_plan_and_initialize_failures() {
    let path = CString::new("tests/data/sentinel2_bgr_10m_1001x1001.tif").unwrap();
    let mut source = ptr::null_mut();
    let mut error = c_error();
    unsafe {
        assert_eq!(
            cugeo_raster_dataset_open_v1(path.as_ptr(), &mut source, &mut error),
            Code::Success as u32
        );
        assert!(!source.is_null());
        assert_eq!(error.code, 0);
        assert_eq!(error.message[0], 0);

        let window = CWindow {
            abi_size: std::mem::size_of::<CWindow>() as u32,
            reserved: 0,
            x: 10,
            y: 20,
            width: 3,
            height: 2,
        };
        let mut pixels = [0_u16; 18];
        let destination = CNativeRasterV1 {
            abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
            flags: 0,
            sample_type: C_SAMPLE_UINT16,
            residency: C_RESIDENCY_HOST,
            data: pixels.as_mut_ptr().cast(),
            extent_bytes: std::mem::size_of_val(&pixels),
            width: 3,
            height: 2,
            bands: 3,
            row_stride_bytes: 18,
            pixel_stride_bytes: 6,
            band_stride_bytes: 2,
            reserved: [0; 4],
        };
        let safe = {
            let safe_destination = native_raster_mut(&destination).unwrap();
            (*source)
                .plan_read_native_into(
                    0,
                    DatasetWindow::new(10, 20, 3, 2).unwrap(),
                    &safe_destination,
                )
                .unwrap()
        };
        let mut plan: CReadPlanV1 = std::mem::zeroed();
        plan.abi_size = std::mem::size_of::<CReadPlanV1>() as u32;
        assert_eq!(
            cugeo_raster_dataset_plan_read_v1(
                source,
                0,
                &window,
                &destination,
                &mut plan,
                &mut error,
            ),
            Code::Success as u32
        );
        assert_eq!(plan.selected_chunks, safe.selected_chunks() as u64);
        assert_eq!(plan.selected_bytes, safe.selected_bytes());
        assert_eq!(plan.temporary_bytes, safe.temporary_bytes() as u64);
        assert_eq!(plan.conversions, c_conversions(safe.conversions()));
        assert_eq!(
            plan.destination_layout_detail,
            c_layout_detail(safe.destination_layout_detail())
        );
        assert_eq!(
            plan.chunk_cache_high_water_bytes,
            safe.chunk_cache_high_water_bytes() as u64
        );
        assert_eq!(
            plan.working_memory_high_water_bytes,
            safe.working_memory_high_water_bytes() as u64
        );

        let mut image: CImageInfoV1 = std::mem::zeroed();
        image.abi_size = std::mem::size_of::<CImageInfoV1>() as u32;
        image.width = u64::MAX;
        assert_eq!(
            cugeo_raster_dataset_get_image_info_v1(source, u64::MAX, &mut image, &mut error),
            Code::InvalidArgument as u32
        );
        assert_eq!(image.abi_size, std::mem::size_of::<CImageInfoV1>() as u32);
        assert_eq!(image.width, 0);
        assert_eq!(error.code, Code::InvalidArgument as u32);
        cugeo_raster_dataset_release_v1(source);
    }
}

#[test]
fn c_read_many_runtime_failure_populates_failed_receipt_before_error() {
    let path = std::env::temp_dir().join(format!(
        "cugeo-raster-ffi-read-many-failure-{}.tif",
        std::process::id()
    ));
    fs::write(&path, native_scalar_tiff(8, 1, &[7, 9])).unwrap();
    let c_path = CString::new(path.to_string_lossy().as_bytes()).unwrap();
    let mut dataset = ptr::null_mut();
    let mut plan = ptr::null_mut();
    let mut error = c_error();
    let retained_plan_requested_bytes;
    let window = CWindow {
        abi_size: std::mem::size_of::<CWindow>() as u32,
        reserved: 0,
        x: 0,
        y: 0,
        width: 2,
        height: 1,
    };
    let specification = CReadRequestSpecV1 {
        abi_size: std::mem::size_of::<CReadRequestSpecV1>() as u32,
        flags: 0,
        request_id: 77,
        image_index: 0,
        window,
        destination_sample_type: C_SAMPLE_UINT8,
        destination_residency: C_RESIDENCY_HOST,
        destination_width: 2,
        destination_height: 1,
        destination_bands: 1,
        destination_row_stride_bytes: 2,
        destination_pixel_stride_bytes: 1,
        destination_band_stride_bytes: 1,
        minimum_extent_bytes: 2,
        reserved: [0; 4],
    };
    let policy = CReadPolicyV1 {
        abi_size: std::mem::size_of::<CReadPolicyV1>() as u32,
        flags: 0,
        backend: C_READ_BACKEND_NATIVE_TIFF,
        allow_sub_batches: 1,
        max_workers: 0,
        reserved0: 0,
        memory_budget_bytes: 64 * 1024 * 1024,
        reserved: [0; 4],
    };
    unsafe {
        assert_eq!(
            cugeo_raster_dataset_open_v1(c_path.as_ptr(), &mut dataset, &mut error),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_dataset_plan_reads_v1(
                dataset,
                &specification,
                1,
                &policy,
                &mut plan,
                &mut error,
            ),
            Code::Success as u32
        );
        let mut info: CReadBatchPlanInfoV1 = std::mem::zeroed();
        info.abi_size = std::mem::size_of::<CReadBatchPlanInfoV1>() as u32;
        assert_eq!(
            cugeo_raster_read_batch_plan_get_info_v1(plan, &mut info, &mut error),
            Code::Success as u32
        );
        let rust_plan = &(*plan).plan;
        let memory = rust_plan.memory_info();
        assert_eq!(info.plan_id, rust_plan.plan_id());
        assert_eq!(info.request_count, rust_plan.request_count() as u64);
        assert_eq!(info.planned_backend, c_backend(rust_plan.backend()));
        assert_eq!(info.max_workers, rust_plan.policy().max_workers() as u32);
        assert_eq!(info.worker_count, rust_plan.worker_count() as u32);
        assert_eq!(
            info.payload_arena_required_bytes,
            memory.payload_arena_required_bytes() as u64
        );
        assert_eq!(
            info.payload_arena_alignment_bytes,
            memory.payload_arena_alignment_bytes() as u64
        );
        assert_eq!(
            info.peak_encoded_staging_bytes,
            memory.peak_encoded_staging_bytes() as u64
        );
        assert_eq!(
            info.peak_endian_conversion_scratch_bytes,
            memory.peak_endian_conversion_scratch_bytes() as u64
        );
        assert_eq!(info.schedule_bytes, memory.schedule_bytes() as u64);
        assert_eq!(
            info.workspace_io_scratch_bytes,
            memory.workspace_io_scratch_bytes() as u64
        );
        assert_eq!(info.worker_stack_count, memory.worker_stack_count() as u64);
        assert_eq!(
            info.worker_stack_bytes,
            rust_plan.worker_stack_bytes() as u64
        );
        assert_eq!(
            info.worker_queue_capacity,
            rust_plan.worker_queue_capacity() as u64
        );
        assert_eq!(
            info.worker_queue_requested_bytes,
            memory.worker_queue_requested_bytes() as u64
        );
        assert_eq!(
            info.total_retained_host_requested_bytes,
            memory.total_retained_host_requested_bytes() as u64
        );
        assert_eq!(
            info.retained_allocation_count,
            memory.retained_allocation_count() as u64
        );
        assert_eq!(
            info.retained_heap_memory_resource,
            C_READ_BATCH_MEMORY_RUST_GLOBAL_ALLOCATOR
        );
        assert_eq!(
            info.worker_stack_memory_resource,
            C_READ_BATCH_MEMORY_SYSTEM_THREAD_STACK
        );
        assert_eq!(info.requested_byte_accounting_is_exact, 1);
        assert_eq!(info.allocator_bytes_are_exact, 0);
        assert_eq!(info.allocator_bytes_are_measured, 0);
        assert_eq!(info.reserved_memory0, 0);
        assert_eq!(
            info.chunk_cache_capacity_bytes,
            memory.chunk_cache_capacity_bytes() as u64
        );
        assert_eq!(
            info.chunk_cache_resident_bytes,
            memory.chunk_cache_resident_bytes() as u64
        );
        assert_eq!(
            info.chunk_cache_high_water_bytes,
            memory.chunk_cache_high_water_bytes() as u64
        );
        assert_eq!(info.device_bytes, 0);
        assert_eq!(info.pinned_host_bytes, 0);
        assert_eq!(info.host_to_device_transfer_bytes, 0);
        assert_eq!(info.device_to_host_transfer_bytes, 0);
        assert_eq!(info.codec_scratch_bytes, 0);
        assert_eq!(
            info.planned_io_strategy,
            c_io_strategy(rust_plan.io_strategy())
        );
        assert_eq!(info.unique_blocks, rust_plan.unique_blocks() as u64);
        assert_eq!(info.duplicate_blocks, rust_plan.duplicate_blocks() as u64);
        assert_eq!(info.requested_bytes, rust_plan.requested_bytes() as u64);
        assert_eq!(info.stored_bytes, rust_plan.stored_bytes());
        assert_eq!(info.decoded_bytes, rust_plan.decoded_bytes() as u64);
        assert_eq!(info.output_bytes, rust_plan.output_bytes() as u64);
        assert_eq!(info.conversion_bytes, rust_plan.conversion_bytes() as u64);
        assert_eq!(
            info.minimum_required_bytes,
            rust_plan.minimum_required_bytes() as u64
        );
        assert_eq!(
            info.peak_planned_live_bytes,
            rust_plan.peak_planned_live_bytes() as u64
        );
        assert_eq!(info.has_read_amplification, 1);
        assert_eq!(
            info.read_amplification,
            rust_plan.read_amplification().unwrap()
        );
        retained_plan_requested_bytes = info.total_retained_host_requested_bytes;
    }
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(1)
        .unwrap();

    let mut pixels = [0xabu8; 2];
    let request = CReadRequestV1 {
        abi_size: std::mem::size_of::<CReadRequestV1>() as u32,
        flags: 0,
        request_id: 77,
        image_index: 0,
        window,
        destination: CNativeRasterV1 {
            abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
            flags: 0,
            sample_type: C_SAMPLE_UINT8,
            residency: C_RESIDENCY_HOST,
            data: pixels.as_mut_ptr().cast(),
            extent_bytes: pixels.len(),
            width: 2,
            height: 1,
            bands: 1,
            row_stride_bytes: 2,
            pixel_stride_bytes: 1,
            band_stride_bytes: 1,
            reserved: [0; 4],
        },
        reserved: [0; 4],
    };
    let mut result: CReadResultV1 = unsafe { std::mem::zeroed() };
    result.abi_size = std::mem::size_of::<CReadResultV1>() as u32;
    let mut receipt: CReadBatchReceiptV1 = unsafe { std::mem::zeroed() };
    receipt.abi_size = std::mem::size_of::<CReadBatchReceiptV1>() as u32;
    unsafe {
        result.request_id = u64::MAX - 1;
        receipt.plan_id = u64::MAX - 2;
        error.code = u32::MAX;
        FAIL_NEXT_PHASE2_EXECUTION_ALLOCATION.with(|flag| flag.set(true));
        assert_eq!(
            cugeo_raster_dataset_read_many_v1(
                dataset,
                plan,
                &request,
                1,
                &mut result,
                1,
                ptr::null(),
                &mut receipt,
                &mut error,
            ),
            Code::ResourceLimit as u32
        );
        assert_eq!(result.request_id, u64::MAX - 1);
        assert_eq!(receipt.plan_id, u64::MAX - 2);
        assert_eq!(error.code, u32::MAX);
        assert_eq!(pixels, [0xab; 2]);

        let drops_before =
            PHASE2_EXECUTION_STORAGE_DROPS.load(std::sync::atomic::Ordering::Acquire);
        PANIC_NEXT_PHASE2_EXECUTION_AFTER_REQUEST.with(|flag| flag.set(true));
        assert_eq!(
            cugeo_raster_dataset_read_many_v1(
                dataset,
                plan,
                &request,
                1,
                &mut result,
                1,
                ptr::null(),
                &mut receipt,
                &mut error,
            ),
            Code::Internal as u32
        );
        assert_eq!(result.request_id, u64::MAX - 1);
        assert_eq!(receipt.plan_id, u64::MAX - 2);
        assert_eq!(error.code, u32::MAX);
        assert_eq!(pixels, [0xab; 2]);
        assert!(
            PHASE2_EXECUTION_STORAGE_DROPS.load(std::sync::atomic::Ordering::Acquire)
                > drops_before
        );

        assert_eq!(
            cugeo_raster_dataset_read_many_v1(
                dataset,
                plan,
                &request,
                1,
                (&request as *const CReadRequestV1)
                    .cast_mut()
                    .cast::<CReadResultV1>(),
                1,
                ptr::null(),
                &mut receipt,
                &mut error,
            ),
            Code::Buffer as u32
        );
        assert_eq!(request.request_id, 77);
        assert_eq!(receipt.plan_id, u64::MAX - 2);
        assert_eq!(pixels, [0xab; 2]);

        result = std::mem::zeroed();
        result.abi_size = std::mem::size_of::<CReadResultV1>() as u32;
        receipt = std::mem::zeroed();
        receipt.abi_size = std::mem::size_of::<CReadBatchReceiptV1>() as u32;
        error = c_error();
        assert_eq!(
            cugeo_raster_dataset_read_many_v1(
                dataset,
                plan,
                &request,
                1,
                &mut result,
                1,
                ptr::null(),
                &mut receipt,
                &mut error,
            ),
            Code::Io as u32
        );
        assert_eq!(error.code, Code::Io as u32);
        assert_eq!(receipt.completion, C_READ_BATCH_FAILED);
        assert_eq!(receipt.failed_requests, 1);
        assert_eq!(receipt.completed_requests, 0);
        assert_eq!(receipt.completed_prefix, 0);
        assert_eq!(receipt.system_calls, 1);
        assert_eq!(receipt.active_payload_high_water_bytes, 2);
        assert!(receipt.transient_host_high_water_bytes > 0);
        assert_eq!(
            receipt.retained_plan_requested_bytes,
            retained_plan_requested_bytes
        );
        let (_, expected_execution_bytes, _) = c_read_many_marshalling_accounting(1).unwrap();
        assert_eq!(receipt.execution_allocation_count, 1);
        assert_eq!(
            receipt.execution_allocation_bytes,
            expected_execution_bytes as u64
        );
        assert_eq!(
            receipt.execution_memory_resource,
            C_READ_BATCH_MEMORY_RUST_GLOBAL_ALLOCATOR
        );
        assert_eq!(receipt.execution_requested_byte_accounting_is_exact, 1);
        assert_eq!(receipt.execution_allocator_bytes_are_exact, 0);
        assert_eq!(receipt.execution_allocator_bytes_are_measured, 0);
        assert_eq!(receipt.physical_storage_range_count, 1);
        assert_eq!(receipt.device_bytes, 0);
        assert_eq!(receipt.pinned_host_bytes, 0);
        assert_eq!(receipt.host_to_device_transfer_bytes, 0);
        assert_eq!(receipt.device_to_host_transfer_bytes, 0);
        assert_eq!(receipt.codec_scratch_bytes, 0);
        assert_eq!(receipt.has_read_amplification, 0);
        assert_eq!(receipt.read_amplification, 0.0);
        assert_eq!(result.request_id, 77);
        assert_eq!(result.status, C_READ_FAILED);
        assert_eq!(pixels, [0xab; 2]);
        cugeo_raster_read_batch_plan_release_v1(plan);
        cugeo_raster_dataset_release_v1(dataset);
    }
    fs::remove_file(path).unwrap();
}

#[test]
fn native_c_plan_and_execution_cover_signed_and_float64_samples() {
    let cases = [
        (
            C_SAMPLE_INT16,
            16,
            2,
            [(-2_i16).to_le_bytes(), 300_i16.to_le_bytes()].concat(),
            [(-2_i16).to_ne_bytes(), 300_i16.to_ne_bytes()].concat(),
        ),
        (
            C_SAMPLE_INT32,
            32,
            2,
            [(-20_i32).to_le_bytes(), 100_000_i32.to_le_bytes()].concat(),
            [(-20_i32).to_ne_bytes(), 100_000_i32.to_ne_bytes()].concat(),
        ),
        (
            C_SAMPLE_FLOAT64,
            64,
            3,
            [1.25_f64.to_le_bytes(), (-2.5_f64).to_le_bytes()].concat(),
            [1.25_f64.to_ne_bytes(), (-2.5_f64).to_ne_bytes()].concat(),
        ),
    ];
    for (sample_type, bits, sample_format, payload, expected) in cases {
        let path = std::env::temp_dir().join(format!(
            "cugeo-raster-ffi-native-{}-{sample_type}.tif",
            std::process::id()
        ));
        fs::write(&path, native_scalar_tiff(bits, sample_format, &payload)).unwrap();
        let c_path = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let mut dataset = ptr::null_mut();
        let mut error = c_error();
        let mut storage = vec![0_u64; expected.len().div_ceil(8)];
        let element = usize::from(bits / 8);
        let destination = CNativeRasterV1 {
            abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
            flags: 0,
            sample_type,
            residency: C_RESIDENCY_HOST,
            data: storage.as_mut_ptr().cast(),
            extent_bytes: expected.len(),
            width: 2,
            height: 1,
            bands: 1,
            row_stride_bytes: 2 * element,
            pixel_stride_bytes: element,
            band_stride_bytes: element,
            reserved: [0; 4],
        };
        let window = CWindow {
            abi_size: std::mem::size_of::<CWindow>() as u32,
            reserved: 0,
            x: 0,
            y: 0,
            width: 2,
            height: 1,
        };
        let mut plan: CReadPlanV1 = unsafe { std::mem::zeroed() };
        plan.abi_size = std::mem::size_of::<CReadPlanV1>() as u32;
        unsafe {
            assert_eq!(
                cugeo_raster_dataset_open_v1(c_path.as_ptr(), &mut dataset, &mut error),
                Code::Success as u32
            );
            assert_eq!(
                cugeo_raster_dataset_plan_read_v1(
                    dataset,
                    0,
                    &window,
                    &destination,
                    &mut plan,
                    &mut error,
                ),
                Code::Success as u32
            );
            assert_eq!(plan.executable, 1);
            assert_eq!(plan.sample_type, sample_type);
            assert_eq!(
                plan.destination_layout_detail,
                C_LAYOUT_DETAIL_SINGLE_BAND_PACKED
            );
            assert_eq!(
                cugeo_raster_dataset_read_host_v1(dataset, 0, &window, &destination, &mut error,),
                Code::Success as u32
            );
            let output = slice::from_raw_parts(storage.as_ptr().cast::<u8>(), expected.len());
            assert_eq!(output, expected);
            cugeo_raster_dataset_release_v1(dataset);
        }
        fs::remove_file(path).unwrap();
    }
}
