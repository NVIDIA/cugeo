// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn prepared_layout_options(policy: u32, memory_budget_bytes: u64) -> CPreparedLayoutCopyOptionsV1 {
    CPreparedLayoutCopyOptionsV1 {
        abi_size: std::mem::size_of::<CPreparedLayoutCopyOptionsV1>() as u32,
        flags: 0,
        policy,
        max_workers: 2,
        parallel_threshold_bytes: 0,
        memory_budget_bytes,
        reserved: [0; 4],
    }
}

fn prepared_layout_memory_sentinel() -> CPreparedLayoutCopyMemoryV1 {
    CPreparedLayoutCopyMemoryV1 {
        abi_size: std::mem::size_of::<CPreparedLayoutCopyMemoryV1>() as u32,
        flags: 0,
        route: u32::MAX,
        worker_count: u32::MAX,
        worker_thread_count: u32::MAX,
        worker_stack_count: u32::MAX,
        memory_resource: u32::MAX,
        requested_byte_accounting_is_exact: u32::MAX,
        allocator_bytes_are_exact: u32::MAX,
        allocator_bytes_are_measured: u32::MAX,
        owner_control_requested_bytes: u64::MAX,
        worker_stack_bytes: u64::MAX,
        worker_handle_requested_bytes: u64::MAX,
        shared_control_requested_bytes: u64::MAX,
        queue_requested_bytes: u64::MAX,
        retained_allocation_count: u64::MAX,
        retained_heap_requested_bytes: u64::MAX,
        total_retained_host_requested_bytes: u64::MAX,
        minimum_memory_budget_bytes: u64::MAX,
        required_alignment: u64::MAX,
        reserved: [0; 4],
    }
}

fn prepared_layout_receipt_sentinel() -> CPreparedLayoutCopyReceiptV1 {
    CPreparedLayoutCopyReceiptV1 {
        abi_size: std::mem::size_of::<CPreparedLayoutCopyReceiptV1>() as u32,
        flags: 0,
        route: u32::MAX,
        worker_count: u32::MAX,
        copy: layout_receipt(),
        retained_host_requested_bytes: u64::MAX,
        retained_host_high_water_bytes: u64::MAX,
        execution_allocation_count: u64::MAX,
        execution_allocated_bytes: u64::MAX,
        memory_resource: u32::MAX,
        requested_byte_accounting_is_exact: u32::MAX,
        allocator_bytes_are_exact: u32::MAX,
        allocator_bytes_are_measured: u32::MAX,
        reserved: [0; 4],
    }
}

fn prepared_layout_io(source: *mut c_void, destination: *mut c_void) -> CLayoutCopyIoV1 {
    CLayoutCopyIoV1 {
        abi_size: std::mem::size_of::<CLayoutCopyIoV1>() as u32,
        flags: 0,
        source_residency: C_RESIDENCY_HOST,
        destination_residency: C_RESIDENCY_HOST,
        source: layout_raster(source, 12, 4, 1, 3, [12, 3, 1], DataType::U8 as u32),
        destination: layout_raster(destination, 12, 4, 1, 3, [4, 1, 4], DataType::U8 as u32),
        reserved: [0; 4],
    }
}

fn object_bytes<T>(value: &T) -> &[u8] {
    unsafe { slice::from_raw_parts(ptr::from_ref(value).cast::<u8>(), std::mem::size_of::<T>()) }
}

fn assert_prepared_memory_is_semantic_zero(value: &CPreparedLayoutCopyMemoryV1) {
    let mut expected = unsafe { std::mem::zeroed::<CPreparedLayoutCopyMemoryV1>() };
    expected.abi_size = std::mem::size_of::<CPreparedLayoutCopyMemoryV1>() as u32;
    assert_eq!(object_bytes(value), object_bytes(&expected));
}

fn assert_prepared_receipt_is_semantic_zero(value: &CPreparedLayoutCopyReceiptV1) {
    let mut expected = unsafe { std::mem::zeroed::<CPreparedLayoutCopyReceiptV1>() };
    expected.abi_size = std::mem::size_of::<CPreparedLayoutCopyReceiptV1>() as u32;
    expected.copy.abi_size = std::mem::size_of::<CLayoutCopyReceiptV1>() as u32;
    assert_eq!(object_bytes(value), object_bytes(&expected));
}

#[repr(align(8))]
struct AlignedBytes<const N: usize>([u8; N]);

#[test]
fn raster_write_c_abi_validates_profiles_receipts_and_owner_slots() {
    let mut pixels = [7_u8];
    let source = CNativeRasterV1 {
        abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
        flags: 0,
        sample_type: C_SAMPLE_UINT8,
        residency: C_RESIDENCY_HOST,
        data: pixels.as_mut_ptr().cast(),
        extent_bytes: pixels.len(),
        width: 1,
        height: 1,
        bands: 1,
        row_stride_bytes: 1,
        pixel_stride_bytes: 1,
        band_stride_bytes: 1,
        reserved: [0; 4],
    };
    let band = CWriteBandMetadataV1 {
        abi_size: std::mem::size_of::<CWriteBandMetadataV1>() as u32,
        flags: 0,
        color_interpretation: C_COLOR_GRAY,
        extra_sample_status: C_METADATA_ABSENT,
        extra_sample: 0,
        scale_status: C_METADATA_ABSENT,
        offset_status: C_METADATA_ABSENT,
        reserved0: 0,
        scale: 0.0,
        offset: 0.0,
        description: ptr::null(),
        unit: ptr::null(),
        reserved: [0; 2],
    };
    let profile = CRasterWriteProfileV1 {
        abi_size: std::mem::size_of::<CRasterWriteProfileV1>() as u32,
        flags: 0,
        driver: C_WRITE_DRIVER_GEOTIFF,
        sample_type: C_SAMPLE_UINT8,
        width: 1,
        height: 1,
        band_count: 1,
        band_metadata: &band,
        transform_present: 0,
        crs: ptr::null(),
        pixel_interpretation: C_PIXEL_ABSENT,
        nodata_status: C_METADATA_ABSENT,
        compression: C_COMPRESSION_NONE,
        block_layout: C_BLOCK_STRIPS,
        tiff_variant: C_TIFF_WRITE_VARIANT_AUTO,
        block_width: 0,
        block_height: 0,
        rows_per_strip: 1,
        transform: [0.0; 6],
        nodata: 0.0,
        rpc_coefficients: ptr::null(),
        rpc_coefficient_count: 0,
        overview_factors: ptr::null(),
        overview_factor_count: 0,
        overview_resampling: 0,
        reserved0: 0,
        metadata: ptr::null(),
        reserved: [0; 4],
    };
    let mut error = c_error();

    let mut invalid_profile = profile;
    invalid_profile.reserved[2] = 1;
    let mut rejected_plan = 1_usize as *mut CRasterWritePlan;
    let code = unsafe {
        cugeo_raster_raster_write_plan_create_v1(
            &invalid_profile,
            &source,
            &mut rejected_plan,
            &mut error,
        )
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert!(rejected_plan.is_null());

    let mut plan = ptr::null_mut();
    let code = unsafe {
        cugeo_raster_raster_write_plan_create_v1(&profile, &source, &mut plan, &mut error)
    };
    assert_eq!(code, Code::Success as u32);
    assert!(!plan.is_null());

    let path = std::env::temp_dir().join(format!(
        "cugeo-raster-write-ffi-{}-{}.tif",
        std::process::id(),
        pixels[0]
    ));
    let _ = fs::remove_file(&path);
    let path = CString::new(path.to_str().unwrap()).unwrap();
    let mut wrong_size = unsafe { std::mem::zeroed::<CRasterWriteReceiptV1>() };
    wrong_size.abi_size = std::mem::size_of::<CRasterWriteReceiptV1>() as u32 - 1;
    wrong_size.file_bytes = 99;
    let wrong_size_before = object_bytes(&wrong_size).to_vec();
    let code = unsafe {
        cugeo_raster_raster_write_plan_execute_v1(
            plan,
            path.as_ptr(),
            &source,
            std::mem::size_of_val(pixels.as_slice()) as u64,
            0,
            &mut wrong_size,
            &mut error,
        )
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert_eq!(object_bytes(&wrong_size), wrong_size_before);

    let mut bad_reserved = unsafe { std::mem::zeroed::<CRasterWriteReceiptV1>() };
    bad_reserved.abi_size = std::mem::size_of::<CRasterWriteReceiptV1>() as u32;
    bad_reserved.backend = 99;
    let code = unsafe {
        cugeo_raster_raster_write_plan_execute_v1(
            plan,
            path.as_ptr(),
            &source,
            std::mem::size_of_val(pixels.as_slice()) as u64,
            0,
            &mut bad_reserved,
            &mut error,
        )
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert_eq!(bad_reserved.backend, 0);
    assert_eq!(bad_reserved.file_bytes, 0);

    let mut receipt = unsafe { std::mem::zeroed::<CRasterWriteReceiptV1>() };
    receipt.abi_size = std::mem::size_of::<CRasterWriteReceiptV1>() as u32;
    let code = unsafe {
        cugeo_raster_raster_write_plan_execute_v1(
            plan,
            path.as_ptr(),
            &source,
            std::mem::size_of_val(pixels.as_slice()) as u64,
            0,
            &mut receipt,
            &mut error,
        )
    };
    assert_eq!(code, Code::Success as u32);
    assert_eq!(receipt.backend, C_WRITE_BACKEND_PORTABLE_HOST);
    assert_eq!(receipt.reopened, 1);
    assert_eq!(receipt.atomically_published, 1);

    let code = unsafe { cugeo_raster_raster_write_plan_close_v1(&mut plan, &mut error) };
    assert_eq!(code, Code::Success as u32);
    assert!(plan.is_null());
    let code = unsafe { cugeo_raster_raster_write_plan_close_v1(&mut plan, &mut error) };
    assert_eq!(code, Code::Success as u32);
    fs::remove_file(path.to_str().unwrap()).unwrap();
}

#[test]
fn layout_copy_c_abi_is_bit_exact_and_reports_the_selected_path() {
    let mut source = [1_u16, 11, 21, 2, 12, 22, 3, 13, 23, 4, 14, 24];
    let mut destination = [0_u16; 12];
    let io = CLayoutCopyIoV1 {
        abi_size: std::mem::size_of::<CLayoutCopyIoV1>() as u32,
        flags: 0,
        source_residency: C_RESIDENCY_HOST,
        destination_residency: C_RESIDENCY_HOST,
        source: layout_raster(
            source.as_mut_ptr().cast(),
            source.len() * 2,
            2,
            2,
            3,
            [12, 6, 2],
            DataType::U16 as u32,
        ),
        destination: layout_raster(
            destination.as_mut_ptr().cast(),
            destination.len() * 2,
            2,
            2,
            3,
            [4, 2, 8],
            DataType::U16 as u32,
        ),
        reserved: [0; 4],
    };
    let mut receipt = layout_receipt();
    let mut error = c_error();
    let code = unsafe { cugeo_raster_layout_copy_host_v1(&io, &mut receipt, &mut error) };
    assert_eq!(code, Code::Success as u32);
    assert_eq!(destination, [1, 2, 3, 4, 11, 12, 13, 14, 21, 22, 23, 24]);
    assert_eq!(receipt.source_layout, C_LAYOUT_DETAIL_TIGHTLY_PACKED_BIP);
    assert_eq!(
        receipt.destination_layout,
        C_LAYOUT_DETAIL_TIGHTLY_PACKED_BSQ
    );
    assert_eq!(receipt.backend, 1);
    assert_eq!(receipt.path, crate::LayoutCopyPath::BipToBsq3 as u32);
    assert_eq!(receipt.logical_bytes, 24);
    assert_eq!(receipt.output_bytes, 24);
    assert_eq!(receipt.conversion_bytes, 24);
    assert_eq!(receipt.copy_bytes, 24);
    assert_eq!(receipt.allocation_count, 0);
    assert_eq!(receipt.allocated_bytes, 0);
    assert_eq!(receipt.host_to_device_transfer_bytes, 0);
    assert_eq!(receipt.device_to_host_transfer_bytes, 0);
    assert_eq!(receipt.device_to_device_copy_bytes, 0);
}

#[test]
fn layout_copy_c_abi_rejections_are_atomic() {
    let mut source = [1_u8, 2, 3, 4, 5, 6];
    for violation in ["shape", "dtype", "residency", "extent", "overflow", "abi"] {
        let mut destination = [0xa5_u8; 6];
        let before = destination;
        let mut io = CLayoutCopyIoV1 {
            abi_size: std::mem::size_of::<CLayoutCopyIoV1>() as u32,
            flags: 0,
            source_residency: C_RESIDENCY_HOST,
            destination_residency: C_RESIDENCY_HOST,
            source: layout_raster(
                source.as_mut_ptr().cast(),
                source.len(),
                2,
                1,
                3,
                [6, 3, 1],
                DataType::U8 as u32,
            ),
            destination: layout_raster(
                destination.as_mut_ptr().cast(),
                destination.len(),
                2,
                1,
                3,
                [6, 3, 1],
                DataType::U8 as u32,
            ),
            reserved: [0; 4],
        };
        match violation {
            "shape" => io.destination.width = 1,
            "dtype" => io.destination.dtype = DataType::U16 as u32,
            "residency" => io.destination_residency = C_RESIDENCY_CUDA_DEVICE,
            "extent" => io.destination.extent_bytes -= 1,
            "overflow" => {
                io.source.width = usize::MAX;
                io.source.pixel_stride_bytes = usize::MAX;
            }
            "abi" => io.abi_size -= 1,
            _ => unreachable!(),
        }
        let mut receipt = layout_receipt();
        let mut error = c_error();
        let code = unsafe { cugeo_raster_layout_copy_host_v1(&io, &mut receipt, &mut error) };
        assert_ne!(code, Code::Success as u32, "violation={violation}");
        assert_eq!(destination, before, "violation={violation}");
        assert_eq!(receipt.source_layout, 99, "violation={violation}");
        assert_eq!(receipt.logical_bytes, 99, "violation={violation}");
    }
}

#[test]
fn layout_copy_error_alias_does_not_modify_raster_storage() {
    let mut source = [7_u8; std::mem::size_of::<CError>()];
    let mut destination = [0x5a_u64; std::mem::size_of::<CError>() / 8];
    let before = destination;
    let io = CLayoutCopyIoV1 {
        abi_size: std::mem::size_of::<CLayoutCopyIoV1>() as u32,
        flags: 0,
        source_residency: C_RESIDENCY_HOST,
        destination_residency: C_RESIDENCY_HOST,
        source: layout_raster(
            source.as_mut_ptr().cast(),
            source.len(),
            source.len(),
            1,
            1,
            [source.len(), 1, 1],
            DataType::U8 as u32,
        ),
        destination: layout_raster(
            destination.as_mut_ptr().cast(),
            std::mem::size_of_val(&destination),
            std::mem::size_of_val(&destination),
            1,
            1,
            [std::mem::size_of_val(&destination), 1, 1],
            DataType::U8 as u32,
        ),
        reserved: [0; 4],
    };
    let mut receipt = layout_receipt();
    let code = unsafe {
        cugeo_raster_layout_copy_host_v1(
            &io,
            &mut receipt,
            destination.as_mut_ptr().cast::<CError>(),
        )
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert_eq!(destination, before);
    assert_eq!(receipt.source_layout, 99);
}

#[test]
fn prepared_layout_copy_memory_and_create_initialize_outputs_before_ordinary_failures() {
    let mut source = [1_u8; 12];
    let mut destination = [0xa5_u8; 12];
    let destination_before = destination;
    let io = prepared_layout_io(source.as_mut_ptr().cast(), destination.as_mut_ptr().cast());
    let valid_options = prepared_layout_options(PreparedLayoutCopyPolicy::Serial as u32, u64::MAX);
    let mut error = c_error();

    let mut memory = prepared_layout_memory_sentinel();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_memory_v1(&io, ptr::null(), &mut memory, &mut error)
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert_prepared_memory_is_semantic_zero(&memory);

    for violation in [
        "options-size",
        "options-flags",
        "options-reserved",
        "policy",
    ] {
        let mut options = valid_options;
        match violation {
            "options-size" => options.abi_size -= 1,
            "options-flags" => options.flags = 1,
            "options-reserved" => options.reserved[2] = 1,
            "policy" => options.policy = u32::MAX,
            _ => unreachable!(),
        }
        let mut memory = prepared_layout_memory_sentinel();
        let code = unsafe {
            cugeo_raster_prepared_layout_copy_host_memory_v1(&io, &options, &mut memory, &mut error)
        };
        assert_ne!(code, Code::Success as u32, "violation={violation}");
        assert_prepared_memory_is_semantic_zero(&memory);
    }

    for violation in ["io-reserved", "raster-size", "raster-null"] {
        let mut invalid_io = io;
        match violation {
            "io-reserved" => invalid_io.reserved[1] = 1,
            "raster-size" => invalid_io.source.abi_size -= 1,
            "raster-null" => invalid_io.source.data = ptr::null_mut(),
            _ => unreachable!(),
        }
        let mut memory = prepared_layout_memory_sentinel();
        let code = unsafe {
            cugeo_raster_prepared_layout_copy_host_memory_v1(
                &invalid_io,
                &valid_options,
                &mut memory,
                &mut error,
            )
        };
        assert_ne!(code, Code::Success as u32, "violation={violation}");
        assert_prepared_memory_is_semantic_zero(&memory);
    }

    let mut wrong_size = prepared_layout_memory_sentinel();
    wrong_size.abi_size -= 1;
    let wrong_size_before = object_bytes(&wrong_size).to_vec();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_memory_v1(
            &io,
            &valid_options,
            &mut wrong_size,
            &mut error,
        )
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert_eq!(object_bytes(&wrong_size), wrong_size_before);

    let mut bad_output_header = prepared_layout_memory_sentinel();
    bad_output_header.flags = 1;
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_memory_v1(
            &io,
            &valid_options,
            &mut bad_output_header,
            &mut error,
        )
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert_prepared_memory_is_semantic_zero(&bad_output_header);

    for violation in ["null-options", "invalid-raster", "io-reserved", "budget"] {
        let mut invalid_io = io;
        let mut options = valid_options;
        let options_pointer = if violation == "null-options" {
            ptr::null()
        } else {
            &options
        };
        match violation {
            "null-options" => {}
            "invalid-raster" => invalid_io.destination.abi_size -= 1,
            "io-reserved" => invalid_io.reserved[0] = 1,
            "budget" => options.memory_budget_bytes = 0,
            _ => unreachable!(),
        }
        let mut output = 1_usize as *mut CPreparedLayoutCopyHost;
        let mut memory = prepared_layout_memory_sentinel();
        let code = unsafe {
            cugeo_raster_prepared_layout_copy_host_create_v1(
                &invalid_io,
                options_pointer,
                &mut output,
                &mut memory,
                &mut error,
            )
        };
        assert_ne!(code, Code::Success as u32, "violation={violation}");
        assert!(output.is_null(), "violation={violation}");
        assert_prepared_memory_is_semantic_zero(&memory);
        assert_eq!(destination, destination_before, "violation={violation}");
    }

    let mut output = 1_usize as *mut CPreparedLayoutCopyHost;
    let mut wrong_size = prepared_layout_memory_sentinel();
    wrong_size.abi_size -= 1;
    let wrong_size_before = object_bytes(&wrong_size).to_vec();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_create_v1(
            &io,
            &valid_options,
            &mut output,
            &mut wrong_size,
            &mut error,
        )
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert!(output.is_null());
    assert_eq!(object_bytes(&wrong_size), wrong_size_before);
}

#[test]
fn prepared_layout_copy_execute_initializes_receipt_before_ordinary_failures() {
    let mut source = [7_u8; 12];
    let mut destination = [0xa5_u8; 12];
    let destination_before = destination;
    let io = prepared_layout_io(source.as_mut_ptr().cast(), destination.as_mut_ptr().cast());
    let options = prepared_layout_options(PreparedLayoutCopyPolicy::Serial as u32, u64::MAX);
    let mut memory = prepared_layout_memory_sentinel();
    let mut prepared = ptr::null_mut();
    let mut error = c_error();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_create_v1(
            &io,
            &options,
            &mut prepared,
            &mut memory,
            &mut error,
        )
    };
    assert_eq!(code, Code::Success as u32);
    assert!(!prepared.is_null());

    for violation in [
        "null-owner",
        "io-reserved",
        "invalid-raster",
        "receipt-flags",
    ] {
        let mut invalid_io = io;
        let mut receipt = prepared_layout_receipt_sentinel();
        let owner = if violation == "null-owner" {
            ptr::null()
        } else {
            prepared
        };
        match violation {
            "null-owner" => {}
            "io-reserved" => invalid_io.reserved[3] = 1,
            "invalid-raster" => invalid_io.source.abi_size -= 1,
            "receipt-flags" => receipt.copy.flags = 1,
            _ => unreachable!(),
        }
        let code = unsafe {
            cugeo_raster_prepared_layout_copy_host_execute_v1(
                owner,
                &invalid_io,
                &mut receipt,
                &mut error,
            )
        };
        assert_ne!(code, Code::Success as u32, "violation={violation}");
        assert_prepared_receipt_is_semantic_zero(&receipt);
        assert_eq!(destination, destination_before, "violation={violation}");
    }

    for violation in ["outer-size", "nested-size"] {
        let mut receipt = prepared_layout_receipt_sentinel();
        match violation {
            "outer-size" => receipt.abi_size -= 1,
            "nested-size" => receipt.copy.abi_size -= 1,
            _ => unreachable!(),
        }
        let before = object_bytes(&receipt).to_vec();
        let code = unsafe {
            cugeo_raster_prepared_layout_copy_host_execute_v1(
                prepared,
                &io,
                &mut receipt,
                &mut error,
            )
        };
        assert_eq!(code, Code::InvalidArgument as u32, "violation={violation}");
        assert_eq!(object_bytes(&receipt), before, "violation={violation}");
        assert_eq!(destination, destination_before, "violation={violation}");
    }

    let guard = unsafe { (*prepared).plan.lock_execution_for_test() };
    let mut receipt = prepared_layout_receipt_sentinel();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_execute_v1(prepared, &io, &mut receipt, &mut error)
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert_prepared_receipt_is_semantic_zero(&receipt);
    assert_eq!(destination, destination_before);
    drop(guard);

    unsafe { cugeo_raster_prepared_layout_copy_host_release_v1(prepared) };
}

#[test]
fn prepared_layout_copy_alias_rejections_leave_every_output_untouched() {
    let mut source = [3_u8; 12];
    let mut destination = [0x5a_u8; 12];
    let io = prepared_layout_io(source.as_mut_ptr().cast(), destination.as_mut_ptr().cast());
    let options = prepared_layout_options(PreparedLayoutCopyPolicy::Serial as u32, u64::MAX);
    let mut error = c_error();

    // Query input controls aliasing each other must not initialize a
    // separate, otherwise valid output record.
    let mut memory = prepared_layout_memory_sentinel();
    let memory_before = object_bytes(&memory).to_vec();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_memory_v1(
            &io,
            ptr::from_ref(&io).cast::<CPreparedLayoutCopyOptionsV1>(),
            &mut memory,
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);
    assert_eq!(object_bytes(&memory), memory_before);

    let mut create_output = 1_usize as *mut CPreparedLayoutCopyHost;
    let mut create_memory = prepared_layout_memory_sentinel();
    let create_memory_before = object_bytes(&create_memory).to_vec();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_create_v1(
            &io,
            ptr::from_ref(&io).cast::<CPreparedLayoutCopyOptionsV1>(),
            &mut create_output,
            &mut create_memory,
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);
    assert_eq!(create_output as usize, 1);
    assert_eq!(object_bytes(&create_memory), create_memory_before);

    let mut aliased_options = options;
    let aliased_options_before = object_bytes(&aliased_options).to_vec();
    let mut create_memory = prepared_layout_memory_sentinel();
    let create_memory_before = object_bytes(&create_memory).to_vec();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_create_v1(
            &io,
            &aliased_options,
            aliased_options
                .reserved
                .as_mut_ptr()
                .cast::<*mut CPreparedLayoutCopyHost>(),
            &mut create_memory,
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);
    assert_eq!(object_bytes(&aliased_options), aliased_options_before);
    assert_eq!(object_bytes(&create_memory), create_memory_before);

    // Each output/input-control overlap is rejected before either side is
    // changed, including a same-address options/memory record.
    let mut options_memory = AlignedBytes::<{ std::mem::size_of::<CPreparedLayoutCopyMemoryV1>() }>(
        [0xa5; std::mem::size_of::<CPreparedLayoutCopyMemoryV1>()],
    );
    let options_pointer = options_memory
        .0
        .as_mut_ptr()
        .cast::<CPreparedLayoutCopyOptionsV1>();
    unsafe { options_pointer.write(options) };
    let before = options_memory.0;
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_memory_v1(
            &io,
            options_pointer,
            options_pointer.cast::<CPreparedLayoutCopyMemoryV1>(),
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);
    assert_eq!(options_memory.0, before);

    let mut io_memory = AlignedBytes::<{ std::mem::size_of::<CLayoutCopyIoV1>() }>(
        [0xa5; std::mem::size_of::<CLayoutCopyIoV1>()],
    );
    let io_pointer = io_memory.0.as_mut_ptr().cast::<CLayoutCopyIoV1>();
    unsafe { io_pointer.write(io) };
    let before = io_memory.0;
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_memory_v1(
            io_pointer,
            &options,
            io_pointer.cast::<CPreparedLayoutCopyMemoryV1>(),
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);
    assert_eq!(io_memory.0, before);

    // Output records aliasing raster storage are likewise atomic.
    let mut raster_storage = AlignedBytes::<192>([0xa5; 192]);
    let mut raster_io = prepared_layout_io(
        source.as_mut_ptr().cast(),
        raster_storage.0.as_mut_ptr().cast(),
    );
    raster_io.destination.extent_bytes = raster_storage.0.len();
    let memory_pointer = raster_storage
        .0
        .as_mut_ptr()
        .cast::<CPreparedLayoutCopyMemoryV1>();
    unsafe { memory_pointer.write(prepared_layout_memory_sentinel()) };
    let before = raster_storage.0;
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_memory_v1(
            &raster_io,
            &options,
            memory_pointer,
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);
    assert_eq!(raster_storage.0, before);

    // Error/output alias detection applies even when IO itself is null.
    let mut error_memory =
        AlignedBytes::<{ std::mem::size_of::<CError>() }>([0xa5; std::mem::size_of::<CError>()]);
    let error_pointer = error_memory.0.as_mut_ptr().cast::<CError>();
    let memory_pointer = error_memory
        .0
        .as_mut_ptr()
        .cast::<CPreparedLayoutCopyMemoryV1>();
    unsafe { memory_pointer.write(prepared_layout_memory_sentinel()) };
    let before = error_memory.0;
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_memory_v1(
            ptr::null(),
            &options,
            memory_pointer,
            error_pointer,
        )
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert_eq!(error_memory.0, before);

    // Create's handle output and memory output may not alias; neither is
    // initialized when they do.
    let mut output_memory = AlignedBytes::<{ std::mem::size_of::<CPreparedLayoutCopyMemoryV1>() }>(
        [0xa5; std::mem::size_of::<CPreparedLayoutCopyMemoryV1>()],
    );
    let memory_pointer = output_memory
        .0
        .as_mut_ptr()
        .cast::<CPreparedLayoutCopyMemoryV1>();
    unsafe { memory_pointer.write(prepared_layout_memory_sentinel()) };
    let before = output_memory.0;
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_create_v1(
            &io,
            &options,
            memory_pointer.cast::<*mut CPreparedLayoutCopyHost>(),
            memory_pointer,
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);
    assert_eq!(output_memory.0, before);

    // A handle output inside raster storage also leaves both that storage
    // and the separate memory record untouched.
    let mut handle_raster = AlignedBytes::<16>([0xa5; 16]);
    let handle_before = handle_raster.0;
    let mut handle_io = io;
    handle_io.destination.data = handle_raster.0.as_mut_ptr().cast();
    handle_io.destination.extent_bytes = handle_raster.0.len();
    let mut memory = prepared_layout_memory_sentinel();
    let memory_before = object_bytes(&memory).to_vec();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_create_v1(
            &handle_io,
            &options,
            handle_raster
                .0
                .as_mut_ptr()
                .cast::<*mut CPreparedLayoutCopyHost>(),
            &mut memory,
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);
    assert_eq!(handle_raster.0, handle_before);
    assert_eq!(object_bytes(&memory), memory_before);

    // Create a real owner for the execute alias cases.
    let mut memory = prepared_layout_memory_sentinel();
    let mut prepared = ptr::null_mut();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_create_v1(
            &io,
            &options,
            &mut prepared,
            &mut memory,
            &mut error,
        )
    };
    assert_eq!(code, Code::Success as u32);

    let mut io_receipt = AlignedBytes::<{ std::mem::size_of::<CPreparedLayoutCopyReceiptV1>() }>(
        [0xa5; std::mem::size_of::<CPreparedLayoutCopyReceiptV1>()],
    );
    let io_pointer = io_receipt.0.as_mut_ptr().cast::<CLayoutCopyIoV1>();
    unsafe { io_pointer.write(io) };
    let before = io_receipt.0;
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_execute_v1(
            prepared,
            io_pointer,
            io_pointer.cast::<CPreparedLayoutCopyReceiptV1>(),
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);
    assert_eq!(io_receipt.0, before);

    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_execute_v1(
            prepared,
            &io,
            prepared.cast::<CPreparedLayoutCopyReceiptV1>(),
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);

    let mut receipt_raster = AlignedBytes::<{ std::mem::size_of::<CPreparedLayoutCopyReceiptV1>() }>(
        [0xa5; std::mem::size_of::<CPreparedLayoutCopyReceiptV1>()],
    );
    let mut receipt_io = io;
    receipt_io.destination.data = receipt_raster.0.as_mut_ptr().cast();
    receipt_io.destination.extent_bytes = 12;
    let before = receipt_raster.0;
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_execute_v1(
            prepared,
            &receipt_io,
            receipt_raster
                .0
                .as_mut_ptr()
                .cast::<CPreparedLayoutCopyReceiptV1>(),
            &mut error,
        )
    };
    assert_eq!(code, Code::Buffer as u32);
    assert_eq!(receipt_raster.0, before);

    // The rejected prepared/receipt overlap did not corrupt the owner.
    let mut receipt = prepared_layout_receipt_sentinel();
    let code = unsafe {
        cugeo_raster_prepared_layout_copy_host_execute_v1(prepared, &io, &mut receipt, &mut error)
    };
    assert_eq!(code, Code::Success as u32);
    unsafe { cugeo_raster_prepared_layout_copy_host_release_v1(prepared) };
}
