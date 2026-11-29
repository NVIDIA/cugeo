// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn run_native_live_literal_projection(rows: usize, foreign_current_context: bool) {
    let native = NativeApi::load();
    let sdk = sdk_identity(&native);
    let mut build = CugeoGeometryCudfBuildIdentityInfo {
        component_count: 0,
        components: ptr::null(),
        complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ..CugeoGeometryCudfBuildIdentityInfo::new()
    };
    let mut diag = diagnostic();
    assert_eq!(
        native.get_build_identity(&mut build, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let (provider, profile) = (sdk.provider.as_slice(), sdk.profile.as_slice());
    let pinned_host_bytes = env::var("CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES")
        .map(|value| value.parse::<u64>().unwrap())
        .unwrap_or(0);
    let context_desc = CugeoGeometryCudfContextDesc {
        device_ordinal: 0,
        pinned_host_policy: if pinned_host_bytes == 0 {
            CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE
        } else {
            CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE
        },
        process_id: u64::from(std::process::id()),
        maximum_rows: 16,
        input_device_bytes: 1024 * 1024,
        spatial_device_bytes: 0,
        relational_device_bytes: 1024 * 1024,
        export_device_bytes: 1024 * 1024,
        composite_device_bytes: 3 * 1024 * 1024 + 16,
        pinned_host_bytes,
        device_memory_limit_bytes: 0,
        spatial_provider: CugeoGeometryCudfBytes {
            data: provider.as_ptr(),
            size: provider.len() as u64,
        },
        spatial_profile: CugeoGeometryCudfBytes {
            data: profile.as_ptr(),
            size: profile.len() as u64,
        },
        spatial_qualification_digest: sdk.qualification,
        complete_backend_digest: build.complete_backend_digest,
        device_allocator: ptr::null(),
        host_allocator: ptr::null(),
        ..CugeoGeometryCudfContextDesc::new()
    };
    let mut context = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.create_context(&context_desc, &mut context, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    // Context creation wraps libcudf's process pinned resource in the
    // backend's pageable fallback; later native work must not replace it.
    native.capture_pinned_resource();
    let mut context_info = CugeoGeometryCudfContextInfo {
        device_ordinal: -1,
        pinned_host_policy: 0,
        process_id: 0,
        maximum_rows: 0,
        input_device_bytes: 0,
        spatial_device_bytes: 0,
        relational_device_bytes: 0,
        export_device_bytes: 0,
        composite_device_bytes: 0,
        pinned_host_bytes: 0,
        device_memory_limit_bytes: 0,
        cuda_context: 0,
        execution_stream: 0,
        context_identity: CugeoGeometryCudfIdentity::ZERO,
        spatial_qualification_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ..CugeoGeometryCudfContextInfo::new()
    };
    diag = diagnostic();
    assert_eq!(
        native.context_info(context, &mut context_info, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );

    let owned = literal_projection_fixture();
    let mut program_desc = owned.descriptor();
    program_desc.required_backend_digest = build.complete_backend_digest;
    let mut program = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.compile_public(
            b"cugeo_geometry_cudf_program_compile_records\0",
            context,
            &program_desc,
            &mut program,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let mut program_info = program_info(0);
    diag = diagnostic();
    assert_eq!(
        native.program_info(program, &mut program_info, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );

    let cuda = CudaDriver::load();
    let foreign_context = foreign_current_context.then(|| {
        let device_count = cuda.device_count();
        let foreign_device = if device_count > 1 {
            (context_info.device_ordinal + 1).rem_euclid(device_count)
        } else {
            context_info.device_ordinal
        };
        let context = cuda.create_secondary_context(foreign_device);
        assert_ne!(context, context_info.cuda_context);
        context
    });
    let producer_stream = cuda.create_stream(context_info.cuda_context);
    let input_owner = literal_projection_input(rows);
    let mut table_desc = input_owner.descriptor();
    let host = unsafe { *table_desc.columns };
    let values = if host.values_bytes == 0 {
        0
    } else {
        let allocation = cuda.allocate(context_info.cuda_context, host.values_bytes as usize);
        cuda.copy_to_device_async(
            context_info.cuda_context,
            producer_stream,
            allocation,
            host.values,
            host.values_bytes as usize,
        );
        allocation
    };
    let cuda_access = CugeoGeometryCudfCudaAccess {
        device_ordinal: context_info.device_ordinal,
        producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM,
        cuda_context: context_info.cuda_context,
        producer_handle: producer_stream,
        context_identity: context_info.context_identity,
        producer_identity: CugeoGeometryCudfIdentity::new(201, 202),
        ..CugeoGeometryCudfCudaAccess::new()
    };
    let owner_calls = Box::new(AtomicUsize::new(0));
    let owner_desc = CugeoGeometryCudfExternalOwnerDesc {
        state: ptr::from_ref(owner_calls.as_ref()).cast_mut().cast(),
        release: Some(counting_owner_callback),
        ..CugeoGeometryCudfExternalOwnerDesc::new()
    };
    let mut device_owner = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.create_external_owner(&owner_desc, &mut device_owner, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let mut device_column = host;
    device_column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    device_column.values = values as usize as *const c_void;
    device_column.storage_owner = device_owner;
    device_column.cuda = &cuda_access;
    table_desc.columns = &device_column;
    let mut table = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.import_table(context, &table_desc, &mut table, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    native.release_external_owner(device_owner);
    assert_eq!(owner_calls.load(Ordering::Acquire), 0);

    let execution_input = CugeoGeometryCudfExecutionInput {
        input_id: table_desc.input_id,
        read_id: sole_read(&owned),
        table,
        table_version: table_desc.table_version,
        table_owner: table_desc.table_owner,
        ..CugeoGeometryCudfExecutionInput::new()
    };
    let mut envelopes = std::array::from_fn::<_, 4, _>(|index| CugeoGeometryCudfMemoryEnvelope {
        domain: CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + index as u32,
        bytes: if index == 2 || index == 3 { 4096 } else { 0 },
        ..CugeoGeometryCudfMemoryEnvelope::new()
    });
    let mut execute = CugeoGeometryCudfExecuteDesc {
        input_count: 1,
        inputs: &execution_input,
        envelope_count: envelopes.len() as u64,
        envelopes: envelopes.as_ptr(),
        parameter_count: 0,
        parameters: ptr::null(),
        expected_program_identity: program_info.program_identity,
        result_version: CugeoGeometryCudfIdentity::new(203, 204),
        result_owner: CugeoGeometryCudfIdentity::new(205, 206),
        result_row_domain_version: table_desc.row_domain_version,
        result_row_domain_owner: table_desc.row_domain_owner,
        result_contract: CugeoGeometryCudfResultContractIdentity {

            algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
            result_contract: program_info.result_contract_digest,
            physical_program_seal: program_info.physical_program_seal,
        },
        ..CugeoGeometryCudfExecuteDesc::new()
    };

    if rows != 0 {
        envelopes[2].bytes = 256;
        execute.envelopes = envelopes.as_ptr();
        let mut rejected = ptr::null_mut();
        diag = diagnostic();
        let status = match foreign_context {
            Some(foreign) => cuda.with_current(foreign, || {
                native.execute(context, program, &execute, &mut rejected, &mut diag)
            }),
            None => native.execute(context, program, &execute, &mut rejected, &mut diag),
        };
        assert_eq!(status, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
        assert!(rejected.is_null());
        let failed = native.context_memory_telemetry(context);
        assert_eq!(failed.live_queries, 0);
        assert_eq!(failed.live_result_reservations, 0);
    }

    // The stage executor stages each literal column and its mask through
    // relational scratch before publishing the owned result.
    envelopes[2].bytes = 64 * 1024;
    execute.envelopes = envelopes.as_ptr();

    let mut result = ptr::null_mut();
    diag = diagnostic();
    let status = match foreign_context {
        Some(foreign) => cuda.with_current(foreign, || {
            native.execute(context, program, &execute, &mut result, &mut diag)
        }),
        None => native.execute(context, program, &execute, &mut result, &mut diag),
    };
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert!(!result.is_null());
    // The result stays readable after the caller releases its table and
    // program. Whether the input owner has run while the result is live is
    // unspecified (api.h); it runs once, by the time the result is released.
    native.release_table(table);
    native.release_program(program);
    assert!(owner_calls.load(Ordering::Acquire) <= 1);
    poison_released_input(
        &cuda,
        context_info.cuda_context,
        producer_stream,
        &owner_calls,
        &[(values, host.values_bytes as usize)],
    );

    let mut info = CugeoGeometryCudfResultInfo {
        shape: 0,
        residency: 0,
        row_count: 0,
        column_count: 0,
        contract: CugeoGeometryCudfResultContractIdentity {

            algorithm: 0,
            result_contract: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        },
        result_version: CugeoGeometryCudfIdentity::ZERO,
        result_owner: CugeoGeometryCudfIdentity::ZERO,
        row_domain_version: CugeoGeometryCudfIdentity::ZERO,
        row_domain_owner: CugeoGeometryCudfIdentity::ZERO,
        retained_device_bytes: 0,
        retained_host_bytes: 0,
        ..CugeoGeometryCudfResultInfo::new()
    };
    diag = diagnostic();
    assert_eq!(
        native.result_info(result, &mut info, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert_eq!((info.row_count, info.column_count), (rows as u64, 7));
    if rows == 0 {
        assert_eq!(info.retained_device_bytes, 0);
    } else {
        assert!(info.retained_device_bytes > host.values_bytes);
    }

    let consumer = CugeoGeometryCudfCudaConsumer {
        device_ordinal: context_info.device_ordinal,
        cuda_context: context_info.cuda_context,
        consumer_stream: producer_stream,
        context_identity: context_info.context_identity,
        ..CugeoGeometryCudfCudaConsumer::new()
    };
    let mut device_view = CugeoGeometryCudfTableView {
        shape: 0,
        row_count: 0,
        column_count: 0,
        columns: ptr::null(),
        contract: CugeoGeometryCudfResultContractIdentity {

            algorithm: 0,
            result_contract: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        },
        ..CugeoGeometryCudfTableView::new()
    };
    let mut lease = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.borrow_result_cuda(result, &consumer, &mut device_view, &mut lease, &mut diag,),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert!(!lease.is_null());
    assert_eq!(
        (device_view.row_count, device_view.column_count),
        (rows as u64, 7)
    );
    let device_columns = unsafe {
        std::slice::from_raw_parts(device_view.columns, device_view.column_count as usize)
    };
    if rows != 0 {
        // The projected field is an owned copy, not the caller's buffer.
        assert_ne!(device_columns[1].values as usize, values as usize);
    }
    assert_eq!(device_columns[3].values_bytes, rows as u64);
    assert_eq!(device_columns[6].values_bytes, rows as u64);
    assert_eq!(device_columns[3].values.is_null(), rows == 0);
    assert_eq!(device_columns[6].values.is_null(), rows == 0);
    diag = diagnostic();
    assert_eq!(native.release_result_lease(lease, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);

    let result_boundary = owned.boundaries().last().unwrap();
    let offset = result_boundary.field_offset as usize;
    let result_fields = &owned.fields()[offset..offset + result_boundary.field_count as usize];
    let mut float_bits = vec![0_u64; rows];
    let mut field = vec![0_i32; rows];
    let mut missing = vec![i64::MAX; rows];
    let mut missing_validity = vec![0xff_u8; rows];
    let mut truth = vec![0_u8; rows];
    let mut small = vec![0_i32; rows];
    let mut large = vec![0_i64; rows];
    let mut truth_again = vec![0_u8; rows];
    let mut field_validity = vec![0xff_u8; rows];
    let values_ptr = |pointer: *mut c_void, bytes: usize| {
        if bytes == 0 {
            ptr::null_mut()
        } else {
            pointer
        }
    };
    let mut columns = [
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: result_fields[0].field_id,
            logical_type: result_fields[0].logical_type,
            decimal_precision: result_fields[0].decimal_precision,
            decimal_scale: result_fields[0].decimal_scale,
            time_unit: result_fields[0].time_unit,
            timestamp_adjusted_to_utc: result_fields[0].timestamp_adjusted_to_utc,
            type_digest: result_fields[0].type_digest,
            nullable: 0,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[0].name,
            row_count: rows as u64,
            values: values_ptr(float_bits.as_mut_ptr().cast(), rows * size_of::<u64>()),
            values_bytes: (rows * size_of::<u64>()) as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: ptr::null_mut(),
            validity_bytes: 0,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: result_fields[1].field_id,
            logical_type: result_fields[1].logical_type,
            decimal_precision: result_fields[1].decimal_precision,
            decimal_scale: result_fields[1].decimal_scale,
            time_unit: result_fields[1].time_unit,
            timestamp_adjusted_to_utc: result_fields[1].timestamp_adjusted_to_utc,
            type_digest: result_fields[1].type_digest,
            nullable: 1,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[1].name,
            row_count: rows as u64,
            values: values_ptr(field.as_mut_ptr().cast(), rows * size_of::<i32>()),
            values_bytes: (rows * size_of::<i32>()) as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: values_ptr(field_validity.as_mut_ptr().cast(), rows).cast(),
            validity_bytes: rows as u64,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: result_fields[2].field_id,
            logical_type: result_fields[2].logical_type,
            decimal_precision: result_fields[2].decimal_precision,
            decimal_scale: result_fields[2].decimal_scale,
            time_unit: result_fields[2].time_unit,
            timestamp_adjusted_to_utc: result_fields[2].timestamp_adjusted_to_utc,
            type_digest: result_fields[2].type_digest,
            nullable: 1,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[2].name,
            row_count: rows as u64,
            values: values_ptr(missing.as_mut_ptr().cast(), rows * size_of::<i64>()),
            values_bytes: (rows * size_of::<i64>()) as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: values_ptr(missing_validity.as_mut_ptr().cast(), rows).cast(),
            validity_bytes: rows as u64,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: result_fields[3].field_id,
            logical_type: result_fields[3].logical_type,
            decimal_precision: result_fields[3].decimal_precision,
            decimal_scale: result_fields[3].decimal_scale,
            time_unit: result_fields[3].time_unit,
            timestamp_adjusted_to_utc: result_fields[3].timestamp_adjusted_to_utc,
            type_digest: result_fields[3].type_digest,
            nullable: 0,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[3].name,
            row_count: rows as u64,
            values: values_ptr(truth.as_mut_ptr().cast(), rows),
            values_bytes: rows as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: ptr::null_mut(),
            validity_bytes: 0,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: result_fields[4].field_id,
            logical_type: result_fields[4].logical_type,
            decimal_precision: result_fields[4].decimal_precision,
            decimal_scale: result_fields[4].decimal_scale,
            time_unit: result_fields[4].time_unit,
            timestamp_adjusted_to_utc: result_fields[4].timestamp_adjusted_to_utc,
            type_digest: result_fields[4].type_digest,
            nullable: 0,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[4].name,
            row_count: rows as u64,
            values: values_ptr(small.as_mut_ptr().cast(), rows * size_of::<i32>()),
            values_bytes: (rows * size_of::<i32>()) as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: ptr::null_mut(),
            validity_bytes: 0,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: result_fields[5].field_id,
            logical_type: result_fields[5].logical_type,
            decimal_precision: result_fields[5].decimal_precision,
            decimal_scale: result_fields[5].decimal_scale,
            time_unit: result_fields[5].time_unit,
            timestamp_adjusted_to_utc: result_fields[5].timestamp_adjusted_to_utc,
            type_digest: result_fields[5].type_digest,
            nullable: 0,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[5].name,
            row_count: rows as u64,
            values: values_ptr(large.as_mut_ptr().cast(), rows * size_of::<i64>()),
            values_bytes: (rows * size_of::<i64>()) as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: ptr::null_mut(),
            validity_bytes: 0,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: result_fields[6].field_id,
            logical_type: result_fields[6].logical_type,
            decimal_precision: result_fields[6].decimal_precision,
            decimal_scale: result_fields[6].decimal_scale,
            time_unit: result_fields[6].time_unit,
            timestamp_adjusted_to_utc: result_fields[6].timestamp_adjusted_to_utc,
            type_digest: result_fields[6].type_digest,
            nullable: 0,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[6].name,
            row_count: rows as u64,
            values: values_ptr(truth_again.as_mut_ptr().cast(), rows),
            values_bytes: rows as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: ptr::null_mut(),
            validity_bytes: 0,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
    ];
    let mut output = CugeoGeometryCudfMutableHostTableDesc {
        shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        row_count: rows as u64,
        column_count: columns.len() as u64,
        columns: columns.as_mut_ptr(),
        ..CugeoGeometryCudfMutableHostTableDesc::new()
    };
    diag = diagnostic();
    assert_eq!(
        native.result_to_host(result, &mut output, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert_eq!(float_bits, vec![0x7ff8_0000_0000_0042; rows]);
    assert_eq!(
        field,
        (0..rows).map(|value| value as i32 + 7).collect::<Vec<_>>()
    );
    assert_eq!(field_validity, vec![1; rows]);
    assert_eq!(missing_validity, vec![0; rows]);
    assert_eq!(truth, vec![1; rows]);
    assert_eq!(small, vec![i32::MIN; rows]);
    assert_eq!(large, vec![i64::MIN + 17; rows]);
    assert_eq!(truth_again, truth);

    native.release_result(result);
    assert_eq!(owner_calls.load(Ordering::Acquire), 1);
    let retired = native.context_memory_telemetry(context);
    assert_eq!(retired.live_queries, 0);
    assert_eq!(retired.live_result_reservations, 0);
    assert_eq!(
        retired.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_RESULT_RELATIONAL].live,
        0
    );
    if values != 0 {
        cuda.free(context_info.cuda_context, values);
    }
    cuda.destroy_stream(context_info.cuda_context, producer_stream);
    if let Some(foreign) = foreign_context {
        cuda.destroy_context(foreign);
    }
    native.verify_pinned_resource();
    native.release_context(context);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_literal_projection_materializes_and_exports_host() {
    run_native_live_literal_projection(3, false);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_literal_projection_zero_rows_exports_empty_columns() {
    run_native_live_literal_projection(0, false);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_literal_projection_restores_foreign_current_context() {
    run_native_live_literal_projection(3, true);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_direct_projection_executes_and_exports_host() {
    run_native_live_direct_projection(false);
    if env::var_os("CUGEO_GEOMETRY_CUDF_TEST_RELEASE_ALL_CALLERS_BEFORE_CONSUMERS")
        .is_some_and(|value| value == "1")
    {
        run_native_live_direct_projection(true);
    }
}
