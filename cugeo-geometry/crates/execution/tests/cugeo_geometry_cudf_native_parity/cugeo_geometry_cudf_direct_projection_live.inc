// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct MetadataSchemaRoot(ArrowSchema);

// SAFETY: cugeo_geometry_cudf_result_export_arrow_schema retains its native owner and permits
// release on any thread of the creating process; the DSO outlives the join.
unsafe impl Send for MetadataSchemaRoot {}

impl MetadataSchemaRoot {
    fn inspect_and_release(mut self) {
        assert!(self.0.release.is_some());
        assert_eq!(self.0.n_children, 4);
        assert_eq!(self.0.flags, 0);
        // SAFETY: the retained root owns these NUL-terminated strings and nodes.
        assert_eq!(unsafe { CStr::from_ptr(self.0.format) }.to_bytes(), b"+s");
        for (index, (name, format, nullable)) in [
            ("measure", "g", true),
            ("flag", "b", false),
            ("small", "i", true),
            ("large", "l", false),
        ]
        .into_iter()
        .enumerate()
        {
            // SAFETY: the live struct schema retains its four live children.
            let child = unsafe { &**self.0.children.add(index) };
            assert!(child.release.is_some());
            // SAFETY: these live child strings are NUL-terminated.
            assert_eq!(
                unsafe { CStr::from_ptr(child.name) }.to_bytes(),
                name.as_bytes()
            );
            // SAFETY: as above.
            assert_eq!(
                unsafe { CStr::from_ptr(child.format) }.to_bytes(),
                format.as_bytes()
            );
            assert_eq!(child.flags, if nullable { ARROW_FLAG_NULLABLE } else { 0 });
            assert!(!child.metadata.is_null());
        }
        let release = self.0.release.expect("live metadata schema release");
        // SAFETY: this is the first and only release of the retained root.
        unsafe { release(&mut self.0) };
        assert!(self.0.release.is_none());
    }
}

impl Drop for MetadataSchemaRoot {
    fn drop(&mut self) {
        if let Some(release) = self.0.release {
            // SAFETY: a live root has not yet been released; this also retires
            // it when an assertion unwinds before the explicit release.
            unsafe { release(&mut self.0) };
        }
    }
}

fn run_native_live_direct_projection(retain_metadata_schema: bool) {
    let release_context_before_consumers =
        env::var_os("CUGEO_GEOMETRY_CUDF_TEST_RELEASE_CONTEXT_BEFORE_CONSUMERS")
            .is_some_and(|value| value == "1");
    let release_all_callers_before_consumers =
        env::var_os("CUGEO_GEOMETRY_CUDF_TEST_RELEASE_ALL_CALLERS_BEFORE_CONSUMERS")
            .is_some_and(|value| value == "1");
    let host_event_record_quarantine =
        env::var_os("CUGEO_GEOMETRY_CUDF_TEST_HOST_EVENT_RECORD_QUARANTINE")
            .is_some_and(|value| value == "1");
    let host_event_synchronize_quarantine =
        env::var_os("CUGEO_GEOMETRY_CUDF_TEST_HOST_EVENT_SYNCHRONIZE_QUARANTINE")
            .is_some_and(|value| value == "1");
    let host_temporary_free_quarantine =
        env::var_os("CUGEO_GEOMETRY_CUDF_TEST_HOST_TEMPORARY_FREE_QUARANTINE")
            .is_some_and(|value| value == "1");
    let host_cleanup_event_record_quarantine =
        env::var_os("CUGEO_GEOMETRY_CUDF_TEST_HOST_CLEANUP_EVENT_RECORD_QUARANTINE")
            .is_some_and(|value| value == "1");
    let host_cleanup_event_synchronize_quarantine =
        env::var_os("CUGEO_GEOMETRY_CUDF_TEST_HOST_CLEANUP_EVENT_SYNCHRONIZE_QUARANTINE")
            .is_some_and(|value| value == "1");
    let host_cleanup_event_destroy_quarantine =
        env::var_os("CUGEO_GEOMETRY_CUDF_TEST_HOST_CLEANUP_EVENT_DESTROY_QUARANTINE")
            .is_some_and(|value| value == "1");
    let host_reservation_release_quarantine =
        env::var_os("CUGEO_GEOMETRY_CUDF_TEST_HOST_RESERVATION_RELEASE_QUARANTINE")
            .is_some_and(|value| value == "1");
    let host_context_pop_quarantine = env::var_os("CUGEO_GEOMETRY_CUDF_TEST_HOST_CONTEXT_POP_QUARANTINE")
        .is_some_and(|value| value == "1");
    let arrow_retirement_failure_stage =
        env::var("CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIREMENT_FAILURE_STAGE")
            .ok()
            .map(|value| {
                value
                    .parse::<u32>()
                    .expect("Arrow retirement failure stage must be a u32")
            });
    let result_failure_stage =
        env::var("CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAILURE_STAGE")
            .ok()
            .map(|value| {
                value
                    .parse::<u32>()
                    .expect("result-state failure stage must be a u32")
            });
    let host_readiness_quarantine_modes =
        usize::from(host_event_record_quarantine) + usize::from(host_event_synchronize_quarantine);
    let host_quarantine_modes = host_readiness_quarantine_modes
        + usize::from(host_temporary_free_quarantine)
        + usize::from(host_cleanup_event_record_quarantine)
        + usize::from(host_cleanup_event_synchronize_quarantine)
        + usize::from(host_cleanup_event_destroy_quarantine)
        + usize::from(host_reservation_release_quarantine)
        + usize::from(host_context_pop_quarantine);
    assert!(
        !(release_context_before_consumers && release_all_callers_before_consumers),
        "live lifetime modes must be mutually exclusive"
    );
    assert!(
        host_quarantine_modes <= 1,
        "host quarantine modes must be mutually exclusive"
    );
    if let Some(stage) = arrow_retirement_failure_stage {
        assert!(
            (CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_NONE..=CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONTEXT_POP)
                .contains(&stage),
            "Arrow retirement failure stage is out of range"
        );
    }
    if let Some(stage) = result_failure_stage {
        assert!(
            (CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_CREATE
                ..=CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_CONTEXT_POP)
                .contains(&stage),
            "result-state failure stage is out of range"
        );
    }
    assert!(
        !((host_quarantine_modes != 0
            || arrow_retirement_failure_stage.is_some()
            || result_failure_stage.is_some())
            && (release_context_before_consumers || release_all_callers_before_consumers)),
        "quarantine requires the normal caller-handle lane"
    );
    assert!(
        usize::from(host_quarantine_modes != 0)
            + usize::from(arrow_retirement_failure_stage.is_some())
            + usize::from(result_failure_stage.is_some())
            <= 1,
        "failure-injection modes must be mutually exclusive"
    );
    let native = NativeApi::load();
    let pinned_host_bytes = env::var("CUGEO_GEOMETRY_CUDF_TEST_PINNED_HOST_BYTES")
        .map(|value| {
            value
                .parse::<u64>()
                .expect("pinned-host test envelope must be a u64")
        })
        .unwrap_or(0);
    let pinned_host_policy = if pinned_host_bytes == 0 {
        CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE
    } else {
        CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE
    };
    let sdk = sdk_identity(&native);
    let (provider, profile) = (sdk.provider.as_slice(), sdk.profile.as_slice());
    let qualification = sdk.qualification;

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

    const MIB: u64 = 1024 * 1024;
    const ARROW_EXPORT_DEVICE_BYTES: u64 = 68;
    const MAX_LIVE_ARROW_EXPORTS: u64 = 3;
    const EXPORT_DEVICE_LIMIT_BYTES: u64 = MAX_LIVE_ARROW_EXPORTS * ARROW_EXPORT_DEVICE_BYTES;
    // Four owned value columns (63 bytes) and two packed validity masks (128).
    const RESULT_DEVICE_BYTES: u64 = 191;
    let schema_allocator = retain_metadata_schema.then(context_allocator::ContextAllocator::new);
    let schema_allocator_desc = schema_allocator.as_ref().map(|owner| owner.descriptor());
    let context_desc = CugeoGeometryCudfContextDesc {
        device_ordinal: 0,
        pinned_host_policy,
        process_id: u64::from(std::process::id()),
        maximum_rows: 1024,
        input_device_bytes: 8 * MIB,
        spatial_device_bytes: 0,
        relational_device_bytes: 8 * MIB,
        export_device_bytes: EXPORT_DEVICE_LIMIT_BYTES,
        composite_device_bytes: 16 * MIB + EXPORT_DEVICE_LIMIT_BYTES + 16,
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
        spatial_qualification_digest: qualification,
        complete_backend_digest: build.complete_backend_digest,
        device_allocator: schema_allocator_desc
            .as_ref()
            .map_or(ptr::null(), ptr::from_ref),
        host_allocator: ptr::null(),
        ..CugeoGeometryCudfContextDesc::new()
    };
    let mut context = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.create_context(&context_desc, &mut context, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert!(!context.is_null());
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
    assert_eq!(context_info.device_ordinal, context_desc.device_ordinal);
    assert_eq!(context_info.pinned_host_policy, pinned_host_policy);
    assert_eq!(context_info.pinned_host_bytes, pinned_host_bytes);
    assert_ne!(context_info.cuda_context, 0);
    assert_ne!(context_info.context_identity, CugeoGeometryCudfIdentity::ZERO);

    let current_resource_observer =
        native.create_current_resource_observer(context_info.execution_stream);
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));
    let initial_memory = native.context_memory_telemetry(context);
    assert_context_telemetry_header(&initial_memory, context_desc.composite_device_bytes);
    assert_eq!(initial_memory.admitted_device_bytes, 16);
    assert_eq!(initial_memory.live_queries, 0);
    assert_eq!(initial_memory.live_input_reservations, 0);
    assert_eq!(initial_memory.live_result_reservations, 0);
    assert_eq!(initial_memory.live_export_reservations, 0);
    assert_eq!(
        initial_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_PROCESS_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: 16,
            peak: 16,
            total: 16,
        }
    );
    assert_eq!(
        initial_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_PROCESS_PINNED_HOST],
        CugeoGeometryCudfTestMemoryCounter {
            live: pinned_host_bytes,
            peak: pinned_host_bytes,
            total: pinned_host_bytes,
        }
    );

    let mut compatible_context = ptr::null_mut();
    let compatible_desc = CugeoGeometryCudfContextDesc {
        device_allocator: ptr::null(),
        ..context_desc
    };
    diag = diagnostic();
    assert_eq!(
        native.create_context(&compatible_desc, &mut compatible_context, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert!(!compatible_context.is_null());
    assert_eq!(
        native
            .context_memory_telemetry(compatible_context)
            .categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_PROCESS_PINNED_HOST],
        initial_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_PROCESS_PINNED_HOST]
    );

    let mut incompatible_desc = context_desc;
    if pinned_host_bytes == 0 {
        incompatible_desc.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE;
        incompatible_desc.pinned_host_bytes = 1;
    } else {
        incompatible_desc.pinned_host_bytes = pinned_host_bytes + 1;
    }
    let mut incompatible_context = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.create_context(&incompatible_desc, &mut incompatible_context, &mut diag,),
        CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH
    );
    assert!(incompatible_context.is_null());
    if !release_all_callers_before_consumers {
        native.release_context(compatible_context);
    }
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    let owned = direct_projection_fixture();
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
    assert!(!program.is_null());
    let mut program_info = program_info(0);
    diag = diagnostic();
    assert_eq!(
        native.program_info(program, &mut program_info, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );

    let cuda = CudaDriver::load();
    let producer_stream = cuda.create_stream(context_info.cuda_context);
    let input_owner = direct_projection_input();
    let mut table_desc = input_owner.descriptor();
    // SAFETY: `input_owner` retains this complete immutable host descriptor
    // tree through the test. Copy the fixed column records before replacing
    // only their storage claims with live CUDA allocations.
    let host_columns =
        unsafe { std::slice::from_raw_parts(table_desc.columns, table_desc.column_count as usize) };
    let mut cuda_accesses = Vec::with_capacity(host_columns.len());
    for _ in host_columns {
        cuda_accesses.push(CugeoGeometryCudfCudaAccess {
            device_ordinal: context_info.device_ordinal,
            producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM,
            cuda_context: context_info.cuda_context,
            producer_handle: producer_stream,
            context_identity: context_info.context_identity,
            producer_identity: CugeoGeometryCudfIdentity::new(105, 106),
            ..CugeoGeometryCudfCudaAccess::new()
        });
    }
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
    assert!(!device_owner.is_null());

    let mut value_allocations = Vec::with_capacity(host_columns.len());
    let mut all_allocations = Vec::with_capacity(host_columns.len() * 2);
    let mut device_columns = Vec::with_capacity(host_columns.len());
    for (index, host) in host_columns.iter().copied().enumerate() {
        let value_bytes = usize::try_from(host.values_bytes).unwrap();
        let values = cuda.allocate(context_info.cuda_context, value_bytes);
        cuda.copy_to_device_async(
            context_info.cuda_context,
            producer_stream,
            values,
            host.values,
            value_bytes,
        );
        value_allocations.push(values);
        all_allocations.push((values, value_bytes));

        let mut device = host;
        device.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
        device.values = values as usize as *const c_void;
        device.storage_owner = device_owner;
        device.cuda = &cuda_accesses[index];
        if host.validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID {
            let validity_bytes = usize::try_from(host.validity.byte_length).unwrap();
            let validity = cuda.allocate(context_info.cuda_context, validity_bytes);
            cuda.copy_to_device_async(
                context_info.cuda_context,
                producer_stream,
                validity,
                host.validity.data,
                validity_bytes,
            );
            device.validity.data = validity as usize as *const c_void;
            all_allocations.push((validity, validity_bytes));
        }
        device_columns.push(device);
    }
    table_desc.columns = device_columns.as_ptr();
    let mut table = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.import_table(context, &table_desc, &mut table, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert!(!table.is_null());
    let imported_memory = native.context_memory_telemetry(context);
    assert_context_telemetry_header(&imported_memory, context_desc.composite_device_bytes);
    let external_input_device_bytes =
        imported_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL].live;
    // Four value extents (3 + 12 + 24 + 24) and two byte-validity
    // allocations (3 + 3) are independently visible to CUDA pointer evidence.
    assert_eq!(external_input_device_bytes, 69);
    assert_eq!(
        imported_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL],
        CugeoGeometryCudfTestMemoryCounter {
            live: external_input_device_bytes,
            peak: external_input_device_bytes,
            total: external_input_device_bytes,
        }
    );
    let owned_input_device_bytes = imported_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED].live;
    assert_eq!(owned_input_device_bytes, 128);
    assert_eq!(
        imported_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED],
        CugeoGeometryCudfTestMemoryCounter {
            live: owned_input_device_bytes,
            peak: owned_input_device_bytes,
            total: owned_input_device_bytes,
        }
    );
    let total_input_device_bytes = external_input_device_bytes + owned_input_device_bytes;
    assert_eq!(
        imported_memory.admitted_device_bytes,
        16 + total_input_device_bytes
    );
    assert_eq!(imported_memory.live_input_reservations, 1);
    assert_eq!(
        imported_memory.unique_external_input_allocations,
        all_allocations.len() as u64
    );
    assert_eq!(imported_memory.live_result_reservations, 0);
    assert_eq!(imported_memory.live_export_reservations, 0);
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));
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
    let envelopes = std::array::from_fn::<_, 4, _>(|index| CugeoGeometryCudfMemoryEnvelope {
        domain: CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + index as u32,
        // A stage program materializes its projected columns as relational
        // result storage, even when they copy input fields unchanged.
        bytes: match index {
            2 => MIB,
            3 => EXPORT_DEVICE_LIMIT_BYTES,
            _ => 0,
        },
        ..CugeoGeometryCudfMemoryEnvelope::new()
    });
    let execute = CugeoGeometryCudfExecuteDesc {
        input_count: 1,
        inputs: &execution_input,
        envelope_count: envelopes.len() as u64,
        envelopes: envelopes.as_ptr(),
        parameter_count: 0,
        parameters: ptr::null(),
        expected_program_identity: program_info.program_identity,
        result_version: CugeoGeometryCudfIdentity::new(101, 102),
        result_owner: CugeoGeometryCudfIdentity::new(103, 104),
        result_row_domain_version: table_desc.row_domain_version,
        result_row_domain_owner: table_desc.row_domain_owner,
        result_contract: CugeoGeometryCudfResultContractIdentity {

            algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
            result_contract: program_info.result_contract_digest,
            physical_program_seal: program_info.physical_program_seal,
        },
        ..CugeoGeometryCudfExecuteDesc::new()
    };

    if let Some(failure_stage) = result_failure_stage {
        let rolls_back = failure_stage <= CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_RECORD;
        assert!(
            rolls_back || failure_stage >= CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_CONTEXT_POP,
            "result-state failure classification is incomplete"
        );
        diag = diagnostic();
        assert_eq!(
            native.execute_fail_result_state_once(
                context,
                program,
                &execute,
                failure_stage,
                &mut diag,
            ),
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
        );
        assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);

        let failed_memory = native.context_memory_telemetry(context);
        assert_context_telemetry_header(&failed_memory, context_desc.composite_device_bytes);
        // An uncertain lane keeps the result reservation and its storage.
        assert_eq!(
            failed_memory.admitted_device_bytes,
            16 + total_input_device_bytes + if rolls_back { 0 } else { RESULT_DEVICE_BYTES }
        );
        assert_eq!(failed_memory.live_queries, 0);
        assert_eq!(failed_memory.admitted_queries, 1);
        assert_eq!(failed_memory.live_input_reservations, 1);
        assert_eq!(
            failed_memory.unique_external_input_allocations,
            all_allocations.len() as u64
        );
        assert_eq!(
            failed_memory.live_result_reservations,
            u64::from(!rolls_back)
        );
        assert_eq!(failed_memory.published_result_reservations, 1);
        assert_eq!(
            failed_memory.retired_result_reservations,
            u64::from(rolls_back)
        );
        assert_eq!(failed_memory.live_export_reservations, 0);
        assert_eq!(failed_memory.admitted_export_reservations, 0);
        assert_eq!(failed_memory.rejected_export_reservations, 0);
        assert_eq!(failed_memory.live_export_resource_adaptors, 0);
        assert_eq!(failed_memory.constructed_export_resource_adaptors, 0);
        assert_eq!(failed_memory.destroyed_export_resource_adaptors, 0);
        assert_eq!(
            failed_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL],
            CugeoGeometryCudfTestMemoryCounter {
                live: external_input_device_bytes,
                peak: external_input_device_bytes,
                total: external_input_device_bytes,
            }
        );
        assert_eq!(
            failed_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED],
            CugeoGeometryCudfTestMemoryCounter {
                live: owned_input_device_bytes,
                peak: owned_input_device_bytes,
                total: owned_input_device_bytes,
            }
        );
        assert_eq!(
            failed_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
            CugeoGeometryCudfTestMemoryCounter::default()
        );
        assert_current_resource_sentinel(
            native.current_resource_telemetry(current_resource_observer),
        );

        // The rollback lanes must remain reusable. Every uncertain lane must
        // instead reject a fresh public execute before another query is
        // admitted or a result handle is published.
        let mut retry_result = ptr::null_mut();
        diag = diagnostic();
        let retry_status = native.execute(context, program, &execute, &mut retry_result, &mut diag);
        if rolls_back {
            assert_eq!(retry_status, CUGEO_GEOMETRY_CUDF_SUCCESS);
            assert!(!retry_result.is_null());
            let retried_memory = native.context_memory_telemetry(context);
            assert_eq!(retried_memory.live_result_reservations, 1);
            assert_eq!(retried_memory.published_result_reservations, 2);
            assert_eq!(retried_memory.retired_result_reservations, 1);
            assert_eq!(retried_memory.admitted_queries, 2);

            native.release_result(retry_result);
            native.release_table(table);
            native.release_program(program);
            assert_eq!(owner_calls.load(Ordering::Acquire), 1);

            let retired_memory = native.context_memory_telemetry(context);
            assert_context_telemetry_header(&retired_memory, context_desc.composite_device_bytes);
            assert_eq!(retired_memory.admitted_device_bytes, 16);
            assert_eq!(retired_memory.live_queries, 0);
            assert_eq!(retired_memory.admitted_queries, 2);
            assert_eq!(retired_memory.live_input_reservations, 0);
            assert_eq!(retired_memory.unique_external_input_allocations, 0);
            assert_eq!(retired_memory.live_result_reservations, 0);
            assert_eq!(retired_memory.published_result_reservations, 2);
            assert_eq!(retired_memory.retired_result_reservations, 2);
            assert_eq!(retired_memory.live_export_reservations, 0);
            assert_eq!(
                retired_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL],
                CugeoGeometryCudfTestMemoryCounter {
                    live: 0,
                    peak: external_input_device_bytes,
                    total: external_input_device_bytes,
                }
            );
            assert_eq!(
                retired_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED],
                CugeoGeometryCudfTestMemoryCounter {
                    live: 0,
                    peak: owned_input_device_bytes,
                    total: owned_input_device_bytes,
                }
            );
            native.verify_pinned_resource();
            assert_current_resource_sentinel(
                native.current_resource_telemetry(current_resource_observer),
            );
            for (allocation, _) in all_allocations {
                cuda.free(context_info.cuda_context, allocation);
            }
            cuda.destroy_stream(context_info.cuda_context, producer_stream);
            let final_current = native.release_current_resource_observer(current_resource_observer);
            assert_eq!(final_current.live_bytes, 0);
            assert!(final_current.peak_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
            assert!(final_current.total_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
            assert_eq!(final_current.live_allocations, 0);
            assert!(final_current.peak_allocations >= 1);
            assert!(final_current.total_allocations >= 1);
            assert_eq!(
                final_current.sentinel_bytes,
                CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES
            );
            native.release_context(context);
            return;
        }

        assert_eq!(retry_status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
        assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
        assert!(retry_result.is_null());
        assert_eq!(native.context_memory_telemetry(context), failed_memory);
        native.verify_pinned_resource();
        let final_current = native.release_current_resource_observer(current_resource_observer);
        assert_eq!(final_current.live_bytes, 0);
        assert!(final_current.peak_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
        assert!(final_current.total_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
        assert_eq!(final_current.live_allocations, 0);
        assert!(final_current.peak_allocations >= 1);
        assert!(final_current.total_allocations >= 1);
        assert_eq!(
            final_current.sentinel_bytes,
            CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES
        );

        // A result-state quarantine owns the program binding, reservation,
        // native context and producer stream dependency for process lifetime,
        // and the quarantined context abandons the caller's table on release,
        // with its external allocation owner. Drop only caller references;
        // freeing the CUDA allocations or producer stream would violate that
        // closure.
        native.release_table(table);
        native.release_program(program);
        native.release_context(context);
        assert_eq!(owner_calls.load(Ordering::Acquire), 0);
        let _ = Box::leak(owner_calls);
        return;
    }

    let mut result = ptr::null_mut();
    diag = diagnostic();
    let status = native.execute(context, program, &execute, &mut result, &mut diag);
    let message = diag
        .message
        .iter()
        .take_while(|byte| **byte != 0)
        .map(|byte| byte.to_ne_bytes()[0])
        .collect::<Vec<_>>();
    assert_eq!(
        status,
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "{}",
        String::from_utf8_lossy(&message)
    );
    assert!(!result.is_null());

    // The published result retains its program (and so the context) and
    // stays readable after the caller releases its table; whether the input
    // owner has run while the result is live is unspecified (api.h). The
    // alternate lifetime lanes release either the caller's context reference
    // or both caller-owned handles here. In the latter lane the published
    // result is the sole anchor through every consumer and cleanup.
    native.release_table(table);
    assert!(owner_calls.load(Ordering::Acquire) <= 1);
    poison_released_input(
        &cuda,
        context_info.cuda_context,
        producer_stream,
        &owner_calls,
        &all_allocations,
    );
    if release_all_callers_before_consumers {
        native.release_program(program);
        native.release_context(context);
    } else if release_context_before_consumers {
        native.release_context(context);
    } else {
        native.release_program(program);
    }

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
    assert_eq!(info.shape, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
    assert_eq!(info.residency, CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA);
    assert_eq!(info.row_count, 3);
    assert_eq!(info.column_count, 4);
    assert_eq!(info.retained_device_bytes, RESULT_DEVICE_BYTES);
    assert_eq!(info.retained_host_bytes, 0);
    let published_memory = native.context_memory_telemetry(context);
    assert_context_telemetry_header(&published_memory, context_desc.composite_device_bytes);
    assert_eq!(
        published_memory.admitted_device_bytes,
        16 + RESULT_DEVICE_BYTES
    );
    assert_eq!(published_memory.live_queries, 0);
    assert_eq!(published_memory.admitted_queries, 1);
    assert_eq!(published_memory.live_input_reservations, 0);
    assert_eq!(published_memory.unique_external_input_allocations, 0);
    assert_eq!(published_memory.live_result_reservations, 1);
    assert_eq!(published_memory.published_result_reservations, 1);
    assert_eq!(published_memory.retired_result_reservations, 0);
    assert_eq!(published_memory.live_export_reservations, 0);
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    let result_boundary = owned.boundaries().last().unwrap();
    let offset = result_boundary.field_offset as usize;
    let result_fields = &owned.fields()[offset..offset + result_boundary.field_count as usize];
    assert_eq!(
        result_fields
            .iter()
            .map(|field| (field.logical_type, field.nullable))
            .collect::<Vec<_>>(),
        vec![
            (CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, 1),
            (CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 0),
            (CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1),
            (CUGEO_GEOMETRY_CUDF_TYPE_INT64, 0),
        ]
    );
    let mut measure = [f64::NAN; 3];
    let mut flag = [0xff_u8; 3];
    let mut small = [i32::MIN; 3];
    let mut large = [i64::MIN; 3];
    let mut measure_validity = [0xff_u8; 3];
    let mut small_validity = [0xff_u8; 3];
    let mut columns = [
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: result_fields[0].field_id,
            logical_type: result_fields[0].logical_type,
            decimal_precision: result_fields[0].decimal_precision,
            decimal_scale: result_fields[0].decimal_scale,
            time_unit: result_fields[0].time_unit,
            timestamp_adjusted_to_utc: result_fields[0].timestamp_adjusted_to_utc,
            type_digest: result_fields[0].type_digest,
            nullable: result_fields[0].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[0].name,
            row_count: 3,
            values: measure.as_mut_ptr().cast(),
            values_bytes: size_of::<[f64; 3]>() as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: measure_validity.as_mut_ptr(),
            validity_bytes: measure_validity.len() as u64,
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
            nullable: result_fields[1].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[1].name,
            row_count: 3,
            values: flag.as_mut_ptr().cast(),
            values_bytes: flag.len() as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: ptr::null_mut(),
            validity_bytes: 0,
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
            nullable: result_fields[2].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[2].name,
            row_count: 3,
            values: small.as_mut_ptr().cast(),
            values_bytes: size_of::<[i32; 3]>() as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: small_validity.as_mut_ptr(),
            validity_bytes: small_validity.len() as u64,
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
            nullable: result_fields[3].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[3].name,
            row_count: 3,
            values: large.as_mut_ptr().cast(),
            values_bytes: size_of::<[i64; 3]>() as u64,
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
        row_count: 3,
        column_count: columns.len() as u64,
        columns: columns.as_mut_ptr(),
        ..CugeoGeometryCudfMutableHostTableDesc::new()
    };
    let mut rejected_output = output;
    rejected_output.row_count = 4;
    diag = diagnostic();
    assert_eq!(
        native.result_to_host(result, &mut rejected_output, &mut diag),
        CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH
    );
    assert!(measure.iter().all(|value| value.is_nan()));
    assert_eq!(measure_validity, [0xff; 3]);
    assert_eq!(flag, [0xff; 3]);
    assert_eq!(small, [i32::MIN; 3]);
    assert_eq!(small_validity, [0xff; 3]);
    assert_eq!(large, [i64::MIN; 3]);
    let rejected_host_memory = native.context_memory_telemetry(context);
    assert_eq!(rejected_host_memory.live_export_reservations, 0);
    assert_eq!(rejected_host_memory.admitted_export_reservations, 0);
    assert_eq!(rejected_host_memory.rejected_export_reservations, 0);
    assert_eq!(rejected_host_memory.live_export_resource_adaptors, 0);
    assert_eq!(rejected_host_memory.constructed_export_resource_adaptors, 0);
    assert_eq!(rejected_host_memory.destroyed_export_resource_adaptors, 0);
    assert_eq!(
        rejected_host_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter::default()
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    const HOST_EXPORT_DEVICE_BYTES: u64 = 51;
    if host_quarantine_modes != 0 {
        diag = diagnostic();
        let injected_status = if host_event_record_quarantine {
            native.result_to_host_fail(
                b"cugeo_geometry_cudf_test_result_to_host_fail_event_record_once\0",
                result,
                &mut output,
                &mut diag,
            )
        } else if host_event_synchronize_quarantine {
            native.result_to_host_fail(
                b"cugeo_geometry_cudf_test_result_to_host_fail_event_synchronize_once\0",
                result,
                &mut output,
                &mut diag,
            )
        } else if host_temporary_free_quarantine {
            native.result_to_host_fail(
                b"cugeo_geometry_cudf_test_result_to_host_fail_temporary_free_once\0",
                result,
                &mut output,
                &mut diag,
            )
        } else if host_cleanup_event_record_quarantine {
            native.result_to_host_fail(
                b"cugeo_geometry_cudf_test_result_to_host_fail_cleanup_event_record_once\0",
                result,
                &mut output,
                &mut diag,
            )
        } else if host_cleanup_event_synchronize_quarantine {
            native.result_to_host_fail(
                b"cugeo_geometry_cudf_test_result_to_host_fail_cleanup_event_synchronize_once\0",
                result,
                &mut output,
                &mut diag,
            )
        } else if host_cleanup_event_destroy_quarantine {
            native.result_to_host_fail(
                b"cugeo_geometry_cudf_test_result_to_host_fail_cleanup_event_destroy_once\0",
                result,
                &mut output,
                &mut diag,
            )
        } else if host_reservation_release_quarantine {
            native.result_to_host_fail(
                b"cugeo_geometry_cudf_test_result_to_host_fail_reservation_release_once\0",
                result,
                &mut output,
                &mut diag,
            )
        } else {
            assert!(host_context_pop_quarantine);
            native.result_to_host_fail(
                b"cugeo_geometry_cudf_test_result_to_host_fail_context_pop_once\0",
                result,
                &mut output,
                &mut diag,
            )
        };
        assert_eq!(injected_status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
        assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
        if host_temporary_free_quarantine
            || host_cleanup_event_record_quarantine
            || host_cleanup_event_synchronize_quarantine
            || host_cleanup_event_destroy_quarantine
            || host_reservation_release_quarantine
            || host_context_pop_quarantine
        {
            // The synchronous copies precede temporary retirement. Their
            // completed caller-owned output is valid even though cleanup fails.
            assert_eq!(measure[..2], [1.5, 2.5]);
            assert_eq!(measure_validity, [1, 1, 0]);
            assert_eq!(flag, [1, 0, 1]);
            assert_eq!([small[0], small[2]], [10, 30]);
            assert_eq!(small_validity, [1, 0, 1]);
            assert_eq!(large, [100, 200, 300]);

            // Reset every destination before probing fail-closed context reuse,
            // so the second rejection proves that it performs no caller write.
            measure.fill(f64::NAN);
            measure_validity.fill(0xff);
            flag.fill(0xff);
            small.fill(i32::MIN);
            small_validity.fill(0xff);
            large.fill(i64::MIN);
        } else {
            assert!(measure.iter().all(|value| value.is_nan()));
            assert_eq!(measure_validity, [0xff; 3]);
            assert_eq!(flag, [0xff; 3]);
            assert_eq!(small, [i32::MIN; 3]);
            assert_eq!(small_validity, [0xff; 3]);
            assert_eq!(large, [i64::MIN; 3]);
        }

        let quarantined_memory = native.context_memory_telemetry(context);
        let charged_closure_retained = !host_context_pop_quarantine;
        assert_eq!(
            quarantined_memory.live_export_reservations,
            u64::from(charged_closure_retained)
        );
        assert_eq!(quarantined_memory.peak_live_export_reservations, 1);
        assert_eq!(quarantined_memory.admitted_export_reservations, 1);
        assert_eq!(quarantined_memory.rejected_export_reservations, 0);
        assert_eq!(
            quarantined_memory.live_export_resource_adaptors,
            u64::from(charged_closure_retained)
        );
        assert_eq!(quarantined_memory.constructed_export_resource_adaptors, 1);
        assert_eq!(
            quarantined_memory.destroyed_export_resource_adaptors,
            u64::from(host_context_pop_quarantine)
        );
        assert_eq!(
            quarantined_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
            CugeoGeometryCudfTestMemoryCounter {
                live: if charged_closure_retained {
                    HOST_EXPORT_DEVICE_BYTES
                } else {
                    0
                },
                peak: HOST_EXPORT_DEVICE_BYTES,
                total: HOST_EXPORT_DEVICE_BYTES,
            }
        );
        assert_eq!(
            quarantined_memory.admitted_device_bytes,
            16 + RESULT_DEVICE_BYTES
                + if charged_closure_retained {
                    HOST_EXPORT_DEVICE_BYTES
                } else {
                    0
                }
        );
        assert_current_resource_sentinel(
            native.current_resource_telemetry(current_resource_observer),
        );

        // The uncertain failure is intentionally not rolled back. The context
        // rejects a later public export without writing reset caller spans or
        // admitting another reservation, and the exact closure remains bounded.
        diag = diagnostic();
        assert_eq!(
            native.result_to_host(result, &mut output, &mut diag),
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
        );
        assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
        assert!(measure.iter().all(|value| value.is_nan()));
        assert_eq!(measure_validity, [0xff; 3]);
        assert_eq!(flag, [0xff; 3]);
        assert_eq!(small, [i32::MIN; 3]);
        assert_eq!(small_validity, [0xff; 3]);
        assert_eq!(large, [i64::MIN; 3]);
        assert_eq!(native.context_memory_telemetry(context), quarantined_memory);

        native.verify_pinned_resource();
        let final_current = native.release_current_resource_observer(current_resource_observer);
        assert_eq!(final_current.live_bytes, 0);
        assert!(final_current.peak_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
        assert!(final_current.total_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
        assert_eq!(final_current.live_allocations, 0);
        assert!(final_current.peak_allocations >= 1);
        assert!(final_current.total_allocations >= 1);
        assert_eq!(
            final_current.sentinel_bytes,
            CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES
        );

        // The quarantined closure retains the result binding and native
        // context for process lifetime, so whether the external input owner
        // runs is unspecified; it never runs twice. Drop only the caller
        // references.
        native.release_result(result);
        native.release_context(context);
        assert!(owner_calls.load(Ordering::Acquire) <= 1);
        return;
    }

    diag = diagnostic();
    assert_eq!(
        native.result_to_host_fail(
            b"cugeo_geometry_cudf_test_result_to_host_fail_event_create_once\0",
            result,
            &mut output,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
    );
    assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert!(measure.iter().all(|value| value.is_nan()));
    assert_eq!(measure_validity, [0xff; 3]);
    assert_eq!(flag, [0xff; 3]);
    assert_eq!(small, [i32::MIN; 3]);
    assert_eq!(small_validity, [0xff; 3]);
    assert_eq!(large, [i64::MIN; 3]);
    let event_create_host_memory = native.context_memory_telemetry(context);
    assert_eq!(event_create_host_memory.live_export_reservations, 0);
    assert_eq!(event_create_host_memory.admitted_export_reservations, 0);
    assert_eq!(event_create_host_memory.rejected_export_reservations, 0);
    assert_eq!(event_create_host_memory.live_export_resource_adaptors, 0);
    assert_eq!(
        event_create_host_memory.constructed_export_resource_adaptors,
        0
    );
    assert_eq!(
        event_create_host_memory.destroyed_export_resource_adaptors,
        0
    );
    assert_eq!(
        event_create_host_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter::default()
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    diag = diagnostic();
    assert_eq!(
        native.result_to_host_fail(
            b"cugeo_geometry_cudf_test_result_to_host_fail_allocate_once\0",
            result,
            &mut output,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
    );
    assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
    assert!(measure.iter().all(|value| value.is_nan()));
    assert_eq!(measure_validity, [0xff; 3]);
    assert_eq!(flag, [0xff; 3]);
    assert_eq!(small, [i32::MIN; 3]);
    assert_eq!(small_validity, [0xff; 3]);
    assert_eq!(large, [i64::MIN; 3]);
    let allocation_failure_memory = native.context_memory_telemetry(context);
    assert_eq!(allocation_failure_memory.live_export_reservations, 0);
    assert_eq!(allocation_failure_memory.peak_live_export_reservations, 1);
    assert_eq!(allocation_failure_memory.admitted_export_reservations, 1);
    assert_eq!(allocation_failure_memory.rejected_export_reservations, 0);
    assert_eq!(allocation_failure_memory.live_export_resource_adaptors, 0);
    assert_eq!(
        allocation_failure_memory.constructed_export_resource_adaptors,
        1
    );
    assert_eq!(
        allocation_failure_memory.destroyed_export_resource_adaptors,
        1
    );
    assert_eq!(
        allocation_failure_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: 0,
            peak: HOST_EXPORT_DEVICE_BYTES,
            total: HOST_EXPORT_DEVICE_BYTES,
        }
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    diag = diagnostic();
    assert_eq!(
        native.result_to_host_fail(
            b"cugeo_geometry_cudf_test_result_to_host_fail_second_copy\0",
            result,
            &mut output,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
    );
    assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    // Host export waits once for its enqueued copies, after a failed enqueue
    // too. A failure cannot roll back a copy that already completed, but the
    // failing span and every later caller span remain untouched and no
    // asynchronous work retains them after return.
    assert_eq!(measure[..2], [1.5, 2.5]);
    assert_eq!(measure_validity, [0xff; 3]);
    assert_eq!(flag, [0xff; 3]);
    assert_eq!(small, [i32::MIN; 3]);
    assert_eq!(small_validity, [0xff; 3]);
    assert_eq!(large, [i64::MIN; 3]);
    let partial_host_memory = native.context_memory_telemetry(context);
    assert_eq!(partial_host_memory.live_export_reservations, 0);
    assert_eq!(partial_host_memory.peak_live_export_reservations, 1);
    assert_eq!(partial_host_memory.admitted_export_reservations, 2);
    assert_eq!(partial_host_memory.rejected_export_reservations, 0);
    assert_eq!(partial_host_memory.live_export_resource_adaptors, 0);
    assert_eq!(partial_host_memory.constructed_export_resource_adaptors, 2);
    assert_eq!(partial_host_memory.destroyed_export_resource_adaptors, 2);
    assert_eq!(
        partial_host_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: 0,
            peak: HOST_EXPORT_DEVICE_BYTES,
            total: 2 * HOST_EXPORT_DEVICE_BYTES,
        }
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    diag = diagnostic();
    assert_eq!(
        native.result_to_host(result, &mut output, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert_eq!(measure[..2], [1.5, 2.5]);
    assert_eq!(measure_validity, [1, 1, 0]);
    assert_eq!(flag, [1, 0, 1]);
    assert_eq!([small[0], small[2]], [10, 30]);
    assert_eq!(small_validity, [1, 0, 1]);
    assert_eq!(large, [100, 200, 300]);
    let host_export_memory = native.context_memory_telemetry(context);
    assert_eq!(host_export_memory.live_export_reservations, 0);
    assert_eq!(host_export_memory.peak_live_export_reservations, 1);
    assert_eq!(host_export_memory.admitted_export_reservations, 3);
    assert_eq!(host_export_memory.rejected_export_reservations, 0);
    assert_eq!(host_export_memory.live_export_resource_adaptors, 0);
    assert_eq!(host_export_memory.constructed_export_resource_adaptors, 3);
    assert_eq!(host_export_memory.destroyed_export_resource_adaptors, 3);
    assert_eq!(
        host_export_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: 0,
            peak: HOST_EXPORT_DEVICE_BYTES,
            total: 3 * HOST_EXPORT_DEVICE_BYTES,
        }
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    let consumer_stream = cuda.create_stream(context_info.cuda_context);
    let consumer = CugeoGeometryCudfCudaConsumer {
        device_ordinal: context_info.device_ordinal,
        cuda_context: context_info.cuda_context,
        consumer_stream,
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
    let rejected_consumer = CugeoGeometryCudfCudaConsumer {
        consumer_stream: 0,
        ..consumer
    };
    let mut rejected_view = device_view;
    rejected_view.shape = u32::MAX;
    rejected_view.row_count = u64::MAX;
    rejected_view.column_count = u64::MAX;
    let mut rejected_lease = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.borrow_result_cuda(
            result,
            &rejected_consumer,
            &mut rejected_view,
            &mut rejected_lease,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT
    );
    assert!(rejected_lease.is_null());
    assert_eq!(
        rejected_view.struct_size,
        size_of::<CugeoGeometryCudfTableView>() as u32
    );

    assert_eq!(rejected_view.shape, 0);
    assert_eq!(rejected_view.row_count, 0);
    assert_eq!(rejected_view.column_count, 0);
    assert!(rejected_view.columns.is_null());
    assert_eq!(rejected_view.contract.result_contract.bytes, [0; 32]);
    assert_eq!(rejected_view.contract.physical_program_seal.bytes, [0; 32]);
    let rejected_borrow_memory = native.context_memory_telemetry(context);
    assert_eq!(rejected_borrow_memory.live_export_reservations, 0);
    assert_eq!(rejected_borrow_memory.admitted_export_reservations, 3);
    assert_eq!(rejected_borrow_memory.rejected_export_reservations, 0);
    assert_eq!(
        rejected_borrow_memory.constructed_export_resource_adaptors,
        3
    );
    assert_eq!(rejected_borrow_memory.destroyed_export_resource_adaptors, 3);
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    let foreign_context = cuda.create_secondary_context(context_info.device_ordinal);
    let foreign_stream = cuda.create_stream(foreign_context);
    let rejected_consumers = [
        (
            "wrong device",
            CugeoGeometryCudfCudaConsumer {
                device_ordinal: context_info.device_ordinal.wrapping_add(1),
                ..consumer
            },
            CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH,
        ),
        (
            "wrong declared context",
            CugeoGeometryCudfCudaConsumer {
                cuda_context: foreign_context,
                ..consumer
            },
            CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
        ),
        (
            "foreign stream context",
            CugeoGeometryCudfCudaConsumer {
                consumer_stream: foreign_stream,
                ..consumer
            },
            CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
        ),
    ];
    for (name, rejected, expected_status) in rejected_consumers {
        let mut rejected_view = device_view;
        rejected_view.shape = u32::MAX;
        rejected_view.row_count = u64::MAX;
        rejected_view.column_count = u64::MAX;
        let mut rejected_lease = ptr::null_mut();
        diag = diagnostic();
        assert_eq!(
            native.borrow_result_cuda(
                result,
                &rejected,
                &mut rejected_view,
                &mut rejected_lease,
                &mut diag,
            ),
            expected_status,
            "CUDA borrow accepted {name}"
        );
        assert!(rejected_lease.is_null(), "CUDA borrow published {name}");
        assert_eq!(
            rejected_view.shape, 0,
            "CUDA borrow preserved {name} output"
        );
        assert_eq!(
            rejected_view.row_count, 0,
            "CUDA borrow preserved {name} row count"
        );
        assert_eq!(
            rejected_view.column_count, 0,
            "CUDA borrow preserved {name} column count"
        );
        assert!(rejected_view.columns.is_null());

        let mut rejected_schema = ArrowSchema::default();
        let mut rejected_device = ArrowDeviceArray::default();
        diag = diagnostic();
        assert_eq!(
            native.export_result_arrow_device(
                result,
                &rejected,
                &mut rejected_schema,
                &mut rejected_device,
                &mut diag,
            ),
            expected_status,
            "Arrow export accepted {name}"
        );
        assert!(rejected_schema.release.is_none());
        assert!(rejected_schema.private_data.is_null());
        assert!(rejected_device.array.release.is_none());
        assert!(rejected_device.array.private_data.is_null());
    }
    let rejected_context_memory = native.context_memory_telemetry(context);
    assert_eq!(
        rejected_context_memory.live_export_reservations,
        rejected_borrow_memory.live_export_reservations
    );
    assert_eq!(
        rejected_context_memory.admitted_export_reservations,
        rejected_borrow_memory.admitted_export_reservations
    );
    assert_eq!(
        rejected_context_memory.rejected_export_reservations,
        rejected_borrow_memory.rejected_export_reservations
    );
    assert_eq!(
        rejected_context_memory.live_export_resource_adaptors,
        rejected_borrow_memory.live_export_resource_adaptors
    );
    assert_eq!(
        rejected_context_memory.constructed_export_resource_adaptors,
        rejected_borrow_memory.constructed_export_resource_adaptors
    );
    assert_eq!(
        rejected_context_memory.destroyed_export_resource_adaptors,
        rejected_borrow_memory.destroyed_export_resource_adaptors
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));
    cuda.destroy_stream(foreign_context, foreign_stream);
    cuda.destroy_context(foreign_context);

    if let Some(failure_stage) = arrow_retirement_failure_stage {
        // The seam succeeds only when the selected stage failed and every
        // call it implies ran. The negative control injects nothing, so the
        // seam must report its injection unobserved: a stage whose injection
        // never fires fails this test.
        let observed = if failure_stage == CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_NONE {
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
        } else {
            CUGEO_GEOMETRY_CUDF_SUCCESS
        };
        diag = diagnostic();
        assert_eq!(
            native.export_result_arrow_device_fail_retirement_once(
                result,
                &consumer,
                failure_stage,
                &mut diag,
            ),
            observed
        );
        assert_eq!(diag.status, observed);

        if failure_stage == CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_NONE
            || failure_stage == CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_SCHEMA_RELEASE
        {
            // api.h: a device export's schema root holds no device memory,
            // result or context, so a failed schema release leaks only the
            // schema's host storage; the array's release frees the export's
            // device memory and the context keeps serving the result, as
            // after a retirement with no failure.
            let released_memory = native.context_memory_telemetry(context);
            assert_eq!(released_memory.live_export_reservations, 0);
            assert_eq!(released_memory.peak_live_export_reservations, 1);
            assert_eq!(released_memory.admitted_export_reservations, 4);
            assert_eq!(released_memory.rejected_export_reservations, 0);
            assert_eq!(released_memory.live_export_resource_adaptors, 0);
            assert_eq!(released_memory.constructed_export_resource_adaptors, 4);
            assert_eq!(released_memory.destroyed_export_resource_adaptors, 4);
            assert_eq!(
                released_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
                CugeoGeometryCudfTestMemoryCounter {
                    live: 0,
                    peak: ARROW_EXPORT_DEVICE_BYTES,
                    total: 3 * HOST_EXPORT_DEVICE_BYTES + ARROW_EXPORT_DEVICE_BYTES,
                }
            );
            assert_eq!(
                released_memory.admitted_device_bytes,
                16 + RESULT_DEVICE_BYTES
            );
            assert_current_resource_sentinel(
                native.current_resource_telemetry(current_resource_observer),
            );

            let mut schema = ArrowSchema::default();
            let mut device = ArrowDeviceArray::default();
            diag = diagnostic();
            assert_eq!(
                native.export_result_arrow_device(
                    result,
                    &consumer,
                    &mut schema,
                    &mut device,
                    &mut diag,
                ),
                CUGEO_GEOMETRY_CUDF_SUCCESS
            );
            let schema_release = schema.release.expect("live Arrow schema release");
            let array_release = device.array.release.expect("live Arrow array release");
            // SAFETY: these are the first and only releases of the export's roots.
            unsafe {
                array_release(&mut device.array);
                schema_release(&mut schema);
            }
            assert_eq!(
                native
                    .context_memory_telemetry(context)
                    .live_export_reservations,
                0
            );

            diag = diagnostic();
            assert_eq!(
                native.result_to_host(result, &mut output, &mut diag),
                CUGEO_GEOMETRY_CUDF_SUCCESS
            );
            assert_eq!(measure[..2], [1.5, 2.5]);
            assert_eq!(measure_validity, [1, 1, 0]);
            assert_eq!(flag, [1, 0, 1]);
            assert_eq!([small[0], small[2]], [10, 30]);
            assert_eq!(small_validity, [1, 0, 1]);
            assert_eq!(large, [100, 200, 300]);

            native.verify_pinned_resource();
            let final_current = native.release_current_resource_observer(current_resource_observer);
            assert_eq!(final_current.live_bytes, 0);
            assert_eq!(final_current.live_allocations, 0);
            cuda.destroy_stream(context_info.cuda_context, consumer_stream);
            native.release_result(result);
            native.release_context(context);
            assert_eq!(owner_calls.load(Ordering::Acquire), 1);
            return;
        }

        let charged_closure_retained = failure_stage != CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONTEXT_POP;
        let quarantined_memory = native.context_memory_telemetry(context);
        assert_eq!(
            quarantined_memory.live_export_reservations,
            u64::from(charged_closure_retained)
        );
        assert_eq!(quarantined_memory.peak_live_export_reservations, 1);
        assert_eq!(quarantined_memory.admitted_export_reservations, 4);
        assert_eq!(quarantined_memory.rejected_export_reservations, 0);
        assert_eq!(
            quarantined_memory.live_export_resource_adaptors,
            u64::from(charged_closure_retained)
        );
        assert_eq!(quarantined_memory.constructed_export_resource_adaptors, 4);
        assert_eq!(
            quarantined_memory.destroyed_export_resource_adaptors,
            3 + u64::from(!charged_closure_retained)
        );
        assert_eq!(
            quarantined_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
            CugeoGeometryCudfTestMemoryCounter {
                live: if charged_closure_retained {
                    ARROW_EXPORT_DEVICE_BYTES
                } else {
                    0
                },
                peak: ARROW_EXPORT_DEVICE_BYTES,
                total: 3 * HOST_EXPORT_DEVICE_BYTES + ARROW_EXPORT_DEVICE_BYTES,
            }
        );
        assert_eq!(
            quarantined_memory.admitted_device_bytes,
            16 + RESULT_DEVICE_BYTES
                + if charged_closure_retained {
                    ARROW_EXPORT_DEVICE_BYTES
                } else {
                    0
                }
        );
        assert_current_resource_sentinel(
            native.current_resource_telemetry(current_resource_observer),
        );

        // The void callback cannot report its failure to the original caller.
        // The context therefore fails closed for both public export families,
        // without publishing roots, writing reset host spans, or admitting a
        // second reservation.
        let mut rejected_schema = ArrowSchema::default();
        let mut rejected_device = ArrowDeviceArray::default();
        diag = diagnostic();
        assert_eq!(
            native.export_result_arrow_device(
                result,
                &consumer,
                &mut rejected_schema,
                &mut rejected_device,
                &mut diag,
            ),
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
        );
        assert!(rejected_schema.release.is_none());
        assert!(rejected_schema.private_data.is_null());
        assert!(rejected_device.array.release.is_none());
        assert!(rejected_device.array.private_data.is_null());

        measure.fill(f64::NAN);
        measure_validity.fill(0xff);
        flag.fill(0xff);
        small.fill(i32::MIN);
        small_validity.fill(0xff);
        large.fill(i64::MIN);
        diag = diagnostic();
        assert_eq!(
            native.result_to_host(result, &mut output, &mut diag),
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
        );
        assert!(measure.iter().all(|value| value.is_nan()));
        assert_eq!(measure_validity, [0xff; 3]);
        assert_eq!(flag, [0xff; 3]);
        assert_eq!(small, [i32::MIN; 3]);
        assert_eq!(small_validity, [0xff; 3]);
        assert_eq!(large, [i64::MIN; 3]);
        assert_eq!(native.context_memory_telemetry(context), quarantined_memory);

        native.verify_pinned_resource();
        let final_current = native.release_current_resource_observer(current_resource_observer);
        assert_eq!(final_current.live_bytes, 0);
        assert!(final_current.peak_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
        assert!(final_current.total_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
        assert_eq!(final_current.live_allocations, 0);
        assert!(final_current.peak_allocations >= 1);
        assert!(final_current.total_allocations >= 1);
        assert_eq!(
            final_current.sentinel_bytes,
            CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES
        );

        cuda.destroy_stream(context_info.cuda_context, consumer_stream);
        native.release_result(result);
        native.release_context(context);
        // The quarantine keeps the result's closure, so whether the input
        // owner runs is unspecified; it never runs twice.
        assert!(owner_calls.load(Ordering::Acquire) <= 1);
        return;
    }

    let mut lease = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.borrow_result_cuda(result, &consumer, &mut device_view, &mut lease, &mut diag,),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert!(!lease.is_null());
    assert_eq!(device_view.shape, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
    assert_eq!(device_view.row_count, 3);
    assert_eq!(device_view.column_count, 4);
    assert_eq!(
        device_view.contract.result_contract.bytes,
        info.contract.result_contract.bytes
    );
    assert_eq!(
        device_view.contract.physical_program_seal.bytes,
        info.contract.physical_program_seal.bytes
    );
    // SAFETY: the CUDA lease retains the result and its four public column
    // records through the complete consumer-stream operation below.
    let device_columns = unsafe {
        std::slice::from_raw_parts(device_view.columns, device_view.column_count as usize)
    };
    for (index, (column, expected)) in device_columns.iter().zip(result_fields).enumerate() {
        assert_eq!(column.struct_size, size_of::<CugeoGeometryCudfColumnView>() as u32);

        assert_eq!(column.field_id, expected.field_id);
        assert_eq!(column.logical_type, expected.logical_type);
        assert_eq!(column.nullable, expected.nullable);
        assert_eq!(column.row_count, 3);
        assert!(
            !column.values.is_null(),
            "column {index} has no device values"
        );
        assert_eq!(column.validity.bit_offset, 0);
        if column.nullable == 0 {
            assert_eq!(column.validity.encoding, CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
            assert!(column.validity.data.is_null());
            assert_eq!(column.validity.byte_length, 0);
        } else {
            assert_eq!(column.validity.encoding, CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0);
            assert!(!column.validity.data.is_null());
            assert_eq!(column.validity.byte_length, 1);
        }
    }
    assert_eq!(device_columns[0].values_bytes, size_of::<[f64; 3]>() as u64);
    assert_eq!(device_columns[1].values_bytes, size_of::<[u8; 3]>() as u64);
    assert_eq!(device_columns[2].values_bytes, size_of::<[i32; 3]>() as u64);
    assert_eq!(device_columns[3].values_bytes, size_of::<[i64; 3]>() as u64);
    // The stage result owns copies; no column aliases a caller input buffer.
    for column in device_columns {
        assert!(!value_allocations.contains(&(column.values as usize as u64)));
    }

    let mut retry_leases = Vec::new();
    for failure_stage in [
        CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_CREATE,
        CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_RECORD,
        CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_STREAM_SYNCHRONIZE,
        CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_DESTROY,
    ] {
        let mut retry_view = device_view;
        let mut retry_lease = ptr::null_mut();
        diag = diagnostic();
        assert_eq!(
            native.borrow_result_cuda(
                result,
                &consumer,
                &mut retry_view,
                &mut retry_lease,
                &mut diag,
            ),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert!(!retry_lease.is_null());
        assert_eq!(retry_view.columns, device_view.columns);
        assert_eq!(retry_view.row_count, device_view.row_count);
        assert_eq!(retry_view.column_count, device_view.column_count);
        retry_leases.push((failure_stage, retry_lease));
    }

    let mut device_measure = [f64::NAN; 3];
    let mut device_flag = [0xff_u8; 3];
    let mut device_small = [i32::MIN; 3];
    let mut device_large = [i64::MIN; 3];
    let mut device_measure_mask = [0xff_u8; 1];
    let mut device_small_mask = [0xff_u8; 1];
    let copies = [
        (
            device_measure.as_mut_ptr().cast(),
            device_columns[0].values,
            size_of::<[f64; 3]>(),
        ),
        (
            device_flag.as_mut_ptr().cast(),
            device_columns[1].values,
            size_of::<[u8; 3]>(),
        ),
        (
            device_small.as_mut_ptr().cast(),
            device_columns[2].values,
            size_of::<[i32; 3]>(),
        ),
        (
            device_large.as_mut_ptr().cast(),
            device_columns[3].values,
            size_of::<[i64; 3]>(),
        ),
        (
            device_measure_mask.as_mut_ptr().cast(),
            device_columns[0].validity.data,
            device_measure_mask.len(),
        ),
        (
            device_small_mask.as_mut_ptr().cast(),
            device_columns[2].validity.data,
            device_small_mask.len(),
        ),
    ];
    for (destination, source, bytes) in copies {
        cuda.copy_to_host_async(
            context_info.cuda_context,
            consumer_stream,
            destination,
            source,
            bytes,
        );
    }

    let arrow_stream = cuda.create_stream(context_info.cuda_context);
    let arrow_consumer = CugeoGeometryCudfCudaConsumer {
        consumer_stream: arrow_stream,
        ..consumer
    };
    let mut arrow_schema = ArrowSchema::default();
    let mut arrow_device = ArrowDeviceArray::default();
    let mut rejected_schema = ArrowSchema::default();
    let mut rejected_device = ArrowDeviceArray::default();
    diag = diagnostic();
    assert_eq!(
        native.export_result_arrow_device(
            result,
            &rejected_consumer,
            &mut rejected_schema,
            &mut rejected_device,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT
    );
    assert!(rejected_schema.release.is_none());
    assert!(rejected_schema.private_data.is_null());
    assert!(rejected_device.array.release.is_none());
    assert!(rejected_device.array.private_data.is_null());
    let rejected_arrow_memory = native.context_memory_telemetry(context);
    assert_eq!(rejected_arrow_memory.live_export_reservations, 0);
    assert_eq!(rejected_arrow_memory.admitted_export_reservations, 3);
    assert_eq!(rejected_arrow_memory.rejected_export_reservations, 0);
    assert_eq!(
        rejected_arrow_memory.constructed_export_resource_adaptors,
        3
    );
    assert_eq!(rejected_arrow_memory.destroyed_export_resource_adaptors, 3);
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    diag = diagnostic();
    let arrow_status = native.export_result_arrow_device(
        result,
        &arrow_consumer,
        &mut arrow_schema,
        &mut arrow_device,
        &mut diag,
    );
    let arrow_message = diag
        .message
        .iter()
        .take_while(|byte| **byte != 0)
        .map(|byte| byte.to_ne_bytes()[0])
        .collect::<Vec<_>>();
    assert_eq!(
        arrow_status,
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "{}",
        String::from_utf8_lossy(&arrow_message)
    );
    assert!(arrow_schema.release.is_some());
    assert!(arrow_device.array.release.is_some());
    assert_eq!(
        arrow_device.device_id,
        i64::from(context_info.device_ordinal)
    );
    assert_eq!(arrow_device.device_type, ARROW_DEVICE_CUDA);
    assert!(!arrow_device.sync_event.is_null());
    assert_eq!(arrow_device.reserved, [0; 3]);
    assert_eq!(arrow_device.array.length, 3);
    assert_eq!(arrow_device.array.null_count, 0);
    assert_eq!(arrow_device.array.offset, 0);
    assert_eq!(arrow_device.array.n_buffers, 1);
    assert_eq!(arrow_device.array.n_children, 4);
    assert!(!arrow_device.array.buffers.is_null());
    assert!(!arrow_device.array.children.is_null());
    // SAFETY: both Arrow roots are live and the producer owns their child and
    // buffer-pointer arrays until their respective release callbacks run.
    let arrow_root_buffers = unsafe {
        std::slice::from_raw_parts(
            arrow_device.array.buffers,
            arrow_device.array.n_buffers as usize,
        )
    };
    assert!(arrow_root_buffers[0].is_null());
    // SAFETY: the live root reports exactly four non-null child slots.
    let arrow_children = unsafe {
        std::slice::from_raw_parts(
            arrow_device.array.children,
            arrow_device.array.n_children as usize,
        )
    };
    // SAFETY: the live schema reports exactly four non-null child slots.
    let schema_children = unsafe {
        std::slice::from_raw_parts(arrow_schema.children, arrow_schema.n_children as usize)
    };
    assert_eq!(arrow_schema.n_children, 4);
    // SAFETY: these NUL-terminated format strings are retained by the live
    // native schema root.
    assert_eq!(
        unsafe { CStr::from_ptr(arrow_schema.format) }.to_bytes(),
        b"+s"
    );
    let expected_formats = [b"g".as_slice(), b"b", b"i", b"l"];
    let expected_names = [b"measure".as_slice(), b"flag", b"small", b"large"];
    let expected_nulls = [1_i64, 0, 1, 0];
    let mut arrow_buffers = Vec::with_capacity(arrow_children.len());
    for index in 0..arrow_children.len() {
        let schema_child = schema_children[index];
        let array_child = arrow_children[index];
        assert!(!schema_child.is_null());
        assert!(!array_child.is_null());
        // SAFETY: each child pointer belongs to its still-live root.
        let schema_child = unsafe { &*schema_child };
        // SAFETY: each child pointer belongs to its still-live root.
        let array_child = unsafe { &*array_child };
        // SAFETY: child format/name are retained NUL-terminated strings.
        assert_eq!(
            unsafe { CStr::from_ptr(schema_child.format) }.to_bytes(),
            expected_formats[index]
        );
        // SAFETY: child format/name are retained NUL-terminated strings.
        assert_eq!(
            unsafe { CStr::from_ptr(schema_child.name) }.to_bytes(),
            expected_names[index]
        );
        assert_eq!(
            schema_child.flags,
            if result_fields[index].nullable == 1 {
                ARROW_FLAG_NULLABLE
            } else {
                0
            }
        );
        assert!(!schema_child.metadata.is_null());
        assert_eq!(array_child.length, 3);
        assert_eq!(array_child.null_count, expected_nulls[index]);
        assert_eq!(array_child.offset, 0);
        assert_eq!(array_child.n_buffers, 2);
        assert_eq!(array_child.n_children, 0);
        assert!(!array_child.buffers.is_null());
        // SAFETY: every primitive child exposes exactly validity and values.
        arrow_buffers.push(unsafe { std::slice::from_raw_parts(array_child.buffers, 2).to_vec() });
    }
    assert!(!arrow_buffers[0][0].is_null());
    assert!(arrow_buffers[1][0].is_null());
    assert!(!arrow_buffers[2][0].is_null());
    assert!(arrow_buffers[3][0].is_null());
    for buffers in &arrow_buffers {
        assert!(!buffers[1].is_null());
    }
    assert_eq!(arrow_buffers[0][1], device_columns[0].values);
    assert_ne!(arrow_buffers[1][1], device_columns[1].values);
    assert_eq!(arrow_buffers[2][1], device_columns[2].values);
    assert_eq!(arrow_buffers[3][1], device_columns[3].values);

    let first_export_memory = native.context_memory_telemetry(context);
    assert_eq!(first_export_memory.live_export_reservations, 1);
    assert_eq!(first_export_memory.peak_live_export_reservations, 1);
    assert_eq!(first_export_memory.admitted_export_reservations, 4);
    assert_eq!(first_export_memory.rejected_export_reservations, 0);
    assert_eq!(first_export_memory.live_export_resource_adaptors, 1);
    assert_eq!(first_export_memory.constructed_export_resource_adaptors, 4);
    assert_eq!(first_export_memory.destroyed_export_resource_adaptors, 3);
    assert_eq!(
        first_export_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: ARROW_EXPORT_DEVICE_BYTES,
            peak: ARROW_EXPORT_DEVICE_BYTES,
            total: 3 * HOST_EXPORT_DEVICE_BYTES + ARROW_EXPORT_DEVICE_BYTES,
        }
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    let extra_arrow_streams = [
        cuda.create_stream(context_info.cuda_context),
        cuda.create_stream(context_info.cuda_context),
    ];
    let export_function = native.export_result_arrow_device_function();
    let result_address = result as usize;
    let start = Arc::new(Barrier::new(3));
    let mut extra_exports = std::thread::scope(|scope| {
        let first_start = Arc::clone(&start);
        let first_consumer = CugeoGeometryCudfCudaConsumer {
            consumer_stream: extra_arrow_streams[0],
            ..consumer
        };
        let first = scope.spawn(move || {
            first_start.wait();
            let mut schema = ArrowSchema::default();
            let mut array = ArrowDeviceArray::default();
            let mut diagnostic = diagnostic();
            // SAFETY: the public result and copied consumer descriptor remain
            // live until both scoped calls join; each worker owns disjoint roots.
            let status = unsafe {
                export_function(
                    result_address as *mut CugeoGeometryCudfResult,
                    &first_consumer,
                    std::ptr::null(),
                    &mut schema,
                    &mut array,
                    &mut diagnostic,
                )
            };
            SendArrowExport {
                status,
                schema,
                array,
                diagnostic,
            }
        });
        let second_start = Arc::clone(&start);
        let second_consumer = CugeoGeometryCudfCudaConsumer {
            consumer_stream: extra_arrow_streams[1],
            ..consumer
        };
        let second = scope.spawn(move || {
            second_start.wait();
            let mut schema = ArrowSchema::default();
            let mut array = ArrowDeviceArray::default();
            let mut diagnostic = diagnostic();
            // SAFETY: identical lifetime argument to the first worker, with a
            // distinct stream and distinct caller-owned Arrow outputs.
            let status = unsafe {
                export_function(
                    result_address as *mut CugeoGeometryCudfResult,
                    &second_consumer,
                    std::ptr::null(),
                    &mut schema,
                    &mut array,
                    &mut diagnostic,
                )
            };
            SendArrowExport {
                status,
                schema,
                array,
                diagnostic,
            }
        });
        start.wait();
        [first.join().unwrap(), second.join().unwrap()]
    });
    for export in &extra_exports {
        let message = export
            .diagnostic
            .message
            .iter()
            .take_while(|byte| **byte != 0)
            .map(|byte| byte.to_ne_bytes()[0])
            .collect::<Vec<_>>();
        assert_eq!(
            export.status,
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "{}",
            String::from_utf8_lossy(&message)
        );
        assert!(export.schema.release.is_some());
        assert!(export.array.array.release.is_some());
    }
    let concurrent_export_memory = native.context_memory_telemetry(context);
    assert_eq!(concurrent_export_memory.live_export_reservations, 3);
    assert_eq!(concurrent_export_memory.peak_live_export_reservations, 3);
    assert_eq!(concurrent_export_memory.admitted_export_reservations, 6);
    assert_eq!(concurrent_export_memory.rejected_export_reservations, 0);
    assert_eq!(concurrent_export_memory.live_export_resource_adaptors, 3);
    assert_eq!(
        concurrent_export_memory.constructed_export_resource_adaptors,
        6
    );
    assert_eq!(
        concurrent_export_memory.destroyed_export_resource_adaptors,
        3
    );
    assert_eq!(
        concurrent_export_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: 3 * ARROW_EXPORT_DEVICE_BYTES,
            peak: 3 * ARROW_EXPORT_DEVICE_BYTES,
            total: 3 * HOST_EXPORT_DEVICE_BYTES + 3 * ARROW_EXPORT_DEVICE_BYTES,
        }
    );
    assert_eq!(
        concurrent_export_memory.admitted_device_bytes,
        16 + RESULT_DEVICE_BYTES + 3 * ARROW_EXPORT_DEVICE_BYTES
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    let recovery_arrow_stream = cuda.create_stream(context_info.cuda_context);
    let recovery_consumer = CugeoGeometryCudfCudaConsumer {
        consumer_stream: recovery_arrow_stream,
        ..consumer
    };
    let mut capacity_schema = ArrowSchema::default();
    let mut capacity_device = ArrowDeviceArray::default();
    diag = diagnostic();
    assert_eq!(
        native.export_result_arrow_device(
            result,
            &recovery_consumer,
            &mut capacity_schema,
            &mut capacity_device,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
    );
    assert!(capacity_schema.release.is_none());
    assert!(capacity_schema.private_data.is_null());
    assert!(capacity_device.array.release.is_none());
    assert!(capacity_device.array.private_data.is_null());
    let mut metadata_schema = ArrowSchema::default();
    diag = diagnostic();
    assert_eq!(
        native.export_result_arrow_schema(result, &mut metadata_schema, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "metadata schema remains available when array export cannot fit"
    );
    assert_eq!(metadata_schema.n_children, 4);
    assert_eq!(metadata_schema.flags, 0);
    for (index, (format, nullable)) in [("g", true), ("b", false), ("i", true), ("l", false)]
        .into_iter()
        .enumerate()
    {
        // SAFETY: the live struct schema names its four live children.
        let child = unsafe { &**metadata_schema.children.add(index) };
        assert!(child.release.is_some());
        // SAFETY: each live Arrow format is a NUL-terminated string.
        assert_eq!(
            unsafe { std::ffi::CStr::from_ptr(child.format) }.to_bytes(),
            format.as_bytes()
        );
        assert_eq!(child.flags, if nullable { 2 } else { 0 });
    }
    if !retain_metadata_schema {
        let release = metadata_schema
            .release
            .expect("live metadata schema release");
        // SAFETY: this is the first and only release of the metadata-only root.
        unsafe { release(&mut metadata_schema) };
        assert!(metadata_schema.release.is_none());
    }
    let exhausted_export_memory = native.context_memory_telemetry(context);
    assert_eq!(exhausted_export_memory.live_export_reservations, 3);
    assert_eq!(exhausted_export_memory.peak_live_export_reservations, 3);
    assert_eq!(exhausted_export_memory.admitted_export_reservations, 6);
    assert_eq!(exhausted_export_memory.rejected_export_reservations, 1);
    assert_eq!(exhausted_export_memory.live_export_resource_adaptors, 3);
    assert_eq!(
        exhausted_export_memory.constructed_export_resource_adaptors,
        7
    );
    assert_eq!(
        exhausted_export_memory.destroyed_export_resource_adaptors,
        4
    );
    assert_eq!(
        exhausted_export_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: EXPORT_DEVICE_LIMIT_BYTES,
            peak: EXPORT_DEVICE_LIMIT_BYTES,
            total: 3 * HOST_EXPORT_DEVICE_BYTES + EXPORT_DEVICE_LIMIT_BYTES,
        }
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    measure.fill(f64::NAN);
    measure_validity.fill(0xff);
    flag.fill(0xff);
    small.fill(i32::MIN);
    small_validity.fill(0xff);
    large.fill(i64::MIN);
    diag = diagnostic();
    assert_eq!(
        native.result_to_host(result, &mut output, &mut diag),
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
    );
    assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
    assert!(measure.iter().all(|value| value.is_nan()));
    assert_eq!(measure_validity, [0xff; 3]);
    assert_eq!(flag, [0xff; 3]);
    assert_eq!(small, [i32::MIN; 3]);
    assert_eq!(small_validity, [0xff; 3]);
    assert_eq!(large, [i64::MIN; 3]);
    let exhausted_host_memory = native.context_memory_telemetry(context);
    assert_eq!(exhausted_host_memory.live_export_reservations, 3);
    assert_eq!(exhausted_host_memory.peak_live_export_reservations, 3);
    assert_eq!(exhausted_host_memory.admitted_export_reservations, 6);
    assert_eq!(exhausted_host_memory.rejected_export_reservations, 2);
    assert_eq!(exhausted_host_memory.live_export_resource_adaptors, 3);
    assert_eq!(
        exhausted_host_memory.constructed_export_resource_adaptors,
        8
    );
    assert_eq!(exhausted_host_memory.destroyed_export_resource_adaptors, 5);
    assert_eq!(
        exhausted_host_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: EXPORT_DEVICE_LIMIT_BYTES,
            peak: EXPORT_DEVICE_LIMIT_BYTES,
            total: 3 * HOST_EXPORT_DEVICE_BYTES + EXPORT_DEVICE_LIMIT_BYTES,
        }
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    let first_extra_schema_release = extra_exports[0]
        .schema
        .release
        .expect("live first extra Arrow schema release");
    // SAFETY: this is the first and only release of this independent root.
    unsafe { first_extra_schema_release(&mut extra_exports[0].schema) };
    let first_extra_array_release = extra_exports[0]
        .array
        .array
        .release
        .expect("live first extra Arrow array release");
    // SAFETY: this is the first and only release of this independent root.
    unsafe { first_extra_array_release(&mut extra_exports[0].array.array) };

    diag = diagnostic();
    assert_eq!(
        native.result_to_host(result, &mut output, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert_eq!(measure[..2], [1.5, 2.5]);
    assert_eq!(measure_validity, [1, 1, 0]);
    assert_eq!(flag, [1, 0, 1]);
    assert_eq!([small[0], small[2]], [10, 30]);
    assert_eq!(small_validity, [1, 0, 1]);
    assert_eq!(large, [100, 200, 300]);
    let recovered_host_memory = native.context_memory_telemetry(context);
    assert_eq!(recovered_host_memory.live_export_reservations, 2);
    assert_eq!(recovered_host_memory.peak_live_export_reservations, 3);
    assert_eq!(recovered_host_memory.admitted_export_reservations, 7);
    assert_eq!(recovered_host_memory.rejected_export_reservations, 2);
    assert_eq!(recovered_host_memory.live_export_resource_adaptors, 2);
    assert_eq!(
        recovered_host_memory.constructed_export_resource_adaptors,
        9
    );
    assert_eq!(recovered_host_memory.destroyed_export_resource_adaptors, 7);
    assert_eq!(
        recovered_host_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: 2 * ARROW_EXPORT_DEVICE_BYTES,
            peak: EXPORT_DEVICE_LIMIT_BYTES,
            total: 4 * HOST_EXPORT_DEVICE_BYTES + EXPORT_DEVICE_LIMIT_BYTES,
        }
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    let mut recovered_schema = ArrowSchema::default();
    let mut recovered_device = ArrowDeviceArray::default();
    diag = diagnostic();
    let recovered_status = native.export_result_arrow_device(
        result,
        &recovery_consumer,
        &mut recovered_schema,
        &mut recovered_device,
        &mut diag,
    );
    let recovered_message = diag
        .message
        .iter()
        .take_while(|byte| **byte != 0)
        .map(|byte| byte.to_ne_bytes()[0])
        .collect::<Vec<_>>();
    assert_eq!(
        recovered_status,
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "{}",
        String::from_utf8_lossy(&recovered_message)
    );
    assert!(recovered_schema.release.is_some());
    assert!(recovered_device.array.release.is_some());
    let recovered_export_memory = native.context_memory_telemetry(context);
    assert_eq!(recovered_export_memory.live_export_reservations, 3);
    assert_eq!(recovered_export_memory.peak_live_export_reservations, 3);
    assert_eq!(recovered_export_memory.admitted_export_reservations, 8);
    assert_eq!(recovered_export_memory.rejected_export_reservations, 2);
    assert_eq!(recovered_export_memory.live_export_resource_adaptors, 3);
    assert_eq!(
        recovered_export_memory.constructed_export_resource_adaptors,
        10
    );
    assert_eq!(
        recovered_export_memory.destroyed_export_resource_adaptors,
        7
    );
    assert_eq!(
        recovered_export_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: EXPORT_DEVICE_LIMIT_BYTES,
            peak: EXPORT_DEVICE_LIMIT_BYTES,
            total: 4 * HOST_EXPORT_DEVICE_BYTES + 4 * ARROW_EXPORT_DEVICE_BYTES,
        }
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    let recovered_schema_release = recovered_schema
        .release
        .expect("live recovered Arrow schema release");
    let recovered_array_release = recovered_device
        .array
        .release
        .expect("live recovered Arrow array release");
    let recovered_schema_address = (&mut recovered_schema as *mut ArrowSchema) as usize;
    let recovered_array_address = (&mut recovered_device.array as *mut ArrowArray) as usize;
    let release_start = Arc::new(Barrier::new(3));
    std::thread::scope(|scope| {
        let schema_start = Arc::clone(&release_start);
        let schema_release = scope.spawn(move || {
            schema_start.wait();
            // SAFETY: this worker performs the first and only release of the
            // recovered schema root; the sibling owns the disjoint array root.
            unsafe { recovered_schema_release(recovered_schema_address as *mut ArrowSchema) };
        });
        let array_start = Arc::clone(&release_start);
        let array_release = scope.spawn(move || {
            array_start.wait();
            // SAFETY: this worker performs the first and only release of the
            // recovered device root; both roots intentionally share one
            // thread-safe native closure.
            unsafe { recovered_array_release(recovered_array_address as *mut ArrowArray) };
        });
        release_start.wait();
        schema_release.join().unwrap();
        array_release.join().unwrap();
    });
    assert!(recovered_schema.release.is_none());
    assert!(recovered_device.array.release.is_none());

    let second_extra_array_release = extra_exports[1]
        .array
        .array
        .release
        .expect("live second extra Arrow array release");
    // SAFETY: release the second export in the opposite root order.
    unsafe { second_extra_array_release(&mut extra_exports[1].array.array) };
    let second_extra_schema_release = extra_exports[1]
        .schema
        .release
        .expect("live second extra Arrow schema release");
    // SAFETY: this is the first and only release of this independent root.
    unsafe { second_extra_schema_release(&mut extra_exports[1].schema) };
    for stream in extra_arrow_streams {
        cuda.destroy_stream(context_info.cuda_context, stream);
    }
    cuda.destroy_stream(context_info.cuda_context, recovery_arrow_stream);
    let retained_export_memory = native.context_memory_telemetry(context);
    assert_eq!(retained_export_memory.live_export_reservations, 1);
    assert_eq!(retained_export_memory.peak_live_export_reservations, 3);
    assert_eq!(retained_export_memory.admitted_export_reservations, 8);
    assert_eq!(retained_export_memory.rejected_export_reservations, 2);
    assert_eq!(retained_export_memory.live_export_resource_adaptors, 1);
    assert_eq!(
        retained_export_memory.constructed_export_resource_adaptors,
        10
    );
    assert_eq!(retained_export_memory.destroyed_export_resource_adaptors, 9);
    assert_eq!(
        retained_export_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: ARROW_EXPORT_DEVICE_BYTES,
            peak: 3 * ARROW_EXPORT_DEVICE_BYTES,
            total: 4 * HOST_EXPORT_DEVICE_BYTES + 4 * ARROW_EXPORT_DEVICE_BYTES,
        }
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    let mut cudf_measure = [f64::NAN; 3];
    let mut cudf_flag = [0xff_u8; 3];
    let mut cudf_small = [i32::MIN; 3];
    let mut cudf_large = [i64::MIN; 3];
    let mut cudf_measure_validity = [0xff_u8; 3];
    let mut cudf_flag_validity = [0xff_u8; 3];
    let mut cudf_small_validity = [0xff_u8; 3];
    let mut cudf_large_validity = [0xff_u8; 3];
    let mut cudf_columns = [
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: result_fields[0].field_id,
            logical_type: result_fields[0].logical_type,
            decimal_precision: result_fields[0].decimal_precision,
            decimal_scale: result_fields[0].decimal_scale,
            time_unit: result_fields[0].time_unit,
            timestamp_adjusted_to_utc: result_fields[0].timestamp_adjusted_to_utc,
            type_digest: result_fields[0].type_digest,
            nullable: result_fields[0].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[0].name,
            row_count: 3,
            values: cudf_measure.as_mut_ptr().cast(),
            values_bytes: size_of::<[f64; 3]>() as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: cudf_measure_validity.as_mut_ptr(),
            validity_bytes: cudf_measure_validity.len() as u64,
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
            nullable: result_fields[1].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[1].name,
            row_count: 3,
            values: cudf_flag.as_mut_ptr().cast(),
            values_bytes: cudf_flag.len() as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: cudf_flag_validity.as_mut_ptr(),
            validity_bytes: cudf_flag_validity.len() as u64,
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
            nullable: result_fields[2].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[2].name,
            row_count: 3,
            values: cudf_small.as_mut_ptr().cast(),
            values_bytes: size_of::<[i32; 3]>() as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: cudf_small_validity.as_mut_ptr(),
            validity_bytes: cudf_small_validity.len() as u64,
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
            nullable: result_fields[3].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: result_fields[3].name,
            row_count: 3,
            values: cudf_large.as_mut_ptr().cast(),
            values_bytes: size_of::<[i64; 3]>() as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: cudf_large_validity.as_mut_ptr(),
            validity_bytes: cudf_large_validity.len() as u64,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
    ];
    let mut cudf_output = CugeoGeometryCudfMutableHostTableDesc {
        shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        row_count: 3,
        column_count: cudf_columns.len() as u64,
        columns: cudf_columns.as_mut_ptr(),
        ..CugeoGeometryCudfMutableHostTableDesc::new()
    };
    diag = diagnostic();
    assert_eq!(
        native.consume_arrow_device_with_cudf(
            &arrow_schema,
            &arrow_device,
            arrow_stream,
            &mut cudf_output,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    // Values under NULL rows (measure row 2, small row 1) are unspecified.
    assert_eq!(cudf_measure[..2], [1.5, 2.5]);
    assert_eq!(cudf_measure_validity, [1, 1, 0]);
    assert_eq!(cudf_flag, [1, 0, 1]);
    assert_eq!(cudf_flag_validity, [1, 1, 1]);
    assert_eq!([cudf_small[0], cudf_small[2]], [10, 30]);
    assert_eq!(cudf_small_validity, [1, 0, 1]);
    assert_eq!(cudf_large, [100, 200, 300]);
    assert_eq!(cudf_large_validity, [1, 1, 1]);

    let mut arrow_measure = [f64::NAN; 3];
    let mut arrow_flag_bits = [0xff_u8; 1];
    let mut arrow_small = [i32::MIN; 3];
    let mut arrow_large = [i64::MIN; 3];
    let mut arrow_measure_mask = [0xff_u8; 1];
    let mut arrow_small_mask = [0xff_u8; 1];
    let arrow_copies = [
        (
            arrow_measure.as_mut_ptr().cast(),
            arrow_buffers[0][1],
            size_of::<[f64; 3]>(),
        ),
        (
            arrow_flag_bits.as_mut_ptr().cast(),
            arrow_buffers[1][1],
            arrow_flag_bits.len(),
        ),
        (
            arrow_small.as_mut_ptr().cast(),
            arrow_buffers[2][1],
            size_of::<[i32; 3]>(),
        ),
        (
            arrow_large.as_mut_ptr().cast(),
            arrow_buffers[3][1],
            size_of::<[i64; 3]>(),
        ),
        (
            arrow_measure_mask.as_mut_ptr().cast(),
            arrow_buffers[0][0],
            arrow_measure_mask.len(),
        ),
        (
            arrow_small_mask.as_mut_ptr().cast(),
            arrow_buffers[2][0],
            arrow_small_mask.len(),
        ),
    ];
    for (destination, source, bytes) in arrow_copies {
        cuda.copy_to_host_async(
            context_info.cuda_context,
            arrow_stream,
            destination,
            source,
            bytes,
        );
    }

    // From here the CUDA lease and the two Arrow roots retain all producer
    // storage. Release the public result before either consumer retirement
    // path.
    native.release_result(result);
    diag = diagnostic();
    assert_eq!(native.release_result_lease(lease, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);
    // Values under NULL rows and bitmap bits past row 2 are unspecified.
    assert_eq!(device_measure[..2], [1.5, 2.5]);
    assert_eq!(device_measure_mask[0] & 0b111, 0b011);
    assert_eq!(device_flag, [1, 0, 1]);
    assert_eq!([device_small[0], device_small[2]], [10, 30]);
    assert_eq!(device_small_mask[0] & 0b111, 0b101);
    assert_eq!(device_large, [100, 200, 300]);

    let schema_release = arrow_schema.release.expect("live Arrow schema release");
    // SAFETY: this is the first and only release of the live schema root.
    unsafe { schema_release(&mut arrow_schema) };
    assert!(arrow_schema.release.is_none());
    let array_release = arrow_device
        .array
        .release
        .expect("live Arrow device release");
    // SAFETY: this is the first and only release of the live device root. It
    // synchronizes `arrow_stream` before retiring the packed BOOL allocation.
    unsafe { array_release(&mut arrow_device.array) };
    assert!(arrow_device.array.release.is_none());
    assert_eq!(arrow_measure[..2], [1.5, 2.5]);
    assert_eq!(arrow_measure_mask[0] & 0b111, 0b011);
    assert_eq!(arrow_flag_bits[0] & 0b111, 0b101);
    assert_eq!([arrow_small[0], arrow_small[2]], [10, 30]);
    assert_eq!(arrow_small_mask[0] & 0b111, 0b101);
    assert_eq!(arrow_large, [100, 200, 300]);
    // The retry leases below still hold the result.
    assert!(owner_calls.load(Ordering::Acquire) <= 1);
    poison_released_input(
        &cuda,
        context_info.cuda_context,
        producer_stream,
        &owner_calls,
        &all_allocations,
    );
    let exports_retired_memory = native.context_memory_telemetry(context);
    assert_eq!(exports_retired_memory.live_export_reservations, 0);
    assert_eq!(exports_retired_memory.peak_live_export_reservations, 3);
    assert_eq!(exports_retired_memory.admitted_export_reservations, 8);
    assert_eq!(exports_retired_memory.rejected_export_reservations, 2);
    assert_eq!(exports_retired_memory.live_export_resource_adaptors, 0);
    assert_eq!(
        exports_retired_memory.constructed_export_resource_adaptors,
        10
    );
    assert_eq!(
        exports_retired_memory.destroyed_export_resource_adaptors,
        10
    );
    assert_eq!(
        exports_retired_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter {
            live: 0,
            peak: 3 * ARROW_EXPORT_DEVICE_BYTES,
            total: 4 * HOST_EXPORT_DEVICE_BYTES + 4 * ARROW_EXPORT_DEVICE_BYTES,
        }
    );
    assert_eq!(
        exports_retired_memory.admitted_device_bytes,
        16 + RESULT_DEVICE_BYTES
    );
    assert_current_resource_sentinel(native.current_resource_telemetry(current_resource_observer));

    // In the all-callers-released lane, the last retry lease or metadata schema
    // below owns the final reference to the result and therefore its context.
    // Finish the observer while that context and its execution stream are
    // still live. The separately created compatible context keeps only the
    // CUDA primary context alive for caller-owned stream/allocation cleanup.
    let early_final_current = release_all_callers_before_consumers
        .then(|| native.release_current_resource_observer(current_resource_observer));

    let retry_lease_count = retry_leases.len();
    for (index, (failure_stage, retry_lease)) in retry_leases.into_iter().enumerate() {
        diag = diagnostic();
        assert_eq!(
            native.release_result_lease_fail_once(retry_lease, failure_stage, &mut diag),
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
        );
        assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);

        diag = diagnostic();
        assert_eq!(
            native.release_result_lease(retry_lease, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        if !release_all_callers_before_consumers {
            assert_eq!(
                native
                    .context_memory_telemetry(context)
                    .live_result_reservations,
                u64::from(index + 1 != retry_lease_count)
            );
        }
    }
    if retain_metadata_schema {
        assert!(release_all_callers_before_consumers);
        // api.h keeps the result/context until schema release, after the caller
        // has released its handles and every array/lease consumer has retired.
        let allocator = schema_allocator.as_ref().expect("schema context allocator");
        assert_eq!(allocator.releases(), 0);
        let (bytes, allocations) = allocator.live();
        assert!(
            bytes > 0 && allocations > 0,
            "schema retains context allocations"
        );
        let root = MetadataSchemaRoot(metadata_schema);
        std::thread::spawn(move || root.inspect_and_release())
            .join()
            .expect("metadata schema remains readable and releases on another thread");
        allocator.assert_balanced();
    }
    // The caller's table and every handle derived from the result are
    // released: the input owner has run, once.
    assert_eq!(owner_calls.load(Ordering::Acquire), 1);
    if !release_all_callers_before_consumers {
        let retired_memory = native.context_memory_telemetry(context);
        assert_context_telemetry_header(&retired_memory, context_desc.composite_device_bytes);
        assert_eq!(retired_memory.admitted_device_bytes, 16);
        assert_eq!(retired_memory.live_queries, 0);
        assert_eq!(retired_memory.admitted_queries, 1);
        assert_eq!(retired_memory.live_input_reservations, 0);
        assert_eq!(retired_memory.unique_external_input_allocations, 0);
        assert_eq!(retired_memory.live_result_reservations, 0);
        assert_eq!(retired_memory.published_result_reservations, 1);
        assert_eq!(retired_memory.retired_result_reservations, 1);
        assert_eq!(retired_memory.live_export_reservations, 0);
        assert_eq!(
            retired_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL],
            CugeoGeometryCudfTestMemoryCounter {
                live: 0,
                peak: external_input_device_bytes,
                total: external_input_device_bytes,
            }
        );
        assert_eq!(
            retired_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED],
            CugeoGeometryCudfTestMemoryCounter {
                live: 0,
                peak: owned_input_device_bytes,
                total: owned_input_device_bytes,
            }
        );
        assert_eq!(
            retired_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
            CugeoGeometryCudfTestMemoryCounter {
                live: 0,
                peak: 3 * ARROW_EXPORT_DEVICE_BYTES,
                total: 4 * HOST_EXPORT_DEVICE_BYTES + 4 * ARROW_EXPORT_DEVICE_BYTES,
            }
        );
        assert_eq!(
            retired_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_PROCESS_PINNED_HOST],
            CugeoGeometryCudfTestMemoryCounter {
                live: pinned_host_bytes,
                peak: pinned_host_bytes,
                total: pinned_host_bytes,
            }
        );
    }
    native.verify_pinned_resource();
    if !release_all_callers_before_consumers {
        assert_current_resource_sentinel(
            native.current_resource_telemetry(current_resource_observer),
        );
    }
    for (allocation, _) in all_allocations {
        cuda.free(context_info.cuda_context, allocation);
    }
    cuda.destroy_stream(context_info.cuda_context, producer_stream);
    cuda.destroy_stream(context_info.cuda_context, consumer_stream);
    cuda.destroy_stream(context_info.cuda_context, arrow_stream);
    let final_current = early_final_current
        .unwrap_or_else(|| native.release_current_resource_observer(current_resource_observer));
    assert_eq!(final_current.live_bytes, 0);
    assert!(final_current.peak_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
    assert!(final_current.total_bytes >= CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES);
    assert_eq!(final_current.live_allocations, 0);
    assert!(final_current.peak_allocations >= 1);
    assert!(final_current.total_allocations >= 1);
    assert_eq!(
        final_current.sentinel_bytes,
        CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES
    );
    if !release_all_callers_before_consumers {
        if release_context_before_consumers {
            native.release_program(program);
        } else {
            native.release_context(context);
        }
    } else {
        native.release_context(compatible_context);
    }
}
