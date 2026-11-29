// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(clippy::too_many_arguments)]
fn run_native_live_grouped_spatial_count_for(
    case: &str,
    point_states: &[u8],
    key_values: &[i64],
    key_validity: &[u8],
    expected: &[(Option<i64>, i64)],
    result_failure_stage: Option<u32>,
    exhaust_domain_once: Option<usize>,
    retain_result_alias: bool,
    cuda_lease_outlives_result: bool,
    arrow_ownership_order: GroupedArrowOwnershipOrder,
    operation: Operation,
    region_point: bool,
    variant: &str,
) {
    const MIB: u64 = 1024 * 1024;
    const CUGEO_GEOMETRY_CUDA_POINT: u32 = 1;
    const CUGEO_GEOMETRY_CUDA_REGION: u32 = 2;
    let report_memory = case == "memory envelope telemetry";
    let prior_resource = case == "prior current resource";

    let native = NativeApi::load();
    // A foreign CUDA context's stream holds the prior resource's sentinel.
    let prior = prior_resource.then(|| {
        let cuda = CudaDriver::load();
        cuda.init();
        let foreign = cuda.create_secondary_context(0);
        let stream = cuda.create_stream(foreign);
        let observer = native.create_current_resource_observer(stream);
        assert_current_resource_sentinel(native.current_resource_telemetry(observer));
        (cuda, foreign, stream, observer)
    });
    let sdk = sdk_identity(&native);
    let (provider, profile) = (sdk.provider.as_slice(), sdk.profile.as_slice());
    let qualification = sdk.qualification;
    let spatial_component = sdk.component;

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
    let relational_envelope_bytes = 256 * MIB;
    let context_desc = CugeoGeometryCudfContextDesc {
        device_ordinal: 0,
        pinned_host_policy: CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE,
        process_id: u64::from(std::process::id()),
        maximum_rows: 1_024,
        input_device_bytes: 64 * MIB,
        spatial_device_bytes: 512 * MIB,
        relational_device_bytes: relational_envelope_bytes,
        export_device_bytes: MIB,
        composite_device_bytes: 64 * MIB + 512 * MIB + relational_envelope_bytes + MIB + 16,
        pinned_host_bytes: MIB,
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
        device_allocator: ptr::null(),
        host_allocator: ptr::null(),
        ..CugeoGeometryCudfContextDesc::new()
    };
    let mut context = ptr::null_mut();
    assert_eq!(
        native.create_context(&context_desc, &mut context, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "context creation diagnostic status {}",
        diag.status
    );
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
    assert_eq!(
        native.context_info(context, &mut context_info, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let current_resource_observer = match &prior {
        Some((_, _, _, observer)) => Some(*observer),
        None => report_memory
            .then(|| native.create_current_resource_observer(context_info.execution_stream)),
    };
    if let Some(observer) = current_resource_observer {
        assert_current_resource_sentinel(native.current_resource_telemetry(observer));
    }

    let planned =
        grouped_spatial_count_stage_program(operation, region_point, build.complete_backend_digest);
    let owned = planned.descriptor();
    let mut program_desc = owned.descriptor();
    program_desc.required_backend_digest = build.complete_backend_digest;
    let mut program = ptr::null_mut();
    assert_eq!(
        native.compile_public(
            b"cugeo_geometry_cudf_program_compile_records\0",
            context,
            &program_desc,
            &mut program,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "program compilation diagnostic status {}",
        diag.status
    );
    let mut program_info = program_info(0);
    assert_eq!(
        native.program_info(program, &mut program_info, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );

    let mut spatial = ptr::null_mut();
    assert_eq!(
        native.borrow_cugeo_geometry_cuda(context, &mut spatial, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let initial_spatial_memory = report_memory.then(|| native.spatial_memory_telemetry(spatial));
    let corpus = phase4_exploration_common::phase4_exploration_corpus();
    let point_rows = corpus.point_xy.len() as u64;
    let zone_rows = corpus.zone_rings.len() as u64;
    assert_eq!(point_states.len() as u64, point_rows);
    assert_eq!(key_values.len() as u64, zone_rows);
    assert_eq!(key_validity.len() as u64, zone_rows);
    let mut point_coordinates = corpus
        .point_xy
        .iter()
        .flat_map(|[x, y]| [*x, *y, 0.0, 0.0])
        .collect::<Vec<_>>();
    let mut region_coordinates = corpus
        .zone_rings
        .iter()
        .flatten()
        .flat_map(|[x, y]| [*x, *y, 0.0, 0.0])
        .collect::<Vec<_>>();
    let mut source_point_states = point_states.to_vec();
    let mut source_key_values = key_values.to_vec();
    let mut source_key_validity = key_validity.to_vec();
    let mut point_dimensions = vec![0_u8; point_rows as usize];
    let mut region_states = vec![2_u8; zone_rows as usize];
    let mut region_dimensions = vec![0_u8; zone_rows as usize];
    let mut families = vec![3_u8; zone_rows as usize];
    let mut row_parts = (0..=zone_rows).collect::<Vec<_>>();
    let mut part_rings = (0..=zone_rows).collect::<Vec<_>>();
    let mut ring_coordinates = Vec::with_capacity(zone_rows as usize + 1);
    ring_coordinates.push(0_u64);
    for ring in &corpus.zone_rings {
        ring_coordinates.push(ring_coordinates.last().copied().unwrap() + ring.len() as u64);
    }
    let region_vertices = ring_coordinates.last().copied().unwrap();
    let point_desc = CugeoGeometryCudaGeometryDesc {
        kind: CUGEO_GEOMETRY_CUDA_POINT,
        flags: 0,
        rows: point_rows,
        parts: 0,
        rings: 0,
        vertices: point_rows,
        coordinate_stride_bytes: 32,
        coordinates_bytes: std::mem::size_of_val(point_coordinates.as_slice()) as u64,
        states_bytes: source_point_states.len() as u64,
        dimensions_bytes: point_dimensions.len() as u64,
        families_bytes: 0,
        row_parts_bytes: 0,
        part_rings_bytes: 0,
        ring_coordinates_bytes: 0,
        coordinates: point_coordinates.as_ptr(),
        states: source_point_states.as_ptr(),
        dimensions: point_dimensions.as_ptr(),
        families: ptr::null(),
        row_parts: ptr::null(),
        part_rings: ptr::null(),
        ring_coordinates: ptr::null(),
        identity: CugeoGeometryCudaGeometryIdentity {
            hi: 1,
            lo: 0,
            assurance_hi: 1,
            assurance_lo: 0,
            assurance: 1,
            srid: 0,
            srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
        },
        ..CugeoGeometryCudaGeometryDesc::new()
    };
    let region_desc = CugeoGeometryCudaGeometryDesc {
        kind: CUGEO_GEOMETRY_CUDA_REGION,
        flags: 0,
        rows: zone_rows,
        parts: zone_rows,
        rings: zone_rows,
        vertices: region_vertices,
        coordinate_stride_bytes: 32,
        coordinates_bytes: std::mem::size_of_val(region_coordinates.as_slice()) as u64,
        states_bytes: region_states.len() as u64,
        dimensions_bytes: region_dimensions.len() as u64,
        families_bytes: families.len() as u64,
        row_parts_bytes: std::mem::size_of_val(row_parts.as_slice()) as u64,
        part_rings_bytes: std::mem::size_of_val(part_rings.as_slice()) as u64,
        ring_coordinates_bytes: std::mem::size_of_val(ring_coordinates.as_slice()) as u64,
        coordinates: region_coordinates.as_ptr(),
        states: region_states.as_ptr(),
        dimensions: region_dimensions.as_ptr(),
        families: families.as_ptr(),
        row_parts: row_parts.as_ptr(),
        part_rings: part_rings.as_ptr(),
        ring_coordinates: ring_coordinates.as_ptr(),
        identity: CugeoGeometryCudaGeometryIdentity {
            hi: 2,
            lo: 0,
            assurance_hi: 2,
            assurance_lo: 0,
            assurance: 1,
            srid: 0,
            srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
        },
        ..CugeoGeometryCudaGeometryDesc::new()
    };
    let mut cugeo_geometry_cuda_diag = CugeoGeometryCudaDiagnostic::new();
    let mut point_geometry = ptr::null_mut();
    let mut region_geometry = ptr::null_mut();
    assert_eq!(
        native.upload_geometry(spatial, &point_desc, &mut point_geometry, &mut cugeo_geometry_cuda_diag),
        0
    );
    assert_eq!(
        native.upload_geometry(spatial, &region_desc, &mut region_geometry, &mut cugeo_geometry_cuda_diag),
        0
    );

    let owner_calls = Box::new(AtomicUsize::new(0));
    let owner_desc = CugeoGeometryCudfExternalOwnerDesc {
        state: ptr::from_ref(owner_calls.as_ref()).cast_mut().cast(),
        release: Some(counting_owner_callback),
        ..CugeoGeometryCudfExternalOwnerDesc::new()
    };
    let mut storage_owner = ptr::null_mut();
    assert_eq!(
        native.create_external_owner(&owner_desc, &mut storage_owner, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let cuda = CugeoGeometryCudfCudaAccess {
        device_ordinal: context_info.device_ordinal,
        producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_READY,
        cuda_context: context_info.cuda_context,
        producer_handle: 0,
        context_identity: context_info.context_identity,
        producer_identity: CugeoGeometryCudfIdentity::new(0, 0),
        ..CugeoGeometryCudfCudaAccess::new()
    };
    let point_domain = CugeoGeometryCudfIdentity::new(601, 602);
    let region_domain = CugeoGeometryCudfIdentity::new(603, 604);
    let point_table_desc = CugeoGeometryCudfTableDesc {
        input_id: CugeoGeometryCudfBytes {
            data: b"points".as_ptr(),
            size: 6,
        },
        row_domain_name: CugeoGeometryCudfBytes {
            data: b"point-rows".as_ptr(),
            size: 10,
        },
        row_count: point_rows,
        column_count: 0,
        columns: ptr::null(),
        table_version: CugeoGeometryCudfIdentity::new(605, 606),
        table_owner: CugeoGeometryCudfIdentity::new(607, 608),
        row_domain_version: point_domain,
        row_domain_owner: CugeoGeometryCudfIdentity::new(609, 610),
        ..CugeoGeometryCudfTableDesc::new()
    };
    // Decoded geometry is typed by its observed families, not by the Binary
    // read field it replaces.
    let point_sidecars = [CugeoGeometryCudfProviderGeometrySidecarDesc {
        field_id: 10,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        nullable: 1,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
        field_name: CugeoGeometryCudfBytes {
            data: b"geom".as_ptr(),
            size: 4,
        },
        type_digest: value_type_digest(&ValueType::geometry([Family::Point], true)),
        family_mask: CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        axes: CUGEO_GEOMETRY_CUDF_AXES_XY,
        srid: 0,

        row_count: point_rows,
        provider_object: point_geometry.cast(),

        provider_object_kind: 1,
        provider_object_version: 1,
        provider_identity: spatial_component,
        qualification_identity: qualification,
        geometry_version: CugeoGeometryCudfIdentity::new(1, 0),
        geometry_owner: CugeoGeometryCudfIdentity::new(611, 612),
        row_domain_version: point_domain,
        row_domain_owner: point_table_desc.row_domain_owner,
        storage_owner,
        cuda: &cuda,
        ..CugeoGeometryCudfProviderGeometrySidecarDesc::new()
    }];
    let point_provider = CugeoGeometryCudfProviderSpatialTableDesc {
        table: &point_table_desc,
        geometry_count: 1,
        geometries: point_sidecars.as_ptr(),
        ..CugeoGeometryCudfProviderSpatialTableDesc::new()
    };
    let key_columns = [CugeoGeometryCudfColumnDesc {
        field_id: 21,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: value_type_digest(&ValueType::int64(true)),
        nullable: 1,
        residency: CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        field_name: CugeoGeometryCudfBytes {
            data: b"key".as_ptr(),
            size: 3,
        },
        row_count: zone_rows,
        values: source_key_values.as_ptr().cast(),
        values_bytes: std::mem::size_of_val(source_key_values.as_slice()) as u64,
        text_offsets: ptr::null(),
        text_offsets_bytes: 0,
        text_chars: ptr::null(),
        text_chars_bytes: 0,
        validity: CugeoGeometryCudfValidityDesc {
            encoding: CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW,
            data: source_key_validity.as_ptr().cast(),
            byte_length: source_key_validity.len() as u64,
            bit_offset: 0,
            ..CugeoGeometryCudfValidityDesc::new()
        },
        column_version: CugeoGeometryCudfIdentity::new(613, 614),
        column_owner: CugeoGeometryCudfIdentity::new(615, 616),
        storage_owner: ptr::null_mut(),
        cuda: ptr::null(),
        ..CugeoGeometryCudfColumnDesc::new()
    }];
    let zone_table_desc = CugeoGeometryCudfTableDesc {
        input_id: CugeoGeometryCudfBytes {
            data: b"zones".as_ptr(),
            size: 5,
        },
        row_domain_name: CugeoGeometryCudfBytes {
            data: b"zone-rows".as_ptr(),
            size: 9,
        },
        row_count: zone_rows,
        column_count: 1,
        columns: key_columns.as_ptr(),
        table_version: CugeoGeometryCudfIdentity::new(617, 618),
        table_owner: CugeoGeometryCudfIdentity::new(619, 620),
        row_domain_version: region_domain,
        row_domain_owner: CugeoGeometryCudfIdentity::new(621, 622),
        ..CugeoGeometryCudfTableDesc::new()
    };
    let region_sidecars = [CugeoGeometryCudfProviderGeometrySidecarDesc {
        field_id: 20,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        nullable: 1,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
        field_name: CugeoGeometryCudfBytes {
            data: b"geom".as_ptr(),
            size: 4,
        },
        type_digest: value_type_digest(&ValueType::geometry([Family::Polygon], true)),
        family_mask: CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        axes: CUGEO_GEOMETRY_CUDF_AXES_XY,
        srid: 0,

        row_count: zone_rows,
        provider_object: region_geometry.cast(),

        provider_object_kind: 1,
        provider_object_version: 1,
        provider_identity: spatial_component,
        qualification_identity: qualification,
        geometry_version: CugeoGeometryCudfIdentity::new(2, 0),
        geometry_owner: CugeoGeometryCudfIdentity::new(623, 624),
        row_domain_version: region_domain,
        row_domain_owner: zone_table_desc.row_domain_owner,
        storage_owner,
        cuda: &cuda,
        ..CugeoGeometryCudfProviderGeometrySidecarDesc::new()
    }];
    let region_provider = CugeoGeometryCudfProviderSpatialTableDesc {
        table: &zone_table_desc,
        geometry_count: 1,
        geometries: region_sidecars.as_ptr(),
        ..CugeoGeometryCudfProviderSpatialTableDesc::new()
    };
    let mut point_table = ptr::null_mut();
    let mut region_table = ptr::null_mut();
    assert_eq!(
        native.import_provider_spatial_table(context, &point_provider, &mut point_table, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "point import diagnostic status {}",
        diag.status
    );
    assert_eq!(
        native.import_provider_spatial_table(
            context,
            &region_provider,
            &mut region_table,
            &mut diag
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "region import diagnostic status {}",
        diag.status
    );
    native.release_geometry(point_geometry);
    native.release_geometry(region_geometry);
    native.release_external_owner(storage_owner);
    let imported_spatial_memory = report_memory.then(|| native.spatial_memory_telemetry(spatial));
    let imported_memory = report_memory.then(|| native.context_memory_telemetry(context));
    if let Some(snapshot) = imported_memory {
        assert_eq!(snapshot.live_input_reservations, 2);
        assert!(snapshot.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED].live > 0);
        assert_eq!(
            snapshot.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL].live,
            0
        );
        assert_eq!(
            snapshot.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_PROCESS_PINNED_HOST].live,
            MIB
        );
        assert_eq!(snapshot.live_queries, 0);
        assert_eq!(snapshot.live_result_reservations, 0);
    }
    if let (Some(initial), Some(imported)) = (initial_spatial_memory, imported_spatial_memory) {
        assert!(imported.owned_device_bytes > initial.owned_device_bytes);
        assert!(imported.owned_device_bytes <= imported.owned_device_limit);
    }

    // Both imports must own an immutable snapshot. Poison every caller-side
    // geometry and key buffer after successful import and after releasing the
    // original provider handles; later execution must still return the result
    // derived from the pre-mutation bytes.
    point_coordinates.fill(f64::NAN);
    region_coordinates.fill(f64::NAN);
    source_point_states.fill(u8::MAX);
    source_key_values.fill(i64::MIN);
    source_key_validity.fill(0);
    point_dimensions.fill(u8::MAX);
    region_states.fill(u8::MAX);
    region_dimensions.fill(u8::MAX);
    families.fill(u8::MAX);
    row_parts.fill(u64::MAX);
    part_rings.fill(u64::MAX);
    ring_coordinates.fill(u64::MAX);

    let inputs = [
        CugeoGeometryCudfExecutionInput {
            input_id: point_table_desc.input_id,
            read_id: read_of(owned, b"points"),
            table: point_table,
            table_version: point_table_desc.table_version,
            table_owner: point_table_desc.table_owner,
            ..CugeoGeometryCudfExecutionInput::new()
        },
        CugeoGeometryCudfExecutionInput {
            input_id: zone_table_desc.input_id,
            read_id: read_of(owned, b"zones"),
            table: region_table,
            table_version: zone_table_desc.table_version,
            table_owner: zone_table_desc.table_owner,
            ..CugeoGeometryCudfExecutionInput::new()
        },
    ];
    let envelope_bytes = [0, 512 * MIB, relational_envelope_bytes, MIB];
    let envelopes = std::array::from_fn::<_, 4, _>(|index| CugeoGeometryCudfMemoryEnvelope {
        domain: CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + index as u32,
        bytes: envelope_bytes[index],
        ..CugeoGeometryCudfMemoryEnvelope::new()
    });
    let result_domain = CugeoGeometryCudfIdentity::new(625, 626);
    let execute = CugeoGeometryCudfExecuteDesc {
        input_count: 2,
        inputs: inputs.as_ptr(),
        envelope_count: 4,
        envelopes: envelopes.as_ptr(),
        parameter_count: 0,
        parameters: ptr::null(),
        expected_program_identity: program_info.program_identity,
        result_version: CugeoGeometryCudfIdentity::new(627, 628),
        result_owner: CugeoGeometryCudfIdentity::new(629, 630),
        result_row_domain_version: result_domain,
        result_row_domain_owner: CugeoGeometryCudfIdentity::new(631, 632),
        result_contract: CugeoGeometryCudfResultContractIdentity {

            algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
            result_contract: program_info.result_contract_digest,
            physical_program_seal: program_info.physical_program_seal,
        },
        ..CugeoGeometryCudfExecuteDesc::new()
    };
    if let Some(domain) = exhaust_domain_once {
        assert!((1..=3).contains(&domain));
        let mut constrained_envelopes = envelopes;
        constrained_envelopes[domain].bytes = 0;
        let constrained_execute = CugeoGeometryCudfExecuteDesc {
            envelopes: constrained_envelopes.as_ptr(),
            ..execute
        };
        let mut rejected = ptr::null_mut();
        diag = diagnostic();
        let constrained_status = native.execute(
            context,
            program,
            &constrained_execute,
            &mut rejected,
            &mut diag,
        );
        if domain == 3 {
            // Result publication transfers the already-retained relational
            // allocation without consuming export capacity. The zero ceiling
            // must reject the later export while preserving both the result
            // and every caller-owned destination byte.
            assert_eq!(constrained_status, CUGEO_GEOMETRY_CUDF_SUCCESS);
            assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_SUCCESS);
            assert!(!rejected.is_null());

            let boundary = owned.boundaries().last().unwrap();
            let fields =
                &owned.fields()[boundary.field_offset as usize..boundary.field_offset as usize + 2];
            let expected_rows = expected.len() as u64;
            let mut rejected_keys = vec![i64::MIN; expected.len()];
            let mut rejected_counts = vec![i64::MIN; expected.len()];
            let mut rejected_validity = vec![0xa5_u8; expected.len()];
            let mut rejected_columns = [
                CugeoGeometryCudfMutableHostColumnDesc {
                    field_id: fields[0].field_id,
                    logical_type: fields[0].logical_type,
                    decimal_precision: fields[0].decimal_precision,
                    decimal_scale: fields[0].decimal_scale,
                    time_unit: fields[0].time_unit,
                    timestamp_adjusted_to_utc: fields[0].timestamp_adjusted_to_utc,
                    type_digest: fields[0].type_digest,
                    nullable: fields[0].nullable,
                    layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                    field_name: fields[0].name,
                    row_count: expected_rows,
                    values: rejected_keys.as_mut_ptr().cast(),
                    values_bytes: (rejected_keys.len() * size_of::<i64>()) as u64,
                    text_offsets: ptr::null_mut(),
                    text_offsets_bytes: 0,
                    text_chars: ptr::null_mut(),
                    text_chars_bytes: 0,
                    validity: rejected_validity.as_mut_ptr(),
                    validity_bytes: rejected_validity.len() as u64,
                    ..CugeoGeometryCudfMutableHostColumnDesc::new()
                },
                CugeoGeometryCudfMutableHostColumnDesc {
                    field_id: fields[1].field_id,
                    logical_type: fields[1].logical_type,
                    decimal_precision: fields[1].decimal_precision,
                    decimal_scale: fields[1].decimal_scale,
                    time_unit: fields[1].time_unit,
                    timestamp_adjusted_to_utc: fields[1].timestamp_adjusted_to_utc,
                    type_digest: fields[1].type_digest,
                    nullable: fields[1].nullable,
                    layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
                    field_name: fields[1].name,
                    row_count: expected_rows,
                    values: rejected_counts.as_mut_ptr().cast(),
                    values_bytes: (rejected_counts.len() * size_of::<i64>()) as u64,
                    text_offsets: ptr::null_mut(),
                    text_offsets_bytes: 0,
                    text_chars: ptr::null_mut(),
                    text_chars_bytes: 0,
                    validity: ptr::null_mut(),
                    validity_bytes: 0,
                    ..CugeoGeometryCudfMutableHostColumnDesc::new()
                },
            ];
            let mut rejected_host = CugeoGeometryCudfMutableHostTableDesc {
                shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
                row_count: expected_rows,
                column_count: 2,
                columns: rejected_columns.as_mut_ptr(),
                ..CugeoGeometryCudfMutableHostTableDesc::new()
            };
            diag = diagnostic();
            assert_eq!(
                native.result_to_host(rejected, &mut rejected_host, &mut diag),
                CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
            );
            assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
            assert!(rejected_keys.iter().all(|value| *value == i64::MIN));
            assert!(rejected_counts.iter().all(|value| *value == i64::MIN));
            assert!(rejected_validity.iter().all(|value| *value == 0xa5));
            native.release_result(rejected);
        } else {
            // A zero spatial or relational envelope rejects the execution as
            // a resource failure (an envelope limit or a refused allocation)
            // and publishes nothing; the retry below then succeeds.
            assert!(
                matches!(
                    constrained_status,
                    CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED | CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
                ),
                "zero envelope {domain} status {constrained_status}"
            );
            assert_eq!(diag.status, constrained_status);
            assert!(rejected.is_null());
        }
        assert_eq!(owner_calls.load(Ordering::Acquire), 0);
    }
    let mut result: *mut CugeoGeometryCudfResult = ptr::null_mut();
    if let Some(failure_stage) = result_failure_stage {
        let before_failure = native.context_memory_telemetry(context);
        assert_eq!(before_failure.live_queries, 0);
        assert_eq!(before_failure.live_input_reservations, 2);
        assert_eq!(before_failure.live_result_reservations, 0);
        assert_eq!(before_failure.published_result_reservations, 0);
        assert_eq!(before_failure.retired_result_reservations, 0);
        assert_eq!(
            before_failure.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_RESULT_SPATIAL],
            CugeoGeometryCudfTestMemoryCounter::default()
        );
        assert_eq!(
            before_failure.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_RESULT_RELATIONAL],
            CugeoGeometryCudfTestMemoryCounter::default()
        );
        assert_eq!(owner_calls.load(Ordering::Acquire), 0);

        diag = diagnostic();
        assert_eq!(
            native.execute_fail_result_state_once(
                context,
                program,
                &execute,
                failure_stage,
                &mut diag,
            ),
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
            "grouped result publication failure stage {failure_stage}"
        );
        assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
        // The seam reports this message only after it observed the injected
        // stage fire with the exact expected call sequence.
        assert_eq!(
            diagnostic_text(&diag),
            "injected result-state publication failure",
            "grouped result publication failure stage {failure_stage} did not fire in order"
        );
        // The seam itself rejects a construction output or retires its local
        // destruction-time output before returning; no public result handle is
        // available to this caller on any of the seven failure stages.
        assert!(result.is_null());
        assert_eq!(owner_calls.load(Ordering::Acquire), 0);

        let rolls_back = failure_stage <= CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_RECORD;
        let failed_memory = native.context_memory_telemetry(context);
        assert_eq!(failed_memory.live_queries, 0);
        assert_eq!(
            failed_memory.admitted_queries,
            before_failure.admitted_queries + 1
        );
        assert_eq!(
            failed_memory.live_input_reservations,
            before_failure.live_input_reservations
        );
        assert_eq!(
            failed_memory.unique_external_input_allocations,
            before_failure.unique_external_input_allocations
        );
        assert_eq!(failed_memory.live_result_reservations, u64::from(!rolls_back));
        assert_eq!(
            failed_memory.published_result_reservations,
            before_failure.published_result_reservations + 1
        );
        assert_eq!(
            failed_memory.retired_result_reservations,
            before_failure.retired_result_reservations + u64::from(rolls_back)
        );
        assert_eq!(
            failed_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED],
            before_failure.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED]
        );
        assert_eq!(
            failed_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL],
            before_failure.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL]
        );
        assert_eq!(
            failed_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_RESULT_SPATIAL],
            CugeoGeometryCudfTestMemoryCounter::default()
        );
        assert_eq!(
            failed_memory.live_export_reservations,
            before_failure.live_export_reservations
        );
        assert_eq!(
            failed_memory.admitted_export_reservations,
            before_failure.admitted_export_reservations
        );
        assert_eq!(
            failed_memory.rejected_export_reservations,
            before_failure.rejected_export_reservations
        );
        assert_eq!(
            failed_memory.live_export_resource_adaptors,
            before_failure.live_export_resource_adaptors
        );
        assert_eq!(
            failed_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
            before_failure.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE]
        );

        let failed_relational =
            failed_memory.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_RESULT_RELATIONAL];
        if rolls_back {
            // Event creation/recording are proven rollback boundaries: no
            // result reservation or owned grouped table remains live, and the
            // source-owner binding remains held only by the two input tables.
            assert_eq!(failed_memory.admitted_device_bytes, before_failure.admitted_device_bytes);
            assert_eq!(failed_memory.available_device_bytes, before_failure.available_device_bytes);
            assert_eq!(failed_relational.live, 0);
            assert!(failed_relational.total > 0);
        } else {
            // The uncertain stages deliberately retain exactly one promoted
            // result reservation and its one owned relational-table/source
            // binding for process lifetime. This is quarantine, not a claim of
            // leak freedom.
            assert_eq!(failed_relational.live, failed_relational.peak);
            assert_eq!(failed_relational.live, failed_relational.total);
            assert!(failed_relational.live > 0);
            assert_eq!(
                failed_memory.admitted_device_bytes,
                before_failure.admitted_device_bytes + failed_relational.live
            );
            assert_eq!(
                failed_memory.available_device_bytes + failed_relational.live,
                before_failure.available_device_bytes
            );
        }

        // Stages 1-2 retry immediately and publish the sole caller-visible
        // result, which the common consumer path below validates completely.
        // Stages 3-7 are poisoned and must clear this hostile sentinel without
        // admitting or publishing any partial result.
        result = ptr::dangling_mut();
        diag = diagnostic();
        let retry_status = native.execute(context, program, &execute, &mut result, &mut diag);
        if rolls_back {
            assert_eq!(retry_status, CUGEO_GEOMETRY_CUDF_SUCCESS);
            assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_SUCCESS);
            assert!(!result.is_null());
            let retried_memory = native.context_memory_telemetry(context);
            assert_eq!(retried_memory.live_result_reservations, 1);
            assert_eq!(
                retried_memory.published_result_reservations,
                before_failure.published_result_reservations + 2
            );
            assert_eq!(
                retried_memory.retired_result_reservations,
                before_failure.retired_result_reservations + 1
            );
            assert_eq!(
                retried_memory.admitted_queries,
                before_failure.admitted_queries + 2
            );
            assert_eq!(owner_calls.load(Ordering::Acquire), 0);
        } else {
            assert_eq!(retry_status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
            assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
            assert!(result.is_null());
            assert_eq!(native.context_memory_telemetry(context), failed_memory);
            assert_eq!(owner_calls.load(Ordering::Acquire), 0);

            native.release_table(point_table);
            native.release_table(region_table);
            native.release_program(program);
            native.release_context(context);
            assert_eq!(owner_calls.load(Ordering::Acquire), 0);
            // The exact owner state belongs to the intentional process-lifetime
            // quarantine. Keep its callback state valid; leak freedom is not
            // claimed for this deliberately retained uncertain closure.
            let _ = Box::leak(owner_calls);
            return;
        }
    }
    if case == TERMINAL_FAILURE_CASE {
        let mut calls = 0;
        diag = diagnostic();
        assert_eq!(
            native.execute_fail_stage_spatial_call(
                context, program, &execute, u64::MAX, &mut calls, &mut diag,
            ),
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "counting execution: {}",
            diagnostic_text(&diag)
        );
        assert!(calls >= 2, "the stage program made {calls} spatial calls");
        let before_failure = native.context_memory_telemetry(context);
        for fail_call in [calls / 2, calls] {
            let mut reached = 0;
            diag = diagnostic();
            assert_eq!(
                native.execute_fail_stage_spatial_call(
                    context, program, &execute, fail_call, &mut reached, &mut diag,
                ),
                CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                "spatial call {fail_call}: {}",
                diagnostic_text(&diag)
            );
            assert_eq!(reached, fail_call);
            assert!(diagnostic_text(&diag).contains("injected spatial provider capacity failure"));
            let failed_memory = native.context_memory_telemetry(context);
            assert_eq!(failed_memory.live_queries, 0);
            assert_eq!(
                failed_memory.live_result_reservations,
                before_failure.live_result_reservations
            );
            assert_eq!(owner_calls.load(Ordering::Acquire), 0);
        }
    }
    if result.is_null() {
        diag = diagnostic();
        let execute_status = native.execute(context, program, &execute, &mut result, &mut diag);
        assert_eq!(
            execute_status,
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "grouped execution diagnostic status {}: {}",
            diag.status,
            diagnostic_text(&diag)
        );
        assert!(!result.is_null());
    }
    let result_memory = report_memory.then(|| native.result_memory_telemetry(result));
    let published_memory = report_memory.then(|| native.context_memory_telemetry(context));
    let completed_spatial_memory = report_memory.then(|| native.spatial_memory_telemetry(spatial));
    if let (Some(result_snapshot), Some(context_snapshot), Some(spatial_snapshot)) =
        (result_memory, published_memory, completed_spatial_memory)
    {
        let input_reserved_bytes = imported_memory
            .map(|snapshot| {
                snapshot.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED].live
                    + snapshot.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL].live
            })
            .unwrap();
        let context_device_cap_bytes =
            context_snapshot.admitted_device_bytes + context_snapshot.available_device_bytes;
        let declared_simultaneous_query_reservation_bytes = input_reserved_bytes
            + result_snapshot.external_envelope_bytes
            + result_snapshot.spatial_envelope_bytes
            + result_snapshot.relational_envelope_bytes;
        assert_eq!(result_snapshot.external_envelope_bytes, 0);
        assert_eq!(result_snapshot.spatial_envelope_bytes, 512 * MIB);
        assert_eq!(
            result_snapshot.relational_envelope_bytes,
            relational_envelope_bytes
        );
        assert_eq!(result_snapshot.export_device_ceiling_bytes, MIB);
        assert!(declared_simultaneous_query_reservation_bytes <= context_device_cap_bytes);
        assert!(result_snapshot.peak_spatial_device_bytes > 0);
        assert!(result_snapshot.peak_spatial_device_bytes <= 512 * MIB);
        assert!(spatial_snapshot.owned_device_bytes <= spatial_snapshot.owned_device_limit);
        assert!(spatial_snapshot.owned_device_peak_bytes <= spatial_snapshot.owned_device_limit);
        assert!(result_snapshot.relational_upstream_peak_bytes > 0);
        assert!(result_snapshot.relational_upstream_peak_bytes <= relational_envelope_bytes);
        assert_eq!(
            result_snapshot.relational_upstream_live_bytes,
            result_snapshot.retained_relational_device_bytes
        );
        assert_eq!(context_snapshot.live_queries, 0);
        assert_eq!(context_snapshot.live_result_reservations, 1);
        assert_eq!(
            context_snapshot.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_RESULT_RELATIONAL].live,
            result_snapshot.retained_relational_device_bytes
        );
    }

    if retain_result_alias {
        native.retain_result(result);
        native.release_result(result);
        assert_eq!(owner_calls.load(Ordering::Acquire), 0);
    }

    assert!(
        arrow_ownership_order == GroupedArrowOwnershipOrder::None
            || (!retain_result_alias
                && !cuda_lease_outlives_result
                && result_failure_stage.is_none()
                && exhaust_domain_once.is_none()),
        "the focused grouped Arrow ownership orders must run without another lifecycle mode"
    );

    // The published result retains the exact program and native context and
    // stays readable after the caller drops its source tables, which happens
    // before the owned grouped table is inspected or exported. Whether the
    // input owner has run while the result is live is unspecified (api.h);
    // it runs once, by the time the result is released.
    native.release_table(point_table);
    native.release_table(region_table);
    assert!(owner_calls.load(Ordering::Acquire) <= 1);
    native.release_program(program);
    if !cuda_lease_outlives_result
        && arrow_ownership_order == GroupedArrowOwnershipOrder::None
        && !report_memory
    {
        native.release_context(context);
    }

    let mut info = CugeoGeometryCudfResultInfo {
        shape: 0,
        residency: 0,
        row_count: 0,
        column_count: 0,
        contract: execute.result_contract,
        result_version: CugeoGeometryCudfIdentity::ZERO,
        result_owner: CugeoGeometryCudfIdentity::ZERO,
        row_domain_version: CugeoGeometryCudfIdentity::ZERO,
        row_domain_owner: CugeoGeometryCudfIdentity::ZERO,
        retained_device_bytes: 0,
        retained_host_bytes: 0,
        ..CugeoGeometryCudfResultInfo::new()
    };
    assert_eq!(
        native.result_info(result, &mut info, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let expected_rows = expected.len() as u64;
    assert_eq!((info.row_count, info.column_count), (expected_rows, 2));
    assert_eq!(info.shape, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
    assert_eq!(info.residency, CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA);
    assert_eq!(info.retained_host_bytes, 0);
    assert_eq!(info.retained_device_bytes == 0, expected.is_empty());
    assert_eq!(info.row_domain_version, result_domain);

    let boundary = owned.boundaries().last().unwrap();
    let fields =
        &owned.fields()[boundary.field_offset as usize..boundary.field_offset as usize + 2];
    if arrow_ownership_order != GroupedArrowOwnershipOrder::None {
        run_grouped_arrow_ownership_order(
            &native,
            &context_info,
            context,
            result,
            fields,
            expected,
            owner_calls.as_ref(),
            arrow_ownership_order,
        );
        eprintln!(
            "EXECUTED Phase 4 grouped Arrow ownership case '{case}' ({arrow_ownership_order:?}) => {expected:?}"
        );
        return;
    }

    let cuda_driver = CudaDriver::load();
    let consumer_stream = cuda_driver.create_stream(context_info.cuda_context);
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
    let mut lease = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.borrow_result_cuda(result, &consumer, &mut device_view, &mut lease, &mut diag,),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert!(!lease.is_null());
    assert_eq!(device_view.shape, CUGEO_GEOMETRY_CUDF_SHAPE_RELATION);
    assert_eq!(device_view.row_count, expected_rows);
    assert_eq!(device_view.column_count, 2);
    assert_eq!(
        device_view.contract.result_contract,
        execute.result_contract.result_contract
    );
    assert_eq!(
        device_view.contract.physical_program_seal,
        execute.result_contract.physical_program_seal
    );
    // SAFETY: the CUDA lease keeps the published column descriptors live until
    // its successful release below.
    let device_columns = unsafe { std::slice::from_raw_parts(device_view.columns, 2) };
    for column in device_columns {
        assert_eq!(column.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_INT64);
        assert_eq!(column.row_count, expected_rows);
        assert_eq!(column.values_bytes, expected_rows * size_of::<i64>() as u64);
        assert_eq!(column.values.is_null(), expected.is_empty());
    }
    assert_eq!(device_columns[0].nullable, 1);
    assert_eq!(device_columns[1].nullable, 0);
    if !cuda_lease_outlives_result {
        assert_eq!(native.release_result_lease(lease, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);
        cuda_driver.destroy_stream(context_info.cuda_context, consumer_stream);
    }

    let mut keys = vec![i64::MIN; expected.len()];
    let mut counts = vec![i64::MIN; expected.len()];
    let mut validity = vec![0xff_u8; expected.len()];
    let keys_pointer = if keys.is_empty() {
        ptr::null_mut()
    } else {
        keys.as_mut_ptr().cast()
    };
    let counts_pointer = if counts.is_empty() {
        ptr::null_mut()
    } else {
        counts.as_mut_ptr().cast()
    };
    let validity_pointer = if validity.is_empty() {
        ptr::null_mut()
    } else {
        validity.as_mut_ptr()
    };
    let mut output_columns = [
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: fields[0].field_id,
            logical_type: fields[0].logical_type,
            decimal_precision: fields[0].decimal_precision,
            decimal_scale: fields[0].decimal_scale,
            time_unit: fields[0].time_unit,
            timestamp_adjusted_to_utc: fields[0].timestamp_adjusted_to_utc,
            type_digest: fields[0].type_digest,
            nullable: fields[0].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: fields[0].name,
            row_count: expected_rows,
            values: keys_pointer,
            values_bytes: (keys.len() * size_of::<i64>()) as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: validity_pointer,
            validity_bytes: validity.len() as u64,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: fields[1].field_id,
            logical_type: fields[1].logical_type,
            decimal_precision: fields[1].decimal_precision,
            decimal_scale: fields[1].decimal_scale,
            time_unit: fields[1].time_unit,
            timestamp_adjusted_to_utc: fields[1].timestamp_adjusted_to_utc,
            type_digest: fields[1].type_digest,
            nullable: fields[1].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: fields[1].name,
            row_count: expected_rows,
            values: counts_pointer,
            values_bytes: (counts.len() * size_of::<i64>()) as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: ptr::null_mut(),
            validity_bytes: 0,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
    ];
    let mut host = CugeoGeometryCudfMutableHostTableDesc {
        shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        row_count: expected_rows,
        column_count: 2,
        columns: output_columns.as_mut_ptr(),
        ..CugeoGeometryCudfMutableHostTableDesc::new()
    };
    let caller_host_destination_capacity_bytes = output_columns
        .iter()
        .map(|column| column.values_bytes + column.validity_bytes)
        .sum::<u64>();
    assert_eq!(
        native.result_to_host(result, &mut host, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let exported_memory = report_memory.then(|| native.context_memory_telemetry(context));
    if let Some(snapshot) = exported_memory {
        assert_eq!(snapshot.live_export_reservations, 0);
        assert_eq!(snapshot.live_export_resource_adaptors, 0);
        assert!(snapshot.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE].peak > 0);
        assert_eq!(snapshot.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE].live, 0);
    }
    // Without an application resource the router stays current and every
    // call routes; one installed before or after the context takes libcudf's
    // temporaries instead.
    assert_eq!(
        native.device_memory(context).libcudf_temporaries_routed,
        u32::from(current_resource_observer.is_none())
    );
    let ambient_memory = current_resource_observer
        .map(|observer| native.release_current_resource_observer(observer));
    if let Some(snapshot) = ambient_memory {
        assert_current_resource_sentinel_retired(snapshot);
        assert!(
            snapshot.total_allocations > 1,
            "libcudf temporaries did not reach the application resource"
        );
    }
    if let Some((cuda, foreign, stream, _)) = prior {
        cuda.destroy_stream(foreign, stream);
        cuda.destroy_context(foreign);
    }
    let bag = (0..expected.len())
        .map(|row| ((validity[row] != 0).then_some(keys[row]), counts[row]))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(bag, expected.iter().copied().collect());
    let mut retired_memory = None;
    let mut retired_spatial_memory = None;

    if cuda_lease_outlives_result {
        let mut leased_keys = vec![i64::MIN; expected.len()];
        let mut leased_counts = vec![i64::MIN; expected.len()];
        let mut leased_validity = vec![0xff_u8; expected.len().div_ceil(8)];

        // The lease becomes the only owner of the published grouped table.
        // Device pointers remain usable after the final public result handle
        // retires, and lease release synchronizes these copies before dropping
        // that ownership chain.
        native.release_result(result);
        let lease_owned_memory = native.context_memory_telemetry(context);
        assert_eq!(lease_owned_memory.live_result_reservations, 1);
        assert_eq!(lease_owned_memory.published_result_reservations, 1);
        assert_eq!(lease_owned_memory.retired_result_reservations, 0);
        for (destination, source, bytes) in [
            (
                leased_keys.as_mut_ptr().cast(),
                device_columns[0].values,
                leased_keys.len() * size_of::<i64>(),
            ),
            (
                leased_counts.as_mut_ptr().cast(),
                device_columns[1].values,
                leased_counts.len() * size_of::<i64>(),
            ),
            (
                leased_validity.as_mut_ptr().cast(),
                device_columns[0].validity.data,
                leased_validity.len(),
            ),
        ] {
            cuda_driver.copy_to_host_async(
                context_info.cuda_context,
                consumer_stream,
                destination,
                source,
                bytes,
            );
        }
        assert_eq!(native.release_result_lease(lease, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);
        let leased_bag = (0..expected.len())
            .map(|row| {
                let valid = leased_validity[row / 8] & (1 << (row % 8)) != 0;
                (valid.then_some(leased_keys[row]), leased_counts[row])
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(leased_bag, expected.iter().copied().collect());
        assert_eq!(owner_calls.load(Ordering::Acquire), 1);
        let retired_memory = native.context_memory_telemetry(context);
        assert_eq!(retired_memory.live_result_reservations, 0);
        assert_eq!(retired_memory.published_result_reservations, 1);
        assert_eq!(retired_memory.retired_result_reservations, 1);
        cuda_driver.destroy_stream(context_info.cuda_context, consumer_stream);
        native.release_context(context);
    } else {
        native.release_result(result);
        assert_eq!(owner_calls.load(Ordering::Acquire), 1);
        if report_memory {
            let retired = native.context_memory_telemetry(context);
            assert_eq!(retired.live_input_reservations, 0);
            assert_eq!(retired.live_result_reservations, 0);
            assert_eq!(retired.live_export_reservations, 0);
            assert_eq!(retired.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED].live, 0);
            assert_eq!(retired.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL].live, 0);
            assert_eq!(retired.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_RESULT_SPATIAL].live, 0);
            assert_eq!(retired.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_RESULT_RELATIONAL].live, 0);
            let retired_spatial = native.spatial_memory_telemetry(spatial);
            assert_eq!(
                retired_spatial.owned_device_bytes,
                initial_spatial_memory.unwrap().owned_device_bytes
            );
            retired_memory = Some(retired);
            retired_spatial_memory = Some(retired_spatial);
            native.release_context(context);
        }
    }
    if let (
        Some(imported),
        Some(spatial_initial),
        Some(spatial_imported),
        Some(spatial_completed),
        Some(result),
        Some(published),
        Some(exported),
        Some(ambient),
        Some(retired),
        Some(spatial_retired),
    ) = (
        imported_memory,
        initial_spatial_memory,
        imported_spatial_memory,
        completed_spatial_memory,
        result_memory,
        published_memory,
        exported_memory,
        ambient_memory,
        retired_memory,
        retired_spatial_memory,
    ) {
        let input_reserved_bytes = imported.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED].live
            + imported.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL].live;
        let context_device_cap_bytes =
            published.admitted_device_bytes + published.available_device_bytes;
        let declared_simultaneous_query_reservation_bytes = input_reserved_bytes
            + result.external_envelope_bytes
            + result.spatial_envelope_bytes
            + result.relational_envelope_bytes;
        if report_memory {
            eprintln!(
            "GROUPED_MEMORY_ENVELOPE_JSON={}",
            serde_json::json!({
                "schema": "spatial-cudf.phase4-grouped-memory-envelope.v1",
                "input_import": {
                    "owned_live_reserved_bytes": imported.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED].live,
                    "external_live_reserved_bytes": imported.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL].live,
                    "total_live_reserved_bytes": input_reserved_bytes,
                    "live_reservations": imported.live_input_reservations,
                },
                "composite_coordinator": {
                    "context_device_cap_bytes": context_device_cap_bytes,
                    "declared_simultaneous_query_reservation_bytes": declared_simultaneous_query_reservation_bytes,
                    "within_context_device_cap": declared_simultaneous_query_reservation_bytes <= context_device_cap_bytes,
                    "published_live_admitted_bytes": published.admitted_device_bytes,
                    "published_available_bytes": published.available_device_bytes,
                },
                "execution": {
                    "external_reserved_envelope_bytes": result.external_envelope_bytes,
                    "spatial_reserved_envelope_bytes": result.spatial_envelope_bytes,
                    "spatial_attributed_peak_bytes": result.peak_spatial_device_bytes,
                    "spatial_retained_result_bytes": result.retained_spatial_device_bytes,
                    "relational_reserved_envelope_bytes": result.relational_envelope_bytes,
                    "relational_upstream_peak_bytes": result.relational_upstream_peak_bytes,
                    "relational_upstream_total_bytes": result.relational_upstream_total_bytes,
                    "relational_retained_result_bytes": result.retained_relational_device_bytes,
                    "relational_limiter_charged_live_at_publication_bytes": result.relational_charged_live_bytes,
                    "relational_peak_allocations": result.relational_upstream_peak_allocations,
                    "relational_total_allocations": result.relational_upstream_total_allocations,
                },
                "cugeo_geometry_cuda_context": {
                    "initial_owned_live_bytes": spatial_initial.owned_device_bytes,
                    "import_owned_live_bytes": spatial_imported.owned_device_bytes,
                    "post_execute_owned_live_bytes": spatial_completed.owned_device_bytes,
                    "process_lifetime_owned_peak_bytes": spatial_completed.owned_device_peak_bytes,
                    "owned_device_limit_bytes": spatial_completed.owned_device_limit,
                    "global_residency_bytes": spatial_completed.global_residency_bytes,
                },
                "publication": {
                    "live_result_reservations": published.live_result_reservations,
                    "admitted_device_bytes": published.admitted_device_bytes,
                },
                "retirement": {
                    "live_input_reservations": retired.live_input_reservations,
                    "live_result_reservations": retired.live_result_reservations,
                    "live_export_reservations": retired.live_export_reservations,
                    "cugeo_geometry_cuda_owned_live_bytes": spatial_retired.owned_device_bytes,
                    "cugeo_geometry_cuda_initial_owned_live_bytes": spatial_initial.owned_device_bytes,
                },
                "host_export": {
                    "per_export_future_admission_ceiling_bytes": result.export_device_ceiling_bytes,
                    "caller_host_destination_capacity_bytes": caller_host_destination_capacity_bytes,
                    "device_peak_reserved_bytes": exported.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE].peak,
                    "device_total_reserved_bytes": exported.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE].total,
                    "live_device_reserved_bytes": exported.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE].live,
                    "live_reservations": exported.live_export_reservations,
                },
                "ambient_current_rmm": {
                    "sentinel_bytes": ambient.sentinel_bytes,
                    "peak_bytes": ambient.peak_bytes,
                    "total_allocations": ambient.total_allocations,
                },
                "process_host_residency": {
                    "declared_pinned_host_envelope_bytes": imported.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_PROCESS_PINNED_HOST].live,
                    "physical_pool_residency_observable": false,
                },
                "limitations": [
                    "export ceiling is a future per-export admission and is excluded from simultaneous query reservation",
                    "CugeoGeometryCuda geometry/import residency is context-owned and is not duplicated in cugeo-geometry-cudf input reservation categories",
                    "CugeoGeometryCuda context owned peak is process-lifetime cumulative; grouped query peak is the separately attributed execution value",
                    "context-owned upstream is cuda_memory_resource, not an RMM pool",
                    "CUDA process/device residency is not attributed by these counters",
                    "caller host destination capacity is not a device reservation",
                ],
            })
            );
        }
    }
    eprintln!(
        "EXECUTED Phase 4 topology SQL case '{case}' (variant={variant:?}) => {bag:?}"
    );
}
