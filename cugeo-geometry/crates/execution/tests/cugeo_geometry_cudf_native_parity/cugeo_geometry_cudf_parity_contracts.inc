// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[test]
fn grouped_spatial_count_variants_align_with_phase4_topology_matrix() {
    let corpus = phase4_exploration_common::phase4_exploration_corpus();
    let matrix = phase4_exploration_common::phase4_topology_matrix();
    assert_eq!(
        grouped_spatial_count_topologies().len(),
        matrix.topologies.len()
    );
    assert_eq!(corpus.cases.len(), matrix.case_expectations.len());
    for (corpus_case, expectation) in corpus.cases.iter().zip(&matrix.case_expectations) {
        assert_eq!(corpus_case.name, expectation.name);
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_public_authority_boundaries_precede_cuda() {
    let native = NativeApi::load();
    let mut order_diag = diagnostic();
    assert_eq!(native.order_cudf_producer(ptr::null_mut(), 0, &mut order_diag), CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert_handle_failure(&order_diag, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    order_diag.struct_size += 1;
    assert_eq!(native.order_cudf_producer(ptr::null_mut(), 0, &mut order_diag), CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    let sdk = sdk_identity(&native);
    let (provider, profile) = (sdk.provider.as_slice(), sdk.profile.as_slice());
    assert!(!provider.is_empty() && !profile.is_empty());
    let qualification = sdk.qualification;

    let mut build = CugeoGeometryCudfBuildIdentityInfo {
        component_count: u32::MAX,
        reserved0: u32::MAX,
        components: ptr::NonNull::dangling().as_ptr(),
        complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0xa5; 32] },
        reserved: [u64::MAX; 4],
        ..CugeoGeometryCudfBuildIdentityInfo::new()
    };
    let mut diag = diagnostic();
    assert_eq!(
        native.get_build_identity(&mut build, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert_eq!(build.component_count, CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS);
    assert!(!build.components.is_null());
    assert_eq!(build.reserved0, 0);
    assert_eq!(build.reserved, [0; 4]);
    assert_ne!(build.complete_backend_digest.bytes, [0; 32]);
    assert_handle_failure(&diag, CUGEO_GEOMETRY_CUDF_SUCCESS);
    // The loaded-SDK records name the cugeo-geometry-cuda component they came from.
    // SAFETY: the library owns `component_count` static records.
    let components =
        unsafe { std::slice::from_raw_parts(build.components, build.component_count as usize) };
    let record_bytes = |bytes: CugeoGeometryCudfBytes| {
        // SAFETY: build component spans reference static library storage.
        unsafe { std::slice::from_raw_parts(bytes.data, bytes.size as usize) }
    };
    let sdk_provider = &components[(CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER - 1) as usize];
    let sdk_profile = &components[(CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE - 1) as usize];
    let spatial = &components[(CUGEO_GEOMETRY_CUDF_BUILD_CUDA_SDK - 1) as usize];
    assert_eq!(sdk_provider.component_kind, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER);
    assert_eq!(record_bytes(sdk_provider.name), b"cuda-provider");
    assert_eq!(record_bytes(sdk_provider.version), provider);
    assert_eq!(sdk_provider.identity.bytes, spatial.identity.bytes);
    assert_eq!(sdk_provider.identity.bytes, sdk.component.bytes);
    assert_eq!(sdk_profile.component_kind, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE);
    assert_eq!(record_bytes(sdk_profile.name), b"cuda-profile");
    assert_eq!(record_bytes(sdk_profile.version), profile);
    assert_eq!(sdk_profile.identity.bytes, qualification.bytes);

    let base = CugeoGeometryCudfContextDesc {
        device_ordinal: 0,
        pinned_host_policy: CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE,
        process_id: u64::from(std::process::id()),
        maximum_rows: 1,
        input_device_bytes: 0,
        spatial_device_bytes: 0,
        relational_device_bytes: 0,
        export_device_bytes: 0,
        composite_device_bytes: 1,
        pinned_host_bytes: 0,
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

    let mut wrong_qualification = base;
    wrong_qualification.spatial_qualification_digest.bytes[0] ^= 0xff;
    let mut context = ptr::NonNull::<CugeoGeometryCudfContext>::dangling().as_ptr();
    diag = diagnostic();
    let status = native.create_context(&wrong_qualification, &mut context, &mut diag);
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
    assert!(context.is_null());
    assert_handle_failure(&diag, status);

    let mut wrong_backend = base;
    wrong_backend.complete_backend_digest.bytes[0] ^= 0xff;
    context = ptr::NonNull::<CugeoGeometryCudfContext>::dangling().as_ptr();
    diag = diagnostic();
    let status = native.create_context(&wrong_backend, &mut context, &mut diag);
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH);
    assert!(context.is_null());
    assert_handle_failure(&diag, status);

    let unit = unit_fixture();
    let desc = unit.descriptor();
    let symbol = b"cugeo_geometry_cudf_program_compile_records\0".as_slice();
    let mut program = ptr::NonNull::<CugeoGeometryCudfProgram>::dangling().as_ptr();
    diag = diagnostic();
    let status = native.compile_public(symbol, ptr::null_mut(), &desc, &mut program, &mut diag);
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert!(program.is_null());
    assert_handle_failure(&diag, status);

    program = ptr::NonNull::<CugeoGeometryCudfProgram>::dangling().as_ptr();
    diag = diagnostic();
    diag.struct_size += 1;
    let before = diag;
    let status = native.compile_public(symbol, ptr::null_mut(), &desc, &mut program, &mut diag);
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert!(program.is_null());
    assert_diagnostic_unchanged(&before, &diag);

    // Exercise the real public ordinary-table symbols with a descriptor from
    // the Rust owned adapter. A null context must win before CUDA setup while
    // the public wrapper still clears the caller's output atomically.
    let owned_table = owned_table_test_desc();
    let owned_descriptor = owned_table.descriptor();
    let mut table = ptr::NonNull::<CugeoGeometryCudfTable>::dangling().as_ptr();
    diag = diagnostic();
    let status = native.import_table(ptr::null_mut(), &owned_descriptor, &mut table, &mut diag);
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert!(table.is_null());
    assert_handle_failure(&diag, status);

    table = ptr::NonNull::<CugeoGeometryCudfTable>::dangling().as_ptr();
    diag = diagnostic();
    diag.struct_size += 1;
    let before = diag;
    let status = native.import_table(ptr::null_mut(), &owned_descriptor, &mut table, &mut diag);
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert!(table.is_null());
    assert_diagnostic_unchanged(&before, &diag);

    table = ptr::NonNull::<CugeoGeometryCudfTable>::dangling().as_ptr();
    diag = diagnostic();
    let status = native.import_provider_spatial_table(
        ptr::null_mut(),
        ptr::NonNull::<CugeoGeometryCudfProviderSpatialTableDesc>::dangling().as_ptr(),
        &mut table,
        &mut diag,
    );
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert!(table.is_null());
    assert_handle_failure(&diag, status);

    native.retain_table(ptr::null_mut());
    native.release_table(ptr::null_mut());
}

#[cfg(feature = "cudf-request")]
fn spatialbench_planner(
    backend: CugeoGeometryCudfDigest256,
) -> impl Fn(&str) -> cugeo_geometry_execution::file_query::PlannedFileQuery<()> {
    use cugeo_geometry_execution::{
        data::InputId,
        file_query::{plan_file_query, FileQueryConfig},
        grouped_request::GroupedSourceCatalog,
    };
    struct AnySource;
    impl GroupedSourceCatalog for AnySource {
        type Source = ();
        fn resolve(&self, _input: &InputId) -> Option<()> {
            Some(())
        }
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let schema_text =
        std::fs::read_to_string(root.join("tools/spatialbench_generalization/schema.json"))
            .expect("SpatialBench schema");
    let catalog_for = |text: &str| {
        let relations: Vec<cugeo_geometry_sql::SqlRelationSchema> =
            serde_json::from_str(text).expect("SpatialBench schema JSON");
        let mut catalog = SqlCatalog::default();
        catalog.register_relations(relations).unwrap();
        catalog
    };
    let catalog = catalog_for(&schema_text);
    move |sql: &str| {
        plan_file_query(
            sql,
            &FileQueryConfig::new(catalog.clone()),
            &AnySource,
            backend,
        )
        .unwrap_or_else(|error| panic!("plan SpatialBench SQL: {error}"))
    }
}

/// Every SpatialBench Q1-Q12 query plans a stage program.
#[cfg(feature = "cudf-request")]
#[test]
fn spatialbench_queries_plan_stage_programs() {
    let plan = spatialbench_planner(CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] });
    let query = |number: u32| {
        std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "tests/fixtures/spatialbench-q{number}/q{number}.sql"
        )))
        .expect("SpatialBench SQL fixture")
    };
    for number in 1..=12 {
        let planned = plan(&query(number));
        assert!(
            planned.selection().stage_plan().is_some(),
            "Q{number}: {}",
            planned.selection().summary()
        );
    }
}

/// Native compile admits a program when a budget class it might use is zero:
/// a query that needs no export memory runs exactly with a zero export budget.
/// Real export exhaustion is covered by the grouped export-exhaustion live
/// test.
#[cfg(feature = "cudf-request")]
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_zero_export_budget_does_not_gate_a_query_that_needs_none() {
    // A routed equality projection read through its CUDA result view: the
    // columns stay in the query's relational allocation, so nothing is
    // exported (a host export would stage through the export budget).
    let harness = EqualityLiveHarness::new(3);
    let (input, mut envelopes, mut execute) = harness.execute_desc(8 * 1024 * 1024, 2100);
    envelopes[3].bytes = 0;
    execute.inputs = &input;
    execute.envelopes = envelopes.as_ptr();
    let mut result = ptr::null_mut();
    let mut diag = diagnostic();
    assert_eq!(
        harness.native.execute(
            harness.context,
            harness.program,
            &execute,
            &mut result,
            &mut diag
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "zero export budget: {}",
        unsafe { CStr::from_ptr(diag.message.as_ptr()) }.to_string_lossy()
    );
    harness.assert_cuda(result);
    harness.native.release_result(result);
    harness.finish();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn catalog_cross_operation_contracts_reject_before_authority_projection() {
    let native = NativeApi::load();
    let parity = |case: &str,
                  owned: &CugeoGeometryCudfOwnedProgramDesc,
                  desc: &CugeoGeometryCudfProgramDesc,
                  operations: &[CugeoGeometryCudfProgramOperation],
                  names: &[&[u8]],
                  details: &[&[u8]],
                  semantics: &[CugeoGeometryCudfSemanticRecord],
                  semantic_text0: &[&[u8]],
                  expected_status: i32| {
        let rust_result = validate_program_metadata(
            desc,
            CugeoGeometryCudfProgramMetadata {
                stages: owned.stages(),
                stage_inputs: owned.stage_inputs(),
                boundaries: owned.boundaries(),
                fields: owned.fields(),
                field_names: &owned.field_name_bytes(),
                operations,
                references: owned.references(),
                semantic_names: names,
                semantic_details: details,
                semantics,
                semantic_text0,
                semantic_text1: &owned.semantic_text1_bytes(),
                demands: owned.demands(),
            },
        );
        let rust = rust_result.map_or_else(|error| error.code() as i32, |_| CUGEO_GEOMETRY_CUDF_SUCCESS);
        let mut info = program_info(0xa5);
        let mut diagnostic = diagnostic();
        let native_status = native.compile(
            desc,
            &desc.required_backend_digest,
            &mut info,
            &mut diagnostic,
        );
        assert_eq!(native_status, rust, "{case} Rust/native status parity");
        assert_eq!(rust, expected_status, "{case} must fail closed");
    };

    let date = catalog_date_trunc_fixture();
    let mut date_desc = date.descriptor();
    let mut date_operations = date.operations().to_vec();
    let mut date_names = date.operation_name_bytes();
    let date_call = date_names
        .iter()
        .position(|name| *name == b"core:date_trunc")
        .unwrap();
    let unit_occurrence =
        date.references()[date_operations[date_call].reference_offset as usize].id;
    let unit = date_operations
        .iter()
        .position(|operation| {
            operation.subject_id == unit_occurrence
                && operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL
        })
        .unwrap();
    date_names[unit] = b"fortnight";
    date_operations[unit].semantic_name = CugeoGeometryCudfBytes {
        data: date_names[unit].as_ptr(),
        size: date_names[unit].len() as u64,
    };
    date_desc.operations = date_operations.as_ptr();
    parity(
        "DateTrunc noncanonical unit relabel",
        &date,
        &date_desc,
        &date_operations,
        &date_names,
        &date.operation_detail_bytes(),
        date.semantics(),
        &date.semantic_text0_bytes(),
        CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
    );

    let mut date_operations = date.operations().to_vec();
    let mut date_details = date.operation_detail_bytes();
    date_details[unit] = b"forged-unit-detail";
    date_operations[unit].semantic_detail = CugeoGeometryCudfBytes {
        data: date_details[unit].as_ptr(),
        size: date_details[unit].len() as u64,
    };
    date_desc.operations = date_operations.as_ptr();
    parity(
        "DateTrunc literal detail relabel",
        &date,
        &date_desc,
        &date_operations,
        &date.operation_name_bytes(),
        &date_details,
        date.semantics(),
        &date.semantic_text0_bytes(),
        CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
    );

    // ST_AsBinary's byte order is a non-null Text literal: a parameter there
    // is refused by program validation on both sides, as a Buffer option is.
    let wkb = catalog_wkb_byte_order_fixture();
    let mut wkb_desc = wkb.descriptor();
    let mut wkb_operations = wkb.operations().to_vec();
    let mut wkb_names = wkb.operation_name_bytes();
    let mut wkb_semantics = wkb.semantics().to_vec();
    let as_binary = wkb_names
        .iter()
        .position(|name| *name == b"spatial:as_binary")
        .unwrap();
    let order_occurrence = wkb.references()
        [wkb_operations[as_binary].reference_offset as usize + 1]
        .id;
    let order = wkb_operations
        .iter()
        .position(|operation| {
            operation.subject_id == order_occurrence
                && operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL
        })
        .unwrap();
    wkb_names[order] = b"order";
    wkb_operations[order].operation_kind = CUGEO_GEOMETRY_CUDF_OP_PARAMETER;
    wkb_operations[order].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER;
    wkb_operations[order].value_valid = 0;
    wkb_operations[order].semantic_name = CugeoGeometryCudfBytes {
        data: wkb_names[order].as_ptr(),
        size: wkb_names[order].len() as u64,
    };
    wkb_semantics[wkb_operations[order].semantic_offset as usize].tag = CUGEO_GEOMETRY_CUDF_OP_PARAMETER;
    wkb_desc.operations = wkb_operations.as_ptr();
    wkb_desc.semantics = wkb_semantics.as_ptr();
    parity(
        "WKB parameter byte order",
        &wkb,
        &wkb_desc,
        &wkb_operations,
        &wkb_names,
        &wkb.operation_detail_bytes(),
        &wkb_semantics,
        &wkb.semantic_text0_bytes(),
        CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
    );

    let ordinate = catalog_x_fixture();
    let mut ordinate_desc = ordinate.descriptor();
    let mut ordinate_operations = ordinate.operations().to_vec();
    let mut ordinate_names = ordinate.operation_name_bytes();
    let mut ordinate_details = ordinate.operation_detail_bytes();
    let x = ordinate_names
        .iter()
        .position(|name| *name == b"spatial:x")
        .unwrap();
    let geometry_occurrence =
        ordinate.references()[ordinate_operations[x].reference_offset as usize].id;
    let geometry = ordinate_operations
        .iter()
        .position(|operation| {
            operation.subject_id == geometry_occurrence
                && operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL
        })
        .unwrap();
    let polygon_text = b"POLYGON((0 0, 1 0, 1 1, 0 0))";
    let polygon_detail = b"geometry_wkt_polygon_xy_srid_0";
    let polygon_type =
        cugeo_geometry_plan::geometry_wkt_literal_type(std::str::from_utf8(polygon_text).unwrap())
            .unwrap();
    let polygon_digest = value_type_digest(&polygon_type);
    let polygon_digest_text = digest_hex(polygon_digest).into_bytes();
    ordinate_names[geometry] = polygon_text;
    ordinate_details[geometry] = polygon_detail;
    ordinate_operations[geometry].semantic_name = CugeoGeometryCudfBytes {
        data: polygon_text.as_ptr(),
        size: polygon_text.len() as u64,
    };
    ordinate_operations[geometry].semantic_detail = CugeoGeometryCudfBytes {
        data: polygon_detail.as_ptr(),
        size: polygon_detail.len() as u64,
    };
    ordinate_operations[geometry].type_digest = polygon_digest;
    let mut ordinate_semantics = ordinate.semantics().to_vec();
    let mut ordinate_semantic_text0 = ordinate.semantic_text0_bytes();
    let geometry_output = ordinate_operations[geometry].semantic_offset as usize + 1;
    let x_input = ordinate_operations[x].semantic_offset as usize + 1;
    for record in [geometry_output, x_input] {
        ordinate_semantics[record].text0 = CugeoGeometryCudfBytes {
            data: polygon_digest_text.as_ptr(),
            size: polygon_digest_text.len() as u64,
        };
        ordinate_semantic_text0[record] = &polygon_digest_text;
    }
    ordinate_desc.operations = ordinate_operations.as_ptr();
    ordinate_desc.semantics = ordinate_semantics.as_ptr();
    parity(
        "X polygon digest/family mismatch",
        &ordinate,
        &ordinate_desc,
        &ordinate_operations,
        &ordinate_names,
        &ordinate_details,
        &ordinate_semantics,
        &ordinate_semantic_text0,
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
    );
    for record in [geometry_output, x_input] {
        ordinate_semantics[record].geometry_family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
    }
    parity(
        "X polygon producer relabel",
        &ordinate,
        &ordinate_desc,
        &ordinate_operations,
        &ordinate_names,
        &ordinate_details,
        &ordinate_semantics,
        &ordinate_semantic_text0,
        CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn rust_and_native_read_record_mutations_are_exactly_aligned() {
    let native = NativeApi::load();
    let owned = repeated_read_fixture();
    let base = owned.descriptor();
    let reads = owned
        .operations()
        .iter()
        .enumerate()
        .filter(|(_, operation)| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ)
        .map(|(index, operation)| (index, *operation))
        .collect::<Vec<_>>();
    assert_eq!(reads.len(), 2);
    let header_for = |operation: CugeoGeometryCudfProgramOperation| {
        let capability = owned.semantics()[operation.semantic_offset as usize];
        operation.semantic_offset as usize
            + 1
            + (capability.arguments[7] >> 32) as usize
            + capability.arguments[7] as u32 as usize
    };
    let first_header = header_for(reads[0].1);
    let second_header = header_for(reads[1].1);
    assert_eq!(owned.semantics()[first_header].arguments[1], 2);
    assert_eq!(owned.semantics()[second_header].arguments[1], 2);

    let mut info = program_info(0xa5);
    let mut diag = diagnostic();
    assert_eq!(
        native.compile(&base, &base.required_backend_digest, &mut info, &mut diag,),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "valid repeated Read fixture"
    );

    let check = |case: &str, semantics: &[CugeoGeometryCudfSemanticRecord], expected: i32| {
        let mut desc = base;
        desc.semantics = semantics.as_ptr();
        let rust = rust_status(
            &owned,
            &desc,
            owned.stages(),
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            owned.references(),
            semantics,
        );
        let mut info = program_info(0xa5);
        let mut diag = diagnostic();
        let native_status =
            native.compile(&desc, &desc.required_backend_digest, &mut info, &mut diag);
        // Both validators refuse every Read record mutation, identically.
        assert_eq!(rust, native_status, "{case}: Rust/native status");
        assert_eq!(native_status, expected, "{case}: native status");
        assert_failure_cleared(&info, &diag, native_status);
    };

    let mut semantics = owned.semantics().to_vec();
    semantics[first_header].arguments[2] ^= 1;
    check("Read header digest", &semantics, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

    semantics = owned.semantics().to_vec();
    semantics[first_header].arguments[1] = 1;
    check("Read header count", &semantics, CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);

    semantics = owned.semantics().to_vec();
    semantics[first_header + 2].arguments[0] = 0;
    check("Read field ordinal", &semantics, CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);

    semantics = owned.semantics().to_vec();
    semantics[first_header + 2].arguments[1] = semantics[first_header + 1].arguments[1];
    check(
        "Read duplicate source ID",
        &semantics,
        CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
    );

    semantics = owned.semantics().to_vec();
    semantics[first_header + 2].arguments[2] = semantics[first_header + 1].arguments[2];
    check(
        "Read duplicate output ID",
        &semantics,
        CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
    );

    semantics = owned.semantics().to_vec();
    semantics[second_header + 1].arguments[3] ^= 1;
    check(
        "repeated Read overlap source contract",
        &semantics,
        CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
    );

    // The fixture describes one operation per stage; relabelled as READ
    // stages, each Read's output is its stage boundary, which both
    // validators then hold its field records to.
    let read_stages = owned
        .stages()
        .iter()
        .map(|stage| {
            let mut stage = *stage;
            if reads
                .iter()
                .any(|(_, read)| read.stage_id == stage.stage_id)
            {
                stage.implementation = CUGEO_GEOMETRY_CUDF_IMPL_READ;
            }
            stage
        })
        .collect::<Vec<_>>();
    let check_read_stages = |case: &str, semantics: &[CugeoGeometryCudfSemanticRecord], expected: i32| {
        let mut desc = base;
        desc.stages = read_stages.as_ptr();
        desc.semantics = semantics.as_ptr();
        let rust = rust_status(
            &owned,
            &desc,
            &read_stages,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            owned.references(),
            semantics,
        );
        let mut info = program_info(0xa5);
        let mut diag = diagnostic();
        let native_status =
            native.compile(&desc, &desc.required_backend_digest, &mut info, &mut diag);
        assert_eq!(rust, native_status, "{case}: Rust/native status");
        assert_eq!(native_status, expected, "{case}: native status");
        if expected != CUGEO_GEOMETRY_CUDF_SUCCESS {
            assert_failure_cleared(&info, &diag, native_status);
        }
    };
    check_read_stages("READ stages", owned.semantics(), CUGEO_GEOMETRY_CUDF_SUCCESS);
    // Swapped output IDs stay distinct but do not match the boundary fields
    // in order.
    semantics = owned.semantics().to_vec();
    let (first_output, second_output) = (
        semantics[first_header + 1].arguments[2],
        semantics[first_header + 2].arguments[2],
    );
    semantics[first_header + 1].arguments[2] = second_output;
    semantics[first_header + 2].arguments[2] = first_output;
    check_read_stages(
        "Read output order against its boundary",
        &semantics,
        CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
    );

    // The second Read of the input declares another shape, its contract
    // digest recomputed so the record itself stays well formed. Both
    // validators refuse it identically; the check that fires first is not
    // pinned.
    semantics = owned.semantics().to_vec();
    semantics[second_header].arguments[0] = u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR);
    semantics[second_header].arguments[2..6].copy_from_slice(&read_source_contract_words(
        CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR,
        b"input",
        b"rows",
    ));
    check(
        "repeated Read source declaration",
        &semantics,
        CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
    );

    static OTHER_INPUT: &[u8] = b"other";
    semantics = owned.semantics().to_vec();
    semantics[first_header].text0 = CugeoGeometryCudfBytes {
        data: OTHER_INPUT.as_ptr(),
        size: OTHER_INPUT.len() as u64,
    };
    semantics[first_header].arguments[2..6].copy_from_slice(&read_source_contract_words(
        CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        OTHER_INPUT,
        b"rows",
    ));
    let mut text0 = owned.semantic_text0_bytes();
    let text1 = owned.semantic_text1_bytes();
    text0[first_header] = OTHER_INPUT;
    let mut desc = base;
    desc.semantics = semantics.as_ptr();
    let rust = rust_status_with_semantic_text(
        &owned,
        &desc,
        owned.operations(),
        &semantics,
        &text0,
        &text1,
    );
    info = program_info(0xa5);
    diag = diagnostic();
    let native_status = native.compile(&desc, &desc.required_backend_digest, &mut info, &mut diag);
    assert_eq!(rust, native_status, "Read header echo Rust/native status");
    assert_eq!(
        native_status, CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
        "Read header echo native status"
    );
    assert_failure_cleared(&info, &diag, native_status);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn rust_and_native_table_preflight_are_exactly_aligned() {
    let native = NativeApi::load();

    let cuda = table_test_cuda();
    let base_columns = [table_test_column()];
    let base_table = table_test_desc(&base_columns);
    let check_table = |case: &str,
                       expected: i32,
                       table: &CugeoGeometryCudfTableDesc,
                       columns: &[CugeoGeometryCudfColumnDesc],
                       names: &[&[u8]],
                       cuda_claims: &[Option<&CugeoGeometryCudfCudaAccess>]| {
        let rust = table_test_rust_status(validate_table_metadata(
            table,
            columns,
            TABLE_TEST_INPUT,
            TABLE_TEST_ROW_DOMAIN,
            names,
            cuda_claims,
        ));
        let mut diag = diagnostic();
        let native_status = native.validate_table(table, &mut diag);
        assert_table_test_parity(case, expected, rust, native_status, &diag);
    };

    // The deliberately invalid values address proves both paths remain
    // metadata-only. Neither path may inspect the payload at that address.
    check_table(
        "ordinary valid opaque payload",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        &base_table,
        &base_columns,
        &[TABLE_TEST_VALUE_FIELD],
        &[None],
    );

    // Exercise the public owned Rust adapter through the production C++
    // preflight, including its cloned payload ownership and copied metadata.
    let owned = owned_table_test_desc();
    assert!(owned.validate_metadata().is_ok());
    let mut diag = diagnostic();
    assert_table_test_parity(
        "owned ordinary host descriptor",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        native.validate_table(&owned.descriptor(), &mut diag),
        &diag,
    );

    let mut reserved_table = base_table;
    reserved_table.reserved[0] = 1;
    reserved_table.row_count = CUGEO_GEOMETRY_CUDF_MAX_ROWS + 1;
    check_table(
        "ordinary table reserved precedes row ceiling",
        CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
        &reserved_table,
        &base_columns,
        &[TABLE_TEST_VALUE_FIELD],
        &[None],
    );

    let mut oversized_table = base_table;
    oversized_table.row_count = CUGEO_GEOMETRY_CUDF_MAX_ROWS + 1;
    check_table(
        "ordinary row ceiling precedes identity",
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        &oversized_table,
        &base_columns,
        &[TABLE_TEST_VALUE_FIELD],
        &[None],
    );

    let mut short_column = base_columns[0];
    short_column.values_bytes = 8;
    short_column.column_version = CugeoGeometryCudfIdentity::ZERO;
    let short_columns = [short_column];
    let short_table = table_test_desc(&short_columns);
    check_table(
        "ordinary extent precedes identity",
        CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
        &short_table,
        &short_columns,
        &[TABLE_TEST_VALUE_FIELD],
        &[None],
    );

    let mut host_with_cuda = base_columns[0];
    host_with_cuda.cuda = &cuda;
    let host_with_cuda_columns = [host_with_cuda];
    let host_with_cuda_table = table_test_desc(&host_with_cuda_columns);
    check_table(
        "ordinary host CUDA claim",
        CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
        &host_with_cuda_table,
        &host_with_cuda_columns,
        &[TABLE_TEST_VALUE_FIELD],
        &[Some(&cuda)],
    );

    let duplicate_columns = [base_columns[0], base_columns[0]];
    let duplicate_table = table_test_desc(&duplicate_columns);
    check_table(
        "ordinary duplicate field",
        CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD,
        &duplicate_table,
        &duplicate_columns,
        &[TABLE_TEST_VALUE_FIELD, TABLE_TEST_VALUE_FIELD],
        &[None, None],
    );

    let provider_geometry = CugeoGeometryCudfProviderGeometrySidecarDesc {
        field_id: 3,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        nullable: 1,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
        field_name: table_test_bytes(TABLE_TEST_GEOMETRY_FIELD),
        type_digest: table_test_digest(3),
        family_mask: CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        axes: CUGEO_GEOMETRY_CUDF_AXES_XY,
        srid: 4326,

        row_count: 2,
        provider_object: ptr::dangling_mut::<c_void>(),

        provider_object_kind: CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY,
        provider_object_version: 1,
        provider_identity: table_test_digest(4),
        qualification_identity: table_test_digest(5),
        geometry_version: CugeoGeometryCudfIdentity::new(40, 41),
        geometry_owner: CugeoGeometryCudfIdentity::new(42, 43),
        row_domain_version: base_table.row_domain_version,
        row_domain_owner: base_table.row_domain_owner,
        storage_owner: ptr::dangling_mut::<CugeoGeometryCudfExternalOwner>(),
        cuda: &cuda,
        ..CugeoGeometryCudfProviderGeometrySidecarDesc::new()
    };
    let provider_geometries = [provider_geometry];
    let provider = CugeoGeometryCudfProviderSpatialTableDesc {
        table: &base_table,
        geometry_count: 1,
        geometries: provider_geometries.as_ptr(),
        ..CugeoGeometryCudfProviderSpatialTableDesc::new()
    };
    let check_provider =
        |case: &str,
         expected: i32,
         desc: &CugeoGeometryCudfProviderSpatialTableDesc,
         geometries: &[CugeoGeometryCudfProviderGeometrySidecarDesc]| {
            let rust = table_test_rust_status(validate_provider_spatial_table_metadata(
                desc,
                &base_table,
                &base_columns,
                TABLE_TEST_INPUT,
                TABLE_TEST_ROW_DOMAIN,
                &[TABLE_TEST_VALUE_FIELD],
                &[None],
                geometries,
                &[TABLE_TEST_GEOMETRY_FIELD],
                &[&cuda],
                &[&[] as &[u8]],
                &[],
            ));
            let mut diag = diagnostic();
            let native_status = native.validate_provider_spatial_table(desc, &mut diag);
            assert_table_test_parity(case, expected, rust, native_status, &diag);
        };
    check_provider(
        "provider valid opaque objects",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        &provider,
        &provider_geometries,
    );

    let mut reserved_provider = provider;
    reserved_provider.reserved[0] = 1;
    reserved_provider.geometry_count = 0;
    check_provider(
        "provider wrapper reserved precedes length",
        CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
        &reserved_provider,
        &provider_geometries,
    );

    let mut unsupported_geometry = provider_geometry;
    unsupported_geometry.struct_size = 0;
    unsupported_geometry.provider_object = ptr::null_mut();
    let unsupported_geometries = [unsupported_geometry];
    let mut unsupported_provider = provider;
    unsupported_provider.geometries = unsupported_geometries.as_ptr();
    check_provider(
        "provider ABI precedes ownership",
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        &unsupported_provider,
        &unsupported_geometries,
    );

    let mut nullability_geometry = provider_geometry;
    nullability_geometry.nullable = 2;
    nullability_geometry.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
    let nullability_geometries = [nullability_geometry];
    let mut nullability_provider = provider;
    nullability_provider.geometries = nullability_geometries.as_ptr();
    check_provider(
        "provider nullability precedes type",
        CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
        &nullability_provider,
        &nullability_geometries,
    );

    let mut type_geometry = provider_geometry;
    type_geometry.layout = 0;
    type_geometry.type_digest = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
    let type_geometries = [type_geometry];
    let mut type_provider = provider;
    type_provider.geometries = type_geometries.as_ptr();
    check_provider(
        "provider type precedes type digest",
        CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        &type_provider,
        &type_geometries,
    );

    let mut digest_geometry = provider_geometry;
    digest_geometry.type_digest = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
    digest_geometry.row_count = 1;
    let digest_geometries = [digest_geometry];
    let mut digest_provider = provider;
    digest_provider.geometries = digest_geometries.as_ptr();
    check_provider(
        "provider type digest precedes row length",
        CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
        &digest_provider,
        &digest_geometries,
    );

    let mut length_geometry = provider_geometry;
    length_geometry.row_count = 1;
    length_geometry.provider_object = ptr::null_mut();
    let length_geometries = [length_geometry];
    let mut length_provider = provider;
    length_provider.geometries = length_geometries.as_ptr();
    check_provider(
        "provider row length precedes ownership",
        CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
        &length_provider,
        &length_geometries,
    );

    let mut ownership_geometry = provider_geometry;
    ownership_geometry.provider_object = ptr::null_mut();
    ownership_geometry.provider_identity = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
    let ownership_geometries = [ownership_geometry];
    let mut ownership_provider = provider;
    ownership_provider.geometries = ownership_geometries.as_ptr();
    check_provider(
        "provider ownership precedes provider identity",
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        &ownership_provider,
        &ownership_geometries,
    );

    let mut stale_provider_geometry = provider_geometry;
    stale_provider_geometry.field_id = 1;
    stale_provider_geometry.row_domain_version = CugeoGeometryCudfIdentity::new(99, 100);
    let stale_provider_geometries = [stale_provider_geometry];
    let mut stale_provider = provider;
    stale_provider.geometries = stale_provider_geometries.as_ptr();
    check_provider(
        "provider stale row domain precedes duplicate field",
        CUGEO_GEOMETRY_CUDF_STALE_DATA,
        &stale_provider,
        &stale_provider_geometries,
    );

    let mut residency_geometry = provider_geometry;
    residency_geometry.field_id = 1;
    residency_geometry.cuda = ptr::null();
    let residency_geometries = [residency_geometry];
    let mut residency_provider = provider;
    residency_provider.geometries = residency_geometries.as_ptr();
    check_provider(
        "provider residency precedes duplicate field",
        CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
        &residency_provider,
        &residency_geometries,
    );

    let mut duplicate_provider_geometry = provider_geometry;
    duplicate_provider_geometry.field_id = 1;
    let duplicate_provider_geometries = [duplicate_provider_geometry];
    let mut duplicate_provider = provider;
    duplicate_provider.geometries = duplicate_provider_geometries.as_ptr();
    check_provider(
        "provider duplicate field",
        CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD,
        &duplicate_provider,
        &duplicate_provider_geometries,
    );
}
