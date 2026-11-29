// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn rust_and_native_program_admission_are_exactly_aligned() {
    let native = NativeApi::load();
    #[cfg(feature = "cudf-request")]
    {
        let mut build = CugeoGeometryCudfBuildIdentityInfo::new();
        let mut diag = diagnostic();
        assert_eq!(
            native.get_build_identity(&mut build, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert_handle_failure(&diag, CUGEO_GEOMETRY_CUDF_SUCCESS);
        let backend = build.complete_backend_digest;
        assert_ne!(backend.bytes, [0; 32]);
        let plan = spatialbench_planner(backend);
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/spatialbench_generalization/cases/novel-geomfn");
        let mut variants = BTreeMap::new();
        for entry in std::fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap();
            for table in ["building", "trip"] {
                let prefix = format!("nv-fn-buffer-{table}-");
                let Some(suffix) = name.strip_prefix(&prefix) else {
                    continue;
                };
                let Some((style, shape)) = suffix.rsplit_once('-') else {
                    continue;
                };
                if !matches!(shape, "parent" | "rows") {
                    continue;
                }
                assert!(matches!(
                    style,
                    "quad8" | "quad8-prefix" | "quad8-decimal" | "mitre-garbage"
                ));
                assert!(path.join("case.toml").is_file());
                let parent = directory.join(format!("{prefix}{shape}"));
                assert!(variants.insert(path.clone(), parent).is_none());
            }
        }
        assert_eq!(variants.len(), 16);
        let compile = |path: &std::path::Path| {
            let sql = std::fs::read_to_string(path.join("query.sql")).unwrap();
            let planned = plan(&sql);
            let owned = planned.descriptor();
            let desc = owned.descriptor();
            assert_eq!(desc.required_backend_digest, backend);
            let mut info = program_info(0xa5);
            let mut diag = diagnostic();
            assert_eq!(
                native.compile(&desc, &backend, &mut info, &mut diag),
                CUGEO_GEOMETRY_CUDF_SUCCESS,
                "{}",
                path.display(),
            );
            assert_handle_failure(&diag, CUGEO_GEOMETRY_CUDF_SUCCESS);
            validate_program_info_metadata(&info).unwrap();
            assert_eq!(
                info.normalized_record_digest,
                owned.normalized_record_digest()
            );
            assert_eq!(info.physical_program_seal, desc.physical_program_seal);
            assert_eq!(info.result_contract_digest, desc.result_contract_digest);
            assert_eq!(info.bound_backend_digest, backend);
            assert_eq!(info.operation_count, desc.operation_count);
            assert_eq!(info.reference_count, desc.reference_count);
            info
        };
        for (variant, parent) in variants {
            let actual = compile(&variant);
            let expected = compile(&parent);
            assert_eq!(
                (
                    actual.normalized_record_digest,
                    actual.result_contract_digest,
                    actual.bound_backend_digest,
                    actual.operation_count,
                    actual.reference_count,
                    actual.contract_digest
                ),
                (
                    expected.normalized_record_digest,
                    expected.result_contract_digest,
                    expected.bound_backend_digest,
                    expected.operation_count,
                    expected.reference_count,
                    expected.contract_digest
                ),
                "{} versus {}",
                variant.display(),
                parent.display(),
            );
        }
    }
    let fixtures = [
        ("unit", unit_fixture()),
        ("pair", pair_fixture()),
        ("spatial", spatial_fixture(None)),
    ];

    for (fixture_name, owned) in &fixtures {
        let desc = owned.descriptor();
        assert_normalized_record_digest(owned);
        let mut info = program_info(0xa5);
        let mut diag = diagnostic();
        let status = native.compile(&desc, &desc.required_backend_digest, &mut info, &mut diag);
        let diagnostic_bytes = diag
            .message
            .iter()
            .map(|byte| byte.to_ne_bytes()[0])
            .take_while(|byte| *byte != 0)
            .collect::<Vec<_>>();
        assert_eq!(
            status,
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "valid {fixture_name} fixture rejected: {}",
            String::from_utf8_lossy(&diagnostic_bytes)
        );
        assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_SUCCESS);
        assert_eq!(info.contract_digest, *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST);
        assert_eq!(info.operation_count, desc.operation_count);
        assert_eq!(info.reference_count, desc.reference_count);
        assert!(!info.program_identity.is_zero());
        assert_eq!(info.physical_program_seal, desc.physical_program_seal);
        assert_eq!(info.result_contract_digest, desc.result_contract_digest);
        assert_eq!(info.bound_backend_digest, desc.required_backend_digest);
        assert_eq!(
            info.normalized_record_digest,
            owned.normalized_record_digest()
        );
        assert_eq!(info.reserved, [0; 4]);
    }

    for srid in [4326, 3857] {
        let owned = spatial_fixture(Some(srid));
        assert_normalized_record_digest(&owned);
        let geometry_fields = owned.fields().iter()
            .filter(|field| field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR)
            .collect::<Vec<_>>();
        assert!(!geometry_fields.is_empty());
        assert!(geometry_fields.iter().all(|field| field.srid == srid));
        let desc = owned.descriptor();
        assert_eq!(
            rust_status(&owned, &desc, owned.stages(), owned.boundaries(), owned.fields(),
                        owned.operations(), owned.references(), owned.semantics()),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        let mut info = program_info(0xa5);
        let mut diag = diagnostic();
        assert_eq!(
            native.compile(&desc, &desc.required_backend_digest, &mut info, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "consistent SRID {srid} descriptor rejected"
        );
        assert_handle_failure(&diag, CUGEO_GEOMETRY_CUDF_SUCCESS);
        assert_eq!(info.normalized_record_digest, owned.normalized_record_digest());
        assert_ne!(info.normalized_record_digest, fixtures[2].1.normalized_record_digest());
    }

    // A scalar boundary has no field span. Keep a real field record live so the
    // malformed transport descriptor reaches that semantic rule on both sides;
    // native code must reject it before attempting to pair fields with the
    // scalar operation's empty output-value span.
    let scalar_owned = &fixtures[0].1;
    let field_source = &fixtures[1].1;
    let mut scalar_desc = scalar_owned.descriptor();
    let mut scalar_boundaries = scalar_owned.boundaries().to_vec();
    scalar_boundaries[0].field_count = 1;
    let scalar_fields = [field_source.fields()[0]];
    scalar_desc.boundaries = scalar_boundaries.as_ptr();
    scalar_desc.fields = scalar_fields.as_ptr();
    scalar_desc.field_count = 1;
    let source_field_names = field_source.field_name_bytes();
    let field_names = [source_field_names[0]];
    let operation_names = scalar_owned.operation_name_bytes();
    let operation_details = scalar_owned.operation_detail_bytes();
    let semantic_text0 = scalar_owned.semantic_text0_bytes();
    let semantic_text1 = scalar_owned.semantic_text1_bytes();
    let rust = validate_program_metadata(
        &scalar_desc,
        CugeoGeometryCudfProgramMetadata {
            stages: scalar_owned.stages(),
            stage_inputs: scalar_owned.stage_inputs(),
            boundaries: &scalar_boundaries,
            fields: &scalar_fields,
            field_names: &field_names,
            operations: scalar_owned.operations(),
            references: scalar_owned.references(),
            semantic_names: &operation_names,
            semantic_details: &operation_details,
            semantics: scalar_owned.semantics(),
            semantic_text0: &semantic_text0,
            semantic_text1: &semantic_text1,
            demands: scalar_owned.demands(),
        },
    )
    .expect_err("scalar boundary with a field must fail")
    .code() as i32;
    let mut info = program_info(0xa5);
    let mut diag = diagnostic();
    let native_status = native.compile(
        &scalar_desc,
        &scalar_desc.required_backend_digest,
        &mut info,
        &mut diag,
    );
    assert_eq!(native_status, rust, "scalar boundary field-count parity");
    assert_failure_cleared(&info, &diag, native_status);

    let aggregate_owned = aggregate_fixture();
    let aggregate_desc = aggregate_owned.descriptor();
    assert_eq!(
        rust_status(
            &aggregate_owned,
            &aggregate_desc,
            aggregate_owned.stages(),
            aggregate_owned.boundaries(),
            aggregate_owned.fields(),
            aggregate_owned.operations(),
            aggregate_owned.references(),
            aggregate_owned.semantics(),
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    info = program_info(0xa5);
    diag = diagnostic();
    assert_eq!(
        native.compile(
            &aggregate_desc,
            &aggregate_desc.required_backend_digest,
            &mut info,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "valid CountRows/CountValid aggregate parity fixture"
    );
    let aggregate_index = aggregate_owned
        .operations()
        .iter()
        .position(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_AGGREGATE)
        .expect("aggregate fixture operation");
    let aggregate_operation = aggregate_owned.operations()[aggregate_index];
    let aggregate_range = aggregate_operation.semantic_offset as usize
        ..(aggregate_operation.semantic_offset + aggregate_operation.semantic_count) as usize;
    let aggregate_count_records = aggregate_owned.semantics()[aggregate_range]
        .iter()
        .enumerate()
        .filter_map(|(index, record)| {
            (record.kind == CUGEO_GEOMETRY_CUDF_RECORD_COUNT)
                .then_some(index + aggregate_operation.semantic_offset as usize)
        })
        .collect::<Vec<_>>();
    assert_eq!(aggregate_count_records.len(), 2);
    let mut aggregate_semantics = aggregate_owned.semantics().to_vec();
    aggregate_semantics[aggregate_count_records[0]].arguments[1] = CUGEO_GEOMETRY_CUDF_COUNT_VALID;
    let mut aggregate_mutated_desc = aggregate_desc;
    aggregate_mutated_desc.semantics = aggregate_semantics.as_ptr();
    assert_status_parity(
        "aggregate count/reference pairing",
        &native,
        &aggregate_owned,
        &aggregate_mutated_desc,
        aggregate_owned.stages(),
        aggregate_owned.operations(),
        &aggregate_semantics,
    );

    aggregate_semantics = aggregate_owned.semantics().to_vec();
    let count_valid_record = aggregate_count_records
        .iter()
        .copied()
        .find(|index| aggregate_semantics[*index].arguments[1] == CUGEO_GEOMETRY_CUDF_COUNT_VALID)
        .expect("CountValid semantic record");
    aggregate_semantics[count_valid_record].arguments[2] = CUGEO_GEOMETRY_CUDF_COUNT_SIGNED_I64_ONES;
    aggregate_mutated_desc = aggregate_desc;
    aggregate_mutated_desc.semantics = aggregate_semantics.as_ptr();
    assert_status_parity(
        "CountValid cannot use signed-Int64-ones lowering",
        &native,
        &aggregate_owned,
        &aggregate_mutated_desc,
        aggregate_owned.stages(),
        aggregate_owned.operations(),
        &aggregate_semantics,
    );

    let owned = &fixtures[1].1;
    let base = owned.descriptor();

    for (case, mutate) in [
        (
            "descriptor struct size",
            (|desc: &mut CugeoGeometryCudfProgramDesc| desc.struct_size -= 1) as fn(&mut CugeoGeometryCudfProgramDesc),
        ),
        ("descriptor reserved word", |desc: &mut CugeoGeometryCudfProgramDesc| {
            desc.reserved[0] = 1
        }),
        (
            "public contract digest",
            |desc: &mut CugeoGeometryCudfProgramDesc| desc.contract_digest[0] ^= 1,
        ),
        (
            "zero canonical plan digest",
            |desc: &mut CugeoGeometryCudfProgramDesc| desc.canonical_plan_digest.bytes = [0; 32],
        ),
    ] {
        let mut desc = base;
        mutate(&mut desc);
        assert_status_parity(
            case,
            &native,
            owned,
            &desc,
            owned.stages(),
            owned.operations(),
            owned.semantics(),
        );
    }

    let mut stages = owned.stages().to_vec();
    stages[0].demand_offset = 1;
    let mut desc = base;
    desc.stages = stages.as_ptr();
    assert_status_parity(
        "stage demand offset",
        &native,
        owned,
        &desc,
        &stages,
        owned.operations(),
        owned.semantics(),
    );

    // Every stage names an implementation.
    stages = owned.stages().to_vec();
    stages[0].implementation = 0;
    desc = base;
    desc.stages = stages.as_ptr();
    assert_status_parity(
        "stage without an implementation",
        &native,
        owned,
        &desc,
        &stages,
        owned.operations(),
        owned.semantics(),
    );

    stages = owned.stages().to_vec();
    stages[0].output_kind = 0;
    desc = base;
    desc.stages = stages.as_ptr();
    assert_status_parity(
        "stage without an output kind",
        &native,
        owned,
        &desc,
        &stages,
        owned.operations(),
        owned.semantics(),
    );

    let mut stage_program = owned.stages().to_vec();
    let stage_operations = owned.operations().to_vec();
    desc = base;
    desc.stages = stage_program.as_ptr();
    desc.operations = stage_operations.as_ptr();
    stage_program[0].implementation = CUGEO_GEOMETRY_CUDF_IMPL_UNIT + 1;
    assert_status_parity(
        "stage program implementation range",
        &native,
        owned,
        &desc,
        &stage_program,
        &stage_operations,
        owned.semantics(),
    );
    stage_program[0].implementation = CUGEO_GEOMETRY_CUDF_IMPL_PROJECT;
    let output_kind = stage_program[0].output_kind;
    stage_program[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS + 1;
    assert_status_parity(
        "stage program output kind range",
        &native,
        owned,
        &desc,
        &stage_program,
        &stage_operations,
        owned.semantics(),
    );
    stage_program[0].output_kind = output_kind;

    // The fused and join implementations and PAIRS pass validation on both
    // sides with one digest; the stage executor refuses them at execute.
    for (implementation, kind) in [
        (CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS),
        (CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS),
        (CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS),
    ] {
        stage_program[0].implementation = implementation;
        stage_program[0].output_kind = kind;
        assert_eq!(
            rust_status(
                owned,
                &desc,
                &stage_program,
                owned.boundaries(),
                owned.fields(),
                &stage_operations,
                owned.references(),
                owned.semantics(),
            ),
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "Rust must admit implementation {implementation}"
        );
        let mut info = program_info(0xa5);
        let mut diag = diagnostic();
        assert_eq!(
            native.compile(&desc, &desc.required_backend_digest, &mut info, &mut diag,),
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "native must admit implementation {implementation}"
        );
        assert_eq!(
            info.normalized_record_digest,
            owned
                .normalized_record_digest_for_stage_records(
                    &stage_program,
                    owned.fields(),
                    &stage_operations,
                )
                .unwrap()
        );
    }
    stage_program[0] = owned.stages()[0];

    // The valid stage program: both sides admit it with one digest.
    assert_eq!(
        rust_status(
            owned,
            &desc,
            &stage_program,
            owned.boundaries(),
            owned.fields(),
            &stage_operations,
            owned.references(),
            owned.semantics(),
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "Rust must admit the valid stage program"
    );
    let mut info = program_info(0xa5);
    let mut diag = diagnostic();
    assert_eq!(
        native.compile(&desc, &desc.required_backend_digest, &mut info, &mut diag,),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "native must admit the valid stage program"
    );
    assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert_eq!(
        info.normalized_record_digest,
        owned
            .normalized_record_digest_for_stage_records(
                &stage_program,
                owned.fields(),
                &stage_operations,
            )
            .unwrap()
    );
    assert_eq!(
        info.normalized_record_digest,
        owned.normalized_record_digest()
    );
    // Single-fault stage-program mutations: Rust and native agree exactly.
    let stage_count = stage_program.len();
    let last_operation = stage_operations.len() - 1;
    type StageMutation =
        fn(&mut CugeoGeometryCudfProgramDesc, &mut [CugeoGeometryCudfProgramStage], &mut [CugeoGeometryCudfProgramOperation]);
    let stage_cases: [(&str, StageMutation); 4] = [
        (
            "stage operation run overruns the operation count",
            |desc, stages, _| stages[0].operation_count = desc.operation_count + 1,
        ),
        (
            "stage input run overruns the input count",
            |_, stages, _| {
                let last = stages.len() - 1;
                stages[last].input_count = u64::MAX;
            },
        ),
        ("result stage operation kind", |_, _, operations| {
            let last = operations.len() - 1;
            operations[last].operation_kind = CUGEO_GEOMETRY_CUDF_OP_UNIT;
        }),
        ("operation without semantic records", |_, _, operations| {
            let last = operations.len() - 1;
            operations[last].semantic_count = 0;
        }),
    ];
    for (case, mutate) in stage_cases {
        let mut case_desc = desc;
        let mut case_stages = stage_program.clone();
        let mut case_operations = stage_operations.clone();
        mutate(&mut case_desc, &mut case_stages, &mut case_operations);
        case_desc.stages = case_stages.as_ptr();
        case_desc.operations = case_operations.as_ptr();
        assert_status_parity(
            case,
            &native,
            owned,
            &case_desc,
            &case_stages,
            &case_operations,
            owned.semantics(),
        );
    }
    assert!(stage_count >= 2 && last_operation >= 1);
    for (case, count) in [
        ("boundary without semantic records", 0),
        ("boundary semantic run overruns the record count", u64::MAX),
    ] {
        let mut case_boundaries = owned.boundaries().to_vec();
        case_boundaries[stage_count - 1].semantic_count = count;
        let mut case_desc = desc;
        case_desc.boundaries = case_boundaries.as_ptr();
        assert_record_status_parity(
            case,
            &native,
            owned,
            &case_desc,
            &stage_program,
            &case_boundaries,
            owned.fields(),
            &stage_operations,
            owned.references(),
            owned.semantics(),
        );
    }

    stages = owned.stages().to_vec();
    stages[0].stage_id = 1;
    desc = base;
    desc.stages = stages.as_ptr();
    assert_status_parity(
        "stage identifier topology",
        &native,
        owned,
        &desc,
        &stages,
        owned.operations(),
        owned.semantics(),
    );

    let mut operations = owned.operations().to_vec();
    operations[0].flags = 1;
    desc = base;
    desc.operations = operations.as_ptr();
    assert_status_parity(
        "operation flags",
        &native,
        owned,
        &desc,
        owned.stages(),
        &operations,
        owned.semantics(),
    );

    operations = owned.operations().to_vec();
    operations[0].nullable = 2;
    desc = base;
    desc.operations = operations.as_ptr();
    assert_status_parity(
        "operation non-Boolean nullable",
        &native,
        owned,
        &desc,
        owned.stages(),
        &operations,
        owned.semantics(),
    );

    let mut boundaries = owned.boundaries().to_vec();
    boundaries[0].reserved[0] = 1;
    desc = base;
    desc.boundaries = boundaries.as_ptr();
    assert_record_status_parity(
        "boundary reserved word",
        &native,
        owned,
        &desc,
        owned.stages(),
        &boundaries,
        owned.fields(),
        owned.operations(),
        owned.references(),
        owned.semantics(),
    );

    boundaries = owned.boundaries().to_vec();
    boundaries[0].ordering = u32::MAX;
    desc = base;
    desc.boundaries = boundaries.as_ptr();
    assert_record_status_parity(
        "boundary ordering enum",
        &native,
        owned,
        &desc,
        owned.stages(),
        &boundaries,
        owned.fields(),
        owned.operations(),
        owned.references(),
        owned.semantics(),
    );

    let mut fields = owned.fields().to_vec();
    fields[0].reserved[0] = 1;
    desc = base;
    desc.fields = fields.as_ptr();
    assert_record_status_parity(
        "field reserved word",
        &native,
        owned,
        &desc,
        owned.stages(),
        owned.boundaries(),
        &fields,
        owned.operations(),
        owned.references(),
        owned.semantics(),
    );

    fields = owned.fields().to_vec();
    fields[0].nullable = 2;
    desc = base;
    desc.fields = fields.as_ptr();
    assert_record_status_parity(
        "field non-Boolean nullable",
        &native,
        owned,
        &desc,
        owned.stages(),
        owned.boundaries(),
        &fields,
        owned.operations(),
        owned.references(),
        owned.semantics(),
    );

    let mut references = owned.references().to_vec();
    references[0].reserved[0] = 1;
    desc = base;
    desc.references = references.as_ptr();
    assert_record_status_parity(
        "reference reserved word",
        &native,
        owned,
        &desc,
        owned.stages(),
        owned.boundaries(),
        owned.fields(),
        owned.operations(),
        &references,
        owned.semantics(),
    );

    references = owned.references().to_vec();
    references[0].flags = 1;
    desc = base;
    desc.references = references.as_ptr();
    assert_record_status_parity(
        "reference flags",
        &native,
        owned,
        &desc,
        owned.stages(),
        owned.boundaries(),
        owned.fields(),
        owned.operations(),
        &references,
        owned.semantics(),
    );

    let mut semantics = owned.semantics().to_vec();
    semantics[0].reserved[0] = 1;
    desc = base;
    desc.semantics = semantics.as_ptr();
    assert_status_parity(
        "semantic reserved word",
        &native,
        owned,
        &desc,
        owned.stages(),
        owned.operations(),
        &semantics,
    );

    semantics = owned.semantics().to_vec();
    let result_operation = owned
        .operations()
        .iter()
        .find(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT)
        .expect("pair fixture result operation");
    let result_range = result_operation.semantic_offset as usize
        ..(result_operation.semantic_offset + result_operation.semantic_count) as usize;
    let result_contract = semantics[result_range]
        .iter()
        .position(|record| {
            record.kind == CUGEO_GEOMETRY_CUDF_RECORD_RESULT && record.tag == CUGEO_GEOMETRY_CUDF_RESULT_CONTRACT
        })
        .expect("pair result contract")
        + result_operation.semantic_offset as usize;
    semantics[result_contract].arguments[0] = u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR);
    desc = base;
    desc.semantics = semantics.as_ptr();
    assert_status_parity(
        "result shape/evaluation-domain mismatch",
        &native,
        owned,
        &desc,
        owned.stages(),
        owned.operations(),
        &semantics,
    );

    let mut descriptive = base;
    descriptive.canonical_plan_digest.bytes[0] ^= 1;
    let mut descriptive_operations = owned.operations().to_vec();
    descriptive_operations[0].semantic_digest.bytes[0] ^= 1;
    descriptive.operations = descriptive_operations.as_ptr();
    let mut info = program_info(0xa5);
    let mut diag = diagnostic();
    assert_eq!(
        native.compile(
            &descriptive,
            &base.required_backend_digest,
            &mut info,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert_eq!(
        info.normalized_record_digest,
        owned.normalized_record_digest()
    );

    let wrong_backend = CugeoGeometryCudfDigest256 { bytes: [0x7b; 32] };
    info = program_info(0xa5);
    diag = diagnostic();
    let status = native.compile(&base, &wrong_backend, &mut info, &mut diag);
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH);
    assert_failure_cleared(&info, &diag, status);

    let mut callback_state = ContainedPanicState {
        calls: AtomicUsize::new(0),
        caught: AtomicBool::new(false),
    };
    let owner_desc = CugeoGeometryCudfExternalOwnerDesc {
        state: ptr::from_mut(&mut callback_state).cast(),
        release: Some(caller_contained_panic_callback),
        ..CugeoGeometryCudfExternalOwnerDesc::new()
    };
    let mut owner = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.create_external_owner(&owner_desc, &mut owner, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert!(!owner.is_null());
    native.release_external_owner(owner);
    assert_eq!(callback_state.calls.load(Ordering::Acquire), 1);
    assert!(callback_state.caught.load(Ordering::Acquire));
}
