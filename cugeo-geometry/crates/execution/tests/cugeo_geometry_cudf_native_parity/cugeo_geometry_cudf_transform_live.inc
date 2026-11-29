// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cudf-request")]
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_transform_preparation_preserves_structural_priority() {
    use cugeo_geometry_execution::file_query::{plan_file_query, FileQueryConfig};
    use cugeo_geometry_execution::grouped_request::GroupedSourceCatalog;
    use cugeo_geometry_sql::{SqlColumnSchema, SqlRelationSchema};
    struct Source;
    impl GroupedSourceCatalog for Source {
        type Source = ();
        fn resolve(&self, _: &InputId) -> Option<()> {
            Some(())
        }
    }
    let native = NativeApi::load();
    let sdk = sdk_identity(&native);
    let mut build = CugeoGeometryCudfBuildIdentityInfo::new();
    let mut diag = diagnostic();
    assert_eq!(
        native.get_build_identity(&mut build, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let context_desc = CugeoGeometryCudfContextDesc {
        device_ordinal: 0,
        pinned_host_policy: CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE,
        process_id: u64::from(std::process::id()),
        maximum_rows: 16,
        input_device_bytes: 1024 * 1024,
        spatial_device_bytes: 0,
        relational_device_bytes: 1024 * 1024,
        export_device_bytes: 1024 * 1024,
        composite_device_bytes: 3 * 1024 * 1024 + 16,
        spatial_provider: CugeoGeometryCudfBytes {
            data: sdk.provider.as_ptr(),
            size: sdk.provider.len() as u64,
        },
        spatial_profile: CugeoGeometryCudfBytes {
            data: sdk.profile.as_ptr(),
            size: sdk.profile.len() as u64,
        },
        spatial_qualification_digest: sdk.qualification,
        complete_backend_digest: build.complete_backend_digest,
        ..CugeoGeometryCudfContextDesc::new()
    };
    let mut context = ptr::null_mut();
    assert_eq!(
        native.create_context(&context_desc, &mut context, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let columns = vec![
        SqlColumnSchema::new("geom", ValueType::binary(true)),
        SqlColumnSchema::new("seen", ValueType::timestamp(TimeUnit::Microsecond, true)),
        SqlColumnSchema::new("target", ValueType::int32(false)),
    ];
    let source_types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "data",
            "data",
            "rows",
            columns,
            source_types,
        )])
        .unwrap();
    let config = FileQueryConfig::new(catalog);
    let planned = plan_file_query(
        "SELECT ST_Transform(ST_GeomFromWKB(geom),3857) FROM data",
        &config,
        &Source,
        build.complete_backend_digest,
    )
    .unwrap();
    let owned = planned.descriptor();
    let names = owned.operation_name_bytes();
    let transform = names
        .iter()
        .position(|name| *name == b"spatial:transform")
        .unwrap();
    let target_id =
        owned.references()[owned.operations()[transform].reference_offset as usize + 1].id;
    let target = owned
        .operations()
        .iter()
        .position(|operation| operation.subject_id == target_id)
        .unwrap();
    let mut info = program_info(0xa5);
    assert_eq!(
        native.compile(
            &owned.descriptor(),
            &build.complete_backend_digest,
            &mut info,
            &mut diag
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    for case in [
        "valid",
        "wrong contract digest",
        "arity",
        "null contract",
        "int4 payload",
        "reserved",
    ] {
        let mut desc = owned.descriptor();
        let mut operations = owned.operations().to_vec();
        let mut semantics = owned.semantics().to_vec();
        match case {
            "valid" => {}
            "wrong contract digest" => desc.contract_digest[0] ^= 1,
            "arity" => operations[transform].input0 -= 1,
            "null contract" => {
                semantics[operations[transform].semantic_offset as usize].arguments[4] =
                    CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED
            }
            "int4 payload" => operations[target].value_bits = 1 << 40,
            "reserved" => desc.reserved[0] = 1,
            _ => unreachable!(),
        }
        desc.operations = operations.as_ptr();
        desc.semantics = semantics.as_ptr();
        let rust = rust_status(
            owned,
            &desc,
            owned.stages(),
            owned.boundaries(),
            owned.fields(),
            &operations,
            owned.references(),
            &semantics,
        );
        let structural = match case {
            "valid" => CUGEO_GEOMETRY_CUDF_SUCCESS,
            "wrong contract digest" => CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
            "int4 payload" => CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            "reserved" => CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
            _ => CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
        };
        assert_eq!(rust, structural, "{case}: Rust record validation");
        let expected = if case == "valid" {
            CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
        } else {
            structural
        };
        let mut program = ptr::NonNull::<CugeoGeometryCudfProgram>::dangling().as_ptr();
        diag = diagnostic();
        let status = native.compile_public(
            b"cugeo_geometry_cudf_program_compile_records\0",
            context,
            &desc,
            &mut program,
            &mut diag,
        );
        assert_eq!(status, expected, "{case}: {}", diagnostic_text(&diag));
        assert!(program.is_null(), "{case}: output handle was not cleared");
        assert_eq!(diag.status, expected, "{case}");
        if case == "valid" {
            assert_eq!(
                cugeo_geometry_execution::failure::RefusalClass::of_native_status(status),
                Some(cugeo_geometry_execution::failure::RefusalClass::MissingCapability)
            );
            assert_eq!(cugeo_geometry_cudf_status_sqlstate(status), Some("0A000"));
            assert!(diagnostic_text(&diag).contains("spatial:transform"));
        }
    }
    let mut operations = owned.operations().to_vec();
    let mut semantics = owned.semantics().to_vec();
    operations[target].operation_kind = CUGEO_GEOMETRY_CUDF_OP_PARAMETER;
    operations[target].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER;
    operations[target].value_valid = 0;
    operations[target].value_bits = 0;
    operations[target].semantic_name = CugeoGeometryCudfBytes {
        data: b"target".as_ptr(),
        size: 6,
    };
    semantics[operations[target].semantic_offset as usize].tag = CUGEO_GEOMETRY_CUDF_OP_PARAMETER;
    let mut desc = owned.descriptor();
    desc.operations = operations.as_ptr();
    desc.semantics = semantics.as_ptr();
    info = program_info(0xa5);
    diag = diagnostic();
    assert_eq!(
        native.compile(&desc, &build.complete_backend_digest, &mut info, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "{}",
        diagnostic_text(&diag)
    );
    let mut program = ptr::NonNull::<CugeoGeometryCudfProgram>::dangling().as_ptr();
    diag = diagnostic();
    assert_eq!(
        native.compile_public(
            b"cugeo_geometry_cudf_program_compile_records\0",
            context,
            &desc,
            &mut program,
            &mut diag
        ),
        CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
    );
    assert!(program.is_null());
    assert_eq!(diag.status, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
    assert_eq!(
        cugeo_geometry_execution::failure::RefusalClass::of_native_status(diag.status),
        Some(cugeo_geometry_execution::failure::RefusalClass::MissingCapability)
    );
    assert_eq!(cugeo_geometry_cudf_status_sqlstate(diag.status), Some("0A000"));

    for with_transform in [false, true] {
        let geometry = if with_transform {
            "ST_Transform(ST_GeomFromWKB(geom),3857)"
        } else {
            "ST_GeomFromWKB(geom)"
        };
        let plan = plan_file_query(
            &format!("SELECT date_trunc('day',seen), 41, 42, {geometry} FROM data"),
            &config,
            &Source,
            build.complete_backend_digest,
        )
        .unwrap();
        let records = plan.descriptor();
        let names = records.operation_name_bytes();
        let unit = names.iter().position(|name| *name == b"day").unwrap();
        for corruption in ["none", "DateTrunc unit", "duplicate parameter names"] {
            let mut operations = records.operations().to_vec();
            let mut semantics = records.semantics().to_vec();
            let mut operation_names = names.clone();
            match corruption {
                "none" => {}
                "DateTrunc unit" => {
                    operations[unit].semantic_name = CugeoGeometryCudfBytes {
                        data: b"fortnight".as_ptr(),
                        size: 9,
                    };
                    operation_names[unit] = b"fortnight";
                }
                "duplicate parameter names" => {
                    let mut parameters = 0;
                    for (i, operation) in operations.iter_mut().enumerate() {
                        if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL
                            && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32
                            && matches!(operation.value_bits, 41 | 42)
                        {
                            parameters += 1;
                            operation.operation_kind = CUGEO_GEOMETRY_CUDF_OP_PARAMETER;
                            operation.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER;
                            operation.value_valid = 0;
                            operation.value_bits = 0;
                            operation.semantic_name = CugeoGeometryCudfBytes {
                                data: b"value".as_ptr(),
                                size: 5,
                            };
                            operation_names[i] = b"value";
                            semantics[operation.semantic_offset as usize].tag = CUGEO_GEOMETRY_CUDF_OP_PARAMETER;
                        }
                    }
                    assert_eq!(parameters, 2);
                }
                _ => unreachable!(),
            }
            let mut descriptor = records.descriptor();
            descriptor.operations = operations.as_ptr();
            descriptor.semantics = semantics.as_ptr();
            if corruption == "DateTrunc unit" {
                assert_eq!(
                    validate_program_metadata(
                        &descriptor,
                        CugeoGeometryCudfProgramMetadata {
                            stages: records.stages(),
                            stage_inputs: records.stage_inputs(),
                            boundaries: records.boundaries(),
                            fields: records.fields(),
                            field_names: &records.field_name_bytes(),
                            operations: &operations,
                            references: records.references(),
                            semantic_names: &operation_names,
                            semantic_details: &records.operation_detail_bytes(),
                            semantics: &semantics,
                            semantic_text0: &records.semantic_text0_bytes(),
                            semantic_text1: &records.semantic_text1_bytes(),
                            demands: records.demands(),
                        }
                    )
                    .unwrap_err()
                    .code() as i32,
                    CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH
                );
            }
            let structural = if corruption == "none" {
                CUGEO_GEOMETRY_CUDF_SUCCESS
            } else {
                CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH
            };
            let mut report = program_info(0xa5);
            diag = diagnostic();
            let status = native.compile(
                &descriptor,
                &build.complete_backend_digest,
                &mut report,
                &mut diag,
            );
            assert_eq!(
                status,
                structural,
                "descriptor Transform={with_transform}, {corruption}: {}",
                diagnostic_text(&diag)
            );
            let expected = if structural == CUGEO_GEOMETRY_CUDF_SUCCESS && with_transform {
                CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
            } else {
                structural
            };
            let mut program = ptr::NonNull::<CugeoGeometryCudfProgram>::dangling().as_ptr();
            diag = diagnostic();
            let status = native.compile_public(
                b"cugeo_geometry_cudf_program_compile_records\0",
                context,
                &descriptor,
                &mut program,
                &mut diag,
            );
            eprintln!("Transform={with_transform}, {corruption}: descriptor={structural}, operational={status}: {}", diagnostic_text(&diag));
            assert_eq!(
                status,
                expected,
                "operational Transform={with_transform}, {corruption}: {}",
                diagnostic_text(&diag)
            );
            if expected == CUGEO_GEOMETRY_CUDF_SUCCESS {
                assert!(!program.is_null());
                native.release_program(program);
            } else {
                assert!(
                    program.is_null(),
                    "Transform={with_transform}, {corruption}"
                );
                assert_eq!(diag.status, expected);
            }
            if corruption != "none" {
                let reason = if corruption == "DateTrunc unit" {
                    "DateTrunc"
                } else {
                    "duplicate program parameter name"
                };
                assert!(
                    diagnostic_text(&diag).contains(reason),
                    "{}",
                    diagnostic_text(&diag)
                );
            }
        }
    }

    let field_plan = plan_file_query(
        "SELECT target, ST_Transform(ST_GeomFromWKB(geom),3857) FROM data",
        &config,
        &Source,
        build.complete_backend_digest,
    )
    .unwrap();
    let field_records = field_plan.descriptor();
    let transform = field_records
        .operation_name_bytes()
        .iter()
        .position(|name| *name == b"spatial:transform")
        .unwrap();
    let field = field_records
        .operations()
        .iter()
        .find(|op| {
            op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_FIELD
                && field_records.fields().iter().any(|field| {
                    u64::from(field.field_id) == op.input0 && field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32
                })
        })
        .unwrap();
    let mut references = field_records.references().to_vec();
    let target = field_records.operations()[transform].reference_offset as usize + 1;
    let literal = references[target].id;
    for reference in &mut references {
        if reference.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE && reference.id == field.subject_id {
            reference.id = literal;
        }
    }
    references[target].id = field.subject_id;
    let mut descriptor = field_records.descriptor();
    descriptor.references = references.as_ptr();
    info = program_info(0xa5);
    diag = diagnostic();
    assert_eq!(
        native.compile(
            &descriptor,
            &build.complete_backend_digest,
            &mut info,
            &mut diag
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let mut program = ptr::NonNull::<CugeoGeometryCudfProgram>::dangling().as_ptr();
    diag = diagnostic();
    assert_eq!(
        native.compile_public(
            b"cugeo_geometry_cudf_program_compile_records\0",
            context,
            &descriptor,
            &mut program,
            &mut diag
        ),
        CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
    );
    assert!(program.is_null());
    assert!(
        diagnostic_text(&diag).contains("ST_Transform target must be an Int32 literal or NULL"),
        "{}",
        diagnostic_text(&diag)
    );

    let null_plan = plan_file_query(
        "SELECT ST_Transform(ST_GeomFromWKB(geom),NULL) FROM data",
        &config,
        &Source,
        build.complete_backend_digest,
    )
    .unwrap();
    assert!(!null_plan
        .descriptor()
        .operation_name_bytes()
        .contains(&b"spatial:transform".as_slice()));
    let mut program = ptr::null_mut();
    diag = diagnostic();
    assert_eq!(
        native.compile_public(
            b"cugeo_geometry_cudf_program_compile_records\0",
            context,
            &null_plan.descriptor().descriptor(),
            &mut program,
            &mut diag
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "{}",
        diagnostic_text(&diag)
    );
    assert!(!program.is_null());
    native.release_program(program);
    native.release_context(context);
}
