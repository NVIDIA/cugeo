// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod buffer;
#[path = "../../src/data/c_abi/build_component_schemas.rs"]
mod build_component_schemas;
mod layout;
mod normalized_fields;

use crate::stage_programs::{assert_normalized_record_digest, one_operation_stages};
use cugeo_geometry_execution::{
    data::{c_abi::*, DataVersion, RowDomainOwner},
    engine::{EngineBuilder, EngineJoin},
    planning::physical::{
        capability::{CapabilityLimits, ImplementationIdentity},
        lower,
    },
};
use cugeo_geometry_plan::{
    catalog::Operation, BindingOutcome, CompilerLimits, Family, Field, FieldId, InputSchema,
    NullConversion, PairPolicy, PropertyState, ResultContract, SchemaSnapshot, SemanticEnvironment,
    Shape, TimeUnit, ValueType,
};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, mem::size_of, path::Path, ptr};

fn span(bytes: &[u8]) -> CugeoGeometryCudfBytes {
    CugeoGeometryCudfBytes {
        data: if bytes.is_empty() {
            ptr::null()
        } else {
            bytes.as_ptr()
        },
        size: bytes.len() as u64,
    }
}

fn identity(value: u64) -> CugeoGeometryCudfIdentity {
    CugeoGeometryCudfIdentity::new(0xfeed, value)
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(DIGITS[(byte >> 4) as usize] as char);
        output.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    output
}

fn contract_identity() -> CugeoGeometryCudfResultContractIdentity {
    CugeoGeometryCudfResultContractIdentity {
        algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
        result_contract: CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [2; 32] },
    }
}

fn all_valid() -> CugeoGeometryCudfValidityDesc {
    CugeoGeometryCudfValidityDesc {
        encoding: CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID,
        data: ptr::null(),
        byte_length: 0,
        bit_offset: 0,
        ..CugeoGeometryCudfValidityDesc::new()
    }
}

fn typed_digest<T: serde::Serialize>(
    domain: &'static str,
    value: &T,
) -> CugeoGeometryCudfDigest256 {
    #[derive(serde::Serialize)]
    struct Envelope<'a, T> {
        domain: &'static str,
        value: &'a T,
    }
    let encoded = serde_json::to_vec(&Envelope { domain, value }).unwrap();
    CugeoGeometryCudfDigest256 {
        bytes: Sha256::digest(encoded).into(),
    }
}

/// `plan`'s records as a stage program with one operation per stage
/// (PROJECT stages, then RESULT), whether or not Select executes it: the
/// record validation under test does not depend on what each stage owns.
fn owned_for_plan(plan: &cugeo_geometry_plan::CanonicalPlan) -> CugeoGeometryCudfOwnedProgramDesc {
    one_operation_stages(
        &lower(plan, &abi_hostile_identity(plan)).unwrap(),
        plan,
        CugeoGeometryCudfDigest256 { bytes: [9; 32] },
    )
    .unwrap()
}

fn abi_hostile_identity(plan: &cugeo_geometry_plan::CanonicalPlan) -> ImplementationIdentity {
    ImplementationIdentity::try_new(
        "abi-hostile",
        "records",
        1,
        "33".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("hostile.rs".into(), "44".repeat(32))]),
        CapabilityLimits::default(),
    )
    .unwrap()
}

#[test]
fn binary_wkb_decode_has_exact_program_types_and_semantics() {
    let schema = SchemaSnapshot {
        version: "binary-wkb-abi-test:1".into(),
        inputs: vec![InputSchema {
            name: "source".into(),
            fields: vec![Field {
                id: FieldId(7),
                name: "geom_wkb".into(),
                value_type: ValueType::binary(true),
            }],
            shape: Shape::Relation,
            row_domain: "source-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let source = builder.read("source").unwrap();
    let source_field = builder.source_field(&source, FieldId(7)).unwrap();
    let bytes = builder.field(&source_field).unwrap();
    let geometry = builder.call(Operation::GeomFromWkb, &[&bytes]).unwrap();
    let projected = builder.project(&source, &[("geom", &geometry)]).unwrap();
    let BindingOutcome::Bound { plan, .. } = builder.bind(&projected).unwrap() else {
        panic!("binary WKB plan must bind")
    };

    let owned = owned_for_plan(&plan);
    assert!(owned.fields().iter().any(|field| {
        field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY
            && field.nullable == 1
            && field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL
    }));
    assert!(owned.fields().iter().any(|field| {
        field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
            && field.nullable == 1
            && field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR
    }));
    let operation_names = owned.operation_name_bytes();
    let operation_details = owned.operation_detail_bytes();
    let (operation, detail) = owned
        .operations()
        .iter()
        .zip(operation_names)
        .zip(operation_details)
        .find_map(|((operation, name), detail)| {
            (name == b"spatial:geom_from_wkb").then_some((operation, detail))
        })
        .expect("explicit WKB decode operation");
    assert_eq!(operation.semantic_kind, CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL);
    assert_eq!(operation.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY);
    assert_eq!(operation.nullable, 1);
    assert_eq!(operation.input0, 1);
    assert_eq!(detail, b"binary_wkb");
}

fn validate_owned_records(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    boundaries: &[CugeoGeometryCudfProgramBoundary],
    fields: &[CugeoGeometryCudfProgramField],
    operations: &[CugeoGeometryCudfProgramOperation],
    semantics: &[CugeoGeometryCudfSemanticRecord],
) -> Result<(), CAbiError> {
    validate_owned_records_with_references(
        owned,
        boundaries,
        fields,
        operations,
        owned.references(),
        semantics,
    )
}

fn validate_owned_records_with_references(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    boundaries: &[CugeoGeometryCudfProgramBoundary],
    fields: &[CugeoGeometryCudfProgramField],
    operations: &[CugeoGeometryCudfProgramOperation],
    references: &[CugeoGeometryCudfProgramReference],
    semantics: &[CugeoGeometryCudfSemanticRecord],
) -> Result<(), CAbiError> {
    let text0 = owned.semantic_text0_bytes();
    let text1 = owned.semantic_text1_bytes();
    validate_owned_records_with_semantic_text(
        owned, boundaries, fields, operations, references, semantics, &text0, &text1,
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_owned_records_with_semantic_text(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    boundaries: &[CugeoGeometryCudfProgramBoundary],
    fields: &[CugeoGeometryCudfProgramField],
    operations: &[CugeoGeometryCudfProgramOperation],
    references: &[CugeoGeometryCudfProgramReference],
    semantics: &[CugeoGeometryCudfSemanticRecord],
    text0: &[&[u8]],
    text1: &[&[u8]],
) -> Result<(), CAbiError> {
    let mut desc = owned.descriptor();
    desc.boundaries = boundaries.as_ptr();
    desc.fields = if fields.is_empty() {
        ptr::null()
    } else {
        fields.as_ptr()
    };
    desc.operations = operations.as_ptr();
    desc.references = if references.is_empty() {
        ptr::null()
    } else {
        references.as_ptr()
    };
    desc.reference_count = references.len() as u64;
    desc.semantics = semantics.as_ptr();
    let field_names = owned.field_name_bytes();
    let operation_names = owned.operation_name_bytes();
    let operation_details = owned.operation_detail_bytes();
    validate_program_metadata(
        &desc,
        CugeoGeometryCudfProgramMetadata {
            stages: owned.stages(),
            stage_inputs: owned.stage_inputs(),
            boundaries,
            fields,
            field_names: &field_names,
            operations,
            references,
            semantic_names: &operation_names,
            semantic_details: &operation_details,
            semantics,
            semantic_text0: text0,
            semantic_text1: text1,
            demands: owned.demands(),
        },
    )
}

fn validate_test_program(
    desc: &CugeoGeometryCudfProgramDesc,
    stages: &[CugeoGeometryCudfProgramStage],
    boundaries: &[CugeoGeometryCudfProgramBoundary],
    operations: &[CugeoGeometryCudfProgramOperation],
    semantic_names: &[&[u8]],
    semantic_details: &[&[u8]],
) -> Result<(), CAbiError> {
    let mut stages = stages.to_vec();
    let mut stage_inputs = Vec::new();
    for stage in &mut stages {
        stage.input_offset = stage_inputs.len() as u64;
        if stage.input_count == 1 && stage.stage_id > 0 {
            stage_inputs.push(stage.stage_id - 1);
        }
    }
    let mut semantic_records = Vec::new();
    let empty = span(b"");
    let make_record = |kind, tag, arguments| CugeoGeometryCudfSemanticRecord {
        kind,
        tag,
        flags: 0,
        arguments,
        text0: empty,
        text1: empty,
        ..CugeoGeometryCudfSemanticRecord::new()
    };
    let mut boundaries = boundaries.to_vec();
    let mut operations = operations.to_vec();
    let mut record_text0 = Vec::<Vec<u8>>::new();
    let mut record_text1 = Vec::<Vec<u8>>::new();
    for (boundary, operation) in boundaries.iter_mut().zip(&mut operations) {
        boundary.semantic_offset = semantic_records.len() as u64;
        let mut domain = [0; 8];
        domain[..3].copy_from_slice(&[boundary.domain0, boundary.domain1, boundary.domain2]);
        semantic_records.push(make_record(
            CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN,
            match boundary.domain_kind {
                CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR => CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR,
                CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS => CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
                _ => CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS,
            },
            domain,
        ));
        record_text0.push(Vec::new());
        record_text1.push(Vec::new());
        if boundary.domain_kind == CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS {
            semantic_records.push(make_record(
                CUGEO_GEOMETRY_CUDF_RECORD_ROW_IDENTITY,
                CUGEO_GEOMETRY_CUDF_ROW_UNIT,
                [0; 8],
            ));
            record_text0.push(Vec::new());
            record_text1.push(Vec::new());
        }
        boundary.semantic_count = semantic_records.len() as u64 - boundary.semantic_offset;
        if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT && operation.input0 == 0 {
            operation.input0 = u64::from(CUGEO_GEOMETRY_CUDF_REF_RELATION);
        }
        operation.semantic_offset = semantic_records.len() as u64;
        let mut capability = [0; 8];
        let is_relation_result = operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT
            && operation.input0 == u64::from(CUGEO_GEOMETRY_CUDF_REF_RELATION);
        let (domain, ordering, row) = match operation.operation_kind {
            CUGEO_GEOMETRY_CUDF_OP_UNIT => (2, 1, 3),
            _ if is_relation_result => (2, 2, 5),
            _ => (1, 1, 1),
        };
        capability[0] = domain;
        capability[1] = ordering;
        capability[2] = row;
        capability[4] = if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_UNIT {
            6
        } else {
            5
        };
        capability[5] = 1;
        capability[6] = 1
            | (1 << 8)
            | (if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT {
                1
            } else {
                2
            } << 16);
        let (input_values, output_values) = match operation.operation_kind {
            CUGEO_GEOMETRY_CUDF_OP_LITERAL => (0_u32, 1_u32),
            CUGEO_GEOMETRY_CUDF_OP_RESULT if !is_relation_result => (1, 1),
            _ => (0, 0),
        };
        capability[7] = (u64::from(input_values) << 32) | u64::from(output_values);
        semantic_records.push(make_record(
            CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY,
            operation.operation_kind,
            capability,
        ));
        record_text0.push(Vec::new());
        record_text1.push(Vec::new());
        for (kind, count) in [
            (CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, input_values),
            (CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, output_values),
        ] {
            for ordinal in 0..count {
                let mut value = [0; 8];
                value[0] = u64::from(ordinal);
                value[1] = u64::from(if operation.logical_type == 0 {
                    CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                } else {
                    operation.logical_type
                });
                value[2] = u64::from(if operation.logical_type == 0 {
                    1
                } else {
                    operation.nullable
                });
                value[3] = u64::from(CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA);
                value[4] = u64::from(CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);
                value[5] = u64::from(operation.decimal_precision as u32);
                value[6] = u64::from(operation.decimal_scale as u32);
                value[7] = u64::from(operation.time_unit)
                    | (u64::from(operation.timestamp_adjusted_to_utc) << 32);
                semantic_records.push(make_record(kind, 2, value));
                let digest = if operation.logical_type == 0 {
                    typed_digest("spatial-execution/value-type", &ValueType::float64(true))
                } else {
                    operation.type_digest
                };
                record_text0.push(hex(&digest.bytes).into_bytes());
                record_text1.push(Vec::new());
            }
        }
        if operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_RESULT {
            let mut result = [0; 8];
            result[0] = u64::from(if is_relation_result {
                CUGEO_GEOMETRY_CUDF_SHAPE_RELATION
            } else {
                CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR
            });
            semantic_records.push(make_record(CUGEO_GEOMETRY_CUDF_RECORD_RESULT, 1, result));
            record_text0.push(b"bag".to_vec());
            record_text1.push(b"unspecified".to_vec());
            if !is_relation_result {
                semantic_records.push(make_record(
                    CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN,
                    CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR,
                    [0; 8],
                ));
                record_text0.push(Vec::new());
                record_text1.push(Vec::new());
                semantic_records.push(make_record(
                    CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION,
                    CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE,
                    [0; 8],
                ));
                record_text0.push(Vec::new());
                record_text1.push(Vec::new());
            }
        }
        operation.semantic_count = semantic_records.len() as u64 - operation.semantic_offset;
    }
    for ((record, text0), text1) in semantic_records
        .iter_mut()
        .zip(&record_text0)
        .zip(&record_text1)
    {
        record.text0 = span(text0);
        record.text1 = span(text1);
    }
    let mut desc = *desc;
    desc.stages = stages.as_ptr();
    desc.stage_input_count = stage_inputs.len() as u64;
    desc.stage_inputs = if stage_inputs.is_empty() {
        ptr::null()
    } else {
        stage_inputs.as_ptr()
    };
    desc.boundaries = boundaries.as_ptr();
    desc.operations = operations.as_ptr();
    desc.semantic_count = semantic_records.len() as u64;
    desc.semantics = semantic_records.as_ptr();
    let text0 = record_text0.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let text1 = record_text1.iter().map(Vec::as_slice).collect::<Vec<_>>();
    validate_program_metadata(
        &desc,
        CugeoGeometryCudfProgramMetadata {
            stages: &stages,
            stage_inputs: &stage_inputs,
            boundaries: &boundaries,
            fields: &[],
            field_names: &[],
            operations: &operations,
            references: &[],
            semantic_names,
            semantic_details,
            semantics: &semantic_records,
            semantic_text0: &text0,
            semantic_text1: &text1,
            demands: &[],
        },
    )
}

fn host_column(field_id: u32, name: &[u8], values: &[i64]) -> CugeoGeometryCudfColumnDesc {
    CugeoGeometryCudfColumnDesc {
        field_id,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: typed_digest("spatial-execution/value-type", &ValueType::int64(false)),
        nullable: 0,
        residency: CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        field_name: span(name),
        row_count: values.len() as u64,
        values: values.as_ptr().cast(),
        values_bytes: std::mem::size_of_val(values) as u64,
        text_offsets: ptr::null(),
        text_offsets_bytes: 0,
        text_chars: ptr::null(),
        text_chars_bytes: 0,
        validity: all_valid(),
        column_version: identity(u64::from(field_id) * 2 + 1),
        column_owner: identity(u64::from(field_id) * 2 + 2),
        storage_owner: ptr::null_mut(),
        cuda: ptr::null(),
        ..CugeoGeometryCudfColumnDesc::new()
    }
}

fn table<'a>(
    input: &'a [u8],
    domain: &'a [u8],
    rows: u64,
    columns: &'a [CugeoGeometryCudfColumnDesc],
) -> CugeoGeometryCudfTableDesc {
    CugeoGeometryCudfTableDesc {
        input_id: span(input),
        row_domain_name: span(domain),
        row_count: rows,
        column_count: columns.len() as u64,
        columns: if columns.is_empty() {
            ptr::null()
        } else {
            columns.as_ptr()
        },
        table_version: identity(20),
        table_owner: identity(21),
        row_domain_version: identity(22),
        row_domain_owner: identity(23),
        ..CugeoGeometryCudfTableDesc::new()
    }
}

#[test]
fn zero_column_nonzero_row_tables_are_valid() {
    let desc = table(b"input", b"rows", 17, &[]);
    validate_table_metadata(&desc, &[], b"input", b"rows", &[], &[]).unwrap();
}

#[test]
fn duplicate_names_are_preserved_but_duplicate_field_ids_are_rejected() {
    let values = [10i64, 20];
    let columns = [
        host_column(7, b"same", &values),
        host_column(8, b"same", &values),
    ];
    let desc = table(b"input", b"rows", 2, &columns);
    validate_table_metadata(
        &desc,
        &columns,
        b"input",
        b"rows",
        &[b"same", b"same"],
        &[None, None],
    )
    .unwrap();

    let duplicate = [
        host_column(7, b"same", &values),
        host_column(7, b"same", &values),
    ];
    let duplicate_desc = table(b"input", b"rows", 2, &duplicate);
    let error = validate_table_metadata(
        &duplicate_desc,
        &duplicate,
        b"input",
        b"rows",
        &[b"same", b"same"],
        &[None, None],
    )
    .unwrap_err();
    assert_eq!(error.code(), CugeoGeometryCudfStatusCode::DuplicateField);

    let empty_names = [host_column(9, b"", &values), host_column(10, b"", &values)];
    let empty_desc = table(b"input", b"rows", 2, &empty_names);
    validate_table_metadata(
        &empty_desc,
        &empty_names,
        b"input",
        b"rows",
        &[b"", b""],
        &[None, None],
    )
    .unwrap();

    let mut invalid_empty = [host_column(11, b"", &values)];
    invalid_empty[0].field_name.data = ptr::dangling();
    let invalid_empty_desc = table(b"input", b"rows", 2, &invalid_empty);
    assert_eq!(
        validate_table_metadata(
            &invalid_empty_desc,
            &invalid_empty,
            b"input",
            b"rows",
            &[b""],
            &[None],
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::LengthMismatch
    );
}

#[test]
fn hostile_sizes_versions_enums_booleans_and_reserved_fields_fail_closed() {
    let values = [1i64];
    let mut columns = [host_column(1, b"field", &values)];
    let mut desc = table(b"input", b"rows", 1, &columns);

    desc.struct_size = 99;
    assert_eq!(
        validate_table_metadata(&desc, &columns, b"input", b"rows", &[b"field"], &[None])
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );

    desc.struct_size = size_of::<CugeoGeometryCudfTableDesc>() as u32;
    desc.reserved[0] = 1;
    assert_eq!(
        validate_table_metadata(&desc, &columns, b"input", b"rows", &[b"field"], &[None])
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::ReservedNonzero
    );
    desc.reserved = [0; 4];
    columns[0].nullable = 2;
    assert_eq!(
        validate_table_metadata(&desc, &columns, b"input", b"rows", &[b"field"], &[None])
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::NullabilityMismatch
    );
    columns[0].nullable = 0;
    columns[0].logical_type = 99;
    assert_eq!(
        validate_table_metadata(&desc, &columns, b"input", b"rows", &[b"field"], &[None])
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::TypeMismatch
    );

    let oversized = vec![b'x'; CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize + 1];
    let oversized_desc = table(&oversized, b"rows", 1, &columns);
    assert_eq!(
        validate_table_metadata(
            &oversized_desc,
            &columns,
            &oversized,
            b"rows",
            &[b"field"],
            &[None],
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::LimitExceeded
    );
}

static FIELD: &[u8] = b"field";

/// A host text (`binary` false) or Binary column `FIELD` of one row whose offsets
/// are `offsets`, `width` bytes each, over `chars`.
fn offsets_column(
    binary: bool,
    width: u32,
    offsets: &[u8],
    chars: &[u8],
) -> CugeoGeometryCudfColumnDesc {
    let value_type = if binary {
        ValueType::binary(false)
    } else {
        ValueType::text(false)
    };
    CugeoGeometryCudfColumnDesc {
        field_id: 1,
        logical_type: if binary {
            CUGEO_GEOMETRY_CUDF_TYPE_BINARY
        } else {
            CUGEO_GEOMETRY_CUDF_TYPE_TEXT
        },
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: typed_digest("spatial-execution/value-type", &value_type),
        nullable: 0,
        residency: CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST,
        layout: if binary {
            CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL
        } else {
            CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT
        },
        field_name: span(FIELD),
        row_count: 1,
        text_offset_width: width,
        text_offsets: offsets.as_ptr().cast(),
        text_offsets_bytes: offsets.len() as u64,
        text_chars: chars.as_ptr(),
        text_chars_bytes: chars.len() as u64,
        validity: all_valid(),
        column_version: identity(3),
        column_owner: identity(4),
        ..CugeoGeometryCudfColumnDesc::new()
    }
}

/// `cugeo_geometry_cudf_column_desc.text_offset_width` (api.h): 4 or 8 for Text, Numeric
/// and Binary, sizing text_offsets, and 0 for fixed-width columns; other
/// widths are TYPE_MISMATCH, offsets not aligned to the width are
/// INVALID_ARGUMENT for host and CUDA columns alike, and Int32 offsets address at most 2^31 - 1 bytes. The
/// native validator's cases are in table_validation_test.cpp.
#[test]
fn text_and_binary_offsets_are_int32_or_int64() {
    #[repr(align(8))]
    struct Aligned([u8; 24]);
    let chars = b"abc";
    let narrow: Vec<u8> = [0i32, 3].iter().flat_map(|v| v.to_ne_bytes()).collect();
    let wide: Vec<u8> = [0i64, 3].iter().flat_map(|v| v.to_ne_bytes()).collect();
    let unaligned = Aligned([0; 24]);
    let cuda = CugeoGeometryCudfCudaAccess {
        device_ordinal: 0,
        producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_READY,
        cuda_context: 1,
        context_identity: identity(30),
        ..CugeoGeometryCudfCudaAccess::new()
    };
    let check_in = |mut column: CugeoGeometryCudfColumnDesc, residency| {
        let access = (residency == CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA).then_some(&cuda);
        if let Some(access) = access {
            column.residency = residency;
            column.cuda = access;
            column.storage_owner = ptr::dangling_mut();
        }
        let columns = [column];
        validate_table_metadata(
            &table(b"input", b"rows", 1, &columns),
            &columns,
            b"input",
            b"rows",
            &[FIELD],
            &[access],
        )
        .map_err(|error| error.code())
    };
    let check = |column| check_in(column, CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST);
    for binary in [false, true] {
        assert_eq!(check(offsets_column(binary, 4, &narrow, chars)), Ok(()));
        assert_eq!(check(offsets_column(binary, 8, &wide, chars)), Ok(()));
        for width in [0, 2, 16] {
            assert_eq!(
                check(offsets_column(binary, width, &wide, chars)),
                Err(CugeoGeometryCudfStatusCode::TypeMismatch),
                "binary {binary} width {width}"
            );
        }
        // The extent follows the declared width.
        assert_eq!(
            check(offsets_column(binary, 8, &narrow, chars)),
            Err(CugeoGeometryCudfStatusCode::LengthMismatch)
        );
        assert_eq!(
            check(offsets_column(binary, 4, &wide, chars)),
            Err(CugeoGeometryCudfStatusCode::LengthMismatch)
        );
        for residency in [
            CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST,
            CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA,
        ] {
            let check = |column| check_in(column, residency);
            for shift in [1, 4] {
                let offsets = &unaligned.0[shift..shift + 16];
                assert_eq!(
                    check(offsets_column(binary, 8, offsets, chars)),
                    Err(CugeoGeometryCudfStatusCode::InvalidArgument),
                    "binary {binary} residency {residency} Int64 offsets {shift} bytes past alignment"
                );
            }
            assert_eq!(
                check(offsets_column(binary, 4, &unaligned.0[2..10], chars)),
                Err(CugeoGeometryCudfStatusCode::InvalidArgument)
            );
            assert_eq!(
                check(offsets_column(binary, 4, &unaligned.0[4..12], chars)),
                Ok(())
            );
        }
        let mut past = offsets_column(binary, 4, &narrow, chars);
        past.text_chars_bytes = i32::MAX as u64 + 1;
        assert_eq!(check(past), Err(CugeoGeometryCudfStatusCode::LimitExceeded));
        let mut addressed = offsets_column(binary, 8, &wide, chars);
        addressed.text_chars_bytes = i32::MAX as u64 + 1;
        assert_eq!(check(addressed), Ok(()));
    }
    let values = [1i64];
    let mut fixed = host_column(1, FIELD, &values);
    fixed.text_offset_width = 4;
    assert_eq!(check(fixed), Err(CugeoGeometryCudfStatusCode::TypeMismatch));
}

#[test]
fn checked_extents_row_admission_and_null_combinations_are_enforced() {
    let desc = table(b"input", b"rows", CUGEO_GEOMETRY_CUDF_MAX_ROWS + 1, &[]);
    assert_eq!(
        validate_table_metadata(&desc, &[], b"input", b"rows", &[], &[])
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::LimitExceeded
    );

    let values = [1i64];
    let mut columns = [host_column(1, b"field", &values)];
    columns[0].values = ptr::null();
    let desc = table(b"input", b"rows", 1, &columns);
    assert_eq!(
        validate_table_metadata(&desc, &columns, b"input", b"rows", &[b"field"], &[None])
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::LengthMismatch
    );

    let mut null_columns = [host_column(1, b"field", &values)];
    let mut null_array = table(b"input", b"rows", 1, &null_columns);
    null_array.columns = ptr::null();
    assert_eq!(
        validate_table_metadata(
            &null_array,
            &null_columns,
            b"input",
            b"rows",
            &[b"field"],
            &[None]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::LengthMismatch
    );

    null_columns[0].row_count = u64::MAX;
    null_columns[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    let overflow = table(b"input", b"rows", u64::MAX, &null_columns);
    assert_eq!(
        validate_table_metadata(
            &overflow,
            &null_columns,
            b"input",
            b"rows",
            &[b"field"],
            &[None]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::LimitExceeded
    );
}

#[test]
fn validity_and_cuda_metadata_are_checked_without_pointer_access() {
    let values = [1i64, 2];
    let validity = [1u8];
    let mut columns = [host_column(1, b"field", &values)];
    columns[0].nullable = 1;
    columns[0].type_digest = typed_digest("spatial-execution/value-type", &ValueType::int64(true));
    columns[0].validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW;
    columns[0].validity.data = validity.as_ptr().cast();
    columns[0].validity.byte_length = 1;
    let desc = table(b"input", b"rows", 2, &columns);
    assert_eq!(
        validate_table_metadata(&desc, &columns, b"input", b"rows", &[b"field"], &[None])
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::LengthMismatch
    );

    columns[0].validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
    columns[0].validity.bit_offset = u64::MAX;
    assert_eq!(
        validate_table_metadata(&desc, &columns, b"input", b"rows", &[b"field"], &[None])
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::LimitExceeded
    );

    let mut cuda = CugeoGeometryCudfCudaAccess {
        device_ordinal: 0,
        producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_READY,
        cuda_context: 1,
        producer_handle: 0,
        context_identity: identity(30),
        producer_identity: CugeoGeometryCudfIdentity::ZERO,
        ..CugeoGeometryCudfCudaAccess::new()
    };
    columns[0] = host_column(1, b"field", &values);
    columns[0].residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    columns[0].cuda = &cuda;
    let desc = table(b"input", b"rows", 2, &columns);
    assert_eq!(
        validate_table_metadata(
            &desc,
            &columns,
            b"input",
            b"rows",
            &[b"field"],
            &[Some(&cuda)]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ResidencyMismatch
    );
    columns[0].storage_owner = ptr::dangling_mut();
    validate_table_metadata(
        &desc,
        &columns,
        b"input",
        b"rows",
        &[b"field"],
        &[Some(&cuda)],
    )
    .unwrap();
    cuda.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM;
    assert_eq!(
        validate_table_metadata(
            &desc,
            &columns,
            b"input",
            b"rows",
            &[b"field"],
            &[Some(&cuda)]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProducerMismatch
    );

    // api.h cugeo_geometry_cudf_cuda_access: a CUDA_STREAM producer names an explicit
    // stream; the legacy default stream, 0 or CU_STREAM_LEGACY (0x1), is
    // CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH.
    cuda.producer_identity = identity(31);
    cuda.producer_handle = 0x2000;
    validate_table_metadata(
        &desc,
        &columns,
        b"input",
        b"rows",
        &[b"field"],
        &[Some(&cuda)],
    )
    .unwrap();
    for legacy in [0, 0x1] {
        cuda.producer_handle = legacy;
        assert_eq!(
            validate_table_metadata(
                &desc,
                &columns,
                b"input",
                b"rows",
                &[b"field"],
                &[Some(&cuda)]
            )
            .unwrap_err()
            .code(),
            CugeoGeometryCudfStatusCode::ProducerMismatch,
            "producer stream {legacy:#x}"
        );
    }
}

#[test]
fn cuda_consumer_rejects_null_and_per_thread_streams() {
    let consumer = CugeoGeometryCudfCudaConsumer {
        device_ordinal: 0,
        cuda_context: 0x1000,
        consumer_stream: 0x2000,
        context_identity: identity(30),
        ..CugeoGeometryCudfCudaConsumer::new()
    };
    validate_cuda_consumer_metadata(&consumer).unwrap();
    // api.h cugeo_geometry_cudf_cuda_consumer: CU_STREAM_LEGACY (0x1) is a valid consumer
    // stream of cugeo_geometry_cudf_result_export_arrow_device.
    validate_cuda_consumer_metadata(&CugeoGeometryCudfCudaConsumer {
        consumer_stream: 0x1,
        ..consumer
    })
    .unwrap();
    // 0 and CU_STREAM_PER_THREAD (0x2) are CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT at both
    // consumer sites.
    for default_stream in [0, 0x2] {
        let candidate = CugeoGeometryCudfCudaConsumer {
            consumer_stream: default_stream,
            ..consumer
        };
        assert_eq!(
            validate_cuda_consumer_metadata(&candidate)
                .unwrap_err()
                .code(),
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "consumer stream {default_stream:#x}"
        );
    }
}

#[test]
fn digest_and_process_identity_vectors_are_stable_and_non_authoritative() {
    assert_eq!(
        digest256_from_lower_hex(&"00".repeat(32)).unwrap().bytes,
        [0; 32]
    );
    assert_eq!(
        digest256_from_lower_hex(&"ff".repeat(32)).unwrap().bytes,
        [0xff; 32]
    );
    assert!(digest256_from_lower_hex(&"AA".repeat(32)).is_err());
    assert!(digest256_from_lower_hex("abc").is_err());
    let result_contract = ResultContract {
        shape: Shape::Relation,
        fields: Vec::new(),
        scalar_type: None,
        multiplicity: "bag".into(),
        order: "unspecified".into(),
        restoration: None,
    };
    let contract_digest = |contract: &ResultContract| result_contract_digest(contract).unwrap();
    let digest = contract_digest(&result_contract);
    assert_eq!(contract_digest(&result_contract.clone()), digest);
    for changed in [
        ResultContract {
            shape: Shape::Vector,
            ..result_contract.clone()
        },
        ResultContract {
            fields: vec![Field {
                id: FieldId(1),
                name: "value".into(),
                value_type: ValueType::int64(false),
            }],
            ..result_contract.clone()
        },
        ResultContract {
            scalar_type: Some(ValueType::int64(false)),
            ..result_contract.clone()
        },
        ResultContract {
            multiplicity: "set".into(),
            ..result_contract.clone()
        },
        ResultContract {
            order: "ordered".into(),
            ..result_contract.clone()
        },
        ResultContract {
            restoration: Some("restore".into()),
            ..result_contract.clone()
        },
    ] {
        assert_ne!(contract_digest(&changed), digest, "{changed:?}");
    }

    let owner = RowDomainOwner::try_new("abi-rows").unwrap();
    let owner_identity = identity_from_owner(owner.identity()).unwrap();
    assert_eq!(
        owner_identity,
        identity_from_owner(owner.identity()).unwrap()
    );
    assert!(!owner_identity.is_zero());
    let version = DataVersion::fresh().unwrap();
    assert_ne!(owner_identity, identity_from_version(version).unwrap());

    let mut info = CugeoGeometryCudfResultInfo {
        shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        residency: CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST,
        row_count: 0,
        column_count: 0,
        contract: contract_identity(),
        result_version: identity(40),
        result_owner: identity(41),
        row_domain_version: identity(42),
        row_domain_owner: identity(43),
        retained_device_bytes: 0,
        retained_host_bytes: 0,
        ..CugeoGeometryCudfResultInfo::new()
    };
    validate_result_info_metadata(&info).unwrap();
    info.contract.result_contract = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
    assert_eq!(
        validate_result_info_metadata(&info).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
    info.contract = contract_identity();
    info.contract.physical_program_seal = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
    assert_eq!(
        validate_result_info_metadata(&info).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
}

#[test]
fn executable_context_and_build_identity_fail_closed() {
    assert_eq!(CugeoGeometryCudfStatusCode::NotOperational as i32, 22);
    let name = b"libcudf";
    let version = b"26.08.0";
    let mut components = std::array::from_fn::<_, 10, _>(|index| CugeoGeometryCudfBuildComponent {
        component_kind: index as u32 + CUGEO_GEOMETRY_CUDF_BUILD_LIBCUDF,
        name: span(name),
        version: span(version),
        identity: CugeoGeometryCudfDigest256 {
            bytes: [index as u8 + 1; 32],
        },
        ..CugeoGeometryCudfBuildComponent::new()
    });
    let names = [name.as_slice(); 10];
    let mut versions = [version.as_slice(); 10];
    versions[6..10].copy_from_slice(&build_component_schemas::BUILD_COMPONENT_SCHEMA_IDENTITIES);
    for (component, bytes) in components.iter_mut().zip(versions) {
        component.version = span(bytes);
    }
    let mut build = CugeoGeometryCudfBuildIdentityInfo {
        contract_digest: *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
        component_count: 10,
        components: components.as_ptr(),
        complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [9; 32] },
        ..CugeoGeometryCudfBuildIdentityInfo::new()
    };
    validate_build_identity_metadata(&build, &components, &names, &versions).unwrap();
    for index in 0..build.contract_digest.len() {
        build.contract_digest[index] ^= 1;
        assert_eq!(
            validate_build_identity_metadata(&build, &components, &names, &versions)
                .unwrap_err()
                .code(),
            CugeoGeometryCudfStatusCode::ContractMismatch
        );
        build.contract_digest[index] ^= 1;
    }
    build.contract_digest.fill(0);
    assert_eq!(
        validate_build_identity_metadata(&build, &components, &names, &versions)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
    build.contract_digest = *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST;
    // Ten build inputs (descriptor-only) or twelve with the loaded-SDK
    // records (native); nothing in between.
    build.component_count = CUGEO_GEOMETRY_CUDF_BUILD_SOURCE_CLOSURE + 1;
    assert_eq!(
        validate_build_identity_metadata(&build, &components, &names, &versions)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::LimitExceeded
    );
    build.component_count = 10;
    components[0].component_kind = 0;
    assert_eq!(
        validate_build_identity_metadata(&build, &components, &names, &versions)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );
    components[0].component_kind = CUGEO_GEOMETRY_CUDF_BUILD_LIBCUDF;
    components.swap(0, 1);
    assert_eq!(
        validate_build_identity_metadata(&build, &components, &names, &versions)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );
    components.swap(0, 1);
    build.complete_backend_digest.bytes = [0; 32];
    assert_eq!(
        validate_build_identity_metadata(&build, &components, &names, &versions)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );

    let provider = b"cuda-cpp";
    let profile = b"spatial-v1";
    let mut context = CugeoGeometryCudfContextDesc {
        device_ordinal: 0,
        pinned_host_policy: CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE,
        process_id: u64::from(std::process::id()),
        maximum_rows: CUGEO_GEOMETRY_CUDF_MAX_ROWS,
        input_device_bytes: 1,
        spatial_device_bytes: 2,
        relational_device_bytes: 3,
        export_device_bytes: 4,
        composite_device_bytes: 10,
        pinned_host_bytes: 0,
        device_memory_limit_bytes: 0,
        spatial_provider: span(provider),
        spatial_profile: span(profile),
        spatial_qualification_digest: CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [2; 32] },
        device_allocator: ptr::null(),
        host_allocator: ptr::null(),
        ..CugeoGeometryCudfContextDesc::new()
    };
    validate_context_desc_metadata(&context, provider, profile).unwrap();
    context.process_id += 1;
    assert_eq!(
        validate_context_desc_metadata(&context, provider, profile)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::ContextMismatch
    );
    context.process_id -= 1;
    context.device_memory_limit_bytes =
        u64::from(CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES) - 1;
    assert_eq!(
        validate_context_desc_metadata(&context, provider, profile)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );
    context.device_memory_limit_bytes =
        u64::from(CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES);
    validate_context_desc_metadata(&context, provider, profile).unwrap();
    context.device_memory_limit_bytes = 0;
    context.pinned_host_bytes = 1;
    assert_eq!(
        validate_context_desc_metadata(&context, provider, profile)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
}

#[test]
fn fixed_program_records_reject_ranges_enums_reserved_and_zero_digests() {
    let operation = CugeoGeometryCudfProgramOperation {
        stage_id: 0,
        operation_index: 0,
        operation_kind: CUGEO_GEOMETRY_CUDF_OP_UNIT,
        flags: 0,
        semantic_kind: CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE,
        logical_type: 0,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        nullable: 0,
        value_valid: 0,
        value_bits: 0,
        semantic_name: span(&[]),
        semantic_detail: span(&[]),
        semantic_digest: CugeoGeometryCudfDigest256 { bytes: [8; 32] },
        subject_id: 0,
        input0: 0,
        input1: 0,
        input2: 0,
        reference_offset: 0,
        reference_count: 0,
        semantic_offset: 0,
        semantic_count: 0,
        ..CugeoGeometryCudfProgramOperation::new()
    };
    let mut result_operation = operation;
    result_operation.stage_id = 1;
    result_operation.operation_kind = CUGEO_GEOMETRY_CUDF_OP_RESULT;
    result_operation.input0 = u64::from(CUGEO_GEOMETRY_CUDF_REF_RELATION);
    let mut operations = [operation, result_operation];
    let boundary = CugeoGeometryCudfProgramBoundary {
        boundary_id: 0,
        domain_kind: CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS,
        residency: CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA,
        ordering: CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
        domain0: 0,
        domain1: 0,
        domain2: 0,
        field_offset: 0,
        field_count: 0,
        semantic_offset: 0,
        semantic_count: 0,
        domain_digest: CugeoGeometryCudfDigest256 { bytes: [7; 32] },
        ..CugeoGeometryCudfProgramBoundary::new()
    };
    let mut result_boundary = boundary;
    result_boundary.boundary_id = 1;
    result_boundary.ordering = CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT;
    let boundaries = [boundary, result_boundary];
    let stage = CugeoGeometryCudfProgramStage {
        stage_id: 0,
        output_boundary_id: 0,
        input_offset: 0,
        input_count: 0,
        operation_offset: 0,
        operation_count: 1,
        implementation: CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
        output_kind: CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS,
        flags: 0,
        ..CugeoGeometryCudfProgramStage::new()
    };
    let mut result_stage = stage;
    result_stage.implementation = CUGEO_GEOMETRY_CUDF_IMPL_RESULT;
    result_stage.output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT;
    result_stage.stage_id = 1;
    result_stage.output_boundary_id = 1;
    result_stage.input_count = 1;
    result_stage.operation_offset = 1;
    let stages = [stage, result_stage];
    let mut desc = CugeoGeometryCudfProgramDesc {
        contract_digest: *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,

        stage_count: 2,
        stages: stages.as_ptr(),
        stage_input_count: 0,
        stage_inputs: ptr::null(),
        boundary_count: 2,
        boundaries: boundaries.as_ptr(),
        field_count: 0,
        fields: ptr::null(),
        operation_count: 2,
        operations: operations.as_ptr(),
        reference_count: 0,
        references: ptr::null(),
        semantic_count: 0,
        semantics: ptr::null(),
        canonical_plan_digest: CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        declaration_digest: CugeoGeometryCudfDigest256 { bytes: [2; 32] },
        physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [4; 32] },
        result_contract_digest: CugeoGeometryCudfDigest256 { bytes: [5; 32] },
        required_backend_digest: CugeoGeometryCudfDigest256 { bytes: [6; 32] },
        ..CugeoGeometryCudfProgramDesc::new()
    };
    validate_test_program(
        &desc,
        &stages,
        &boundaries,
        &operations,
        &[b"", b""],
        &[b"", b""],
    )
    .unwrap();
    // Stage flags: CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED only, never on the RESULT stage
    // (native program_validation_test checks the same records).
    for (index, flags, refused) in [
        (0, CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED << 1, true),
        (1, CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED, true),
        (0, CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED, false),
    ] {
        let mut flagged = stages;
        flagged[index].flags = flags;
        let outcome = validate_test_program(
            &desc,
            &flagged,
            &boundaries,
            &operations,
            &[b"", b""],
            &[b"", b""],
        );
        if refused {
            let error = outcome.unwrap_err();
            assert_eq!(
                error.code(),
                CugeoGeometryCudfStatusCode::InvalidArgument,
                "{error}"
            );
            assert!(error.to_string().contains("stage flags"), "{error}");
        } else {
            outcome.unwrap();
        }
    }
    desc.contract_digest[0] ^= 1;
    assert_eq!(
        validate_test_program(
            &desc,
            &stages,
            &boundaries,
            &operations,
            &[b"", b""],
            &[b"", b""]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
    desc.contract_digest = *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST;
    operations[0].operation_kind = 99;
    desc.operations = operations.as_ptr();
    assert_eq!(
        validate_test_program(
            &desc,
            &stages,
            &boundaries,
            &operations,
            &[b"", b""],
            &[b"", b""]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );
    operations[0].operation_kind = CUGEO_GEOMETRY_CUDF_OP_UNIT;
    operations[0].reference_count = 1;
    desc.operations = operations.as_ptr();
    assert_eq!(
        validate_test_program(
            &desc,
            &stages,
            &boundaries,
            &operations,
            &[b"", b""],
            &[b"", b""]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::LengthMismatch
    );
    operations[0].reference_count = 0;
    desc.operations = operations.as_ptr();
    desc.required_backend_digest.bytes = [0; 32];
    assert_eq!(
        validate_test_program(
            &desc,
            &stages,
            &boundaries,
            &operations,
            &[b"", b""],
            &[b"", b""]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
    desc.required_backend_digest.bytes = [6; 32];
    operations[0].semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
    assert_eq!(
        validate_test_program(
            &desc,
            &stages,
            &boundaries,
            &operations,
            &[b"", b""],
            &[b"", b""]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::TypeMismatch
    );

    let large = vec![b'x'; CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize / 2 + 1];
    assert_eq!(
        validate_test_program(
            &desc,
            &stages,
            &boundaries,
            &operations,
            &[large.as_slice(), large.as_slice()],
            &[b"", b""]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::LimitExceeded
    );
}

#[test]
fn float8_average_records_name_one_of_the_two_summation_modes() {
    let digest = [b'a'; 64];
    let mut record = CugeoGeometryCudfSemanticRecord {
        kind: CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE,
        tag: 1,
        flags: 0,
        arguments: [
            0,
            u64::from(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64),
            u64::from(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64),
            0,
            CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_FLOAT8_FINITE_OVERFLOW,
            1,
            1,
            0,
        ],
        text0: span(&digest),
        text1: span(&digest),
        ..CugeoGeometryCudfSemanticRecord::new()
    };
    for mode in [
        CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8,
        CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8,
    ] {
        record.arguments[3] = mode;
        validate_semantic_record_metadata(&record, &digest, &digest).unwrap();
    }
    for mode in [
        0,
        CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_NUMERIC_DIVISION,
        CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_INTERVAL_MICROSECOND_DIVISION,
        CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8 + 1,
    ] {
        record.arguments[3] = mode;
        assert_eq!(
            validate_semantic_record_metadata(&record, &digest, &digest)
                .unwrap_err()
                .code(),
            CugeoGeometryCudfStatusCode::InvalidArgument
        );
    }
    // Either mode keeps the float8 finite-overflow contract.
    record.arguments[3] = CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8;
    record.arguments[4] = CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_ARBITRARY_PRECISION;
    assert!(validate_semantic_record_metadata(&record, &digest, &digest).is_err());
}

#[test]
fn chunk_stream_headers_declare_their_replay_by_construction() {
    unsafe extern "C" fn next(
        _: *mut std::ffi::c_void,
        _: *mut *mut CugeoGeometryCudfTable,
        _: *mut u64,
        _: *mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        CUGEO_GEOMETRY_CUDF_SUCCESS
    }
    unsafe extern "C" fn rewind(
        _: *mut std::ffi::c_void,
        _: *mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        CUGEO_GEOMETRY_CUDF_SUCCESS
    }
    let state = std::ptr::null_mut();
    let forward = CugeoGeometryCudfTableChunkStream::from_producer(
        1,
        48,
        7,
        state,
        next,
        CugeoGeometryCudfChunkReplay::ForwardOnly,
    );
    assert_eq!(
        forward.struct_size as usize,
        size_of::<CugeoGeometryCudfTableChunkStream>()
    );

    assert_eq!(
        forward.replay,
        CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY
    );
    assert!(forward.rewind.is_none() && forward.next.is_some());
    assert_eq!(
        (
            forward.input_ordinal,
            forward.total_rows,
            forward.first_source_row
        ),
        (1, 48, 7)
    );
    assert!(forward.reserved0 == 0 && forward.reserved == [0; 4]);
    let rewindable = CugeoGeometryCudfTableChunkStream::from_producer(
        0,
        48,
        0,
        state,
        next,
        CugeoGeometryCudfChunkReplay::Rewindable(rewind),
    );
    assert_eq!(
        rewindable.replay,
        CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE
    );
    assert!(rewindable.rewind.is_some());
}

#[test]
fn semantic_records_reject_unknown_tags_reserved_words_and_hostile_spans() {
    let text = b"";
    let mut record = CugeoGeometryCudfSemanticRecord {
        kind: CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN,
        tag: CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS,
        flags: 0,
        arguments: [0; 8],
        text0: span(text),
        text1: span(b""),
        ..CugeoGeometryCudfSemanticRecord::new()
    };
    validate_semantic_record_metadata(&record, text, b"").unwrap();
    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD + 1;
    assert_eq!(
        validate_semantic_record_metadata(&record, text, b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );
    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN;
    record.reserved[1] = 1;
    assert_eq!(
        validate_semantic_record_metadata(&record, text, b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::ReservedNonzero
    );
    record.reserved[1] = 0;
    record.text0.size = u64::MAX;
    assert_eq!(
        validate_semantic_record_metadata(&record, text, b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::LimitExceeded
    );

    record.text0 = span(b"");
    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY;
    record.tag = CUGEO_GEOMETRY_CUDF_OP_UNIT;
    record.arguments = [2, 1, 3, 0, 6, 1, 1 | (1 << 8) | (2 << 16), 0];
    validate_semantic_record_metadata(&record, b"", b"").unwrap();
    record.arguments[6] |= 1 << 24;
    assert_eq!(
        validate_semantic_record_metadata(&record, b"", b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );

    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_ROW_INDEX;
    record.tag = CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT;
    record.arguments = [CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED32, 8, 8, 1, 1, 0, 0, 0];
    assert_eq!(
        validate_semantic_record_metadata(&record, b"", b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );

    record.arguments = [CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED32, 8, 9, 0, 1, 0, 0, 0];
    assert_eq!(
        validate_semantic_record_metadata(&record, b"", b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );

    let pairing = b"external-pairing";
    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND;
    record.tag = CUGEO_GEOMETRY_CUDF_REQUIREMENT_SUBJECT;
    record.arguments = [4, 1, 0, 0, 0, 0, 0, 0];
    record.text0 = span(pairing);
    assert_eq!(
        validate_semantic_record_metadata(&record, pairing, b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );

    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT;
    record.tag = 1;
    record.arguments = [0, 0, 0, 1, 1, 0, 0, 0];
    record.text0 = span(b"");
    let profile_digest = cugeo_geometry_plan::catalog::Profile::Postgis
        .digest()
        .to_string();
    record.text1 = span(profile_digest.as_bytes());
    validate_semantic_record_metadata(&record, b"", profile_digest.as_bytes()).unwrap();
    for invalid in [
        "".to_string(),
        "a".repeat(64),
        "A".repeat(64),
        "profile".to_string(),
    ] {
        record.text1 = span(invalid.as_bytes());
        assert_eq!(
            validate_semantic_record_metadata(&record, b"", invalid.as_bytes())
                .unwrap_err()
                .code(),
            CugeoGeometryCudfStatusCode::InvalidArgument
        );
    }
    record.text1 = span(profile_digest.as_bytes());
    record.arguments[2] = 1;
    assert_eq!(
        validate_semantic_record_metadata(&record, b"", profile_digest.as_bytes())
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );
    record.arguments[2] = 0;
    record.arguments[1] = CUGEO_GEOMETRY_CUDF_SIDE_LEFT;
    assert_eq!(
        validate_semantic_record_metadata(&record, b"", profile_digest.as_bytes())
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );

    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_RESULT;
    record.tag = 1;
    record.arguments = [
        u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    record.text0 = span(b"");
    record.text1 = span(b"");
    assert_eq!(
        validate_semantic_record_metadata(&record, b"", b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );

    let decimal_digest = hex(&typed_digest(
        "spatial-execution/value-type",
        &ValueType::decimal(15, 5, false),
    )
    .bytes)
    .into_bytes();
    record.kind = CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT;
    record.tag = 2;
    record.arguments = [
        0,
        u64::from(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL),
        0,
        u64::from(CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA),
        u64::from(CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH),
        15,
        5,
        u64::from(CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE)
            | (u64::from(CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE) << 32),
    ];
    record.text0 = span(&decimal_digest);
    validate_semantic_record_metadata(&record, &decimal_digest, b"").unwrap();
    record.arguments[6] = 2;
    assert_eq!(
        validate_semantic_record_metadata(&record, &decimal_digest, b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );

    let timestamp_digest = hex(&typed_digest(
        "spatial-execution/value-type",
        &ValueType::timestamp(TimeUnit::Millisecond, false),
    )
    .bytes)
    .into_bytes();
    record.arguments[1] = u64::from(CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP);
    record.arguments[5] = 0;
    record.arguments[6] = 0;
    record.arguments[7] = u64::from(CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND)
        | (u64::from(CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE) << 32);
    record.text0 = span(&timestamp_digest);
    validate_semantic_record_metadata(&record, &timestamp_digest, b"").unwrap();
    record.arguments[7] = u64::from(CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND)
        | (u64::from(CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE) << 32);
    assert_eq!(
        validate_semantic_record_metadata(&record, &timestamp_digest, b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
}

#[test]
fn sealed_physical_program_emits_self_validating_fixed_records() {
    let schema = SchemaSnapshot::default();
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let unit = builder.unit().unwrap();
    let plan = match builder.bind(&unit).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        outcome => panic!("unit fixture must bind: {outcome:#?}"),
    };
    let implementation_identity = ImplementationIdentity::try_new(
        "abi-test",
        "fixed-records",
        1,
        "11".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("fixture.rs".into(), "22".repeat(32))]),
        CapabilityLimits::default(),
    )
    .unwrap();
    let program = lower(&plan, &implementation_identity).unwrap();
    let owned = one_operation_stages(
        &program,
        &plan,
        CugeoGeometryCudfDigest256 { bytes: [9; 32] },
    )
    .unwrap();
    let descriptor = owned.descriptor();
    assert_normalized_record_digest(&owned);
    let original_digest = owned.normalized_record_digest();
    let fields = owned.fields().to_vec();
    let mut operations = owned.operations().to_vec();
    {
        operations[0].decimal_precision ^= 15;
        assert_ne!(
            owned
                .normalized_record_digest_for_records(&fields, &operations)
                .unwrap(),
            original_digest
        );
        operations[0].decimal_precision ^= 15;
        operations[0].decimal_scale ^= 5;
        assert_ne!(
            owned
                .normalized_record_digest_for_records(&fields, &operations)
                .unwrap(),
            original_digest
        );
        operations[0].decimal_scale ^= 5;
        operations[0].time_unit ^= CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
        assert_ne!(
            owned
                .normalized_record_digest_for_records(&fields, &operations)
                .unwrap(),
            original_digest
        );
        operations[0].time_unit ^= CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
        operations[0].timestamp_adjusted_to_utc ^= CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
        assert_ne!(
            owned
                .normalized_record_digest_for_records(&fields, &operations)
                .unwrap(),
            original_digest
        );
        operations[0].timestamp_adjusted_to_utc ^= CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
        operations[0].type_digest.bytes[0] ^= 1;
        assert_ne!(
            owned
                .normalized_record_digest_for_records(&fields, &operations)
                .unwrap(),
            original_digest
        );
        operations[0].type_digest.bytes[0] ^= 1;
    }
    assert_eq!(
        owned
            .normalized_record_digest_for_records(&fields, &operations)
            .unwrap(),
        original_digest
    );
    assert_eq!(
        descriptor.contract_digest,
        *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
    );
    assert_eq!(
        descriptor.contract_digest,
        *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
    );
    assert_eq!(
        descriptor.contract_digest,
        *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
    );
    assert_eq!(
        owned.operations().len(),
        program.selected_capabilities().len()
    );
    assert!(owned.operations().iter().all(|operation| !operation
        .semantic_digest
        .bytes
        .iter()
        .all(|byte| *byte == 0)));
    assert!(!owned.semantics().is_empty());
    let mut swapped_boundaries = owned.boundaries().to_vec();
    assert!(swapped_boundaries.len() >= 2);
    let first_offset = swapped_boundaries[0].semantic_offset;
    swapped_boundaries[0].semantic_offset = swapped_boundaries[1].semantic_offset;
    swapped_boundaries[1].semantic_offset = first_offset;
    let mut swapped_desc = descriptor;
    swapped_desc.boundaries = swapped_boundaries.as_ptr();
    let field_names = owned.field_name_bytes();
    let operation_names = owned.operation_name_bytes();
    let operation_details = owned.operation_detail_bytes();
    let semantic_text0 = owned.semantic_text0_bytes();
    let semantic_text1 = owned.semantic_text1_bytes();
    assert_eq!(
        validate_program_metadata(
            &swapped_desc,
            CugeoGeometryCudfProgramMetadata {
                stages: owned.stages(),
                stage_inputs: owned.stage_inputs(),
                boundaries: &swapped_boundaries,
                fields: owned.fields(),
                field_names: &field_names,
                operations: owned.operations(),
                references: owned.references(),
                semantic_names: &operation_names,
                semantic_details: &operation_details,
                semantics: owned.semantics(),
                semantic_text0: &semantic_text0,
                semantic_text1: &semantic_text1,
                demands: owned.demands(),
            }
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
    let mut hostile_inputs = owned.stage_inputs().to_vec();
    assert!(!hostile_inputs.is_empty());
    hostile_inputs[0] = u32::MAX;
    let mut hostile_desc = descriptor;
    hostile_desc.stage_inputs = hostile_inputs.as_ptr();
    assert_eq!(
        validate_program_metadata(
            &hostile_desc,
            CugeoGeometryCudfProgramMetadata {
                stages: owned.stages(),
                stage_inputs: &hostile_inputs,
                boundaries: owned.boundaries(),
                fields: owned.fields(),
                field_names: &field_names,
                operations: owned.operations(),
                references: owned.references(),
                semantic_names: &operation_names,
                semantic_details: &operation_details,
                semantics: owned.semantics(),
                semantic_text0: &semantic_text0,
                semantic_text1: &semantic_text1,
                demands: owned.demands(),
            }
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
    let mut info = CugeoGeometryCudfProgramInfo {
        contract_digest: *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
        operation_count: descriptor.operation_count,
        reference_count: descriptor.reference_count,
        program_identity: identity(42),
        physical_program_seal: descriptor.physical_program_seal,
        result_contract_digest: descriptor.result_contract_digest,
        bound_backend_digest: descriptor.required_backend_digest,
        normalized_record_digest: owned.normalized_record_digest(),
        ..CugeoGeometryCudfProgramInfo::new()
    };
    owned
        .verify_native_program_info(&info, &program, &plan)
        .unwrap();
    info.normalized_record_digest.bytes[0] ^= 1;
    assert_eq!(
        owned
            .verify_native_program_info(&info, &program, &plan)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
}

#[test]
fn read_geometry_per_value_digest_is_restored_to_source_field_ids() {
    let mut source_geometry = ValueType::geometry([Family::Point], true);
    let cugeo_geometry_plan::DataType::Geometry(geometry) = &mut source_geometry.data else {
        unreachable!()
    };
    geometry.properties[0].value = PropertyState::PerValue(FieldId(2));
    geometry.properties[1].value = PropertyState::PerValue(FieldId(1));
    let schema = SchemaSnapshot {
        version: "abi-read-property-remap:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![
                Field {
                    id: FieldId(1),
                    name: "geometry".into(),
                    value_type: source_geometry.clone(),
                },
                Field {
                    id: FieldId(2),
                    name: "property".into(),
                    value_type: ValueType::int32(true),
                },
            ],
            shape: Shape::Relation,
            row_domain: "rows".into(),
            active_geometry: Some(FieldId(1)),
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let input = builder.read("input").unwrap();
    let plan = match builder.bind(&input).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("geometry Read fixture must bind: {other:#?}"),
    };
    let owned = owned_for_plan(&plan);
    validate_owned_records(
        &owned,
        owned.boundaries(),
        owned.fields(),
        owned.operations(),
        owned.semantics(),
    )
    .unwrap();
    let (read_index, read) = owned
        .operations()
        .iter()
        .enumerate()
        .find(|(_, operation)| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ)
        .map(|(index, operation)| (index, *operation))
        .unwrap();
    let capability = owned.semantics()[read.semantic_offset as usize];
    let header = read.semantic_offset as usize
        + 1
        + (capability.arguments[7] >> 32) as usize
        + capability.arguments[7] as u32 as usize;
    let geometry_mapping = owned.semantics()[header + 1..]
        .iter()
        .take(owned.semantics()[header].arguments[1] as usize)
        .find(|record| record.arguments[1] == 1)
        .unwrap();
    let emitted = CugeoGeometryCudfDigest256 {
        bytes: geometry_mapping.arguments[3..7]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap(),
    };
    let expected = typed_digest("spatial-execution/value-type", &source_geometry);
    assert_eq!(emitted, expected);
    let boundary = owned.boundaries()[read_index];
    let output_geometry = &owned.fields()[boundary.field_offset as usize];
    assert_ne!(output_geometry.field_id, 1);
    assert_ne!(output_geometry.type_digest, expected);
}

#[test]
fn pair_domain_presence_and_policy_are_cross_validated() {
    let input_schema = |name: &str, field_id| InputSchema {
        name: name.into(),
        fields: vec![Field {
            id: FieldId(field_id),
            name: "value".into(),
            value_type: ValueType::int64(field_id == 2),
        }],
        shape: Shape::Vector,
        row_domain: format!("{name}-rows"),
        active_geometry: None,
        host: None,
    };
    let schema = SchemaSnapshot {
        version: "abi-pairs:1".into(),
        inputs: vec![input_schema("left", 1), input_schema("right", 2)],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let left = builder.read("left").unwrap();
    let right = builder.read("right").unwrap();
    let left_source = builder.source_field(&left, FieldId(1)).unwrap();
    let right_source = builder.source_field(&right, FieldId(2)).unwrap();
    let left_value = builder.field(&left_source).unwrap();
    let right_value = builder.field(&right_source).unwrap();
    let equal = builder
        .call(Operation::Equal, &[&left_value, &right_value])
        .unwrap();
    let plan = match builder
        .bind_pairs(
            &left,
            &right,
            &equal,
            PairPolicy::Positional,
            NullConversion::Preserve,
        )
        .unwrap()
    {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("pair fixture must bind: {other:#?}"),
    };
    let owned = owned_for_plan(&plan);
    validate_owned_records(
        &owned,
        owned.boundaries(),
        owned.fields(),
        owned.operations(),
        owned.semantics(),
    )
    .unwrap();
    let mut reversed_builder = EngineBuilder::new(&schema, &environment, &limits);
    let reversed_left = reversed_builder.read("left").unwrap();
    let reversed_right = reversed_builder.read("right").unwrap();
    let reversed_left_source = reversed_builder
        .source_field(&reversed_left, FieldId(1))
        .unwrap();
    let reversed_right_source = reversed_builder
        .source_field(&reversed_right, FieldId(2))
        .unwrap();
    let reversed_left_value = reversed_builder.field(&reversed_left_source).unwrap();
    let reversed_right_value = reversed_builder.field(&reversed_right_source).unwrap();
    let reversed_equal = reversed_builder
        .call(
            Operation::Equal,
            &[&reversed_right_value, &reversed_left_value],
        )
        .unwrap();
    let reversed_plan = match reversed_builder
        .bind_pairs(
            &reversed_left,
            &reversed_right,
            &reversed_equal,
            PairPolicy::Positional,
            NullConversion::Preserve,
        )
        .unwrap()
    {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("reversed pair fixture must bind: {other:#?}"),
    };
    let reversed_owned = owned_for_plan(&reversed_plan);
    assert_normalized_record_digest(&reversed_owned);
    normalized_fields::assert_digest_covers_every_normalized_field(&reversed_owned);
    validate_owned_records(
        &reversed_owned,
        reversed_owned.boundaries(),
        reversed_owned.fields(),
        reversed_owned.operations(),
        reversed_owned.semantics(),
    )
    .unwrap();
    let boundary_index = owned
        .boundaries()
        .iter()
        .position(|boundary| {
            owned.semantics()[boundary.semantic_offset as usize].tag
                == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR
        })
        .unwrap();
    let boundary = owned.boundaries()[boundary_index];
    let domain = boundary.semantic_offset as usize;
    let policy = domain + 1;
    let operation_index = |kind| {
        owned
            .operations()
            .iter()
            .position(|operation| operation.operation_kind == kind)
            .unwrap()
    };
    let operation_record = |operation_index: usize, kind| {
        let operation = owned.operations()[operation_index];
        let start = operation.semantic_offset as usize;
        let end = start + operation.semantic_count as usize;
        owned.semantics()[start..end]
            .iter()
            .position(|record| record.kind == kind)
            .map(|offset| start + offset)
            .unwrap()
    };
    let result = operation_index(CUGEO_GEOMETRY_CUDF_OP_RESULT);
    let requirement = operation_index(CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION);
    let call = operation_index(CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL);
    let result_start = owned.operations()[result].semantic_offset as usize;
    let result_inputs = (owned.semantics()[result_start].arguments[7] >> 32) as usize;
    let result_output = result_start + 1 + result_inputs;
    let null_conversion = operation_record(result, CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION);

    assert_eq!(owned.semantics()[result_start + 1].arguments[2], 1);
    assert_eq!(owned.semantics()[result_output].arguments[2], 1);
    let mut semantics = owned.semantics().to_vec();
    let nonnull_boolean = typed_digest("spatial-execution/value-type", &ValueType::boolean(false));
    let nonnull_boolean_hex = hex(&nonnull_boolean.bytes).into_bytes();
    semantics[result_output].arguments[2] = 0;
    semantics[result_output].text0 = span(&nonnull_boolean_hex);
    let mut text0 = owned.semantic_text0_bytes();
    text0[result_output] = &nonnull_boolean_hex;
    let text1 = owned.semantic_text1_bytes();
    assert_eq!(
        validate_owned_records_with_semantic_text(
            &owned,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            owned.references(),
            &semantics,
            &text0,
            &text1,
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );

    let mut false_semantics = owned.semantics().to_vec();
    false_semantics[result_start].arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED;
    false_semantics[null_conversion].tag = CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_FALSE;
    false_semantics[result_output].arguments[2] = 0;
    false_semantics[result_output].text0 = span(&nonnull_boolean_hex);
    let mut false_text0 = owned.semantic_text0_bytes();
    false_text0[result_output] = &nonnull_boolean_hex;
    validate_owned_records_with_semantic_text(
        &owned,
        owned.boundaries(),
        owned.fields(),
        owned.operations(),
        owned.references(),
        &false_semantics,
        &false_text0,
        &text1,
    )
    .unwrap();
    semantics = false_semantics.clone();
    semantics[result_output].arguments[2] = 1;
    semantics[result_output].text0 = owned.semantics()[result_output].text0;
    assert_eq!(
        validate_owned_records(
            &owned,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            &semantics
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
    semantics = false_semantics;
    let nullable_int64 = typed_digest("spatial-execution/value-type", &ValueType::int64(true));
    let nullable_int64_hex = hex(&nullable_int64.bytes).into_bytes();
    let nonnull_int64 = typed_digest("spatial-execution/value-type", &ValueType::int64(false));
    let nonnull_int64_hex = hex(&nonnull_int64.bytes).into_bytes();
    semantics[result_start + 1].arguments[1] = u64::from(CUGEO_GEOMETRY_CUDF_TYPE_INT64);
    semantics[result_start + 1].text0 = span(&nullable_int64_hex);
    semantics[result_output].arguments[1] = u64::from(CUGEO_GEOMETRY_CUDF_TYPE_INT64);
    semantics[result_output].text0 = span(&nonnull_int64_hex);
    let mut int64_text0 = false_text0;
    int64_text0[result_start + 1] = &nullable_int64_hex;
    int64_text0[result_output] = &nonnull_int64_hex;
    assert_eq!(
        validate_owned_records_with_semantic_text(
            &owned,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            owned.references(),
            &semantics,
            &int64_text0,
            &text1,
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );

    semantics = owned.semantics().to_vec();
    semantics[domain].arguments[0] = 0;
    semantics[domain].arguments[2] = 0;
    assert_eq!(
        validate_owned_records(
            &owned,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            &semantics
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );

    semantics = owned.semantics().to_vec();
    semantics[policy].tag = CUGEO_GEOMETRY_CUDF_PAIR_SCALAR_BROADCAST;
    semantics[policy].arguments[0] = CUGEO_GEOMETRY_CUDF_SIDE_LEFT;
    assert_eq!(
        validate_owned_records(
            &owned,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            &semantics
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );

    semantics[domain].arguments[0] = 0;
    semantics[domain].arguments[2] = 0;
    validate_owned_records(
        &owned,
        owned.boundaries(),
        owned.fields(),
        owned.operations(),
        &semantics,
    )
    .unwrap();
    semantics[policy].arguments[0] = (1 << 32) | CUGEO_GEOMETRY_CUDF_SIDE_LEFT;
    assert_eq!(
        validate_owned_records(
            &owned,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            &semantics
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );

    let requirement_record = operation_record(requirement, CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT);
    let requirement_operation = owned.operations()[requirement];
    let requirement_start = requirement_operation.semantic_offset as usize;
    let requirement_subject = owned.semantics()
        [requirement_start..requirement_start + requirement_operation.semantic_count as usize]
        .iter()
        .position(|record| {
            record.kind == CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND
                && record.tag == CUGEO_GEOMETRY_CUDF_REQUIREMENT_SUBJECT
        })
        .map(|offset| requirement_start + offset)
        .unwrap();
    for subject_kind in [1, 2] {
        semantics = owned.semantics().to_vec();
        semantics[requirement_subject].arguments[0] = subject_kind;
        assert_eq!(
            validate_owned_records(
                &owned,
                owned.boundaries(),
                owned.fields(),
                owned.operations(),
                &semantics
            )
            .unwrap_err()
            .code(),
            CugeoGeometryCudfStatusCode::ProgramMismatch
        );
    }
    let requirement_domain = operation_record(requirement, CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN);
    semantics = owned.semantics().to_vec();
    semantics[requirement_subject].arguments[1] =
        owned.semantics()[requirement_domain].arguments[1];
    assert_eq!(
        validate_owned_records(
            &owned,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            &semantics
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );

    let pairing = b"forged-pairing";
    semantics = owned.semantics().to_vec();
    semantics[requirement_subject].arguments[0] = 4;
    semantics[requirement_subject].arguments[1] = 0;
    semantics[requirement_subject].text0 = span(pairing);
    let mut text0 = owned.semantic_text0_bytes();
    text0[requirement_subject] = pairing;
    let text1 = owned.semantic_text1_bytes();
    assert_eq!(
        validate_owned_records_with_semantic_text(
            &owned,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            owned.references(),
            &semantics,
            &text0,
            &text1,
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );

    semantics = owned.semantics().to_vec();
    semantics[requirement_record].arguments[6] = 1;
    semantics[requirement_record].arguments[7] = owned.operations()[call].subject_id;
    assert_eq!(
        validate_owned_records(
            &owned,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            &semantics
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );

    semantics = owned.semantics().to_vec();
    semantics[requirement_record].arguments[6] = 1;
    semantics[requirement_record].arguments[7] = owned.operations()[call].subject_id;
    semantics[requirement_subject].arguments[0] = 2;
    semantics[requirement_subject].arguments[1] = owned.operations()[call].subject_id ^ 1;
    assert_eq!(
        validate_owned_records(
            &owned,
            owned.boundaries(),
            owned.fields(),
            owned.operations(),
            &semantics
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
}

#[test]
fn reversed_spatial_call_and_guard_dependency_sets_are_admitted() {
    let schema = SchemaSnapshot {
        version: "abi-spatial-order:1".into(),
        inputs: vec![
            InputSchema {
                name: "points".into(),
                fields: vec![Field {
                    id: FieldId(10),
                    name: "geom".into(),
                    value_type: ValueType::geometry([Family::Point], true),
                }],
                shape: Shape::Relation,
                row_domain: "point-rows".into(),
                active_geometry: Some(FieldId(10)),
                host: None,
            },
            InputSchema {
                name: "zones".into(),
                fields: vec![Field {
                    id: FieldId(20),
                    name: "geom".into(),
                    value_type: ValueType::geometry([Family::Polygon], true),
                }],
                shape: Shape::Relation,
                row_domain: "zone-rows".into(),
                active_geometry: Some(FieldId(20)),
                host: None,
            },
        ],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let points = builder.read("points").unwrap();
    let zones = builder.read("zones").unwrap();
    let point_source = builder.source_field(&points, FieldId(10)).unwrap();
    let zone_source = builder.source_field(&zones, FieldId(20)).unwrap();
    let point = builder.field(&point_source).unwrap();
    let zone = builder.field(&zone_source).unwrap();
    let reversed = builder
        .call(Operation::Intersects, &[&zone, &point])
        .unwrap();
    let joined = builder
        .join(&zones, &points, EngineJoin::Left, &reversed)
        .unwrap();
    let plan = match builder.bind(&joined).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("reversed spatial fixture must bind: {other:#?}"),
    };
    let owned = owned_for_plan(&plan);
    assert_normalized_record_digest(&owned);
    normalized_fields::assert_digest_covers_every_normalized_field(&owned);
    {
        let operations = owned.operations().to_vec();
        let digest = |fields: &[CugeoGeometryCudfProgramField]| {
            owned
                .normalized_record_digest_for_records(fields, &operations)
                .unwrap()
        };
        let mut fields = owned.fields().to_vec();
        let index = fields
            .iter()
            .position(|field| field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR)
            .expect("the fixture has an EWKB geometry field");
        for layout in [
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB,
        ] {
            fields[index].layout = layout;
            fields[index].srid = 0;
            let without = digest(&fields);
            fields[index].srid = 4326;
            let with = digest(&fields);
            fields[index].srid = 3857;
            assert!(
                without != with && with != digest(&fields),
                "layout {layout}"
            );
        }
    }
    validate_owned_records(
        &owned,
        owned.boundaries(),
        owned.fields(),
        owned.operations(),
        owned.semantics(),
    )
    .unwrap();
}

#[test]
fn wide_project_dependency_validation_remains_bounded() {
    const WIDTH: usize = 128;
    let schema = SchemaSnapshot {
        version: "abi-wide-project:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![Field {
                id: FieldId(1),
                name: "value".into(),
                value_type: ValueType::int64(false),
            }],
            shape: Shape::Relation,
            row_domain: "rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let input = builder.read("input").unwrap();
    let source = builder.source_field(&input, FieldId(1)).unwrap();
    let value = builder.field(&source).unwrap();
    let names = (0..WIDTH)
        .map(|index| format!("value_{index}"))
        .collect::<Vec<_>>();
    let expressions = names
        .iter()
        .map(|name| (name.as_str(), &value))
        .collect::<Vec<_>>();
    let root = builder.project(&input, &expressions).unwrap();
    let plan = match builder.bind(&root).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("wide Project fixture must bind: {other:#?}"),
    };
    let owned = owned_for_plan(&plan);
    validate_owned_records(
        &owned,
        owned.boundaries(),
        owned.fields(),
        owned.operations(),
        owned.semantics(),
    )
    .unwrap();

    let project = owned
        .operations()
        .iter()
        .find(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_PROJECT)
        .unwrap();
    assert_eq!(project.reference_count as usize, WIDTH);
}

#[test]
fn literal_records_preserve_float_bits_and_reject_invalid_boolean_payloads() {
    let make_operation = |stage_id, operation_kind| CugeoGeometryCudfProgramOperation {
        stage_id,
        operation_index: 0,
        operation_kind,
        flags: 0,
        semantic_kind: if operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL {
            CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL
        } else {
            CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE
        },
        logical_type: if operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL {
            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
        } else {
            0
        },
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: if operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL {
            typed_digest("spatial-execution/value-type", &ValueType::float64(true))
        } else {
            CugeoGeometryCudfDigest256 { bytes: [0; 32] }
        },
        nullable: u32::from(operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL),
        value_valid: u32::from(operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL),
        value_bits: if operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL {
            0x7ff8_0000_0000_0042
        } else {
            0
        },
        semantic_name: span(&[]),
        semantic_detail: span(&[]),
        semantic_digest: CugeoGeometryCudfDigest256 { bytes: [7; 32] },
        subject_id: 0,
        input0: 0,
        input1: 0,
        input2: 0,
        reference_offset: 0,
        reference_count: 0,
        semantic_offset: 0,
        semantic_count: 0,
        ..CugeoGeometryCudfProgramOperation::new()
    };
    let mut operations = [
        make_operation(0, CUGEO_GEOMETRY_CUDF_OP_LITERAL),
        make_operation(1, CUGEO_GEOMETRY_CUDF_OP_RESULT),
    ];
    operations[1].input0 = u64::from(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE);
    let boundaries = [0u32, 1].map(|boundary_id| CugeoGeometryCudfProgramBoundary {
        boundary_id,
        domain_kind: CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR,
        residency: CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA,
        ordering: CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
        domain0: 0,
        domain1: 0,
        domain2: 0,
        field_offset: 0,
        field_count: 0,
        semantic_offset: 0,
        semantic_count: 0,
        domain_digest: CugeoGeometryCudfDigest256 { bytes: [7; 32] },
        ..CugeoGeometryCudfProgramBoundary::new()
    });
    let stages = [0u32, 1].map(|stage_id| CugeoGeometryCudfProgramStage {
        stage_id,
        output_boundary_id: stage_id,
        input_offset: 0,
        input_count: u64::from(stage_id == 1),
        operation_offset: u64::from(stage_id),
        operation_count: 1,
        implementation: if stage_id == 0 {
            CUGEO_GEOMETRY_CUDF_IMPL_PROJECT
        } else {
            CUGEO_GEOMETRY_CUDF_IMPL_RESULT
        },
        output_kind: if stage_id == 0 {
            CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR
        } else {
            CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT
        },
        flags: 0,
        ..CugeoGeometryCudfProgramStage::new()
    });
    let desc = CugeoGeometryCudfProgramDesc {
        contract_digest: *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,

        stage_count: 2,
        stages: stages.as_ptr(),
        stage_input_count: 0,
        stage_inputs: ptr::null(),
        boundary_count: 2,
        boundaries: boundaries.as_ptr(),
        field_count: 0,
        fields: ptr::null(),
        operation_count: operations.len() as u64,
        operations: operations.as_ptr(),
        reference_count: 0,
        references: ptr::null(),
        semantic_count: 0,
        semantics: ptr::null(),
        canonical_plan_digest: CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        declaration_digest: CugeoGeometryCudfDigest256 { bytes: [2; 32] },
        physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [4; 32] },
        result_contract_digest: CugeoGeometryCudfDigest256 { bytes: [5; 32] },
        required_backend_digest: CugeoGeometryCudfDigest256 { bytes: [6; 32] },
        ..CugeoGeometryCudfProgramDesc::new()
    };
    validate_test_program(
        &desc,
        &stages,
        &boundaries,
        &operations,
        &[b"", b""],
        &[b"", b""],
    )
    .unwrap();
    assert_eq!(operations[0].value_bits, 0x7ff8_0000_0000_0042);
    operations[1].type_digest = CugeoGeometryCudfDigest256 { bytes: [9; 32] };
    assert_eq!(
        validate_test_program(
            &desc,
            &stages,
            &boundaries,
            &operations,
            &[b"", b""],
            &[b"", b""]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::TypeMismatch
    );
    operations[1].type_digest = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
    operations[0].decimal_precision = 1;
    operations[0].type_digest = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
    assert_eq!(
        validate_test_program(
            &desc,
            &stages,
            &boundaries,
            &operations,
            &[b"", b""],
            &[b"", b""]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
    operations[0].decimal_precision = 0;
    operations[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    operations[0].type_digest =
        typed_digest("spatial-execution/value-type", &ValueType::boolean(true));
    operations[0].value_bits = 2;
    assert_eq!(
        validate_test_program(
            &desc,
            &stages,
            &boundaries,
            &operations,
            &[b"", b""],
            &[b"", b""]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::TypeMismatch
    );
}

#[test]
fn execute_requires_exact_inputs_identities_and_disjoint_sorted_envelopes() {
    let id = b"points";
    let input = CugeoGeometryCudfExecutionInput {
        input_id: span(id),
        read_id: 1,
        table: 1usize as *mut CugeoGeometryCudfTable,
        table_version: identity(10),
        table_owner: identity(11),
        ..CugeoGeometryCudfExecutionInput::new()
    };
    let mut envelopes = [
        CUGEO_GEOMETRY_CUDF_MEMORY_INPUT,
        CUGEO_GEOMETRY_CUDF_MEMORY_SPATIAL,
        CUGEO_GEOMETRY_CUDF_MEMORY_RELATIONAL,
        CUGEO_GEOMETRY_CUDF_MEMORY_EXPORT,
    ]
    .map(|domain| CugeoGeometryCudfMemoryEnvelope {
        domain,
        bytes: 1024,
        ..CugeoGeometryCudfMemoryEnvelope::new()
    });
    let inputs = [input];
    let parameter_name = b"radius";
    let parameter_text = b"";
    let parameter = CugeoGeometryCudfParameterValue {
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: typed_digest("spatial-execution/value-type", &ValueType::float64(false)),
        nullable: 0,
        valid: 1,
        name: span(parameter_name),
        value_bits: (-0.0_f64).to_bits(),
        text: span(parameter_text),
        ..CugeoGeometryCudfParameterValue::new()
    };
    let mut parameters = [parameter];
    let mut desc = CugeoGeometryCudfExecuteDesc {
        input_count: 1,
        inputs: inputs.as_ptr(),
        envelope_count: 4,
        envelopes: envelopes.as_ptr(),
        parameter_count: 1,
        parameters: parameters.as_ptr(),
        expected_program_identity: identity(20),
        result_version: identity(21),
        result_owner: identity(22),
        result_row_domain_version: identity(23),
        result_row_domain_owner: identity(24),
        result_contract: contract_identity(),
        ..CugeoGeometryCudfExecuteDesc::new()
    };
    validate_execute_metadata(
        &desc,
        &inputs,
        &[id],
        &envelopes,
        &parameters,
        &[parameter_name],
        &[parameter_text],
    )
    .unwrap();

    // Two Reads of one source are two inputs naming one source; two inputs
    // of one Read are a duplicate.
    let repeated = [
        input,
        CugeoGeometryCudfExecutionInput {
            read_id: 2,
            table: 2usize as *mut CugeoGeometryCudfTable,
            ..input
        },
    ];
    desc.input_count = 2;
    desc.inputs = repeated.as_ptr();
    validate_execute_metadata(
        &desc,
        &repeated,
        &[id, id],
        &envelopes,
        &parameters,
        &[parameter_name],
        &[parameter_text],
    )
    .unwrap();
    let duplicate = [
        input,
        CugeoGeometryCudfExecutionInput {
            table: 2usize as *mut CugeoGeometryCudfTable,
            ..input
        },
    ];
    desc.inputs = duplicate.as_ptr();
    assert_eq!(
        validate_execute_metadata(
            &desc,
            &duplicate,
            &[id, id],
            &envelopes,
            &parameters,
            &[parameter_name],
            &[parameter_text],
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::DuplicateField
    );
    desc.input_count = 1;
    desc.inputs = inputs.as_ptr();

    // Exact envelope cardinality is reconciled only after identity and input
    // structural validation. Pointer/slice consistency remains a header rule.
    let three_envelopes = &envelopes[..3];
    desc.envelope_count = 3;
    desc.envelopes = three_envelopes.as_ptr();
    let saved_owner = desc.result_owner;
    desc.result_owner = CugeoGeometryCudfIdentity { hi: 0, lo: 0 };
    assert_eq!(
        validate_execute_metadata(
            &desc,
            &inputs,
            &[id],
            three_envelopes,
            &parameters,
            &[parameter_name],
            &[parameter_text],
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::InvalidIdentity
    );
    desc.result_owner = saved_owner;
    assert_eq!(
        validate_execute_metadata(
            &desc,
            &inputs,
            &[id],
            &envelopes,
            &parameters,
            &[parameter_name],
            &[parameter_text],
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::LengthMismatch
    );
    assert_eq!(
        validate_execute_metadata(
            &desc,
            &inputs,
            &[id],
            three_envelopes,
            &parameters,
            &[parameter_name],
            &[parameter_text],
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::LimitExceeded
    );
    desc.envelope_count = envelopes.len() as u64;
    desc.envelopes = envelopes.as_ptr();
    envelopes.swap(0, 1);
    assert_eq!(
        validate_execute_metadata(
            &desc,
            &inputs,
            &[id],
            &envelopes,
            &parameters,
            &[parameter_name],
            &[parameter_text]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
    envelopes.swap(0, 1);
    envelopes[2].domain = CUGEO_GEOMETRY_CUDF_MEMORY_SPATIAL;
    assert_eq!(
        validate_execute_metadata(
            &desc,
            &inputs,
            &[id],
            &envelopes,
            &parameters,
            &[parameter_name],
            &[parameter_text]
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
    envelopes[2].domain = CUGEO_GEOMETRY_CUDF_MEMORY_RELATIONAL;
    parameters[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    parameters[0].value_bits = 2;
    assert_eq!(
        validate_execute_metadata(
            &desc,
            &inputs,
            &[id],
            &envelopes,
            &parameters,
            &[parameter_name],
            &[parameter_text],
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );

    let names: [&[u8]; 5] = [b"text", b"flag", b"int64", b"int32", b"float64"];
    let texts: [&[u8]; 5] = [b"hello", b"", b"", b"", b""];
    let mut mixed = [
        CugeoGeometryCudfParameterValue {
            logical_type: CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
            type_digest: typed_digest("spatial-execution/value-type", &ValueType::text(false)),
            valid: 1,
            name: span(names[0]),
            value_bits: 0,
            text: span(texts[0]),
            ..parameter
        },
        CugeoGeometryCudfParameterValue {
            logical_type: CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
            type_digest: typed_digest("spatial-execution/value-type", &ValueType::boolean(true)),
            nullable: 1,
            valid: 0,
            name: span(names[1]),
            value_bits: 0,
            text: span(texts[1]),
            ..parameter
        },
        CugeoGeometryCudfParameterValue {
            logical_type: CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            type_digest: typed_digest("spatial-execution/value-type", &ValueType::int64(false)),
            valid: 1,
            name: span(names[2]),
            value_bits: u64::MAX,
            text: span(texts[2]),
            ..parameter
        },
        CugeoGeometryCudfParameterValue {
            logical_type: CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            type_digest: typed_digest("spatial-execution/value-type", &ValueType::int32(false)),
            valid: 1,
            name: span(names[3]),
            value_bits: (-1_i32 as i64) as u64,
            text: span(texts[3]),
            ..parameter
        },
        CugeoGeometryCudfParameterValue {
            logical_type: CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
            type_digest: typed_digest("spatial-execution/value-type", &ValueType::float64(false)),
            valid: 1,
            name: span(names[4]),
            value_bits: f64::NAN.to_bits(),
            text: span(texts[4]),
            ..parameter
        },
    ];
    desc.parameter_count = mixed.len() as u64;
    desc.parameters = mixed.as_ptr();
    validate_execute_metadata(&desc, &inputs, &[id], &envelopes, &mixed, &names, &texts).unwrap();
    mixed.swap(0, 4);
    let reordered_names: [&[u8]; 5] = [names[4], names[1], names[2], names[3], names[0]];
    let reordered_texts: [&[u8]; 5] = [texts[4], texts[1], texts[2], texts[3], texts[0]];
    validate_execute_metadata(
        &desc,
        &inputs,
        &[id],
        &envelopes,
        &mixed,
        &reordered_names,
        &reordered_texts,
    )
    .unwrap();

    let extra_name = b"extra";
    let extra_text = b"";
    let malformed = CugeoGeometryCudfParameterValue {
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
        valid: 1,
        name: span(extra_name),
        value_bits: 2,
        text: span(extra_text),
        ..parameter
    };
    let supplied = [mixed[0], mixed[1], mixed[2], mixed[3], mixed[4], malformed];
    let supplied_names: [&[u8]; 6] = [
        reordered_names[0],
        reordered_names[1],
        reordered_names[2],
        reordered_names[3],
        reordered_names[4],
        extra_name,
    ];
    let supplied_texts: [&[u8]; 6] = [
        reordered_texts[0],
        reordered_texts[1],
        reordered_texts[2],
        reordered_texts[3],
        reordered_texts[4],
        extra_text,
    ];
    desc.parameter_count = supplied.len() as u64;
    desc.parameters = supplied.as_ptr();
    assert_eq!(
        validate_execute_metadata(
            &desc,
            &inputs,
            &[id],
            &envelopes,
            &supplied,
            &supplied_names,
            &supplied_texts,
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );

    let aggregate_names: [&[u8]; 2] = [b"first", b"second"];
    let long_text =
        vec![b'x'; CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize - aggregate_names[0].len()];
    let trailing_text = [b'y'];
    let aggregate_texts: [&[u8]; 2] = [&long_text, &trailing_text];
    let aggregate_parameters = [
        CugeoGeometryCudfParameterValue {
            logical_type: CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
            type_digest: typed_digest("spatial-execution/value-type", &ValueType::text(false)),
            valid: 1,
            name: span(aggregate_names[0]),
            value_bits: 0,
            text: span(aggregate_texts[0]),
            ..parameter
        },
        CugeoGeometryCudfParameterValue {
            struct_size: 0,
            logical_type: CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
            type_digest: typed_digest("spatial-execution/value-type", &ValueType::text(false)),
            valid: 1,
            name: span(aggregate_names[1]),
            value_bits: 0,
            text: span(aggregate_texts[1]),
            ..parameter
        },
    ];
    desc.parameter_count = aggregate_parameters.len() as u64;
    desc.parameters = aggregate_parameters.as_ptr();
    assert_eq!(
        validate_execute_metadata(
            &desc,
            &inputs,
            &[id],
            &envelopes,
            &aggregate_parameters,
            &aggregate_names,
            &aggregate_texts,
        )
        .unwrap_err()
        .code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );
}

#[test]
fn provider_spatial_sidecars_bind_complete_field_and_provider_contract() {
    let input_id = b"geo";
    let row_domain_name = b"rows";
    let field_name = b"shape";
    let table = CugeoGeometryCudfTableDesc {
        input_id: span(input_id),
        row_domain_name: span(row_domain_name),
        row_count: 3,
        column_count: 0,
        columns: ptr::null(),
        table_version: identity(1),
        table_owner: identity(2),
        row_domain_version: identity(3),
        row_domain_owner: identity(4),
        ..CugeoGeometryCudfTableDesc::new()
    };
    let cuda = CugeoGeometryCudfCudaAccess {
        device_ordinal: 0,
        producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_READY,
        cuda_context: 1,
        producer_handle: 0,
        context_identity: identity(5),
        producer_identity: CugeoGeometryCudfIdentity::ZERO,
        ..CugeoGeometryCudfCudaAccess::new()
    };
    let geometry = CugeoGeometryCudfProviderGeometrySidecarDesc {
        field_id: 7,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        nullable: 1,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
        field_name: span(field_name),
        type_digest: CugeoGeometryCudfDigest256 { bytes: [3; 32] },
        family_mask: CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        axes: CUGEO_GEOMETRY_CUDF_AXES_XY,
        srid: 4326,

        row_count: 3,
        provider_object: 1usize as *mut _,

        provider_object_kind: CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY,
        provider_object_version: 1,
        provider_identity: CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        qualification_identity: CugeoGeometryCudfDigest256 { bytes: [2; 32] },
        geometry_version: identity(7),
        geometry_owner: identity(8),
        row_domain_version: table.row_domain_version,
        row_domain_owner: table.row_domain_owner,
        storage_owner: 1usize as *mut CugeoGeometryCudfExternalOwner,
        cuda: &cuda,
        ..CugeoGeometryCudfProviderGeometrySidecarDesc::new()
    };
    let validate = |geometry: CugeoGeometryCudfProviderGeometrySidecarDesc,
                    table: &CugeoGeometryCudfTableDesc,
                    base_columns: &[CugeoGeometryCudfColumnDesc],
                    base_names: &[&[u8]]| {
        let geometries = [geometry];
        let desc = CugeoGeometryCudfProviderSpatialTableDesc {
            table,
            geometry_count: 1,
            geometries: geometries.as_ptr(),
            ..CugeoGeometryCudfProviderSpatialTableDesc::new()
        };
        validate_provider_spatial_table_metadata(
            &desc,
            table,
            base_columns,
            input_id,
            row_domain_name,
            base_names,
            &vec![None; base_columns.len()],
            &geometries,
            &[field_name],
            &[&cuda],
            &[&[] as &[u8]],
            &[],
        )
    };

    validate(geometry, &table, &[], &[]).unwrap();

    let mut invalid = geometry;
    invalid.nullable = 2;
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::NullabilityMismatch
    );
    for layout in [
        CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
    ] {
        invalid = geometry;
        invalid.layout = layout;
        assert_eq!(
            validate(invalid, &table, &[], &[]).unwrap_err().code(),
            CugeoGeometryCudfStatusCode::TypeMismatch
        );
    }
    invalid = geometry;
    invalid.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::TypeMismatch
    );
    invalid = geometry;
    invalid.field_name = span(b"other");
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::LengthMismatch
    );
    invalid = geometry;
    invalid.type_digest = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
    invalid = geometry;
    invalid.struct_size += 1;
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::InvalidArgument
    );
    invalid = geometry;
    invalid.provider_object_version = 0;
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::TypeMismatch
    );
    invalid = geometry;
    invalid.provider_identity = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
    invalid = geometry;
    invalid.qualification_identity = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::ContractMismatch
    );
    invalid = geometry;
    invalid.geometry_version = CugeoGeometryCudfIdentity::ZERO;
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::InvalidIdentity
    );
    invalid = geometry;
    invalid.geometry_owner = CugeoGeometryCudfIdentity::ZERO;
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::InvalidIdentity
    );
    invalid = geometry;
    invalid.row_domain_owner = identity(99);
    assert_eq!(
        validate(invalid, &table, &[], &[]).unwrap_err().code(),
        CugeoGeometryCudfStatusCode::StaleData
    );

    let values = [1_i64, 2, 3];
    let base_columns = [host_column(7, b"duplicate", &values)];
    let mut composite_table = table;
    composite_table.column_count = 1;
    composite_table.columns = base_columns.as_ptr();
    assert_eq!(
        validate(geometry, &composite_table, &base_columns, &[b"duplicate"])
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::DuplicateField
    );
}

#[test]
fn the_status_table_lists_every_c_status_in_order() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let header = std::fs::read_to_string(
        manifest.join("../../backends/cudf/include/cugeo/geometry/cudf/api.h"),
    )
    .unwrap();
    let start = header.find("    CUGEO_GEOMETRY_CUDF_SUCCESS = 0,").unwrap();
    let block = &header[start..start + header[start..].find("};").unwrap()];
    let declared: Vec<(String, i32)> = block
        .lines()
        .filter_map(|line| {
            let (name, value) = line.trim().trim_end_matches(',').split_once(" = ")?;
            Some((name.to_owned(), value.parse().ok()?))
        })
        .collect();
    let mirrored: Vec<(String, i32)> =
        cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_STATUSES
            .iter()
            .map(|&(name, value)| (name.to_owned(), value))
            .collect();
    assert_eq!(mirrored, declared);
}

/// One program's records, owned so a test can rewrite them into a v7 stage
/// program and validate the result through `validate_program_metadata`.
#[derive(Clone)]
struct StageRecords<'a> {
    desc: CugeoGeometryCudfProgramDesc,
    stages: Vec<CugeoGeometryCudfProgramStage>,
    stage_inputs: Vec<u32>,
    boundaries: Vec<CugeoGeometryCudfProgramBoundary>,
    fields: Vec<CugeoGeometryCudfProgramField>,
    field_names: Vec<&'a [u8]>,
    operations: Vec<CugeoGeometryCudfProgramOperation>,
    references: Vec<CugeoGeometryCudfProgramReference>,
    semantic_names: Vec<&'a [u8]>,
    semantic_details: Vec<&'a [u8]>,
    semantics: Vec<CugeoGeometryCudfSemanticRecord>,
    text0: Vec<&'a [u8]>,
    text1: Vec<&'a [u8]>,
    demands: Vec<CugeoGeometryCudfStageDemand>,
}

impl<'a> StageRecords<'a> {
    fn from_owned(owned: &'a CugeoGeometryCudfOwnedProgramDesc) -> Self {
        Self {
            desc: owned.descriptor(),
            stages: owned.stages().to_vec(),
            stage_inputs: owned.stage_inputs().to_vec(),
            boundaries: owned.boundaries().to_vec(),
            fields: owned.fields().to_vec(),
            field_names: owned.field_name_bytes(),
            operations: owned.operations().to_vec(),
            references: owned.references().to_vec(),
            semantic_names: owned.operation_name_bytes(),
            semantic_details: owned.operation_detail_bytes(),
            semantics: owned.semantics().to_vec(),
            text0: owned.semantic_text0_bytes(),
            text1: owned.semantic_text1_bytes(),
            demands: owned.demands().to_vec(),
        }
    }

    /// Stage 0 (PROJECT) owns every operation but the Result, under the
    /// penultimate one-operation stage's boundary; stage 1 (RESULT) owns only the
    /// Result, under the last boundary, and reads stage 0. Each stage's
    /// semantic records are its boundary's, then each owned operation's in
    /// run order.
    fn merged_stage_program(mut self) -> Self {
        let count = self.stages.len();
        assert!(count >= 3 && self.operations.len() == count);
        let last = count - 1;
        let kept = [self.boundaries[last - 1], self.boundaries[last]];
        let (mut order, mut fields, mut field_names) = (Vec::new(), Vec::new(), Vec::new());
        let mut boundaries = Vec::new();
        for (stage, boundary) in kept.iter().enumerate() {
            let field_range = boundary.field_offset as usize
                ..(boundary.field_offset + boundary.field_count) as usize;
            boundaries.push(CugeoGeometryCudfProgramBoundary {
                boundary_id: stage as u32,
                field_offset: fields.len() as u64,
                semantic_offset: order.len() as u64,
                ..*boundary
            });
            fields.extend_from_slice(&self.fields[field_range.clone()]);
            field_names.extend_from_slice(&self.field_names[field_range]);
            order.extend(
                boundary.semantic_offset as usize
                    ..(boundary.semantic_offset + boundary.semantic_count) as usize,
            );
            let run = if stage == 0 { 0..last } else { last..count };
            for (position, index) in run.enumerate() {
                let operation = &mut self.operations[index];
                let start = operation.semantic_offset as usize;
                operation.stage_id = stage as u32;
                operation.operation_index = position as u32;
                operation.semantic_offset = order.len() as u64;
                order.extend(start..start + operation.semantic_count as usize);
            }
        }
        self.reorder_semantics(&order);
        self.fields = fields;
        self.field_names = field_names;
        self.boundaries = boundaries;
        self.stages = vec![
            CugeoGeometryCudfProgramStage {
                stage_id: 0,
                output_boundary_id: 0,
                input_offset: 0,
                input_count: 0,
                operation_offset: 0,
                operation_count: last as u64,
                implementation: CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
                output_kind: CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS,
                ..self.stages[0]
            },
            CugeoGeometryCudfProgramStage {
                stage_id: 1,
                output_boundary_id: 1,
                input_offset: 0,
                input_count: 1,
                operation_offset: last as u64,
                operation_count: 1,
                implementation: CUGEO_GEOMETRY_CUDF_IMPL_RESULT,
                output_kind: CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT,
                ..self.stages[0]
            },
        ];
        self.stage_inputs = vec![0];
        self
    }

    /// The pre-tightening shape: one RESULT stage owns every operation under
    /// the last boundary. v7 rejects it because a RESULT stage owns exactly
    /// the Result operation.
    fn single_result_stage_program(mut self) -> Self {
        let boundary = *self.boundaries.last().unwrap();
        let field_range =
            boundary.field_offset as usize..(boundary.field_offset + boundary.field_count) as usize;
        let boundary_range = boundary.semantic_offset as usize
            ..(boundary.semantic_offset + boundary.semantic_count) as usize;
        let mut order = boundary_range.collect::<Vec<_>>();
        for (index, operation) in self.operations.iter_mut().enumerate() {
            let start = operation.semantic_offset as usize;
            operation.stage_id = 0;
            operation.operation_index = index as u32;
            operation.semantic_offset = order.len() as u64;
            order.extend(start..start + operation.semantic_count as usize);
        }
        self.reorder_semantics(&order);
        self.fields = self.fields[field_range.clone()].to_vec();
        self.field_names = self.field_names[field_range].to_vec();
        self.boundaries = vec![CugeoGeometryCudfProgramBoundary {
            boundary_id: 0,
            field_offset: 0,
            semantic_offset: 0,
            ..boundary
        }];
        self.stages = vec![CugeoGeometryCudfProgramStage {
            stage_id: 0,
            output_boundary_id: 0,
            input_offset: 0,
            input_count: 0,
            operation_offset: 0,
            operation_count: self.operations.len() as u64,
            implementation: CUGEO_GEOMETRY_CUDF_IMPL_RESULT,
            output_kind: CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT,
            ..self.stages[0]
        }];
        self.stage_inputs.clear();
        self
    }

    fn reorder_semantics(&mut self, order: &[usize]) {
        self.semantics = order.iter().map(|index| self.semantics[*index]).collect();
        self.text0 = order.iter().map(|index| self.text0[*index]).collect();
        self.text1 = order.iter().map(|index| self.text1[*index]).collect();
    }

    fn validate(&self) -> Result<(), CAbiError> {
        fn pointer<T>(values: &[T]) -> *const T {
            if values.is_empty() {
                ptr::null()
            } else {
                values.as_ptr()
            }
        }
        let mut desc = self.desc;
        desc.stage_count = self.stages.len() as u64;
        desc.stages = pointer(&self.stages);
        desc.stage_input_count = self.stage_inputs.len() as u64;
        desc.stage_inputs = pointer(&self.stage_inputs);
        desc.boundary_count = self.boundaries.len() as u64;
        desc.boundaries = pointer(&self.boundaries);
        desc.field_count = self.fields.len() as u64;
        desc.fields = pointer(&self.fields);
        desc.operation_count = self.operations.len() as u64;
        desc.operations = pointer(&self.operations);
        desc.reference_count = self.references.len() as u64;
        desc.references = pointer(&self.references);
        desc.semantic_count = self.semantics.len() as u64;
        desc.semantics = pointer(&self.semantics);
        desc.demand_count = self.demands.len() as u64;
        desc.demands = pointer(&self.demands);
        validate_program_metadata(
            &desc,
            CugeoGeometryCudfProgramMetadata {
                stages: &self.stages,
                stage_inputs: &self.stage_inputs,
                boundaries: &self.boundaries,
                fields: &self.fields,
                field_names: &self.field_names,
                operations: &self.operations,
                references: &self.references,
                semantic_names: &self.semantic_names,
                semantic_details: &self.semantic_details,
                semantics: &self.semantics,
                semantic_text0: &self.text0,
                semantic_text1: &self.text1,
                demands: &self.demands,
            },
        )
    }

    fn status(&self) -> CugeoGeometryCudfStatusCode {
        self.validate().unwrap_err().code()
    }
}

#[test]
fn stage_programs_partition_operations_into_implementations() {
    let schema = SchemaSnapshot {
        version: "abi-stage-program:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![Field {
                id: FieldId(1),
                name: "value".into(),
                value_type: ValueType::int64(true),
            }],
            shape: Shape::Relation,
            row_domain: "rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let input = builder.read("input").unwrap();
    let source = builder.source_field(&input, FieldId(1)).unwrap();
    let value = builder.field(&source).unwrap();
    let root = builder.project(&input, &[("value", &value)]).unwrap();
    let plan = match builder.bind(&root).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        outcome => panic!("projection fixture must bind: {outcome:#?}"),
    };
    let owned = owned_for_plan(&plan);
    let split = StageRecords::from_owned(&owned);
    assert!(split.stages.len() >= 3);
    split.validate().unwrap();
    let merged = split.clone().merged_stage_program();
    assert_eq!(merged.stages.len(), 2);
    assert!(merged.stages[0].operation_count >= 2);
    merged.validate().unwrap();

    // Every stage names an implementation and an output kind.
    let mut case = split.clone();
    case.stages[0].implementation = 0;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::InvalidArgument);
    let mut case = split.clone();
    case.stages[0].output_kind = 0;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::InvalidArgument);

    // Implementations and output kinds are the values api.h declares: 11, 12,
    // 13, 15, 16, 19, 20, 21, 22 and 23 lie inside the declared span and are
    // declared by no enumerator. RESULT is exactly the last stage.
    assert_eq!(CUGEO_GEOMETRY_CUDF_IMPL_UNIT + 1, 26);
    assert_eq!(CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS + 1, 9);
    for implementation in [11, 12, 13, 15, 16, 19, 20, 21, 22, 23] {
        assert!(!CUGEO_GEOMETRY_CUDF_STAGE_IMPLEMENTATION_VALUES.contains(&implementation));
    }
    for implementation in [
        11,
        12,
        13,
        15,
        16,
        19,
        20,
        21,
        22,
        23,
        CUGEO_GEOMETRY_CUDF_IMPL_UNIT + 1,
        u64::MAX,
    ] {
        let mut case = merged.clone();
        case.stages[0].implementation = implementation;
        assert_eq!(
            case.status(),
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "{implementation}"
        );
    }
    let mut case = merged.clone();
    case.stages[0].output_kind = 0;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::InvalidArgument);
    let mut case = merged.clone();
    case.stages[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS + 1;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::InvalidArgument);
    let mut case = merged.clone();
    case.stages[1].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS + 1;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::InvalidArgument);
    // The fused and join implementations and PAIRS are in range; what each
    // owns is the native stage executor's check.
    for implementation in [
        CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN,
        CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN,
        CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN,
        CUGEO_GEOMETRY_CUDF_IMPL_WINDOW,
        CUGEO_GEOMETRY_CUDF_IMPL_UNIT,
    ] {
        for output_kind in CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS..=CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS
        {
            if output_kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT {
                continue;
            }
            let mut case = merged.clone();
            case.stages[0].implementation = implementation;
            case.stages[0].output_kind = output_kind;
            case.validate().unwrap();
        }
        // Never the terminal stage: only RESULT is.
        let mut case = split.clone();
        let last = case.stages.len() - 1;
        case.stages[last].implementation = implementation;
        case.stages[last].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT;
        assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    }
    let mut case = merged.clone();
    case.stages[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS;
    case.validate().unwrap();

    for program in [&split, &merged] {
        let mut case = program.clone();
        case.desc.struct_size = 0;
        assert_eq!(case.status(), CugeoGeometryCudfStatusCode::InvalidArgument);
        let mut case = program.clone();
        case.stages[0].struct_size = 0;
        assert_eq!(case.status(), CugeoGeometryCudfStatusCode::InvalidArgument);
        for field in 0..64 {
            let mut case = program.clone();
            case.desc.contract_digest[field] ^= 1;
            assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ContractMismatch);
        }
    }
    let mut case = merged.clone();
    case.stages[1].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    let mut case = split.clone();
    let last = case.stages.len() - 1;
    case.stages[last].implementation = CUGEO_GEOMETRY_CUDF_IMPL_PROJECT;
    case.stages[last].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    let mut case = split.clone();
    case.stages[0].implementation = CUGEO_GEOMETRY_CUDF_IMPL_RESULT;
    case.stages[0].output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);

    // The RESULT stage owns exactly one operation, of kind RESULT.
    let single = split.clone().single_result_stage_program();
    assert_eq!(
        single.status(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
    let mut case = merged.clone();
    let last = case.operations.len() - 1;
    case.operations[last].operation_kind = CUGEO_GEOMETRY_CUDF_OP_UNIT;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);

    // Partition: contiguous nonempty runs, run-order indices and records.
    let mut case = merged.clone();
    case.stages[0].operation_count -= 1;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    // A run overrunning the operation count is a partition mismatch, as in
    // native, not a range error.
    let mut case = merged.clone();
    case.stages[0].operation_count = case.operations.len() as u64 + 1;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    let mut case = split.clone();
    case.stages[1].operation_count = 0;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    let mut case = merged.clone();
    case.operations[1].operation_index = 0;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    let mut case = merged.clone();
    case.operations[1].semantic_offset = 0;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    let mut case = merged.clone();
    case.operations[1].semantic_count = 0;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    let mut case = merged.clone();
    case.boundaries[1].semantic_count = 0;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::LengthMismatch);
    let mut case = merged.clone();
    case.stages[1].input_count = u64::MAX;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::LengthMismatch);
    let mut case = split.clone();
    case.stages[1].demand_offset = 1;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    let mut case = split.clone();
    case.stages[1].demand_count = 1;
    assert_eq!(case.status(), CugeoGeometryCudfStatusCode::LengthMismatch);
}

/// The stage oracle's `SQLSTATE_TO_STATUS` (oracle_cases.py, extended by
/// oracle_window_cases.py) names the status cuGeo reports where PostgreSQL
/// raises each SQLSTATE; `cugeo_geometry_cudf_status_sqlstate` names the SQLSTATE cuGeo
/// raises for that status. They are the same code.
// Tier: every merge.
#[test]
fn stage_oracle_statuses_raise_the_sqlstates_postgresql_raises() {
    let oracle = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cudf/tests/fixtures/stage_oracle");
    let mut pairs = Vec::new();
    for file in ["oracle_cases.py", "oracle_window_cases.py"] {
        let source = fs::read_to_string(oracle.join(file)).unwrap();
        for line in source.lines() {
            let code = line.split('#').next().unwrap();
            let quoted: Vec<&str> = code.split('\'').skip(1).step_by(2).collect();
            if let [state, status] = quoted[..] {
                if status.starts_with("CUGEO_GEOMETRY_CUDF_")
                    && state.len() == 5
                    && (code.starts_with("SQLSTATE_TO_STATUS[") || code.starts_with("    "))
                {
                    pairs.push((state.to_owned(), status.to_owned()));
                }
            }
        }
    }
    assert!(!pairs.is_empty(), "no SQLSTATE_TO_STATUS entry parsed");
    for (state, name) in pairs {
        let status = CUGEO_GEOMETRY_CUDF_STATUSES
            .iter()
            .find(|&&(candidate, _)| candidate == name)
            .unwrap_or_else(|| panic!("{state}: {name} is not an ABI status"))
            .1;
        let raised = cugeo_geometry_cudf_status_sqlstate(status);
        assert_eq!(
            raised,
            Some(state.as_str()),
            "{state}: {name} raises {raised:?}"
        );
    }
}

/// api.h cugeo_geometry_cudf_column_desc: a Decimal of precision 1 to 18 stores 8 bytes per
/// value and one of 19 to 38 stores 16; a wider precision is TYPE_MISMATCH.
/// The native cases are in backends/cudf/tests/table_validation_test.cpp.
#[test]
fn decimal_values_are_eight_or_sixteen_bytes_by_precision() {
    let values = [0i64; 6];
    let validate = |precision: u8, rows: usize| {
        let mut columns = [host_column(1, FIELD, &values[..rows])];
        columns[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
        columns[0].decimal_precision = i32::from(precision);
        columns[0].decimal_scale = 5;
        columns[0].type_digest = typed_digest(
            "spatial-execution/value-type",
            &ValueType::decimal(precision, 5, false),
        );
        columns[0].row_count = 3;
        let desc = table(b"input", b"rows", 3, &columns);
        validate_table_metadata(&desc, &columns, b"input", b"rows", &[FIELD], &[None])
            .err()
            .map(|error| error.code())
    };
    assert_eq!(validate(18, 3), None);
    assert_eq!(
        validate(19, 3),
        Some(CugeoGeometryCudfStatusCode::LengthMismatch)
    );
    assert_eq!(validate(19, 6), None);
    assert_eq!(validate(38, 6), None);
    assert_eq!(
        validate(39, 6),
        Some(CugeoGeometryCudfStatusCode::TypeMismatch)
    );
}

#[test]
fn literal_srid_labels_select_a_stage_with_valid_records() {
    use cugeo_geometry_execution::planning::physical::select::*;
    use cugeo_geometry_plan::{geometry_wkt_literal_type, Literal};

    for (srid, nullable) in [
        (Literal::Int32(0), false),
        (Literal::Int32(0), true),
        (Literal::Int32(123456), false),
        (Literal::Int32(123456), true),
        (Literal::Null, true),
    ] {
        let schema = SchemaSnapshot {
            inputs: vec![InputSchema {
                name: "rows".into(),
                fields: vec![],
                shape: Shape::Relation,
                row_domain: "rows".into(),
                active_geometry: None,
                host: None,
            }],
            ..Default::default()
        };
        let environment = SemanticEnvironment::default();
        let limits = CompilerLimits::default();
        let mut builder = EngineBuilder::new(&schema, &environment, &limits);
        let rows = builder.read("rows").unwrap();
        let geometry = builder
            .literal(
                &Literal::GeometryWkt {
                    text: "POINT(1 2)".into(),
                },
                &geometry_wkt_literal_type("POINT(1 2)").unwrap(),
            )
            .unwrap();
        let label = builder.literal(&srid, &ValueType::int32(nullable)).unwrap();
        let labeled = builder
            .call(Operation::SetSrid, &[&geometry, &label])
            .unwrap();
        let root = builder.project(&rows, &[("g", &labeled)]).unwrap();
        let BindingOutcome::Bound { plan, .. } = builder.bind(&root).unwrap() else {
            panic!("literal labeling must bind")
        };
        let program = lower(&plan, &abi_hostile_identity(&plan)).unwrap();
        let selection = select(
            &plan,
            &program,
            SelectOptions::default(),
            &GeometryHints::new(),
            &UniqueKeys::default(),
        );
        assert!(
            matches!(selection, Selection::Stage(_)),
            "{srid:?}: {selection:?}"
        );
        let owned = owned_for_plan(&plan);
        StageRecords::from_owned(&owned).validate().unwrap();
        if srid == Literal::Int32(123456) {
            assert_eq!(plan.graph().result.fields[0].value_type.nullable, nullable);
        }
        if srid == Literal::Int32(0) {
            assert_eq!(
                plan.graph().result.fields[0].value_type,
                geometry_wkt_literal_type("POINT(1 2)").unwrap()
            );
        }
    }
}

/// A real `spatial:set_srid` record whose result nullability differs from
/// its operands' (STRICT: nullable exactly when the geometry or the label is)
/// rejects as an invalid call payload. The operation's value contract and its
/// output value record come from the same call planned with the other label
/// nullability, so they stay consistent with each other; its inputs and every
/// other record stay as planned.
#[test]
fn set_srid_records_with_flipped_nullability_reject() {
    use cugeo_geometry_plan::{geometry_wkt_literal_type, Literal};

    let plan = |label_nullable: bool| {
        let schema = SchemaSnapshot {
            inputs: vec![InputSchema {
                name: "rows".into(),
                fields: vec![],
                shape: Shape::Relation,
                row_domain: "rows".into(),
                active_geometry: None,
                host: None,
            }],
            ..Default::default()
        };
        let environment = SemanticEnvironment::default();
        let limits = CompilerLimits::default();
        let mut builder = EngineBuilder::new(&schema, &environment, &limits);
        let rows = builder.read("rows").unwrap();
        let geometry = builder
            .literal(
                &Literal::GeometryWkt {
                    text: "POINT(1 2)".into(),
                },
                &geometry_wkt_literal_type("POINT(1 2)").unwrap(),
            )
            .unwrap();
        let label = builder
            .literal(&Literal::Int32(4326), &ValueType::int32(label_nullable))
            .unwrap();
        let labeled = builder
            .call(Operation::SetSrid, &[&geometry, &label])
            .unwrap();
        let root = builder.project(&rows, &[("g", &labeled)]).unwrap();
        let BindingOutcome::Bound { plan, .. } = builder.bind(&root).unwrap() else {
            panic!("literal labeling must bind")
        };
        owned_for_plan(&plan)
    };
    let owned = [plan(false), plan(true)];
    let set_srid = |records: &StageRecords| {
        let index = records
            .semantic_names
            .iter()
            .position(|name| *name == b"spatial:set_srid")
            .unwrap();
        // The value record after the capability header and the two inputs.
        let output = usize::try_from(records.operations[index].semantic_offset).unwrap() + 3;
        (index, output)
    };
    for label_nullable in [false, true] {
        let records = StageRecords::from_owned(&owned[usize::from(label_nullable)]);
        let other = StageRecords::from_owned(&owned[usize::from(!label_nullable)]);
        records.validate().unwrap();
        let (index, output) = set_srid(&records);
        let (other_index, other_output) = set_srid(&other);
        assert_eq!(
            records.operations[index].nullable,
            u32::from(label_nullable)
        );
        assert_eq!(
            other.operations[other_index].nullable,
            u32::from(!label_nullable)
        );
        let mut forged = records.clone();
        let operation = &mut forged.operations[index];
        operation.nullable = other.operations[other_index].nullable;
        operation.type_digest = other.operations[other_index].type_digest;
        forged.semantics[output] = other.semantics[other_output];
        forged.text0[output] = other.text0[other_output];
        forged.text1[output] = other.text1[other_output];
        let error = forged.validate().unwrap_err();
        assert_eq!(
            (error.code(), error.subject()),
            (
                CugeoGeometryCudfStatusCode::ProgramMismatch,
                "opcode semantic payload"
            ),
            "label nullable {label_nullable}"
        );
    }
}

#[test]
fn unsupported_srid_records_reject_at_public_metadata_boundary() {
    let schema = SchemaSnapshot {
        inputs: vec![InputSchema {
            name: "rows".into(),
            fields: vec![],
            shape: Shape::Relation,
            row_domain: "rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let rows = builder.read("rows").unwrap();
    let geometry = builder
        .literal(
            &cugeo_geometry_plan::Literal::GeometryWkt {
                text: "POINT(1 2)".into(),
            },
            &cugeo_geometry_plan::geometry_wkt_literal_type("POINT(1 2)").unwrap(),
        )
        .unwrap();
    let line = builder
        .call(Operation::MakeLine, &[&geometry, &geometry])
        .unwrap();
    let root = builder.project(&rows, &[("g", &line)]).unwrap();
    let BindingOutcome::Bound { plan, .. } = builder.bind(&root).unwrap() else {
        panic!("bind")
    };
    let owned = owned_for_plan(&plan);
    let records = StageRecords::from_owned(&owned);
    records.validate().unwrap();
    let index = records
        .semantic_names
        .iter()
        .position(|name| *name == b"spatial:make_line")
        .unwrap();
    for (detail, logical_type, nullable) in [
        (
            b"point_point".as_slice(),
            CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
            0,
        ),
        (
            b"geometry_srid_literal".as_slice(),
            CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
            0,
        ),
        (
            b"geometry_srid_literal".as_slice(),
            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
            0,
        ),
        (
            b"geometry_srid_literal".as_slice(),
            CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
            1,
        ),
    ] {
        let mut forged = records.clone();
        forged.semantic_names[index] = b"spatial:set_srid";
        forged.operations[index].semantic_name = span(b"spatial:set_srid");
        forged.semantic_details[index] = detail;
        forged.operations[index].semantic_detail = span(detail);
        forged.operations[index].logical_type = logical_type;
        forged.operations[index].nullable = nullable;
        let expected = if logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY {
            CugeoGeometryCudfStatusCode::ProgramMismatch
        } else {
            CugeoGeometryCudfStatusCode::ContractMismatch
        };
        assert_eq!(
            forged.validate().unwrap_err().code(),
            expected,
            "logical type {logical_type}, nullable {nullable}"
        );
    }
}

#[test]
fn direct_join_and_expression_result_reference_the_shared_parameter_producer() {
    use cugeo_geometry_plan::{
        ExprId, ExprKind, Expression, NormalizedPlan, ReadField, Relation, RelationId,
        RelationKind, Root, Side,
    };
    let schema = SchemaSnapshot {
        parameters: BTreeMap::from([("1".into(), ValueType::boolean(true))]),
        inputs: vec![InputSchema {
            name: "source".into(),
            shape: Shape::Vector,
            row_domain: "rows".into(),
            fields: vec![Field {
                id: FieldId(7),
                name: "key".into(),
                value_type: ValueType::int32(true),
            }],
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let relation = |id, kind| Relation {
        id: RelationId(id),
        kind,
        literal_boundary: false,
        presentation: Default::default(),
    };
    let read = |output| RelationKind::Read {
        input: "source".into(),
        fields: vec![ReadField {
            source: FieldId(7),
            output: FieldId(output),
        }],
    };
    let input = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            relation(0, read(10)),
            relation(1, read(20)),
            relation(
                2,
                RelationKind::Filter {
                    input: RelationId(0),
                    condition: ExprId(0),
                },
            ),
            relation(
                3,
                RelationKind::Join {
                    left: RelationId(2),
                    right: RelationId(1),
                    join: cugeo_geometry_plan::JoinKind::Inner,
                    condition: ExprId(1),
                },
            ),
        ],
        expressions: (0..3)
            .map(|id| Expression {
                id: ExprId(id),
                kind: ExprKind::Parameter { name: "1".into() },
                presentation: Default::default(),
            })
            .collect(),
        root: Root::Evaluate {
            left: Some(RelationId(3)),
            right: None,
            expression: ExprId(2),
            policy: PairPolicy::ScalarBroadcast {
                scalar: Side::Right,
            },
            nulls: NullConversion::Preserve,
        },
    };
    let mut relational = input.clone();
    relational.root = Root::Relation {
        relation: RelationId(3),
    };
    relational.expressions.truncate(2);
    let mut evaluated = input.clone();
    evaluated.relations = vec![
        relation(0, read(10)),
        relation(
            1,
            RelationKind::Filter {
                input: RelationId(0),
                condition: ExprId(0),
            },
        ),
    ];
    evaluated.expressions.truncate(2);
    evaluated.root = Root::Evaluate {
        left: Some(RelationId(1)),
        right: None,
        expression: ExprId(1),
        policy: PairPolicy::ScalarBroadcast {
            scalar: Side::Right,
        },
        nulls: NullConversion::Preserve,
    };
    for input in [relational, evaluated] {
        let outcome = cugeo_geometry_plan::bind(
            &input,
            &schema,
            &SemanticEnvironment::default(),
            &CompilerLimits::default(),
        );
        let BindingOutcome::Bound { plan, .. } = outcome else {
            panic!("canonical parameter plan refused: {outcome:?}")
        };
        let descriptor = owned_for_plan(&plan);
        let operations = descriptor.operations();
        let producers: Vec<_> = operations
            .iter()
            .filter(|op| op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_PARAMETER)
            .collect();
        assert_eq!(
            producers.len(),
            1,
            "one named producer owns all semantic uses"
        );
        let producer = producers[0].subject_id;
        for operation in operations {
            match operation.operation_kind {
                CUGEO_GEOMETRY_CUDF_OP_FILTER => assert_eq!(operation.input1, producer),
                CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN => assert_eq!(operation.input2, producer),
                CUGEO_GEOMETRY_CUDF_OP_RESULT
                    if operation.input0 == u64::from(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE) =>
                {
                    assert_eq!(operation.subject_id, producer)
                }
                _ => {}
            }
        }
    }
}
