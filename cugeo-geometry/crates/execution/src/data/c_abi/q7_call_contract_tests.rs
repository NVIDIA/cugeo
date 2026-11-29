// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn input(
    logical_type: u32,
    nullable: bool,
    precision: u64,
    scale: u64,
) -> CugeoGeometryCudfSemanticRecord {
    let mut arguments = [0; 8];
    arguments[1] = u64::from(logical_type);
    arguments[2] = u64::from(nullable);
    arguments[5] = precision;
    arguments[6] = scale;
    CugeoGeometryCudfSemanticRecord {
        kind: CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT,
        tag: 2,
        flags: 0,
        arguments,
        text0: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        text1: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        ..CugeoGeometryCudfSemanticRecord::new()
    }
}

fn output(logical_type: u32, nullable: bool) -> CugeoGeometryCudfProgramOperation {
    CugeoGeometryCudfProgramOperation {
        stage_id: 0,
        operation_index: 0,
        operation_kind: CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL,
        flags: 0,
        semantic_kind: CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL,
        logical_type,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        nullable: u32::from(nullable),
        value_valid: 0,
        value_bits: 0,
        semantic_name: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        semantic_detail: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        semantic_digest: CugeoGeometryCudfDigest256 { bytes: [2; 32] },
        subject_id: 0,
        input0: 0,
        input1: 0,
        input2: 0,
        reference_offset: 0,
        reference_count: 0,
        semantic_offset: 0,
        semantic_count: 0,
        ..CugeoGeometryCudfProgramOperation::new()
    }
}

#[test]
fn s2_typed_comparisons_match_the_native_value_contract() {
    let decimal = input(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, false, 12, 2);
    let wide_decimal = input(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true, 38, 4);
    let timestamp = input(CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, false, 0, 0);
    let duration = input(CUGEO_GEOMETRY_CUDF_TYPE_DURATION, false, 0, 0);
    let int32 = input(CUGEO_GEOMETRY_CUDF_TYPE_INT32, false, 0, 0);
    let int64 = input(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false, 0, 0);
    let text = input(CUGEO_GEOMETRY_CUDF_TYPE_TEXT, true, 0, 0);
    let boolean = |nullable| output(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, nullable);

    // Scales may differ; nullability is the OR of the operands.
    assert!(validate_call_value_types(
        b"core:less_equal",
        b"decimal",
        &[decimal, wide_decimal],
        &boolean(true),
    ));
    assert!(!validate_call_value_types(
        b"core:less_equal",
        b"decimal",
        &[decimal, wide_decimal],
        &boolean(false),
    ));
    for (name, overload, operand) in [
        (
            b"core:less_than".as_slice(),
            b"timestamp".as_slice(),
            timestamp,
        ),
        (b"core:equal", b"duration", duration),
        (b"core:less_equal", b"int64", int64),
    ] {
        assert!(validate_call_value_types(
            name,
            overload,
            &[operand, operand],
            &boolean(false),
        ));
    }
    // An Int32/Int64 mix is never one family.
    assert!(!validate_call_value_types(
        b"core:less_equal",
        b"int64",
        &[int32, int64],
        &boolean(false),
    ));
    // in_list: one probe and one or more list items of the same family.
    assert!(validate_call_value_types(
        b"core:in_list",
        b"text_binary",
        &[text, text, text],
        &boolean(true),
    ));
    assert!(!validate_call_value_types(
        b"core:in_list",
        b"text_binary",
        &[text],
        &boolean(true),
    ));
    assert!(!validate_call_value_types(
        b"core:in_list",
        b"int64",
        &[int64, int32],
        &boolean(false),
    ));
    // An unknown in_list overload is rejected, not read as Duration.
    for overload in [b"interval".as_slice(), b"", b"geometry_geometry"] {
        assert!(!validate_call_value_types(
            b"core:in_list",
            overload,
            &[duration, duration],
            &boolean(false),
        ));
    }
    assert!(validate_call_value_types(
        b"core:in_list",
        b"duration",
        &[duration, duration],
        &boolean(false),
    ));
    assert!(scalar_call_null_contract_is_valid(b"core:in_list", 2));
    assert!(scalar_call_null_contract_is_valid(b"core:less_equal", 1));
}

#[test]
fn searched_geometry_case_matches_the_native_value_contract() {
    let condition = input(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, true, 0, 0);
    let nullable = input(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true, 0, 0);
    let required = input(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false, 0, 0);
    let int64 = input(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false, 0, 0);
    let geometry = |nullable| output(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, nullable);
    let case = |inputs: &[CugeoGeometryCudfSemanticRecord],
                result: &CugeoGeometryCudfProgramOperation| {
        validate_call_value_types(b"core:case_when", b"searched_geometry", inputs, result)
    };
    // Nullable exactly when either arm is; the condition's nullability is
    // not the result's.
    assert!(case(&[condition, nullable, required], &geometry(true)));
    assert!(case(&[condition, required, nullable], &geometry(true)));
    assert!(case(&[condition, required, required], &geometry(false)));
    assert!(!case(&[condition, nullable, required], &geometry(false)));
    assert!(!case(&[condition, required, required], &geometry(true)));
    // Geometry arms beside a Boolean condition, a Geometry result, three
    // operands.
    assert!(!case(&[condition, required, int64], &geometry(false)));
    assert!(!case(&[required, required, required], &geometry(false)));
    assert!(!case(&[condition, required], &geometry(false)));
    assert!(!case(
        &[condition, required, required],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false)
    ));
}

#[test]
fn coalesce_matches_the_native_value_contract() {
    let call = |overload: &[u8],
                inputs: &[CugeoGeometryCudfSemanticRecord],
                result: &CugeoGeometryCudfProgramOperation| {
        validate_call_value_types(b"core:coalesce", overload, inputs, result)
    };
    let int64 = |nullable| input(CUGEO_GEOMETRY_CUDF_TYPE_INT64, nullable, 0, 0);
    let decimal = |scale| input(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true, 12, scale);
    let mut decimal_result = output(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true);
    decimal_result.decimal_precision = 12;
    decimal_result.decimal_scale = 2;
    let wide = vec![int64(true); 1000];
    // NULL only where every operand is NULL, at any width.
    assert!(call(
        b"coalesce_value",
        &wide,
        &output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true)
    ));
    assert!(!call(
        b"coalesce_value",
        &wide,
        &output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false)
    ));
    let mut last_required = wide.clone();
    last_required[999] = int64(false);
    assert!(call(
        b"coalesce_value",
        &last_required,
        &output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, false)
    ));
    assert!(!call(
        b"coalesce_value",
        &last_required,
        &output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true)
    ));
    // Two or more operands of the result's one value type, scale included.
    assert!(!call(
        b"coalesce_value",
        &[int64(true)],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true)
    ));
    assert!(call(
        b"coalesce_value",
        &[decimal(2), decimal(2)],
        &decimal_result
    ));
    assert!(!call(
        b"coalesce_value",
        &[decimal(2), decimal(3)],
        &decimal_result
    ));
    assert!(!call(
        b"coalesce_value",
        &[
            int64(true),
            input(CUGEO_GEOMETRY_CUDF_TYPE_INT32, true, 0, 0)
        ],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true)
    ));
    // Each overload names its family.
    let float = input(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true, 0, 0);
    let geometry = input(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true, 0, 0);
    assert!(call(
        b"coalesce_float64",
        &[float, float],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true)
    ));
    assert!(!call(
        b"coalesce_value",
        &[float, float],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true)
    ));
    assert!(!call(
        b"coalesce_float64",
        &[int64(true), int64(true)],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true)
    ));
    assert!(call(
        b"coalesce_geometry",
        &[geometry, geometry],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true)
    ));
    assert!(!call(
        b"coalesce_geometry",
        &[geometry, float],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true)
    ));
    assert!(!call(
        b"coalesce_value",
        &[geometry, geometry],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true)
    ));
    // Another call's overload is not a COALESCE.
    assert!(!call(
        b"searched_value",
        &[int64(true), int64(true)],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true)
    ));
    assert!(!validate_call_value_types(
        b"core:case_when",
        b"coalesce_value",
        &[int64(true), int64(true)],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true)
    ));
    assert!(scalar_call_null_contract_is_valid(b"core:coalesce", 2));
    assert!(!scalar_call_null_contract_is_valid(b"core:coalesce", 1));
}

/// The ST_X / ST_Y argument profile reads the argument's
/// VALUE_INPUT contract, so it applies to stage programs and to FIELD
/// producers (a CTE column), not only to a call producer.
#[test]
fn ordinate_argument_profile_reads_the_value_contract() {
    use cugeo_geometry_plan::{Crs, Family, GeometryType, PropertyState, PropertyValue};
    let header = CugeoGeometryCudfSemanticRecord {
        kind: CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY,
        tag: CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL,
        arguments: [
            u64::from(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
            u64::from(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED),
            CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_NOT_APPLICABLE,
            0,
            CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT,
            CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED,
            CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE
                | (CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE << 8)
                | (CUGEO_GEOMETRY_CUDF_OUTPUT_CALLER_UNTIL_STREAM << 16),
            (1u64 << 32) | 1,
        ],
        ..CugeoGeometryCudfSemanticRecord::new()
    };
    validate_semantic_record_metadata(&header, b"", b"").unwrap();
    let float_hex = digest_lower_hex(value_type_digest(&ValueType::float64(true)).unwrap());
    let mut output = input(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true, 0, 0);
    output.kind = CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT;
    output.arguments[3] = u64::from(CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA);
    output.arguments[4] = u64::from(CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);
    output.text0 = CugeoGeometryCudfBytes {
        data: float_hex.as_ptr(),
        size: float_hex.len() as u64,
    };
    validate_semantic_record_metadata(&output, &float_hex, b"").unwrap();
    let operation = CugeoGeometryCudfProgramOperation {
        semantic_count: 3,
        ..CugeoGeometryCudfProgramOperation::new()
    };
    let accepts = |facts: (u32, i32, u64), hex: &[u8]| -> Result<bool, CAbiError> {
        let mut argument = input(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true, 0, 0);
        argument.arguments[3] = u64::from(CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA);
        argument.arguments[4] = u64::from(CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR);
        argument.geometry_family_mask = facts.0;
        argument.geometry_srid = facts.1;
        argument.geometry_flags = facts.2;
        argument.text0 = CugeoGeometryCudfBytes {
            data: hex.as_ptr(),
            size: hex.len() as u64,
        };
        validate_semantic_record_metadata(&argument, hex, b"")?;
        Ok(ordinate_argument_is_planar_point(
            &operation,
            &[header, argument, output],
            &[b"", hex, &float_hex],
        ))
    };
    for srid in [0_i32, 4326] {
        for (families, mask, accepted) in [
            (vec![Family::Point], CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true),
            (
                vec![Family::Point, Family::Polygon],
                CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                true,
            ),
            (
                vec![Family::Polygon],
                CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
                false,
            ),
        ] {
            let mut geometry = GeometryType::planar(families);
            if srid != 0 {
                geometry.properties[0].value =
                    PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                        producer: "postgis:srid".into(),
                        identity: srid.to_string(),
                    })));
            }
            let mut value = ValueType {
                data: DataType::Geometry(geometry),
                nullable: true,
            };
            let hex = digest_lower_hex(value_type_digest(&value).unwrap());
            let facts = (
                mask,
                srid,
                1 | (1 << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT),
            );
            assert_eq!(accepts(facts, &hex).unwrap(), accepted);
            assert!(!accepts((0, 0, 0), &hex).unwrap());
            value.nullable = false;
            let wrong_nullability = digest_lower_hex(value_type_digest(&value).unwrap());
            assert_eq!(
                accepts(facts, &wrong_nullability).unwrap_err().code(),
                CugeoGeometryCudfStatusCode::InvalidArgument
            );
            let DataType::Geometry(geometry) = &mut value.data else {
                unreachable!()
            };
            geometry.properties[0].value =
                PropertyState::Uniform(Some(PropertyValue::Text("EPSG:4326".into())));
            value.nullable = true;
            let wrong_property = digest_lower_hex(value_type_digest(&value).unwrap());
            assert_eq!(
                accepts(facts, &wrong_property).unwrap_err().code(),
                CugeoGeometryCudfStatusCode::InvalidArgument
            );
            assert!(accepts(facts, b"not a digest").is_err());
        }
    }
}

#[test]
fn aggregate_value_records_match_the_native_contract() {
    let digest = [b'a'; 64];
    let record = |tag: u32, argument: u32, result: u32, overflow: u64| {
        let mut record = input(argument, true, 0, 0);
        record.kind = CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE;
        record.tag = tag;
        record.arguments = [
            0,
            u64::from(argument),
            u64::from(result),
            overflow,
            1,
            1,
            0,
            0,
        ];
        record.text0 = CugeoGeometryCudfBytes {
            data: digest.as_ptr(),
            size: 64,
        };
        record.text1 = record.text0;
        record
    };
    let check = |record: CugeoGeometryCudfSemanticRecord| {
        validate_semantic_record_metadata(&record, &digest, &digest).is_ok()
    };
    let error = CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP;
    for (argument, result) in [
        (
            CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        ),
        (
            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
        ),
        (
            CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
            CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
        ),
        (
            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
        ),
        (
            CUGEO_GEOMETRY_CUDF_TYPE_DURATION,
            CUGEO_GEOMETRY_CUDF_TYPE_DURATION,
        ),
    ] {
        assert!(check(record(
            CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM,
            argument,
            result,
            error
        )));
        assert!(!check(record(
            CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM,
            argument,
            result,
            0
        )));
    }
    assert!(!check(record(
        CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM,
        CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        error
    )));
    assert!(!check(record(
        CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM,
        CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
        CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
        error
    )));
    for tag in [
        CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN,
        CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX,
    ] {
        assert!(check(record(
            tag,
            CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
            CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
            0
        )));
        assert!(check(record(
            tag,
            CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
            CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
            0
        )));
        assert!(!check(record(
            tag,
            CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            0
        )));
        // bool_and / bool_or: FALSE orders before TRUE.
        assert!(check(record(
            tag,
            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
            0
        )));
        // bytea orders by unsigned bytes, a proper prefix first.
        assert!(check(record(
            tag,
            CUGEO_GEOMETRY_CUDF_TYPE_BINARY,
            CUGEO_GEOMETRY_CUDF_TYPE_BINARY,
            0
        )));
        assert!(!check(record(
            tag,
            CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
            CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
            0
        )));
        assert!(!check(record(
            tag,
            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            error
        )));
    }
    assert!(!check(record(
        CUGEO_GEOMETRY_CUDF_AGGREGATE_AVERAGE,
        CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        0
    )));
    // The aggregate references admit SUM/MIN/MAX and UnionGeometry with one
    // argument each.
    let operation = CugeoGeometryCudfProgramOperation {
        input1: 0,
        input2: 1,
        ..output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true)
    };
    let reference = |kind, auxiliary| CugeoGeometryCudfProgramReference {
        kind,
        flags: 0,
        id: 1,
        auxiliary,
        ..CugeoGeometryCudfProgramReference::new()
    };
    for kind in [
        CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM,
        CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN,
        CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX,
        CUGEO_GEOMETRY_CUDF_AGGREGATE_UNION_GEOMETRY,
    ] {
        assert!(validate_aggregate_references(
            &operation,
            &[
                reference(CUGEO_GEOMETRY_CUDF_REF_AGGREGATE, u64::from(kind)),
                reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, 0)
            ],
            false
        ));
        assert!(!validate_aggregate_references(
            &operation,
            &[reference(
                CUGEO_GEOMETRY_CUDF_REF_AGGREGATE,
                u64::from(kind)
            )],
            false
        ));
    }
    assert!(!validate_aggregate_references(
        &operation,
        &[
            reference(
                CUGEO_GEOMETRY_CUDF_REF_AGGREGATE,
                u64::from(CUGEO_GEOMETRY_CUDF_AGGREGATE_UNION_GEOMETRY) + 1
            ),
            reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, 0)
        ],
        false
    ));
    // A stage-internal Aggregate names its outputs: key auxiliaries and
    // aggregate reference ids nonzero, at most u32::MAX and distinct; an
    // Aggregate that is its stage's output keeps key auxiliary 0.
    let keyed = CugeoGeometryCudfProgramOperation {
        input1: 2,
        input2: 1,
        ..output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true)
    };
    let named = |key0: u64, key1: u64, aggregate: u64| {
        [
            CugeoGeometryCudfProgramReference {
                auxiliary: key0,
                ..reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, 0)
            },
            CugeoGeometryCudfProgramReference {
                auxiliary: key1,
                ..reference(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, 0)
            },
            CugeoGeometryCudfProgramReference {
                id: aggregate,
                ..reference(CUGEO_GEOMETRY_CUDF_REF_AGGREGATE, 1)
            },
        ]
    };
    assert!(validate_aggregate_references(
        &keyed,
        &named(7, 9, 11),
        true
    ));
    assert!(!validate_aggregate_references(
        &keyed,
        &named(7, 9, 11),
        false
    ));
    assert!(validate_aggregate_references(
        &keyed,
        &named(0, 0, 11),
        false
    ));
    for (key0, key1, aggregate) in [
        (0, 0, 11),
        (7, 0, 11),
        (7, 9, 0),
        (7, 7, 11),
        (7, 9, 9),
        (7, u64::from(u32::MAX) + 1, 11),
    ] {
        assert!(
            !validate_aggregate_references(&keyed, &named(key0, key1, aggregate), true),
            "{key0} {key1} {aggregate}"
        );
    }
}

#[test]
fn stage_internal_projects_name_their_outputs() {
    // A Project that an Aggregate (or any operation other than FILTER,
    // SORT, TOP_K and LIMIT) of its stage consumes names its outputs.
    assert!(names_internal_outputs(
        CUGEO_GEOMETRY_CUDF_OP_PROJECT,
        [
            CUGEO_GEOMETRY_CUDF_OP_FIELD,
            CUGEO_GEOMETRY_CUDF_OP_AGGREGATE,
            CUGEO_GEOMETRY_CUDF_OP_TOP_K
        ]
    ));
    assert!(!names_internal_outputs(
        CUGEO_GEOMETRY_CUDF_OP_PROJECT,
        [
            CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL,
            CUGEO_GEOMETRY_CUDF_OP_TOP_K,
            CUGEO_GEOMETRY_CUDF_OP_LIMIT
        ]
    ));
    assert!(names_internal_outputs(
        CUGEO_GEOMETRY_CUDF_OP_AGGREGATE,
        [CUGEO_GEOMETRY_CUDF_OP_TOP_K]
    ));
    assert!(!names_internal_outputs(
        CUGEO_GEOMETRY_CUDF_OP_AGGREGATE,
        [CUGEO_GEOMETRY_CUDF_OP_FIELD]
    ));
    let project = CugeoGeometryCudfProgramOperation {
        operation_kind: CUGEO_GEOMETRY_CUDF_OP_PROJECT,
        input1: 2,
        ..output(CUGEO_GEOMETRY_CUDF_TYPE_INT64, true)
    };
    let item = |id: u64, auxiliary: u64| CugeoGeometryCudfProgramReference {
        kind: CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
        flags: 0,
        id,
        auxiliary,
        ..CugeoGeometryCudfProgramReference::new()
    };
    let items = |first: u64, second: u64| [item(1, first), item(2, second)];
    assert!(validate_operation_references(&project, &items(7, 9), true).is_ok());
    assert!(validate_operation_references(&project, &items(0, 0), false).is_ok());
    for (first, second, internal) in [
        (7, 9, false),
        (0, 9, true),
        (7, 7, true),
        (7, u64::from(u32::MAX) + 1, true),
    ] {
        assert!(
            validate_operation_references(&project, &items(first, second), internal).is_err(),
            "{first} {second} {internal}"
        );
    }
}

#[test]
fn q7_value_cross_contracts_accept_exact_shapes_and_reject_mutations() {
    let decimal = input(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true, 15, 5);
    let float = input(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true, 0, 0);
    let nonnull_float = input(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, false, 0, 0);
    let geometry = input(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true, 0, 0);
    let nonnull_geometry = input(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, false, 0, 0);

    assert!(validate_call_value_types(
        b"core:to_float64",
        b"numeric_to_float64",
        &[decimal],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true),
    ));
    // Any Decimal precision and scale converts; the result keeps the
    // operand's nullability.
    let wide_decimal = input(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, true, 30, 10);
    assert!(validate_call_value_types(
        b"core:to_float64",
        b"numeric_to_float64",
        &[wide_decimal],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true),
    ));
    assert!(!validate_call_value_types(
        b"core:to_float64",
        b"numeric_to_float64",
        &[wide_decimal],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, false),
    ));

    assert!(validate_call_value_types(
        b"spatial:make_line",
        b"point_point",
        &[geometry, nonnull_geometry],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true),
    ));
    assert!(!validate_call_value_types(
        b"spatial:make_line",
        b"point_point",
        &[geometry, float],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true),
    ));
    assert!(validate_call_value_types(
        b"spatial:length",
        b"geometry",
        &[geometry],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true),
    ));
    assert!(!validate_call_value_types(
        b"spatial:length",
        b"geometry",
        &[geometry],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, false),
    ));

    for overload in [
        b"float64_nonzero_literal".as_slice(),
        b"float64_nullif_zero",
    ] {
        assert!(validate_call_value_types(
            b"core:divide",
            overload,
            &[nonnull_float, float],
            &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true),
        ));
        assert!(!validate_call_value_types(
            b"core:divide",
            overload,
            &[nonnull_float, geometry],
            &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true),
        ));
    }
    assert!(validate_call_value_types(
        b"core:null_if",
        b"float64_equality",
        &[nonnull_float, nonnull_float],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true),
    ));
    assert!(!validate_call_value_types(
        b"core:null_if",
        b"float64_equality",
        &[nonnull_float, nonnull_float],
        &output(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, false),
    ));
}

#[test]
fn make_point_requires_float64_operands_and_strict_nullability() {
    for (left, right, nullable) in [
        (false, false, false),
        (true, false, true),
        (false, true, true),
        (true, true, true),
    ] {
        let inputs = [
            input(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, left, 0, 0),
            input(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, right, 0, 0),
        ];
        let check = |inputs: &[CugeoGeometryCudfSemanticRecord], nullable| {
            validate_call_value_types(
                b"spatial:make_point",
                b"float64_float64",
                inputs,
                &output(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, nullable),
            )
        };
        assert!(check(&inputs, nullable));
        assert!(!check(&inputs, !nullable));
        for index in 0..2 {
            let mut wrong_type = inputs;
            wrong_type[index] = input(CUGEO_GEOMETRY_CUDF_TYPE_INT64, [left, right][index], 0, 0);
            assert!(!check(&wrong_type, nullable));
        }
    }
}

#[test]
fn q7_null_cross_contracts_reject_mutated_contract_codes() {
    for name in [
        b"spatial:make_point".as_slice(),
        b"spatial:make_line".as_slice(),
        b"spatial:length",
        b"core:divide",
    ] {
        assert!(scalar_call_null_contract_is_valid(
            name,
            CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT
        ));
        assert!(!scalar_call_null_contract_is_valid(
            name,
            CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED
        ));
    }
    assert!(scalar_call_null_contract_is_valid(
        b"core:null_if",
        CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED
    ));
    assert!(!scalar_call_null_contract_is_valid(
        b"core:null_if",
        CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT
    ));
}

#[test]
fn wkb_output_takes_a_non_null_byte_order_and_only_a_null_binary_literal() {
    let text = |nullable| input(CUGEO_GEOMETRY_CUDF_TYPE_TEXT, nullable, 0, 0);
    for name in [b"spatial:as_binary".as_slice(), b"spatial:as_ewkb"] {
        for nullable in [false, true] {
            let geometry = input(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, nullable, 0, 0);
            let bytea = output(CUGEO_GEOMETRY_CUDF_TYPE_BINARY, nullable);
            assert!(validate_call_value_types(
                name,
                b"geometry_text",
                &[geometry, text(false)],
                &bytea,
            ));
            // A NULL byte order folds the call away before lowering.
            assert!(!validate_call_value_types(
                name,
                b"geometry_text",
                &[geometry, text(true)],
                &bytea,
            ));
        }
    }
    let literal = |valid| CugeoGeometryCudfProgramOperation {
        operation_kind: CUGEO_GEOMETRY_CUDF_OP_LITERAL,
        semantic_kind: CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL,
        type_digest: value_type_digest(&ValueType::binary(true)).unwrap(),
        value_valid: valid,
        ..output(CUGEO_GEOMETRY_CUDF_TYPE_BINARY, true)
    };
    assert!(validate_operation_semantic(&literal(0), b"", b"").is_ok());
    assert_eq!(
        validate_operation_semantic(&literal(1), b"", b"")
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::TypeMismatch
    );
}
