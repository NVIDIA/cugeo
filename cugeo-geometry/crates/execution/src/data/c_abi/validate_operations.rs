// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn validate_operation_fixed_fields(
    operation: &CugeoGeometryCudfProgramOperation,
) -> Result<(), CAbiError> {
    let valid = match operation.operation_kind {
        CUGEO_GEOMETRY_CUDF_OP_UNIT
        | CUGEO_GEOMETRY_CUDF_OP_READ
        | CUGEO_GEOMETRY_CUDF_OP_LITERAL
        | CUGEO_GEOMETRY_CUDF_OP_PARAMETER => {
            operation.input0 == 0 && operation.input1 == 0 && operation.input2 == 0
        }
        CUGEO_GEOMETRY_CUDF_OP_PROJECT => {
            operation.input1 == operation.reference_count && operation.input2 == 0
        }
        CUGEO_GEOMETRY_CUDF_OP_FIELD => operation.input1 == 0 && operation.input2 == 0,
        CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL => {
            operation.input0 == operation.reference_count
                && operation.input1 == 0
                && operation.input2 == 0
        }
        CUGEO_GEOMETRY_CUDF_OP_FILTER => operation.input2 == 0,
        CUGEO_GEOMETRY_CUDF_OP_LIMIT => {
            operation.input0 != operation.subject_id && operation.input2 == 0
        }
        CUGEO_GEOMETRY_CUDF_OP_SCALARIZE => {
            operation.input0 != operation.subject_id
                && operation.input1 == 0
                && operation.input2 == 0
        }
        CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN | CUGEO_GEOMETRY_CUDF_OP_AGGREGATE => true,
        CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN => {
            operation.subject_id != operation.input0
                && operation.subject_id != operation.input1
                && operation.input0 != operation.input1
                && operation.input2 == 0
                && operation.reference_count == 2
        }
        CUGEO_GEOMETRY_CUDF_OP_SORT => {
            operation.input0 != operation.subject_id
                && operation.input1 == operation.reference_count
                && operation.input1 > 0
                && operation.input2 == 0
        }
        CUGEO_GEOMETRY_CUDF_OP_TOP_K => {
            operation.input1 == operation.reference_count && operation.input1 > 0
        }
        CUGEO_GEOMETRY_CUDF_OP_WINDOW => operation.input0 != operation.subject_id,
        CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION => {
            operation.subject_id == 0
                && operation.input0 == operation.reference_count
                && operation.input1 == 0
                && operation.input2 == 0
        }
        CUGEO_GEOMETRY_CUDF_OP_RESULT => {
            matches!(operation.input0, x if x == u64::from(CUGEO_GEOMETRY_CUDF_REF_RELATION) || x == u64::from(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE))
                && operation.input1 == 0
                && operation.input2 == 0
        }
        _ => false,
    };
    if !valid {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "opcode fixed fields",
        ));
    }
    Ok(())
}

pub(super) fn validate_operation_semantic(
    operation: &CugeoGeometryCudfProgramOperation,
    name: &[u8],
    detail: &[u8],
) -> Result<(), CAbiError> {
    let name_limit = if matches!(
        operation.semantic_kind,
        CUGEO_GEOMETRY_CUDF_SEMANTIC_READ
            | CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER
            | CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL
    ) {
        CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize
    } else {
        CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize
    };
    validate_text_span(
        operation.semantic_name,
        name,
        name_limit,
        true,
        "operation semantic name",
    )?;
    validate_text_span(
        operation.semantic_detail,
        detail,
        if operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL {
            CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize
        } else {
            CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES as usize
        },
        true,
        "operation semantic detail",
    )?;
    validate_digest(operation.semantic_digest, "operation semantic digest")?;
    validate_logical_type_contract(
        operation.logical_type,
        operation.decimal_precision,
        operation.decimal_scale,
        operation.time_unit,
        operation.timestamp_adjusted_to_utc,
        operation.type_digest,
        operation.nullable,
        matches!(
            operation.semantic_kind,
            CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE | CUGEO_GEOMETRY_CUDF_SEMANTIC_READ
        ),
        "operation logical type",
    )?;
    validate_bool(operation.value_valid, "operation semantic validity")?;
    let expected_kind = match operation.operation_kind {
        CUGEO_GEOMETRY_CUDF_OP_LITERAL => CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL,
        CUGEO_GEOMETRY_CUDF_OP_PARAMETER => CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER,
        CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL => CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL,
        CUGEO_GEOMETRY_CUDF_OP_READ => CUGEO_GEOMETRY_CUDF_SEMANTIC_READ,
        _ => CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE,
    };
    if operation.semantic_kind != expected_kind {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "operation semantic tag",
        ));
    }
    match operation.semantic_kind {
        CUGEO_GEOMETRY_CUDF_SEMANTIC_NONE
            if operation.logical_type == 0
                && operation.nullable == 0
                && operation.value_valid == 0
                && operation.value_bits == 0
                && name.is_empty()
                && detail.is_empty() =>
        {
            Ok(())
        }
        CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL => validate_scalar_payload(
            operation.logical_type,
            operation.type_digest,
            operation.value_valid,
            operation.value_bits,
            name,
            detail,
            operation.nullable == 1,
        ),
        CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER => {
            validate_scalar_type(operation.logical_type)?;
            if operation.value_valid != 0
                || operation.value_bits != 0
                || name.is_empty()
                || !detail.is_empty()
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "parameter semantic payload",
                ));
            }
            Ok(())
        }
        CUGEO_GEOMETRY_CUDF_SEMANTIC_CALL => {
            if !(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN..=CUGEO_GEOMETRY_CUDF_TYPE_DATE)
                .contains(&operation.logical_type)
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::TypeMismatch,
                    "call logical type",
                ));
            }
            let operation_name = std::str::from_utf8(name)
                .ok()
                .and_then(cugeo_geometry_plan::catalog::Operation::resolve);
            if operation_name.is_none_or(|resolved| {
                !usize::try_from(operation.input0).is_ok_and(|count| resolved.accepts_arity(count))
                    || !canonical_operation_overload(resolved, detail)
            }) || detail.is_empty()
                || operation.value_valid != 0
                || operation.value_bits != 0
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "call semantic payload",
                ));
            }
            Ok(())
        }
        CUGEO_GEOMETRY_CUDF_SEMANTIC_READ => {
            if operation.logical_type != 0
                || operation.nullable != 0
                || operation.value_valid != 0
                || operation.value_bits != 0
                || name.is_empty()
                || !detail.is_empty()
            {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "read semantic payload",
                ));
            }
            Ok(())
        }
        _ => Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "operation semantic payload",
        )),
    }
}

fn canonical_operation_overload(
    operation: cugeo_geometry_plan::catalog::Operation,
    detail: &[u8],
) -> bool {
    use cugeo_geometry_plan::catalog::Operation;
    match operation {
        Operation::Intersects
        | Operation::Contains
        | Operation::Within
        | Operation::Covers
        | Operation::CoveredBy => detail == b"geometry_geometry",
        Operation::DWithin => matches!(
            detail,
            b"geometry_geometry_float64"
                | b"geography_geography_float64"
                | b"geography_geography_float64_boolean"
        ),
        Operation::Distance => matches!(
            detail,
            b"geometry_geometry" | b"geography_geography" | b"geography_geography_boolean"
        ),
        Operation::ToGeography => detail == b"geometry",
        Operation::DistanceSphere => {
            matches!(detail, b"geometry_geometry" | b"geometry_geometry_radius")
        }
        Operation::X | Operation::Y => detail == b"point_geometry",
        Operation::MakeLine => detail == b"point_point",
        Operation::Intersection
        | Operation::Difference
        | Operation::Union
        | Operation::SymDifference => detail == b"geometry_geometry",
        Operation::CollectionExtract => detail == b"geometry_polygon_literal",
        Operation::Area | Operation::Length | Operation::Perimeter | Operation::IsEmpty => {
            detail == b"geometry"
        }
        Operation::UnaryUnion
        | Operation::ConvexHull
        | Operation::Centroid
        | Operation::Boundary
        | Operation::Envelope => detail == b"planar_geometry",
        Operation::Buffer => matches!(
            detail,
            b"geometry_float64" | b"geometry_float64_text" | b"geometry_float64_int32"
        ),
        Operation::NPoints
        | Operation::GeometryType
        | Operation::StGeometryType
        | Operation::XMin
        | Operation::YMin
        | Operation::XMax
        | Operation::YMax
        | Operation::Srid => detail == b"geometry",
        Operation::AsBinary | Operation::AsEwkb => matches!(detail, b"geometry" | b"geometry_text"),
        Operation::AsText | Operation::AsEwkt => matches!(detail, b"geometry" | b"geometry_int32"),
        Operation::Touches | Operation::Equals => detail == b"geometry_geometry",
        Operation::MakeValid => matches!(detail, b"geometry" | b"geometry_text"),
        Operation::Floor => detail == b"float64",
        Operation::ToText => detail == b"integer_to_text",
        Operation::TextConcat => detail == b"text_text",
        Operation::Replace => detail == b"text_text_text",
        Operation::Greatest | Operation::Least => matches!(
            detail,
            b"int32"
                | b"int64"
                | b"float64"
                | b"decimal"
                | b"numeric"
                | b"date"
                | b"timestamp"
                | b"duration"
        ),
        Operation::Extract | Operation::DatePart => detail == b"text_timestamp",
        Operation::And | Operation::Or | Operation::Not => detail == b"boolean",
        Operation::Equal | Operation::InList | Operation::NotDistinct => matches!(
            detail,
            b"boolean"
                | b"int32"
                | b"int64"
                | b"float64"
                | b"text_binary"
                | b"decimal"
                | b"numeric"
                | b"date"
                | b"timestamp"
                | b"duration"
        ),
        Operation::IsNull => detail == b"typed_value",
        Operation::LessThan | Operation::LessEqual => matches!(
            detail,
            b"int64" | b"float64" | b"decimal" | b"numeric" | b"date" | b"timestamp" | b"duration"
        ),
        Operation::MakePoint => detail == b"float64_float64",
        Operation::MakeEnvelope => detail == b"float64_float64_float64_float64",
        Operation::SetSrid => detail == b"geometry_srid_literal",
        Operation::Transform => detail == b"geometry_target_literal",
        Operation::GeomFromText => detail == b"text_literal_wkt",
        Operation::ToInt64 => detail == b"integer_to_int64",
        Operation::ToFloat64 => detail == b"numeric_to_float64",
        Operation::Add | Operation::Subtract | Operation::Multiply => {
            detail == b"float64"
                || matches!(
                    detail,
                    b"int32_int32" | b"int64_int64" | b"decimal_decimal" | b"numeric_numeric"
                )
        }
        Operation::Modulo => matches!(
            detail,
            b"int32_int32" | b"int64_int64" | b"decimal_decimal" | b"numeric_numeric"
        ),
        Operation::Divide => matches!(
            detail,
            b"float64_nonzero_literal"
                | b"float64_nullif_zero"
                | b"float64_checked"
                | b"int32_int32"
                | b"int64_int64"
                | b"numeric_numeric"
        ),
        Operation::ToNumeric => matches!(detail, b"integer_to_numeric" | b"decimal_to_numeric"),
        Operation::ToDecimal => detail == b"integer_to_decimal",
        Operation::NullIf => detail == b"float64_equality",
        Operation::CaseWhen => matches!(
            detail,
            b"searched_float64"
                | b"searched_float64_guarded_nonnull"
                | b"searched_value"
                | b"searched_geometry"
        ),
        Operation::Coalesce => matches!(
            detail,
            b"coalesce_float64" | b"coalesce_value" | b"coalesce_geometry"
        ),
        Operation::GeomFromWkb => matches!(detail, b"binary_wkb" | b"binary_wkb_srid_literal"),
        Operation::SubtractTimestamp => detail == b"timestamp_timestamp",
        Operation::DateTrunc => detail == b"text_timestamp",
        Operation::ToTimestamp => detail == b"date",
        Operation::AddDays | Operation::SubtractDays => detail == b"date_int32",
        Operation::SubtractDate => detail == b"date_date",
    }
}

fn validate_scalar_type(logical_type: u32) -> Result<(), CAbiError> {
    if !(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN..=CUGEO_GEOMETRY_CUDF_TYPE_TEXT).contains(&logical_type) {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::TypeMismatch,
            "scalar logical type",
        ));
    }
    Ok(())
}

fn validate_scalar_payload(
    logical_type: u32,
    type_digest: CugeoGeometryCudfDigest256,
    valid: u32,
    bits: u64,
    text: &[u8],
    detail: &[u8],
    nullable: bool,
) -> Result<(), CAbiError> {
    // A NULL Geometry literal carries no WKT (the generic NULL payload
    // below); a present one is validated WKT.
    if logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && valid == 1 {
        if nullable || bits != 0 {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "GeometryWkt literal representation",
            ));
        }
        let wkt = std::str::from_utf8(text).map_err(|_| {
            CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "GeometryWkt literal UTF-8",
            )
        })?;
        let inferred = cugeo_geometry_plan::geometry_wkt_literal_type(wkt).ok_or_else(|| {
            CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "GeometryWkt literal text",
            )
        })?;
        if value_type_digest(&inferred)? != type_digest {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "GeometryWkt literal type digest",
            ));
        }
        let DataType::Geometry(geometry) = inferred.data else {
            unreachable!()
        };
        let expected = if geometry.families == [Family::Point].into() {
            b"geometry_wkt_point_xy_srid_0".as_slice()
        } else if geometry.families == [Family::Polygon].into() {
            b"geometry_wkt_polygon_xy_srid_0".as_slice()
        } else {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "GeometryWkt literal family",
            ));
        };
        return (detail == expected).then_some(()).ok_or_else(|| {
            CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "GeometryWkt literal family/SRID contract",
            )
        });
    }
    // Literals also carry exact signed 64-bit Decimal coefficients,
    // Timestamp/Duration counts, signed Int32 Date day counts and a NULL
    // Binary (native program_validation_calls.cpp).
    if matches!(
        logical_type,
        CUGEO_GEOMETRY_CUDF_TYPE_BINARY | CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
    ) && valid != 0
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::TypeMismatch,
            "a Binary literal is only NULL",
        ));
    }
    if !matches!(
        logical_type,
        CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
            | CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP
            | CUGEO_GEOMETRY_CUDF_TYPE_DURATION
            | CUGEO_GEOMETRY_CUDF_TYPE_DATE
            | CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
            | CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
            | CUGEO_GEOMETRY_CUDF_TYPE_BINARY
    ) {
        validate_scalar_type(logical_type)?;
    }
    validate_bool(valid, "scalar validity")?;
    if valid == 0 {
        if !nullable || bits != 0 || !text.is_empty() || !detail.is_empty() {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::NullabilityMismatch,
                "null scalar payload",
            ));
        }
        return Ok(());
    }
    if !detail.is_empty()
        || (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && bits != 0)
        || (logical_type != CUGEO_GEOMETRY_CUDF_TYPE_TEXT && !text.is_empty())
        || (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN && bits > 1)
        || (matches!(
            logical_type,
            CUGEO_GEOMETRY_CUDF_TYPE_INT32 | CUGEO_GEOMETRY_CUDF_TYPE_DATE
        ) && i32::try_from(bits as i64).is_err())
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::TypeMismatch,
            "scalar payload",
        ));
    }
    Ok(())
}

// Execute parameters use the public execute status contract rather than the
// literal-record contract above. Their logical type is still a type failure,
// while every malformed validity or value representation is an invalid
// argument, including null payload bytes that should have been absent.
pub(super) fn validate_execute_parameter_payload(
    logical_type: u32,
    valid: u32,
    bits: u64,
    text: &[u8],
) -> Result<(), CAbiError> {
    validate_scalar_type(logical_type)?;
    if valid > 1
        || (valid == 0 && (bits != 0 || !text.is_empty()))
        || (valid != 0
            && ((logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && bits != 0)
                || (logical_type != CUGEO_GEOMETRY_CUDF_TYPE_TEXT && !text.is_empty())
                || (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN && bits > 1)
                || (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32
                    && i32::try_from(bits as i64).is_err())))
    {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "execute parameter payload",
        ));
    }
    Ok(())
}
