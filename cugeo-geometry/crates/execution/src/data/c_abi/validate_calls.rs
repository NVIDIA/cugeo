// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn validate_call_value_types(
    name: &[u8],
    overload: &[u8],
    inputs: &[CugeoGeometryCudfSemanticRecord],
    operation: &CugeoGeometryCudfProgramOperation,
) -> bool {
    let types = inputs
        .iter()
        .map(|input| input.arguments[1] as u32)
        .collect::<Vec<_>>();
    if name == b"core:not_distinct" {
        // NULL-safe equality over the operands of one core:equal overload;
        // never NULL.
        return operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
            && operation.nullable == 0
            && equality_operand_types(overload, &types);
    }
    if let Some(valid) = exact_call_value_types(name, overload, inputs, operation) {
        return valid;
    }
    if matches!(name, b"core:greatest" | b"core:least") {
        return min_max_value_types(overload, inputs, operation);
    }
    let any_nullable = u32::from(inputs.iter().any(|input| input.arguments[2] == 1));
    // Calendar arithmetic (native program_validation_calls.cpp): a Date widened
    // to a microsecond timestamp, Date +/- Int32 days, Date - Date as Int32 days.
    let calendar = match (name, overload) {
        (b"core:to_timestamp", b"date") => Some((
            [CUGEO_GEOMETRY_CUDF_TYPE_DATE].as_slice(),
            CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
        )),
        (b"core:add_days" | b"core:subtract_days", b"date_int32") => Some((
            [
                CUGEO_GEOMETRY_CUDF_TYPE_DATE,
                CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            ]
            .as_slice(),
            CUGEO_GEOMETRY_CUDF_TYPE_DATE,
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        )),
        (b"core:subtract_date", b"date_date") => Some((
            [CUGEO_GEOMETRY_CUDF_TYPE_DATE, CUGEO_GEOMETRY_CUDF_TYPE_DATE].as_slice(),
            CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        )),
        (
            b"core:to_timestamp" | b"core:add_days" | b"core:subtract_days" | b"core:subtract_date",
            _,
        ) => return false,
        _ => None,
    };
    if let Some((operands, result, unit)) = calendar {
        return types == operands
            && operation.logical_type == result
            && operation.time_unit == unit
            && operation.nullable == any_nullable;
    }
    // Typed comparisons require every operand to be
    // of the named family; decimal scales and timestamp units may differ
    // (exact comparison); `numeric` operands are each Decimal or Numeric.
    // in_list compares its first operand with one or more list operands.
    let list = name == b"core:in_list";
    if overload != b"boolean"
        && (list
            || matches!(
                overload,
                b"decimal" | b"numeric" | b"date" | b"timestamp" | b"duration"
            )
            || (matches!(overload, b"int32" | b"int64" | b"float64") && name == b"core:less_equal"))
    {
        let expected = match overload {
            b"int32" => CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            b"int64" => CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            b"float64" => CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
            b"text_binary" => CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
            b"decimal" => CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
            b"numeric" => CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
            b"date" => CUGEO_GEOMETRY_CUDF_TYPE_DATE,
            b"timestamp" => CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
            b"duration" => CUGEO_GEOMETRY_CUDF_TYPE_DURATION,
            // An unknown overload (in_list admits any detail here) names no
            // value family: reject it rather than defaulting to Duration.
            _ => return false,
        };
        let member = |value: u32| {
            value == expected
                || (overload == b"numeric" && value == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL)
        };
        return (if list {
            types.len() >= 2
        } else {
            types.len() == 2
        }) && types.iter().all(|value| member(*value))
            && matches!(
                name,
                b"core:equal" | b"core:in_list" | b"core:less_than" | b"core:less_equal"
            )
            && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
            && operation.nullable == any_nullable;
    }
    match overload {
        b"geography_geography_float64" | b"geography_geography_float64_boolean" => {
            name == b"spatial:dwithin"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                && operation.nullable == any_nullable
                && if overload == b"geography_geography_float64" {
                    types
                        == [
                            CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY,
                            CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY,
                            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                        ]
                } else {
                    types
                        == [
                            CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY,
                            CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY,
                            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
                        ]
                }
        }
        b"geography_geography" | b"geography_geography_boolean" => {
            name == b"spatial:distance"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                && operation.nullable == 1
                && if overload == b"geography_geography" {
                    types
                        == [
                            CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY,
                            CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY,
                        ]
                } else {
                    types
                        == [
                            CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY,
                            CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY,
                            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
                        ]
                }
        }
        b"geometry" if name == b"spatial:to_geography" => {
            types == [CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY]
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
                && operation.nullable == any_nullable
        }
        b"geometry_geometry" => {
            (if matches!(name, b"spatial:distance" | b"spatial:distance_sphere") {
                operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                    && operation.nullable == 1
            } else if matches!(
                name,
                b"spatial:intersection"
                    | b"spatial:difference"
                    | b"spatial:union"
                    | b"spatial:sym_difference"
            ) {
                operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                    && operation.nullable
                        == u32::from(inputs.iter().any(|input| input.arguments[2] == 1))
            } else {
                operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
            }) && types
                == [
                    CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                    CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                ]
        }
        b"geometry_geometry_float64" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                    ]
        }
        b"geometry_geometry_radius" => {
            name == b"spatial:distance_sphere"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                && operation.nullable == any_nullable
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                    ]
        }
        b"boolean" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                && matches!(
                    types.as_slice(),
                    [CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN]
                        | [
                            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
                            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                        ]
                )
        }
        b"typed_value" => {
            inputs.len() == 1 && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
        }
        b"int32" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_INT32,
                        CUGEO_GEOMETRY_CUDF_TYPE_INT32,
                    ]
        }
        b"int64" => {
            matches!(name, b"core:equal" | b"core:less_than")
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                && operation.nullable
                    == u32::from(inputs.iter().any(|input| input.arguments[2] == 1))
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_INT64,
                        CUGEO_GEOMETRY_CUDF_TYPE_INT64,
                    ]
        }
        b"float64" if name == b"core:floor" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                && operation.nullable == any_nullable
                && types == [CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64]
        }
        b"float64" => {
            (((name == b"core:equal" || name == b"core:less_than")
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN)
                || (matches!(name, b"core:add" | b"core:subtract" | b"core:multiply")
                    && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64))
                && operation.nullable
                    == u32::from(inputs.iter().any(|input| input.arguments[2] == 1))
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                    ]
        }
        b"text_binary" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                && types == [CUGEO_GEOMETRY_CUDF_TYPE_TEXT, CUGEO_GEOMETRY_CUDF_TYPE_TEXT]
        }
        b"integer_to_numeric" => {
            name == b"core:to_numeric"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
                && operation.nullable == any_nullable
                && matches!(
                    types.as_slice(),
                    [CUGEO_GEOMETRY_CUDF_TYPE_INT32] | [CUGEO_GEOMETRY_CUDF_TYPE_INT64]
                )
        }
        b"decimal_to_numeric" => {
            name == b"core:to_numeric"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
                && operation.nullable == any_nullable
                && types == [CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL]
        }
        b"integer_to_text" => {
            name == b"core:to_text"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                && operation.nullable == any_nullable
                && matches!(
                    types.as_slice(),
                    [CUGEO_GEOMETRY_CUDF_TYPE_INT32] | [CUGEO_GEOMETRY_CUDF_TYPE_INT64]
                )
        }
        b"text_text" => {
            name == b"core:text_concat"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                && operation.nullable == any_nullable
                && types == [CUGEO_GEOMETRY_CUDF_TYPE_TEXT, CUGEO_GEOMETRY_CUDF_TYPE_TEXT]
        }
        b"text_text_text" => {
            name == b"core:replace"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                && operation.nullable == any_nullable
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
                        CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
                        CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
                    ]
        }
        b"integer_to_int64" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64
                && types == [CUGEO_GEOMETRY_CUDF_TYPE_INT32]
        }
        b"numeric_to_float64" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                && operation.nullable == inputs[0].arguments[2] as u32
                && matches!(
                    types.as_slice(),
                    [CUGEO_GEOMETRY_CUDF_TYPE_INT32]
                        | [CUGEO_GEOMETRY_CUDF_TYPE_INT64]
                        | [CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64]
                        | [CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC]
                        | [CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL]
                )
        }
        b"binary_wkb" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && types == [CUGEO_GEOMETRY_CUDF_TYPE_BINARY]
        }
        b"binary_wkb_srid_literal" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_BINARY,
                        CUGEO_GEOMETRY_CUDF_TYPE_INT32,
                    ]
                && inputs[1].arguments[2] == 0
                && operation.nullable == inputs[0].arguments[2] as u32
        }
        // Units may differ: the difference is taken in microseconds.
        b"timestamp_timestamp" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DURATION
                && operation.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
                        CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
                    ]
        }
        b"point_geometry" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                && operation.nullable == 1
                && types == [CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY]
        }
        b"point_point" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && operation.nullable
                    == u32::from(inputs.iter().any(|input| input.arguments[2] == 1))
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                    ]
        }
        b"geometry" => {
            let (logical, always_nullable) = match name {
                b"spatial:is_empty" => (CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, false),
                b"spatial:npoints" | b"spatial:srid" => (CUGEO_GEOMETRY_CUDF_TYPE_INT32, false),
                b"spatial:as_binary" | b"spatial:as_ewkb" => {
                    (CUGEO_GEOMETRY_CUDF_TYPE_BINARY, false)
                }
                b"spatial:geometry_type"
                | b"spatial:st_geometry_type"
                | b"spatial:as_text"
                | b"spatial:as_ewkt" => (CUGEO_GEOMETRY_CUDF_TYPE_TEXT, false),
                // An EMPTY operand has no box.
                b"spatial:xmin" | b"spatial:ymin" | b"spatial:xmax" | b"spatial:ymax" => {
                    (CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, true)
                }
                // A row whose repair the reference engine cannot compute is NULL.
                b"spatial:make_valid" => (CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, true),
                _ => (CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, false),
            };
            operation.logical_type == logical
                && operation.nullable
                    == if always_nullable {
                        1
                    } else {
                        inputs[0].arguments[2] as u32
                    }
                && types == [CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY]
        }
        b"float64_float64" => {
            name == b"spatial:make_point"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && operation.nullable == any_nullable
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                    ]
        }
        b"float64_float64_float64_float64" => {
            name == b"spatial:make_envelope"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && operation.nullable == any_nullable
                && types == [CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64; 4]
        }
        b"geometry_float64" => {
            name == b"spatial:buffer"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && operation.nullable == any_nullable
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                    ]
        }
        b"geometry_float64_text" | b"geometry_float64_int32" => {
            name == b"spatial:buffer"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && operation.nullable == any_nullable
                && inputs.len() == 3
                && inputs[2].arguments[2] == 0
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                        if overload == b"geometry_float64_text" {
                            CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                        } else {
                            CUGEO_GEOMETRY_CUDF_TYPE_INT32
                        },
                    ]
        }
        b"geometry_srid_literal" => {
            name == b"spatial:set_srid"
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && operation.nullable == any_nullable
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_INT32,
                    ]
        }
        b"geometry_int32" => {
            matches!(name, b"spatial:as_text" | b"spatial:as_ewkt")
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                && operation.nullable == any_nullable
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_INT32,
                    ]
        }
        // ST_AsBinary/ST_AsEWKB's byte order and ST_MakeValid's parameters are
        // a non-null Text literal (a NULL one folds away).
        b"geometry_text" => {
            (matches!(name, b"spatial:as_binary" | b"spatial:as_ewkb")
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY
                && operation.nullable == inputs[0].arguments[2] as u32
                || name == b"spatial:make_valid"
                    && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                    && operation.nullable == 1)
                && inputs.len() == 2
                && inputs[1].arguments[2] == 0
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
                    ]
        }
        b"geometry_polygon_literal" | b"geometry_target_literal" => {
            matches!(name, b"spatial:transform" | b"spatial:collection_extract")
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && operation.nullable == any_nullable
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                        CUGEO_GEOMETRY_CUDF_TYPE_INT32,
                    ]
        }
        b"planar_geometry" => {
            matches!(
                name,
                b"spatial:unary_union"
                    | b"spatial:convex_hull"
                    | b"spatial:centroid"
                    | b"spatial:envelope"
                    | b"spatial:boundary"
            ) && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && operation.nullable == inputs[0].arguments[2] as u32
                && types == [CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY]
        }
        b"float64_nonzero_literal" | b"float64_nullif_zero" | b"float64_checked" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                && operation.nullable
                    == u32::from(inputs.iter().any(|input| input.arguments[2] == 1))
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                    ]
        }
        b"float64_equality" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                && operation.nullable == 1
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                    ]
        }
        b"searched_float64" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                && operation.nullable
                    == u32::from(inputs[1..].iter().any(|input| input.arguments[2] == 1))
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                    ]
        }
        b"searched_float64_guarded_nonnull" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                && operation.nullable == 0
                && inputs[0].arguments[2] == 0
                && inputs[1].arguments[2] == 0
                && inputs[2].arguments[2] == 1
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                    ]
        }
        // Both arms and the result share one value type (scale, unit).
        b"searched_value" => {
            let same = |input: &CugeoGeometryCudfSemanticRecord| {
                input.arguments[1] == u64::from(operation.logical_type)
                    && input.arguments[5] == u64::from(operation.decimal_precision as u32)
                    && input.arguments[6] == u64::from(operation.decimal_scale as u32)
                    && input.arguments[7]
                        == (u64::from(operation.time_unit)
                            | (u64::from(operation.timestamp_adjusted_to_utc) << 32))
            };
            inputs.len() == 3
                && types[0] == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                && matches!(
                    operation.logical_type,
                    CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                        | CUGEO_GEOMETRY_CUDF_TYPE_INT32
                        | CUGEO_GEOMETRY_CUDF_TYPE_INT64
                        | CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
                        | CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
                        | CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                        | CUGEO_GEOMETRY_CUDF_TYPE_DATE
                        | CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP
                        | CUGEO_GEOMETRY_CUDF_TYPE_DURATION
                )
                && same(&inputs[1])
                && same(&inputs[2])
                && operation.nullable
                    == u32::from(inputs[1..].iter().any(|input| input.arguments[2] == 1))
        }
        // Geometry arms; the arm facts and the result's geometry type are the
        // capability contract's (case_geometry_type).
        b"searched_geometry" => {
            types
                == [
                    CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
                    CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                    CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                ]
                && operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                && operation.nullable
                    == u32::from(inputs[1..].iter().any(|input| input.arguments[2] == 1))
        }
        // Every operand and the result share one value type (scale, unit; the
        // geometry facts are the capability contract's); the result is NULL
        // only where every operand is.
        b"coalesce_float64" | b"coalesce_value" | b"coalesce_geometry"
            if name == b"core:coalesce" =>
        {
            let same = |input: &CugeoGeometryCudfSemanticRecord| {
                input.arguments[1] == u64::from(operation.logical_type)
                    && input.arguments[5] == u64::from(operation.decimal_precision as u32)
                    && input.arguments[6] == u64::from(operation.decimal_scale as u32)
                    && input.arguments[7]
                        == (u64::from(operation.time_unit)
                            | (u64::from(operation.timestamp_adjusted_to_utc) << 32))
            };
            let family = match overload {
                b"coalesce_float64" => operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                b"coalesce_geometry" => operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
                _ => matches!(
                    operation.logical_type,
                    CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN
                        | CUGEO_GEOMETRY_CUDF_TYPE_INT32
                        | CUGEO_GEOMETRY_CUDF_TYPE_INT64
                        | CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
                        | CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
                        | CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                        | CUGEO_GEOMETRY_CUDF_TYPE_DATE
                        | CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP
                        | CUGEO_GEOMETRY_CUDF_TYPE_DURATION
                ),
            };
            inputs.len() >= 2
                && family
                && (if overload == b"coalesce_geometry" {
                    types
                        .iter()
                        .all(|value| *value == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
                } else {
                    inputs.iter().all(same)
                })
                && operation.nullable
                    == u32::from(inputs.iter().all(|input| input.arguments[2] == 1))
        }
        b"text_timestamp" if name != b"core:date_trunc" => {
            operation.logical_type
                == if name == b"core:extract" {
                    CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
                } else {
                    CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
                }
                && matches!(name, b"core:extract" | b"core:date_part")
                && operation.nullable == inputs[1].arguments[2] as u32
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
                        CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
                    ]
                && inputs[0].arguments[2] == 0
        }
        b"text_timestamp" => {
            operation.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP
                && operation.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND
                && operation.nullable == inputs[1].arguments[2] as u32
                && types
                    == [
                        CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
                        CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
                    ]
                && inputs[0].arguments[2] == 0
        }
        _ => false,
    }
}

/// GREATEST / LEAST (native program_validation_functions.cpp): two or more
/// operands and the result share one ordered value type (scale, unit) named
/// by the overload; the result is nullable only if every operand is.
fn min_max_value_types(
    overload: &[u8],
    inputs: &[CugeoGeometryCudfSemanticRecord],
    operation: &CugeoGeometryCudfProgramOperation,
) -> bool {
    let expected = match overload {
        b"int32" => CUGEO_GEOMETRY_CUDF_TYPE_INT32,
        b"int64" => CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        b"float64" => CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
        b"decimal" => CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
        b"numeric" => CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
        b"date" => CUGEO_GEOMETRY_CUDF_TYPE_DATE,
        b"timestamp" => CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
        b"duration" => CUGEO_GEOMETRY_CUDF_TYPE_DURATION,
        _ => return false,
    };
    let same = |input: &CugeoGeometryCudfSemanticRecord| {
        input.arguments[1] == u64::from(operation.logical_type)
            && input.arguments[5] == u64::from(operation.decimal_precision as u32)
            && input.arguments[6] == u64::from(operation.decimal_scale as u32)
            && input.arguments[7]
                == (u64::from(operation.time_unit)
                    | (u64::from(operation.timestamp_adjusted_to_utc) << 32))
    };
    inputs.len() >= 2
        && operation.logical_type == expected
        && inputs.iter().all(same)
        && operation.nullable == u32::from(inputs.iter().all(|input| input.arguments[2] == 1))
}

pub(super) fn scalar_call_null_contract_is_valid(name: &[u8], nulls: u64) -> bool {
    match name {
        // in_list is SQL three-valued: a NULL list item makes a miss NULL.
        b"core:and" | b"core:or" | b"core:not" | b"core:is_null" | b"core:in_list"
        | b"core:not_distinct" => nulls == 2,
        b"spatial:intersects"
        | b"spatial:contains"
        | b"spatial:within"
        | b"spatial:covers"
        | b"spatial:covered_by"
        | b"spatial:dwithin"
        | b"spatial:distance"
        | b"spatial:distance_sphere"
        | b"spatial:x"
        | b"spatial:y"
        | b"spatial:make_line"
        | b"spatial:make_point"
        | b"spatial:make_envelope"
        | b"spatial:length"
        | b"spatial:perimeter"
        | b"spatial:intersection"
        | b"spatial:convex_hull"
        | b"spatial:area"
        | b"spatial:is_empty"
        | b"spatial:centroid"
        | b"spatial:envelope"
        | b"spatial:boundary"
        | b"spatial:buffer"
        | b"spatial:set_srid"
        | b"spatial:unary_union"
        | b"spatial:collection_extract"
        | b"spatial:transform"
        | b"spatial:npoints"
        | b"spatial:geometry_type"
        | b"spatial:st_geometry_type"
        | b"spatial:as_text"
        | b"spatial:as_ewkt"
        | b"spatial:srid"
        | b"spatial:as_binary"
        | b"spatial:as_ewkb"
        | b"spatial:xmin"
        | b"spatial:ymin"
        | b"spatial:xmax"
        | b"spatial:ymax"
        | b"spatial:touches"
        | b"spatial:equals"
        | b"spatial:difference"
        | b"spatial:union"
        | b"spatial:sym_difference"
        | b"spatial:make_valid"
        | b"core:floor"
        | b"core:extract"
        | b"core:date_part"
        | b"core:divide"
        | b"core:modulo"
        | b"core:multiply"
        | b"core:to_numeric"
        | b"core:to_decimal"
        | b"core:equal"
        | b"core:less_than"
        | b"core:less_equal"
        | b"core:to_int64"
        | b"core:to_text"
        | b"core:text_concat"
        | b"core:replace"
        | b"core:to_float64"
        | b"core:add"
        | b"core:subtract"
        | b"core:subtract_timestamp"
        | b"core:to_timestamp"
        | b"core:add_days"
        | b"core:subtract_days"
        | b"core:subtract_date"
        | b"core:date_trunc"
        | b"spatial:geom_from_wkb"
        | b"spatial:to_geography" => nulls == 1,
        b"core:null_if" | b"core:case_when" | b"core:greatest" | b"core:least"
        | b"core:coalesce" => nulls == 2,
        _ => false,
    }
}

pub(super) fn capability_cross_contract_is_valid(
    operation: &CugeoGeometryCudfProgramOperation,
    capability: &CugeoGeometryCudfSemanticRecord,
) -> bool {
    let domain = capability.arguments[0];
    let ordering = capability.arguments[1];
    let row = capability.arguments[2];
    let nulls = capability.arguments[4];
    let c = |value: u32| u64::from(value);
    match operation.operation_kind {
        CUGEO_GEOMETRY_CUDF_OP_UNIT => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_UNIT,
                    CUGEO_GEOMETRY_CUDF_NULL_NOT_APPLICABLE,
                )
        }
        CUGEO_GEOMETRY_CUDF_OP_READ => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SOURCE,
                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY,
                )
        }
        CUGEO_GEOMETRY_CUDF_OP_PROJECT => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY,
                )
        }
        CUGEO_GEOMETRY_CUDF_OP_FILTER => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                    CUGEO_GEOMETRY_CUDF_NULL_FILTER_KEEPS_TRUE,
                )
        }
        CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN,
                    CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED,
                )
        }
        CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN => {
            (domain, ordering, row, capability.arguments[3])
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_CANONICAL_PAIRS),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN,
                    CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE,
                )
                && (nulls == CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY
                    || nulls == CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST)
        }
        CUGEO_GEOMETRY_CUDF_OP_AGGREGATE => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_GROUP,
                    CUGEO_GEOMETRY_CUDF_NULL_GROUPS_TOGETHER,
                )
        }
        CUGEO_GEOMETRY_CUDF_OP_SORT | CUGEO_GEOMETRY_CUDF_OP_TOP_K => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY,
                )
        }
        CUGEO_GEOMETRY_CUDF_OP_WINDOW => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY,
                )
        }
        CUGEO_GEOMETRY_CUDF_OP_LIMIT => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY,
                )
        }
        CUGEO_GEOMETRY_CUDF_OP_SCALARIZE => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SCALARIZE,
                    CUGEO_GEOMETRY_CUDF_NULL_SCALARIZE_EMPTY_TO_NULL,
                )
        }
        CUGEO_GEOMETRY_CUDF_OP_FIELD
        | CUGEO_GEOMETRY_CUDF_OP_LITERAL
        | CUGEO_GEOMETRY_CUDF_OP_PARAMETER
        | CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL => {
            ((domain == c(CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR)
                && ordering == c(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED)
                && row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_NOT_APPLICABLE)
                || (domain != c(CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR)
                    && ordering == c(CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT)
                    && row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN))
                && (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL
                    || nulls == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY)
        }
        CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION => {
            ordering == c(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED)
                && row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_NOT_APPLICABLE
                && nulls == CUGEO_GEOMETRY_CUDF_NULL_NOT_APPLICABLE
        }
        CUGEO_GEOMETRY_CUDF_OP_RESULT => {
            (domain, ordering, row, nulls)
                == (
                    c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS),
                    c(CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT),
                    CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_INPUT,
                    CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY,
                )
                || (domain == c(CUGEO_GEOMETRY_CUDF_DOMAIN_SCALAR)
                    && ordering == c(CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED)
                    && row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_NOT_APPLICABLE
                    && matches!(nulls, x if x == CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED || x == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY))
                || ((c(CUGEO_GEOMETRY_CUDF_DOMAIN_ROWS)..=c(CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR))
                    .contains(&domain)
                    && ordering == c(CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT)
                    && row == CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_PRESERVE_DOMAIN
                    && matches!(nulls, x if x == CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED || x == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY))
        }
        _ => false,
    }
}

pub(super) fn validate_requirement_record_tail(
    records: &[CugeoGeometryCudfSemanticRecord],
    text0: &[&[u8]],
    text1: &[&[u8]],
    references: &[CugeoGeometryCudfProgramReference],
) -> bool {
    if references.is_empty()
        || references
            .iter()
            .any(|reference| reference.kind != CUGEO_GEOMETRY_CUDF_REF_REQUIREMENT)
    {
        return false;
    }
    let mut cursor = 0usize;
    for reference in references {
        let Some(requirement) = records.get(cursor) else {
            return false;
        };
        if requirement.kind != CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT
            || requirement.arguments[0] != reference.id
            || reference.auxiliary != 0
            || (requirement.tag == 5) != matches!(requirement.arguments[1], 1 | 2)
            || text1[cursor].is_empty()
        {
            return false;
        }
        cursor += 1;
        let Some(subject) = records.get(cursor) else {
            return false;
        };
        if subject.kind != CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND || subject.tag != 2 {
            return false;
        }
        cursor += 1;
        let Some(domain) = records.get(cursor) else {
            return false;
        };
        if domain.kind != CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN {
            return false;
        }
        let canonical_subject = if requirement.arguments[6] == 1 {
            subject.arguments[0] == 2 && subject.arguments[1] == requirement.arguments[7]
        } else {
            (domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS
                || (domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR && domain.arguments[2] == 1))
                && subject.arguments[0] == 3
                && subject.arguments[1] == domain.arguments[0]
        };
        if !canonical_subject {
            return false;
        }
        cursor += 1;
        if domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR {
            if records.get(cursor).is_none_or(|record| {
                record.kind != CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY
                    || !pair_domain_policy_is_valid(domain, record)
            }) {
                return false;
            }
            cursor += 1;
        }
        let operand_start = cursor;
        while records.get(cursor).is_some_and(|record| {
            record.kind == CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND && record.tag == 1
        }) {
            if records[cursor].arguments[0] != (cursor - operand_start) as u64 {
                return false;
            }
            cursor += 1;
        }
        let operand_count = cursor - operand_start;
        if (requirement.arguments[3] == 1 && operand_count != 0)
            || (requirement.arguments[3] == 2 && operand_count == 0)
        {
            return false;
        }
        for ordinal in 0..requirement.arguments[5] as usize {
            let Some(dependency) = records.get(cursor) else {
                return false;
            };
            if dependency.kind != CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND
                || !(101..=106).contains(&dependency.tag)
                || dependency.arguments[0] != ordinal as u64
            {
                return false;
            }
            cursor += 1;
        }
    }
    cursor == records.len() && text0.len() == records.len() && text1.len() == records.len()
}

pub(super) fn validate_result_record_tail(
    operation: &CugeoGeometryCudfProgramOperation,
    tail: &[CugeoGeometryCudfSemanticRecord],
    text0: &[&[u8]],
    text1: &[&[u8]],
    capability: &CugeoGeometryCudfSemanticRecord,
    inputs: &[CugeoGeometryCudfSemanticRecord],
    outputs: &[CugeoGeometryCudfSemanticRecord],
) -> bool {
    let Some(result) = tail.first() else {
        return false;
    };
    if result.kind != CUGEO_GEOMETRY_CUDF_RECORD_RESULT
        || !matches!(result.arguments[0], x if x == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR) || x == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR) || x == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION))
        || result.arguments[1] > 1
        || text0[0].is_empty()
        || text1[0].is_empty()
    {
        return false;
    }
    let mut cursor = 1;
    if result.arguments[1] == 1 {
        if tail.get(cursor).is_none_or(|record| {
            record.kind != CUGEO_GEOMETRY_CUDF_RECORD_RESULT || record.tag != 2
        }) {
            return false;
        }
        cursor += 1;
    }
    if operation.input0 == u64::from(CUGEO_GEOMETRY_CUDF_REF_RELATION) {
        return cursor == tail.len()
            && result.arguments[0] == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_RELATION)
            && (
                capability.arguments[0],
                capability.arguments[1],
                capability.arguments[2],
            ) == (2, 2, 5)
            && capability.arguments[4] == 5;
    }
    if operation.input0 != u64::from(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE) {
        return false;
    }
    let Some(domain) = tail.get(cursor) else {
        return false;
    };
    if domain.kind != CUGEO_GEOMETRY_CUDF_RECORD_DOMAIN {
        return false;
    }
    let domain_class = domain.tag as u64;
    cursor += 1;
    if domain.tag == CUGEO_GEOMETRY_CUDF_DOMAIN_PAIR {
        if tail.get(cursor).is_none_or(|record| {
            record.kind != CUGEO_GEOMETRY_CUDF_RECORD_PAIR_POLICY
                || !pair_domain_policy_is_valid(domain, record)
        }) {
            return false;
        }
        cursor += 1;
    }
    let shape_domain_valid = match result.arguments[0] {
        x if x == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR) => domain_class == 1,
        x if x == u64::from(CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR) => domain_class != 1,
        _ => false,
    } && capability.arguments[0] == domain_class
        && ((domain_class == 1 && (capability.arguments[1], capability.arguments[2]) == (1, 1))
            || (domain_class != 1 && (capability.arguments[1], capability.arguments[2]) == (2, 2)));
    let value_conversion_valid = tail.get(cursor).is_some_and(|record| {
        if record.kind != CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION {
            return false;
        }
        let ([input], [output]) = (inputs, outputs) else {
            return false;
        };
        match record.tag {
            CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE => {
                capability.arguments[4] == CUGEO_GEOMETRY_CUDF_NULL_PRESERVES_VALIDITY
                    && value_contract_equal(input, output)
            }
            CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_FALSE => {
                capability.arguments[4] == CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED
                    && input.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN)
                    && output.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN)
                    && output.arguments[2] == 0
                    && value_data_contract_equal(input, output)
            }
            _ => false,
        }
    });
    shape_domain_valid && value_conversion_valid && cursor + 1 == tail.len()
}

/// `internal`: the operation is a stage program Aggregate or Project that
/// names its outputs (`names_internal_outputs`).
pub(super) fn validate_operation_references(
    operation: &CugeoGeometryCudfProgramOperation,
    references: &[CugeoGeometryCudfProgramReference],
    internal: bool,
) -> Result<(), CAbiError> {
    let valid = match operation.operation_kind {
        CUGEO_GEOMETRY_CUDF_OP_PROJECT => {
            references.len() as u64 == operation.input1
                && references.iter().all(|r| {
                    r.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE
                        && if internal {
                            r.auxiliary != 0 && r.auxiliary <= u64::from(u32::MAX)
                        } else {
                            r.auxiliary == 0
                        }
                })
                && (!internal
                    || references
                        .iter()
                        .map(|r| r.auxiliary)
                        .collect::<BTreeSet<_>>()
                        .len()
                        == references.len())
        }
        CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL => {
            references.len() as u64 == operation.input0
                && references
                    .iter()
                    .all(|r| r.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE && r.auxiliary == 0)
        }
        CUGEO_GEOMETRY_CUDF_OP_AGGREGATE => {
            validate_aggregate_references(operation, references, internal)
        }
        CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN => {
            references.len() == 2
                && references.iter().all(|reference| {
                    reference.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE && reference.auxiliary == 0
                })
        }
        CUGEO_GEOMETRY_CUDF_OP_SORT | CUGEO_GEOMETRY_CUDF_OP_TOP_K => {
            references.len() as u64 == operation.input1
                && !references.is_empty()
                && references.iter().all(|reference| {
                    let direction = (reference.auxiliary >> 32) as u32;
                    let nulls = reference.auxiliary as u32;
                    reference.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE
                        && matches!(
                            direction,
                            CUGEO_GEOMETRY_CUDF_SORT_ASCENDING
                                | CUGEO_GEOMETRY_CUDF_SORT_DESCENDING
                        )
                        && matches!(
                            nulls,
                            CUGEO_GEOMETRY_CUDF_NULLS_FIRST | CUGEO_GEOMETRY_CUDF_NULLS_LAST
                        )
                })
                && references
                    .iter()
                    .map(|reference| reference.id)
                    .collect::<BTreeSet<_>>()
                    .len()
                    == references.len()
        }
        CUGEO_GEOMETRY_CUDF_OP_WINDOW => window_functions(operation, references).is_some(),
        CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION => {
            references.len() as u64 == operation.input0
                && references
                    .iter()
                    .all(|r| r.kind == CUGEO_GEOMETRY_CUDF_REF_REQUIREMENT && r.auxiliary == 0)
        }
        _ => references.is_empty(),
    };
    if !valid {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "opcode reference layout",
        ));
    }
    Ok(())
}

/// A stage-internal Aggregate (`internal`) names its outputs, which no
/// boundary lists: key reference k's auxiliary is key k's output field id and
/// each aggregate reference id is its aggregate's output field id, all nonzero,
/// at most `u32::MAX` and distinct. Every other key auxiliary is 0.
pub(super) fn validate_aggregate_references(
    operation: &CugeoGeometryCudfProgramOperation,
    references: &[CugeoGeometryCudfProgramReference],
    internal: bool,
) -> bool {
    let keys = operation.input1 as usize;
    if references.len() < keys
        || references[..keys].iter().any(|reference| {
            reference.kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE
                || (!internal && reference.auxiliary != 0)
        })
    {
        return false;
    }
    if internal {
        let outputs = references[..keys]
            .iter()
            .map(|reference| reference.auxiliary)
            .chain(
                references[keys..]
                    .iter()
                    .filter(|reference| reference.kind == CUGEO_GEOMETRY_CUDF_REF_AGGREGATE)
                    .map(|reference| reference.id),
            )
            .collect::<Vec<_>>();
        if outputs
            .iter()
            .any(|id| *id == 0 || *id > u64::from(u32::MAX))
            || outputs.iter().collect::<BTreeSet<_>>().len() != outputs.len()
        {
            return false;
        }
    }
    let mut cursor = keys;
    for _ in 0..operation.input2 {
        let Some(aggregate) = references.get(cursor) else {
            return false;
        };
        // COUNT_ROWS=1, COUNT_VALID=2, AVERAGE=3, COLLECT_GEOMETRY=4, SUM=5,
        // MIN=6, MAX=7, UNION_GEOMETRY=8; every kind but COUNT_ROWS carries
        // one argument.
        if aggregate.kind != CUGEO_GEOMETRY_CUDF_REF_AGGREGATE
            || !matches!(aggregate.auxiliary, 1..=8)
        {
            return false;
        }
        cursor += 1;
        if matches!(aggregate.auxiliary, 2..=8) {
            if references.get(cursor).is_none_or(|reference| {
                reference.kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE || reference.auxiliary != 0
            }) {
                return false;
            }
            cursor += 1;
        }
    }
    cursor == references.len()
}

/// The two operand types of the core:equal overload `overload`: one family,
/// any Decimal scales or timestamp/interval units, `numeric` each Decimal or
/// Numeric.
fn equality_operand_types(overload: &[u8], types: &[u32]) -> bool {
    let family = match overload {
        b"boolean" => CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
        b"int32" => CUGEO_GEOMETRY_CUDF_TYPE_INT32,
        b"int64" => CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        b"float64" => CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
        b"text_binary" => CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
        b"decimal" => CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
        b"numeric" => CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
        b"date" => CUGEO_GEOMETRY_CUDF_TYPE_DATE,
        b"timestamp" => CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
        b"duration" => CUGEO_GEOMETRY_CUDF_TYPE_DURATION,
        _ => return false,
    };
    types.len() == 2
        && types.iter().all(|value| {
            *value == family
                || (family == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC
                    && *value == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL)
        })
}
