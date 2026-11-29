// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The value typing of exact arithmetic calls in a program (int4/int8
//! and numeric `+ - * / %`, and the integer to Decimal cast), against the
//! overload rules of `cugeo_geometry_plan::arithmetic`.

use super::*;
use cugeo_geometry_plan::{arithmetic, catalog::Operation, DataType};

const EXACT_CALLS: [&[u8]; 5] = [
    b"core:add",
    b"core:subtract",
    b"core:multiply",
    b"core:divide",
    b"core:modulo",
];

/// The logical type an input record describes, for Decimal with its
/// precision and scale (other exact types need no parameters).
fn input_type(input: &CugeoGeometryCudfSemanticRecord) -> Option<DataType> {
    match u32::try_from(input.arguments[1]).ok()? {
        CUGEO_GEOMETRY_CUDF_TYPE_INT32 => Some(DataType::Int32),
        CUGEO_GEOMETRY_CUDF_TYPE_INT64 => Some(DataType::Int64),
        CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC => Some(DataType::Numeric),
        CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL => Some(DataType::Decimal {
            precision: u8::try_from(input.arguments[5]).ok()?,
            scale: u8::try_from(input.arguments[6]).ok()?,
        }),
        _ => None,
    }
}

fn operation_type(operation: &CugeoGeometryCudfProgramOperation) -> Option<DataType> {
    match operation.logical_type {
        CUGEO_GEOMETRY_CUDF_TYPE_INT32 => Some(DataType::Int32),
        CUGEO_GEOMETRY_CUDF_TYPE_INT64 => Some(DataType::Int64),
        CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC => Some(DataType::Numeric),
        CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL => Some(DataType::Decimal {
            precision: u8::try_from(operation.decimal_precision).ok()?,
            scale: u8::try_from(operation.decimal_scale).ok()?,
        }),
        _ => None,
    }
}

/// `Some(valid)` for an exact arithmetic overload, `None` for any other
/// overload (validate_calls decides those).
pub(super) fn exact_call_value_types(
    name: &[u8],
    overload: &[u8],
    inputs: &[CugeoGeometryCudfSemanticRecord],
    operation: &CugeoGeometryCudfProgramOperation,
) -> Option<bool> {
    let any_nullable = u32::from(inputs.iter().any(|input| input.arguments[2] == 1));
    let result = operation_type(operation);
    if overload == b"integer_to_decimal" {
        return Some(
            name == b"core:to_decimal"
                && operation.nullable == any_nullable
                && inputs.len() == 1
                && input_type(&inputs[0])
                    .and_then(|data| arithmetic::integer_decimal(&data))
                    .is_some_and(|data| Some(data) == result),
        );
    }
    let exact = [
        arithmetic::INT32,
        arithmetic::INT64,
        arithmetic::DECIMAL,
        arithmetic::NUMERIC,
    ];
    if !exact
        .iter()
        .any(|candidate| candidate.as_bytes() == overload)
    {
        return None;
    }
    let operation_id = EXACT_CALLS
        .iter()
        .find(|call| **call == name)
        .and_then(|call| Operation::resolve(std::str::from_utf8(call).ok()?));
    let (Some(operation_id), [left, right]) = (operation_id, inputs) else {
        return Some(false);
    };
    let (Some(left), Some(right)) = (input_type(left), input_type(right)) else {
        return Some(false);
    };
    Some(
        operation.nullable == any_nullable
            && arithmetic::exact_overload(operation_id, &left, &right).is_some_and(
                |(expected, data)| expected.as_bytes() == overload && Some(data) == result,
            ),
    )
}
