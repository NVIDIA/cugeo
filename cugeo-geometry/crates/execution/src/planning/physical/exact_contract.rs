// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The physical scalar contract of exact arithmetic calls (int4/int8
//! and numeric `+ - * / %`, and the integer to Decimal cast): the overload
//! names and result types of `cugeo_geometry_plan::arithmetic`, strict NULLs.

use cugeo_geometry_plan::{arithmetic, catalog::Operation, ValueType};

use super::capability::ValueContract;

/// Whether `overload` names an exact arithmetic overload.
pub(super) fn is_exact_overload(overload: &str) -> bool {
    [
        arithmetic::INT32,
        arithmetic::INT64,
        arithmetic::DECIMAL,
        arithmetic::NUMERIC,
        "integer_to_decimal",
    ]
    .contains(&overload)
}

/// Whether `operation`'s exact `overload` over `inputs` yields `output`
/// (nullable exactly when an operand is).
pub(super) fn exact_scalar_contract(
    operation: Operation,
    overload: &str,
    inputs: &[ValueContract],
    output: &ValueType,
) -> bool {
    let nullable = inputs.iter().any(|value| value.value_type().nullable);
    let expected = match (operation, inputs) {
        (Operation::ToDecimal, [value]) => arithmetic::integer_decimal(&value.value_type().data)
            .map(|data| ("integer_to_decimal", data)),
        (_, [left, right]) => {
            arithmetic::exact_overload(operation, &left.value_type().data, &right.value_type().data)
        }
        _ => None,
    };
    expected.is_some_and(|(name, data)| name == overload && *output == ValueType { data, nullable })
}
