// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use cugeo_geometry_plan::{arithmetic::MAX_DECIMAL_PRECISION, catalog::Operation};
use pyo3::{
    exceptions::PyOverflowError,
    types::{PyFloat, PyInt, PyString},
};
type Dependencies = Vec<(df::SourceKey, Py<RegisteredTable>)>;

pub(super) fn operand(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<(df::ColumnExpr, Dependencies)> {
    if let Ok(column) = value.extract::<PyRef<'_, ColumnExpr>>() {
        return Ok((
            column._intent.clone(),
            clone_dependencies(py, &column._registered),
        ));
    }
    let scalar = if value.is_none() {
        df::Scalar::Null
    } else if value.is_exact_instance_of::<PyBool>() {
        df::Scalar::Boolean(value.extract()?)
    } else if value.is_exact_instance_of::<PyInt>() {
        match value.extract::<i128>() {
            Ok(v) => df::Scalar::Integer(v.to_string()),
            Err(e) if e.is_instance_of::<PyOverflowError>(py) => df::Scalar::ExactOutOfBounds,
            Err(e) => return Err(e),
        }
    } else if value.is_exact_instance_of::<PyFloat>() {
        df::Scalar::Float64(value.extract::<f64>()?.to_bits())
    } else if value.is_exact_instance_of::<PyString>() {
        let text = value.cast::<PyString>()?.to_str()?;
        if text.len() > CompilerLimits::default().payload_bytes {
            return Err(intent_error(df::DataFrameError::LimitExceeded("payload")));
        }
        df::Scalar::Text(text.into())
    } else if value
        .get_type()
        .is(&py.import("decimal")?.getattr("Decimal")?)
    {
        if !value.call_method0("is_finite")?.extract::<bool>()? {
            df::Scalar::NonFiniteDecimal
        } else {
            let parts = value.call_method0("as_tuple")?;
            let digits = parts.getattr("digits")?;
            if digits.len()? > usize::from(MAX_DECIMAL_PRECISION) {
                df::Scalar::ExactOutOfBounds
            } else {
                let digits = digits
                    .extract::<Vec<u8>>()?
                    .into_iter()
                    .map(|v| char::from(b'0' + v))
                    .collect();
                df::Scalar::Decimal {
                    negative: parts.getattr("sign")?.extract::<u8>()? != 0,
                    digits,
                    exponent: parts.getattr("exponent")?.extract()?,
                }
            }
        }
    } else {
        return Err(PyTypeError::new_err(
            "operand must be ColumnExpr, exact bool/int/float/str, Decimal or None",
        ));
    };
    Ok((
        df::ColumnExpr::literal(scalar).map_err(intent_error)?,
        vec![],
    ))
}
fn call(operation: Operation, args: &[df::ColumnExpr]) -> PyResult<df::ColumnExpr> {
    df::ColumnExpr::call(operation, args).map_err(intent_error)
}
pub(super) fn binary(
    py: Python<'_>,
    left: &ColumnExpr,
    operation: &str,
    other: &Bound<'_, PyAny>,
    reflected: bool,
) -> PyResult<ColumnExpr> {
    let (right, dependencies) = operand(py, other)?;
    let mut args = [left._intent.clone(), right];
    if reflected {
        args.swap(0, 1);
    }
    let negate = operation == "ne";
    if matches!(operation, "gt" | "ge") {
        args.swap(0, 1);
    }
    let operation = match operation {
        "eq" | "ne" => Operation::Equal,
        "lt" | "gt" => Operation::LessThan,
        "le" | "ge" => Operation::LessEqual,
        "and" => Operation::And,
        "or" => Operation::Or,
        _ => return Err(PyValueError::new_err("unknown comparison")),
    };
    let mut registered = clone_dependencies(py, &left._registered);
    merge_dependencies(py, &mut registered, &dependencies);
    let intent = call(operation, &args)?;
    let intent = if negate {
        call(Operation::Not, &[intent])?
    } else {
        intent
    };
    Ok(ColumnExpr {
        _intent: intent,
        _registered: registered,
    })
}
pub(super) fn unary(py: Python<'_>, column: &ColumnExpr, operation: &str) -> PyResult<ColumnExpr> {
    let intent = match operation {
        "not" => call(Operation::Not, std::slice::from_ref(&column._intent))?,
        "is_null" | "is_not_null" => {
            let value = call(Operation::IsNull, std::slice::from_ref(&column._intent))?;
            if operation == "is_not_null" {
                call(Operation::Not, &[value])?
            } else {
                value
            }
        }
        _ => return Err(PyValueError::new_err("unknown unary operation")),
    };
    Ok(ColumnExpr {
        _intent: intent,
        _registered: clone_dependencies(py, &column._registered),
    })
}
