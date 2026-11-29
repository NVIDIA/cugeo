// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    intent::{add, Cost, Expression, Field},
    ColumnExpr, DataFrameError as E, LazyFrame, Result,
};
use cugeo_geometry_plan::{arithmetic::*, catalog::Operation, CompilerLimits, Literal, ValueType};
use std::{collections::HashSet, sync::Arc};

/// Exact frontend tags. Integer text contains a sign and decimal digits; Decimal
/// carries finite tuple parts. Float64 is IEEE bits; NULL is contextual.
pub enum Scalar {
    Null,
    Boolean(bool),
    Integer(String),
    Float64(u64),
    Text(String),
    Decimal {
        negative: bool,
        digits: String,
        exponent: i64,
    },
    ExactOutOfBounds,
    NonFiniteDecimal,
}
impl ColumnExpr {
    /// # Errors
    /// Returns `Decimal` for invalid/out-of-bounds finite decimals, `UnsupportedScalar`
    /// for nonfinite decimals, or construction-limit errors.
    pub fn literal(value: Scalar) -> Result<Self> {
        let typed =
            |value, value_type| Some(OperandRecipe::Replace(TypedLiteral { value, value_type }));
        let decimal = |negative, digits: &str, exponent| -> Result<Option<OperandRecipe>> {
            Cost::leaf(digits.len()).check(&CompilerLimits::default())?;
            let value = decimal_from_parts(negative, digits, exponent).map_err(E::Decimal)?;
            Ok(Some(reify_exact_decimal(&value).map_err(E::Decimal)?))
        };
        let recipe = match value {
            Scalar::Null => None,
            Scalar::Boolean(v) => typed(Literal::Boolean(v), ValueType::boolean(false)),
            Scalar::Float64(v) => typed(Literal::Float64(v), ValueType::float64(false)),
            Scalar::Text(v) => {
                Cost::leaf(v.len()).check(&CompilerLimits::default())?;
                typed(Literal::Text(v), ValueType::text(false))
            }
            Scalar::Integer(v) => {
                if let Ok(n) = v.parse::<i32>() {
                    typed(Literal::Int32(n), ValueType::int32(false))
                } else if let Ok(n) = v.parse::<i64>() {
                    typed(Literal::Int64(n), ValueType::int64(false))
                } else {
                    decimal(v.starts_with('-'), v.strip_prefix('-').unwrap_or(&v), 0)?
                }
            }
            Scalar::Decimal {
                negative,
                digits,
                exponent,
            } => decimal(negative, &digits, exponent)?,
            Scalar::ExactOutOfBounds => {
                return Err(E::Decimal(
                    DecimalConstructionError::PrecisionOrScaleOutOfBounds,
                ))
            }
            Scalar::NonFiniteDecimal => return Err(E::UnsupportedScalar),
        };
        Ok(Self {
            kind: Arc::new(Expression::Literal(recipe)),
            alias: None,
        })
    }
    /// Record an existing scalar catalog call; the binder owns its signature.
    ///
    /// # Errors
    /// Returns `LimitExceeded` if construction cost exceeds default compiler limits.
    pub fn call(operation: Operation, arguments: &[Self]) -> Result<Self> {
        if arguments.len() > CompilerLimits::default().nodes {
            return Err(E::LimitExceeded("nodes"));
        }
        Self::costs(arguments, None, 2)?;
        Ok(Self {
            kind: Arc::new(Expression::Call(operation, arguments.to_vec())),
            alias: None,
        })
    }
    /// Planar area in squared coordinate units; NULL propagates and EMPTY is zero.
    ///
    /// # Errors
    /// Propagates [`Self::call`] errors.
    pub fn area(&self) -> Result<Self> {
        Self::call(Operation::Area, std::slice::from_ref(self))
    }
    /// # Errors
    /// Returns `LimitExceeded` if retained construction cost or the alias payload
    /// exceeds its bound.
    pub fn alias(&self, name: &str) -> Result<Self> {
        let mut cost = self.cost(None)?;
        cost.payload -= self.alias.as_ref().map_or(0, |alias| alias.len());
        cost.add_payload(name.len())?;
        Ok(Self {
            alias: Some(name.into()),
            ..self.clone()
        })
    }
    pub(super) fn fields(&self) -> Vec<&Field> {
        let mut fields = vec![];
        let mut stack = vec![self];
        while let Some(column) = stack.pop() {
            match column.kind.as_ref() {
                Expression::Field(field) => fields.push(field),
                Expression::Call(_, args) => stack.extend(args.iter().rev()),
                Expression::Literal(_) => {}
            }
        }
        fields
    }
    pub(super) fn cost(&self, input: Option<&LazyFrame>) -> Result<Cost> {
        Self::costs(std::slice::from_ref(self), input, 1)
    }
    fn costs(columns: &[Self], input: Option<&LazyFrame>, depth: usize) -> Result<Cost> {
        let limits = CompilerLimits::default();
        let mut cost = Cost::leaf(0);
        let mut seen = HashSet::new();
        let mut stack = columns
            .iter()
            .map(|column| (column, depth))
            .collect::<Vec<_>>();
        while let Some((column, depth)) = stack.pop() {
            cost.nodes = add(cost.nodes, 1, limits.nodes, "nodes")?;
            cost.depth = cost.depth.max(depth);
            cost.add_payload(column.alias.as_ref().map_or(0, |s| s.len()))?;
            match column.kind.as_ref() {
                Expression::Field(field) => {
                    cost.add_payload(field.name.len())?;
                    cost.depth = cost.depth.max(depth + field.relation.0.cost.depth);
                    if seen.insert(field.scope())
                        && !input.is_some_and(|i| i.contains_scope(field.scope()))
                    {
                        cost.retain(field.relation.0.cost)?;
                    }
                }
                Expression::Literal(recipe) => cost.add_payload(match recipe {
                    Some(OperandRecipe::Replace(TypedLiteral {
                        value: Literal::Text(s) | Literal::Decimal(s),
                        ..
                    })) => s.len(),
                    _ => 64,
                })?,
                Expression::Call(_, args) => stack.extend(args.iter().map(|arg| (arg, depth + 1))),
            }
            cost.check(&limits)?;
        }
        Ok(cost)
    }
}
