// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL `+`, `-`, `*`, `/` and `%`: PostgreSQL operator resolution over the
//! admitted types.
//!
//! Owns: which overload a binary arithmetic operator resolves to and the
//! implicit casts PostgreSQL inserts for it: float8 arithmetic when either
//! operand is float8 (int4/int8/numeric operands cast to float8), date and
//! timestamp arithmetic (scalar::temporal), int4/int8 arithmetic (int4 widened to int8 beside an int8),
//! and numeric arithmetic (an integer operand cast to numeric), together with
//! the result type `peek` predicts for each.
//! Does not own: the exact result types (cugeo_geometry_plan::arithmetic), the
//! Float64 division admission (the binder's zero-divisor proof), constant
//! literals (scalar.rs), or evaluation.
use super::*;
use cugeo_geometry_plan::arithmetic;
use cugeo_geometry_plan::catalog::Operation;

/// The binary arithmetic operator `a` spells, if any.
pub(super) fn arithmetic_operator(a: &pg::AExpr) -> Option<&'static str> {
    if pg::AExprKind::try_from(a.kind).ok() != Some(pg::AExprKind::AexprOp)
        || a.lexpr.is_none()
        || a.rexpr.is_none()
    {
        return None;
    }
    let parts = names(&a.name).ok()?;
    let [op] = parts.as_slice() else {
        return None;
    };
    ["+", "-", "*", "/", "%"]
        .into_iter()
        .find(|candidate| candidate == op)
}

/// An untyped string constant or NULL: PostgreSQL's `unknown`.
pub(super) fn untyped_constant(operand: &pg::Node) -> bool {
    match operand.node.as_ref() {
        Some(N::AConst(constant)) => {
            constant.isnull || matches!(constant.val, Some(pg::a_const::Val::Sval(_)))
        }
        _ => false,
    }
}

fn operation_of(op: &str) -> (Operation, SqlMeaning, &'static str) {
    match op {
        "+" => (Operation::Add, SqlMeaning::Addition, "addition"),
        "-" => (Operation::Subtract, SqlMeaning::Subtraction, "subtraction"),
        "*" => (
            Operation::Multiply,
            SqlMeaning::Multiplication,
            "multiplication",
        ),
        "/" => (Operation::Divide, SqlMeaning::Division, "division"),
        _ => (Operation::Modulo, SqlMeaning::Modulo, "modulo"),
    }
}

/// The type an operand in a float8 context is bound with: float8 (so
/// constants and NULLIF fold to float8), except a scalar subquery, which
/// keeps its own type and is cast to float8 like a column.
pub(super) fn float_context(operand: &pg::Node, peek: Option<DataType>) -> Option<DataType> {
    match operand.node.as_ref() {
        Some(N::SubLink(_)) => peek.or(Some(DataType::Float64)),
        _ => Some(DataType::Float64),
    }
}

/// The type an operand of exact arithmetic is bound with: the type its
/// constant takes after PostgreSQL's promotion (int4 beside int8 is int8, an
/// integer beside a numeric is numeric), else its own type, else the other
/// operand's. Columns keep their own type whatever the context.
fn exact_context(own: &Option<DataType>, other: &Option<DataType>) -> Option<DataType> {
    match (own, other) {
        (Some(own), Some(other)) if integers(own) && integers(other) => {
            Some(if *own == DataType::Int64 || *other == DataType::Int64 {
                DataType::Int64
            } else {
                DataType::Int32
            })
        }
        (Some(own), Some(other)) if integers(own) && exact_numeric(other) => Some(other.clone()),
        _ => own.clone().or_else(|| other.clone()),
    }
}

fn exact_numeric(data: &DataType) -> bool {
    integers(data) || matches!(data, DataType::Decimal { .. } | DataType::Numeric)
}

/// The type of an exact `op` over operands of types `left` and `right`,
/// after PostgreSQL's implicit casts.
fn exact_result(op: &str, left: &DataType, right: &DataType) -> Option<DataType> {
    if !exact_numeric(left) || !exact_numeric(right) {
        return None;
    }
    let (left, right) = if integers(left) && integers(right) {
        let wide = if *left == DataType::Int64 || *right == DataType::Int64 {
            DataType::Int64
        } else {
            DataType::Int32
        };
        (wide.clone(), wide)
    } else {
        let numeric = |data: &DataType| arithmetic::integer_decimal(data).unwrap_or(data.clone());
        (numeric(left), numeric(right))
    };
    arithmetic::exact_overload(operation_of(op).0, &left, &right).map(|(_, data)| data)
}

impl Builder<'_> {
    /// The type `peek` gives `left op right` from its operand types.
    pub(super) fn peek_arithmetic(
        op: &str,
        left: Option<DataType>,
        right: Option<DataType>,
    ) -> Option<DataType> {
        match (left, right) {
            (Some(DataType::Float64), _) | (_, Some(DataType::Float64)) => {
                (op != "%").then_some(DataType::Float64)
            }
            (Some(left), Some(right)) => {
                Self::peek_temporal(op, &left, &right).or_else(|| exact_result(op, &left, &right))
            }
            _ => None,
        }
    }

    /// `left op right` for an `a` that spells a binary arithmetic operator
    /// (arithmetic_operator).
    pub(super) fn arithmetic(
        &mut self,
        n: &pg::Node,
        a: &pg::AExpr,
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        let op = arithmetic_operator(a).ok_or_else(|| unsupported(n, "arithmetic operator"))?;
        let (operation, meaning, subject) = operation_of(op);
        if self.catalog.symbol(&[op.to_owned()], true, loc)? != meaning {
            return Err(unsupported(n, "operator meaning"));
        }
        let left_node = required(&a.lexpr)?;
        let right_node = required(&a.rexpr)?;
        let lt = self.peek(left_node, scope);
        let rt = self.peek(right_node, scope);
        for (known, unknown_node, unknown_left) in
            [(&lt, right_node, false), (&rt, left_node, true)]
        {
            if let (Some(known), true) = (known, untyped_constant(unknown_node)) {
                if let Some(refusal) =
                    super::scalar::unknown_temporal_operand(op, known, unknown_left, loc)
                {
                    return Err(refusal);
                }
            }
        }
        let float = Some(DataType::Float64);
        let (left_type, right_type) = if lt == float || rt == float {
            (float_context(left_node, lt), float_context(right_node, rt))
        } else {
            (exact_context(&lt, &rt), exact_context(&rt, &lt))
        };
        let left = self.expr(left_node, scope, left_type, post, depth + 1)?;
        let right = self.expr(right_node, scope, right_type, post, depth + 1)?;
        if let Some(refusal) =
            super::scalar::unadmitted_operand(&[&left.ty.data, &right.ty.data], subject, loc)
        {
            return Err(refusal);
        }
        // The bound types decide, so an operand peek cannot type still
        // resolves as PostgreSQL resolves it.
        if left.ty.data == DataType::Float64 || right.ty.data == DataType::Float64 {
            return self
                .float_arithmetic(operation, subject, left, right, loc)
                .map_err(|error| self.rewritten_operator_refusal(a, scope, error));
        }
        let temporal = |data: &DataType| {
            matches!(
                data,
                DataType::Date | DataType::Timestamp { .. } | DataType::Duration { .. }
            )
        };
        if temporal(&left.ty.data) || temporal(&right.ty.data) {
            return self
                .temporal_arithmetic(operation, subject, left, right, loc)
                .map_err(|error| self.rewritten_operator_refusal(a, scope, error));
        }
        self.exact_arithmetic(operation, subject, left, right, loc)
            .map_err(|error| self.rewritten_operator_refusal(a, scope, error))
    }

    /// PostgreSQL float8 `+`, `-`, `*` and `/`: an int4, int8 or numeric operand
    /// is cast to float8. There is no float8 `%`.
    fn float_arithmetic(
        &mut self,
        operation: Operation,
        subject: &str,
        left: Scalar,
        right: Scalar,
        loc: i32,
    ) -> Result<Scalar> {
        let numeric = |data: &DataType| *data == DataType::Float64 || exact_numeric(data);
        if operation == Operation::Modulo || !numeric(&left.ty.data) || !numeric(&right.ty.data) {
            return Err(D::new(
                Code::TypeMismatch,
                loc,
                subject,
                "no operator matches the operand types",
            ));
        }
        let left = self.float_operand(left, loc)?;
        let right = self.float_operand(right, loc)?;
        let nullable = left.ty.nullable || right.ty.nullable;
        self.call(
            operation.id(),
            vec![left, right],
            ValueType::float64(nullable),
            loc,
        )
    }

    /// `value` as float8: a constant becomes the float8 constant it denotes
    /// (as PostgreSQL folds the cast), anything else a catalog conversion.
    fn float_operand(&mut self, value: Scalar, loc: i32) -> Result<Scalar> {
        self.coerce_float64(value, loc)
    }

    /// PostgreSQL int4/int8 and numeric arithmetic. Two integers keep the
    /// wider integer type; otherwise an integer operand is cast to numeric
    /// (a constant becomes the exact Decimal constant) and the result type
    /// is cugeo_geometry_plan::arithmetic's.
    fn exact_arithmetic(
        &mut self,
        operation: Operation,
        subject: &str,
        left: Scalar,
        right: Scalar,
        loc: i32,
    ) -> Result<Scalar> {
        let (left, right) = (self.typed_null(left, &right, loc)?, right);
        let right = self.typed_null(right, &left, loc)?;
        if !exact_numeric(&left.ty.data) || !exact_numeric(&right.ty.data) {
            return Err(D::new(
                Code::TypeMismatch,
                loc,
                subject,
                "no operator matches the operand types: numeric operands required",
            ));
        }
        let mut operands = vec![left, right];
        if operands.iter().all(|operand| integers(&operand.ty.data)) {
            if operands.iter().any(|o| o.ty.data == DataType::Int64) {
                for operand in &mut operands {
                    *operand = self.widened(operand.clone(), loc)?;
                }
            }
        } else {
            for operand in &mut operands {
                *operand = self.numeric_operand(operand.clone(), loc)?;
            }
        }
        let right = operands.pop().expect("two operands");
        let left = operands.pop().expect("two operands");
        let (_, data) = arithmetic::exact_overload(operation, &left.ty.data, &right.ty.data)
            .expect("promoted to an exact overload");
        let nullable = left.ty.nullable || right.ty.nullable;
        self.call(
            operation.id(),
            vec![left, right],
            ValueType { data, nullable },
            loc,
        )
    }

    /// An untyped NULL constant beside `other` takes `other`'s type.
    fn typed_null(&mut self, value: Scalar, other: &Scalar, loc: i32) -> Result<Scalar> {
        let untyped = value.presentation.base == SqlBase::Unknown
            && matches!(
                self.expressions[value.id.0 as usize].kind,
                ExprKind::Literal {
                    value: Literal::Null,
                    ..
                }
            );
        if !untyped || exact_numeric(&value.ty.data) || !exact_numeric(&other.ty.data) {
            return Ok(value);
        }
        self.null_of(other.ty.data.clone(), loc)
    }

    /// An int4 operand as int8 (a constant as the int8 constant).
    fn widened(&mut self, value: Scalar, loc: i32) -> Result<Scalar> {
        if value.ty.data != DataType::Int32 {
            return Ok(value);
        }
        match &self.expressions[value.id.0 as usize].kind {
            ExprKind::Literal {
                value: Literal::Int32(v),
                ..
            } => self.literal(Literal::Int64(i64::from(*v)), ValueType::int64(false), loc),
            _ => {
                let ty = ValueType::int64(value.ty.nullable);
                self.call(Operation::ToInt64.id(), vec![value], ty, loc)
            }
        }
    }

    /// An integer operand as numeric: a constant as the exact Decimal
    /// constant, a NULL as a NULL numeric, anything else through
    /// core:to_decimal.
    fn numeric_operand(&mut self, value: Scalar, loc: i32) -> Result<Scalar> {
        let Some(data) = arithmetic::integer_decimal(&value.ty.data) else {
            return Ok(value);
        };
        match &self.expressions[value.id.0 as usize].kind {
            ExprKind::Literal {
                value: Literal::Int32(v),
                ..
            } => self.decimal_literal(&v.to_string(), loc),
            ExprKind::Literal {
                value: Literal::Int64(v),
                ..
            } => self.decimal_literal(&v.to_string(), loc),
            ExprKind::Literal {
                value: Literal::Null,
                ..
            } => self.literal(Literal::Null, ValueType::decimal(1, 0, true), loc),
            _ => {
                let ty = ValueType {
                    data,
                    nullable: value.ty.nullable,
                };
                self.call(Operation::ToDecimal.id(), vec![value], ty, loc)
            }
        }
    }
}
