// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operand normalization for comparisons and conditionals: equality and IN-list
//! lowering, common-type coercion, guarded CASE defaults and Decimal NULLIF.
//!
//! Does not own: type inference (`typing`), literal/constant handling
//! (`constants`) or the CASE zero-guard recognizer (`scalar`).

use super::*;

impl Builder<'_> {
    /// Validate a DISTINCT ordering key before selected-target membership.
    /// Numeric casts retain SQL meaning outside executable conversion support.
    pub(in crate::frontend) fn validate_distinct_order_expression(
        &mut self,
        expression: &pg::Node,
        scope: &Scope,
    ) -> Result<()> {
        let post = has_aggregate(expression);
        let mut source = expression;
        let mut hint = None;
        let mut depth = 0;
        while let Some(N::TypeCast(cast)) = &source.node {
            let (target, _, _, _) = self.cast_target(cast)?;
            if cugeo_geometry_plan::arithmetic::type_category(&target) != Some('N') {
                break;
            }
            self.visit(depth, source)?;
            hint = Some(target);
            source = required(&cast.arg)?;
            depth += 1;
        }
        if depth != 0 {
            let value = self.expr(source, scope, hint, post, depth)?;
            if cugeo_geometry_plan::arithmetic::type_category(&value.ty.data) == Some('N') {
                return Ok(());
            }
        }
        self.expr(expression, scope, None, post, 0).map(|_| ())
    }
    /// `NULLIF(d, c)` over a Decimal(15,5) `d` resolves to PostgreSQL's
    /// numeric equality and returns numeric. Where the consumer converts that
    /// result to float8 (the `expected` context), `float8(NULLIF(d, c))` equals
    /// `NULLIF(float8(d), float8(c))` exactly: float8 conversion preserves NULL
    /// and is injective over Decimal(15,5) values (at most 15 significant
    /// digits) and integers, and an integer beyond the Decimal(15,5) range
    /// converts beyond every Decimal(15,5) value. `c` must therefore be NULL,
    /// an integer, a Decimal(15,5) value, or a decimal literal inside that
    /// domain. Returns `None` when the operands are outside this contract.
    pub(super) fn decimal_null_if_as_float8(
        &mut self,
        left_node: &pg::Node,
        right_node: &pg::Node,
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Option<Scalar>> {
        const DECIMAL: DataType = DataType::Decimal {
            precision: 15,
            scale: 5,
        };
        if self.peek(left_node, scope) != Some(DECIMAL) {
            return Ok(None);
        }
        let right_type = self.peek(right_node, scope);
        let comparand = match right_node.node.as_ref() {
            Some(N::AConst(constant)) if constant.isnull => true,
            Some(N::AConst(constant)) => match &constant.val {
                Some(pg::a_const::Val::Ival(_)) => true,
                Some(pg::a_const::Val::Fval(value)) => decimal_15_5_literal(&value.fval),
                _ => false,
            },
            _ => matches!(
                right_type,
                Some(DataType::Int32 | DataType::Int64 | DECIMAL)
            ),
        };
        if !comparand {
            return Ok(None);
        }
        let left = self.expr(left_node, scope, None, post, depth + 1)?;
        let right = self.expr(right_node, scope, Some(DataType::Float64), post, depth + 1)?;
        let left = self.coerce_float64(left, loc)?;
        let right = self.coerce_float64(right, loc)?;
        self.call(
            cugeo_geometry_plan::catalog::Operation::NullIf.id(),
            vec![left, right],
            ValueType::float64(true),
            loc,
        )
        .map(Some)
    }
    /// PostgreSQL `x IN (a, b, ...)` as its parser rewrites it: the items
    /// without column references, when there are two or more, form one
    /// `core:in_list` (the left operand and those items take their common
    /// type, as PostgreSQL resolves the value list), ORed with `x = item` for
    /// each item with a column reference in written order; otherwise every
    /// item is its own `x = item`. `x NOT IN (...)` is its negation (equal,
    /// under three-valued logic and evaluation order, to PostgreSQL's AND of
    /// `<>`). Subquery IN lists are SubLinks and stay unsupported.
    pub(super) fn in_list(
        &mut self,
        a: &pg::AExpr,
        op: &[String],
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        let negated = match op {
            [op] if op == "=" => false,
            [op] if op == "<>" => true,
            _ => return Err(D::new(Code::Unsupported, loc, "IN", "operator meaning")),
        };
        // PostgreSQL resolves the written operator: `=` for IN and `<>` for
        // NOT IN. Each must be the contracted built-in, as for binary `<>`.
        if self.catalog.symbol(op, true, loc)? != SqlMeaning::Equality {
            return Err(D::new(Code::Unsupported, loc, "IN", "operator meaning"));
        }
        let left = required(&a.lexpr)?;
        let N::List(list) = node(required(&a.rexpr)?)? else {
            return Err(D::new(
                Code::Unsupported,
                loc,
                "IN",
                "only a parenthesized value list is admitted",
            ));
        };
        if list.items.is_empty() {
            return Err(D::new(Code::Syntax, loc, "IN", "empty value list"));
        }
        let hint = self
            .peek(left, scope)
            .or_else(|| list.items.iter().find_map(|item| self.peek(item, scope)));
        let tested = self.expr(left, scope, hint.clone(), post, depth + 1)?;
        // PostgreSQL's parser (transformAExprIn) keeps a value list only for
        // the items without column references, and only when there are two
        // or more of them; every item with a column reference (or, with at
        // most one such constant item, every item) is its own `x = item`,
        // ORed in written order. The OR evaluates an item only on the rows
        // no earlier one matched, so a raising item is evaluated only there.
        let (constants, columns): (Vec<&pg::Node>, Vec<&pg::Node>) =
            list.items.iter().partition(|item| !has_column(item));
        let (listed, ored) = if columns.is_empty() {
            (constants, Vec::new())
        } else if constants.len() > 1 {
            (constants, columns)
        } else {
            (Vec::new(), list.items.iter().collect())
        };
        let mut disjuncts = Vec::new();
        if !listed.is_empty() {
            let mut operands = vec![tested.clone()];
            for item in listed {
                operands.push(self.expr(item, scope, hint.clone(), post, depth + 1)?);
            }
            let operands = self.equality_operands(operands, loc)?;
            let nullable = operands.iter().any(|operand| operand.ty.nullable);
            disjuncts.push(self.call(
                Operation::InList.id(),
                operands,
                ValueType::boolean(nullable),
                loc,
            )?);
        }
        for item in ored {
            let item = self.expr(item, scope, hint.clone(), post, depth + 1)?;
            disjuncts.push(self.equal_call(tested.clone(), item, loc)?);
        }
        let mut disjuncts = disjuncts.into_iter();
        let mut result = disjuncts.next().expect("a nonempty value list");
        for next in disjuncts {
            result = self.bool_call("core:or", vec![result, next], loc)?;
        }
        if negated {
            self.bool_call("core:not", vec![result], loc)
        } else {
            Ok(result)
        }
    }
    /// `left op right` for `op` one of `<`, `>`, `<=`, `>=` over the
    /// ordering contract of the operands' common type: `a > b` is
    /// `b < a` and `a >= b` is `b <= a`. A type PostgreSQL orders but no
    /// contract here does (Boolean, text, bytea, geometry) is Unsupported.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::frontend) fn ordered_comparison(
        &mut self,
        op: &str,
        left: &pg::Node,
        right: &pg::Node,
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        let (left, right) = self.operand_pair(left, right, scope, post, depth)?;
        let mut operands = self.coerced_operands(
            vec![left, right],
            cugeo_geometry_plan::arithmetic::CoercionMode::Ordering,
            loc,
        )?;
        let right = operands.pop().expect("two operands");
        let left = operands.pop().expect("two operands");
        let nullable = left.ty.nullable || right.ty.nullable;
        let (operation, arguments) = match op {
            "<" => (Operation::LessThan, vec![left, right]),
            ">" => (Operation::LessThan, vec![right, left]),
            "<=" => (Operation::LessEqual, vec![left, right]),
            _ => (Operation::LessEqual, vec![right, left]),
        };
        self.call(operation.id(), arguments, ValueType::boolean(nullable), loc)
    }

    /// `x [NOT] BETWEEN [SYMMETRIC] a AND b` as PostgreSQL rewrites it:
    /// `x >= a AND x <= b` (NOT: `x < a OR x > b`); SYMMETRIC also accepts
    /// the bounds exchanged. `x` is evaluated once per comparison; admitted
    /// expressions are deterministic, so that is the single evaluation's
    /// meaning.
    pub(in crate::frontend) fn between(
        &mut self,
        a: &pg::AExpr,
        kind: pg::AExprKind,
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        if self.catalog.symbol(&["<".to_owned()], true, loc)? != SqlMeaning::LessThan {
            return Err(D::new(
                Code::Unsupported,
                loc,
                "BETWEEN",
                "operator meaning",
            ));
        }
        let value = required(&a.lexpr)?;
        let N::List(bounds) = node(required(&a.rexpr)?)? else {
            return Err(D::new(Code::Syntax, loc, "BETWEEN", "two bounds required"));
        };
        let [low, high] = bounds.items.as_slice() else {
            return Err(D::new(Code::Syntax, loc, "BETWEEN", "two bounds required"));
        };
        let negated = matches!(
            kind,
            pg::AExprKind::AexprNotBetween | pg::AExprKind::AexprNotBetweenSym
        );
        let symmetric = matches!(
            kind,
            pg::AExprKind::AexprBetweenSym | pg::AExprKind::AexprNotBetweenSym
        );
        let range = |this: &mut Self, low: &pg::Node, high: &pg::Node| -> Result<Scalar> {
            let (above, below, join) = if negated {
                ("<", ">", "core:or")
            } else {
                (">=", "<=", "core:and")
            };
            let first = this.ordered_comparison(above, value, low, scope, post, depth, loc)?;
            let second = this.ordered_comparison(below, value, high, scope, post, depth, loc)?;
            this.bool_call(join, vec![first, second], loc)
        };
        let forward = range(self, low, high)?;
        if !symmetric {
            return Ok(forward);
        }
        let backward = range(self, high, low)?;
        self.bool_call(
            if negated { "core:and" } else { "core:or" },
            vec![forward, backward],
            loc,
        )
    }

    /// Lower one PostgreSQL `=` between two SQL operands, resolving unknown
    /// literals from the other operand and applying the admitted numeric
    /// promotions. The caller has already resolved the operator meaning.
    pub(super) fn equality(
        &mut self,
        left: &pg::Node,
        right: &pg::Node,
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        let (l, r) = self.operand_pair(left, right, scope, post, depth)?;
        self.equal_call(l, r, loc)
    }
    /// `l = r` over the equality contract of their common type.
    pub(in crate::frontend) fn equal_call(
        &mut self,
        l: Scalar,
        r: Scalar,
        loc: i32,
    ) -> Result<Scalar> {
        let mut operands = self.equality_operands(vec![l, r], loc)?;
        let r = operands.pop().expect("two operands");
        let l = operands.pop().expect("two operands");
        let nullable = l.ty.nullable || r.ty.nullable;
        self.call("core:equal", vec![l, r], ValueType::boolean(nullable), loc)
    }
    /// The two operands of one comparison. A type `peek` knows for one side
    /// hints the other's unknown literals; an untyped NULL constant beside an
    /// operand whose type `peek` cannot infer takes that operand's built
    /// type, as PostgreSQL resolves an unknown literal from the other
    /// operand.
    pub(in crate::frontend) fn operand_pair(
        &mut self,
        left: &pg::Node,
        right: &pg::Node,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<(Scalar, Scalar)> {
        let lt = self.peek(left, scope);
        let rt = self.peek(right, scope);
        if lt.is_none() && rt.is_none() {
            if untyped_null(left) && !untyped_null(right) {
                let r = self.expr(right, scope, None, post, depth + 1)?;
                let l = self.null_of(r.ty.data.clone(), location(left))?;
                return Ok((l, r));
            }
            if untyped_null(right) && !untyped_null(left) {
                let l = self.expr(left, scope, None, post, depth + 1)?;
                let r = self.null_of(l.ty.data.clone(), location(right))?;
                return Ok((l, r));
            }
        }
        let (left_type, right_type) =
            if lt == Some(DataType::Float64) || rt == Some(DataType::Float64) {
                (float_context(left, lt), float_context(right, rt))
            } else {
                (lt.clone().or(rt.clone()), rt.or(lt))
            };
        let l = self.expr(left, scope, left_type, post, depth + 1)?;
        let r = self.expr(right, scope, right_type, post, depth + 1)?;
        Ok((l, r))
    }
    /// Operands of one equality contract, promoted to their common type.
    pub(in crate::frontend) fn equality_operands(
        &mut self,
        operands: Vec<Scalar>,
        loc: i32,
    ) -> Result<Vec<Scalar>> {
        self.coerced_operands(
            operands,
            cugeo_geometry_plan::arithmetic::CoercionMode::Equality,
            loc,
        )
    }

    pub(in crate::frontend) fn common_type(
        &mut self,
        operands: Vec<Scalar>,
        loc: i32,
    ) -> Result<Vec<Scalar>> {
        self.coerced_operands(
            operands,
            cugeo_geometry_plan::arithmetic::CoercionMode::CommonType,
            loc,
        )
    }

    fn coerced_operands(
        &mut self,
        operands: Vec<Scalar>,
        mode: cugeo_geometry_plan::arithmetic::CoercionMode,
        loc: i32,
    ) -> Result<Vec<Scalar>> {
        use cugeo_geometry_plan::arithmetic::{operand_coercions, TypedOperand};
        let operands = self.temporal_common_type(operands, loc)?;
        let operands = self.geometry_null_common_type(operands, loc)?;
        let typed: Vec<_> = operands
            .iter()
            .map(|operand| TypedOperand {
                value_type: &operand.ty,
                literal: operand.exact.as_ref().map(|exact| &exact.value),
            })
            .collect();
        let recipes = operand_coercions(&typed, mode)
            .map_err(|error| coercion_diagnostic(error, "comparison", loc))?;
        operands
            .into_iter()
            .zip(recipes)
            .map(|(operand, recipe)| self.emit_operand_recipe(Some(operand), recipe, loc))
            .collect()
    }

    /// NULL geometry literals beside a geometry value take that value's
    /// geometry type: PostgreSQL's geometry has no family or axes typmod
    /// to disagree on, and a NULL has no coordinates to check.
    pub(in crate::frontend) fn geometry_null_common_type(
        &mut self,
        operands: Vec<Scalar>,
        loc: i32,
    ) -> Result<Vec<Scalar>> {
        let all_geometry = operands
            .iter()
            .all(|operand| matches!(operand.ty.data, DataType::Geometry(_)));
        let Some(present) = operands
            .iter()
            .find(|operand| !self.is_null_literal(operand))
            .map(|operand| operand.ty.data.clone())
        else {
            return Ok(operands);
        };
        if !all_geometry {
            return Ok(operands);
        }
        operands
            .into_iter()
            .map(|operand| {
                if self.is_null_literal(&operand) && operand.ty.data != present {
                    let mut value = self.null_of(present.clone(), loc)?;
                    value.presentation = operand.presentation;
                    Ok(value)
                } else {
                    Ok(operand)
                }
            })
            .collect()
    }

    pub(in crate::frontend) fn guarded_case_default(
        &mut self,
        expression: &pg::Node,
        zero_guards: &BTreeSet<String>,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        let N::AExpr(divide) = node(expression)? else {
            return self.expr(expression, scope, Some(DataType::Float64), post, depth + 1);
        };
        let operator = names(&divide.name)?;
        if pg::AExprKind::try_from(divide.kind).ok() != Some(pg::AExprKind::AexprOp)
            || operator != ["/"]
        {
            return self.expr(expression, scope, Some(DataType::Float64), post, depth + 1);
        }
        let divisor_node = required(&divide.rexpr)?;
        // Only a float8 division may become one by NULLIF(divisor, 0): an
        // integer or numeric `/` truncates or rounds before the CASE
        // converts its value to float8.
        let float8_division = [required(&divide.lexpr)?, divisor_node]
            .into_iter()
            .any(|operand| self.peek(operand, scope) == Some(DataType::Float64));
        if !float8_division || !zero_guards.contains(&ast_key_string(divisor_node)) {
            return self.expr(expression, scope, Some(DataType::Float64), post, depth + 1);
        }
        if self.catalog.symbol(&operator, true, divide.location)? != SqlMeaning::Division {
            return Err(unsupported(expression, "operator meaning"));
        }
        let dividend = self.expr(
            required(&divide.lexpr)?,
            scope,
            Some(DataType::Float64),
            post,
            depth + 1,
        )?;
        let divisor = self.expr(
            divisor_node,
            scope,
            Some(DataType::Float64),
            post,
            depth + 1,
        )?;
        let dividend = self.coerce_float64(dividend, divide.location)?;
        let divisor = self.coerce_float64(divisor, divide.location)?;
        let zero = self.literal(
            Literal::Float64(0.0f64.to_bits()),
            ValueType::float64(false),
            divide.location,
        )?;
        let safe_divisor = self.call(
            cugeo_geometry_plan::catalog::Operation::NullIf.id(),
            vec![divisor, zero],
            ValueType::float64(true),
            divide.location,
        )?;
        self.call(
            cugeo_geometry_plan::catalog::Operation::Divide.id(),
            vec![dividend, safe_divisor],
            ValueType::float64(true),
            divide.location,
        )
    }
}
