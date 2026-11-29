// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The error PostgreSQL raises while analyzing an expression, as the pinned
//! reference's inventory (`reference_catalog`) decides it, and its
//! precedence over the frontend's own refusals.
//!
//! PostgreSQL analyzes an expression bottom-up and left to right: a cast's
//! type name before its operand (42704), then the operand and the cast
//! itself (42846); each operand of a call, operator or construct before the
//! construct, which then resolves its function or operator (42883, 42725),
//! takes the call form the routine kind allows (42809, 0A000), coerces a
//! condition to boolean (42804) or selects a common type for its values
//! (42804, 42846), and coerces each operand to the type it resolved, running
//! the type's input function on an untyped string literal (22P02, 22003).
//! IS [NOT] DISTINCT FROM an untyped NULL tests the other operand for NULL
//! and resolves no operator. A missing capability or an unsupported meaning
//! the frontend finds in an expression is valid SQL there, so the first
//! error the reference raises analyzing the expression is the refusal. The
//! analysis stops, undecided, at an operand whose reference type the
//! frontend cannot name, a literal whose input it cannot read as PostgreSQL
//! does, a cast whose target the frontend rejects, a subquery, a VARIADIC
//! call, or another construct it does not model; an undecided
//! analysis leaves the frontend's refusal.

use super::unadmitted::{ambiguous, call_form, operator_rejection, undefined, ReferenceCall};
use super::*;
use crate::reference_catalog::{reference_catalog, CommonType, Resolution, UNKNOWN};

/// `Ok` when PostgreSQL analyzes the expression without error,
/// `Err(Some(error))` for the first error it raises, `Err(None)` when the
/// analysis cannot decide.
type Analysis = std::result::Result<(), Option<D>>;

impl Builder<'_> {
    /// `error`, raised while lowering `n`, or the reference's error for `n`
    /// that takes precedence over it: the first error PostgreSQL raises
    /// analyzing `n` when `error` is a missing capability or an unsupported
    /// meaning; the reference's 42725, or a call's 42883, when `error` is a
    /// type mismatch at `n` itself; a column reference's 42703 or 42702 that
    /// PostgreSQL meets in `n` before a cast's type name it rejects (42704)
    /// or the catalog does not declare; the first error PostgreSQL raises
    /// analyzing `n` when `error` is an untyped literal's input error, which
    /// PostgreSQL raises only once it has resolved the operator or common
    /// type that coerces the literal. A resolved call whose lowering rejects
    /// its argument types and a resolved binary operator refused as
    /// unsupported at the operator are missing capabilities. A type mismatch
    /// is the frontend's 42883 for an operator.
    pub(in crate::frontend) fn reference_precedence(
        &self,
        n: &pg::Node,
        scope: &Scope,
        error: D,
    ) -> D {
        match error.code {
            Code::UnadmittedFunction | Code::UnadmittedType | Code::Unsupported => {
                match self.analysis(n, scope) {
                    Err(Some(reference)) => reference,
                    Ok(()) if error.code == Code::Unsupported => match n.node.as_ref() {
                        Some(N::AExpr(a))
                            if pg::AExprKind::try_from(a.kind) == Ok(pg::AExprKind::AexprOp) =>
                        {
                            self.rewritten_operator_refusal(a, scope, error)
                        }
                        _ => error,
                    },
                    _ => error,
                }
            }
            Code::Namespace => match self.analysis(n, scope) {
                Err(Some(reference))
                    if matches!(reference.code, Code::InvalidName | Code::AmbiguousName) =>
                {
                    reference
                }
                _ => error,
            },
            Code::TypeMismatch if error.offset.map(|offset| offset as i32) == Some(location(n)) => {
                match self.analysis(n, scope) {
                    Err(Some(reference))
                        if reference.code == Code::AmbiguousFunction
                            || reference.code == Code::UndefinedFunction
                                && matches!(n.node, Some(N::FuncCall(_))) =>
                    {
                        reference
                    }
                    _ => match n.node.as_ref() {
                        Some(N::FuncCall(call)) => self.overload_refusal(call, scope, error),
                        _ => error,
                    },
                }
            }
            Code::InvalidTextRepresentation | Code::NumericValueOutOfRange => {
                match self.analysis(n, scope) {
                    Err(Some(reference)) => reference,
                    _ => error,
                }
            }
            _ => error,
        }
    }

    /// Whether the reference resolves `left = right` over the operands'
    /// reference types.
    pub(in crate::frontend) fn resolves_equality(
        &self,
        left: &pg::Node,
        right: &pg::Node,
        scope: &Scope,
    ) -> bool {
        let (Ok(left), Ok(right)) = (
            self.operand_type(left, scope),
            self.operand_type(right, scope),
        ) else {
            return false;
        };
        self.operator(&["=".to_owned()], left, right, -1).is_ok()
    }

    /// The `Namespace` error of `cast` when it names a type that neither the
    /// catalog nor the reference schemas its schema maps to declare: the
    /// 42704 PostgreSQL raises before it analyzes the cast's operand.
    fn undeclared_cast_type(&self, cast: &pg::TypeCast) -> Option<D> {
        let error = self
            .cast_type(cast)
            .err()
            .filter(|error| error.code == Code::Namespace)?;
        let type_name = cast.type_name.as_ref()?;
        if type_name.setof || type_name.pct_type || !type_name.array_bounds.is_empty() {
            return None;
        }
        let parts = names(&type_name.names).ok()?;
        let reference = reference_catalog().ok()?;
        let declared = self
            .reference_routine(reference, &parts)
            .is_some_and(|(path, name)| reference.type_named(&path, name).is_some());
        (!declared).then_some(error)
    }

    /// PostgreSQL's analysis of the expression `n`.
    fn analysis(&self, n: &pg::Node, scope: &Scope) -> Analysis {
        match n.node.as_ref().ok_or(None)? {
            N::ColumnRef(column) => {
                let parts = names(&column.fields).map_err(Some)?;
                scope.column(&parts, column.location).map_err(Some)?;
                self.operand_type(n, scope).map(|_| ())
            }
            N::AConst(_) | N::ParamRef(_) => self.operand_type(n, scope).map(|_| ()),
            N::TypeCast(cast) => self.cast_analysis(n, cast, scope),
            N::FuncCall(c) => self.call_analysis(c, scope),
            N::AExpr(a) => self.operator_analysis(a, scope),
            N::BoolExpr(b) => {
                let construct = match pg::BoolExprType::try_from(b.boolop) {
                    Ok(pg::BoolExprType::AndExpr) => "AND",
                    Ok(pg::BoolExprType::OrExpr) => "OR",
                    Ok(pg::BoolExprType::NotExpr) => "NOT",
                    _ => return Err(None),
                };
                b.args.iter().try_for_each(|argument| {
                    self.analysis(argument, scope)?;
                    self.boolean_analysis(argument, construct, scope)
                })
            }
            N::NullTest(test) => self.analysis(test.arg.as_deref().ok_or(None)?, scope),
            N::BooleanTest(test) => {
                let construct = match pg::BoolTestType::try_from(test.booltesttype) {
                    Ok(pg::BoolTestType::IsTrue) => "IS TRUE",
                    Ok(pg::BoolTestType::IsNotTrue) => "IS NOT TRUE",
                    Ok(pg::BoolTestType::IsFalse) => "IS FALSE",
                    Ok(pg::BoolTestType::IsNotFalse) => "IS NOT FALSE",
                    Ok(pg::BoolTestType::IsUnknown) => "IS UNKNOWN",
                    Ok(pg::BoolTestType::IsNotUnknown) => "IS NOT UNKNOWN",
                    _ => return Err(None),
                };
                let argument = test.arg.as_deref().ok_or(None)?;
                self.analysis(argument, scope)?;
                self.boolean_analysis(argument, construct, scope)
            }
            N::CaseExpr(case) => self.case_analysis(case, scope),
            N::CoalesceExpr(coalesce) => {
                let values: Vec<_> = coalesce.args.iter().collect();
                self.values_analysis(&values, "COALESCE", coalesce.location, scope)
            }
            N::MinMaxExpr(extremum) => {
                let construct = match pg::MinMaxOp::try_from(extremum.op) {
                    Ok(pg::MinMaxOp::IsGreatest) => "GREATEST",
                    Ok(pg::MinMaxOp::IsLeast) => "LEAST",
                    _ => return Err(None),
                };
                let values: Vec<_> = extremum.args.iter().collect();
                self.values_analysis(&values, construct, extremum.location, scope)?;
                // The comparison the values' type must provide is not modeled.
                Err(None)
            }
            _ => Err(None),
        }
    }

    /// The reference type of the operand `n`: the frontend's, or the result
    /// type of the overload the reference resolves a call to; undecided when
    /// neither names it.
    fn operand_type(
        &self,
        n: &pg::Node,
        scope: &Scope,
    ) -> std::result::Result<&'static str, Option<D>> {
        if let Some(ty) = self.reference_type(n, self.peek(n, scope).as_ref()) {
            return Ok(ty);
        }
        let Some(N::FuncCall(c)) = n.node.as_ref() else {
            return Err(None);
        };
        match self.reference_call(c, scope, true) {
            Some(ReferenceCall {
                resolution: Resolution::Unique(chosen),
                ..
            }) => reference_catalog()
                .ok()
                .and_then(|catalog| catalog.value_result(&chosen))
                .ok_or(None),
            _ => Err(None),
        }
    }

    fn cast_analysis(&self, n: &pg::Node, cast: &pg::TypeCast, scope: &Scope) -> Analysis {
        if let Some(error) = self.undeclared_cast_type(cast) {
            return Err(Some(error));
        }
        // PostgreSQL reads the target, with its type modifier, before the
        // operand; a target the frontend rejects (an invalid modifier) is
        // the frontend's own first error for the cast.
        if self
            .cast_target(cast)
            .is_err_and(|error| matches!(error.code, Code::TypeMismatch | Code::Syntax))
        {
            return Err(None);
        }
        let operand = cast.arg.as_deref().ok_or(None)?;
        self.analysis(operand, scope)?;
        let (from, to) = (
            self.operand_type(operand, scope)?,
            self.operand_type(n, scope)?,
        );
        match reference_catalog()
            .ok()
            .and_then(|catalog| catalog.casts_explicitly(from, to))
        {
            Some(true) => self.coercion(operand, to),
            Some(false) => Err(Some(D::new(
                Code::TypeMismatch,
                cast.location,
                "cast",
                format!("cannot cast type {from} to {to}"),
            ))),
            None => Err(None),
        }
    }

    /// The reference's first argument, FILTER, resolution or call-form error.
    pub(super) fn reference_call_error(&self, c: &pg::FuncCall, scope: &Scope) -> Option<D> {
        self.call_analysis(c, scope).err().flatten()
    }

    /// The arguments of `c`, its FILTER condition, then its resolution, call
    /// form and argument coercions. WITHIN GROUP contributes its ordering
    /// expressions as arguments. VARIADIC array arguments and aggregate or
    /// window placement and nesting are not modeled.
    fn call_analysis(&self, c: &pg::FuncCall, scope: &Scope) -> Analysis {
        c.args
            .iter()
            .try_for_each(|argument| self.analysis(argument, scope))?;
        if c.func_variadic {
            return Err(None);
        }
        if c.agg_within_group {
            for ordering in &c.agg_order {
                let Some(N::SortBy(sort)) = ordering.node.as_ref() else {
                    return Err(None);
                };
                self.analysis(sort.node.as_deref().ok_or(None)?, scope)?;
            }
        }
        if let Some(filter) = c.agg_filter.as_deref() {
            self.analysis(filter, scope)?;
            self.boolean_analysis(filter, "FILTER", scope)?;
        }
        // A name the catalog does not admit resolves as the reference
        // defines it; an admitted name the reference does not define stays
        // the catalog's.
        let defined_only = !matches!(
            self.catalog
                .symbol(&names(&c.funcname).map_err(Some)?, false, c.location),
            Err(D {
                code: Code::UnadmittedFunction | Code::UndefinedFunction,
                ..
            })
        );
        let ReferenceCall {
            parts,
            call,
            resolution,
        } = self.reference_call(c, scope, defined_only).ok_or(None)?;
        match resolution {
            Resolution::Ambiguous => Err(Some(ambiguous(c.location, &parts, &call))),
            Resolution::Undefined => Err(Some(undefined(c.location, &parts, &call))),
            Resolution::Unique(chosen) => {
                if let Some((code, detail)) = call_form(c, chosen.kind) {
                    return Err(Some(D::symbol(
                        code,
                        c.location,
                        &parts,
                        format!("{call}: {detail}"),
                    )));
                }
                c.args
                    .iter()
                    .zip(&chosen.params)
                    .try_for_each(|(argument, param)| self.coercion(argument, param))?;
                Ok(())
            }
            Resolution::Coercion => Err(None),
        }
    }

    /// A binary operator, IS [NOT] DISTINCT FROM, NULLIF, [I]LIKE, IN or
    /// BETWEEN: the operands, then the operators PostgreSQL applies to them.
    fn operator_analysis(&self, a: &pg::AExpr, scope: &Scope) -> Analysis {
        use pg::AExprKind as K;
        let kind = K::try_from(a.kind).map_err(|_| None)?;
        let left = a.lexpr.as_deref();
        let parts = names(&a.name).map_err(|_| None)?;
        match kind {
            // transformAExprDistinct: beside a NULL constant, IS [NOT]
            // DISTINCT FROM is a null test of the other operand.
            K::AexprDistinct | K::AexprNotDistinct
                if left.is_some_and(null_constant)
                    || a.rexpr.as_deref().is_some_and(null_constant) =>
            {
                let right = a.rexpr.as_deref();
                let other = if right.is_some_and(null_constant) {
                    left
                } else {
                    right
                };
                self.analysis(other.ok_or(None)?, scope)
            }
            K::AexprOp
            | K::AexprDistinct
            | K::AexprNotDistinct
            | K::AexprNullif
            | K::AexprLike
            | K::AexprIlike => {
                let (Some(left), Some(right)) = (left, a.rexpr.as_deref()) else {
                    return self
                        .analysis(left.or(a.rexpr.as_deref()).ok_or(None)?, scope)
                        .and(Err(None));
                };
                self.analysis(left, scope)?;
                self.analysis(right, scope)?;
                self.applied(&parts, left, right, a.location, scope)
            }
            K::AexprIn => {
                let left = left.ok_or(None)?;
                let elements = list(a.rexpr.as_deref())?;
                self.analysis(left, scope)?;
                elements
                    .iter()
                    .try_for_each(|element| self.analysis(element, scope))?;
                self.in_analysis(&parts, left, elements, a.location, scope)
            }
            K::AexprBetween | K::AexprNotBetween | K::AexprBetweenSym | K::AexprNotBetweenSym => {
                let left = left.ok_or(None)?;
                let [low, high] = list(a.rexpr.as_deref())? else {
                    return Err(None);
                };
                let (lower, upper) = match kind {
                    K::AexprBetween | K::AexprBetweenSym => (">=", "<="),
                    _ => ("<", ">"),
                };
                let (lower, upper) = (vec![lower.to_owned()], vec![upper.to_owned()]);
                self.analysis(left, scope)?;
                self.analysis(low, scope)?;
                self.applied(&lower, left, low, a.location, scope)?;
                self.analysis(high, scope)?;
                self.applied(&upper, left, high, a.location, scope)?;
                if matches!(kind, K::AexprBetweenSym | K::AexprNotBetweenSym) {
                    self.applied(&lower, left, high, a.location, scope)?;
                    self.applied(&upper, left, low, a.location, scope)?;
                }
                Ok(())
            }
            K::Undefined | K::AexprOpAny | K::AexprOpAll | K::AexprSimilar => Err(None),
        }
    }

    /// `transformAExprIn`: more than one element without a column reference
    /// is coerced to the common type of the left operand and those elements
    /// and compared as one array with the left operand, each other element by
    /// its own operator.
    fn in_analysis(
        &self,
        parts: &[String],
        left: &pg::Node,
        elements: &[pg::Node],
        location: i32,
        scope: &Scope,
    ) -> Analysis {
        let (columns, constants): (Vec<_>, Vec<_>) = elements
            .iter()
            .partition(|element| contains_column(element));
        let mut separate = elements.iter().collect::<Vec<_>>();
        if constants.len() > 1 {
            let mut inputs = vec![self.operand_type(left, scope)?];
            for constant in &constants {
                inputs.push(self.operand_type(constant, scope)?);
            }
            let catalog = reference_catalog().map_err(|_| None)?;
            if let CommonType::Chosen(common) = catalog.select_common_type(&inputs).ok_or(None)? {
                constants
                    .iter()
                    .try_for_each(|constant| self.coercion(constant, common))?;
                let [param, _] = self.operator(parts, inputs[0], common, location)?;
                self.coercion(left, param)?;
                separate = columns;
            }
        }
        separate
            .into_iter()
            .try_for_each(|element| self.applied(parts, left, element, location, scope))
    }

    /// The operator `parts` applied to `left` and `right`, then each operand
    /// coerced to the operator's parameter type.
    fn applied(
        &self,
        parts: &[String],
        left: &pg::Node,
        right: &pg::Node,
        location: i32,
        scope: &Scope,
    ) -> Analysis {
        let [left_param, right_param] = self.operator(
            parts,
            self.operand_type(left, scope)?,
            self.operand_type(right, scope)?,
            location,
        )?;
        self.coercion(left, left_param)?;
        self.coercion(right, right_param)
    }

    /// The parameter types of the operator `parts` resolves to over `left`
    /// and `right`, or its rejection.
    fn operator(
        &self,
        parts: &[String],
        left: &str,
        right: &str,
        location: i32,
    ) -> std::result::Result<[&'static str; 2], Option<D>> {
        let catalog = reference_catalog().map_err(|_| None)?;
        let (path, name) = self.reference_routine(catalog, parts).ok_or(None)?;
        let resolution = catalog.resolve_operator(&path, name, left, right);
        match resolution {
            Resolution::Unique(chosen) => match chosen.params[..] {
                [left, right] => Ok([left, right]),
                _ => Err(None),
            },
            Resolution::Coercion => Err(None),
            rejected => {
                let call = format!("{left} {} {right}", parts.join("."));
                Err(operator_rejection(
                    location,
                    parts.to_vec(),
                    &call,
                    rejected,
                ))
            }
        }
    }

    /// The coercion of the operand `n` to `ty`: PostgreSQL runs the input
    /// function of `ty` on an untyped string literal while it analyzes the
    /// coercion (22P02, 22003). Decided where the frontend reads the text as
    /// PostgreSQL does (integer, bigint, double precision, numeric, boolean);
    /// undecided at another type that reads the text.
    fn coercion(&self, n: &pg::Node, ty: &str) -> Analysis {
        let Some(N::AConst(constant)) = n.node.as_ref() else {
            return Ok(());
        };
        let Some(pg::a_const::Val::Sval(text)) = constant.val.as_ref().filter(|_| !constant.isnull)
        else {
            return Ok(());
        };
        let catalog = reference_catalog().map_err(|_| None)?;
        if catalog.keeps_literal_text(ty).ok_or(None)? {
            return Ok(());
        }
        let target = match ty {
            "integer" => DataType::Int32,
            "bigint" => DataType::Int64,
            "double precision" => DataType::Float64,
            "numeric" => DataType::Numeric,
            "boolean" => DataType::Boolean,
            _ => return Err(None),
        };
        match text_input_refusal(&text.sval, &target, constant.location, "literal") {
            Some(error) => Err(Some(error)),
            None => Ok(()),
        }
    }

    /// `coerce_to_boolean` of the operand `n` of `construct`.
    fn boolean_analysis(&self, n: &pg::Node, construct: &str, scope: &Scope) -> Analysis {
        let ty = self.operand_type(n, scope)?;
        let catalog = reference_catalog().map_err(|_| None)?;
        match catalog.coerces_to_boolean(ty).ok_or(None)? {
            true => self.coercion(n, "boolean"),
            false => Err(Some(D::new(
                Code::TypeMismatch,
                location(n),
                construct,
                format!("argument of {construct} must be type boolean, not type {ty}"),
            ))),
        }
    }

    /// `transformCaseExpr`: the subject, each WHEN's condition (compared to
    /// the subject, or coerced to boolean) and result, the ELSE value, then
    /// the common type of the ELSE value (NULL when absent) and the results.
    fn case_analysis(&self, case: &pg::CaseExpr, scope: &Scope) -> Analysis {
        let subject = case.arg.as_deref();
        if let Some(subject) = subject {
            self.analysis(subject, scope)?;
        }
        let mut results = Vec::new();
        for arm in &case.args {
            let Some(N::CaseWhen(arm)) = arm.node.as_ref() else {
                return Err(None);
            };
            let condition = arm.expr.as_deref().ok_or(None)?;
            self.analysis(condition, scope)?;
            match subject {
                Some(subject) => {
                    // An untyped subject is text.
                    let left = match self.operand_type(subject, scope)? {
                        UNKNOWN => "text",
                        known => known,
                    };
                    let right = self.operand_type(condition, scope)?;
                    let [_, param] = self.operator(&["=".to_owned()], left, right, arm.location)?;
                    self.coercion(condition, param)?;
                }
                None => self.boolean_analysis(condition, "CASE/WHEN", scope)?,
            }
            let result = arm.result.as_deref().ok_or(None)?;
            self.analysis(result, scope)?;
            results.push(result);
        }
        if let Some(default) = case.defresult.as_deref() {
            self.analysis(default, scope)?;
        }
        let values: Vec<_> = std::iter::once(case.defresult.as_deref())
            .chain(results.into_iter().map(Some))
            .collect();
        self.common_type_analysis(&values, "CASE", case.location, scope)
    }

    /// Each value, then their common type.
    fn values_analysis(
        &self,
        values: &[&pg::Node],
        construct: &str,
        location: i32,
        scope: &Scope,
    ) -> Analysis {
        for value in values {
            self.analysis(value, scope)?;
        }
        let values: Vec<_> = values.iter().copied().map(Some).collect();
        self.common_type_analysis(&values, construct, location, scope)
    }

    /// `select_common_type` over the values of `construct` (`None` for an
    /// absent value, an untyped NULL), then `coerce_to_common_type` of each
    /// in order.
    fn common_type_analysis(
        &self,
        values: &[Option<&pg::Node>],
        construct: &str,
        loc: i32,
        scope: &Scope,
    ) -> Analysis {
        let types = values
            .iter()
            .map(|value| value.map_or(Ok(UNKNOWN), |value| self.operand_type(value, scope)))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let catalog = reference_catalog().map_err(|_| None)?;
        let (chosen, unconverted) = match catalog.select_common_type(&types).ok_or(None)? {
            CommonType::Chosen(chosen) => (chosen, None),
            CommonType::Unmatched(chosen, other) => {
                return Err(Some(D::new(
                    Code::TypeMismatch,
                    types
                        .iter()
                        .position(|ty| *ty == other)
                        .and_then(|index| values[index])
                        .map_or(loc, location),
                    construct,
                    format!("{construct} types {chosen} and {other} cannot be matched"),
                )))
            }
            CommonType::Unconverted(other, chosen) => (chosen, Some(other)),
        };
        for (value, ty) in values.iter().zip(&types) {
            if Some(*ty) == unconverted {
                return Err(Some(D::new(
                    Code::TypeMismatch,
                    value.map_or(loc, location),
                    construct,
                    format!("{construct} could not convert type {ty} to {chosen}"),
                )));
            }
            if let Some(value) = value {
                self.coercion(value, chosen)?;
            }
        }
        Ok(())
    }
}

/// Whether `n` is a NULL constant as written (`exprIsNullConstant`).
fn null_constant(n: &pg::Node) -> bool {
    matches!(n.node.as_ref(), Some(N::AConst(constant)) if constant.isnull)
}

/// The items of the list node `n`.
fn list(n: Option<&pg::Node>) -> std::result::Result<&[pg::Node], Option<D>> {
    match n.and_then(|n| n.node.as_ref()) {
        Some(N::List(list)) => Ok(&list.items),
        _ => Err(None),
    }
}

/// Whether `n` refers to a column, which PostgreSQL's IN compares by its own
/// operator.
fn contains_column(n: &pg::Node) -> bool {
    n.node.as_ref().is_some_and(|node| {
        matches!(node, N::ColumnRef(_))
            || node
                .nodes()
                .iter()
                .any(|(child, ..)| matches!(child, pg_query::NodeRef::ColumnRef(_)))
    })
}
