// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conditional and NULL-safe scalar vocabulary: searched and simple CASE
//! (float8 and typed), COALESCE, IS [NOT] DISTINCT FROM, IS [NOT]
//! TRUE/FALSE/UNKNOWN and the Boolean aggregates bool_and/every/bool_or,
//! lowered onto catalog calls and aggregates.
//!
//! Owns: the CASE/COALESCE common-type resolution, the CASE lowering to
//! nested lazy `core:case_when` (a simple CASE's WHENs are equalities with
//! its subject) and the COALESCE lowering to one lazy `core:coalesce`, the NULL-safe equality lowering onto `core:not_distinct`,
//! the Boolean tests, and the Boolean MIN/MAX lowering. Does not own: expression dispatch, type peeking
//! and inference (`scalar.rs`), equality and numeric promotion
//! (`scalar.rs`), or the catalog contracts these calls bind to.
use super::scalar::case_zero_guard;
use super::*;
use cugeo_geometry_plan::catalog::Operation;
impl Builder<'_> {
    /// `bool_and(x)` (`every(x)`) and `bool_or(x)` over a Boolean `x`: the
    /// MIN and MAX of the Boolean order FALSE < TRUE, which skip NULLs and
    /// are NULL over no present value, exactly as PostgreSQL's aggregates.
    pub(super) fn boolean_aggregate(
        &mut self,
        meaning: SqlMeaning,
        c: &pg::FuncCall,
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        let name = if meaning == SqlMeaning::BoolAnd {
            "bool_and"
        } else {
            "bool_or"
        };
        if !post {
            return self.aggregate_not_allowed(c, scope, depth, name);
        }
        let argument = self.expr(&c.args[0], scope, Some(DataType::Boolean), false, depth + 1)?;
        if argument.ty.data != DataType::Boolean {
            return Err(D::new(
                Code::TypeMismatch,
                loc,
                name,
                "Boolean argument required",
            ));
        }
        let expression = argument.id;
        let (key, aggregate) = if meaning == SqlMeaning::BoolAnd {
            (
                format!("min({})", argument.key),
                AggregateKind::Min { expression },
            )
        } else {
            (
                format!("max({})", argument.key),
                AggregateKind::Max { expression },
            )
        };
        let field = self.aggregate_field(c, key, aggregate, scope, depth)?;
        self.field_ref(field, ValueType::boolean(true), loc)
    }

    /// `a IS NOT DISTINCT FROM b` over the equality contract of `a = b`.
    pub(super) fn not_distinct(
        &mut self,
        a: &pg::AExpr,
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        let (left, right) = (required(&a.lexpr)?, required(&a.rexpr)?);
        let (l, r) = self.operand_pair(left, right, scope, post, depth)?;
        self.null_safe_equal(l, r, loc)
    }

    /// `l IS NOT DISTINCT FROM r`: equal present values, or both NULL; never
    /// NULL itself (`core:not_distinct`). A NULL literal operand is the
    /// other's NULL test, and two operands that cannot be NULL are plain
    /// equality.
    pub(in crate::frontend) fn null_safe_equal(
        &mut self,
        l: Scalar,
        r: Scalar,
        loc: i32,
    ) -> Result<Scalar> {
        let null_literal = |this: &Self, value: &Scalar| {
            matches!(
                this.expressions[value.id.0 as usize].kind,
                ExprKind::Literal {
                    value: Literal::Null,
                    ..
                }
            )
        };
        let mut operands = self.equality_operands(vec![l, r], loc)?;
        let r = operands.pop().expect("two operands");
        let l = operands.pop().expect("two operands");
        if null_literal(self, &l) {
            return self.bool_call("core:is_null", vec![r], loc);
        }
        if null_literal(self, &r) {
            return self.bool_call("core:is_null", vec![l], loc);
        }
        let operation = if l.ty.nullable || r.ty.nullable {
            Operation::NotDistinct
        } else {
            Operation::Equal
        };
        self.call(operation.id(), vec![l, r], ValueType::boolean(false), loc)
    }

    /// `x IS [NOT] TRUE`, `x IS [NOT] FALSE`, `x IS [NOT] UNKNOWN` over a
    /// Boolean `x`: never NULL. IS TRUE and IS FALSE are `x IS NOT DISTINCT
    /// FROM TRUE` and `... FALSE`, IS UNKNOWN is `x IS NULL`, and each NOT
    /// form negates its test.
    pub(super) fn boolean_test(
        &mut self,
        test: &pg::BooleanTest,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        use pg::BoolTestType as T;
        let loc = test.location;
        let (truth, negated) = match T::try_from(test.booltesttype).ok() {
            Some(T::IsTrue) => (Some(true), false),
            Some(T::IsNotTrue) => (Some(true), true),
            Some(T::IsFalse) => (Some(false), false),
            Some(T::IsNotFalse) => (Some(false), true),
            Some(T::IsUnknown) => (None, false),
            Some(T::IsNotUnknown) => (None, true),
            _ => return Err(D::new(Code::Syntax, loc, "Boolean test", "unknown test")),
        };
        let value = self.expr(
            required(&test.arg)?,
            scope,
            Some(DataType::Boolean),
            post,
            depth + 1,
        )?;
        if value.ty.data != DataType::Boolean {
            return Err(D::new(
                Code::TypeMismatch,
                loc,
                "IS TRUE/FALSE/UNKNOWN",
                "Boolean operand required",
            ));
        }
        let same = match truth {
            None => self.bool_call("core:is_null", vec![value], loc)?,
            Some(truth) => {
                let constant =
                    self.literal(Literal::Boolean(truth), ValueType::boolean(false), loc)?;
                self.null_safe_equal(value, constant, loc)?
            }
        };
        if negated {
            self.bool_call("core:not", vec![same], loc)
        } else {
            Ok(same)
        }
    }

    /// One WHEN of a CASE as its Boolean condition: the WHEN expression of
    /// a searched CASE, or `subject = value` for a simple CASE (`CASE subject
    /// WHEN value ...`), PostgreSQL's equality, so a NULL subject or value
    /// matches no WHEN.
    fn case_condition(
        &mut self,
        subject: Option<&pg::Node>,
        when: &pg::Node,
        scope: &Scope,
        post: bool,
        depth: usize,
        location: i32,
    ) -> Result<Scalar> {
        let condition = match subject {
            None => self.expr(when, scope, Some(DataType::Boolean), post, depth + 1)?,
            Some(subject) => {
                if self.catalog.symbol(&["=".to_owned()], true, location)? != SqlMeaning::Equality {
                    return Err(D::new(
                        Code::Unsupported,
                        location,
                        "CASE",
                        "simple CASE requires the = equality meaning",
                    ));
                }
                let (l, r) = if super::arithmetic::untyped_constant(subject) {
                    // transformCaseExpr coerces an untyped subject to text
                    // before it resolves any WHEN's `=`.
                    let text = ValueType::text(false).data;
                    let l = self.expr(subject, scope, Some(text.clone()), post, depth + 1)?;
                    let hint = if super::arithmetic::untyped_constant(when) {
                        Some(text)
                    } else {
                        self.peek(when, scope)
                    };
                    (l, self.expr(when, scope, hint, post, depth + 1)?)
                } else {
                    self.operand_pair(subject, when, scope, post, depth)?
                };
                self.equal_call(l, r, location).map_err(|error| {
                    self.simple_case_refusal(subject, when, location, scope, error)
                })?
            }
        };
        if condition.ty.data != DataType::Boolean {
            return Err(D::new(
                Code::TypeMismatch,
                location,
                "CASE WHEN",
                "Boolean condition required",
            ));
        }
        Ok(condition)
    }

    /// A CASE (`CASE [subject] WHEN c THEN v ... [ELSE e] END`, a missing
    /// ELSE being a typed NULL) as nested lazy `core:case_when` occurrences
    /// that preserve WHEN priority; a simple CASE's WHENs are equalities
    /// with its subject. The arms take PostgreSQL's common type
    /// (`select_common_type`): a CASE with a float8 arm is the float8 CASE,
    /// whose ELSE division may carry a structurally proven zero guard; any
    /// other CASE selects values of one admitted value type.
    pub(super) fn searched_case(
        &mut self,
        case: &pg::CaseExpr,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        if case.args.is_empty() {
            return Err(D::new(
                Code::Syntax,
                case.location,
                "CASE",
                "at least one WHEN is required",
            ));
        }
        let subject = case.arg.as_deref();
        let mut arms = Vec::with_capacity(case.args.len());
        for arm in &case.args {
            let N::CaseWhen(when) = node(arm)? else {
                return Err(unsupported(arm, "CASE arm"));
            };
            arms.push((
                required(&when.expr)?,
                required(&when.result)?,
                when.location,
            ));
        }
        let default = case.defresult.as_deref();
        let peeked: Vec<_> = arms
            .iter()
            .map(|(_, result, _)| *result)
            .chain(default)
            .map(|result| self.peek(result, scope))
            .collect();
        if peeked.contains(&Some(DataType::Float64)) {
            return self.float8_case(case, arms, default, &peeked, scope, post, depth);
        }
        let hint = peeked.iter().flatten().next().cloned();
        let results: Vec<_> = arms
            .iter()
            .map(|(_, result, _)| *result)
            .chain(default)
            .collect();
        let preferred = if default.is_some() { arms.len() } else { 0 };
        let (values, base) = self.conditional_values(
            &results,
            hint,
            preferred,
            "CASE",
            case.location,
            scope,
            post,
            depth,
        )?;
        let mut values = self
            .value_common_type(values, "CASE", case.location)
            .map_err(|mut error| {
                if error.code == Code::TypeMismatch {
                    error.offset = usize::try_from(location(results[0])).ok();
                }
                error
            })?;
        self.selectable_values(&values, "CASE", case.location)?;
        let data = values[0].ty.data.clone();
        let mut result = if default.is_some() {
            values.pop().expect("the ELSE value")
        } else {
            self.null_of(data.clone(), case.location)?
        };
        let typmod = common_typmod(values.iter().chain([&result]));
        for ((when, _, location), value) in arms.into_iter().zip(values).rev() {
            let condition = self.case_condition(subject, when, scope, post, depth, location)?;
            let nullable = value.ty.nullable || result.ty.nullable;
            let data = self.selected_type(&value, &result, "CASE", location)?;
            result = self.call(
                Operation::CaseWhen.id(),
                vec![condition, value, result],
                ValueType { data, nullable },
                location,
            )?;
        }
        result.presentation = SqlPresentation {
            base,
            modifier: typmod,
        };
        Ok(result)
    }

    /// The values of CASE results or COALESCE, GREATEST or LEAST arguments,
    /// built with `hint`.
    /// An untyped NULL constant takes `hint`, else the first other value's
    /// built type (PostgreSQL types unknown literals from the other values),
    /// so a value whose type `peek` cannot infer still types the NULLs
    /// beside it; all-NULL values are text, as in PostgreSQL.
    ///
    /// As PostgreSQL resolves the common type before it coerces unknown
    /// literals to it, values of no common type (`construct`'s TypeMismatch,
    /// 42804) take precedence over a literal the hint type's input rejects
    /// as invalid (22P02) or out of range (22003).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn conditional_values(
        &mut self,
        nodes: &[&pg::Node],
        hint: Option<DataType>,
        preferred: usize,
        construct: &str,
        loc: i32,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<(Vec<Scalar>, SqlBase)> {
        let mut built = Vec::with_capacity(nodes.len());
        let mut invalid_literal = None;
        for value in nodes {
            built.push(if untyped_null(value) {
                None
            } else {
                match self.expr(value, scope, hint.clone(), post, depth + 1) {
                    Err(error)
                        if matches!(
                            error.code,
                            Code::InvalidTextRepresentation | Code::NumericValueOutOfRange
                        ) && unknown_literal(value) =>
                    {
                        invalid_literal.get_or_insert(error);
                        None
                    }
                    value => Some(value?),
                }
            });
        }
        if let Some(error) = invalid_literal {
            let typed: Vec<_> = built.into_iter().flatten().collect();
            if !typed.is_empty() {
                self.value_common_type(typed, construct, loc)?;
            }
            return Err(error);
        }
        let data = hint
            .or_else(|| built.iter().flatten().next().map(|v| v.ty.data.clone()))
            .unwrap_or_else(|| ValueType::text(true).data);
        let base = SqlBase::common((preferred..nodes.len()).chain(0..preferred).filter_map(
            |index| {
                let (node, value) = (nodes[index], &built[index]);
                if untyped_null(node) || unknown_literal(node) {
                    None
                } else {
                    value.as_ref().map(|value| value.presentation.base)
                }
            },
        ))
        .unwrap_or(SqlBase::Text);
        let mut values = Vec::with_capacity(nodes.len());
        for (node, built) in nodes.iter().zip(built) {
            let mut value = match built {
                Some(built) => built,
                None => self.null_of(data.clone(), location(node))?,
            };
            value.presentation.coerce_base(base);
            values.push(value);
        }
        Ok((values, base))
    }

    /// `COALESCE(a, b, ...)`: the arguments take PostgreSQL's common type and
    /// lower to one `core:coalesce` over the arguments that are not NULL
    /// constants (PostgreSQL's constant folding drops those), which
    /// evaluates a later argument only on the rows every earlier one leaves
    /// NULL. No argument left is a NULL of the common type; one is itself.
    pub(super) fn coalesce(
        &mut self,
        call: &pg::CoalesceExpr,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        if call.args.is_empty() {
            return Err(D::new(
                Code::Syntax,
                call.location,
                "COALESCE",
                "at least one argument is required",
            ));
        }
        let hint = peek_common(call.args.iter().map(|argument| self.peek(argument, scope)));
        let arguments: Vec<_> = call.args.iter().collect();
        let (values, base) = self.conditional_values(
            &arguments,
            hint,
            0,
            "COALESCE",
            call.location,
            scope,
            post,
            depth,
        )?;
        let values = self.value_common_type(values, "COALESCE", call.location)?;
        let data = values[0].ty.data.clone();
        let typmod = common_typmod(values.iter());
        let mut values: Vec<Scalar> = values
            .into_iter()
            .filter(|value| !self.is_null_literal(value))
            .collect();
        if values.is_empty() {
            let mut value = self.null_of(data, call.location)?;
            value.presentation = SqlPresentation {
                base,
                modifier: typmod,
            };
            return Ok(value);
        }
        if values.len() == 1 {
            let mut value = values.pop().expect("one argument");
            value.presentation = SqlPresentation {
                base,
                modifier: typmod,
            };
            return Ok(value);
        }
        self.selectable_values(&values, "COALESCE", call.location)?;
        let mut data = values[0].ty.data.clone();
        for value in &values[1..] {
            if let (DataType::Geometry(selected), DataType::Geometry(next)) =
                (&data, &value.ty.data)
            {
                data = cugeo_geometry_plan::functions::case_geometry_type(
                    selected, false, next, false,
                )
                .map(DataType::Geometry)
                .map_err(|reason| D::new(Code::Unsupported, call.location, "COALESCE", reason))?;
            }
        }
        let nullable = values.iter().all(|value| value.ty.nullable);
        let mut result = self.call(
            Operation::Coalesce.id(),
            values,
            ValueType { data, nullable },
            call.location,
        )?;
        result.presentation = SqlPresentation {
            base,
            modifier: typmod,
        };
        Ok(result)
    }

    /// `GREATEST(a, b, ...)` and `LEAST(a, b, ...)`: the arguments take
    /// PostgreSQL's common type (as COALESCE's do) and the result is the
    /// largest (smallest) present argument under that type's ordering, NULL
    /// only when every argument is NULL. NULL literal arguments are dropped;
    /// a single remaining argument, of any type, is the result. Two or more
    /// become one `core:greatest` / `core:least` call, whose contract keeps
    /// the earliest of equal arguments (observable for signed zeros and for
    /// numeric values of different display scales). Two or more of a type
    /// PostgreSQL orders but no ordering contract here does (Boolean, text,
    /// bytea, geometry) are Unsupported.
    pub(super) fn min_max(
        &mut self,
        call: &pg::MinMaxExpr,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        let (name, operation) = if call.op == pg::MinMaxOp::IsGreatest as i32 {
            ("GREATEST", Operation::Greatest)
        } else {
            ("LEAST", Operation::Least)
        };
        if call.args.is_empty() {
            return Err(D::new(
                Code::Syntax,
                call.location,
                name,
                "at least one argument is required",
            ));
        }
        let hint = peek_common(call.args.iter().map(|argument| self.peek(argument, scope)));
        let arguments: Vec<_> = call.args.iter().collect();
        let (values, base) =
            self.conditional_values(&arguments, hint, 0, name, call.location, scope, post, depth)?;
        let values = self.value_common_type(values, name, call.location)?;
        let data = values[0].ty.data.clone();
        let presentation = SqlPresentation {
            base,
            modifier: common_typmod(values.iter()),
        };
        let mut values: Vec<Scalar> = values
            .into_iter()
            .filter(|value| !self.is_null_literal(value))
            .collect();
        let mut result = match values.len() {
            0 => self.null_of(data, call.location)?,
            1 => values.pop().expect("one value"),
            _ => {
                if cugeo_geometry_plan::functions::min_max_overload(&data).is_none() {
                    return Err(D::new(
                        Code::Unsupported,
                        call.location,
                        name,
                        format!(
                            "ordering {} values is not implemented",
                            super::scalar::postgres_type(&data)
                        ),
                    ));
                }
                let nullable = values.iter().all(|value| value.ty.nullable);
                self.call(
                    operation.id(),
                    values,
                    ValueType { data, nullable },
                    call.location,
                )?
            }
        };
        result.presentation = presentation;
        Ok(result)
    }

    /// Analyzes the arguments of a construct that is not admitted and that
    /// PostgreSQL resolves to their common type (GREATEST, LEAST, ARRAY), so
    /// their own errors and the common-type error come first, as in
    /// PostgreSQL's analysis.
    pub(super) fn common_arguments(
        &mut self,
        arguments: &[&pg::Node],
        construct: &str,
        loc: i32,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<()> {
        if arguments.is_empty() {
            return Ok(());
        }
        let hint = peek_common(arguments.iter().map(|argument| self.peek(argument, scope)));
        let (values, _) =
            self.conditional_values(arguments, hint, 0, construct, loc, scope, post, depth)?;
        self.value_common_type(values, construct, loc)?;
        Ok(())
    }

    /// `NULLIF(a, b)` returns NULL when equal, otherwise the resolved
    /// left equality operand, including any promotion required by `=`.
    /// Float64 uses canonical NullIf; other types use CaseWhen. Direct int4/int8
    /// equality keeps the first integer type even though the canonical
    /// comparison widens it. `a` has no side effects, so evaluating it in
    /// the condition and the ELSE arm raises exactly where PostgreSQL's
    /// single evaluation raises.
    pub(super) fn null_if_case(
        &mut self,
        left: &pg::Node,
        right: &pg::Node,
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        let (original, comparand) = self.operand_pair(left, right, scope, post, depth)?;
        // PostgreSQL resolves `=` over these operands, so a value the
        // frontend cannot select is a missing capability, not a mismatch.
        if original.ty.data == comparand.ty.data || self.resolves_equality(left, right, scope) {
            self.selectable_values(std::slice::from_ref(&original), "NULLIF", loc)?;
        }
        let integer_first = matches!(original.ty.data, DataType::Int32 | DataType::Int64);
        let mut operands = self.equality_operands(vec![original.clone(), comparand], loc)?;
        let comparand = operands.pop().expect("two operands");
        let compared = operands.pop().expect("two operands");
        if compared.ty.data == DataType::Float64 {
            return self.call(
                Operation::NullIf.id(),
                vec![compared, comparand],
                ValueType::float64(true),
                loc,
            );
        }
        let value = if integer_first
            && matches!(
                compared.ty.data,
                DataType::Decimal { .. } | DataType::Numeric
            ) {
            if compared.ty.data == DataType::Numeric {
                compared.clone()
            } else {
                self.call(
                    Operation::ToNumeric.id(),
                    vec![original],
                    ValueType::numeric(compared.ty.nullable),
                    loc,
                )?
            }
        } else {
            original
        };
        let data = value.ty.data.clone();
        let presentation = self.null_if_presentation(&value, &data);
        let null = self.null_of(data.clone(), loc)?;
        self.selectable_values(&[value.clone(), null.clone()], "NULLIF", loc)?;
        let equal = self.equal_call(compared, comparand, loc)?;
        let mut result = self.call(
            Operation::CaseWhen.id(),
            vec![equal, null, value],
            ValueType {
                data,
                nullable: true,
            },
            loc,
        )?;
        result.presentation = presentation;
        Ok(result)
    }

    pub(super) fn null_if_presentation(&self, value: &Scalar, data: &DataType) -> SqlPresentation {
        let mut presentation = value.presentation.clone();
        presentation.coerce_base(self.presentation(data).base);
        presentation
    }

    /// Values of one CASE, COALESCE, GREATEST or LEAST promoted to their
    /// common type: the numeric promotions of [`Self::common_type`], then a
    /// Decimal literal of a Decimal column's scale that fits its precision
    /// takes that Decimal type (its value and display scale are unchanged).
    /// Exact numerics still of different types (Decimal scales, Decimal
    /// beside Numeric) resolve to unconstrained numeric, as PostgreSQL drops
    /// a typmod the values do not share: each Decimal converts to Numeric
    /// keeping its value and display scale. Other values left of different
    /// types (Timestamp or Duration units) have no admitted common type.
    pub(super) fn value_common_type(
        &mut self,
        values: Vec<Scalar>,
        construct: &str,
        loc: i32,
    ) -> Result<Vec<Scalar>> {
        if values
            .iter()
            .all(|value| matches!(value.ty.data, DataType::Geometry(_)))
        {
            return self.geometry_null_common_type(values, loc);
        }
        let mut values = self
            .common_type(values, loc)
            .map_err(|error| match error.code {
                Code::TypeMismatch => D {
                    subject: crate::SqlSubject::Text(construct.into()),
                    detail: "the values have no common type".into(),
                    ..error
                },
                _ => error,
            })?;
        let literal =
            |this: &Self, value: &Scalar| match &this.expressions[value.id.0 as usize].kind {
                ExprKind::Literal {
                    value: Literal::Decimal(unscaled),
                    ..
                } => Some(unscaled.clone()),
                _ => None,
            };
        let declared = values
            .iter()
            .find(|value| {
                matches!(value.ty.data, DataType::Decimal { .. }) && literal(self, value).is_none()
            })
            .map(|value| value.ty.data.clone());
        if let Some(DataType::Decimal { precision, scale }) = declared {
            for value in &mut values {
                let DataType::Decimal {
                    precision: own_precision,
                    scale: own_scale,
                } = value.ty.data
                else {
                    continue;
                };
                if (own_precision, own_scale) == (precision, scale) {
                    continue;
                }
                if let Some(unscaled) = literal(self, value) {
                    if own_scale == scale && own_precision - own_scale <= precision - scale {
                        let presentation = value.presentation.clone();
                        *value = self.literal(
                            Literal::Decimal(unscaled),
                            ValueType::decimal(precision, scale, value.ty.nullable),
                            loc,
                        )?;
                        value.presentation = presentation;
                    }
                }
            }
        }
        let exact = |data: &DataType| matches!(data, DataType::Decimal { .. } | DataType::Numeric);
        if values
            .iter()
            .any(|value| value.ty.data != values[0].ty.data)
            && values.iter().all(|value| exact(&value.ty.data))
        {
            for value in &mut values {
                if value.ty.data != DataType::Numeric {
                    let ty = ValueType::numeric(value.ty.nullable);
                    let presentation = value.presentation.clone();
                    *value = self.call("core:to_numeric", vec![value.clone()], ty, loc)?;
                    value.presentation = presentation;
                }
            }
        }
        let first = values[0].ty.data.clone();
        if values.iter().any(|value| value.ty.data != first) {
            return Err(D::new(
                Code::Unsupported,
                loc,
                construct,
                "values of different Timestamp or Duration units have no admitted common type",
            ));
        }
        Ok(values)
    }

    /// The type of a CASE or COALESCE selecting between `then` and
    /// `otherwise`: geometry values yield the geometry type the binder
    /// derives (`cugeo_geometry_plan::functions::case_geometry_type`), any other
    /// values share one type.
    fn selected_type(
        &self,
        then: &Scalar,
        otherwise: &Scalar,
        construct: &str,
        loc: i32,
    ) -> Result<DataType> {
        match (&then.ty.data, &otherwise.ty.data) {
            (DataType::Geometry(then_type), DataType::Geometry(else_type)) => {
                cugeo_geometry_plan::functions::case_geometry_type(
                    then_type,
                    self.is_null_literal(then),
                    else_type,
                    self.is_null_literal(otherwise),
                )
                .map(DataType::Geometry)
                .map_err(|reason| D::new(Code::Unsupported, loc, construct, reason))
            }
            _ => Ok(then.ty.data.clone()),
        }
    }

    /// The selected values of one CASE, of a COALESCE that still chooses
    /// between values, or of a NULLIF: a value type a conditional can
    /// select. PostgreSQL selects values of every type, so another type
    /// (bytea, geography, an opaque source type) is a missing capability,
    /// `UnadmittedType`.
    fn selectable_values(&self, values: &[Scalar], construct: &str, loc: i32) -> Result<()> {
        let first = &values[0].ty.data;
        if *first != DataType::Float64
            && !matches!(first, DataType::Geometry(_))
            && !cugeo_geometry_plan::catalog::case_value_type(first)
        {
            return Err(D::new(
                Code::UnadmittedType,
                loc,
                construct,
                format!(
                    "selecting between {} values is not implemented; values must be Boolean, int4/int8, float8, exact numeric, text, date, timestamp, interval or geometry",
                    super::scalar::postgres_type(first)
                ),
            ));
        }
        Ok(())
    }

    /// The float8 searched CASE: every arm is a number and converts to
    /// float8 (PostgreSQL resolves a CASE over float8 and integer or numeric
    /// arms to float8, the numeric category's preferred type).
    #[allow(clippy::too_many_arguments)]
    fn float8_case(
        &mut self,
        case: &pg::CaseExpr,
        arms: Vec<(&pg::Node, &pg::Node, i32)>,
        default: Option<&pg::Node>,
        peeked: &[Option<DataType>],
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        let subject = case.arg.as_deref();
        let mut zero_guards = BTreeSet::new();
        for (when, _, _) in &arms {
            if let Some(guard) = case_zero_guard(subject, when) {
                zero_guards.insert(guard);
            }
        }
        let number = |data: &DataType| {
            matches!(
                data,
                DataType::Int32
                    | DataType::Int64
                    | DataType::Numeric
                    | DataType::Decimal { .. }
                    | DataType::Float64
            )
        };
        if peeked.iter().flatten().any(|data| !number(data)) {
            return Err(D::new(
                Code::TypeMismatch,
                case.location,
                "CASE result",
                "CASE arms have no common type",
            ));
        }
        let mut result = match default {
            Some(default) => {
                self.guarded_case_default(default, &zero_guards, scope, post, depth + 1)?
            }
            None => self.literal(Literal::Null, ValueType::float64(true), case.location)?,
        };
        result = self.coerce_float64(result, case.location)?;
        for (when, value_node, location) in arms.into_iter().rev() {
            let condition = self.case_condition(subject, when, scope, post, depth, location)?;
            let value = self.expr(value_node, scope, Some(DataType::Float64), post, depth + 1)?;
            let value = self.coerce_float64(value, location)?;
            let nullable = value.ty.nullable || result.ty.nullable;
            result = self.call(
                Operation::CaseWhen.id(),
                vec![condition, value, result],
                ValueType::float64(nullable),
                location,
            )?;
        }
        Ok(result)
    }
}

/// The SQL typmod of a CASE, COALESCE, GREATEST or LEAST over `values`: the
/// one they all declare, else none (PostgreSQL's `select_common_typmod`; a
/// NULL value of a CASE declares none).
fn common_typmod<'a>(values: impl Iterator<Item = &'a Scalar>) -> Option<ExprTypmod> {
    let mut values = values;
    let first = values.next()?.presentation.modifier.clone()?;
    values
        .all(|value| value.presentation.modifier.as_ref() == Some(&first))
        .then_some(first)
}

/// The type hint of CASE arms or COALESCE, GREATEST or LEAST arguments:
/// float8 when any is float8 (the numeric category's preferred type),
/// otherwise the promoted numeric type or the first known nonnumeric type.
pub(super) fn peek_common(types: impl Iterator<Item = Option<DataType>>) -> Option<DataType> {
    let types: Vec<_> = types.flatten().collect();
    if types.contains(&DataType::Float64) {
        return Some(DataType::Float64);
    }
    if types
        .iter()
        .all(|ty| cugeo_geometry_plan::arithmetic::numeric_rank(ty).is_some())
    {
        let common = types
            .iter()
            .max_by_key(|ty| cugeo_geometry_plan::arithmetic::numeric_rank(ty))?;
        return Some(
            if matches!(common, DataType::Decimal { .. } | DataType::Numeric)
                && types.iter().any(|ty| ty != common)
            {
                DataType::Numeric
            } else {
                common.clone()
            },
        );
    }
    types.into_iter().next()
}
