// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL type resolution for scalar expressions: type peeking and inference, function
//! meaning lookup, cast target types and aggregate result types.
//!
//! Does not own: expression normalization (`scalar`), operand coercion
//! (`operands`) or literal/constant handling (`constants`).

use super::*;

impl Builder<'_> {
    pub(in crate::frontend) fn peek(&self, n: &pg::Node, scope: &Scope) -> Option<DataType> {
        match n.node.as_ref()? {
            N::ColumnRef(c) => scope
                .column(&names(&c.fields).ok()?, c.location)
                .ok()
                .map(|c| c.ty.data.clone()),
            N::SubLink(_) => scope
                .scalar_subqueries
                .get(&scalar_subquery_key(n))
                .map(|column| column.ty.data.clone()),
            N::ParamRef(p) => self
                .schema
                .parameters
                .get(&p.number.to_string())
                .map(|t| t.data.clone()),
            N::AConst(c) if !c.isnull => match &c.val {
                Some(pg::a_const::Val::Ival(_)) => Some(DataType::Int32),
                Some(pg::a_const::Val::Boolval(_)) => Some(DataType::Boolean),
                // PostgreSQL types an integer literal past int4, decimal or
                // 0x/0o/0b, as int8 when it fits.
                Some(pg::a_const::Val::Fval(f)) if literals::integer_input(&f.fval, 64).is_ok() => {
                    Some(if literals::integer_input(&f.fval, 32).is_ok() {
                        DataType::Int32
                    } else {
                        DataType::Int64
                    })
                }
                Some(pg::a_const::Val::Fval(f)) => literals::decimal_constant(&f.fval)
                    .ok()
                    .map(|_| DataType::Numeric),
                _ => None,
            },
            N::TypeCast(c) => self.cast_type(c).ok(),
            N::FuncCall(c) => {
                // Each argument is peeked once; a bytea argument the reference
                // casts to geometry takes the cast's type.
                let mut types: Vec<_> = c
                    .args
                    .iter()
                    .map(|argument| self.peek(argument, scope))
                    .collect();
                if let Some(positions) = self.geometry_cast_positions(c, &types).ok()? {
                    let geometry = self.geometry_cast_type();
                    for position in positions {
                        types[position] = geometry.clone();
                    }
                }
                self.peek_call(c, scope, &types)
            }
            N::CaseExpr(case) => peek_common(
                case.args
                    .iter()
                    .filter_map(|arm| match arm.node.as_ref() {
                        Some(N::CaseWhen(when)) => when.result.as_deref(),
                        _ => None,
                    })
                    .chain(case.defresult.as_deref())
                    .map(|result| self.peek(result, scope)),
            ),
            N::CoalesceExpr(call) => {
                peek_common(call.args.iter().map(|argument| self.peek(argument, scope)))
            }
            N::MinMaxExpr(call) => {
                peek_common(call.args.iter().map(|argument| self.peek(argument, scope)))
            }
            N::AExpr(a) if a.lexpr.is_none() => a.rexpr.as_ref().and_then(|r| self.peek(r, scope)),
            N::AExpr(a)
                if pg::AExprKind::try_from(a.kind).ok() == Some(pg::AExprKind::AexprNullif) =>
            {
                let left = required(&a.lexpr).ok()?;
                let right = required(&a.rexpr).ok()?;
                if self.peek(left, scope).is_none() && self.peek(right, scope).is_none() {
                    return None;
                }
                let base = self.nullif_base(
                    self.peek_presentation(left, scope).base,
                    self.peek_presentation(right, scope).base,
                );
                match base {
                    SqlBase::Numeric => Some(DataType::Numeric),
                    SqlBase::Text => Some(ValueType::text(false).data),
                    _ if self.peek_base(left, scope) == Some(base) => self.peek(left, scope),
                    _ => self.peek(right, scope),
                }
            }
            N::AExpr(a) if arithmetic_operator(a).is_some() => Self::peek_arithmetic(
                arithmetic_operator(a).expect("checked by the guard"),
                a.lexpr.as_deref().and_then(|left| self.peek(left, scope)),
                a.rexpr.as_deref().and_then(|right| self.peek(right, scope)),
            ),
            N::AExpr(a) if self.distance_operator(a) => Some(DataType::Float64),
            N::AExpr(a) if pg::AExprKind::try_from(a.kind).ok() == Some(pg::AExprKind::AexprOp) => {
                self.peek_operator(a, scope)
            }
            N::BoolExpr(_) | N::NullTest(_) | N::BooleanTest(_) | N::AExpr(_) => {
                Some(DataType::Boolean)
            }
            _ => None,
        }
    }
    /// The type of the call `c` whose arguments peek as `types`.
    fn peek_call(
        &self,
        c: &pg::FuncCall,
        scope: &Scope,
        types: &[Option<DataType>],
    ) -> Option<DataType> {
        match self.function(c).ok()? {
            SqlMeaning::Count => Some(DataType::Int64),
            SqlMeaning::RowNumber | SqlMeaning::Rank | SqlMeaning::DenseRank => {
                Some(DataType::Int64)
            }
            SqlMeaning::PercentRank | SqlMeaning::CumeDist => Some(DataType::Float64),
            SqlMeaning::Ntile => Some(DataType::Int32),
            SqlMeaning::FirstValue | SqlMeaning::LastValue => types.first()?.clone(),
            SqlMeaning::Lag | SqlMeaning::Lead => {
                peek_common(types.first().into_iter().chain(types.get(2)).cloned())
            }
            SqlMeaning::Average => match types.first()?.clone()? {
                DataType::Float64 => Some(DataType::Float64),
                DataType::Int32
                | DataType::Int64
                | DataType::Decimal { .. }
                | DataType::Numeric => Some(DataType::Numeric),
                DataType::Duration { unit } => Some(DataType::Duration { unit }),
                _ => None,
            },
            SqlMeaning::Sum => sum_type(types.first()?.as_ref()?).map(|ty| ty.data),
            SqlMeaning::Min | SqlMeaning::Max => {
                extremum_type(types.first()?.as_ref()?).map(|ty| ty.data)
            }
            SqlMeaning::BoolAnd | SqlMeaning::BoolOr => Some(DataType::Boolean),
            SqlMeaning::Union if c.args.len() == 1 => {
                let DataType::Geometry(geometry) = types.first()?.clone()? else {
                    return None;
                };
                Some(DataType::Geometry(
                    cugeo_geometry_plan::functions::union_result_type(geometry),
                ))
            }
            SqlMeaning::Collect => {
                let argument = collect_geometry_argument(self, c).ok()?;
                // The geometry of `ST_Collect(ARRAY_AGG(x))` is `x`, inside
                // an aggregate that nests no further.
                let ty = match c.args.iter().position(|arg| std::ptr::eq(arg, argument)) {
                    Some(position) => types[position].clone(),
                    None => self.peek(argument, scope),
                };
                let DataType::Geometry(mut geometry) = ty? else {
                    return None;
                };
                geometry.families = Family::all();
                geometry.may_be_empty = true;
                Some(DataType::Geometry(geometry))
            }
            SqlMeaning::ArrayAgg => None,
            SqlMeaning::DateTrunc => match types.get(1)?.clone()? {
                DataType::Timestamp { .. } => Some(DataType::Timestamp {
                    unit: TimeUnit::Microsecond,
                }),
                _ => None,
            },
            SqlMeaning::GeomFromWkb => {
                let operand = match types.first()?.clone() {
                    Some(data @ (DataType::Binary | DataType::Geometry(_))) => ValueType {
                        data,
                        nullable: true,
                    },
                    _ => return Some(generic_geometry().data),
                };
                let label = match c.args.get(1).map(literal_srid) {
                    None => None,
                    Some(Some(Some(label))) => Some(Literal::Int32(label)),
                    Some(_) => return Some(generic_geometry().data),
                };
                if let (DataType::Geometry(_), Some(label)) = (&operand.data, &label) {
                    return cugeo_geometry_plan::functions::set_srid_signature(
                        &[&operand, &ValueType::int32(false)],
                        label,
                    )
                    .ok()
                    .map(|(_, ty)| ty.data);
                }
                let label_type = ValueType::int32(false);
                let arguments = match label {
                    Some(_) => vec![&operand, &label_type],
                    None => vec![&operand],
                };
                cugeo_geometry_plan::functions::wkb_decode_signature(&arguments, label.as_ref())
                    .ok()
                    .map(|(_, ty)| ty.data)
            }
            SqlMeaning::GeomFromText => Some(
                wkt_string_literal(c.args.first()?)
                    .and_then(|text| geometry_wkt_literal_type(&text))
                    .unwrap_or_else(|| ValueType::geometry(Family::all(), true))
                    .data,
            ),
            SqlMeaning::MakePoint => Some(ValueType::geometry([Family::Point], true).data),
            SqlMeaning::MakeEnvelope => Some(ValueType::geometry([Family::Polygon], true).data),
            SqlMeaning::SetSrid | SqlMeaning::Transform => {
                let geometry = ValueType {
                    data: types
                        .first()?
                        .clone()
                        .unwrap_or_else(|| generic_geometry().data),
                    nullable: true,
                };
                let Some(label) = literal_srid(c.args.get(1)?) else {
                    // Preserve SQL's Geometry domain for contextual parameters;
                    // lowering reports the declined label's typed diagnostic.
                    return Some(generic_geometry().data);
                };
                let literal = label.map_or(Literal::Null, Literal::Int32);
                (if self.function(c).ok()? == SqlMeaning::Transform {
                    cugeo_geometry_plan::functions::transform_signature
                } else {
                    cugeo_geometry_plan::functions::set_srid_signature
                })(&[&geometry, &ValueType::int32(label.is_none())], &literal)
                .ok()
                .map(|(_, ty)| ty.data)
            }
            SqlMeaning::Distance
            | SqlMeaning::X
            | SqlMeaning::Y
            | SqlMeaning::Length
            | SqlMeaning::Area => Some(DataType::Float64),
            SqlMeaning::MakeLine => Some(ValueType::geometry([Family::LineString], true).data),
            SqlMeaning::Intersection => Some(generic_geometry().data),
            SqlMeaning::ConvexHull => Some(generic_geometry().data),
            meaning if super::functions::is_function(meaning) => {
                Some(super::functions::peek_result(meaning))
            }
            meaning if meaning.operation().is_some() => Some(DataType::Boolean),
            _ => None,
        }
    }
    pub(in crate::frontend) fn infer(
        &mut self,
        n: &pg::Node,
        scope: &Scope,
        expected: Option<DataType>,
        depth: usize,
    ) -> Result<()> {
        self.infer_node(n, scope, expected, depth)
            .map_err(|error| self.reference_precedence(n, scope, error))
    }

    fn infer_node(
        &mut self,
        n: &pg::Node,
        scope: &Scope,
        expected: Option<DataType>,
        depth: usize,
    ) -> Result<()> {
        self.visit(depth, n)?;
        match node(n)? {
            N::ParamRef(p) => {
                if p.number <= 0 || p.number > 65535 {
                    return Err(D::new(
                        Code::InvalidName,
                        p.location,
                        "parameter",
                        "number outside 1..65535",
                    ));
                }
                if expected.is_none() && !self.schema.parameters.contains_key(&p.number.to_string())
                {
                    return Err(D::new(
                        Code::MissingDeclaration,
                        p.location,
                        p.number,
                        "type required at the first unresolved parameter occurrence",
                    ));
                }
                if let Some(ty) = expected {
                    let key = p.number.to_string();
                    if let Some(prior) = self.schema.parameters.get(&key) {
                        if !(same_domain(&prior.data, &ty)
                            || integers(&prior.data) && (integers(&ty) || ty == DataType::Float64))
                        {
                            return Err(D::new(
                                Code::TypeMismatch,
                                p.location,
                                key,
                                "incompatible parameter contexts",
                            ));
                        }
                    } else {
                        self.parameter_presentation
                            .insert(key.clone(), self.presentation(&ty));
                        self.schema.parameters.insert(
                            key,
                            ValueType {
                                data: ty,
                                nullable: true,
                            },
                        );
                    }
                }
            }
            N::TypeCast(c) => {
                let (data, _, base, _) = self.cast_target(c)?;
                let argument = required(&c.arg)?;
                if matches!(data, DataType::Geometry(_))
                    && self.peek(argument, scope) == Some(DataType::Binary)
                {
                    self.infer(argument, scope, Some(DataType::Binary), depth + 1)?;
                } else if matches!(data, DataType::Geography(_))
                    && matches!(self.peek(argument, scope), Some(DataType::Geometry(_)))
                {
                    self.infer(argument, scope, Some(generic_geometry().data), depth + 1)?;
                } else {
                    self.infer_context(argument, scope, Some(data), Some(base), depth + 1)?;
                }
            }
            N::SubLink(_) => {
                let key = scalar_subquery_key(n);
                let column = scope.scalar_subqueries.get(&key).ok_or_else(|| {
                    D::new(
                        Code::InvalidName,
                        location(n),
                        "scalar subquery",
                        "scalar subquery was not bound in this SELECT scope",
                    )
                })?;
                if expected.is_some_and(|expected| !same_domain(&column.ty.data, &expected)) {
                    return Err(D::new(
                        Code::TypeMismatch,
                        location(n),
                        "scalar subquery",
                        "scalar subquery type is incompatible with its expression context",
                    ));
                }
            }
            N::BoolExpr(b) => {
                for a in &b.args {
                    self.infer(a, scope, Some(DataType::Boolean), depth + 1)?;
                }
            }
            N::NullTest(t) => self.infer(required(&t.arg)?, scope, None, depth + 1)?,
            N::BooleanTest(t) => {
                self.infer(required(&t.arg)?, scope, Some(DataType::Boolean), depth + 1)?
            }
            N::CaseExpr(case) => {
                if case.args.is_empty() {
                    return Err(D::new(
                        Code::Syntax,
                        case.location,
                        "CASE",
                        "at least one WHEN is required",
                    ));
                }
                let mut whens = Vec::with_capacity(case.args.len());
                let mut results = Vec::with_capacity(case.args.len() + 1);
                for when in &case.args {
                    let N::CaseWhen(when) = node(when)? else {
                        return Err(unsupported(when, "CASE arm"));
                    };
                    whens.push(required(&when.expr)?);
                    results.push(required(&when.result)?);
                }
                // A simple CASE compares its subject with every WHEN value,
                // so they type one another as `=` operands do.
                let subject = case.arg.as_deref();
                let condition_hint = match subject {
                    None => Some(DataType::Boolean),
                    Some(subject) => self
                        .peek(subject, scope)
                        .or_else(|| whens.iter().find_map(|when| self.peek(when, scope))),
                };
                if let Some(subject) = subject {
                    self.infer(subject, scope, condition_hint.clone(), depth + 1)?;
                }
                for when in whens {
                    self.infer(when, scope, condition_hint.clone(), depth + 1)?;
                }
                results.extend(case.defresult.as_deref());
                let hint = self.common_hint(results.iter().copied(), scope);
                let base = self.common_base(
                    case.defresult
                        .as_deref()
                        .into_iter()
                        .chain(results.iter().take(case.args.len()).copied()),
                    scope,
                );
                for result in results {
                    self.infer_context(result, scope, hint.clone(), base, depth + 1)?;
                }
            }
            N::CoalesceExpr(call) => {
                let hint = self.common_hint(call.args.iter(), scope);
                let base = self.common_base(call.args.iter(), scope);
                for argument in &call.args {
                    self.infer_context(argument, scope, hint.clone(), base, depth + 1)?;
                }
            }
            N::MinMaxExpr(call) => {
                let hint = self.common_hint(call.args.iter(), scope);
                let base = self.common_base(call.args.iter(), scope);
                for argument in &call.args {
                    self.infer_context(argument, scope, hint.clone(), base, depth + 1)?;
                }
            }
            N::FuncCall(c) => {
                let kind = self
                    .function(c)
                    .map_err(|error| self.unadmitted_call(c, scope, error))?;
                if let Some(rewritten) = self.implicit_geometry_casts(c, scope)? {
                    let call = pg::Node {
                        node: Some(N::FuncCall(Box::new(rewritten.clone()))),
                    };
                    return self
                        .infer_node(&call, scope, expected, depth)
                        .map_err(|error| self.rewritten_refusal(c, &rewritten, scope, error));
                }
                if matches!(kind, SqlMeaning::Distance | SqlMeaning::DWithin)
                    && self.geography_metric(
                        kind.operation().unwrap(),
                        &c.args.iter().collect::<Vec<_>>(),
                        scope,
                    )
                {
                    for (index, argument) in c.args.iter().enumerate() {
                        let expected = self.geography_metric_operand(
                            kind.operation().unwrap(),
                            index,
                            argument,
                            scope,
                        );
                        self.infer(argument, scope, Some(expected), depth + 1)?;
                    }
                    return Ok(());
                }
                if matches!(kind, SqlMeaning::Lag | SqlMeaning::Lead) && c.args.len() == 3 {
                    let arguments = [&c.args[0], &c.args[2]];
                    let hint = self.common_hint(arguments.into_iter(), scope);
                    let base = self.common_base(arguments.into_iter(), scope);
                    self.infer_context(&c.args[0], scope, hint.clone(), base, depth + 1)?;
                    self.infer(&c.args[1], scope, Some(DataType::Int32), depth + 1)?;
                    self.infer_context(&c.args[2], scope, hint, base, depth + 1)?;
                    return Ok(());
                }
                if is_geometry_constructor(kind) {
                    let ordinates = match kind {
                        SqlMeaning::MakePoint => 2,
                        SqlMeaning::MakeEnvelope => 4,
                        _ => 0,
                    };
                    for (index, argument) in c.args.iter().enumerate() {
                        let expected = match kind {
                            _ if index < ordinates => DataType::Float64,
                            SqlMeaning::GeomFromText if index == 0 => ValueType::text(false).data,
                            SqlMeaning::SetSrid | SqlMeaning::Transform if index == 0 => {
                                generic_geometry().data
                            }
                            SqlMeaning::Transform
                                if c.args.len() == 3 && index == 1
                                    || matches!(
                                        self.peek(argument, scope),
                                        Some(DataType::Text { .. })
                                    ) =>
                            {
                                ValueType::text(false).data
                            }
                            SqlMeaning::SetSrid | SqlMeaning::Transform => DataType::Int32,
                            // SRID operands are integer literals.
                            _ => continue,
                        };
                        self.infer(argument, scope, Some(expected), depth + 1)?;
                    }
                    return Ok(());
                }
                if kind == SqlMeaning::DateTrunc {
                    self.date_trunc_unit_literal(c)?;
                    self.infer(
                        &c.args[0],
                        scope,
                        Some(ValueType::text(false).data),
                        depth + 1,
                    )?;
                    self.infer(&c.args[1], scope, None, depth + 1)?;
                    return Ok(());
                }
                if kind == SqlMeaning::Collect {
                    let argument = collect_geometry_argument(self, c)?;
                    self.infer(argument, scope, Some(generic_geometry().data), depth + 1)?;
                    return Ok(());
                }
                if kind == SqlMeaning::Union && c.args.len() == 1 {
                    self.infer(&c.args[0], scope, Some(generic_geometry().data), depth + 1)?;
                    return Ok(());
                }
                if kind == SqlMeaning::ArrayAgg {
                    return Err(D::new(
                        Code::Unsupported,
                        c.location,
                        "array_agg",
                        "ARRAY_AGG is admitted only inside ST_Collect over one Geometry expression",
                    ));
                }
                if super::functions::is_function(kind) {
                    for (index, argument) in c.args.iter().enumerate() {
                        let hint = super::functions::operand_hint(kind, index);
                        self.infer(argument, scope, hint, depth + 1)?;
                    }
                    return Ok(());
                }
                if let Some(operation) = kind
                    .operation()
                    .filter(|operation| operation.is_spatial())
                    .filter(|_| {
                        !c.args
                            .iter()
                            .any(|a| matches!(self.peek(a, scope), Some(DataType::Geometry(_))))
                    })
                {
                    // An operand that is itself an unresolvable call is the
                    // cause: report it, not the overload choice it blocks.
                    for argument in &c.args {
                        if let Some(N::FuncCall(inner)) = argument.node.as_ref() {
                            self.call_meaning(inner, scope)?;
                        }
                    }
                    // No implicit cast takes an integer to the geometry,
                    // geography or text operand of any overload, so PostgreSQL
                    // rejects the call (42883): lowering raises the geometry
                    // operand mismatch.
                    let integer_operand = c
                        .args
                        .iter()
                        .take(super::spatial::geometry_arity(operation))
                        .any(|a| self.peek(a, scope).is_some_and(|ty| integers(&ty)));
                    if !integer_operand {
                        return Err(self.overload_refusal(
                            c,
                            scope,
                            D::new(
                                Code::Unsupported,
                                c.location,
                                "spatial function",
                                "at least one declared geometry operand is required to select \
                                 the geometry overload",
                            ),
                        ));
                    }
                }
                for (index, a) in c.args.iter().enumerate() {
                    self.infer(
                        a,
                        scope,
                        if kind == SqlMeaning::GeomFromWkb && index == 0 {
                            Some(DataType::Binary)
                        } else if kind == SqlMeaning::GeomFromWkb {
                            Some(DataType::Int32)
                        } else if matches!(kind, SqlMeaning::BoolAnd | SqlMeaning::BoolOr) {
                            Some(DataType::Boolean)
                        } else if kind.operation().is_some() {
                            Some(if index < 2 {
                                generic_geometry().data
                            } else {
                                DataType::Float64
                            })
                        } else {
                            None
                        },
                        depth + 1,
                    )?;
                }
            }
            N::AExpr(a) if pg::AExprKind::try_from(a.kind).ok() == Some(pg::AExprKind::AexprIn) => {
                let left = required(&a.lexpr)?;
                let Some(N::List(list)) = required(&a.rexpr)?.node.as_ref() else {
                    return Ok(());
                };
                let ty = self
                    .peek(left, scope)
                    .or_else(|| list.items.iter().find_map(|item| self.peek(item, scope)));
                let constants: Vec<_> =
                    list.items.iter().filter(|item| !has_column(item)).collect();
                let base = (constants.len() > 1)
                    .then(|| self.common_base(std::iter::once(left).chain(constants), scope))
                    .flatten();
                self.infer_context(left, scope, ty.clone(), base, depth + 1)?;
                for item in &list.items {
                    self.infer_context(
                        item,
                        scope,
                        ty.clone(),
                        if has_column(item) { None } else { base },
                        depth + 1,
                    )?;
                }
            }
            N::AExpr(a) => {
                if let (Some(l), Some(r)) = (&a.lexpr, &a.rexpr) {
                    let kind = pg::AExprKind::try_from(a.kind).ok();
                    let op = names(&a.name).ok();
                    let lt = self.peek(l, scope);
                    let rt = self.peek(r, scope);
                    // PostgreSQL resolves an unknown or parameter operand of
                    // textcat as text, whatever the other operand is.
                    if kind == Some(pg::AExprKind::AexprOp)
                        && op.as_ref().is_some_and(|parts| {
                            self.catalog.symbol(parts, true, a.location)
                                == Ok(SqlMeaning::TextConcat)
                        })
                    {
                        let text = || Some(ValueType::text(false).data);
                        self.infer(l, scope, lt.or_else(text), depth + 1)?;
                        self.infer(r, scope, rt.or_else(text), depth + 1)?;
                        return Ok(());
                    }
                    if kind == Some(pg::AExprKind::AexprNullif)
                        && (lt.is_none() || rt.is_none())
                        && lt != Some(DataType::Float64)
                        && rt != Some(DataType::Float64)
                    {
                        let hint = self.peek(n, scope);
                        let base = self.peek_base(n, scope);
                        self.infer_context(l, scope, lt.or(hint.clone()), base, depth + 1)?;
                        self.infer_context(r, scope, rt.or(hint), base, depth + 1)?;
                        return Ok(());
                    }
                    if (kind == Some(pg::AExprKind::AexprNullif)
                        || op.as_ref().is_some_and(|parts| {
                            parts.len() == 1 && matches!(parts[0].as_str(), "+" | "-" | "/")
                        }))
                        && (lt == Some(DataType::Float64) || rt == Some(DataType::Float64))
                    {
                        self.infer(l, scope, float_context(l, lt), depth + 1)?;
                        self.infer(r, scope, float_context(r, rt), depth + 1)?;
                    } else {
                        // An unresolved operator parameter takes numeric without a typmod.
                        let hint = |node: &pg::Node,
                                    ty: Option<DataType>,
                                    schema: &SchemaSnapshot| {
                            ty.map(|ty| match (&node.node, ty) {
                                (Some(N::ParamRef(p)), DataType::Decimal { .. })
                                    if !schema.parameters.contains_key(&p.number.to_string()) =>
                                {
                                    DataType::Numeric
                                }
                                (_, ty) => ty,
                            })
                        };
                        self.infer(
                            l,
                            scope,
                            hint(l, lt.or(rt.clone()), &self.schema),
                            depth + 1,
                        )?;
                        self.infer(
                            r,
                            scope,
                            hint(r, rt.or_else(|| self.peek(l, scope)), &self.schema),
                            depth + 1,
                        )?;
                    }
                }
            }
            _ => (),
        }
        Ok(())
    }
    pub(in crate::frontend) fn function(&self, c: &pg::FuncCall) -> Result<SqlMeaning> {
        if c.agg_within_group || c.func_variadic {
            return Err(D::new(
                Code::Unsupported,
                c.location,
                "function",
                "WITHIN GROUP/variadic calls are not admitted",
            ));
        }
        let meaning = self
            .catalog
            .symbol(&names(&c.funcname)?, false, c.location)?;
        let union_aggregate = meaning == SqlMeaning::Union && c.args.len() == 1 && !c.agg_star;
        if union_aggregate && c.over.is_some() {
            return Err(D::new(
                Code::Unsupported,
                c.location,
                "st_union",
                "the ST_Union(geometry) aggregate over a window is not admitted",
            ));
        }

        if !c.agg_order.is_empty() {
            return Err(D::new(
                Code::Unsupported,
                c.location,
                "function",
                "aggregate ORDER BY is not admitted",
            ));
        }
        if meaning == SqlMeaning::CollectionExtract && c.args.len() == 1 && !c.agg_star {
            return Err(D::new(
                Code::Unsupported,
                c.location,
                "st_collectionextract",
                "CollectionExtract requires literal polygon selector 3",
            ));
        }
        if matches!(
            meaning,
            SqlMeaning::Intersection
                | SqlMeaning::Difference
                | SqlMeaning::Union
                | SqlMeaning::SymDifference
        ) && c.args.len() == 3
        {
            return Err(D::new(
                Code::UnadmittedFunction,
                c.location,
                meaning.sql_name().unwrap_or("function"),
                "an overlay with a grid size (fixed-precision overlay) is not admitted",
            ));
        }
        if (meaning.operation().is_some_and(|op| {
            !(op.accepts_arity(c.args.len())
                || meaning == SqlMeaning::Transform && c.args.len() == 3
                || union_aggregate)
                || c.agg_star
        }))
            || (meaning == SqlMeaning::Count
                && ((!c.agg_star && c.args.len() != 1) || (c.agg_star && !c.args.is_empty())))
            || (meaning == SqlMeaning::Average && (c.agg_star || c.args.len() != 1))
            // PostgreSQL has only one-argument SUM/MIN/MAX: `sum(*)` and
            // `sum()` are "function sum() does not exist", and extra
            // arguments name no aggregate either.
            || (matches!(
                meaning,
                SqlMeaning::Sum
                    | SqlMeaning::Min
                    | SqlMeaning::Max
                    | SqlMeaning::BoolAnd
                    | SqlMeaning::BoolOr
            ) && (c.agg_star || c.args.len() != 1))
            || (meaning == SqlMeaning::ArrayAgg && (c.agg_star || c.args.len() != 1))
            || (meaning == SqlMeaning::Collect && (c.agg_star || c.args.len() != 1))
            || (meaning == SqlMeaning::DateTrunc && (c.agg_star || c.args.len() != 2))
            || (meaning == SqlMeaning::GeomFromWkb
                && (c.agg_star || !(1..=2).contains(&c.args.len())))
            || (meaning == SqlMeaning::GeomFromText
                && (c.agg_star || !(1..=2).contains(&c.args.len())))
            || (meaning == SqlMeaning::MakeEnvelope
                && (c.agg_star || !(4..=5).contains(&c.args.len())))
            || (meaning == SqlMeaning::MakePoint
                && (c.agg_star || !(2..=3).contains(&c.args.len())))
            || (meaning == SqlMeaning::SetSrid && (c.agg_star || c.args.len() != 2))
            || (meaning == SqlMeaning::Knn && (c.agg_star || c.args.len() != 4))
        {
            return Err(D::new(
                Code::UnadmittedFunction,
                c.location,
                "function",
                "argument signature",
            ));
        }
        Ok(meaning)
    }
    pub(super) fn cast_type(&self, c: &pg::TypeCast) -> Result<DataType> {
        self.cast_target(c).map(|(data, _, _, _)| data)
    }
    /// The cast target type, with its type modifier (if written).
    pub(in crate::frontend) fn cast_target(
        &self,
        c: &pg::TypeCast,
    ) -> Result<(DataType, Option<temporal::Modifier>, SqlBase, Vec<i32>)> {
        let t = c
            .type_name
            .as_ref()
            .ok_or_else(|| D::new(Code::Syntax, c.location, "cast", "missing type"))?;
        if t.setof || t.pct_type || !t.array_bounds.is_empty() {
            return Err(D::new(
                Code::Unsupported,
                c.location,
                "cast",
                "arrays, SETOF and %TYPE casts are not admitted",
            ));
        }
        let name = names(&t.names)?;
        let index = self.catalog.type_symbol(&name, c.location)?;
        let meaning = self.catalog.types[index].meaning;
        let base = self.base_symbol(index);
        if let Some((data, modifier, values)) = self.cast_modifier(c, meaning)? {
            return Ok((data, Some(modifier), base, values));
        }
        let data = match meaning {
            SqlTypeMeaning::Int32 => DataType::Int32,
            SqlTypeMeaning::Int64 => DataType::Int64,
            SqlTypeMeaning::Float64 => DataType::Float64,
            SqlTypeMeaning::Boolean => DataType::Boolean,
            SqlTypeMeaning::Text => ValueType::text(false).data,
            SqlTypeMeaning::Geometry => generic_geometry().data,
            SqlTypeMeaning::Geography => generic_geography().data,
            SqlTypeMeaning::Numeric => DataType::Numeric,
            SqlTypeMeaning::Timestamp => DataType::Timestamp {
                unit: TimeUnit::Microsecond,
            },
            SqlTypeMeaning::Interval => DataType::Duration {
                unit: TimeUnit::Microsecond,
            },
            SqlTypeMeaning::Date => DataType::Date,
            SqlTypeMeaning::Binary | SqlTypeMeaning::Unsupported => {
                return Err(D::new(
                    Code::Unsupported,
                    c.location,
                    "cast",
                    "type contract",
                ))
            }
        };
        Ok((data, None, base, vec![]))
    }
}

/// A cast that leaves every value unchanged: numeric over a declared
/// Decimal, and timestamp or interval over any unit.
pub(super) fn cast_identity(source: &DataType, target: &DataType) -> bool {
    matches!(
        (source, target),
        (DataType::Decimal { .. }, DataType::Numeric)
            | (DataType::Timestamp { .. }, DataType::Timestamp { .. })
            | (DataType::Duration { .. }, DataType::Duration { .. })
    )
}

/// PostgreSQL SUM result types (plan decision D7): int4 -> int8,
/// int8 -> numeric and Decimal(p <= 18) -> numeric as exact Decimal128,
/// Decimal(p > 18) -> numeric with a per-row display scale, a per-row
/// display scale numeric -> numeric, float8 -> float8, interval -> interval. A Duration of any unit sums exactly in that
/// unit (catalog `aggregate.sum`); it is not rescaled to microseconds.
pub(in crate::frontend) fn sum_type(data: &DataType) -> Option<ValueType> {
    Some(match data {
        DataType::Int32 => ValueType::int64(true),
        DataType::Int64 => ValueType::decimal(38, 0, true),
        DataType::Decimal { precision, scale } => ValueType {
            data: cugeo_geometry_plan::arithmetic::decimal_sum_type(*precision, *scale),
            nullable: true,
        },
        DataType::Numeric => ValueType::numeric(true),
        DataType::Float64 => ValueType::float64(true),
        DataType::Duration { unit } => ValueType::duration(*unit, true),
        _ => return None,
    })
}

/// MIN/MAX keep their input type over the admitted total orders.
pub(super) fn extremum_type(data: &DataType) -> Option<ValueType> {
    matches!(
        data,
        DataType::Int32
            | DataType::Int64
            | DataType::Float64
            | DataType::Decimal { .. }
            | DataType::Numeric
            | DataType::Date
            | DataType::Timestamp { .. }
            | DataType::Duration { .. }
            | DataType::Text { .. }
            | DataType::Binary
    )
    .then(|| ValueType {
        data: data.clone(),
        nullable: true,
    })
}

/// MIN/MAX (and bool_and/bool_or over Boolean) as window aggregates.
pub(in crate::frontend) fn window_extremum_type(
    meaning: SqlMeaning,
    data: &DataType,
) -> Option<ValueType> {
    if matches!(meaning, SqlMeaning::BoolAnd | SqlMeaning::BoolOr) {
        return (*data == DataType::Boolean).then(|| ValueType::boolean(true));
    }
    extremum_type(data)
}
