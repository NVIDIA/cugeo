// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL type resolution and scalar/aggregate expression normalization.
//!
//! Owns: normalization of scalar and aggregate expressions (`Builder::expr`) and the
//! CASE zero-guard recognizer. Does not own: type inference (`typing`), operand
//! coercion (`operands`) or literal/constant handling (`constants`).
use super::conditional::peek_common;
use super::*;
use cugeo_geometry_plan::catalog::Operation;

mod constants;
mod functions;
mod implicit_casts;
mod operands;
mod reference_analysis;
mod spatial;
mod temporal;
mod typing;
mod unadmitted;
use constants::*;
pub(super) use constants::{float8_input, Float8InputError};
pub(super) use temporal::{
    coercion_diagnostic, postgres_type, unadmitted_operand, unknown_temporal_operand,
};
use typing::*;
pub(super) use typing::{sum_type, window_extremum_type};

#[derive(Default)]
pub(super) struct DeferredUngrouped {
    first: Option<(UngroupedPhase, D)>,
    phase: UngroupedPhase,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum UngroupedPhase {
    Target,
    Order,
    #[default]
    Having,
}

impl Builder<'_> {
    pub(super) fn aggregate_not_allowed(
        &mut self,
        call: &pg::FuncCall,
        scope: &Scope,
        depth: usize,
        name: &str,
    ) -> Result<Scalar> {
        for argument in &call.args {
            self.expr(argument, scope, None, false, depth + 1)?;
        }
        Err(D::new(
            Code::InvalidAggregate,
            call.location,
            name,
            "aggregate not legal in this context (or nested aggregate)",
        ))
    }

    pub(super) fn defer_ungrouped<T>(
        &mut self,
        bind: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let (result, first) = self.with_ungrouped_deferred(bind);
        match (result, first) {
            (Err(error), Some(first)) if error.code == Code::Unsupported => Err(first),
            (Err(error), _) => Err(error),
            (Ok(_), Some(first)) => Err(first),
            (Ok(value), None) => Ok(value),
        }
    }

    pub(super) fn with_ungrouped_deferred<T>(
        &mut self,
        bind: impl FnOnce(&mut Self) -> Result<T>,
    ) -> (Result<T>, Option<D>) {
        let previous = self
            .deferred_ungrouped
            .replace(DeferredUngrouped::default());
        let result = bind(self);
        let first = self
            .deferred_ungrouped
            .take()
            .and_then(|state| state.first.map(|(_, diagnostic)| diagnostic));
        self.deferred_ungrouped = previous;
        (result, first)
    }

    pub(super) fn ungrouped_phase(&mut self, phase: UngroupedPhase) {
        if let Some(deferred) = &mut self.deferred_ungrouped {
            deferred.phase = phase;
        }
    }

    pub(super) fn ungrouped(&mut self, diagnostic: D) {
        if let Some(deferred) = &mut self.deferred_ungrouped {
            let phase = deferred.phase;
            if deferred
                .first
                .as_ref()
                .is_none_or(|(first, _)| phase < *first)
            {
                deferred.first = Some((phase, diagnostic));
            }
        }
    }

    /// The output field of aggregate `aggregate` under `c`'s DISTINCT and
    /// FILTER modifiers, registering it unless an identical one exists.
    /// `key` identifies the unmodified aggregate.
    pub(super) fn aggregate_field(
        &mut self,
        c: &pg::FuncCall,
        key: String,
        aggregate: AggregateKind,
        scope: &Scope,
        depth: usize,
    ) -> Result<FieldId> {
        let filter = match &c.agg_filter {
            Some(condition) => {
                let filter_location = location(condition);
                self.infer(condition, scope, Some(DataType::Boolean), 0)?;
                let condition =
                    self.expr(condition, scope, Some(DataType::Boolean), false, depth + 1)?;
                if condition.ty.data != DataType::Boolean {
                    return Err(D::new(
                        Code::TypeMismatch,
                        filter_location,
                        "FILTER",
                        "argument of FILTER must be type boolean",
                    ));
                }
                Some(condition)
            }
            None => None,
        };
        let key = format!(
            "{}{key}{}",
            if c.agg_distinct { "distinct " } else { "" },
            filter
                .as_ref()
                .map(|f| format!(" filter({})", f.key))
                .unwrap_or_default()
        );
        if let Some(field) = self.aggregate_keys.get(&key) {
            return Ok(*field);
        }
        let output = self.field();
        self.aggregates.push(AggregateExpr {
            output,
            name: format!("aggregate_{}", output.0),
            aggregate,
            distinct: c.agg_distinct,
            filter: filter.map(|f| f.id),
            order: vec![],
        });
        self.aggregate_keys.insert(key, output);
        Ok(output)
    }

    pub(super) fn expr(
        &mut self,
        n: &pg::Node,
        scope: &Scope,
        expected: Option<DataType>,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        self.lower(n, scope, expected, post, depth)
            .map_err(|error| self.reference_precedence(n, scope, error))
    }

    fn lower(
        &mut self,
        n: &pg::Node,
        scope: &Scope,
        expected: Option<DataType>,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        self.visit(depth, n)?;
        if post && !has_aggregate(n) && !super::windows::has_window(n) {
            let e = self.expr(n, scope, expected.clone(), false, depth + 1)?;
            if let Some((field, ty)) = self.groups.get(&e.key).cloned() {
                let mut grouped = self.field_ref(field, ty, location(n))?;
                grouped.presentation = e.presentation;
                return Ok(grouped);
            }
            // A scalar subquery read after aggregation is the copy joined to
            // the aggregate's output, not the input-side one `e` reads.
            if !has_column(n) && !has_scalar_subquery(n) {
                return Ok(e);
            }
        }
        let loc = location(n);
        match node(n)? {
            N::ColumnRef(c) => {
                if post {
                    if self.deferred_ungrouped.is_some() {
                        let parts = names(&c.fields)?;
                        let col = scope.column(&parts, loc)?.clone();
                        self.ungrouped(D::name(
                            Code::InvalidAggregate,
                            loc,
                            &parts,
                            "column must be grouped or aggregated",
                        ));
                        return self.field_ref(col.id, col.ty, loc);
                    }
                    return Err(D::name(
                        Code::InvalidAggregate,
                        loc,
                        &names(&c.fields)?,
                        "column must be grouped or aggregated",
                    ));
                }
                let col = scope.column(&names(&c.fields)?, loc)?.clone();
                self.field_ref(col.id, col.ty, loc)
            }
            N::SubLink(_) => {
                let key = scalar_subquery_key(n);
                let subqueries = if post {
                    &scope.aggregated_scalar_subqueries
                } else {
                    &scope.scalar_subqueries
                };
                let column = subqueries.get(&key).ok_or_else(|| {
                    D::new(
                        Code::InvalidName,
                        loc,
                        "scalar subquery",
                        "scalar subquery was not bound in this SELECT scope",
                    )
                })?;
                self.field_ref(column.id, column.ty.clone(), loc)
            }
            N::AConst(c) => {
                let unknown_context = expected.is_none();
                if c.isnull {
                    let data = expected.unwrap_or_else(|| ValueType::text(true).data);
                    let mut value = self.null_of(data, loc)?;
                    if unknown_context {
                        value.presentation.base = SqlBase::Unknown;
                    }
                    return Ok(value);
                }
                let (literal, ty) = match &c.val {
                    Some(pg::a_const::Val::Ival(v)) => {
                        return self.numeric_constant(&v.ival.to_string(), expected, loc)
                    }
                    Some(pg::a_const::Val::Fval(v)) => {
                        return self.numeric_constant(&v.fval, expected, loc)
                    }
                    Some(pg::a_const::Val::Boolval(v)) => {
                        (Literal::Boolean(v.boolval), ValueType::boolean(false))
                    }
                    Some(pg::a_const::Val::Sval(v)) => match expected {
                        Some(DataType::Int32) => {
                            let i = integer_literal(&v.sval, 32, loc)?;
                            (Literal::Int32(i as i32), ValueType::int32(false))
                        }
                        Some(DataType::Int64) => {
                            let i = integer_literal(&v.sval, 64, loc)?;
                            (Literal::Int64(i), ValueType::int64(false))
                        }
                        Some(DataType::Float64) => return self.float_literal(&v.sval, loc, true),
                        Some(DataType::Decimal { .. } | DataType::Numeric) => {
                            return self.decimal_literal(&v.sval, loc)
                        }
                        Some(DataType::Timestamp { .. }) => {
                            let value = literals::timestamp_constant(&v.sval).map_err(
                                |(error, detail)| {
                                    D::new(datetime_code(error), loc, "timestamp literal", detail)
                                },
                            )?;
                            (
                                Literal::Timestamp(value),
                                ValueType::timestamp(TimeUnit::Microsecond, false),
                            )
                        }
                        Some(DataType::Date) => {
                            let value =
                                literals::date_constant(&v.sval).map_err(|(error, detail)| {
                                    D::new(datetime_code(error), loc, "date literal", detail)
                                })?;
                            (Literal::Date(value), ValueType::date(false))
                        }
                        Some(DataType::Duration { .. }) => {
                            let value = literals::interval_constant(&v.sval)
                                .and_then(literals::duration_micros)
                                .map_err(|detail| {
                                    D::new(Code::Unsupported, loc, "interval literal", detail)
                                })?;
                            (
                                Literal::Duration(value),
                                ValueType::duration(TimeUnit::Microsecond, false),
                            )
                        }
                        Some(DataType::Boolean) => {
                            let v = parse_bool(&v.sval)
                                .ok_or_else(|| invalid_text(loc, "literal", "boolean", &v.sval))?;
                            (Literal::Boolean(v), ValueType::boolean(false))
                        }
                        Some(DataType::Geometry(_)) => {
                            return Err(D::new(
                                Code::Unsupported,
                                loc,
                                "geometry literal",
                                "bind geometry data separately; no WKT decoding in compilation",
                            ))
                        }
                        Some(DataType::Binary) => {
                            return Err(D::new(
                                Code::UnadmittedType,
                                loc,
                                "bytea literal",
                                "a bytea constant has no admitted value contract",
                            ))
                        }
                        _ => (Literal::Text(v.sval.clone()), ValueType::text(false)),
                    },
                    _ => return Err(unsupported(n, "literal form")),
                };
                let mut value = self.literal(literal, ty, loc)?;
                if unknown_context && matches!(c.val, Some(pg::a_const::Val::Sval(_))) {
                    value.presentation.base = SqlBase::Unknown;
                }
                Ok(value)
            }
            N::ParamRef(p) => {
                let name = p.number.to_string();
                let ty = self.schema.parameters.get(&name).cloned().ok_or_else(|| {
                    D::new(
                        Code::MissingDeclaration,
                        loc,
                        &name,
                        "parameter type required",
                    )
                })?;
                let mut value = self.expr_new(
                    ExprKind::Parameter { name: name.clone() },
                    ty,
                    format!("parameter:{name}"),
                    loc,
                )?;
                value.presentation = self.parameter_presentation[&name].clone();
                Ok(value)
            }
            N::FuncCall(c) => {
                let meaning = self.call_meaning(c, scope)?;
                // The rewritten call has no bytea argument left to cast and
                // nests no deeper than `c`.
                if let Some(rewritten) = self.implicit_geometry_casts(c, scope)? {
                    let call = pg::Node {
                        node: Some(N::FuncCall(Box::new(rewritten.clone()))),
                    };
                    return self
                        .lower(&call, scope, expected, post, depth)
                        .map_err(|error| self.rewritten_refusal(c, &rewritten, scope, error));
                }
                if c.over.is_some() {
                    return self.window_call(c, meaning, scope, post, depth);
                }
                if meaning == SqlMeaning::Count {
                    if !post {
                        return self.aggregate_not_allowed(c, scope, depth, "count");
                    }
                    let arg = if c.agg_star {
                        None
                    } else {
                        Some(self.expr(&c.args[0], scope, None, false, depth + 1)?)
                    };
                    let key = arg
                        .as_ref()
                        .map(|a| format!("count({})", a.key))
                        .unwrap_or_else(|| "count(*)".into());
                    let field = self.aggregate_field(
                        c,
                        key,
                        arg.map(|a| AggregateKind::CountValid { expression: a.id })
                            .unwrap_or(AggregateKind::CountRows),
                        scope,
                        depth,
                    )?;
                    self.field_ref(field, ValueType::int64(false), loc)
                } else if meaning == SqlMeaning::Average {
                    if !post {
                        return self.aggregate_not_allowed(c, scope, depth, "avg");
                    }
                    let argument = self.expr(&c.args[0], scope, None, false, depth + 1)?;
                    let result_type = match argument.ty.data {
                        DataType::Float64 => ValueType::float64(true),
                        // PostgreSQL avg(int4/int8/numeric) is numeric division.
                        DataType::Int32
                        | DataType::Int64
                        | DataType::Decimal { .. }
                        | DataType::Numeric => ValueType::numeric(true),
                        DataType::Duration {
                            unit: TimeUnit::Microsecond,
                        } => ValueType::duration(TimeUnit::Microsecond, true),
                        _ => {
                            return Err(D::new(
                                Code::TypeMismatch,
                                loc,
                                "avg",
                                "int4, int8, Float64, numeric, or microsecond Duration argument required",
                            ))
                        }
                    };
                    let key = format!("avg({})", argument.key);
                    let field = self.aggregate_field(
                        c,
                        key,
                        AggregateKind::Average {
                            expression: argument.id,
                        },
                        scope,
                        depth,
                    )?;
                    self.field_ref(field, result_type, loc)
                } else if matches!(meaning, SqlMeaning::BoolAnd | SqlMeaning::BoolOr) {
                    self.boolean_aggregate(meaning, c, scope, post, depth, loc)
                } else if matches!(meaning, SqlMeaning::Sum | SqlMeaning::Min | SqlMeaning::Max) {
                    let name = match meaning {
                        SqlMeaning::Sum => "sum",
                        SqlMeaning::Min => "min",
                        _ => "max",
                    };
                    if !post {
                        return self.aggregate_not_allowed(c, scope, depth, name);
                    }
                    let argument = self.expr(&c.args[0], scope, None, false, depth + 1)?;
                    let result_type = if meaning == SqlMeaning::Sum {
                        sum_type(&argument.ty.data)
                    } else {
                        extremum_type(&argument.ty.data)
                    }
                    .ok_or_else(|| {
                        D::new(
                            Code::TypeMismatch,
                            loc,
                            name,
                            if meaning == SqlMeaning::Sum {
                                "int4, int8, numeric, float8 or Duration argument required"
                            } else {
                                "int4, int8, float8, numeric, date, Timestamp, Duration, text or bytea argument required"
                            },
                        )
                    })?;
                    let key = format!("{name}({})", argument.key);
                    let expression = argument.id;
                    let field = self.aggregate_field(
                        c,
                        key,
                        match meaning {
                            SqlMeaning::Sum => AggregateKind::Sum { expression },
                            SqlMeaning::Min => AggregateKind::Min { expression },
                            _ => AggregateKind::Max { expression },
                        },
                        scope,
                        depth,
                    )?;
                    self.field_ref(field, result_type, loc)
                } else if meaning == SqlMeaning::Collect {
                    if !post {
                        return Err(D::new(
                            Code::InvalidAggregate,
                            loc,
                            "st_collect",
                            "geometry aggregate not legal in this context (or nested aggregate)",
                        ));
                    }
                    let source = collect_geometry_argument(self, c)?;
                    let argument = self.expr(
                        source,
                        scope,
                        Some(generic_geometry().data),
                        false,
                        depth + 1,
                    )?;
                    let DataType::Geometry(mut geometry) = argument.ty.data.clone() else {
                        return Err(D::new(
                            Code::TypeMismatch,
                            loc,
                            "st_collect",
                            "Geometry argument required",
                        ));
                    };
                    if !geometry.axes.contains(&Axes::XY) {
                        return Err(D::new(
                            Code::Unsupported,
                            loc,
                            "st_collect",
                            "planar XY Geometry argument required",
                        ));
                    }
                    geometry.families = Family::all();
                    geometry.axes = [Axes::XY].into();
                    geometry.may_be_empty = true;
                    let result_type = ValueType {
                        data: DataType::Geometry(geometry),
                        nullable: true,
                    };
                    let key = format!("st_collect({})", argument.key);
                    let field = self.aggregate_field(
                        c,
                        key,
                        AggregateKind::CollectGeometry {
                            expression: argument.id,
                        },
                        scope,
                        depth,
                    )?;
                    self.field_ref(field, result_type, loc)
                } else if meaning == SqlMeaning::Union && c.args.len() == 1 {
                    if !post {
                        return Err(D::new(
                            Code::InvalidAggregate,
                            loc,
                            "st_union",
                            "geometry aggregate not legal in this context (or nested aggregate)",
                        ));
                    }
                    let argument = self.expr(
                        &c.args[0],
                        scope,
                        Some(generic_geometry().data),
                        false,
                        depth + 1,
                    )?;
                    let DataType::Geometry(geometry) = argument.ty.data.clone() else {
                        return Err(D::new(
                            Code::TypeMismatch,
                            loc,
                            "st_union",
                            "Geometry argument required",
                        ));
                    };
                    let result_type = ValueType {
                        data: DataType::Geometry(
                            cugeo_geometry_plan::functions::union_result_type(geometry),
                        ),
                        nullable: true,
                    };
                    let key = format!("st_union({})", argument.key);
                    let field = self.aggregate_field(
                        c,
                        key,
                        AggregateKind::UnionGeometry {
                            expression: argument.id,
                        },
                        scope,
                        depth,
                    )?;
                    self.field_ref(field, result_type, loc)
                } else if meaning == SqlMeaning::ArrayAgg {
                    Err(D::new(
                        Code::Unsupported,
                        loc,
                        "array_agg",
                        "ARRAY_AGG is admitted only inside ST_Collect over one Geometry expression",
                    ))
                } else if meaning == SqlMeaning::DateTrunc {
                    let unit = self.date_trunc_unit_literal(c)?;
                    let unit = self.literal(Literal::Text(unit), ValueType::text(false), loc)?;
                    let timestamp = self.expr(&c.args[1], scope, None, post, depth + 1)?;
                    if !matches!(
                        timestamp.ty.data,
                        DataType::Timestamp {
                            unit: TimeUnit::Millisecond | TimeUnit::Microsecond
                        }
                    ) {
                        return Err(D::new(
                            Code::TypeMismatch,
                            loc,
                            "date_trunc",
                            "millisecond or microsecond Timestamp operand required",
                        ));
                    }
                    let nullable = timestamp.ty.nullable;
                    self.call(
                        cugeo_geometry_plan::catalog::Operation::DateTrunc.id(),
                        vec![unit, timestamp],
                        ValueType::timestamp(TimeUnit::Microsecond, nullable),
                        loc,
                    )
                } else if functions::is_function(meaning) {
                    self.function_call(meaning, c, scope, post, depth)
                } else if is_geometry_constructor(meaning) {
                    self.geometry_constructor(c, scope, post, depth)
                } else if meaning == SqlMeaning::GeomFromWkb {
                    let argument =
                        self.expr(&c.args[0], scope, Some(DataType::Binary), post, depth + 1)?;
                    let mut arguments = vec![argument];
                    let label = if let Some(label) = c.args.get(1) {
                        let parsed = literal_srid(label);
                        let value =
                            self.expr(label, scope, Some(DataType::Int32), post, depth + 1)?;
                        if value.ty.data != DataType::Int32 {
                            return Err(D::new(
                                Code::TypeMismatch,
                                loc,
                                "ST_GeomFromWKB",
                                "an int4 SRID is required",
                            ));
                        }
                        let Some(Some(label)) = parsed else {
                            return Err(D::new(
                                Code::Unsupported,
                                loc,
                                "ST_GeomFromWKB",
                                "the SRID must be a non-null bare int4 literal",
                            ));
                        };
                        arguments.push(value);
                        Some(Literal::Int32(label))
                    } else {
                        None
                    };
                    // The bytea overload resolves through the
                    // implicit geometry-to-EWKB cast and labels with
                    // ST_SetSRID; the EWKB round trip is an identity.
                    if label.is_some() && matches!(arguments[0].ty.data, DataType::Geometry(_)) {
                        let [geometry, srid] = <[Scalar; 2]>::try_from(arguments)
                            .unwrap_or_else(|_| unreachable!("operand and label"));
                        return self.literal_srid_call(
                            Operation::SetSrid,
                            geometry,
                            srid,
                            "ST_GeomFromWKB",
                            loc,
                        );
                    }
                    self.geometry_from_wkb(arguments, label, "ST_GeomFromWKB", loc)
                } else if let Some(operation) = meaning.operation() {
                    let operands: Vec<&pg::Node> = c.args.iter().collect();
                    self.spatial_operation(operation, &operands, scope, post, depth, loc)
                } else {
                    Err(unsupported(n, "function meaning"))
                }
            }
            N::CaseExpr(case) => self.searched_case(case, scope, post, depth + 1),
            N::BooleanTest(test) => self.boolean_test(test, scope, post, depth + 1),
            N::CoalesceExpr(call) => self.coalesce(call, scope, post, depth + 1),
            N::MinMaxExpr(call) => self.min_max(call, scope, post, depth + 1),
            N::BoolExpr(b) => {
                let op = match pg::BoolExprType::try_from(b.boolop).ok() {
                    Some(pg::BoolExprType::AndExpr) => "core:and",
                    Some(pg::BoolExprType::OrExpr) => "core:or",
                    Some(pg::BoolExprType::NotExpr) => "core:not",
                    _ => return Err(unsupported(n, "Boolean node")),
                };
                let mut args = vec![];
                for a in &b.args {
                    args.push(self.expr(a, scope, Some(DataType::Boolean), post, depth + 1)?);
                }
                if op == "core:not" {
                    return self.bool_call(op, args, loc);
                }
                let mut iter = args.into_iter();
                let mut result = iter
                    .next()
                    .ok_or_else(|| unsupported(n, "empty Boolean expression"))?;
                for arg in iter {
                    result = self.bool_call(op, vec![result, arg], loc)?;
                }
                Ok(result)
            }
            N::NullTest(t) => {
                if t.argisrow {
                    return Err(unsupported(n, "row NULL tests"));
                }
                let arg = self.expr(required(&t.arg)?, scope, None, post, depth + 1)?;
                let e = self.bool_call("core:is_null", vec![arg], loc)?;
                match pg::NullTestType::try_from(t.nulltesttype).ok() {
                    Some(pg::NullTestType::IsNull) => Ok(e),
                    Some(pg::NullTestType::IsNotNull) => self.bool_call("core:not", vec![e], loc),
                    _ => Err(unsupported(n, "NULL test")),
                }
            }
            N::AExpr(a) => {
                let op = names(&a.name)?;
                let kind = pg::AExprKind::try_from(a.kind).ok();
                if kind == Some(pg::AExprKind::AexprNullif) {
                    if op != ["="] || self.catalog.symbol(&op, true, loc)? != SqlMeaning::Equality {
                        return Err(unsupported(n, "NULLIF equality meaning"));
                    }
                    let left_node = required(&a.lexpr)?;
                    let right_node = required(&a.rexpr)?;
                    if self.peek(left_node, scope) != Some(DataType::Float64)
                        && self.peek(right_node, scope) != Some(DataType::Float64)
                        && expected == Some(DataType::Float64)
                    {
                        if let Some(result) = self.decimal_null_if_as_float8(
                            left_node, right_node, scope, post, depth, loc,
                        )? {
                            return Ok(result);
                        }
                    }
                    return self.null_if_case(left_node, right_node, scope, post, depth, loc);
                }
                if kind == Some(pg::AExprKind::AexprIn) {
                    return self.in_list(a, &op, scope, post, depth, loc);
                }
                if matches!(
                    kind,
                    Some(pg::AExprKind::AexprDistinct | pg::AExprKind::AexprNotDistinct)
                ) {
                    if self.catalog.symbol(&op, true, loc)? != SqlMeaning::Equality {
                        return Err(unsupported(n, "IS DISTINCT FROM equality meaning"));
                    }
                    let same = self.not_distinct(a, scope, post, depth, loc)?;
                    return if kind == Some(pg::AExprKind::AexprDistinct) {
                        self.bool_call("core:not", vec![same], loc)
                    } else {
                        Ok(same)
                    };
                }
                if matches!(
                    kind,
                    Some(
                        pg::AExprKind::AexprBetween
                            | pg::AExprKind::AexprNotBetween
                            | pg::AExprKind::AexprBetweenSym
                            | pg::AExprKind::AexprNotBetweenSym
                    )
                ) {
                    return self.between(a, kind.expect("matched"), scope, post, depth, loc);
                }
                if matches!(
                    kind,
                    Some(pg::AExprKind::AexprOpAny | pg::AExprKind::AexprOpAll)
                ) {
                    // PostgreSQL analyzes both operands before it resolves
                    // the operator, so their own errors come first.
                    self.expr(required(&a.lexpr)?, scope, None, post, depth + 1)?;
                    if let N::AArrayExpr(array) = node(required(&a.rexpr)?)? {
                        let elements: Vec<_> = array.elements.iter().collect();
                        self.common_arguments(
                            &elements,
                            "ARRAY",
                            array.location,
                            scope,
                            post,
                            depth,
                        )?;
                    }
                }
                if kind != Some(pg::AExprKind::AexprOp) {
                    return Err(unsupported(n, "operator form"));
                }
                // PostgreSQL represents unary negative constants separately in
                // some syntactic contexts. Only the constant case is admitted.
                if a.lexpr.is_none() && op == ["-"] {
                    let r = required(&a.rexpr)?;
                    if let N::TypeCast(c) = node(r)? {
                        if self.cast_type(c)? == DataType::Float64
                            && matches!(node(required(&c.arg)?)?, N::AConst(_))
                        {
                            let value = self.expr(r, scope, None, post, depth + 1)?;
                            let value = self.constant_float(value.id).ok_or_else(|| {
                                unsupported(n, "unary minus requires a non-NULL numeric constant")
                            })?;
                            return self.literal(
                                Literal::Float64((-value).to_bits()),
                                ValueType::float64(false),
                                loc,
                            );
                        }
                    }
                    if let N::AConst(c) = node(r)? {
                        let text = match &c.val {
                            Some(pg::a_const::Val::Ival(v)) => v.ival.to_string(),
                            Some(pg::a_const::Val::Fval(v)) => v.fval.clone(),
                            // An untyped string or NULL: every prefix minus
                            // is a candidate.
                            Some(pg::a_const::Val::Sval(_)) | None => {
                                return Err(D::new(
                                    Code::TypeMismatch,
                                    loc,
                                    "unary minus",
                                    "operator is not unique: - unknown",
                                ))
                            }
                            _ => return Err(unsupported(n, "unary minus")),
                        };
                        return self.numeric_constant(&format!("-{text}"), expected, loc);
                    }
                    // PostgreSQL analyzes the operand before it resolves
                    // the operator, so the operand's own errors come first.
                    self.expr(r, scope, None, post, depth + 1)?;
                    return Err(
                        temporal::prefix_minus_refusal(self.peek(r, scope).as_ref(), loc)
                            .unwrap_or_else(|| unsupported(n, "arithmetic")),
                    );
                }
                if let Some(expression) = self.implicit_operator_casts(a, scope)? {
                    let expression = pg::Node {
                        node: Some(N::AExpr(Box::new(expression))),
                    };
                    return self
                        .lower(&expression, scope, expected, post, depth)
                        .map_err(|error| self.rewritten_operator_refusal(a, scope, error));
                }
                if arithmetic_operator(a).is_some() {
                    return self.arithmetic(n, a, scope, post, depth, loc);
                }
                if self.distance_operator(a) {
                    let operands = [required(&a.lexpr)?, required(&a.rexpr)?];
                    if self.geography_metric(Operation::Distance, &operands, scope) {
                        return Err(D::new(
                            Code::UnadmittedFunction,
                            loc,
                            "<->",
                            "geography distance ordering is not admitted",
                        ));
                    }
                    return self.spatial_operation(
                        Operation::Distance,
                        &operands,
                        scope,
                        post,
                        depth,
                        loc,
                    );
                }
                if op == ["<"] || op == [">"] || op == ["<="] || op == [">="] {
                    if self.catalog.symbol(&op, true, loc)? != SqlMeaning::LessThan {
                        return Err(unsupported(n, "operator meaning"));
                    }
                    return self.ordered_comparison(
                        &op[0],
                        required(&a.lexpr)?,
                        required(&a.rexpr)?,
                        scope,
                        post,
                        depth,
                        loc,
                    );
                }
                let meaning = self
                    .catalog
                    .symbol(&op, true, loc)
                    .map_err(|provisional| self.unadmitted_operator(a, scope, provisional))?;
                if meaning == SqlMeaning::TextConcat {
                    return self
                        .text_concat(a, scope, post, depth, loc)
                        .map_err(|error| self.rewritten_operator_refusal(a, scope, error));
                }
                if meaning != SqlMeaning::Equality {
                    return Err(unsupported(n, "operator meaning"));
                }
                let e = self.equality(
                    required(&a.lexpr)?,
                    required(&a.rexpr)?,
                    scope,
                    post,
                    depth,
                    loc,
                )?;
                if op.last().is_some_and(|n| n == "<>") {
                    self.bool_call("core:not", vec![e], loc)
                } else {
                    Ok(e)
                }
            }
            N::TypeCast(c) => {
                let (target, modifier, base, _) = self.cast_target(c)?;
                let source = required(&c.arg)?;
                let mut e = self.expr(source, scope, Some(target.clone()), post, depth + 1)?;
                let presentation = SqlPresentation {
                    base,
                    modifier: modifier.map(temporal::Modifier::typmod),
                };
                if e.presentation.same_type(&presentation) {
                    e.presentation = presentation;
                    return Ok(e);
                }
                if let Some(modifier) = modifier {
                    let mut e = self.modified_cast(e, &target, modifier, loc)?;
                    e.presentation = SqlPresentation {
                        base,
                        modifier: Some(modifier.typmod()),
                    };
                    return Ok(e);
                }
                if e.ty.data == DataType::Date && matches!(target, DataType::Timestamp { .. }) {
                    let mut value = self.date_to_timestamp(e, loc)?;
                    value.presentation = SqlPresentation::new(base);
                    return Ok(value);
                }
                if same_domain(&e.ty.data, &target) || cast_identity(&e.ty.data, &target) {
                    e.presentation = SqlPresentation::new(base);
                    return Ok(e);
                }
                if target == DataType::Float64 {
                    return self.coerce_float64(e, loc);
                }
                if e.ty.data == DataType::Int32 && target == DataType::Int64 {
                    let ty = ValueType::int64(e.ty.nullable);
                    return self.call("core:to_int64", vec![e], ty, loc);
                }
                if integers(&e.ty.data) && matches!(target, DataType::Text { .. }) {
                    let ty = ValueType::text(e.ty.nullable);
                    let mut value = self.call(Operation::ToText.id(), vec![e], ty, loc)?;
                    value.presentation = SqlPresentation::new(base);
                    return Ok(value);
                }
                if e.ty.data == DataType::Binary && matches!(target, DataType::Geometry(_)) {
                    let mut value = self.geometry_from_wkb(vec![e], None, "geometry", loc)?;
                    value.presentation = SqlPresentation::new(base);
                    return Ok(value);
                }
                if matches!(
                    (&e.ty.data, &target),
                    (DataType::Geometry(_), DataType::Geography(_))
                ) {
                    let ty = cugeo_geometry_plan::functions::geography_cast_type(&e.ty).map_err(
                        |reason| D::new(Code::Unsupported, loc, "geography cast", reason),
                    )?;
                    let mut value = self.call(Operation::ToGeography.id(), vec![e], ty, loc)?;
                    value.presentation = SqlPresentation::new(base);
                    return Ok(value);
                }
                Err(unsupported(
                    n,
                    "cast is not an admitted identity, integer widening, integer to text or float64 conversion",
                ))
            }
            N::AArrayExpr(array) => {
                let elements: Vec<_> = array.elements.iter().collect();
                self.common_arguments(&elements, "ARRAY", array.location, scope, post, depth)?;
                Err(unsupported(n, "ARRAY constructors are not admitted"))
            }
            _ => Err(unsupported(
                n,
                "expression is outside the admitted vocabulary",
            )),
        }
    }
}

impl Builder<'_> {
    /// `left || right` over text (PostgreSQL textcat): an untyped constant,
    /// NULL or parameter operand is text, as PostgreSQL resolves `unknown`
    /// beside text. Any other operand type is refused at the operator.
    fn text_concat(
        &mut self,
        a: &pg::AExpr,
        scope: &Scope,
        post: bool,
        depth: usize,
        loc: i32,
    ) -> Result<Scalar> {
        let mut operands = Vec::with_capacity(2);
        for operand in [required(&a.lexpr)?, required(&a.rexpr)?] {
            let hint = self
                .peek(operand, scope)
                .or_else(|| Some(ValueType::text(false).data));
            operands.push(self.expr(operand, scope, hint, post, depth + 1)?);
        }
        if !operands
            .iter()
            .all(|operand| matches!(operand.ty.data, DataType::Text { .. }))
        {
            return Err(D::new(
                Code::Unsupported,
                loc,
                Operation::TextConcat.id(),
                "|| is admitted over two text operands",
            ));
        }
        let types: Vec<_> = operands.iter().map(|operand| &operand.ty).collect();
        let (_, ty) =
            cugeo_geometry_plan::functions::typed_signature(Operation::TextConcat, &types)
                .expect("text_concat has a signature")
                .map_err(|reason| {
                    D::new(Code::TypeMismatch, loc, Operation::TextConcat.id(), reason)
                })?;
        self.call(Operation::TextConcat.id(), operands, ty, loc)
    }

    /// The canonical WKB decode of `arguments[0]`, labeled with the literal
    /// `label` SRID (`arguments[1]`) when one is given.
    fn geometry_from_wkb(
        &mut self,
        arguments: Vec<Scalar>,
        label: Option<Literal>,
        function: &str,
        loc: i32,
    ) -> Result<Scalar> {
        let types: Vec<_> = arguments.iter().map(|argument| &argument.ty).collect();
        let (_, ty) = cugeo_geometry_plan::functions::wkb_decode_signature(&types, label.as_ref())
            .map_err(|reason| D::new(Code::TypeMismatch, loc, function, reason))?;
        self.call(Operation::GeomFromWkb.id(), arguments, ty, loc)
    }
}

fn ast_key_string(node: &pg::Node) -> String {
    serde_json::to_string(&ast_key(node)).expect("finite PostgreSQL AST")
}

/// The expression a CASE WHEN proves zero: `x = 0` (either order) in a
/// searched CASE, or the subject `x` of a simple CASE whose WHEN value is
/// zero.
pub(super) fn case_zero_guard(subject: Option<&pg::Node>, condition: &pg::Node) -> Option<String> {
    if let Some(subject) = subject {
        return is_zero_literal(condition).then(|| ast_key_string(subject));
    }
    let N::AExpr(equality) = condition.node.as_ref()? else {
        return None;
    };
    if pg::AExprKind::try_from(equality.kind).ok() != Some(pg::AExprKind::AexprOp)
        || names(&equality.name).ok()?.as_slice() != ["="]
    {
        return None;
    }
    let left = equality.lexpr.as_deref()?;
    let right = equality.rexpr.as_deref()?;
    match (is_zero_literal(left), is_zero_literal(right)) {
        (true, false) => Some(ast_key_string(right)),
        (false, true) => Some(ast_key_string(left)),
        _ => None,
    }
}

fn is_zero_literal(node: &pg::Node) -> bool {
    match node.node.as_ref() {
        Some(N::AConst(constant)) if !constant.isnull => match &constant.val {
            Some(pg::a_const::Val::Ival(value)) => value.ival == 0,
            Some(pg::a_const::Val::Fval(value)) => {
                value.fval.parse::<f64>().is_ok_and(|value| value == 0.0)
            }
            _ => false,
        },
        Some(N::TypeCast(cast)) => cast.arg.as_deref().is_some_and(is_zero_literal),
        Some(N::AExpr(negative))
            if negative.lexpr.is_none()
                && names(&negative.name)
                    .ok()
                    .is_some_and(|operator| operator == ["-"]) =>
        {
            negative.rexpr.as_deref().is_some_and(is_zero_literal)
        }
        _ => false,
    }
}

/// PostgreSQL's refusal (22P02) of `text` as input of the type `name`.
pub(in crate::frontend) fn invalid_text(loc: i32, subject: &str, name: &str, text: &str) -> D {
    D::new(
        Code::InvalidTextRepresentation,
        loc,
        subject,
        format!("invalid input syntax for type {name}: \"{text}\""),
    )
}

/// PostgreSQL's refusal of constant `text` that the input function of
/// `target` reads: invalid syntax (22P02) or a value past the range (22003)
/// of int4, int8, float8, numeric or boolean text. `None` for text the input
/// function accepts and for other types.
pub(in crate::frontend) fn text_input_refusal(
    text: &str,
    target: &DataType,
    loc: i32,
    subject: &str,
) -> Option<D> {
    use literals::InputVerdict::{Accepted, Invalid, OutOfRange};
    let integer = |bits| match literals::integer_input(text, bits) {
        Ok(_) => Accepted,
        Err(literals::IntegerInputError::Syntax) => Invalid,
        Err(literals::IntegerInputError::Range) => OutOfRange,
    };
    let (name, verdict) = match target {
        DataType::Int32 => ("integer", integer(32)),
        DataType::Int64 => ("bigint", integer(64)),
        DataType::Float64 => ("double precision", literals::float8_verdict(text)),
        DataType::Numeric | DataType::Decimal { .. } => {
            ("numeric", literals::numeric_verdict(text))
        }
        DataType::Boolean => (
            "boolean",
            if parse_bool(text).is_some() {
                Accepted
            } else {
                Invalid
            },
        ),
        _ => return None,
    };
    match verdict {
        Accepted => None,
        Invalid => Some(invalid_text(loc, subject, name, text)),
        OutOfRange => Some(out_of_range_text(loc, subject, name, text)),
    }
}

/// PostgreSQL's refusal (22003) of `text`, whose value the input function
/// of the type `name` reads past that type's range.
pub(in crate::frontend) fn out_of_range_text(loc: i32, subject: &str, name: &str, text: &str) -> D {
    D::new(
        Code::NumericValueOutOfRange,
        loc,
        subject,
        format!("value \"{text}\" is out of range for type {name}"),
    )
}

/// `text` as `int4in` (`bits` 32) or `int8in` (64) reads it.
fn integer_literal(text: &str, bits: u32, loc: i32) -> Result<i64> {
    let name = if bits == 32 { "integer" } else { "bigint" };
    literals::integer_input(text, bits).map_err(|error| match error {
        literals::IntegerInputError::Syntax => invalid_text(loc, "literal", name, text),
        literals::IntegerInputError::Range => out_of_range_text(loc, "literal", name, text),
    })
}

/// The refusal code of date/time input: a field, value or time zone
/// displacement out of range, which PostgreSQL rejects too, is its
/// PostgreSQL condition; a timestamp past the 64-bit microsecond count is
/// LimitExceeded; input outside the admitted forms is Unsupported.
fn datetime_code(error: literals::DateTimeError) -> Code {
    match error {
        literals::DateTimeError::Syntax => Code::Unsupported,
        literals::DateTimeError::Range => Code::DatetimeValueOutOfRange,
        literals::DateTimeError::TimeZoneDisplacement => Code::InvalidTimeZoneDisplacementValue,
        literals::DateTimeError::Representation => Code::LimitExceeded,
    }
}
