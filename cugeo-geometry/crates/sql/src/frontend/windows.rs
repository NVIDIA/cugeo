// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Window function calls (`f(...) OVER (...)`) in a SELECT list.
//!
//! Owns: window call validation (PostgreSQL 17 rules), OVER clause and frame
//! translation, grouping calls by window specification, and the Window
//! relations a SELECT evaluates after GROUP BY/HAVING and before its
//! projection. Does not own: aggregate calls without OVER (`scalar`) or the
//! canonical Window meaning (cugeo-geometry-plan).
use super::scalar::{sum_type, window_extremum_type};
use super::*;

mod frames;
mod named;
mod range_offsets;

/// One window specification: its identity key, PARTITION BY, ORDER BY and
/// the functions computed over it.
type Spec = (String, Vec<ExprId>, Vec<SortExpr>, Vec<WindowExpr>);

/// The window specifications of one SELECT, in first-use order.
#[derive(Default)]
pub(super) struct WindowSpecs {
    specs: Vec<Spec>,
    calls: BTreeMap<String, (FieldId, ValueType)>,
    /// The SELECT's WINDOW clause, each definition resolved (`named`).
    named: Vec<(String, pg::WindowDef)>,
    /// Whether window calls are legal in the expression being analyzed.
    pub(super) allowed: bool,
    /// Hidden ORDER keys are analyzed without registering executable windows;
    /// their OVER definitions are checked after every key and DISTINCT.
    pub(super) order_definitions: Option<Vec<pg::WindowDef>>,
}

impl Builder<'_> {
    /// The input-function refusal of the constant text at the bottom of the
    /// chain of casts `cast`, read as the innermost cast's type. PostgreSQL
    /// raises it while it analyzes the casts, before a frame offset's own
    /// type checks and coercion.
    fn cast_text_refusal(&self, cast: &pg::TypeCast) -> Result<Option<D>> {
        let argument = required(&cast.arg)?;
        match node(argument)? {
            N::TypeCast(inner) => self.cast_text_refusal(inner),
            N::AConst(c) if !c.isnull => match &c.val {
                Some(pg::a_const::Val::Sval(text)) => {
                    let (target, _, _, _) = self.cast_target(cast)?;
                    Ok(scalar::text_input_refusal(
                        &text.sval,
                        &target,
                        c.location,
                        "window frame",
                    ))
                }
                _ => Ok(None),
            },
            _ => Ok(None),
        }
    }

    /// One window call: its output field, typed as PostgreSQL types it.
    pub(super) fn window_call(
        &mut self,
        c: &pg::FuncCall,
        meaning: SqlMeaning,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        let loc = c.location;
        let deferred = self.windows.order_definitions.is_some();
        let over = c.over.as_ref().expect("window_call requires OVER");
        let window = if deferred {
            over.as_ref().clone()
        } else {
            self.over_clause(over)?
        };
        if !self.windows.allowed {
            return Err(D::new(
                Code::InvalidAggregate,
                loc,
                "window function",
                "window functions are not allowed here (only in the SELECT list)",
            ));
        }
        if c.agg_distinct || c.agg_filter.is_some() || !c.agg_order.is_empty() {
            return Err(D::new(
                Code::Unsupported,
                loc,
                "window function",
                "DISTINCT, FILTER or ORDER BY inside a window call is not admitted",
            ));
        }
        if c.args
            .iter()
            .any(|arg| has_window(arg) || has_aggregate_below_window(arg, post))
        {
            return Err(D::new(
                Code::InvalidAggregate,
                loc,
                "window function",
                "window function calls cannot be nested",
            ));
        }
        // Arguments, partition and order are evaluated per row of the
        // window's input: after aggregation when the SELECT aggregates.
        self.windows.allowed = false;
        let translated = self.window_arguments(c, meaning, scope, post, depth);
        self.windows.allowed = true;
        let arguments = translated?;
        let (partition, order, frame) = if let Some(definitions) =
            &mut self.windows.order_definitions
        {
            definitions.push(window);
            (vec![], vec![], None)
        } else {
            self.windows.allowed = false;
            let keys = self.window_keys(&window, scope, post, depth);
            self.windows.allowed = true;
            let (partition, order) = keys?;
            let keys: Vec<DataType> = order.iter().map(|(key, _)| key.ty.data.clone()).collect();
            let frame = self.frame_clause(&window, &keys, loc)?.frame(loc)?;
            (partition, order, Some(frame))
        };
        let value_base = matches!(
            meaning,
            SqlMeaning::Lag | SqlMeaning::Lead | SqlMeaning::FirstValue | SqlMeaning::LastValue
        )
        .then(|| arguments.first().map(|value| value.presentation.base))
        .flatten();
        let argument = |i: usize| -> Result<&Scalar> {
            arguments.get(i).ok_or_else(|| {
                D::new(
                    Code::TypeMismatch,
                    loc,
                    "window function",
                    "argument signature",
                )
            })
        };
        let arity = |n: std::ops::RangeInclusive<usize>| -> Result<()> {
            if c.agg_star || !n.contains(&arguments.len()) {
                return Err(D::new(
                    Code::TypeMismatch,
                    loc,
                    "window function",
                    "argument signature",
                ));
            }
            Ok(())
        };
        // The offset, None when it is NULL (an untyped or int4 NULL).
        let constant_offset = |scalar: Option<&Scalar>| -> Result<Option<i64>> {
            let Some(scalar) = scalar else {
                return Ok(Some(1));
            };
            match &self.expressions[scalar.id.0 as usize].kind {
                ExprKind::Literal {
                    value: Literal::Int32(v),
                    ..
                } => Ok(Some(i64::from(*v))),
                ExprKind::Literal {
                    value: Literal::Null,
                    ..
                } if scalar.ty.data == DataType::Int32
                    || c.args.get(1).is_some_and(untyped_null) =>
                {
                    Ok(None)
                }
                // lag/lead(value, integer): an int8 offset matches no
                // signature in PostgreSQL either.
                _ if scalar.ty.data != DataType::Int32 => Err(D::new(
                    Code::TypeMismatch,
                    loc,
                    "lag/lead",
                    "the offset must be an integer (int4)",
                )),
                _ => Err(D::new(
                    Code::Unsupported,
                    loc,
                    "lag/lead",
                    "only a constant integer offset is admitted",
                )),
            }
        };
        let (function, ty, name) = match meaning {
            SqlMeaning::RowNumber | SqlMeaning::Rank | SqlMeaning::DenseRank => {
                arity(0..=0)?;
                let function = match meaning {
                    SqlMeaning::RowNumber => WindowFunction::RowNumber,
                    SqlMeaning::Rank => WindowFunction::Rank,
                    _ => WindowFunction::DenseRank,
                };
                (function, ValueType::int64(false), format!("{meaning:?}"))
            }
            SqlMeaning::PercentRank | SqlMeaning::CumeDist => {
                arity(0..=0)?;
                let function = if meaning == SqlMeaning::PercentRank {
                    WindowFunction::PercentRank
                } else {
                    WindowFunction::CumeDist
                };
                (function, ValueType::float64(false), format!("{meaning:?}"))
            }
            SqlMeaning::Ntile => {
                arity(1..=1)?;
                let buckets = argument(0)?;
                if buckets.ty.data != DataType::Int32 {
                    return Err(D::new(
                        Code::TypeMismatch,
                        loc,
                        "ntile",
                        "int4 argument required",
                    ));
                }
                (
                    WindowFunction::Ntile {
                        buckets: buckets.id,
                    },
                    ValueType::int32(true),
                    format!("ntile({})", buckets.key),
                )
            }
            SqlMeaning::Lag | SqlMeaning::Lead => {
                arity(1..=3)?;
                let value = argument(0)?.clone();
                let offset = constant_offset(arguments.get(1))?;
                let default = arguments.get(2).cloned();
                let Some(offset) = offset else {
                    // PostgreSQL's lag/lead return NULL on every row for a
                    // NULL offset, whatever the default.
                    let mut null = self.null_of(value.ty.data, loc)?;
                    null.presentation.base = value.presentation.base;
                    return Ok(null);
                };
                if let Some(default) = &default {
                    if default.ty.data != value.ty.data {
                        return Err(D::new(
                            Code::TypeMismatch,
                            loc,
                            "lag/lead",
                            "the default must have the value's type",
                        ));
                    }
                }
                // lag(x, -n) is lead(x, n).
                let lag = (meaning == SqlMeaning::Lag) == (offset >= 0);
                let expression = value.id;
                let default_id = default.as_ref().map(|d| d.id);
                let offset = offset.unsigned_abs();
                let function = if lag {
                    WindowFunction::Lag {
                        expression,
                        offset,
                        default: default_id,
                    }
                } else {
                    WindowFunction::Lead {
                        expression,
                        offset,
                        default: default_id,
                    }
                };
                let key = format!(
                    "{}({},{offset},{})",
                    if lag { "lag" } else { "lead" },
                    value.key,
                    default.map(|d| d.key).unwrap_or_default()
                );
                (
                    function,
                    ValueType {
                        nullable: true,
                        ..value.ty
                    },
                    key,
                )
            }
            SqlMeaning::FirstValue | SqlMeaning::LastValue => {
                arity(1..=1)?;
                let value = argument(0)?;
                let function = if meaning == SqlMeaning::FirstValue {
                    WindowFunction::FirstValue {
                        expression: value.id,
                    }
                } else {
                    WindowFunction::LastValue {
                        expression: value.id,
                    }
                };
                let key = format!("{meaning:?}({})", value.key);
                (
                    function,
                    ValueType {
                        nullable: true,
                        ..value.ty.clone()
                    },
                    key,
                )
            }
            SqlMeaning::Count => {
                if c.agg_star {
                    (
                        WindowFunction::Aggregate {
                            aggregate: AggregateKind::CountRows,
                        },
                        ValueType::int64(false),
                        "count(*)".to_owned(),
                    )
                } else {
                    arity(1..=1)?;
                    let value = argument(0)?;
                    (
                        WindowFunction::Aggregate {
                            aggregate: AggregateKind::CountValid {
                                expression: value.id,
                            },
                        },
                        ValueType::int64(false),
                        format!("count({})", value.key),
                    )
                }
            }
            SqlMeaning::Sum
            | SqlMeaning::Average
            | SqlMeaning::Min
            | SqlMeaning::Max
            | SqlMeaning::BoolAnd
            | SqlMeaning::BoolOr => {
                arity(1..=1)?;
                let value = argument(0)?;
                let expression = value.id;
                let (aggregate, ty) = match meaning {
                    SqlMeaning::Sum => {
                        (AggregateKind::Sum { expression }, sum_type(&value.ty.data))
                    }
                    SqlMeaning::Average => (
                        AggregateKind::Average { expression },
                        match value.ty.data {
                            DataType::Float64 => Some(ValueType::float64(true)),
                            DataType::Int32
                            | DataType::Int64
                            | DataType::Decimal { .. }
                            | DataType::Numeric => Some(ValueType::numeric(true)),
                            DataType::Duration {
                                unit: TimeUnit::Microsecond,
                            } => Some(ValueType::duration(TimeUnit::Microsecond, true)),
                            _ => None,
                        },
                    ),
                    SqlMeaning::Min | SqlMeaning::BoolAnd => (
                        AggregateKind::Min { expression },
                        window_extremum_type(meaning, &value.ty.data),
                    ),
                    _ => (
                        AggregateKind::Max { expression },
                        window_extremum_type(meaning, &value.ty.data),
                    ),
                };
                if matches!(meaning, SqlMeaning::Min | SqlMeaning::Max)
                    && value.ty.data == DataType::Binary
                {
                    return Err(D::new(
                        Code::Unsupported,
                        loc,
                        "window aggregate",
                        "window functions over bytea are not admitted",
                    ));
                }
                let ty = ty.ok_or_else(|| {
                    D::new(
                        Code::TypeMismatch,
                        loc,
                        "window aggregate",
                        "argument type not admitted",
                    )
                })?;
                let key = format!("{meaning:?}({})", value.key);
                (WindowFunction::Aggregate { aggregate }, ty, key)
            }
            _ => {
                return Err(D::new(
                    Code::Unsupported,
                    loc,
                    "OVER",
                    "this function is not a window function",
                ))
            }
        };
        if deferred {
            let output = self.field();
            return self.field_ref(output, ty, loc);
        }
        let frame = frame.expect("executable window frame");
        let spec = format!(
            "partition[{}] order[{}]",
            partition
                .iter()
                .map(|p| p.key.as_str())
                .collect::<Vec<_>>()
                .join(","),
            order
                .iter()
                .map(|(s, key)| format!("{}:{:?}:{:?}", s.key, key.direction, key.nulls))
                .collect::<Vec<_>>()
                .join(",")
        );
        let call = format!("{spec} {name} {frame:?}");
        if let Some((field, ty)) = self.windows.calls.get(&call).cloned() {
            let mut value = self.field_ref(field, ty, loc)?;
            if let Some(base) = value_base {
                value.presentation.base = base;
            }
            return Ok(value);
        }
        let output = self.field();
        let mut presentation = self.presentation(&ty.data);
        if let Some(base) = value_base {
            presentation.base = base;
        }
        self.field_presentation.insert(output, presentation);
        let expr = WindowExpr {
            output,
            name: format!("window_{}", output.0),
            function,
            frame,
        };
        match self.windows.specs.iter_mut().find(|s| s.0 == spec) {
            Some(existing) => existing.3.push(expr),
            None => self.windows.specs.push((
                spec,
                partition.iter().map(|p| p.id).collect(),
                order.iter().map(|(_, key)| *key).collect(),
                vec![expr],
            )),
        }
        self.windows.calls.insert(call, (output, ty.clone()));
        self.field_ref(output, ty, loc)
    }

    fn window_arguments(
        &mut self,
        c: &pg::FuncCall,
        meaning: SqlMeaning,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<Vec<Scalar>> {
        let mut arguments = Vec::with_capacity(c.args.len());
        for arg in &c.args {
            self.infer(arg, scope, None, 0)?;
        }
        let any_element = (matches!(meaning, SqlMeaning::FirstValue | SqlMeaning::LastValue)
            && c.args.len() == 1)
            || (matches!(meaning, SqlMeaning::Lag | SqlMeaning::Lead) && c.args.len() <= 2);
        if any_element && c.args.first().is_some_and(arithmetic::untyped_constant) {
            return Err(D::new(
                Code::TypeMismatch,
                location(&c.args[0]),
                "window function",
                "could not determine polymorphic type because input has type unknown",
            ));
        }
        if let ([value, offset, default], SqlMeaning::Lag | SqlMeaning::Lead) =
            (c.args.as_slice(), meaning)
        {
            // lag/lead(anycompatible, int4, anycompatible): the value and its
            // default take their common type, as COALESCE's arguments do (an
            // untyped NULL or literal default takes the value's type).
            let nodes = [value, default];
            let hint = conditional::peek_common(nodes.iter().map(|n| self.peek(n, scope)));
            let (values, _) = self
                .conditional_values(&nodes, hint, 0, "lag/lead", c.location, scope, post, depth)?;
            let mut values = self
                .value_common_type(values, "lag/lead", c.location)?
                .into_iter();
            arguments.push(values.next().expect("the value"));
            arguments.push(self.expr(offset, scope, None, post, depth + 1)?);
            arguments.push(values.next().expect("the default"));
        } else {
            for arg in &c.args {
                arguments.push(self.expr(arg, scope, None, post, depth + 1)?);
            }
        }
        Ok(arguments)
    }

    /// The PARTITION BY and ORDER BY keys of a window specification.
    #[allow(clippy::type_complexity)]
    fn window_keys(
        &mut self,
        window: &pg::WindowDef,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<(Vec<Scalar>, Vec<(Scalar, SortExpr)>)> {
        let mut partition = Vec::with_capacity(window.partition_clause.len());
        for item in &window.partition_clause {
            self.infer(item, scope, None, 0)?;
            partition.push(self.expr(item, scope, None, post, depth + 1)?);
        }
        let mut order = Vec::with_capacity(window.order_clause.len());
        for item in &window.order_clause {
            let N::SortBy(sort) = node(item)? else {
                return Err(unsupported(item, "invalid window ORDER BY item"));
            };
            if !sort.use_op.is_empty() {
                return Err(unsupported(item, "ORDER BY USING"));
            }
            let (direction, nulls) = sort_placement(sort, item)?;
            let key = required(&sort.node)?;
            self.infer(key, scope, None, 0)?;
            let scalar = self.expr(key, scope, None, post, depth + 1)?;
            let sort = SortExpr {
                expression: scalar.id,
                direction,
                nulls,
            };
            order.push((scalar, sort));
        }
        Ok((partition, order))
    }

    /// PostgreSQL analyses every named window, used or not: its keys
    /// translate in the SELECT's scope (after aggregation when `post`) and
    /// its frame clause is well formed.
    pub(super) fn check_named_windows(&mut self, scope: &Scope, post: bool) -> Result<()> {
        for (_, window) in self.windows.named.clone() {
            let (_, order) = self.window_keys(&window, scope, post, 0)?;
            let keys: Vec<DataType> = order.iter().map(|(key, _)| key.ty.data.clone()).collect();
            self.frame_clause(&window, &keys, window.location)?;
        }
        Ok(())
    }

    pub(super) fn check_key_windows(
        &mut self,
        definitions: &[pg::WindowDef],
        scope: &Scope,
        post: bool,
    ) -> Result<()> {
        for definition in definitions {
            let window = self.over_clause(definition)?;
            let (_, order) = self.window_keys(&window, scope, post, 0)?;
            let keys: Vec<DataType> = order.iter().map(|(key, _)| key.ty.data.clone()).collect();
            self.frame_clause(&window, &keys, definition.location)?
                .frame(definition.location)?;
        }
        Ok(())
    }

    /// The Window relations over `input` for every specification the SELECT
    /// list used, in first-use order; a later one sees the earlier outputs.
    pub(super) fn window_relations(&mut self, mut input: RelationId) -> Result<RelationId> {
        for (_, partition, order, functions) in std::mem::take(&mut self.windows.specs) {
            input = self.rel(RelationKind::Window {
                input,
                partition,
                order,
                functions,
            })?;
        }
        Ok(input)
    }
}

/// Whether `n` contains a window call.
pub(super) fn has_window(n: &pg::Node) -> bool {
    let mut stack = vec![n];
    while let Some(n) = stack.pop() {
        if matches!(&n.node, Some(N::FuncCall(c)) if c.over.is_some()) {
            return true;
        }
        stack.extend(children(n));
    }
    false
}

/// An aggregate call inside a window call's argument is legal only when it
/// aggregates the query level (`post`), never inside a non-aggregating one.
fn has_aggregate_below_window(n: &pg::Node, post: bool) -> bool {
    !post && has_aggregate(n)
}
