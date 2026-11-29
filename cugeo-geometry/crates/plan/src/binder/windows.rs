// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binding of Window relations and the aggregate result types that grouped
//! aggregates and window aggregates share.
//!
//! Owns: window function signatures and result types (PostgreSQL 17), frame
//! validity, and the partition/order key type rules. Does not own: expression
//! binding (`expressions`) or the grouped Aggregate relation (`relations`).

use super::*;

/// PostgreSQL's result type of aggregate `function` over an argument of type
/// `argument` (None: COUNT(*)), or why the argument is not admitted.
pub(super) fn aggregate_result(
    function: BoundAggregateFunction,
    argument: Option<&DataType>,
) -> std::result::Result<ValueType, &'static str> {
    use BoundAggregateFunction as F;
    match (function, argument) {
        (F::Count, _) => Ok(ValueType::int64(false)),
        (F::Average, Some(data)) => match data {
            DataType::Int32 | DataType::Int64 | DataType::Decimal { .. } | DataType::Numeric => {
                Ok(ValueType::numeric(true))
            }
            DataType::Float64 => Ok(ValueType::float64(true)),
            DataType::Duration {
                unit: TimeUnit::Microsecond,
            } => Ok(ValueType::duration(TimeUnit::Microsecond, true)),
            _ => Err(
                "AVG requires int4, int8, Float64, Decimal, Numeric, or microsecond Duration input",
            ),
        },
        (F::Sum, Some(data)) => match data {
            DataType::Int32 => Ok(ValueType::int64(true)),
            DataType::Int64 => Ok(ValueType::decimal(38, 0, true)),
            DataType::Decimal { precision, scale } => Ok(ValueType {
                data: crate::arithmetic::decimal_sum_type(*precision, *scale),
                nullable: true,
            }),
            DataType::Numeric => Ok(ValueType::numeric(true)),
            DataType::Float64 => Ok(ValueType::float64(true)),
            // Any unit, summed exactly in that unit (catalog `aggregate.sum`).
            DataType::Duration { unit } => Ok(ValueType::duration(*unit, true)),
            _ => Err("SUM requires Int32, Int64, Decimal, Numeric, Float64, or Duration input"),
        },
        // Boolean orders FALSE before TRUE, so MIN and MAX are SQL bool_and
        // and bool_or.
        (F::Min | F::Max, Some(data)) => match data {
            DataType::Boolean
            | DataType::Int32
            | DataType::Int64
            | DataType::Float64
            | DataType::Decimal { .. }
            | DataType::Numeric
            | DataType::Date
            | DataType::Timestamp { .. }
            | DataType::Duration { .. }
            | DataType::Text { .. }
            | DataType::Binary => Ok(ValueType {
                data: data.clone(),
                nullable: true,
            }),
            _ => Err("MIN/MAX require Boolean, Int32, Int64, Float64, Decimal, Numeric, Date, Timestamp, Duration, UTF-8 binary-comparison text, or Binary input"),
        },
        (F::CollectGeometry, _) => Err("ST_Collect is not a window aggregate"),
        (F::UnionGeometry, _) => Err("ST_Union over a window has no admitted window contract"),
        (F::Average | F::Sum | F::Min | F::Max, None) => Err("the aggregate requires an argument"),
    }
}

/// Whether values of `data` have the total order Sort and window ORDER BY use.
/// Geometry orders by the SQL oracle's btree operator class (`btree_geometry_ops`):
/// EMPTY first, then the sortable hash of the box center, then the SRID, the
/// Z/M flags and the serialized bytes. The SRID is the value's, so a
/// geometry whose CRS varies per value (`PerValue`) is not admitted yet: its
/// rows have no single SRID to key by. The refused types (Binary,
/// Geography, Geometry of per-value CRS, Opaque) have no admitted ORDER BY
/// contract here; PostgreSQL orders the first three, so the binder reports
/// a missing capability, not a type error.
pub(super) fn sortable(data: &DataType) -> bool {
    if let DataType::Geometry(geometry) = data {
        return !geometry
            .properties
            .iter()
            .any(|p| p.id == "spatial:crs" && matches!(p.value, PropertyState::PerValue(_)));
    }
    matches!(
        data,
        DataType::Boolean
            | DataType::Int32
            | DataType::Int64
            | DataType::Float64
            | DataType::Decimal { .. }
            | DataType::Numeric
            | DataType::Duration { .. }
            | DataType::Date
            | DataType::Timestamp { .. }
            | DataType::Text {
                encoding: TextEncoding::Utf8,
                comparison: TextComparison::Binary,
            }
    )
}

type Bound = (
    BoundRelationKind,
    Vec<BoundField>,
    Shape,
    Option<FieldId>,
    RowIdentity,
);

impl Binder<'_> {
    pub(super) fn window(
        &mut self,
        input: RelationId,
        partition: &[ExprId],
        order: &[SortExpr],
        functions: &[WindowExpr],
    ) -> Result<Bound> {
        let scope = self.scope(input, EvaluationDomain::Rows { relation: input })?;
        let mut bound_partition = Vec::with_capacity(partition.len());
        for key in partition {
            let id = self.expression(*key, &scope)?;
            if !crate::catalog::grouping_key_type(&self.expressions[id.0 as usize].value_type.data)
            {
                return Err(err(
                    Code::UnsupportedConstruct,
                    *key,
                    "PARTITION BY requires Boolean, int32/int64, Float64, Decimal, Numeric, Date, Timestamp, or explicit UTF-8 binary-comparison text",
                ));
            }
            bound_partition.push(id);
        }
        let mut bound_order = Vec::with_capacity(order.len());
        for key in order {
            let id = self.expression(key.expression, &scope)?;
            if !sortable(&self.expressions[id.0 as usize].value_type.data) {
                // As for Sort keys: a missing capability.
                return Err(err(
                    Code::UnsupportedConstruct,
                    key.expression,
                    "window ORDER BY keys must be Boolean, Int32, Int64, Float64, Decimal, Numeric, Duration, Date, Timestamp, binary-collation Text, or Geometry with one CRS",
                ));
            }
            bound_order.push(BoundSortExpr {
                expression: id,
                direction: key.direction,
                nulls: key.nulls,
            });
        }
        let prior = &self.relations[&input];
        let (mut fields, shape, active_geometry) =
            (prior.fields.clone(), prior.shape, prior.active_geometry);
        if functions.is_empty() {
            return Err(err(
                Code::InvalidProperty,
                input,
                "a Window computes at least one function",
            ));
        }
        let keys: Vec<DataType> = bound_order
            .iter()
            .map(|key| {
                self.expressions[key.expression.0 as usize]
                    .value_type
                    .data
                    .clone()
            })
            .collect();
        let mut bound_functions = Vec::with_capacity(functions.len());
        for function in functions {
            self.claim(function.output)?;
            check_frame(function, &keys)?;
            let mut arguments = Vec::new();
            for argument in function.function.arguments() {
                arguments.push(self.expression(argument, &scope)?);
            }
            let types: Vec<ValueType> = arguments
                .iter()
                .map(|a| self.expressions[a.0 as usize].value_type.clone())
                .collect();
            let (kind, value_type) = window_signature(function, &types)?;
            fields.push(BoundField {
                field: Field {
                    id: function.output,
                    name: function.name.clone(),
                    value_type,
                },
                lineage: FieldLineage::Window {
                    relation: input,
                    arguments: arguments.clone(),
                },
            });
            bound_functions.push(BoundWindowFunction {
                output: function.output,
                kind,
                arguments,
                frame: function.frame,
            });
        }
        Ok((
            BoundRelationKind::Window {
                input,
                partition: bound_partition,
                order: bound_order,
                functions: bound_functions,
            },
            fields,
            shape,
            active_geometry,
            RowIdentity::Preserve { input },
        ))
    }
}

/// The bound kind and result type of one window function over arguments of
/// `types` (in [`WindowFunction::arguments`] order).
fn window_signature(
    function: &WindowExpr,
    types: &[ValueType],
) -> Result<(BoundWindowKind, ValueType)> {
    let invalid = |detail: &'static str| err(Code::InvalidAggregate, function.output, detail);
    let value = |index: usize| -> Result<ValueType> {
        let ty = types
            .get(index)
            .ok_or_else(|| invalid("missing window function argument"))?;
        if matches!(ty.data, DataType::Geometry(_) | DataType::Geography(_)) {
            return Err(err(
                Code::UnsupportedOperation,
                function.output,
                "window functions over geometry values are not admitted",
            ));
        }
        Ok(ValueType {
            data: ty.data.clone(),
            nullable: true,
        })
    };
    Ok(match &function.function {
        WindowFunction::RowNumber => (BoundWindowKind::RowNumber, ValueType::int64(false)),
        WindowFunction::Rank => (BoundWindowKind::Rank, ValueType::int64(false)),
        WindowFunction::DenseRank => (BoundWindowKind::DenseRank, ValueType::int64(false)),
        WindowFunction::PercentRank => (BoundWindowKind::PercentRank, ValueType::float64(false)),
        WindowFunction::CumeDist => (BoundWindowKind::CumeDist, ValueType::float64(false)),
        WindowFunction::Ntile { .. } => {
            if types.first().map(|t| &t.data) != Some(&DataType::Int32) {
                return Err(invalid("ntile requires an int4 bucket count"));
            }
            (BoundWindowKind::Ntile, ValueType::int32(true))
        }
        WindowFunction::Lag {
            offset, default, ..
        }
        | WindowFunction::Lead {
            offset, default, ..
        } => {
            let result = value(0)?;
            if default.is_some() && types.get(1).map(|t| &t.data) != Some(&result.data) {
                return Err(err(
                    Code::TypeMismatch,
                    function.output,
                    "lag/lead default must have the value's type",
                ));
            }
            let kind = if matches!(function.function, WindowFunction::Lag { .. }) {
                BoundWindowKind::Lag { offset: *offset }
            } else {
                BoundWindowKind::Lead { offset: *offset }
            };
            (kind, result)
        }
        WindowFunction::FirstValue { .. } => (BoundWindowKind::FirstValue, value(0)?),
        WindowFunction::LastValue { .. } => (BoundWindowKind::LastValue, value(0)?),
        WindowFunction::Aggregate { aggregate } => {
            let function_kind = match aggregate {
                AggregateKind::CountRows | AggregateKind::CountValid { .. } => {
                    BoundAggregateFunction::Count
                }
                AggregateKind::Average { .. } => BoundAggregateFunction::Average,
                AggregateKind::Sum { .. } => BoundAggregateFunction::Sum,
                AggregateKind::Min { .. } => BoundAggregateFunction::Min,
                AggregateKind::Max { .. } => BoundAggregateFunction::Max,
                AggregateKind::CollectGeometry { .. } => {
                    return Err(invalid("ST_Collect is not a window aggregate"))
                }
                AggregateKind::UnionGeometry { .. } => {
                    return Err(err(
                        Code::UnsupportedOperation,
                        function.output,
                        "ST_Union over a window has no admitted window contract",
                    ))
                }
                AggregateKind::Unsupported { operation } => {
                    return Err(err(Code::UnsupportedOperation, function.output, operation))
                }
            };
            if matches!(
                function_kind,
                BoundAggregateFunction::Min | BoundAggregateFunction::Max
            ) && types.first().map(|t| &t.data) == Some(&DataType::Binary)
            {
                return Err(err(
                    Code::UnsupportedOperation,
                    function.output,
                    "window MIN/MAX over Binary has no admitted window contract",
                ));
            }
            let result =
                aggregate_result(function_kind, types.first().map(|t| &t.data)).map_err(invalid)?;
            (
                BoundWindowKind::Aggregate {
                    function: function_kind,
                },
                result,
            )
        }
    })
}

/// PostgreSQL's frame rules: the start is not UNBOUNDED FOLLOWING, the end
/// is not UNBOUNDED PRECEDING, the frame cannot start after its end's
/// direction, GROUPS needs an ORDER BY, ROWS and GROUPS offsets are counts,
/// and RANGE offsets need exactly one ORDER BY key (`keys` are the ORDER BY
/// key types) whose type has an `in_range` support function taking the
/// offset's type.
fn check_frame(function: &WindowExpr, keys: &[DataType]) -> Result<()> {
    use FrameBound as B;
    let frame = function.frame;
    let rank = |bound: B| match bound {
        B::UnboundedPreceding => 0,
        B::Preceding(_) => 1,
        B::CurrentRow => 2,
        B::Following(_) => 3,
        B::UnboundedFollowing => 4,
    };
    if frame.start == B::UnboundedFollowing
        || frame.end == B::UnboundedPreceding
        || rank(frame.start) > rank(frame.end)
    {
        return Err(err(
            Code::InvalidProperty,
            function.output,
            "frame start cannot follow its end",
        ));
    }
    if frame.unit == FrameUnit::Groups && keys.is_empty() {
        return Err(err(
            Code::InvalidAggregate,
            function.output,
            "GROUPS mode requires an ORDER BY clause",
        ));
    }
    for offset in [frame.start.offset(), frame.end.offset()]
        .into_iter()
        .flatten()
    {
        let counted = matches!(offset, FrameOffset::Count(_));
        if frame.unit != FrameUnit::Range {
            if !counted {
                return Err(err(
                    Code::TypeMismatch,
                    function.output,
                    "ROWS and GROUPS offsets count rows or peer groups",
                ));
            }
            continue;
        }
        let [key] = keys else {
            return Err(err(
                Code::InvalidAggregate,
                function.output,
                "RANGE with offset PRECEDING/FOLLOWING requires exactly one ORDER BY column",
            ));
        };
        if !offset.ranges_over(key) {
            return Err(err(
                Code::TypeMismatch,
                function.output,
                "a RANGE offset has the type the ORDER BY key's in_range support takes: an integer for int4/int8, a numeric for Decimal/Numeric, a float8 for float8 and an interval for date, timestamp and interval keys",
            ));
        }
    }
    Ok(())
}
