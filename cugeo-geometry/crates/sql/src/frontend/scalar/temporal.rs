// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Date and timestamp typing shared by every consumer: PostgreSQL's implicit
//! date to timestamp cast, date/timestamp arithmetic, casts with type
//! modifiers, and SQL presentation of shared typed operand-policy errors.
//!
//! Does not own: constant parsing (`literals`), numeric promotion
//! (`cugeo_geometry_plan::arithmetic`), shared type classification or the operations' evaluation.

use super::*;

const MICROS_PER_DAY: i64 = 86_400_000_000;

/// A type modifier written on a cast target (`numeric(10,2)`,
/// `varchar(5)`, `timestamp(3)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::frontend) enum Modifier {
    /// numeric(p, s) with 0 <= s <= p <= 38: the Decimal target carries it.
    Numeric(i32),
    /// numeric(p, s) that no Decimal carries (p > 38, a negative scale or a
    /// scale above p, as PostgreSQL 15 and later admit): the target is
    /// unconstrained Numeric, so only a NULL casts without a run-time check.
    NumericBeyondDecimal(i32),
    /// varchar(n): at most n characters.
    Length(u32),
    /// timestamp(p) / interval(p): at most p fractional second digits.
    TimestampPrecision(u32),
    IntervalPrecision(u32),
    /// An interval restricted to fields (`interval hour to minute`), which
    /// truncates the fields below the last one.
    IntervalFields {
        mask: i32,
        precision: Option<u32>,
    },
}

impl Modifier {
    pub(in crate::frontend) fn typmod(self) -> ExprTypmod {
        let value = match self {
            Self::Numeric(value) | Self::NumericBeyondDecimal(value) => value,
            Self::Length(length) => length as i32 + 4,
            Self::TimestampPrecision(precision) => precision as i32,
            Self::IntervalPrecision(precision) => (INTERVAL_FULL_RANGE << 16) | precision as i32,
            Self::IntervalFields { mask, precision } => {
                (mask << 16) | precision.map_or(0xFFFF, |value| value as i32)
            }
        };
        ExprTypmod::Sql(value)
    }
}

/// PostgreSQL's `INTERVAL_FULL_RANGE` field mask: `interval(p)` carries it
/// as its first type modifier, before the precision.
const INTERVAL_FULL_RANGE: i32 = 0x7FFF;
/// PostgreSQL reduces a larger timestamp or interval precision to this one
/// (with a warning).
const MAXIMUM_SECONDS_PRECISION: i32 = 6;

use cugeo_geometry_plan::arithmetic::{type_category as category, CoercionMode};

/// PostgreSQL's spelling of a value type in diagnostics.
pub(in crate::frontend) fn postgres_type(data: &DataType) -> String {
    match data {
        DataType::Boolean => "boolean".into(),
        DataType::Int32 => "integer".into(),
        DataType::Int64 => "bigint".into(),
        DataType::Float64 => "double precision".into(),
        DataType::Decimal { .. } | DataType::Numeric => "numeric".into(),
        DataType::Text { .. } => "text".into(),
        DataType::Date => "date".into(),
        DataType::Timestamp { .. } => "timestamp without time zone".into(),
        DataType::Duration { .. } => "interval".into(),
        DataType::Binary => "bytea".into(),
        DataType::Geometry(_) => "geometry".into(),
        DataType::Geography(_) => "geography".into(),
        DataType::Opaque {
            namespace, name, ..
        } => format!("{namespace}.{name}"),
    }
}

/// The refusal of an operator over an opaque source column, whose
/// PostgreSQL operators the frontend cannot resolve: `UnadmittedType`,
/// naming its source type. `None` when every operand type is admitted.
pub(in crate::frontend) fn unadmitted_operand(
    types: &[&DataType],
    subject: &str,
    loc: i32,
) -> Option<D> {
    cugeo_geometry_plan::arithmetic::unadmitted_type(types, CoercionMode::CommonType)
        .map(|error| coercion_diagnostic(error, subject, loc))
}

pub(in crate::frontend) fn coercion_diagnostic(
    error: cugeo_geometry_plan::arithmetic::OperandCoercionError,
    subject: &str,
    loc: i32,
) -> D {
    use cugeo_geometry_plan::arithmetic::OperandCoercionReason as R;
    let code = Code::of_coercion(error.code);
    let subject = match error.reason {
        R::Equality => "equality",
        R::Ordering => "ordering",
        R::Opaque
            if error.mode == CoercionMode::Ordering
                && error.types.iter().all(|ty| *ty == error.types[0]) =>
        {
            "ordering"
        }
        _ => subject,
    };
    let detail = match error.reason {
        R::Opaque => format!(
            "a source column of type {} has no admitted value contract",
            postgres_type(&error.types[error.index.expect("opaque operand")])
        ),
        _ if code == Code::TypeMismatch => format!(
            "operator does not exist: {}",
            error
                .types
                .iter()
                .map(postgres_type)
                .collect::<Vec<_>>()
                .join(" = ")
        ),
        R::Equality => "only Boolean, integer, float8, exact numeric (Decimal or Numeric), Date, Timestamp, Duration and binary-comparison text equality contracts".into(),
        R::Ordering => format!("the admitted ordering contracts are over integer, float8, exact numeric, date, timestamp and interval operands, not {}", postgres_type(&error.types[0])),
        R::NoCommonType => "these operand types have no admitted common comparison type".into(),
        _ => error.to_string(),
    };
    D {
        coercion: Some(Box::new(error)),
        ..D::new(code, loc, subject, detail)
    }
}

/// PostgreSQL defines prefix `-` only for numbers and intervals: on any
/// other operand type there is no such operator.
pub(in crate::frontend) fn prefix_minus_refusal(operand: Option<&DataType>, loc: i32) -> Option<D> {
    let operand = operand?;
    let negatable = matches!(category(operand), Some('N' | 'T') | None);
    (!negatable).then(|| {
        D::new(
            Code::TypeMismatch,
            loc,
            "unary minus",
            format!("operator does not exist: - {}", postgres_type(operand)),
        )
    })
}

/// PostgreSQL's resolution of `known op unknown` (or `unknown op known`)
/// when `known` is a date, timestamp or interval and the other operand is an
/// untyped string or NULL: the unknown takes the known operand's type when
/// that operator exists (date - date, timestamp - timestamp, interval ±
/// interval); otherwise the candidates decide. The refusal for pairings
/// that are invalid SQL (no candidate, or several) or that resolve to an
/// operator cuGeo does not run; `None` when the unknown takes the known
/// operand's type.
pub(in crate::frontend) fn unknown_temporal_operand(
    op: &str,
    known: &DataType,
    unknown_left: bool,
    loc: i32,
) -> Option<D> {
    let spelled = |relation: &str| {
        let known = postgres_type(known);
        if unknown_left {
            format!("{relation}: unknown {op} {known}")
        } else {
            format!("{relation}: {known} {op} unknown")
        }
    };
    let invalid = |relation: &str| {
        Some(D::new(
            Code::TypeMismatch,
            loc,
            "arithmetic",
            spelled(relation),
        ))
    };
    let interval_arithmetic = || {
        Some(D::new(
            Code::Unsupported,
            loc,
            "arithmetic",
            "date, timestamp and interval arithmetic with an interval operand is not implemented",
        ))
    };
    match (known, op) {
        (DataType::Date | DataType::Timestamp { .. }, "-") => None,
        (DataType::Duration { .. }, "+" | "-") => None,
        // date + integer, date + interval, date + time and date + timetz.
        (DataType::Date, "+") => invalid("operator is not unique"),
        // timestamp + interval is the only candidate.
        (DataType::Timestamp { .. }, "+") => interval_arithmetic(),
        // interval * float8 and interval / float8.
        (DataType::Duration { .. }, "*") => interval_arithmetic(),
        (DataType::Duration { .. }, "/") if !unknown_left => interval_arithmetic(),
        (DataType::Date | DataType::Timestamp { .. } | DataType::Duration { .. }, _) => {
            invalid("operator does not exist")
        }
        _ => None,
    }
}

impl Builder<'_> {
    /// The literal a scalar is, if any.
    pub(in crate::frontend) fn literal_value(&self, value: &Scalar) -> Option<Literal> {
        value.exact.as_ref().map(|exact| exact.value.clone())
    }

    pub(in crate::frontend) fn is_null_literal(&self, value: &Scalar) -> bool {
        self.literal_value(value) == Some(Literal::Null)
    }

    /// PostgreSQL's date to timestamp cast (midnight): a literal folds to
    /// the timestamp literal, anything else is `core:to_timestamp`.
    pub(in crate::frontend) fn date_to_timestamp(
        &mut self,
        value: Scalar,
        loc: i32,
    ) -> Result<Scalar> {
        let ty = ValueType::timestamp(TimeUnit::Microsecond, value.ty.nullable);
        match self.literal_value(&value) {
            Some(Literal::Null) => self.null_of(ty.data, loc),
            // A timestamp is a signed 64-bit microsecond count from 1970:
            // a later date (past 294247-01-10) has no timestamp, as
            // core:to_timestamp raises at run time.
            Some(Literal::Date(days)) => match i64::from(days).checked_mul(MICROS_PER_DAY) {
                Some(micros) => self.literal(Literal::Timestamp(micros), ty, loc),
                None => Err(D::new(
                    Code::LimitExceeded,
                    loc,
                    "date to timestamp",
                    "date out of range for timestamp",
                )),
            },
            _ => self.call(Operation::ToTimestamp.id(), vec![value], ty, loc),
        }
    }

    /// Dates beside a timestamp take PostgreSQL's implicit date to
    /// timestamp cast; other operands are unchanged.
    pub(in crate::frontend) fn temporal_common_type(
        &mut self,
        operands: Vec<Scalar>,
        loc: i32,
    ) -> Result<Vec<Scalar>> {
        let timestamp = operands
            .iter()
            .any(|operand| matches!(operand.ty.data, DataType::Timestamp { .. }));
        if !timestamp {
            return Ok(operands);
        }
        operands
            .into_iter()
            .map(|operand| {
                if operand.ty.data == DataType::Date {
                    self.date_to_timestamp(operand, loc)
                } else {
                    Ok(operand)
                }
            })
            .collect()
    }

    /// PostgreSQL arithmetic with a date or timestamp operand: date ±
    /// integer, integer + date, date - date (days), and timestamp -
    /// timestamp (a date beside a timestamp is cast). Operators PostgreSQL
    /// defines but cuGeo does not run (± interval) are Unsupported; any
    /// other pairing has no PostgreSQL operator.
    pub(in crate::frontend) fn temporal_arithmetic(
        &mut self,
        operation: Operation,
        subject: &str,
        left: Scalar,
        right: Scalar,
        loc: i32,
    ) -> Result<Scalar> {
        let nullable = left.ty.nullable || right.ty.nullable;
        let date = |data: &DataType| *data == DataType::Date;
        let timestamp = |data: &DataType| matches!(data, DataType::Timestamp { .. });
        let interval = |data: &DataType| matches!(data, DataType::Duration { .. });
        let (l, r) = (left.ty.data.clone(), right.ty.data.clone());
        match operation {
            Operation::Add if date(&l) && r == DataType::Int32 => self.call(
                Operation::AddDays.id(),
                vec![left, right],
                ValueType::date(nullable),
                loc,
            ),
            Operation::Add if l == DataType::Int32 && date(&r) => self.call(
                Operation::AddDays.id(),
                vec![right, left],
                ValueType::date(nullable),
                loc,
            ),
            Operation::Subtract if date(&l) && r == DataType::Int32 => self.call(
                Operation::SubtractDays.id(),
                vec![left, right],
                ValueType::date(nullable),
                loc,
            ),
            Operation::Subtract if date(&l) && date(&r) => self.call(
                Operation::SubtractDate.id(),
                vec![left, right],
                ValueType::int32(nullable),
                loc,
            ),
            Operation::Subtract
                if (date(&l) || timestamp(&l)) && (date(&r) || timestamp(&r)) =>
            {
                let mut operands = self.temporal_common_type(vec![left, right], loc)?;
                let right = operands.pop().expect("two operands");
                let left = operands.pop().expect("two operands");
                self.call(
                    Operation::SubtractTimestamp.id(),
                    vec![left, right],
                    ValueType::duration(TimeUnit::Microsecond, nullable),
                    loc,
                )
            }
            Operation::Add | Operation::Subtract
                if ((date(&l) || timestamp(&l) || interval(&l)) && interval(&r))
                    || (operation == Operation::Add
                        && interval(&l)
                        && (date(&r) || timestamp(&r))) =>
            {
                Err(D::new(
                    Code::Unsupported,
                    loc,
                    subject,
                    "date, timestamp and interval arithmetic with an interval operand is not implemented",
                ))
            }
            _ => Err(D::new(
                Code::TypeMismatch,
                loc,
                subject,
                format!(
                    "operator does not exist: {} {} {}",
                    postgres_type(&l),
                    match operation {
                        Operation::Add => "+",
                        Operation::Subtract => "-",
                        Operation::Multiply => "*",
                        Operation::Divide => "/",
                        _ => "%",
                    },
                    postgres_type(&r)
                ),
            )),
        }
    }

    /// The result type `peek` predicts for temporal arithmetic.
    pub(in crate::frontend) fn peek_temporal(
        op: &str,
        left: &DataType,
        right: &DataType,
    ) -> Option<DataType> {
        let temporal =
            |data: &DataType| matches!(data, DataType::Date | DataType::Timestamp { .. });
        match (op, left, right) {
            ("+", DataType::Date, DataType::Int32)
            | ("+", DataType::Int32, DataType::Date)
            | ("-", DataType::Date, DataType::Int32) => Some(DataType::Date),
            ("-", DataType::Date, DataType::Date) => Some(DataType::Int32),
            ("-", left, right) if temporal(left) && temporal(right) => Some(DataType::Duration {
                unit: TimeUnit::Microsecond,
            }),
            _ => None,
        }
    }

    /// The type modifier of a cast target, checked against its type.
    pub(in crate::frontend) fn cast_modifier(
        &self,
        c: &pg::TypeCast,
        meaning: SqlTypeMeaning,
    ) -> Result<Option<(DataType, Modifier, Vec<i32>)>> {
        let t = c.type_name.as_ref().expect("checked by cast_type");
        if t.typmods.is_empty() {
            return Ok(None);
        }
        if matches!(
            meaning,
            SqlTypeMeaning::Geometry | SqlTypeMeaning::Geography
        ) {
            return Err(D::new(
                Code::Unsupported,
                c.location,
                "cast",
                "constrained spatial casts are not supported",
            ));
        }
        let invalid = |detail: &str| D::new(Code::TypeMismatch, c.location, "cast", detail);
        let mut values = Vec::with_capacity(t.typmods.len());
        for typmod in &t.typmods {
            match typmod.node.as_ref() {
                Some(N::AConst(constant)) => match &constant.val {
                    Some(pg::a_const::Val::Ival(value)) => values.push(value.ival),
                    _ => return Err(invalid("type modifiers must be integer constants")),
                },
                _ => return Err(invalid("type modifiers must be integer constants")),
            }
        }
        let (data, modifier) = match (meaning, values.as_slice()) {
            (SqlTypeMeaning::Numeric, [precision, ..]) if values.len() <= 2 => {
                let scale = values.get(1).copied().unwrap_or(0);
                if !(1..=1000).contains(precision) || !(-1000..=1000).contains(&scale) {
                    return Err(invalid(
                        "NUMERIC precision must be 1..1000 and scale -1000..1000",
                    ));
                }
                let typmod = ((*precision << 16) | (scale & 0x7FF)) + 4;
                if *precision <= 38 && (0..=*precision).contains(&scale) {
                    let data = DataType::Decimal {
                        precision: *precision as u8,
                        scale: scale as u8,
                    };
                    (data, Modifier::Numeric(typmod))
                } else {
                    (DataType::Numeric, Modifier::NumericBeyondDecimal(typmod))
                }
            }
            (SqlTypeMeaning::Text, [length])
                if names(&t.names)?.last().map(String::as_str) == Some("varchar") =>
            {
                if !(1..=i32::MAX - 4).contains(length) {
                    return Err(invalid(
                        "length for type varchar is outside the admitted range",
                    ));
                }
                (
                    ValueType::text(false).data,
                    Modifier::Length(*length as u32),
                )
            }
            (SqlTypeMeaning::Timestamp, [precision]) => (
                DataType::Timestamp {
                    unit: TimeUnit::Microsecond,
                },
                Modifier::TimestampPrecision(seconds_precision(*precision).map_err(invalid)?),
            ),
            // The grammar gives interval(p) as [full range, p] and
            // `interval <fields> [second(p)]` as [field mask] or [mask, p].
            (SqlTypeMeaning::Interval, [fields, rest @ ..]) if rest.len() <= 1 => {
                let precision = rest
                    .first()
                    .map(|precision| seconds_precision(*precision).map_err(invalid))
                    .transpose()?;
                let modifier = if *fields == INTERVAL_FULL_RANGE {
                    Modifier::IntervalPrecision(
                        precision.unwrap_or(MAXIMUM_SECONDS_PRECISION as u32),
                    )
                } else {
                    Modifier::IntervalFields {
                        mask: *fields,
                        precision,
                    }
                };
                (
                    DataType::Duration {
                        unit: TimeUnit::Microsecond,
                    },
                    modifier,
                )
            }
            _ => return Err(invalid("type modifier is not allowed for this type")),
        };
        match meaning {
            SqlTypeMeaning::Numeric if values.len() == 1 => values.push(0),
            SqlTypeMeaning::Timestamp => {
                values[0] = seconds_precision(values[0]).map_err(invalid)? as i32
            }
            SqlTypeMeaning::Interval if values.len() == 2 => {
                values[1] = seconds_precision(values[1]).map_err(invalid)? as i32
            }
            _ => {}
        }
        Ok(Some((data, modifier, values)))
    }

    /// A cast to a type with a modifier: an exact identity (the value
    /// already satisfies the modifier) or a typed NULL; a cast that would
    /// round, truncate or check a value at run time is not implemented.
    pub(in crate::frontend) fn modified_cast(
        &mut self,
        value: Scalar,
        target: &DataType,
        modifier: Modifier,
        loc: i32,
    ) -> Result<Scalar> {
        let literal = self.literal_value(&value);
        if literal == Some(Literal::Null) || self.numeric_null(&value) {
            return self.null_of(target.clone(), loc);
        }
        let exact = match (modifier, &value.ty.data, &literal) {
            (Modifier::Numeric(_), source, _) if source == target => Some(value.clone()),
            (Modifier::Numeric(_), _, Some(_)) => self.decimal_literal_as(&value, target, loc)?,
            (Modifier::Length(length), DataType::Text { .. }, Some(Literal::Text(text)))
                if text.chars().count() <= length as usize =>
            {
                Some(value.clone())
            }
            (
                Modifier::TimestampPrecision(precision) | Modifier::IntervalPrecision(precision),
                DataType::Timestamp { unit } | DataType::Duration { unit },
                _,
            ) => {
                let step = 10i64.pow(6 - precision);
                let fits = match &literal {
                    Some(Literal::Timestamp(micros) | Literal::Duration(micros)) => {
                        *unit == TimeUnit::Microsecond && micros % step == 0
                    }
                    _ => match unit {
                        TimeUnit::Millisecond => precision >= 3,
                        TimeUnit::Microsecond => precision == 6,
                    },
                };
                fits.then(|| value.clone())
            }
            _ => None,
        };
        exact.ok_or_else(|| {
            D::new(
                Code::Unsupported,
                loc,
                "cast",
                "a cast that rounds, truncates or checks a value against a type modifier is not implemented",
            )
        })
    }

    /// A NULL numeric constant (null_of's core:to_numeric of a NULL).
    fn numeric_null(&self, value: &Scalar) -> bool {
        match &self.expressions[value.id.0 as usize].kind {
            ExprKind::Call {
                operation,
                arguments,
            } if operation == Operation::ToNumeric.id() && arguments.len() == 1 => matches!(
                self.expressions[arguments[0].0 as usize].kind,
                ExprKind::Literal {
                    value: Literal::Null,
                    ..
                }
            ),
            _ => false,
        }
    }

    /// An integer or Decimal literal as the exact Decimal literal of
    /// `target`, when its value fits without rounding.
    fn decimal_literal_as(
        &mut self,
        value: &Scalar,
        target: &DataType,
        loc: i32,
    ) -> Result<Option<Scalar>> {
        let DataType::Decimal { precision, scale } = *target else {
            return Ok(None);
        };
        let (unscaled, own_scale) = match (self.literal_value(value), &value.ty.data) {
            (Some(Literal::Int32(v)), _) => (v.to_string(), 0),
            (Some(Literal::Int64(v)), _) => (v.to_string(), 0),
            (Some(Literal::Decimal(unscaled)), DataType::Decimal { scale, .. }) => {
                (unscaled, *scale)
            }
            _ => return Ok(None),
        };
        if own_scale > scale {
            return Ok(None);
        }
        let negative = unscaled.starts_with('-');
        let digits = unscaled.trim_start_matches('-');
        let rescaled = if digits == "0" {
            "0".to_owned()
        } else {
            format!("{digits}{}", "0".repeat(usize::from(scale - own_scale)))
        };
        if rescaled.len() > usize::from(precision) {
            return Ok(None);
        }
        let unscaled = if negative && rescaled != "0" {
            format!("-{rescaled}")
        } else {
            rescaled
        };
        self.literal(
            Literal::Decimal(unscaled),
            ValueType::decimal(precision, scale, false),
            loc,
        )
        .map(Some)
    }
}

/// A timestamp or interval precision as PostgreSQL takes it: negative is
/// invalid and more than 6 digits is reduced to 6.
fn seconds_precision(precision: i32) -> std::result::Result<u32, &'static str> {
    if precision < 0 {
        return Err("timestamp and interval precision must not be negative");
    }
    Ok(precision.min(MAXIMUM_SECONDS_PRECISION) as u32)
}
