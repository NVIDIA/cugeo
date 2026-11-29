// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RANGE frame offsets (`RANGE BETWEEN <offset> PRECEDING ...`).
//!
//! Owns: reading a RANGE offset constant and coercing it as PostgreSQL 17's
//! `transformFrameOffset` does: the offset takes the type of the `in_range`
//! support function of the single ORDER BY key's type that the offset's
//! type coerces to implicitly (int4 or int8 for an int4 key, int8 for int8,
//! numeric for numeric, float8 for float8, interval for date, timestamp and
//! interval); an untyped literal is read as that type. The errors are
//! PostgreSQL's: no `in_range` for the key type, or none taking the offset's
//! type. Does not own: ROWS/GROUPS offsets and the frame clause (`frames`)
//! or the runtime offset errors (a negative or NaN RANGE offset is the
//! execution's 22013).
use super::*;
use crate::frontend::literals::{
    exact_numeral, integer_input, interval_constant, numeric_verdict, rounded_numeral,
    InputVerdict, IntegerInputError,
};
use crate::frontend::scalar::{
    float8_input, invalid_text, out_of_range_text, postgres_type, Float8InputError,
};
use cugeo_geometry_plan::CalendarInterval;

/// A constant offset as PostgreSQL types it before the `in_range` choice.
#[derive(Clone, Debug)]
enum Constant {
    /// An untyped NULL.
    Null,
    /// An untyped string literal.
    Unknown(String),
    Int4(i64),
    Int8(i64),
    /// A numeric numeral, exactly as written.
    Numeric(String),
    Float8(f64),
    Interval(CalendarInterval),
    /// A NULL of a declared type.
    TypedNull(Offset),
    /// A constant of a type no `in_range` takes (boolean, text, ...).
    Other(String),
}

/// The offset types of the `in_range` support functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Offset {
    Int4,
    Int8,
    Numeric,
    Float8,
    Interval,
}

impl Offset {
    fn name(self) -> &'static str {
        match self {
            Self::Int4 => "integer",
            Self::Int8 => "bigint",
            Self::Numeric => "numeric",
            Self::Float8 => "double precision",
            Self::Interval => "interval",
        }
    }
}

impl Constant {
    /// The type PostgreSQL names the constant by, None for an untyped one.
    fn type_name(&self) -> Option<String> {
        Some(match self {
            Self::Null | Self::Unknown(_) => return None,
            Self::Int4(_) => "integer".into(),
            Self::Int8(_) => "bigint".into(),
            Self::Numeric(_) => "numeric".into(),
            Self::Float8(_) => "double precision".into(),
            Self::Interval(_) => "interval".into(),
            Self::TypedNull(offset) => offset.name().into(),
            Self::Other(name) => name.clone(),
        })
    }

    /// Whether the constant coerces implicitly to `target`.
    fn coerces_to(&self, target: Offset) -> bool {
        use Offset as O;
        match self {
            Self::Null | Self::Unknown(_) => true,
            Self::Int4(_) => matches!(target, O::Int4 | O::Int8 | O::Numeric | O::Float8),
            Self::Int8(_) => matches!(target, O::Int8 | O::Numeric | O::Float8),
            Self::Numeric(_) => matches!(target, O::Numeric | O::Float8),
            Self::Float8(_) => target == O::Float8,
            Self::Interval(_) => target == O::Interval,
            Self::TypedNull(from) => match from {
                O::Int4 => matches!(target, O::Int4 | O::Int8 | O::Numeric | O::Float8),
                O::Int8 => matches!(target, O::Int8 | O::Numeric | O::Float8),
                O::Numeric => matches!(target, O::Numeric | O::Float8),
                O::Float8 | O::Interval => *from == target,
            },
            Self::Other(_) => false,
        }
    }

    /// The constant's own offset type, which PostgreSQL prefers.
    fn offset_type(&self) -> Option<Offset> {
        match self {
            Self::Int4(_) => Some(Offset::Int4),
            Self::Int8(_) => Some(Offset::Int8),
            Self::Numeric(_) => Some(Offset::Numeric),
            Self::Float8(_) => Some(Offset::Float8),
            Self::Interval(_) => Some(Offset::Interval),
            Self::TypedNull(offset) => Some(*offset),
            Self::Null | Self::Unknown(_) | Self::Other(_) => None,
        }
    }
}

/// The `in_range` offset types of an ORDER BY key type, the key type's own
/// first (PostgreSQL's preference for an untyped offset).
fn candidates(key: &DataType) -> &'static [Offset] {
    match key {
        DataType::Int32 => &[Offset::Int4, Offset::Int8],
        DataType::Int64 => &[Offset::Int8],
        DataType::Decimal { .. } | DataType::Numeric => &[Offset::Numeric],
        DataType::Float64 => &[Offset::Float8],
        DataType::Date | DataType::Timestamp { .. } | DataType::Duration { .. } => {
            &[Offset::Interval]
        }
        _ => &[],
    }
}

impl Builder<'_> {
    /// The RANGE offset `n` over an ORDER BY key of type `key`, `None` for
    /// NULL.
    pub(super) fn range_offset(&self, n: &pg::Node, key: &DataType) -> Result<Option<FrameOffset>> {
        let loc = location(n);
        let fail = |code: Code, detail: String| D::new(code, loc, "window frame", detail);
        let constant = self.offset_constant(n)?;
        let candidates = candidates(key);
        if candidates.is_empty() {
            return Err(fail(
                Code::TypeMismatch,
                format!(
                    "RANGE with offset PRECEDING/FOLLOWING is not supported for column type {}",
                    postgres_type(key)
                ),
            ));
        }
        let preferred = constant.offset_type().unwrap_or(candidates[0]);
        let matching: Vec<Offset> = candidates
            .iter()
            .copied()
            .filter(|offset| constant.coerces_to(*offset))
            .collect();
        let Some(&first) = matching.first() else {
            return Err(fail(
                Code::TypeMismatch,
                format!(
                    "RANGE with offset PRECEDING/FOLLOWING is not supported for column type {} and offset type {}",
                    postgres_type(key),
                    constant.type_name().unwrap_or_else(|| "unknown".into())
                ),
            ));
        };
        let selected = if matching.contains(&preferred) {
            preferred
        } else {
            first
        };
        self.coerce_offset(&constant, selected, loc)
    }

    /// `constant` as an offset of type `target`.
    fn coerce_offset(
        &self,
        constant: &Constant,
        target: Offset,
        loc: i32,
    ) -> Result<Option<FrameOffset>> {
        let fail = |code: Code, detail: String| D::new(code, loc, "window frame", detail);
        let syntax = |text: &str| invalid_text(loc, "window frame", target.name(), text);
        Ok(Some(match (constant, target) {
            (Constant::Null | Constant::TypedNull(_), _) => return Ok(None),
            (Constant::Unknown(text), Offset::Int4 | Offset::Int8) => {
                let bits = if target == Offset::Int4 { 32 } else { 64 };
                FrameOffset::Integer(integer_input(text, bits).map_err(|error| match error {
                    IntegerInputError::Syntax => syntax(text),
                    IntegerInputError::Range => fail(
                        Code::LimitExceeded,
                        format!(
                            "value \"{text}\" is out of range for type {}",
                            target.name()
                        ),
                    ),
                })?)
            }
            (Constant::Int4(value) | Constant::Int8(value), Offset::Int4 | Offset::Int8) => {
                FrameOffset::Integer(*value)
            }
            (Constant::Unknown(text) | Constant::Numeric(text), Offset::Numeric) => {
                exact_offset(text).map_err(|refusal| match refusal {
                    OffsetRefusal::Unadmitted(detail) => {
                        D::new(Code::Unsupported, loc, "window frame", detail)
                    }
                    OffsetRefusal::Invalid => syntax(text),
                    OffsetRefusal::OutOfRange => {
                        out_of_range_text(loc, "window frame", target.name(), text)
                    }
                })?
            }
            (Constant::Int4(value) | Constant::Int8(value), Offset::Numeric) => {
                FrameOffset::Numeric {
                    coefficient: i128::from(*value),
                    exponent: 0,
                }
            }
            (Constant::Unknown(text), Offset::Float8) => {
                let value = float8_input(text, true).map_err(|error| match error {
                    Float8InputError::Syntax => syntax(text),
                    other => other.diagnostic(text, loc),
                })?;
                FrameOffset::Float64(value.to_bits())
            }
            (Constant::Numeric(text), Offset::Float8) => {
                let value =
                    float8_input(text, false).map_err(|error| error.diagnostic(text, loc))?;
                FrameOffset::Float64(value.to_bits())
            }
            (Constant::Int4(value) | Constant::Int8(value), Offset::Float8) => {
                FrameOffset::Float64((*value as f64).to_bits())
            }
            (Constant::Float8(value), Offset::Float8) => FrameOffset::Float64(value.to_bits()),
            (Constant::Unknown(text), Offset::Interval) => FrameOffset::Interval(
                interval_constant(text)
                    .map_err(|detail| D::new(Code::Unsupported, loc, "interval literal", detail))?,
            ),
            (Constant::Interval(value), Offset::Interval) => FrameOffset::Interval(*value),
            _ => return Err(fail(Code::TypeMismatch, "RANGE offset coercion".into())),
        }))
    }

    /// The offset constant `n`: a literal, or casts of one. A variable is
    /// invalid; other expressions are not admitted.
    fn offset_constant(&self, n: &pg::Node) -> Result<Constant> {
        let loc = location(n);
        let gap = || unsupported(n, "only a constant RANGE frame offset is admitted");
        Ok(match node(n)? {
            N::AConst(c) if c.isnull => Constant::Null,
            N::AConst(c) => match &c.val {
                Some(pg::a_const::Val::Ival(v)) => Constant::Int4(i64::from(v.ival)),
                // An integer past int4 is an int8 when it fits, else numeric.
                Some(pg::a_const::Val::Fval(v)) => match integer_input(&v.fval, 64) {
                    Ok(value) => Constant::Int8(value),
                    Err(_) => Constant::Numeric(v.fval.clone()),
                },
                Some(pg::a_const::Val::Sval(v)) => Constant::Unknown(v.sval.clone()),
                Some(pg::a_const::Val::Boolval(_)) => Constant::Other("boolean".into()),
                _ => return Err(gap()),
            },
            N::TypeCast(cast) => {
                if let Some(refusal) = self.cast_text_refusal(cast)? {
                    return Err(refusal);
                }
                let (target, modifier, _, _) = self.cast_target(cast)?;
                if modifier.is_some() {
                    return Err(unsupported(
                        n,
                        "a frame offset cast with a type modifier is not admitted",
                    ));
                }
                let inner = self.offset_constant(required(&cast.arg)?)?;
                cast_constant(inner, &target, loc)?
            }
            N::ColumnRef(_) => {
                return Err(D::new(
                    Code::InvalidName,
                    loc,
                    "window frame",
                    "argument of RANGE must not contain variables",
                ))
            }
            _ => return Err(gap()),
        })
    }
}

/// `inner::target`, as PostgreSQL's explicit casts between these types.
fn cast_constant(inner: Constant, target: &DataType, loc: i32) -> Result<Constant> {
    let fail = |code: Code, detail: String| D::new(code, loc, "window frame", detail);
    let gap = |detail: &str| D::new(Code::Unsupported, loc, "window frame", detail.to_owned());
    let integer = |value: i64, bits: u32| -> Result<Constant> {
        if bits == 32 {
            i32::try_from(value)
                .map(|_| Constant::Int4(value))
                .map_err(|_| fail(Code::LimitExceeded, "integer out of range".into()))
        } else {
            Ok(Constant::Int8(value))
        }
    };
    let typed_null = |offset: Offset| Ok(Constant::TypedNull(offset));
    match target {
        DataType::Int32 | DataType::Int64 => {
            let (bits, offset, name) = match target {
                DataType::Int32 => (32, Offset::Int4, "integer"),
                _ => (64, Offset::Int8, "bigint"),
            };
            match inner {
                Constant::Null | Constant::TypedNull(_) => typed_null(offset),
                Constant::Unknown(text) => match integer_input(&text, bits) {
                    Ok(value) => integer(value, bits),
                    Err(IntegerInputError::Syntax) => {
                        Err(invalid_text(loc, "window frame", name, &text))
                    }
                    Err(IntegerInputError::Range) => Err(fail(
                        Code::LimitExceeded,
                        format!("value \"{text}\" is out of range for type {name}"),
                    )),
                },
                Constant::Int4(value) | Constant::Int8(value) => integer(value, bits),
                Constant::Numeric(text) => match rounded_numeral(&text) {
                    Some(Ok(value)) => integer(value, bits),
                    Some(Err(())) => Err(fail(Code::LimitExceeded, format!("{name} out of range"))),
                    None => Err(gap("only a finite numeric frame offset is admitted")),
                },
                Constant::Float8(_) => Err(gap(
                    "a float8 cast to an integer frame offset is not admitted",
                )),
                other => Err(cannot_cast(&other, name, loc)),
            }
        }
        DataType::Numeric => match inner {
            Constant::Null | Constant::TypedNull(_) => typed_null(Offset::Numeric),
            Constant::Unknown(text) | Constant::Numeric(text) => Ok(Constant::Numeric(text)),
            Constant::Int4(value) | Constant::Int8(value) => {
                Ok(Constant::Numeric(value.to_string()))
            }
            Constant::Float8(_) => Err(gap(
                "a float8 cast to a numeric frame offset is not admitted",
            )),
            other => Err(cannot_cast(&other, "numeric", loc)),
        },
        DataType::Float64 => match inner {
            Constant::Null | Constant::TypedNull(_) => typed_null(Offset::Float8),
            ref constant @ (Constant::Unknown(ref text) | Constant::Numeric(ref text)) => {
                float8_input(text, matches!(constant, Constant::Unknown(_)))
                    .map(Constant::Float8)
                    .map_err(|error| match error {
                        Float8InputError::Unadmitted(_, detail) => gap(detail),
                        other => other.diagnostic(text, loc),
                    })
            }
            Constant::Int4(value) | Constant::Int8(value) => Ok(Constant::Float8(value as f64)),
            Constant::Float8(value) => Ok(Constant::Float8(value)),
            other => Err(cannot_cast(&other, "double precision", loc)),
        },
        DataType::Duration { .. } => match inner {
            Constant::Null | Constant::TypedNull(_) => typed_null(Offset::Interval),
            Constant::Unknown(text) => interval_constant(&text)
                .map(Constant::Interval)
                .map_err(|detail| D::new(Code::Unsupported, loc, "interval literal", detail)),
            Constant::Interval(value) => Ok(Constant::Interval(value)),
            other => Err(cannot_cast(&other, "interval", loc)),
        },
        // A constant of a type no in_range takes: the coercion error names it.
        other => Ok(Constant::Other(postgres_type(other))),
    }
}

/// PostgreSQL's 42846 for a cast between unrelated types.
fn cannot_cast(from: &Constant, to: &str, loc: i32) -> D {
    D::new(
        Code::TypeMismatch,
        loc,
        "window frame",
        format!(
            "cannot cast type {} to {to}",
            from.type_name().unwrap_or_else(|| "unknown".into())
        ),
    )
}

/// Why `numeric_in` text is no exact numeric frame offset.
enum OffsetRefusal {
    /// `numeric_in` raises invalid input syntax (22P02).
    Invalid,
    /// `numeric_in` raises a value out of range (22003).
    OutOfRange,
    /// A value outside the admitted subset.
    Unadmitted(&'static str),
}

/// A numeric offset written as `text` (numeric_in), exactly; values not
/// admitted are NaN, infinities, other bases, exponents past 1000 and more
/// than 38 significant digits.
fn exact_offset(text: &str) -> std::result::Result<FrameOffset, OffsetRefusal> {
    let Some((negative, digits, mut exponent)) = exact_numeral(text) else {
        return Err(match numeric_verdict(text) {
            InputVerdict::Invalid => OffsetRefusal::Invalid,
            InputVerdict::OutOfRange => OffsetRefusal::OutOfRange,
            InputVerdict::Accepted => OffsetRefusal::Unadmitted(
                "NaN and infinite numeric frame offsets, other bases and exponents past 1000 are not admitted",
            ),
        });
    };
    let significant = digits.trim_end_matches('0');
    exponent += (digits.len() - significant.len()) as i64;
    if significant.is_empty() {
        return Ok(FrameOffset::Numeric {
            coefficient: 0,
            exponent: 0,
        });
    }
    if significant.len() > 38 {
        return Err(OffsetRefusal::Unadmitted(
            "a numeric frame offset of more than 38 significant digits is not admitted",
        ));
    }
    let magnitude: i128 = significant.parse().expect("at most 38 digits");
    Ok(FrameOffset::Numeric {
        coefficient: if negative { -magnitude } else { magnitude },
        exponent: i32::try_from(exponent).expect("numeric exponents are bounded"),
    })
}
