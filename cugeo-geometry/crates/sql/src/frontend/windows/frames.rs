// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Window frame clauses (`ROWS | RANGE | GROUPS BETWEEN ... AND ...`).
//!
//! Owns: translating a frame clause, as PostgreSQL 17's parse analysis does:
//! the unit, each bound, and each ROWS/GROUPS offset coerced to a bigint
//! constant (`transformFrameOffset`; RANGE offsets are `range_offsets`');
//! GROUPS needs an ORDER BY and RANGE offsets exactly one ORDER BY key
//! (windowing errors). The offset checks PostgreSQL makes when the window
//! runs (a NULL offset, a negative ROWS/GROUPS one) are
//! `FrameClause::frame`'s, so an unused named window does not raise them.
//! Does not own: window calls and specifications (`windows`) or WINDOW
//! clause resolution (`named`).
use super::*;
use crate::frontend::literals::{
    integer_input, numeric_verdict, rounded_numeral, InputVerdict, IntegerInputError,
};
use crate::frontend::scalar::{invalid_text, out_of_range_text};

// FRAMEOPTION_* (PostgreSQL parsenodes.h).
const RANGE: i32 = 0x2;
const ROWS: i32 = 0x4;
const GROUPS: i32 = 0x8;
const BETWEEN: i32 = 0x10;
const START_UNBOUNDED_PRECEDING: i32 = 0x20;
const END_UNBOUNDED_FOLLOWING: i32 = 0x100;
const START_CURRENT_ROW: i32 = 0x200;
const END_CURRENT_ROW: i32 = 0x400;
const START_OFFSET_PRECEDING: i32 = 0x800;
const END_OFFSET_PRECEDING: i32 = 0x1000;
const START_OFFSET_FOLLOWING: i32 = 0x2000;
const END_OFFSET_FOLLOWING: i32 = 0x4000;
const EXCLUSION: i32 = 0x8000 | 0x10000 | 0x20000;
/// RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, written or not.
pub(super) const DEFAULTS: i32 = RANGE | START_UNBOUNDED_PRECEDING | END_CURRENT_ROW;

/// A constant offset, NULL until the window runs: a ROWS/GROUPS bigint
/// (its sign checked when the window runs) or a typed RANGE offset.
#[derive(Clone, Copy, Debug)]
enum Offset {
    Counted(i64),
    Ranged(FrameOffset),
}

/// A bound whose offset is a constant, NULL until the window runs.
#[derive(Clone, Copy, Debug)]
enum Bound {
    Fixed(FrameBound),
    Preceding(Option<Offset>),
    Following(Option<Offset>),
}

/// A parsed frame clause.
#[derive(Clone, Copy, Debug)]
pub(super) struct FrameClause {
    unit: FrameUnit,
    start: Bound,
    end: Bound,
}

impl FrameClause {
    /// The canonical frame. PostgreSQL raises 22004 for a NULL offset and
    /// 22013 for a negative ROWS/GROUPS one when the window runs; this
    /// frontend raises them when the window is used.
    pub(super) fn frame(&self, loc: i32) -> Result<WindowFrame> {
        let bound = |bound: Bound, which: &str| -> Result<FrameBound> {
            let offset = |value: Option<Offset>| -> Result<FrameOffset> {
                let value = value.ok_or_else(|| {
                    D::new(
                        Code::InvalidAggregate,
                        loc,
                        "window frame",
                        format!("frame {which} offset must not be null"),
                    )
                })?;
                match value {
                    Offset::Ranged(offset) => Ok(offset),
                    Offset::Counted(count) => {
                        u64::try_from(count).map(FrameOffset::Count).map_err(|_| {
                            D::new(
                                Code::InvalidAggregate,
                                loc,
                                "window frame",
                                format!("frame {which} offset must not be negative"),
                            )
                        })
                    }
                }
            };
            Ok(match bound {
                Bound::Fixed(bound) => bound,
                Bound::Preceding(value) => FrameBound::Preceding(offset(value)?),
                Bound::Following(value) => FrameBound::Following(offset(value)?),
            })
        };
        Ok(WindowFrame {
            unit: self.unit,
            start: bound(self.start, "starting")?,
            end: bound(self.end, "ending")?,
        })
    }
}

impl Builder<'_> {
    /// The frame clause of `window`, whose ORDER BY keys have the types
    /// `order`.
    pub(super) fn frame_clause(
        &self,
        window: &pg::WindowDef,
        order: &[DataType],
        loc: i32,
    ) -> Result<FrameClause> {
        let order_keys = order.len();
        let options = window.frame_options;
        if options & EXCLUSION != 0 {
            return Err(D::new(
                Code::Unsupported,
                loc,
                "window frame",
                "frame EXCLUDE is not admitted",
            ));
        }
        let (unit, name) = if options & ROWS != 0 {
            (FrameUnit::Rows, "ROWS")
        } else if options & GROUPS != 0 {
            (FrameUnit::Groups, "GROUPS")
        } else if options & RANGE != 0 || options == 0 {
            (FrameUnit::Range, "RANGE")
        } else {
            return Err(D::new(Code::Unsupported, loc, "window frame", "frame unit"));
        };
        if unit == FrameUnit::Groups && order_keys == 0 {
            return Err(D::new(
                Code::InvalidAggregate,
                loc,
                "window frame",
                "GROUPS mode requires an ORDER BY clause",
            ));
        }
        let offset = |node: &Option<Box<pg::Node>>| -> Result<Option<Offset>> {
            if unit != FrameUnit::Range {
                let count = self.frame_offset(required(node)?, name)?;
                return Ok(count.map(Offset::Counted));
            }
            let [key] = order else {
                return Err(D::new(
                    Code::InvalidAggregate,
                    loc,
                    "window frame",
                    "RANGE with offset PRECEDING/FOLLOWING requires exactly one ORDER BY column",
                ));
            };
            Ok(self.range_offset(required(node)?, key)?.map(Offset::Ranged))
        };
        let start = if options & START_UNBOUNDED_PRECEDING != 0 || options == 0 {
            Bound::Fixed(FrameBound::UnboundedPreceding)
        } else if options & START_CURRENT_ROW != 0 {
            Bound::Fixed(FrameBound::CurrentRow)
        } else if options & START_OFFSET_PRECEDING != 0 {
            Bound::Preceding(offset(&window.start_offset)?)
        } else if options & START_OFFSET_FOLLOWING != 0 {
            Bound::Following(offset(&window.start_offset)?)
        } else {
            return Err(D::new(
                Code::InvalidAggregate,
                loc,
                "window frame",
                "frame start cannot be UNBOUNDED FOLLOWING",
            ));
        };
        let end = if options & END_UNBOUNDED_FOLLOWING != 0 {
            Bound::Fixed(FrameBound::UnboundedFollowing)
        } else if options & END_CURRENT_ROW != 0 || options & BETWEEN == 0 {
            // Without BETWEEN the frame ends at the current row.
            Bound::Fixed(FrameBound::CurrentRow)
        } else if options & END_OFFSET_PRECEDING != 0 {
            Bound::Preceding(offset(&window.end_offset)?)
        } else if options & END_OFFSET_FOLLOWING != 0 {
            Bound::Following(offset(&window.end_offset)?)
        } else {
            return Err(D::new(
                Code::InvalidAggregate,
                loc,
                "window frame",
                "frame end cannot be UNBOUNDED PRECEDING",
            ));
        };
        Ok(FrameClause { unit, start, end })
    }

    /// A ROWS/GROUPS offset: a constant coerced to bigint (PostgreSQL's
    /// `coerce_to_specific_type(..., INT8OID, ...)`), `None` for NULL. A
    /// variable is invalid; constant expressions other than these literals
    /// and casts, and casts with a type modifier, are not admitted.
    fn frame_offset(&self, n: &pg::Node, construct: &str) -> Result<Option<i64>> {
        self.offset_as(n, construct, Reading::Bigint, "bigint")
    }

    /// The offset constant `n` read as `reading` (an untyped literal is
    /// read as bigint, a cast's argument as the cast's type), then as a
    /// bigint. An integer literal is an int4 or, past it, an int8 and any
    /// other numeric literal a numeric; numeric rounds half away from zero
    /// to `into`, the integer type the value is next cast to (`"bigint"`
    /// or `"integer"`, which an overflow names); text reads by
    /// int8in/int4in (blanks, 0x/0o/0b, underscores) or, under a numeric
    /// cast, as a numeral.
    fn offset_as(
        &self,
        n: &pg::Node,
        construct: &str,
        reading: Reading,
        into: &'static str,
    ) -> Result<Option<i64>> {
        let loc = location(n);
        let fail = |code: Code, detail: String| D::new(code, loc, "window frame", detail);
        let not_bigint = |ty: &str| {
            fail(
                Code::TypeMismatch,
                format!("argument of {construct} must be type bigint, not type {ty}"),
            )
        };
        let gap = || unsupported(n, "only a constant integer frame offset is admitted");
        let out_of_range = |ty: &str| fail(Code::LimitExceeded, format!("{ty} out of range"));
        let value = match node(n)? {
            N::AConst(c) if c.isnull => return Ok(None),
            N::AConst(c) => match &c.val {
                Some(pg::a_const::Val::Ival(v)) => i64::from(v.ival),
                // An integer past int4 (int8 when it fits) or a numeric.
                Some(pg::a_const::Val::Fval(v)) => {
                    match (integer_input(&v.fval, 64), rounded_numeral(&v.fval)) {
                        (Ok(value), _) | (_, Some(Ok(value))) => value,
                        (_, Some(Err(()))) | (Err(IntegerInputError::Range), None) => {
                            return Err(out_of_range(into));
                        }
                        (Err(IntegerInputError::Syntax), None) => return Err(gap()),
                    }
                }
                Some(pg::a_const::Val::Sval(v)) => {
                    let text = &v.sval;
                    match reading {
                        Reading::Bigint | Reading::Integer => {
                            let (bits, ty) = match reading {
                                Reading::Integer => (32, "integer"),
                                _ => (64, "bigint"),
                            };
                            integer_input(text, bits).map_err(|error| match error {
                                IntegerInputError::Syntax => {
                                    invalid_text(loc, "window frame", ty, text)
                                }
                                IntegerInputError::Range => fail(
                                    Code::LimitExceeded,
                                    format!("value \"{text}\" is out of range for type {ty}"),
                                ),
                            })?
                        }
                        // numeric_in: a numeral, or integer text in another
                        // base; other numeric input (NaN, ...) is not admitted.
                        Reading::Numeric => {
                            match (rounded_numeral(text), integer_input(text, 64)) {
                                (Some(Ok(value)), _) | (None, Ok(value)) => value,
                                (Some(Err(())), _) | (None, Err(IntegerInputError::Range)) => {
                                    return Err(out_of_range(into));
                                }
                                (None, Err(IntegerInputError::Syntax)) => {
                                    return Err(match numeric_verdict(text) {
                                        InputVerdict::Invalid => {
                                            invalid_text(loc, "window frame", "numeric", text)
                                        }
                                        InputVerdict::OutOfRange => {
                                            out_of_range_text(loc, "window frame", "numeric", text)
                                        }
                                        InputVerdict::Accepted => gap(),
                                    });
                                }
                            }
                        }
                    }
                }
                Some(pg::a_const::Val::Boolval(_)) => return Err(not_bigint("boolean")),
                _ => return Err(gap()),
            },
            N::TypeCast(cast) => {
                if let Some(refusal) = self.cast_text_refusal(cast)? {
                    return Err(refusal);
                }
                let (target, modifier, _, _) = self.cast_target(cast)?;
                if modifier.is_some() {
                    // numeric(p, s) would round the value to its scale first.
                    return Err(unsupported(
                        n,
                        "a frame offset cast with a type modifier is not admitted",
                    ));
                }
                let (inner, into) = match target {
                    DataType::Int64 => (Reading::Bigint, "bigint"),
                    DataType::Int32 => (Reading::Integer, "integer"),
                    DataType::Numeric => (Reading::Numeric, into),
                    DataType::Boolean => return Err(not_bigint("boolean")),
                    DataType::Text { .. } => return Err(not_bigint("text")),
                    _ => return Err(gap()),
                };
                match self.offset_as(required(&cast.arg)?, construct, inner, into)? {
                    Some(value) => value,
                    None => return Ok(None),
                }
            }
            N::ColumnRef(_) => {
                return Err(fail(
                    Code::InvalidName,
                    format!("argument of {construct} must not contain variables"),
                ))
            }
            _ => return Err(gap()),
        };
        if reading == Reading::Integer && i32::try_from(value).is_err() {
            return Err(out_of_range("integer"));
        }
        Ok(Some(value))
    }
}

/// The type a frame offset constant is read as before it becomes a bigint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reading {
    Bigint,
    Integer,
    Numeric,
}
