// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The WINDOW operator's per-function contract: PostgreSQL 17 semantics of
//! one window function over its frame, with the exact argument and result
//! types an implementation computes.
//!
//! The native WINDOW stage admits the listed functions and argument types.

use super::*;
use cugeo_geometry_plan::{
    BoundAggregateFunction, BoundWindowKind, FrameBound, FrameOffset, FrameUnit, WindowFrame,
};

/// One window function an implementation computes for each row: `kind` over
/// the row's partition (ranking and offset functions) or its `frame`
/// (FIRST_VALUE, LAST_VALUE, aggregates), exactly as PostgreSQL 17 does,
/// except that a Float64 SUM/AVG may differ in its last bits (it is summed in
/// an unspecified association, see the stage contracts).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WindowFunctionContract {
    pub kind: BoundWindowKind,
    pub frame: WindowFrame,
    pub arguments: Vec<ValueType>,
    pub result: ValueType,
    /// The single ordering key's type, when the frame is RANGE with an
    /// offset (the offset is added to or subtracted from it).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range_key: Option<ValueType>,
}

impl WindowFunctionContract {
    /// Validate canonical signature/frame invariants, then executable support.
    /// Invariants are internal failures; absent support is a missing capability.
    ///
    /// # Errors
    /// Returns `InvalidContract` for inconsistent window signatures/contracts, or
    /// a missing-capability error for unsupported frames or operation forms.
    pub fn validate(&self) -> Result<(), CapabilityError> {
        let supported =
            validate_signature(self.kind, &self.arguments, &self.result).map_err(|detail| {
                CapabilityError::new(
                    CapabilityErrorCode::InvalidContract,
                    PlanningFailureKind::Internal,
                    "window function",
                    detail,
                )
            })?;
        let frame = self.frame;
        let rank = |bound: FrameBound| match bound {
            FrameBound::UnboundedPreceding => 0,
            FrameBound::Preceding(_) => 1,
            FrameBound::CurrentRow => 2,
            FrameBound::Following(_) => 3,
            FrameBound::UnboundedFollowing => 4,
        };
        let offsets = [frame.start.offset(), frame.end.offset()];
        let counted = |offset: &FrameOffset| matches!(offset, FrameOffset::Count(_));
        let typed = offsets.iter().flatten().all(|offset| {
            (frame.unit == FrameUnit::Range) != counted(offset)
                && (frame.unit != FrameUnit::Range
                    || self
                        .range_key
                        .as_ref()
                        .is_some_and(|key| offset.ranges_over(&key.data)))
        });
        if frame.start == FrameBound::UnboundedFollowing
            || frame.end == FrameBound::UnboundedPreceding
            || rank(frame.start) > rank(frame.end)
            || !typed
        {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidContract,
                PlanningFailureKind::Internal,
                "window frame",
                "a frame starts no later than it ends; ROWS and GROUPS offsets are counts and a RANGE offset has the type its ordering key's in_range takes",
            ));
        }
        if frame.unit == FrameUnit::Range
            && offsets.iter().any(Option::is_some)
            && self
                .range_key
                .as_ref()
                .is_some_and(|key| key.data == DataType::Numeric)
        {
            return Err(CapabilityError::missing(
                "window frame",
                "RANGE offsets over a NUMERIC ordering key have no stage implementation (Decimal keys do)",
            ));
        }
        if !supported {
            return Err(CapabilityError::missing(
                "window function",
                "the window function's argument types have no stage implementation",
            ));
        }
        Ok(())
    }
}

/// A value a window function returns as it is (LAG, LEAD, FIRST_VALUE,
/// LAST_VALUE): any scalar column type, not geometry or opaque bytes.
fn carried_value(data: &DataType) -> bool {
    matches!(
        data,
        DataType::Boolean
            | DataType::Int32
            | DataType::Int64
            | DataType::Float64
            | DataType::Decimal { .. }
            | DataType::Numeric
            | DataType::Text { .. }
            | DataType::Date
            | DataType::Timestamp { .. }
            | DataType::Duration { .. }
    )
}

fn narrow_decimal(data: &DataType) -> bool {
    matches!(data, DataType::Decimal { precision, .. } if *precision <= 18)
}

/// Validate a function's exact canonical signature and report executable support.
fn validate_signature(
    kind: BoundWindowKind,
    arguments: &[ValueType],
    result: &ValueType,
) -> Result<bool, &'static str> {
    use BoundAggregateFunction as F;
    let argument = arguments.first().map(|value| &value.data);
    let admitted = match kind {
        BoundWindowKind::RowNumber | BoundWindowKind::Rank | BoundWindowKind::DenseRank => {
            arguments.is_empty() && *result == ValueType::int64(false)
        }
        BoundWindowKind::PercentRank | BoundWindowKind::CumeDist => {
            arguments.is_empty() && *result == ValueType::float64(false)
        }
        BoundWindowKind::Ntile => {
            arguments.len() == 1
                && argument == Some(&DataType::Int32)
                && *result == ValueType::int32(true)
        }
        BoundWindowKind::Lag { .. } | BoundWindowKind::Lead { .. } => {
            (1..=2).contains(&arguments.len())
                && argument.is_some_and(|data| {
                    !matches!(data, DataType::Geometry(_) | DataType::Geography(_))
                })
                && arguments.iter().all(|value| value.data == result.data)
                && result.nullable
        }
        BoundWindowKind::FirstValue | BoundWindowKind::LastValue => {
            arguments.len() == 1
                && argument.is_some_and(|data| {
                    !matches!(data, DataType::Geometry(_) | DataType::Geography(_))
                })
                && argument == Some(&result.data)
                && result.nullable
        }
        BoundWindowKind::Aggregate { function } => {
            let value = || arguments.len() == 1 && result.nullable;
            match (function, argument) {
                (F::Count, _) => arguments.len() <= 1 && *result == ValueType::int64(false),
                (F::Sum, Some(DataType::Int32)) => value() && result.data == DataType::Int64,
                (F::Sum, Some(DataType::Int64)) => {
                    value() && *result == ValueType::decimal(38, 0, true)
                }
                (F::Sum, Some(data @ DataType::Decimal { scale, .. })) if narrow_decimal(data) => {
                    value()
                        && result.data
                            == (DataType::Decimal {
                                precision: 38,
                                scale: *scale,
                            })
                }
                // A wider Decimal sums to NUMERIC, exactly.
                (F::Sum, Some(DataType::Decimal { .. } | DataType::Numeric)) => {
                    value() && result.data == DataType::Numeric
                }
                (F::Sum | F::Average, Some(DataType::Float64)) => {
                    value() && result.data == DataType::Float64
                }
                (
                    F::Average,
                    Some(
                        DataType::Int32
                        | DataType::Int64
                        | DataType::Decimal { .. }
                        | DataType::Numeric,
                    ),
                ) => value() && result.data == DataType::Numeric,
                (F::Min | F::Max, Some(data)) => {
                    value()
                        && result.data == *data
                        && matches!(
                            data,
                            DataType::Boolean
                                | DataType::Int32
                                | DataType::Int64
                                | DataType::Float64
                                | DataType::Decimal { .. }
                                | DataType::Numeric
                                | DataType::Text { .. }
                                | DataType::Date
                                | DataType::Timestamp { .. }
                                | DataType::Duration { .. }
                        )
                }
                (F::Sum, Some(DataType::Duration { .. })) => {
                    value() && argument == Some(&result.data)
                }
                (
                    F::Average,
                    Some(DataType::Duration {
                        unit: TimeUnit::Microsecond,
                    }),
                ) => value() && argument == Some(&result.data),
                _ => false,
            }
        }
    };
    if !admitted {
        return Err("window function argument count and exact result type must match the canonical signature");
    }
    Ok(match kind {
        BoundWindowKind::Lag { .. }
        | BoundWindowKind::Lead { .. }
        | BoundWindowKind::FirstValue
        | BoundWindowKind::LastValue => argument.is_some_and(carried_value),
        BoundWindowKind::Aggregate {
            function: F::Sum | F::Average,
        } => !matches!(argument, Some(DataType::Duration { .. })),
        _ => true,
    })
}
