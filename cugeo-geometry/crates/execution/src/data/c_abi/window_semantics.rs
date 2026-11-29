// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The WINDOW operation's encoding: its references (keys, then each
//! function's CUGEO_GEOMETRY_CUDF_REF_WINDOW and argument occurrences) and its
//! CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION contract records, plus the shared kind and
//! frame code tables the validator reads back.

use super::*;
use cugeo_geometry_plan::{
    BoundAggregateFunction, BoundWindowKind, FrameBound, FrameOffset, FrameUnit, OccurrenceId,
    RelationId,
};

/// `CUGEO_GEOMETRY_CUDF_WINDOW_*` of a bound window function (COUNT without an argument
/// counts rows).
pub(super) fn window_kind_code(kind: BoundWindowKind, arguments: usize) -> u32 {
    match kind {
        BoundWindowKind::RowNumber => CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER,
        BoundWindowKind::Rank => CUGEO_GEOMETRY_CUDF_WINDOW_RANK,
        BoundWindowKind::DenseRank => CUGEO_GEOMETRY_CUDF_WINDOW_DENSE_RANK,
        BoundWindowKind::PercentRank => CUGEO_GEOMETRY_CUDF_WINDOW_PERCENT_RANK,
        BoundWindowKind::CumeDist => CUGEO_GEOMETRY_CUDF_WINDOW_CUME_DIST,
        BoundWindowKind::Ntile => CUGEO_GEOMETRY_CUDF_WINDOW_NTILE,
        BoundWindowKind::Lag { .. } => CUGEO_GEOMETRY_CUDF_WINDOW_LAG,
        BoundWindowKind::Lead { .. } => CUGEO_GEOMETRY_CUDF_WINDOW_LEAD,
        BoundWindowKind::FirstValue => CUGEO_GEOMETRY_CUDF_WINDOW_FIRST_VALUE,
        BoundWindowKind::LastValue => CUGEO_GEOMETRY_CUDF_WINDOW_LAST_VALUE,
        BoundWindowKind::Aggregate { function } => match function {
            BoundAggregateFunction::Count if arguments == 0 => {
                CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS
            }
            BoundAggregateFunction::Count => CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_VALID,
            BoundAggregateFunction::Sum => CUGEO_GEOMETRY_CUDF_WINDOW_SUM,
            BoundAggregateFunction::Average => CUGEO_GEOMETRY_CUDF_WINDOW_AVERAGE,
            BoundAggregateFunction::Min => CUGEO_GEOMETRY_CUDF_WINDOW_MIN,
            BoundAggregateFunction::Max => CUGEO_GEOMETRY_CUDF_WINDOW_MAX,
            // The capability contract admits no other window aggregate.
            BoundAggregateFunction::CollectGeometry | BoundAggregateFunction::UnionGeometry => 0,
        },
    }
}

/// `(CUGEO_GEOMETRY_CUDF_FRAME_* bound, offset slot, offset text)` of a frame bound: an
/// INTERVAL offset's microseconds in the slot and "<months> <days>" in the
/// text, a NUMERIC offset's "<coefficient>e<exponent>" in the text.
pub(super) fn frame_bound_code(bound: FrameBound) -> (u64, u64, Vec<u8>) {
    let (code, offset) = match bound {
        FrameBound::UnboundedPreceding => {
            return (CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_PRECEDING, 0, vec![])
        }
        FrameBound::Preceding(offset) => (CUGEO_GEOMETRY_CUDF_FRAME_PRECEDING, offset),
        FrameBound::CurrentRow => return (CUGEO_GEOMETRY_CUDF_FRAME_CURRENT_ROW, 0, vec![]),
        FrameBound::Following(offset) => (CUGEO_GEOMETRY_CUDF_FRAME_FOLLOWING, offset),
        FrameBound::UnboundedFollowing => {
            return (CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_FOLLOWING, 0, vec![])
        }
    };
    match offset {
        FrameOffset::Count(count) => (code, count, vec![]),
        FrameOffset::Integer(value) => (code, value as u64, vec![]),
        FrameOffset::Interval(value) => (
            code,
            value.micros as u64,
            format!("{} {}", value.months, value.days).into_bytes(),
        ),
        FrameOffset::Float64(bits) => (code, bits, vec![]),
        FrameOffset::Numeric {
            coefficient,
            exponent,
        } => (code, 0, format!("{coefficient}e{exponent}").into_bytes()),
    }
}

/// `CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_*` of a frame's offsets (0 without a RANGE offset).
pub(super) fn range_offset_code(frame: &cugeo_geometry_plan::WindowFrame) -> u32 {
    let offset = frame.start.offset().or(frame.end.offset());
    match (frame.unit, offset) {
        (FrameUnit::Range, Some(FrameOffset::Integer(_))) => {
            CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER
        }
        (FrameUnit::Range, Some(FrameOffset::Numeric { .. })) => {
            CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC
        }
        (FrameUnit::Range, Some(FrameOffset::Float64(_))) => {
            CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_FLOAT64
        }
        (FrameUnit::Range, Some(FrameOffset::Interval(_))) => {
            CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL
        }
        _ => 0,
    }
}

/// The WINDOW operation's references and its (kind, subject, input0..2).
pub(super) fn window_references(
    relation: RelationId,
    input: RelationId,
    partition: &[OccurrenceId],
    order: &[crate::planning::physical::ir::PhysicalSortKey],
    functions: &[cugeo_geometry_plan::BoundWindowFunction],
    push: &mut dyn FnMut(u32, u64, u64),
) -> (u32, u64, u64, u64, u64) {
    for key in partition {
        push(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, u64::from(key.0), 0);
    }
    for key in order {
        push(
            CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
            u64::from(key.occurrence().0),
            (u64::from(sort_direction_code(key.direction())) << 32)
                | u64::from(null_placement_code(key.nulls())),
        );
    }
    for function in functions {
        let kind = window_kind_code(function.kind, function.arguments.len());
        push(
            CUGEO_GEOMETRY_CUDF_REF_WINDOW,
            u64::from(function.output.0),
            ((function.arguments.len() as u64) << 32) | u64::from(kind),
        );
        for argument in &function.arguments {
            push(CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, u64::from(argument.0), 0);
        }
    }
    (
        CUGEO_GEOMETRY_CUDF_OP_WINDOW,
        u64::from(relation.0),
        u64::from(input.0),
        partition.len() as u64,
        order.len() as u64,
    )
}

/// One CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION per function, in function order.
pub(super) fn append_window_records(
    functions: &[crate::planning::physical::capability::WindowFunctionContract],
    out: &mut SemanticBuilder,
) {
    for (ordinal, function) in functions.iter().enumerate() {
        let (start, start_offset, start_text) = frame_bound_code(function.frame.start);
        let (end, end_offset, end_text) = frame_bound_code(function.frame.end);
        let mut args = [0; 8];
        args[0] = ordinal as u64;
        args[1] = u64::from(match function.frame.unit {
            FrameUnit::Rows => CUGEO_GEOMETRY_CUDF_FRAME_ROWS,
            FrameUnit::Range => CUGEO_GEOMETRY_CUDF_FRAME_RANGE,
            FrameUnit::Groups => CUGEO_GEOMETRY_CUDF_FRAME_GROUPS,
        }) | (u64::from(range_offset_code(&function.frame)) << 32);
        args[2] = start;
        args[3] = start_offset;
        args[4] = end;
        args[5] = end_offset;
        args[6] = match function.kind {
            BoundWindowKind::Lag { offset } | BoundWindowKind::Lead { offset } => offset,
            _ => 0,
        };
        args[7] = function.arguments.len() as u64;
        out.push(
            CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION,
            window_kind_code(function.kind, function.arguments.len()),
            args,
            &start_text,
            &end_text,
        );
    }
}

pub(super) fn sort_direction_code(direction: cugeo_geometry_plan::SortDirection) -> u32 {
    match direction {
        cugeo_geometry_plan::SortDirection::Ascending => CUGEO_GEOMETRY_CUDF_SORT_ASCENDING,
        cugeo_geometry_plan::SortDirection::Descending => CUGEO_GEOMETRY_CUDF_SORT_DESCENDING,
    }
}

pub(super) fn null_placement_code(nulls: cugeo_geometry_plan::NullPlacement) -> u32 {
    match nulls {
        cugeo_geometry_plan::NullPlacement::First => CUGEO_GEOMETRY_CUDF_NULLS_FIRST,
        cugeo_geometry_plan::NullPlacement::Last => CUGEO_GEOMETRY_CUDF_NULLS_LAST,
    }
}
