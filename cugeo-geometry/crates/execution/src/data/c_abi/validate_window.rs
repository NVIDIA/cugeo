// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The descriptor checks of the WINDOW operation: its reference
//! layout, its value shape, and its CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION records
//! (each alone, and against the operation's references and output values).
//! The native validator (program_validation_records.cpp) is authoritative;
//! this mirror refuses the same descriptors before they cross the ABI.

use super::*;

/// The functions of a WINDOW's references: (kind, argument count) each, or
/// None when the references are not partition keys, ordering keys and then
/// CUGEO_GEOMETRY_CUDF_REF_WINDOW functions each followed by its argument occurrences.
pub(super) fn window_functions(
    operation: &CugeoGeometryCudfProgramOperation,
    references: &[CugeoGeometryCudfProgramReference],
) -> Option<Vec<(u32, usize)>> {
    let partition = usize::try_from(operation.input1).ok()?;
    let order = usize::try_from(operation.input2).ok()?;
    let keys = partition.checked_add(order)?;
    if references.len() < keys {
        return None;
    }
    let partition_valid = references[..partition]
        .iter()
        .all(|r| r.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE && r.auxiliary == 0);
    let order_valid = references[partition..keys].iter().all(|r| {
        let direction = (r.auxiliary >> 32) as u32;
        let nulls = r.auxiliary as u32;
        r.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE
            && matches!(
                direction,
                CUGEO_GEOMETRY_CUDF_SORT_ASCENDING | CUGEO_GEOMETRY_CUDF_SORT_DESCENDING
            )
            && matches!(
                nulls,
                CUGEO_GEOMETRY_CUDF_NULLS_FIRST | CUGEO_GEOMETRY_CUDF_NULLS_LAST
            )
    });
    let unique_order = references[partition..keys]
        .iter()
        .map(|r| r.id)
        .collect::<BTreeSet<_>>()
        .len()
        == order;
    if !partition_valid || !order_valid || !unique_order {
        return None;
    }
    let mut functions = Vec::new();
    let mut outputs = BTreeSet::new();
    let mut cursor = keys;
    while cursor < references.len() {
        let function = &references[cursor];
        let kind = function.auxiliary as u32;
        let arguments = (function.auxiliary >> 32) as usize;
        if function.kind != CUGEO_GEOMETRY_CUDF_REF_WINDOW
            || !(CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER..=CUGEO_GEOMETRY_CUDF_WINDOW_MAX)
                .contains(&kind)
            || arguments > 2
            || function.id == 0
            || function.id > u64::from(u32::MAX)
            || !outputs.insert(function.id)
        {
            return None;
        }
        cursor += 1;
        let end = cursor.checked_add(arguments)?;
        if references.len() < end
            || references[cursor..end]
                .iter()
                .any(|r| r.kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE || r.auxiliary != 0)
        {
            return None;
        }
        cursor = end;
        functions.push((kind, arguments));
    }
    (!functions.is_empty()).then_some(functions)
}

/// The argument counts each kind takes.
fn arguments_admitted(kind: u32, arguments: usize) -> bool {
    match kind {
        CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER
        | CUGEO_GEOMETRY_CUDF_WINDOW_RANK
        | CUGEO_GEOMETRY_CUDF_WINDOW_DENSE_RANK
        | CUGEO_GEOMETRY_CUDF_WINDOW_PERCENT_RANK
        | CUGEO_GEOMETRY_CUDF_WINDOW_CUME_DIST
        | CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS => arguments == 0,
        CUGEO_GEOMETRY_CUDF_WINDOW_LAG | CUGEO_GEOMETRY_CUDF_WINDOW_LEAD => {
            (1..=2).contains(&arguments)
        }
        _ => arguments == 1,
    }
}

/// One CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION alone: a kind, a frame whose start does
/// not follow its end, offsets only on offset bounds (ROWS/GROUPS counts at
/// most i64::MAX; a RANGE offset type exactly when a RANGE bound has an
/// offset, NUMERIC offsets as text), and a LAG/LEAD offset only on those
/// kinds.
pub(super) fn window_record_valid(
    record: &CugeoGeometryCudfSemanticRecord,
    text0: &[u8],
    text1: &[u8],
) -> bool {
    let rank = |bound: u64| match bound {
        CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_PRECEDING => Some(0),
        CUGEO_GEOMETRY_CUDF_FRAME_PRECEDING => Some(1),
        CUGEO_GEOMETRY_CUDF_FRAME_CURRENT_ROW => Some(2),
        CUGEO_GEOMETRY_CUDF_FRAME_FOLLOWING => Some(3),
        CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_FOLLOWING => Some(4),
        _ => None,
    };
    let offset_bound = |bound: u64| {
        bound == CUGEO_GEOMETRY_CUDF_FRAME_PRECEDING || bound == CUGEO_GEOMETRY_CUDF_FRAME_FOLLOWING
    };
    let [_, unit_word, start, start_offset, end, end_offset, offset, arguments] = record.arguments;
    let (Some(start_rank), Some(end_rank)) = (rank(start), rank(end)) else {
        return false;
    };
    let unit = unit_word & 0xffff_ffff;
    let range_type = (unit_word >> 32) as u32;
    let range = unit == u64::from(CUGEO_GEOMETRY_CUDF_FRAME_RANGE);
    let has_offset = offset_bound(start) || offset_bound(end);
    let types_valid = if range && has_offset {
        (CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER..=CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL)
            .contains(&range_type)
    } else {
        range_type == 0
    };
    let numeric = range_type == CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC;
    let interval = range && range_type == CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL;
    let bound_valid = |bound: u64, slot: u64, text: &[u8]| {
        if !offset_bound(bound) {
            return slot == 0 && text.is_empty();
        }
        if numeric {
            return slot == 0 && numeric_offset_text(text);
        }
        if interval {
            return interval_offset_text(text);
        }
        text.is_empty() && (range || slot <= i64::MAX as u64)
    };
    (CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER..=CUGEO_GEOMETRY_CUDF_WINDOW_MAX).contains(&record.tag)
        && (range
            || unit == u64::from(CUGEO_GEOMETRY_CUDF_FRAME_ROWS)
            || unit == u64::from(CUGEO_GEOMETRY_CUDF_FRAME_GROUPS))
        && start_rank != 4
        && end_rank != 0
        && start_rank <= end_rank
        && types_valid
        && bound_valid(start, start_offset, text0)
        && bound_valid(end, end_offset, text1)
        && (matches!(
            record.tag,
            CUGEO_GEOMETRY_CUDF_WINDOW_LAG | CUGEO_GEOMETRY_CUDF_WINDOW_LEAD
        ) || offset == 0)
        && usize::try_from(arguments).is_ok_and(|count| arguments_admitted(record.tag, count))
}

/// A NUMERIC RANGE offset's text: `[-]<coefficient>e<exponent>`, the
/// coefficient 1 to 38 digits without leading zeros (or `0`), the exponent
/// a signed int32 in decimal.
fn numeric_offset_text(text: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(text) else {
        return false;
    };
    let Some((coefficient, exponent)) = text.split_once('e') else {
        return false;
    };
    let digits = coefficient.strip_prefix('-').unwrap_or(coefficient);
    let exponent_digits = exponent.strip_prefix('-').unwrap_or(exponent);
    (1..=38).contains(&digits.len())
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits == "0" || !digits.starts_with('0'))
        && !exponent_digits.is_empty()
        && exponent_digits.bytes().all(|b| b.is_ascii_digit())
        && exponent.parse::<i32>().is_ok()
}

/// An INTERVAL RANGE offset's text: `<months> <days>`, two int32s in
/// decimal, each `0` or an optional `-` and digits without a leading zero,
/// separated by one space.
fn interval_offset_text(text: &[u8]) -> bool {
    let field = |field: &str| {
        let digits = field.strip_prefix('-').unwrap_or(field);
        !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && (digits == "0" || !digits.starts_with('0'))
            && field != "-0"
            && field.parse::<i32>().is_ok()
    };
    std::str::from_utf8(text)
        .ok()
        .and_then(|text| text.split_once(' '))
        .is_some_and(|(months, days)| field(months) && field(days))
}

/// The WINDOW value shape and record tail: inputs are the input fields,
/// the keys and the arguments; outputs the input fields then one value per
/// function; one record per function agreeing with its reference, with the
/// result types the ranking functions fix.
pub(super) fn window_tail_valid(
    operation: &CugeoGeometryCudfProgramOperation,
    references: &[CugeoGeometryCudfProgramReference],
    input_values: &[CugeoGeometryCudfSemanticRecord],
    output_values: &[CugeoGeometryCudfSemanticRecord],
    tail: &[CugeoGeometryCudfSemanticRecord],
) -> bool {
    let Some(functions) = window_functions(operation, references) else {
        return false;
    };
    let occurrences = references
        .iter()
        .filter(|r| r.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE)
        .count();
    let Some(carried) = output_values.len().checked_sub(functions.len()) else {
        return false;
    };
    if input_values.len() != carried + occurrences
        || tail.len() != functions.len()
        || input_values[..carried]
            .iter()
            .zip(&output_values[..carried])
            .any(|(input, output)| !value_contract_equal(input, output))
    {
        return false;
    }
    tail.iter()
        .zip(&functions)
        .zip(&output_values[carried..])
        .enumerate()
        .all(|(ordinal, ((record, (kind, arguments)), output))| {
            let logical = u32::try_from(output.arguments[1]).unwrap_or(0);
            let nullable = output.arguments[2] == 1;
            let typed = match *kind {
                CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER
                | CUGEO_GEOMETRY_CUDF_WINDOW_RANK
                | CUGEO_GEOMETRY_CUDF_WINDOW_DENSE_RANK
                | CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS
                | CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_VALID => {
                    logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && !nullable
                }
                CUGEO_GEOMETRY_CUDF_WINDOW_PERCENT_RANK | CUGEO_GEOMETRY_CUDF_WINDOW_CUME_DIST => {
                    logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && !nullable
                }
                CUGEO_GEOMETRY_CUDF_WINDOW_NTILE => {
                    logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && nullable
                }
                _ => nullable,
            };
            record.kind == CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION
                && record.arguments[0] == ordinal as u64
                && record.tag == *kind
                && record.arguments[7] == *arguments as u64
                && typed
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(
        unit: u64,
        start: u64,
        start_offset: u64,
        end: u64,
        end_offset: u64,
    ) -> CugeoGeometryCudfSemanticRecord {
        CugeoGeometryCudfSemanticRecord {
            struct_size: 0,

            kind: CUGEO_GEOMETRY_CUDF_RECORD_WINDOW_FUNCTION,
            tag: CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS,
            flags: 0,
            arguments: [0, unit, start, start_offset, end, end_offset, 0, 0],
            text0: CugeoGeometryCudfBytes {
                data: std::ptr::null(),
                size: 0,
            },
            text1: CugeoGeometryCudfBytes {
                data: std::ptr::null(),
                size: 0,
            },
            ..CugeoGeometryCudfSemanticRecord::new()
        }
    }

    fn typed(unit: u32, range: u32) -> u64 {
        u64::from(unit) | (u64::from(range) << 32)
    }

    const P: u64 = CUGEO_GEOMETRY_CUDF_FRAME_PRECEDING;
    const F: u64 = CUGEO_GEOMETRY_CUDF_FRAME_FOLLOWING;
    const CR: u64 = CUGEO_GEOMETRY_CUDF_FRAME_CURRENT_ROW;

    #[test]
    fn range_offsets_carry_their_type_exactly_when_a_bound_has_one() {
        let range = |kind| typed(CUGEO_GEOMETRY_CUDF_FRAME_RANGE, kind);
        let valid = |r: &CugeoGeometryCudfSemanticRecord, t0: &[u8], t1: &[u8]| {
            window_record_valid(r, t0, t1)
        };
        // Integer, float and interval offsets are argument words, any bits.
        assert!(valid(
            &record(
                range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER),
                P,
                u64::MAX,
                F,
                2
            ),
            b"",
            b""
        ));
        assert!(valid(
            &record(
                range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_FLOAT64),
                P,
                f64::NAN.to_bits(),
                CR,
                0
            ),
            b"",
            b""
        ));
        // Interval offsets: microseconds in the word (any bits), months
        // and days as text.
        assert!(valid(
            &record(
                range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL),
                CR,
                0,
                F,
                u64::MAX
            ),
            b"",
            b"1 -40"
        ));
        assert!(valid(
            &record(range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL), P, 7, F, 0),
            b"-2147483648 2147483647",
            b"0 0"
        ));
        for bad in [
            &b""[..],
            b"0",
            b"0  0",
            b"+1 0",
            b"01 0",
            b"-0 0",
            b"1 x",
            b"2147483648 0",
            b"0 0 ",
        ] {
            assert!(!valid(
                &record(
                    range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL),
                    CR,
                    0,
                    F,
                    7
                ),
                b"",
                bad
            ));
        }
        assert!(!valid(
            &record(
                range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL),
                CR,
                0,
                F,
                7
            ),
            b"0 0",
            b"0 0"
        ));
        // NUMERIC offsets are text, their words zero.
        assert!(valid(
            &record(range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC), P, 0, F, 0),
            b"15e-1",
            b"-0e0"
        ));
        assert!(!valid(
            &record(range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC), P, 1, F, 0),
            b"15e-1",
            b"1e0"
        ));
        assert!(!valid(
            &record(range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC), P, 0, CR, 0),
            b"015e-1",
            b""
        ));
        assert!(!valid(
            &record(range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC), P, 0, CR, 0),
            b"1e99999999999",
            b""
        ));
        assert!(!valid(
            &record(range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC), P, 0, CR, 0),
            b"1e0",
            b"1e0"
        ));
        // No type without an offset bound; none on ROWS/GROUPS; an unknown type.
        assert!(!valid(
            &record(
                range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER),
                CR,
                0,
                CR,
                0
            ),
            b"",
            b""
        ));
        assert!(!valid(&record(range(0), P, 1, CR, 0), b"", b""));
        assert!(!valid(
            &record(
                range(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL + 1),
                P,
                1,
                CR,
                0
            ),
            b"",
            b""
        ));
        assert!(!valid(
            &record(
                typed(
                    CUGEO_GEOMETRY_CUDF_FRAME_ROWS,
                    CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER
                ),
                P,
                1,
                CR,
                0
            ),
            b"",
            b""
        ));
        // ROWS/GROUPS counts stay at most i64::MAX and carry no text.
        assert!(valid(
            &record(
                typed(CUGEO_GEOMETRY_CUDF_FRAME_GROUPS, 0),
                P,
                i64::MAX as u64,
                CR,
                0
            ),
            b"",
            b""
        ));
        assert!(!valid(
            &record(typed(CUGEO_GEOMETRY_CUDF_FRAME_ROWS, 0), P, 1 << 63, CR, 0),
            b"",
            b""
        ));
        assert!(!valid(
            &record(typed(CUGEO_GEOMETRY_CUDF_FRAME_ROWS, 0), P, 1, CR, 0),
            b"1e0",
            b""
        ));
    }
}
