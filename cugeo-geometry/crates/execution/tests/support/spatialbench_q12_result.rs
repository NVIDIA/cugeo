// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{data::HostColumnValues, grouped_request::GroupedHostResult};
use cugeo_geometry_plan::ValueType;

pub const CANONICAL_FIELDS: [&str; 2] = ["t_tripkey", "avg_distance_to_5_nearest"];
pub const RENAMED_FIELDS: [&str; 2] = ["isolation_score", "journey_identifier"];

#[derive(Clone, Copy, Debug)]
pub enum Layout {
    Canonical,
    Renamed,
}

impl Layout {
    fn fields(self) -> &'static [&'static str; 2] {
        match self {
            Self::Canonical => &CANONICAL_FIELDS,
            Self::Renamed => &RENAMED_FIELDS,
        }
    }

    fn semantic_ordinals(self) -> (usize, usize) {
        match self {
            Self::Canonical => (0, 1),
            Self::Renamed => (1, 0),
        }
    }

    fn expected_types(self) -> [ValueType; 2] {
        match self {
            Self::Canonical => [ValueType::int64(false), ValueType::float64(true)],
            Self::Renamed => [ValueType::float64(true), ValueType::int64(true)],
        }
    }
}

fn validity(result: &GroupedHostResult, column: usize, row: usize) -> bool {
    result.columns()[column]
        .validity()
        .is_none_or(|values| values[row] == 1)
}

fn int64_values(result: &GroupedHostResult, column: usize) -> &[i64] {
    match result.columns()[column].values() {
        HostColumnValues::Int64(values) => values,
        values => panic!("column {column} must use Int64 host storage, got {values:?}"),
    }
}

fn float64_values(result: &GroupedHostResult, column: usize) -> &[f64] {
    match result.columns()[column].values() {
        HostColumnValues::Float64(values) => values,
        values => panic!("column {column} must use Float64 host storage, got {values:?}"),
    }
}

fn assert_contract(result: &GroupedHostResult, rows: usize, layout: Layout) {
    assert_eq!(result.row_count(), u64::try_from(rows).unwrap());
    assert_eq!(result.columns().len(), 2);
    let fields = result
        .columns()
        .iter()
        .map(|column| column.field())
        .collect::<Vec<_>>();
    for (ordinal, ((field, name), value_type)) in fields
        .iter()
        .zip(layout.fields())
        .zip(layout.expected_types())
        .enumerate()
    {
        assert_eq!(field.name, *name, "Q12 result name at ordinal {ordinal}");
        assert_eq!(
            field.value_type, value_type,
            "Q12 result type at ordinal {ordinal}"
        );
    }
}

fn assert_float(actual: f64, expected_text: &str, row: usize) {
    let expected = expected_text.parse::<f64>().expect("finite Q12 float");
    assert!(
        actual.is_finite() && expected.is_finite(),
        "Q12 average must be finite at ordered row {row}"
    );
    let tolerance = 1e-12 + 1e-12 * actual.abs().max(expected.abs());
    assert!(
        (actual - expected).abs() <= tolerance,
        "Q12 average differs at ordered row {row}: actual {actual}, expected {expected_text}, tolerance {tolerance}"
    );
}

pub fn assert_local_exact(
    result: &GroupedHostResult,
    expected: &serde_json::Value,
    layout: Layout,
) {
    let rows = expected["rows"].as_array().expect("Q12 local rows");
    assert_contract(result, rows.len(), layout);
    let (key_column, average_column) = layout.semantic_ordinals();
    let keys = int64_values(result, key_column);
    let averages = float64_values(result, average_column);
    for (row, expected) in rows.iter().enumerate() {
        assert!(
            validity(result, key_column, row),
            "Q12 key must be valid at ordered row {row}"
        );
        assert!(
            validity(result, average_column, row),
            "Q12 average must be valid at ordered row {row}"
        );
        assert_eq!(
            keys[row],
            expected["t_tripkey"].as_i64().unwrap(),
            "Q12 key at ordered row {row}"
        );
        assert_float(
            averages[row],
            expected["avg_distance_to_5_nearest"]["text"]
                .as_str()
                .unwrap(),
            row,
        );
    }
}

pub fn assert_sf1(result: &GroupedHostResult, oracle_tsv: &str) {
    let lines = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(
        lines.first().copied(),
        Some("t_tripkey\tavg_distance_to_5_nearest")
    );
    assert_eq!(lines.len(), 101, "header plus all 100 Q12 SF1 rows");
    assert_contract(result, 100, Layout::Canonical);
    let keys = int64_values(result, 0);
    let averages = float64_values(result, 1);
    for (row, line) in lines[1..].iter().enumerate() {
        let expected = line.split('\t').collect::<Vec<_>>();
        assert_eq!(expected.len(), 2, "Q12 SF1 oracle columns at row {row}");
        assert!(validity(result, 0, row));
        assert!(validity(result, 1, row));
        assert_eq!(
            keys[row],
            expected[0].parse::<i64>().expect("Q12 SF1 trip key"),
            "Q12 SF1 key at ordered row {row}"
        );
        assert_float(averages[row], expected[1], row);
    }
}

/// Compare the public CLI TSV against the pinned SedonaDB 0.4.0 oracle. Keys
/// and order are exact; Q12's external-oracle Float64 contract is 1e-12.
pub fn assert_sf1_tsv(actual_tsv: &str, oracle_tsv: &str) {
    let actual = actual_tsv.lines().collect::<Vec<_>>();
    let oracle = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(actual.len(), 101, "header plus all 100 Q12 SF1 rows");
    assert_eq!(oracle.len(), 101, "complete Q12 SF1 oracle");
    assert_eq!(actual[0], CANONICAL_FIELDS.join("\t"));
    assert_eq!(oracle[0], actual[0]);
    for row in 0..100 {
        let actual = actual[row + 1].split('\t').collect::<Vec<_>>();
        let oracle = oracle[row + 1].split('\t').collect::<Vec<_>>();
        assert_eq!(actual.len(), 2, "Q12 result columns at row {row}");
        assert_eq!(oracle.len(), 2, "Q12 oracle columns at row {row}");
        assert!(actual.iter().all(|value| *value != "\\N"));
        assert_eq!(
            actual[0].parse::<i64>().expect("Q12 result trip key"),
            oracle[0].parse::<i64>().expect("Q12 oracle trip key"),
            "Q12 trip key at ordered row {row}"
        );
        assert_float(
            actual[1].parse::<f64>().expect("Q12 result average"),
            oracle[1],
            row,
        );
    }
}
