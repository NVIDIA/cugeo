// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code)] // Each test binary that declares this module uses a subset.

use cugeo_geometry_execution::{data::HostColumnValues, grouped_request::GroupedHostResult};
use cugeo_geometry_plan::{TimeUnit, ValueType};
use std::cmp::Ordering;

use crate::postgres_datetime;

pub const CANONICAL_FIELDS: [&str; 5] = [
    "c_custkey",
    "customer_name",
    "pickup_month",
    "monthly_travel_hull_area",
    "dropoff_count",
];
pub const RENAMED_FIELDS: [&str; 5] = [
    "geographic_spread",
    "ride_total",
    "account_label",
    "month_bucket",
    "account_id",
];
pub type SemanticRow = (i64, String, Option<i64>, Option<u64>, i64);

fn sql_order(left: &SemanticRow, right: &SemanticRow) -> Ordering {
    let area = match (left.3, right.3) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(left), Some(right)) => f64::from_bits(right).total_cmp(&f64::from_bits(left)),
    };
    area.then_with(|| left.0.cmp(&right.0))
        .then_with(|| match (left.2, right.2) {
            (Some(left), Some(right)) => left.cmp(&right),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        })
}

fn assert_partial_order_and_bag(
    actual: &[SemanticRow],
    expected: &[SemanticRow],
) -> Vec<SemanticRow> {
    assert_eq!(actual.len(), expected.len());
    for (row, pair) in actual.windows(2).enumerate() {
        assert_ne!(
            sql_order(&pair[0], &pair[1]),
            Ordering::Greater,
            "Q5 SQL order decreased between rows {row} and {}",
            row + 1
        );
    }
    let deterministic = |left: &SemanticRow, right: &SemanticRow| {
        sql_order(left, right)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.4.cmp(&right.4))
    };
    let mut actual = actual.to_vec();
    let mut expected = expected.to_vec();
    actual.sort_by(deterministic);
    expected.sort_by(deterministic);
    assert_eq!(actual, expected, "Q5 exact typed result bag");
    actual
}

#[derive(Clone, Copy, Debug)]
pub enum Layout {
    Canonical,
    Renamed,
}

impl Layout {
    fn fields(self) -> &'static [&'static str; 5] {
        match self {
            Self::Canonical => &CANONICAL_FIELDS,
            Self::Renamed => &RENAMED_FIELDS,
        }
    }

    /// Result ordinals for key, name, month, hull area, and count.
    fn semantic_ordinals(self) -> [usize; 5] {
        match self {
            Self::Canonical => [0, 1, 2, 3, 4],
            Self::Renamed => [4, 2, 3, 0, 1],
        }
    }

    fn schema_key(self) -> &'static str {
        match self {
            Self::Canonical => "canonical",
            Self::Renamed => "renamed",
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

fn text_values(result: &GroupedHostResult, column: usize) -> &[String] {
    match result.columns()[column].values() {
        HostColumnValues::Text(values) => values,
        values => panic!("column {column} must use Text host storage, got {values:?}"),
    }
}

fn float64_values(result: &GroupedHostResult, column: usize) -> &[f64] {
    match result.columns()[column].values() {
        HostColumnValues::Float64(values) => values,
        values => panic!("column {column} must use Float64 host storage, got {values:?}"),
    }
}

fn expected_type(value: &serde_json::Value) -> ValueType {
    let nullable = value["nullable"].as_bool().expect("schema nullable");
    match value["type"].as_str().expect("schema type") {
        "int64" => ValueType::int64(nullable),
        "text" => ValueType::text(nullable),
        "timestamp[us]" => ValueType::timestamp(TimeUnit::Microsecond, nullable),
        "float64" => ValueType::float64(nullable),
        value => panic!("unexpected Q5 oracle type {value}"),
    }
}

/// Compare one complete local result using semantic roles so the reordered
/// renamed result proves that output ordinals and names do not select runtime.
pub fn assert_local_exact(
    result: &GroupedHostResult,
    expected: &serde_json::Value,
    layout: Layout,
) -> Vec<SemanticRow> {
    let rows = expected["rows"].as_array().expect("local rows");
    assert_eq!(result.row_count(), u64::try_from(rows.len()).unwrap());
    assert_eq!(result.columns().len(), 5);
    let schema = expected["result_schema"][layout.schema_key()]
        .as_array()
        .expect("local result schema");
    for (ordinal, ((column, oracle), name)) in result
        .columns()
        .iter()
        .zip(schema)
        .zip(layout.fields())
        .enumerate()
    {
        assert_eq!(
            column.field().name,
            *name,
            "field name at ordinal {ordinal}"
        );
        assert_eq!(oracle["name"], *name);
        assert_eq!(column.field().value_type, expected_type(oracle));
    }

    let [key_column, name_column, month_column, area_column, count_column] =
        layout.semantic_ordinals();
    let keys = int64_values(result, key_column);
    let names = text_values(result, name_column);
    let months = int64_values(result, month_column);
    let areas = float64_values(result, area_column);
    let counts = int64_values(result, count_column);
    let mut actual = Vec::with_capacity(rows.len());
    let mut oracle_rows = Vec::with_capacity(rows.len());
    for (row, oracle) in rows.iter().enumerate() {
        assert!(validity(result, key_column, row));
        assert!(validity(result, name_column, row));
        assert!(validity(result, count_column, row));
        let expected_key = oracle["c_custkey"].as_i64().unwrap();
        let expected_name = oracle["customer_name"].as_str().unwrap();
        let expected_count = oracle["dropoff_count"].as_i64().unwrap();
        let expected_month = oracle["pickup_month"]["unix_epoch_microseconds"].as_i64();
        let expected_area = oracle["monthly_travel_hull_area"]["ieee754_bits"]
            .as_str()
            .map(|bits| u64::from_str_radix(bits, 16).unwrap());
        let actual_month = validity(result, month_column, row).then_some(months[row]);
        let actual_area = validity(result, area_column, row).then(|| {
            assert!(areas[row].is_finite(), "finite hull area at row {row}");
            areas[row].to_bits()
        });
        actual.push((
            keys[row],
            names[row].clone(),
            actual_month,
            actual_area,
            counts[row],
        ));
        oracle_rows.push((
            expected_key,
            expected_name.to_owned(),
            expected_month,
            expected_area,
            expected_count,
        ));
    }
    assert_partial_order_and_bag(&actual, &oracle_rows)
}

/// Compare captured hull areas within 2B (contracts/grouped-point-hull-area.md).
/// At most `points` hull vertices gives h <= points + 1. For longitude/latitude,
/// W <= 360 and the sum of edge |dx| + |dy| is at most 2 (360 + 180).
fn hull_area_within(actual: f64, expected: f64, points: i64) -> bool {
    let u = f64::EPSILON / 2.0;
    let eta = f64::from_bits(1);
    let h = points as f64 + 1.0;
    let gamma = (h + 4.0) * u / (1.0 - (h + 4.0) * u);
    let bound = gamma * 360.0 * 1080.0 + h * eta + 2.0 * u * expected.abs() + eta;
    (actual - expected).abs() <= 2.0 * bound * (1.0 + 1e-9)
}

/// Compare all 100 SF1 rows. The preserved oracle stores ISO timestamps and
/// shortest-round-trip float lexemes; the product uses timestamp microseconds
/// and binary64; areas compare within 2B (`hull_area_within`), every other
/// value exactly after typed parsing.
pub fn assert_sf1(result: &GroupedHostResult, oracle_tsv: &str) {
    assert_eq!(result.row_count(), 100);
    let fields = result
        .columns()
        .iter()
        .map(|column| column.field())
        .collect::<Vec<_>>();
    assert_eq!(fields.len(), 5);
    assert_eq!(fields[0].name, CANONICAL_FIELDS[0]);
    assert_eq!(fields[0].value_type, ValueType::int64(false));
    assert_eq!(fields[1].name, CANONICAL_FIELDS[1]);
    assert_eq!(fields[1].value_type, ValueType::text(false));
    assert_eq!(fields[2].name, CANONICAL_FIELDS[2]);
    assert_eq!(
        fields[2].value_type,
        ValueType::timestamp(TimeUnit::Microsecond, false)
    );
    assert_eq!(fields[3].name, CANONICAL_FIELDS[3]);
    assert_eq!(fields[3].value_type, ValueType::float64(true));
    assert_eq!(fields[4].name, CANONICAL_FIELDS[4]);
    assert_eq!(fields[4].value_type, ValueType::int64(false));
    assert!(result.columns().iter().all(|column| column
        .validity()
        .is_none_or(|values| values.iter().all(|value| *value == 1))));

    let keys = int64_values(result, 0);
    let names = text_values(result, 1);
    let months = int64_values(result, 2);
    let areas = float64_values(result, 3);
    let counts = int64_values(result, 4);
    let lines = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 101);
    assert_eq!(lines[0], CANONICAL_FIELDS.join("\t"));
    for (row, line) in lines[1..].iter().enumerate() {
        let values = line.split('\t').collect::<Vec<_>>();
        assert_eq!(values.len(), 5);
        assert_eq!(keys[row], values[0].parse::<i64>().unwrap());
        assert_eq!(names[row], values[1]);
        assert_eq!(months[row], parse_timestamp_microseconds(values[2]));
        let expected_area = values[3].parse::<f64>().unwrap();
        assert!(areas[row].is_finite() && expected_area.is_finite());
        assert_eq!(counts[row], values[4].parse::<i64>().unwrap());
        assert!(
            hull_area_within(areas[row], expected_area, counts[row]),
            "area at row {row}: {} is not within 2B of {expected_area}",
            areas[row]
        );
    }
}

/// Compare public CLI TSV. Both sides print timestamps as text: the CLI as
/// PostgreSQL ISO text, the donor oracle as canonical ISO 8601 text; each is
/// graded as the exact epoch microseconds it denotes. Areas compare within
/// 2B (`hull_area_within`).
pub fn assert_sf1_tsv(actual_tsv: &str, oracle_tsv: &str) {
    let actual = actual_tsv.lines().collect::<Vec<_>>();
    let oracle = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(actual.len(), 101);
    assert_eq!(oracle.len(), 101);
    assert_eq!(actual[0], CANONICAL_FIELDS.join("\t"));
    assert_eq!(oracle[0], actual[0]);
    for row in 0..100 {
        let actual = actual[row + 1].split('\t').collect::<Vec<_>>();
        let oracle = oracle[row + 1].split('\t').collect::<Vec<_>>();
        assert_eq!(actual.len(), 5);
        assert_eq!(oracle.len(), 5);
        assert!(actual.iter().all(|value| *value != "\\N"));
        assert_eq!(
            actual[0].parse::<i64>().unwrap(),
            oracle[0].parse::<i64>().unwrap()
        );
        assert_eq!(actual[1], oracle[1]);
        assert_eq!(
            postgres_datetime::timestamp_microseconds(actual[2]),
            parse_timestamp_microseconds(oracle[2])
        );
        let actual_area = actual[3].parse::<f64>().unwrap();
        let expected_area = oracle[3].parse::<f64>().unwrap();
        let count = oracle[4].parse::<i64>().unwrap();
        assert_eq!(actual[4].parse::<i64>().unwrap(), count);
        assert!(
            hull_area_within(actual_area, expected_area, count),
            "area at row {row}: {actual_area} is not within 2B of {expected_area}"
        );
    }
}

/// One TSV row's Q5 sort key: hull area (DESC, NULLs first), customer key
/// and month (ASC, NULLs last), as PostgreSQL orders them. `None` is `\N`.
type TsvKey = (Option<f64>, Option<i64>, Option<i64>);

fn tsv_key(row: &[&str]) -> TsvKey {
    fn value(text: &str) -> Option<&str> {
        (text != "\\N").then_some(text)
    }
    (
        value(row[3]).map(|area| area.parse().expect("Q5 hull area")),
        value(row[0]).map(|key| key.parse().expect("Q5 customer key")),
        value(row[2]).map(postgres_datetime::timestamp_microseconds),
    )
}

fn tsv_order(left: &TsvKey, right: &TsvKey) -> Ordering {
    let ascending = |left: Option<i64>, right: Option<i64>| match (left, right) {
        (Some(left), Some(right)) => left.cmp(&right),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    };
    let area = match (left.0, right.0) {
        (Some(left), Some(right)) => right.total_cmp(&left),
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    };
    area.then_with(|| ascending(left.1, right.1))
        .then_with(|| ascending(left.2, right.2))
}

/// Consecutive runs of rows with equal sort keys.
fn tie_groups<'a>(rows: &[Vec<&'a str>]) -> Vec<(TsvKey, Vec<Vec<&'a str>>)> {
    let mut groups: Vec<(TsvKey, Vec<Vec<&'a str>>)> = Vec::new();
    for row in rows {
        let key = tsv_key(row);
        match groups.last_mut() {
            Some((last, members)) if tsv_order(last, &key) == Ordering::Equal => {
                members.push(row.clone())
            }
            _ => groups.push((key, vec![row.clone()])),
        }
    }
    groups
}

fn tsv_body(tsv: &str) -> (&str, Vec<Vec<&str>>) {
    let mut lines = tsv.lines();
    let header = lines.next().expect("Q5 TSV header");
    let rows = lines
        .map(|line| {
            let row = line.split('\t').collect::<Vec<_>>();
            assert_eq!(row.len(), 5, "Q5 TSV row {line:?}");
            row
        })
        .collect();
    (header, rows)
}

/// Whether two cugeo-geometry-query Q5 results (canonical layout) are both valid answers
/// to a query whose `ORDER BY` leaves ties: `actual` must be in SQL order,
/// rows with distinct sort keys must match `expected` in order, and each tie
/// group must match as a bag. A tie group cut by the `limit` may hold any of
/// its rows: then `actual`'s rows of that group must come from the group in
/// `unlimited` (the same query without its LIMIT) and their count must match.
pub fn assert_tsv_sql_equivalent(actual: &str, expected: &str, unlimited: &str, limit: usize) {
    let (header, actual) = tsv_body(actual);
    let (expected_header, expected) = tsv_body(expected);
    let (unlimited_header, unlimited) = tsv_body(unlimited);
    assert_eq!(header, CANONICAL_FIELDS.join("\t"));
    assert_eq!(expected_header, header);
    assert_eq!(unlimited_header, header);
    assert_eq!(actual.len(), expected.len(), "Q5 row count");
    assert!(actual.len() <= limit);
    for (row, pair) in actual.windows(2).enumerate() {
        assert_ne!(
            tsv_order(&tsv_key(&pair[0]), &tsv_key(&pair[1])),
            Ordering::Greater,
            "Q5 SQL order decreased between rows {row} and {}",
            row + 1
        );
    }
    let cut = actual.len() == limit;
    let (actual, expected) = (tie_groups(&actual), tie_groups(&expected));
    assert_eq!(actual.len(), expected.len(), "Q5 tie group count");
    let unlimited = tie_groups(&unlimited);
    let last = actual.len().saturating_sub(1);
    for (index, ((key, mut rows), (expected_key, mut expected_rows))) in
        actual.into_iter().zip(expected).enumerate()
    {
        assert_eq!(
            tsv_order(&key, &expected_key),
            Ordering::Equal,
            "Q5 sort key of tie group {index}"
        );
        assert_eq!(
            rows.len(),
            expected_rows.len(),
            "Q5 size of tie group {index}"
        );
        rows.sort_unstable();
        expected_rows.sort_unstable();
        if rows == expected_rows {
            continue;
        }
        // Only a group the LIMIT cuts may differ, and only within itself.
        assert!(
            index == last && cut,
            "Q5 tie group {index} differs: {rows:?} vs {expected_rows:?}"
        );
        let mut pool = unlimited
            .iter()
            .find(|(candidate, _)| tsv_order(candidate, &key) == Ordering::Equal)
            .map(|(_, members)| members.clone())
            .unwrap_or_else(|| panic!("Q5 tie group {index} is not in the unlimited result"));
        assert!(
            pool.len() > rows.len(),
            "Q5 tie group {index} differs but the LIMIT does not cut it: {rows:?} vs {expected_rows:?}"
        );
        for row in rows {
            let position = pool
                .iter()
                .position(|member| *member == row)
                .unwrap_or_else(|| panic!("Q5 row {row:?} is not in its tie group {pool:?}"));
            pool.swap_remove(position);
        }
    }
}

/// Epoch microseconds of the donor oracle's ISO 8601 month text
/// (`YYYY-MM-DDT00:00:00.000000`).
fn parse_timestamp_microseconds(value: &str) -> i64 {
    let (date, time) = value.split_once('T').expect("ISO timestamp separator");
    assert_eq!(time, "00:00:00.000000");
    postgres_datetime::date_days(date) * 86_400 * 1_000_000
}

#[cfg(test)]
mod tests {
    use super::{
        assert_partial_order_and_bag, assert_sf1_tsv, assert_tsv_sql_equivalent,
        parse_timestamp_microseconds, CANONICAL_FIELDS,
    };

    fn tsv(rows: &[&str]) -> String {
        let mut text = CANONICAL_FIELDS.join("\t");
        text.push('\n');
        for row in rows {
            text.push_str(row);
            text.push('\n');
        }
        text
    }

    // Customer 4 has two names: two groups tie on every ORDER BY key.
    const A: &str = "3\tc3\t2024-01-01 00:00:00\t9.5\t7";
    const TIE_X: &str = "4\tc4\t2024-01-01 00:00:00\t8.5\t6";
    const TIE_Y: &str = "4\tc4-b\t2024-01-01 00:00:00\t8.5\t9";
    const TIE_Z: &str = "4\tc4-c\t2024-01-01 00:00:00\t8.5\t8";
    const B: &str = "5\tc5\t2024-01-01 00:00:00\t7.5\t6";

    #[test]
    fn tie_groups_compare_as_bags_and_distinct_keys_in_order() {
        let unlimited = tsv(&[A, TIE_X, TIE_Y, B]);
        let expected = tsv(&[A, TIE_X, TIE_Y, B]);
        assert_tsv_sql_equivalent(&tsv(&[A, TIE_Y, TIE_X, B]), &expected, &unlimited, 100);
        assert_tsv_sql_equivalent(&expected, &expected, &unlimited, 100);
    }

    #[test]
    #[should_panic(expected = "SQL order decreased")]
    fn distinct_sort_keys_keep_their_order() {
        let unlimited = tsv(&[A, TIE_X, B]);
        assert_tsv_sql_equivalent(&tsv(&[TIE_X, A, B]), &unlimited, &unlimited, 100);
    }

    #[test]
    #[should_panic(expected = "differs")]
    fn an_uncut_tie_group_must_match_as_a_bag() {
        let expected = tsv(&[A, TIE_X, TIE_Y]);
        let unlimited = tsv(&[A, TIE_X, TIE_Y, TIE_Z]);
        // Not cut by the LIMIT (3 rows < 4), so TIE_Z may not replace TIE_Y.
        assert_tsv_sql_equivalent(&tsv(&[A, TIE_X, TIE_Z]), &expected, &unlimited, 4);
    }

    #[test]
    fn a_tie_group_cut_by_the_limit_may_hold_any_of_its_rows() {
        let unlimited = tsv(&[A, TIE_X, TIE_Y, TIE_Z, B]);
        let expected = tsv(&[A, TIE_X, TIE_Y]);
        for actual in [[A, TIE_Z, TIE_X], [A, TIE_Y, TIE_Z], [A, TIE_X, TIE_Y]] {
            assert_tsv_sql_equivalent(&tsv(&actual), &expected, &unlimited, 3);
        }
    }

    #[test]
    #[should_panic(expected = "is not in its tie group")]
    fn a_cut_tie_group_holds_only_its_own_rows() {
        let unlimited = tsv(&[A, TIE_X, TIE_Y, TIE_Z, B]);
        let expected = tsv(&[A, TIE_X, TIE_Y]);
        let foreign = "4\tc4-d\t2024-01-01 00:00:00\t8.5\t5";
        assert_tsv_sql_equivalent(&tsv(&[A, TIE_X, foreign]), &expected, &unlimited, 3);
    }

    #[test]
    #[should_panic(expected = "row count")]
    fn a_cut_tie_group_keeps_the_row_count() {
        let unlimited = tsv(&[A, TIE_X, TIE_Y, TIE_Z, B]);
        let expected = tsv(&[A, TIE_X, TIE_Y]);
        assert_tsv_sql_equivalent(&tsv(&[A, TIE_X]), &expected, &unlimited, 3);
    }

    #[test]
    fn timestamp_parser_is_exact_for_sf1_months() {
        assert_eq!(
            parse_timestamp_microseconds("1970-01-01T00:00:00.000000"),
            0
        );
        assert_eq!(
            parse_timestamp_microseconds("1998-05-01T00:00:00.000000"),
            893_980_800_000_000
        );
    }

    /// SF1 TSVs of 100 rows of area 0.5 and 6 dropoffs, the first actual
    /// row's area `first`.
    fn sf1_tsvs(first: f64) -> (String, String) {
        let header =
            "c_custkey\tcustomer_name\tpickup_month\tmonthly_travel_hull_area\tdropoff_count\n";
        let mut oracle = header.to_owned();
        let mut actual = header.to_owned();
        for key in 1..=100 {
            let area = if key == 1 { first } else { 0.5 };
            oracle.push_str(&format!(
                "{key}\tname\t1970-01-01T00:00:00.000000\t0.5\t6\n"
            ));
            actual.push_str(&format!("{key}\tname\t1970-01-01 00:00:00\t{area}\t6\n"));
        }
        (actual, oracle)
    }

    #[test]
    fn sf1_tsv_parser_compares_typed_timestamp_and_float_area() {
        let (actual, oracle) = sf1_tsvs(0.5);
        assert_sf1_tsv(&actual, &oracle);
    }

    // B for 6 dropoffs: gamma(11) 360 1080 + ..., about 4.7e-10.
    #[test]
    fn sf1_tsv_accepts_an_area_within_twice_the_hull_bound() {
        let (actual, oracle) = sf1_tsvs(0.5 + 5e-10);
        assert_sf1_tsv(&actual, &oracle);
    }

    #[test]
    #[should_panic(expected = "area at row 0")]
    fn sf1_tsv_rejects_an_area_beyond_twice_the_hull_bound() {
        let (actual, oracle) = sf1_tsvs(0.5 + 2e-9);
        assert_sf1_tsv(&actual, &oracle);
    }

    #[test]
    fn local_result_bag_accepts_either_order_within_sql_peers() {
        let month = Some(1_767_225_600_000_000);
        let area = Some(2.0_f64.to_bits());
        let expected = vec![
            (9, "different-name".into(), month, area, 6),
            (9, "same-name".into(), month, area, 12),
        ];
        let swapped = vec![expected[1].clone(), expected[0].clone()];
        assert_eq!(assert_partial_order_and_bag(&swapped, &expected), expected);
    }
}
