// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::HostColumnValues, grouped_request::GroupedHostResult, query_cli::write_tsv,
};
use cugeo_geometry_plan::{DataType, TimeUnit, ValueType};

pub const CANONICAL_FIELDS: [&str; 5] = [
    "z_zonekey",
    "z_name",
    "total_pickups",
    "avg_distance",
    "avg_duration",
];
pub const RENAMED_FIELDS: [&str; 5] = [
    "region_id",
    "label",
    "starts",
    "mean_length",
    "mean_elapsed",
];

fn validity(
    column: &cugeo_geometry_execution::grouped_request::GroupedHostColumn,
    row: usize,
) -> bool {
    column.validity().is_none_or(|values| values[row] == 1)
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
        values => panic!("column {column} must use exact UTF-8 host storage, got {values:?}"),
    }
}

fn decimal_parts(value: &str) -> (bool, &str, &str) {
    assert!(!value.is_empty(), "Numeric text must not be empty");
    assert!(
        !value.contains(['e', 'E', '+']),
        "Numeric must use exact plain decimal notation: {value}"
    );
    let (negative, unsigned) = value
        .strip_prefix('-')
        .map_or((false, value), |rest| (true, rest));
    let mut pieces = unsigned.split('.');
    let whole = pieces.next().unwrap();
    let fractional = pieces.next().unwrap_or("");
    assert!(pieces.next().is_none(), "malformed Numeric text: {value}");
    assert!(
        !whole.is_empty()
            && whole.bytes().all(|byte| byte.is_ascii_digit())
            && fractional.bytes().all(|byte| byte.is_ascii_digit()),
        "malformed Numeric text: {value}"
    );
    (negative, whole, fractional)
}

pub fn assert_contract(
    result: &GroupedHostResult,
    rows: u64,
    names: &[&str; 5],
    grouped_keys_nullable: bool,
) {
    assert_eq!(result.row_count(), rows);
    let fields = result
        .columns()
        .iter()
        .map(|column| column.field())
        .collect::<Vec<_>>();
    assert_eq!(fields.len(), 5);
    assert_eq!(fields[0].name, names[0]);
    assert_eq!(
        fields[0].value_type,
        ValueType::int64(grouped_keys_nullable)
    );
    assert_eq!(fields[1].name, names[1]);
    assert_eq!(fields[1].value_type, ValueType::text(grouped_keys_nullable));
    assert_eq!(fields[2].name, names[2]);
    assert_eq!(fields[2].value_type, ValueType::int64(false));
    assert_eq!(fields[3].name, names[3]);
    assert_eq!(fields[3].value_type, ValueType::numeric(true));
    assert_eq!(fields[4].name, names[4]);
    assert_eq!(
        fields[4].value_type,
        ValueType::duration(TimeUnit::Microsecond, true)
    );
    assert!(matches!(&fields[3].value_type.data, DataType::Numeric));
    assert!(matches!(
        &fields[4].value_type.data,
        DataType::Duration { .. }
    ));
    let _ = int64_values(result, 0);
    let _ = text_values(result, 1);
    let _ = int64_values(result, 2);
    let _ = text_values(result, 3);
    let _ = int64_values(result, 4);
}

pub fn assert_small_exact(
    result: &GroupedHostResult,
    expected: &serde_json::Value,
    names: &[&str; 5],
) -> Vec<Vec<String>> {
    let rows = expected["rows"].as_array().unwrap();
    assert_contract(result, u64::try_from(rows.len()).unwrap(), names, true);

    let keys = int64_values(result, 0);
    let labels = text_values(result, 1);
    let counts = int64_values(result, 2);
    let numerics = text_values(result, 3);
    let durations = int64_values(result, 4);
    let mut normalized = Vec::with_capacity(rows.len());
    for (row, expected) in rows.iter().enumerate() {
        let expected_key = expected["z_zonekey"].as_i64();
        assert_eq!(validity(&result.columns()[0], row), expected_key.is_some());
        if let Some(expected_key) = expected_key {
            assert_eq!(keys[row], expected_key, "zone key at ordered row {row}");
        }

        let expected_label = expected["z_name"].as_str();
        assert_eq!(
            validity(&result.columns()[1], row),
            expected_label.is_some()
        );
        if let Some(expected_label) = expected_label {
            assert_eq!(
                labels[row], expected_label,
                "zone label at ordered row {row}"
            );
        }

        assert!(validity(&result.columns()[2], row));
        assert_eq!(
            counts[row],
            expected["total_pickups"].as_i64().unwrap(),
            "COUNT(field) at ordered row {row}"
        );

        let expected_numeric = expected["avg_distance"].as_object();
        assert_eq!(
            validity(&result.columns()[3], row),
            expected_numeric.is_some()
        );
        if let Some(expected_numeric) = expected_numeric {
            let (_, _, fractional) = decimal_parts(&numerics[row]);
            assert_eq!(
                numerics[row],
                expected_numeric["text"].as_str().unwrap(),
                "PostgreSQL-rounded Numeric text at ordered row {row}"
            );
            assert_eq!(
                fractional.len(),
                usize::try_from(expected_numeric["scale"].as_u64().unwrap()).unwrap(),
                "PostgreSQL-selected Numeric display scale at ordered row {row}"
            );
        }

        let expected_duration = expected["avg_duration"]["total_microseconds"].as_i64();
        assert_eq!(
            validity(&result.columns()[4], row),
            expected_duration.is_some()
        );
        if let Some(expected_duration) = expected_duration {
            assert_eq!(
                durations[row], expected_duration,
                "signed total microseconds at ordered row {row}"
            );
        }

        normalized.push(vec![
            expected_key.map_or_else(|| "\\N".into(), |value| value.to_string()),
            expected_label.map_or_else(|| "\\N".into(), str::to_owned),
            counts[row].to_string(),
            expected_numeric.map_or_else(|| "\\N".into(), |_| numerics[row].clone()),
            expected_duration.map_or_else(|| "\\N".into(), |value| value.to_string()),
        ]);
    }
    assert!(result.columns()[2].validity().is_none());

    let mut tsv = Vec::new();
    write_tsv(result, &mut tsv).unwrap();
    let text = std::str::from_utf8(&tsv).unwrap();
    let lines = text.lines().collect::<Vec<_>>();
    assert_eq!(lines[0], names.join("\t"));
    assert_eq!(lines.len(), rows.len() + 1);
    for (row, line) in lines[1..].iter().enumerate() {
        assert_eq!(
            line.split('\t').map(str::to_owned).collect::<Vec<_>>(),
            normalized[row]
        );
    }
    normalized
}

pub fn assert_sf1(result: &GroupedHostResult, oracle_tsv: &str) {
    assert_contract(result, 3, &CANONICAL_FIELDS, false);
    assert!(result.columns().iter().all(|column| {
        column
            .validity()
            .is_none_or(|validity| validity.iter().all(|value| *value == 1))
    }));
    let keys = int64_values(result, 0);
    let names = text_values(result, 1);
    let counts = int64_values(result, 2);
    let numerics = text_values(result, 3);
    let durations = int64_values(result, 4);

    let lines = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(
        lines[0],
        "z_zonekey\tz_name\ttotal_pickups\tavg_distance\tavg_duration_seconds"
    );
    assert_eq!(lines.len(), 4);
    for (row, line) in lines[1..].iter().enumerate() {
        let expected = line.split('\t').collect::<Vec<_>>();
        assert_eq!(expected.len(), 5);
        assert_eq!(keys[row], expected[0].parse::<i64>().unwrap());
        assert_eq!(names[row], expected[1]);
        assert_eq!(counts[row], expected[2].parse::<i64>().unwrap());

        // These conversions exist only at the historical float64 oracle
        // boundary. The product result remains exact Numeric and Duration.
        let _ = decimal_parts(&numerics[row]);
        assert_close(
            numerics[row].parse::<f64>().unwrap(),
            expected[3].parse::<f64>().unwrap(),
            1e-6,
            1e-9,
            "distance",
            row,
        );
        assert_close(
            durations[row] as f64 / 1_000_000.0,
            expected[4].parse::<f64>().unwrap(),
            1e-6,
            1e-9,
            "duration",
            row,
        );
    }
}

fn assert_close(actual: f64, expected: f64, rtol: f64, atol: f64, field: &str, row: usize) {
    assert!(actual.is_finite() && expected.is_finite());
    let tolerance = atol + rtol * expected.abs();
    assert!(
        (actual - expected).abs() <= tolerance,
        "SF1 {field} differs at ordered row {row}: actual {actual}, expected {expected}, tolerance {tolerance}"
    );
}

#[cfg(test)]
mod tests {
    use super::decimal_parts;

    #[test]
    fn numeric_parser_retains_postgresql_display_scale() {
        assert_eq!(
            decimal_parts("0.33333333333333333333"),
            (false, "0", "33333333333333333333")
        );
        assert_eq!(
            decimal_parts("-4.0000000000000000"),
            (true, "4", "0000000000000000")
        );
    }
}
