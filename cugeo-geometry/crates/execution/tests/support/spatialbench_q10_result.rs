// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::HostColumnValues, grouped_request::GroupedHostResult, query_cli::write_tsv,
};
use cugeo_geometry_plan::{DataType, TimeUnit, ValueType};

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

pub fn assert_contract(result: &GroupedHostResult, rows: u64) {
    assert_eq!(result.row_count(), rows);
    let fields = result
        .columns()
        .iter()
        .map(|column| column.field())
        .collect::<Vec<_>>();
    assert_eq!(fields.len(), 5);
    assert_eq!(fields[0].name, "z_zonekey");
    assert_eq!(fields[0].value_type, ValueType::int64(true));
    assert_eq!(fields[1].name, "pickup_zone");
    assert_eq!(fields[1].value_type, ValueType::text(true));
    assert_eq!(fields[2].name, "avg_duration");
    assert_eq!(
        fields[2].value_type,
        ValueType::duration(TimeUnit::Microsecond, true)
    );
    assert_eq!(fields[3].name, "avg_distance");
    assert_eq!(fields[3].value_type, ValueType::numeric(true));
    assert_eq!(fields[4].name, "num_trips");
    assert_eq!(fields[4].value_type, ValueType::int64(false));

    assert!(matches!(
        &fields[2].value_type.data,
        DataType::Duration { .. }
    ));
    assert!(matches!(&fields[3].value_type.data, DataType::Numeric));
    let _ = int64_values(result, 0);
    let _ = text_values(result, 1);
    let _ = int64_values(result, 2);
    let _ = text_values(result, 3);
    let _ = int64_values(result, 4);
}

pub fn assert_small_exact(result: &GroupedHostResult, expected: &serde_json::Value) -> Vec<u8> {
    let rows = expected["rows"].as_array().unwrap();
    assert_contract(result, u64::try_from(rows.len()).unwrap());

    let keys = int64_values(result, 0);
    let names = text_values(result, 1);
    let durations = int64_values(result, 2);
    let numerics = text_values(result, 3);
    let counts = int64_values(result, 4);
    for (row, expected) in rows.iter().enumerate() {
        let expected_key = expected["z_zonekey"].as_i64();
        assert_eq!(validity(&result.columns()[0], row), expected_key.is_some());
        if let Some(expected_key) = expected_key {
            assert_eq!(keys[row], expected_key, "zone key at ordered row {row}");
        }

        let expected_name = expected["pickup_zone"].as_str();
        assert_eq!(validity(&result.columns()[1], row), expected_name.is_some());
        if let Some(expected_name) = expected_name {
            assert_eq!(names[row], expected_name, "zone name at ordered row {row}");
        }

        let expected_duration = expected["avg_duration"]["total_microseconds"].as_i64();
        assert_eq!(
            validity(&result.columns()[2], row),
            expected_duration.is_some()
        );
        if let Some(expected_duration) = expected_duration {
            assert_eq!(
                durations[row], expected_duration,
                "signed total microseconds at ordered row {row}"
            );
        }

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

        assert!(validity(&result.columns()[4], row));
        assert_eq!(counts[row], expected["num_trips"].as_i64().unwrap());
    }
    assert!(result.columns()[4].validity().is_none());

    let mut tsv = Vec::new();
    write_tsv(result, &mut tsv).unwrap();
    let text = std::str::from_utf8(&tsv).unwrap();
    let lines = text.lines().collect::<Vec<_>>();
    assert_eq!(
        lines[0],
        "z_zonekey\tpickup_zone\tavg_duration\tavg_distance\tnum_trips"
    );
    assert_eq!(lines.len(), rows.len() + 1);
    for (row, line) in lines[1..].iter().enumerate() {
        let values = line.split('\t').collect::<Vec<_>>();
        assert_eq!(values.len(), 5);
        assert_eq!(
            values[0],
            if validity(&result.columns()[0], row) {
                keys[row].to_string()
            } else {
                "\\N".into()
            }
        );
        assert_eq!(
            values[1],
            if validity(&result.columns()[1], row) {
                names[row].clone()
            } else {
                "\\N".into()
            }
        );
        assert_eq!(
            values[2],
            if validity(&result.columns()[2], row) {
                durations[row].to_string()
            } else {
                "\\N".into()
            }
        );
        assert_eq!(
            values[3],
            if validity(&result.columns()[3], row) {
                numerics[row].clone()
            } else {
                "\\N".into()
            }
        );
        assert_eq!(values[4], counts[row].to_string());
    }
    tsv
}

#[allow(dead_code)] // Not every test binary that declares this module calls it.
pub fn assert_reordered_small_exact(result: &GroupedHostResult, expected: &serde_json::Value) {
    let rows = expected["rows"].as_array().unwrap();
    assert_eq!(result.row_count(), u64::try_from(rows.len()).unwrap());
    let names = result
        .columns()
        .iter()
        .map(|column| column.field().name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "label_out",
            "trip_total",
            "key_out",
            "exact_mean",
            "elapsed_mean"
        ]
    );
    assert_eq!(
        result.columns()[0].field().value_type,
        ValueType::text(true)
    );
    assert_eq!(
        result.columns()[1].field().value_type,
        ValueType::int64(false)
    );
    assert_eq!(
        result.columns()[2].field().value_type,
        ValueType::int64(true)
    );
    assert_eq!(
        result.columns()[3].field().value_type,
        ValueType::numeric(true)
    );
    assert_eq!(
        result.columns()[4].field().value_type,
        ValueType::duration(TimeUnit::Microsecond, true)
    );
    let labels = text_values(result, 0);
    let counts = int64_values(result, 1);
    let keys = int64_values(result, 2);
    let numerics = text_values(result, 3);
    let durations = int64_values(result, 4);
    assert!(result.columns()[1].validity().is_none());
    for (row, expected) in rows.iter().enumerate() {
        let expected_label = expected["pickup_zone"].as_str();
        assert_eq!(
            validity(&result.columns()[0], row),
            expected_label.is_some()
        );
        if let Some(expected_label) = expected_label {
            assert_eq!(labels[row], expected_label);
        }
        assert_eq!(counts[row], expected["num_trips"].as_i64().unwrap());
        let expected_key = expected["z_zonekey"].as_i64();
        assert_eq!(validity(&result.columns()[2], row), expected_key.is_some());
        if let Some(expected_key) = expected_key {
            assert_eq!(keys[row], expected_key);
        }
        let expected_numeric = expected["avg_distance"]["text"].as_str();
        assert_eq!(
            validity(&result.columns()[3], row),
            expected_numeric.is_some()
        );
        if let Some(expected_numeric) = expected_numeric {
            assert_eq!(numerics[row], expected_numeric);
        }
        let expected_duration = expected["avg_duration"]["total_microseconds"].as_i64();
        assert_eq!(
            validity(&result.columns()[4], row),
            expected_duration.is_some()
        );
        if let Some(expected_duration) = expected_duration {
            assert_eq!(durations[row], expected_duration);
        }
    }
}

#[allow(dead_code)] // Not every test binary that declares this module calls it.
pub fn assert_sf1(result: &GroupedHostResult, oracle_tsv: &str) {
    assert_eq!(result.row_count(), 100);
    let fields = result
        .columns()
        .iter()
        .map(|column| column.field())
        .collect::<Vec<_>>();
    assert_eq!(fields.len(), 5);
    assert_eq!(
        (fields[0].name.as_str(), &fields[0].value_type),
        ("z_zonekey", &ValueType::int64(false))
    );
    assert_eq!(
        (fields[1].name.as_str(), &fields[1].value_type),
        ("pickup_zone", &ValueType::text(false))
    );
    assert_eq!(
        (fields[2].name.as_str(), &fields[2].value_type),
        (
            "avg_duration",
            &ValueType::duration(TimeUnit::Microsecond, true)
        )
    );
    assert_eq!(
        (fields[3].name.as_str(), &fields[3].value_type),
        ("avg_distance", &ValueType::numeric(true))
    );
    assert_eq!(
        (fields[4].name.as_str(), &fields[4].value_type),
        ("num_trips", &ValueType::int64(false))
    );
    assert!(result.columns().iter().all(|column| {
        column
            .validity()
            .is_none_or(|validity| validity.iter().all(|value| *value == 1))
    }));
    let keys = int64_values(result, 0);
    let names = text_values(result, 1);
    let durations = int64_values(result, 2);
    let numerics = text_values(result, 3);
    let counts = int64_values(result, 4);

    let lines = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(
        lines[0],
        "z_zonekey\tpickup_zone\tavg_duration_seconds\tavg_distance\tnum_trips"
    );
    assert_eq!(lines.len(), 101);
    for (row, line) in lines[1..].iter().enumerate() {
        let expected = line.split('\t').collect::<Vec<_>>();
        assert_eq!(expected.len(), 5);
        assert_eq!(keys[row], expected[0].parse::<i64>().unwrap());
        assert_eq!(names[row], expected[1]);
        assert_eq!(counts[row], expected[4].parse::<i64>().unwrap());

        let expected_duration = expected[2].parse::<f64>().unwrap();
        let actual_duration = durations[row] as f64 / 1_000_000.0;
        assert_close(
            actual_duration,
            expected_duration,
            1e-6,
            1e-9,
            "duration",
            row,
        );

        // This conversion exists only at the historical-oracle comparison
        // boundary. The product result above remains exact Numeric text/scale.
        let _ = decimal_parts(&numerics[row]);
        let actual_distance = numerics[row].parse::<f64>().unwrap();
        let expected_distance = expected[3].parse::<f64>().unwrap();
        assert_close(
            actual_distance,
            expected_distance,
            1e-6,
            1e-9,
            "distance",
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
            decimal_parts("5.5555500000000000"),
            (false, "5", "5555500000000000")
        );
    }
}
