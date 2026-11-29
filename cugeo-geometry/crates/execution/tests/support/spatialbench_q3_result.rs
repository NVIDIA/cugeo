// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::HostColumnValues, grouped_request::GroupedHostResult, query_cli::write_tsv,
};
use cugeo_geometry_plan::{DataType, TimeUnit, ValueType};

use crate::postgres_datetime;

pub const CANONICAL_FIELDS: [&str; 5] = [
    "pickup_month",
    "total_trips",
    "avg_distance",
    "avg_duration",
    "avg_fare",
];
pub const RENAMED_FIELDS: [&str; 5] = [
    "calendar_bucket",
    "ride_tally",
    "mean_length",
    "mean_elapsed",
    "mean_cost",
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
    pickup_month_nullable: bool,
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
        ValueType::timestamp(TimeUnit::Microsecond, pickup_month_nullable)
    );
    assert_eq!(fields[1].name, names[1]);
    assert_eq!(fields[1].value_type, ValueType::int64(false));
    assert_eq!(fields[2].name, names[2]);
    assert_eq!(fields[2].value_type, ValueType::numeric(true));
    assert_eq!(fields[3].name, names[3]);
    assert_eq!(
        fields[3].value_type,
        ValueType::duration(TimeUnit::Microsecond, true)
    );
    assert_eq!(fields[4].name, names[4]);
    assert_eq!(fields[4].value_type, ValueType::numeric(true));
    assert!(matches!(
        fields[0].value_type.data,
        DataType::Timestamp { .. }
    ));
    assert!(matches!(fields[2].value_type.data, DataType::Numeric));
    assert!(matches!(
        fields[3].value_type.data,
        DataType::Duration { .. }
    ));
    assert!(matches!(fields[4].value_type.data, DataType::Numeric));
    let _ = int64_values(result, 0);
    let _ = int64_values(result, 1);
    let _ = text_values(result, 2);
    let _ = int64_values(result, 3);
    let _ = text_values(result, 4);
}

pub fn assert_small_exact(
    result: &GroupedHostResult,
    expected: &serde_json::Value,
    names: &[&str; 5],
) -> Vec<Vec<String>> {
    let rows = expected["rows"].as_array().unwrap();
    assert_contract(result, u64::try_from(rows.len()).unwrap(), names, true);

    let months = int64_values(result, 0);
    let counts = int64_values(result, 1);
    let distances = text_values(result, 2);
    let durations = int64_values(result, 3);
    let fares = text_values(result, 4);
    let mut normalized = Vec::with_capacity(rows.len());
    for (row, expected) in rows.iter().enumerate() {
        let expected_month = expected["pickup_month"]["unix_epoch_microseconds"].as_i64();
        assert_eq!(
            validity(&result.columns()[0], row),
            expected_month.is_some()
        );
        if let Some(expected_month) = expected_month {
            assert_eq!(months[row], expected_month, "month at ordered row {row}");
        }

        assert!(validity(&result.columns()[1], row));
        assert_eq!(
            counts[row],
            expected["total_trips"].as_i64().unwrap(),
            "COUNT(field) at ordered row {row}"
        );

        let expected_distance = expected["avg_distance"].as_object();
        assert_eq!(
            validity(&result.columns()[2], row),
            expected_distance.is_some()
        );
        if let Some(expected_distance) = expected_distance {
            let (_, _, fractional) = decimal_parts(&distances[row]);
            assert_eq!(distances[row], expected_distance["text"].as_str().unwrap());
            assert_eq!(
                fractional.len(),
                usize::try_from(expected_distance["scale"].as_u64().unwrap()).unwrap()
            );
        }

        let expected_duration = expected["avg_duration"]["total_microseconds"].as_i64();
        assert_eq!(
            validity(&result.columns()[3], row),
            expected_duration.is_some()
        );
        if let Some(expected_duration) = expected_duration {
            assert_eq!(
                durations[row], expected_duration,
                "duration at ordered row {row}"
            );
        }

        let expected_fare = expected["avg_fare"].as_object();
        assert_eq!(validity(&result.columns()[4], row), expected_fare.is_some());
        if let Some(expected_fare) = expected_fare {
            let (_, _, fractional) = decimal_parts(&fares[row]);
            assert_eq!(fares[row], expected_fare["text"].as_str().unwrap());
            assert_eq!(
                fractional.len(),
                usize::try_from(expected_fare["scale"].as_u64().unwrap()).unwrap()
            );
        }

        normalized.push(vec![
            expected_month.map_or_else(|| "\\N".into(), |value| value.to_string()),
            counts[row].to_string(),
            expected_distance.map_or_else(|| "\\N".into(), |_| distances[row].clone()),
            expected_duration.map_or_else(|| "\\N".into(), |value| value.to_string()),
            expected_fare.map_or_else(|| "\\N".into(), |_| fares[row].clone()),
        ]);
    }
    assert!(result.columns()[1].validity().is_none());

    let mut tsv = Vec::new();
    write_tsv(result, &mut tsv).unwrap();
    let text = std::str::from_utf8(&tsv).unwrap();
    let lines = text.lines().collect::<Vec<_>>();
    assert_eq!(lines[0], names.join("\t"));
    assert_eq!(lines.len(), rows.len() + 1);
    for (row, line) in lines[1..].iter().enumerate() {
        // The month prints as PostgreSQL timestamp text; grade it as the
        // exact epoch microseconds it denotes.
        let mut printed = line.split('\t').map(str::to_owned).collect::<Vec<_>>();
        if printed[0] != "\\N" {
            printed[0] = postgres_datetime::timestamp_microseconds(&printed[0]).to_string();
        }
        assert_eq!(printed, normalized[row], "TSV row {row}");
    }
    normalized
}

pub fn assert_sf1(result: &GroupedHostResult, oracle_tsv: &str) {
    // SF1's projected pickup timestamp is non-null, so DATE_TRUNC and the
    // product result are non-null too. The answer-artifact JSON describes the
    // historical comparison Parquet schema; it is not product nullability.
    assert_contract(result, 22, &CANONICAL_FIELDS, false);
    assert!(result.columns().iter().all(|column| {
        column
            .validity()
            .is_none_or(|validity| validity.iter().all(|value| *value == 1))
    }));
    let months = int64_values(result, 0);
    let counts = int64_values(result, 1);
    let distances = text_values(result, 2);
    let durations = int64_values(result, 3);
    let fares = text_values(result, 4);

    let lines = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(
        lines[0],
        "pickup_month\ttotal_trips\tavg_distance\tavg_duration_seconds\tavg_fare"
    );
    assert_eq!(lines.len(), 23);
    for (row, line) in lines[1..].iter().enumerate() {
        let expected = line.split('\t').collect::<Vec<_>>();
        assert_eq!(expected.len(), 5);
        assert_eq!(months[row], parse_midnight_microseconds(expected[0]));
        assert_eq!(counts[row], expected[1].parse::<i64>().unwrap());

        // These conversions exist only at the historical float64 answer
        // boundary. Product results remain exact Numeric and Duration values.
        let _ = decimal_parts(&distances[row]);
        let _ = decimal_parts(&fares[row]);
        assert_printed_float(
            distances[row].parse::<f64>().unwrap(),
            expected[2],
            "distance",
            row,
        );
        assert_printed_float(
            durations[row] as f64 / 1_000_000.0,
            expected[3],
            "duration",
            row,
        );
        assert_printed_float(fares[row].parse::<f64>().unwrap(), expected[4], "fare", row);
    }
}

fn parse_midnight_microseconds(date: &str) -> i64 {
    postgres_datetime::date_days(date) * 86_400 * 1_000_000
}

fn printed_float_quantum(text: &str) -> f64 {
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    let (mantissa, exponent) = unsigned.find(['e', 'E']).map_or((unsigned, 0), |offset| {
        (
            &unsigned[..offset],
            unsigned[offset + 1..]
                .parse::<i32>()
                .expect("printed float exponent"),
        )
    });
    let mut pieces = mantissa.split('.');
    let whole = pieces.next().unwrap();
    let fractional = pieces.next().unwrap_or("");
    assert!(pieces.next().is_none(), "malformed printed float: {text}");
    assert!(
        !whole.is_empty()
            && whole.bytes().all(|byte| byte.is_ascii_digit())
            && fractional.bytes().all(|byte| byte.is_ascii_digit()),
        "malformed printed float: {text}"
    );
    let fractional_digits = i32::try_from(fractional.len()).unwrap();
    let quantum = 10.0_f64.powi(exponent - fractional_digits);
    assert!(quantum.is_finite() && quantum > 0.0);
    quantum
}

fn assert_printed_float(actual: f64, expected_text: &str, field: &str, row: usize) {
    let expected = expected_text.parse::<f64>().unwrap();
    assert!(actual.is_finite() && expected.is_finite());
    // The donor CSV prints already-normalized float64 fields with varying
    // precision. Permit at most one unit in its final displayed digit. The
    // additive term only absorbs binary64 arithmetic at that scale.
    let quantum = printed_float_quantum(expected_text);
    let binary_epsilon = 8.0 * f64::EPSILON * actual.abs().max(expected.abs()).max(1.0);
    let tolerance = quantum + binary_epsilon;
    assert!(
        (actual - expected).abs() <= tolerance,
        "SF1 {field} differs at ordered row {row}: actual {actual}, printed {expected_text}, one-displayed-unit tolerance {tolerance}"
    );
}

#[cfg(test)]
mod tests {
    use super::{
        assert_contract, assert_printed_float, decimal_parts, parse_midnight_microseconds,
        printed_float_quantum, CANONICAL_FIELDS,
    };
    use cugeo_geometry_execution::{
        data::HostColumnValues,
        grouped_request::{GroupedHostColumn, GroupedHostResult},
    };
    use cugeo_geometry_plan::{Field, FieldId, TimeUnit, ValueType};

    fn empty_contract(pickup_month_nullable: bool) -> GroupedHostResult {
        let field = |id, name: &str, value_type| Field {
            id: FieldId(id),
            name: name.into(),
            value_type,
        };
        GroupedHostResult::new(
            0,
            vec![
                GroupedHostColumn::new(
                    field(
                        0,
                        CANONICAL_FIELDS[0],
                        ValueType::timestamp(TimeUnit::Microsecond, pickup_month_nullable),
                    ),
                    HostColumnValues::Int64(Vec::<i64>::new().into()),
                    None,
                ),
                GroupedHostColumn::new(
                    field(1, CANONICAL_FIELDS[1], ValueType::int64(false)),
                    HostColumnValues::Int64(Vec::<i64>::new().into()),
                    None,
                ),
                GroupedHostColumn::new(
                    field(2, CANONICAL_FIELDS[2], ValueType::numeric(true)),
                    HostColumnValues::Text(Vec::<String>::new().into()),
                    None,
                ),
                GroupedHostColumn::new(
                    field(
                        3,
                        CANONICAL_FIELDS[3],
                        ValueType::duration(TimeUnit::Microsecond, true),
                    ),
                    HostColumnValues::Int64(Vec::<i64>::new().into()),
                    None,
                ),
                GroupedHostColumn::new(
                    field(4, CANONICAL_FIELDS[4], ValueType::numeric(true)),
                    HostColumnValues::Text(Vec::<String>::new().into()),
                    None,
                ),
            ],
        )
    }

    #[test]
    fn local_fixture_contract_requires_nullable_pickup_month() {
        assert_contract(&empty_contract(true), 0, &CANONICAL_FIELDS, true);
    }

    #[test]
    #[should_panic]
    fn local_fixture_contract_rejects_nonnullable_pickup_month() {
        assert_contract(&empty_contract(false), 0, &CANONICAL_FIELDS, true);
    }

    #[test]
    fn sf1_contract_requires_nonnullable_pickup_month() {
        assert_contract(&empty_contract(false), 0, &CANONICAL_FIELDS, false);
    }

    #[test]
    #[should_panic]
    fn sf1_contract_rejects_nullable_pickup_month() {
        assert_contract(&empty_contract(true), 0, &CANONICAL_FIELDS, false);
    }

    #[test]
    fn printed_float_tolerance_tracks_the_last_donor_digit() {
        assert_eq!(printed_float_quantum("0.000106666"), 1e-9);
        assert_eq!(printed_float_quantum("7.5e-05"), 1e-6);
        assert_eq!(printed_float_quantum("9498.333"), 1e-3);
        assert_printed_float(0.00010666666666666667, "0.000106666", "truncated", 0);
        assert_printed_float(2.0 / 3.0, "0.666667", "rounded", 0);
    }

    #[test]
    #[should_panic(expected = "one-displayed-unit tolerance")]
    fn printed_float_tolerance_rejects_more_than_one_displayed_unit() {
        assert_printed_float(0.666665, "0.666667", "too-far", 0);
    }

    #[test]
    fn numeric_parser_and_civil_date_conversion_are_exact() {
        assert_eq!(
            decimal_parts("0.33333333333333333333"),
            (false, "0", "33333333333333333333")
        );
        assert_eq!(parse_midnight_microseconds("1970-01-01"), 0);
        assert_eq!(
            parse_midnight_microseconds("2000-01-01"),
            946_684_800_000_000
        );
    }
}
