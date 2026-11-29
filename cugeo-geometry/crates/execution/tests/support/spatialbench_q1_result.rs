// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::HostColumnValues, grouped_request::GroupedHostResult, query_cli::write_tsv,
};
use cugeo_geometry_plan::{TimeUnit, ValueType};

use crate::{distance_band, postgres_datetime};

pub const CANONICAL_FIELDS: [&str; 5] = [
    "t_tripkey",
    "pickup_lon",
    "pickup_lat",
    "t_pickuptime",
    "distance_to_center",
];
#[allow(dead_code)] // Not every test binary that declares this module reads the renamed case.
pub const RENAMED_FIELDS: [&str; 5] = [
    "ride_id",
    "origin_x",
    "origin_y",
    "departed_at",
    "center_gap",
];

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

pub fn assert_contract(result: &GroupedHostResult, rows: u64, names: &[&str; 5]) {
    assert_eq!(result.row_count(), rows);
    let fields = result
        .columns()
        .iter()
        .map(|column| column.field())
        .collect::<Vec<_>>();
    assert_eq!(fields.len(), 5);
    assert_eq!(fields[0].name, names[0]);
    assert_eq!(fields[0].value_type, ValueType::int64(false));
    assert_eq!(fields[1].name, names[1]);
    assert_eq!(fields[1].value_type, ValueType::float64(true));
    assert_eq!(fields[2].name, names[2]);
    assert_eq!(fields[2].value_type, ValueType::float64(true));
    assert_eq!(fields[3].name, names[3]);
    assert_eq!(
        fields[3].value_type,
        ValueType::timestamp(TimeUnit::Millisecond, false)
    );
    assert_eq!(fields[4].name, names[4]);
    assert_eq!(fields[4].value_type, ValueType::float64(true));
    let _ = int64_values(result, 0);
    let _ = float64_values(result, 1);
    let _ = float64_values(result, 2);
    let _ = int64_values(result, 3);
    let _ = float64_values(result, 4);
}

/// Asserts that `result`, under column names `names`, holds the pinned rows
/// of `expected` in their order: keys, coordinates and timestamps exactly,
/// each distance within the band at its row's S. Returns the pinned rows,
/// each Float64 as its bits.
pub fn assert_small_rows_within_band(
    result: &GroupedHostResult,
    expected: &serde_json::Value,
    names: &[&str; 5],
) -> Vec<(i64, u64, u64, i64, u64)> {
    let rows = expected["rows"].as_array().unwrap();
    assert_contract(result, u64::try_from(rows.len()).unwrap(), names);
    assert!(result.columns().iter().all(|column| {
        column
            .validity()
            .is_none_or(|validity| validity.iter().all(|value| *value == 1))
    }));

    let keys = int64_values(result, 0);
    let longitudes = float64_values(result, 1);
    let latitudes = float64_values(result, 2);
    let timestamps = int64_values(result, 3);
    let distances = float64_values(result, 4);
    let mut normalized = Vec::with_capacity(rows.len());
    for (row, expected) in rows.iter().enumerate() {
        let expected_key = expected["t_tripkey"].as_i64().unwrap();
        let expected_longitude = parse_bits(&expected["pickup_lon"]["ieee754_bits"]);
        let expected_latitude = parse_bits(&expected["pickup_lat"]["ieee754_bits"]);
        let expected_timestamp = expected["t_pickuptime"]["unix_epoch_milliseconds"]
            .as_i64()
            .unwrap();
        let expected_distance = parse_bits(&expected["distance_to_center"]["ieee754_bits"]);
        assert_eq!(keys[row], expected_key, "trip key at ordered row {row}");
        assert_eq!(
            longitudes[row].to_bits(),
            expected_longitude,
            "longitude bits at ordered row {row}"
        );
        assert_eq!(
            latitudes[row].to_bits(),
            expected_latitude,
            "latitude bits at ordered row {row}"
        );
        assert_eq!(
            timestamps[row], expected_timestamp,
            "timestamp milliseconds at ordered row {row}"
        );
        let expected_distance_value = f64::from_bits(expected_distance);
        // The center's coordinates differ from the pickup's by at most the
        // distance, so this bounds the pair's largest coordinate magnitude.
        let scale = f64::from_bits(expected_longitude)
            .abs()
            .max(f64::from_bits(expected_latitude).abs())
            + expected_distance_value;
        assert!(
            distance_band::within(distances[row], expected_distance_value, scale),
            "distance at ordered row {row}: {} against {expected_distance_value}",
            distances[row]
        );
        normalized.push((
            expected_key,
            expected_longitude,
            expected_latitude,
            expected_timestamp,
            expected_distance,
        ));
    }

    let mut tsv = Vec::new();
    write_tsv(result, &mut tsv).unwrap();
    let text = std::str::from_utf8(&tsv).unwrap();
    let lines = text.lines().collect::<Vec<_>>();
    assert_eq!(lines[0], names.join("\t"));
    assert_eq!(lines.len(), rows.len() + 1);
    for (row, line) in lines[1..].iter().enumerate() {
        let printed = line.split('\t').collect::<Vec<_>>();
        assert_eq!(printed.len(), 5);
        assert_eq!(
            postgres_datetime::timestamp_milliseconds(printed[3]),
            normalized[row].3,
            "printed timestamp at ordered row {row}"
        );
    }
    normalized
}

#[allow(dead_code)] // Not every test binary that declares this module calls it.
pub fn assert_sf1(result: &GroupedHostResult, oracle_tsv: &str) {
    assert_contract(result, 94, &CANONICAL_FIELDS);
    assert!(result.columns().iter().all(|column| {
        column
            .validity()
            .is_none_or(|validity| validity.iter().all(|value| *value == 1))
    }));
    let keys = int64_values(result, 0);
    let longitudes = float64_values(result, 1);
    let latitudes = float64_values(result, 2);
    let timestamps = int64_values(result, 3);
    let distances = float64_values(result, 4);

    let lines = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(
        lines[0],
        "t_tripkey\tpickup_lon\tpickup_lat\tt_pickuptime\tdistance_to_center"
    );
    assert_eq!(lines.len(), 95);
    for (row, line) in lines[1..].iter().enumerate() {
        let expected = line.split('\t').collect::<Vec<_>>();
        assert_eq!(expected.len(), 5);
        assert_eq!(keys[row], expected[0].parse::<i64>().unwrap());
        assert_printed_float(longitudes[row], expected[1], "pickup_lon", row);
        assert_printed_float(latitudes[row], expected[2], "pickup_lat", row);
        assert_eq!(timestamps[row], parse_timestamp_milliseconds(expected[3]));
        assert_printed_float(distances[row], expected[4], "distance_to_center", row);
    }
}

fn parse_bits(value: &serde_json::Value) -> u64 {
    u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()
}

fn parse_timestamp_milliseconds(value: &str) -> i64 {
    assert_eq!(
        value.len(),
        19,
        "donor timestamp must have seconds precision"
    );
    postgres_datetime::timestamp_milliseconds(value)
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
    // The Sedona CSV has varying precision. Permit one unit in its final
    // displayed decimal digit, plus only enough for binary64 arithmetic at
    // that scale. This is an oracle-format boundary, not product tolerance.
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
        assert_contract, assert_printed_float, parse_timestamp_milliseconds, printed_float_quantum,
        CANONICAL_FIELDS,
    };
    use cugeo_geometry_execution::{
        data::HostColumnValues,
        grouped_request::{GroupedHostColumn, GroupedHostResult},
    };
    use cugeo_geometry_plan::{Field, FieldId, TimeUnit, ValueType};

    fn empty_contract() -> GroupedHostResult {
        let field = |id, name: &str, value_type| Field {
            id: FieldId(id),
            name: name.into(),
            value_type,
        };
        GroupedHostResult::new(
            0,
            vec![
                GroupedHostColumn::new(
                    field(0, CANONICAL_FIELDS[0], ValueType::int64(false)),
                    HostColumnValues::Int64(Vec::<i64>::new().into()),
                    None,
                ),
                GroupedHostColumn::new(
                    field(1, CANONICAL_FIELDS[1], ValueType::float64(true)),
                    HostColumnValues::Float64(Vec::<f64>::new().into()),
                    None,
                ),
                GroupedHostColumn::new(
                    field(2, CANONICAL_FIELDS[2], ValueType::float64(true)),
                    HostColumnValues::Float64(Vec::<f64>::new().into()),
                    None,
                ),
                GroupedHostColumn::new(
                    field(
                        3,
                        CANONICAL_FIELDS[3],
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    HostColumnValues::Int64(Vec::<i64>::new().into()),
                    None,
                ),
                GroupedHostColumn::new(
                    field(4, CANONICAL_FIELDS[4], ValueType::float64(true)),
                    HostColumnValues::Float64(Vec::<f64>::new().into()),
                    None,
                ),
            ],
        )
    }

    #[test]
    fn q1_result_contract_keeps_exact_logical_types() {
        assert_contract(&empty_contract(), 0, &CANONICAL_FIELDS);
    }

    #[test]
    fn donor_precision_controls_float_tolerance() {
        assert_eq!(printed_float_quantum("-111.791052127"), 1e-9);
        assert_eq!(printed_float_quantum("0.05243333056935387"), 1e-17);
        let expected = "0.05243333056935387".parse::<f64>().unwrap();
        assert_printed_float(
            f64::from_bits(expected.to_bits() + 1),
            "0.05243333056935387",
            "roundoff",
            0,
        );
    }

    #[test]
    #[should_panic(expected = "one-displayed-unit tolerance")]
    fn donor_precision_rejects_a_larger_distance_error() {
        assert_printed_float(0.05243333056935, "0.05243333056935387", "too-far", 0);
    }

    #[test]
    fn donor_timestamp_is_compared_as_exact_milliseconds() {
        assert_eq!(parse_timestamp_milliseconds("1970-01-01 00:00:00"), 0);
        assert_eq!(
            parse_timestamp_milliseconds("2000-01-01 00:00:00"),
            946_684_800_000
        );
    }
}
