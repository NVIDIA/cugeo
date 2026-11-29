// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{data::HostColumnValues, grouped_request::GroupedHostResult};
use cugeo_geometry_plan::ValueType;

pub const CANONICAL_FIELDS: [&str; 4] = [
    "t_tripkey",
    "reported_distance_m",
    "line_distance_m",
    "detour_ratio",
];
pub const RENAMED_FIELDS: [&str; 4] = ["direct_m", "journey_id", "meter_reading", "stretch"];

#[derive(Clone, Copy)]
pub enum Layout {
    Canonical,
    Renamed,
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

fn numeric_values(result: &GroupedHostResult, column: usize) -> &[String] {
    match result.columns()[column].values() {
        HostColumnValues::Text(values) => values,
        values => panic!("column {column} must use exact Numeric text storage, got {values:?}"),
    }
}

fn parse_bits(value: &serde_json::Value) -> u64 {
    u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()
}

#[derive(Clone, Debug)]
struct Q7Row {
    key: Option<i64>,
    reported: Option<String>,
    line: Option<f64>,
    ratio: Option<f64>,
    line_error: f64,
    ratio_error: f64,
}

fn metric_cell(actual: Option<f64>, expected: Option<f64>, error: f64) -> bool {
    match (actual, expected) {
        (None, None) => true,
        (Some(a), Some(e)) if e.is_nan() => a.is_nan(),
        (Some(a), Some(e)) if error == 0.0 || !a.is_finite() || !e.is_finite() => {
            a.to_bits() == e.to_bits()
        }
        (Some(a), Some(e)) => {
            a != 0.0
                && e != 0.0
                && a.is_sign_negative() == e.is_sign_negative()
                && (a - e).abs() <= error
        }
        _ => false,
    }
}

fn q7_order(a: &Q7Row, b: &Q7Row) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let ratio = match (a.ratio, b.ratio) {
        (None, None) => Ordering::Equal,
        (None, _) => Ordering::Greater,
        (_, None) => Ordering::Less,
        (Some(x), Some(y)) => match (x.is_nan(), y.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => y.partial_cmp(&x).unwrap(),
        },
    };
    // Numeric(15,5) coefficients fit Int64; copied decimals stay exact.
    let numeric = |v: &str| v.replace('.', "").parse::<i64>().unwrap();
    ratio
        .then_with(|| match (&a.reported, &b.reported) {
            (None, None) => Ordering::Equal,
            (None, _) => Ordering::Less,
            (_, None) => Ordering::Greater,
            (Some(x), Some(y)) => numeric(y).cmp(&numeric(x)),
        })
        .then_with(|| match (a.key, b.key) {
            (None, None) => Ordering::Equal,
            (None, _) => Ordering::Greater,
            (_, None) => Ordering::Less,
            (Some(x), Some(y)) => x.cmp(&y),
        })
}

fn q7_rows_agree(actual: &[Q7Row], pool: &[Q7Row], count: usize) -> bool {
    use std::cmp::Ordering;
    if actual.len() != count
        || actual
            .windows(2)
            .any(|r| q7_order(&r[0], &r[1]) == Ordering::Greater)
    {
        return false;
    }
    let mut used = vec![false; pool.len()];
    for row in actual {
        let Some(i) = pool.iter().enumerate().position(|(i, want)| {
            !used[i]
                && row.key == want.key
                && row.reported == want.reported
                && metric_cell(row.line, want.line, want.line_error)
                && metric_cell(row.ratio, want.ratio, want.ratio_error)
        }) else {
            return false;
        };
        used[i] = true;
    }
    let Some(last) = actual.last() else {
        return true;
    };
    for (i, row) in pool.iter().enumerate() {
        if used[i] {
            continue;
        }
        let mut worst = row.clone();
        if let Some(value) = row.ratio.filter(|v| v.is_finite()) {
            if row.ratio_error > 0.0 {
                let value = (value - row.ratio_error).max(-f64::MAX);
                worst.ratio = Some(if row.ratio.unwrap() > 0.0 {
                    value.max(f64::from_bits(1))
                } else {
                    value
                });
            }
        }
        if q7_order(&worst, last) == Ordering::Less {
            return false;
        }
    }
    true
}

pub fn assert_small(result: &GroupedHostResult, expected: &serde_json::Value, layout: Layout) {
    let (key, reported, line, ratio, names, types) = match layout {
        Layout::Canonical => (
            0,
            1,
            2,
            3,
            CANONICAL_FIELDS,
            [
                ValueType::int64(false),
                ValueType::decimal(15, 5, false),
                ValueType::float64(false),
                ValueType::float64(true),
            ],
        ),
        Layout::Renamed => (
            1,
            2,
            0,
            3,
            RENAMED_FIELDS,
            [
                ValueType::float64(true),
                ValueType::int64(true),
                ValueType::decimal(15, 5, true),
                ValueType::float64(true),
            ],
        ),
    };
    assert_eq!(result.columns().len(), names.len());
    for (column, (name, value_type)) in result.columns().iter().zip(names.into_iter().zip(types)) {
        assert_eq!(column.field().name, name);
        assert_eq!(column.field().value_type, value_type);
    }
    let keys = int64_values(result, key);
    let reports = numeric_values(result, reported);
    let lines = float64_values(result, line);
    let ratios = float64_values(result, ratio);
    let actual: Vec<_> = (0..usize::try_from(result.row_count()).unwrap())
        .map(|r| Q7Row {
            key: validity(result, key, r).then(|| keys[r]),
            reported: validity(result, reported, r).then(|| reports[r].clone()),
            line: validity(result, line, r).then(|| lines[r]),
            ratio: validity(result, ratio, r).then(|| ratios[r]),
            line_error: 0.0,
            ratio_error: 0.0,
        })
        .collect();
    let pool: Vec<_> = expected["rows"]
        .as_array()
        .unwrap()
        .iter()
        .chain(expected["omitted_rows"].as_array().unwrap())
        .map(|row| {
            let number = |c: usize| {
                (!row[names[c]].is_null())
                    .then(|| f64::from_bits(parse_bits(&row[names[c]]["ieee754_bits"])))
            };
            let error = |c: usize| {
                if row[names[c]].is_null() {
                    0.0
                } else {
                    row[names[c]]["absolute_error"].as_f64().unwrap()
                }
            };
            Q7Row {
                key: row[names[key]].as_i64(),
                reported: row[names[reported]]["text"].as_str().map(str::to_owned),
                line: number(line),
                ratio: number(ratio),
                line_error: error(line),
                ratio_error: error(ratio),
            }
        })
        .collect();
    assert!(
        q7_rows_agree(
            &actual,
            &pool,
            usize::try_from(expected["row_count"].as_u64().unwrap()).unwrap()
        ),
        "Q7 values, actual-key order or LIMIT completeness differs: {actual:?}"
    );
}

#[test]
fn metric_rows_keep_units_order_identity_and_limit() {
    let row = |key, line, ratio| Q7Row {
        key: Some(key),
        reported: Some("2.00000".into()),
        line: Some(line),
        ratio: Some(ratio),
        line_error: 1e-9,
        ratio_error: 1e-14,
    };
    let pool = vec![row(1, 1.0, 2.0), row(2, 1.0, 2.0), row(3, 2.0, 1.0)];
    assert!(q7_rows_agree(&pool[..2], &pool, 2));
    let mut shifted = vec![pool[1].clone(), pool[0].clone()];
    shifted[0].ratio = Some(f64::from_bits(2.0_f64.to_bits() + 1));
    for row in &mut shifted {
        row.line_error = 0.0;
        row.ratio_error = 0.0;
    }
    assert!(q7_rows_agree(&shifted, &pool, 2));
    assert!(!q7_rows_agree(
        &[pool[1].clone(), pool[0].clone()],
        &pool,
        2
    ));
    assert!(q7_rows_agree(&shifted[..1], &pool, 1));
    assert!(!q7_rows_agree(&pool[2..], &pool, 1));
    assert!(!q7_rows_agree(
        &[pool[0].clone(), pool[0].clone()],
        &pool,
        2
    ));
    assert!(metric_cell(Some(1e-25 + 5e-10), Some(1e-25), 1.1112e-9));
    assert!(!metric_cell(Some(2e-9), Some(1e-25), 1.1112e-9));
    assert!(!metric_cell(Some(5e-15), Some(9e-156), 1e-169));
    assert!(!metric_cell(Some(1e-300), Some(0.0), 0.0));
    assert!(!metric_cell(Some(-0.0), Some(0.0), 0.0));
}

/// The historical SF1 answer normalizes every result column except the key to
/// float64.  Product execution retains reported_distance_m as Numeric, so this
/// comparison converts only at the donor-oracle boundary.
pub fn assert_sf1(result: &GroupedHostResult, oracle_tsv: &str) {
    assert_eq!(result.row_count(), 100);
    let fields = result
        .columns()
        .iter()
        .map(|column| column.field())
        .collect::<Vec<_>>();
    assert_eq!(
        fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        CANONICAL_FIELDS
    );
    assert_eq!(fields[0].value_type, ValueType::int64(false));
    assert_eq!(fields[1].value_type, ValueType::decimal(15, 5, false));
    assert_eq!(fields[2].value_type, ValueType::float64(false));
    assert_eq!(fields[3].value_type, ValueType::float64(true));

    let keys = int64_values(result, 0);
    let reported = numeric_values(result, 1);
    let lines = float64_values(result, 2);
    let ratios = float64_values(result, 3);
    let oracle = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(
        oracle[0],
        "t_tripkey\treported_distance_m\tline_distance_m\tdetour_ratio"
    );
    assert_eq!(oracle.len(), 101);
    for row in 0..keys.len() {
        for column in 0..4 {
            assert!(validity(result, column, row));
        }
    }
    let mut used = std::collections::HashSet::new();
    let actual: Vec<_> = (0..keys.len())
        .map(|r| Q7Row {
            key: Some(keys[r]),
            reported: Some(reported[r].clone()),
            line: Some(lines[r]),
            ratio: Some(ratios[r]),
            line_error: 0.0,
            ratio_error: 0.0,
        })
        .collect();
    assert!(actual
        .windows(2)
        .all(|r| q7_order(&r[0], &r[1]) != std::cmp::Ordering::Greater));
    for (row, key) in keys.iter().enumerate() {
        assert!(used.insert(key), "duplicate SF1 key");
        let line = oracle[1..]
            .iter()
            .find(|line| line.split('\t').next().unwrap().parse::<i64>().unwrap() == *key)
            .expect("SF1 identity outside retained answer; boundary alternative unproven");
        let expected = line.split('\t').collect::<Vec<_>>();
        assert_eq!(expected.len(), 4);
        assert_eq!(keys[row], expected[0].parse::<i64>().unwrap());
        assert_printed_float(
            reported[row].parse::<f64>().unwrap(),
            expected[1],
            "reported_distance_m",
            row,
            0.0,
        );
        let reference_line = expected[2].parse::<f64>().unwrap();
        let reference_ratio = expected[3].parse::<f64>().unwrap();
        let printed_line = printed_float_quantum(expected[2]);
        let mut line_error =
            1e-14 * ((reference_line.abs() + printed_line) * 0.000009).max(1.0) / 0.000009;
        line_error += 4.0 * f64::EPSILON * (reference_line.abs() + line_error);
        let denominator_error = line_error + printed_line;
        let ratio_error = if denominator_error >= reference_line.abs() {
            f64::INFINITY
        } else {
            let error = reference_ratio.abs() * denominator_error
                / (reference_line.abs() - denominator_error)
                + printed_float_quantum(expected[1]) / (reference_line.abs() - denominator_error);
            error + 4.0 * f64::EPSILON * (reference_ratio.abs() + error)
        };
        assert_printed_float(lines[row], expected[2], "line_distance_m", row, line_error);
        assert_printed_float(ratios[row], expected[3], "detour_ratio", row, ratio_error);
    }
}

fn printed_float_quantum(text: &str) -> f64 {
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    let (mantissa, exponent) = unsigned.find(['e', 'E']).map_or((unsigned, 0), |offset| {
        (
            &unsigned[..offset],
            unsigned[offset + 1..].parse::<i32>().unwrap(),
        )
    });
    let fractional = mantissa.split_once('.').map_or("", |(_, value)| value);
    10.0_f64.powi(exponent - i32::try_from(fractional.len()).unwrap())
}

fn assert_printed_float(
    actual: f64,
    expected_text: &str,
    field: &str,
    row: usize,
    propagated: f64,
) {
    let expected = expected_text.parse::<f64>().unwrap();
    assert!(actual.is_finite() && expected.is_finite());
    let tolerance =
        printed_float_quantum(expected_text) + 8.0 * f64::EPSILON * expected.abs() + propagated;
    assert!(
        (actual - expected).abs() <= tolerance,
        "SF1 {field} differs at ordered row {row}: actual {actual}, expected {expected_text}, tolerance {tolerance}"
    );
}
