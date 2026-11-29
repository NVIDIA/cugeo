// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::overlay_tolerance;
use cugeo_geometry_execution::{data::HostColumnValues, grouped_request::GroupedHostResult};
use cugeo_geometry_plan::ValueType;
use std::collections::HashMap;

/// The SF1 result's building pairs with both buildings' WKB.
const SF1_PAIRS: &str =
    include_str!("../../../../backends/cuda/tests/geometry/fixtures/spatialbench-q9-sf1.tsv");

pub const CANONICAL_FIELDS: [&str; 6] = [
    "building_1",
    "building_2",
    "area1",
    "area2",
    "overlap_area",
    "iou",
];
pub const RENAMED_FIELDS: [&str; 6] = [
    "common_area",
    "second_id",
    "overlap_ratio",
    "first_id",
    "east_area",
    "west_area",
];

#[derive(Clone, Copy, Debug)]
pub enum Layout {
    Canonical,
    Renamed,
}

impl Layout {
    fn fields(self) -> &'static [&'static str; 6] {
        match self {
            Self::Canonical => &CANONICAL_FIELDS,
            Self::Renamed => &RENAMED_FIELDS,
        }
    }

    /// Result ordinals for building_1, building_2, area1, area2,
    /// overlap_area, and iou respectively.
    fn semantic_ordinals(self) -> [usize; 6] {
        match self {
            Self::Canonical => [0, 1, 2, 3, 4, 5],
            Self::Renamed => [3, 1, 5, 4, 0, 2],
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

pub fn assert_contract(result: &GroupedHostResult, rows: u64) {
    assert_eq!(result.row_count(), rows);
    let fields = result
        .columns()
        .iter()
        .map(|column| column.field())
        .collect::<Vec<_>>();
    assert_eq!(fields.len(), CANONICAL_FIELDS.len());
    for (index, expected_name) in CANONICAL_FIELDS.iter().enumerate() {
        assert_eq!(fields[index].name, *expected_name);
        let expected_type = if index < 2 {
            ValueType::int64(true)
        } else {
            ValueType::float64(true)
        };
        assert_eq!(fields[index].value_type, expected_type);
    }
    let _ = int64_values(result, 0);
    let _ = int64_values(result, 1);
    for column in 2..6 {
        let _ = float64_values(result, column);
    }
}

/// The largest coordinate magnitude of each SF1 pair's two buildings, keyed
/// by (building_1, building_2): S of the overlay area tolerance.
fn sf1_scales() -> HashMap<(i64, i64), f64> {
    let mut lines = SF1_PAIRS.lines();
    assert_eq!(
        lines.next(),
        Some("building_1\tbuilding_2\toverlap_bits_le\tleft_wkb\tright_wkb")
    );
    lines
        .map(|line| {
            let fields = line.split('\t').collect::<Vec<_>>();
            assert_eq!(fields.len(), 5, "SF1 pair fields");
            let key = (
                fields[0].parse::<i64>().expect("building_1"),
                fields[1].parse::<i64>().expect("building_2"),
            );
            (key, wkb_scale(fields[3]).max(wkb_scale(fields[4])))
        })
        .collect()
}

/// The largest coordinate magnitude of a little-endian XY Polygon or
/// MultiPolygon WKB in hex; panics on any other input.
fn wkb_scale(hex: &str) -> f64 {
    let bytes = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("WKB hex"))
        .collect::<Vec<_>>();
    let mut reader = WkbReader {
        bytes: &bytes,
        at: 0,
    };
    let mut scale = 0.0_f64;
    match reader.header() {
        3 => reader.polygon(&mut scale),
        6 => {
            for _ in 0..reader.u32() {
                assert_eq!(reader.header(), 3, "MultiPolygon member");
                reader.polygon(&mut scale);
            }
        }
        kind => panic!("unexpected WKB type {kind}"),
    }
    assert_eq!(reader.at, bytes.len(), "WKB fully read");
    scale
}

struct WkbReader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl WkbReader<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let value = self.bytes[self.at..self.at + N].try_into().unwrap();
        self.at += N;
        value
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }
    fn header(&mut self) -> u32 {
        assert_eq!(self.take::<1>(), [1], "little-endian WKB");
        self.u32()
    }
    fn polygon(&mut self, scale: &mut f64) {
        for _ in 0..self.u32() {
            for _ in 0..2 * self.u32() {
                let value = f64::from_le_bytes(self.take());
                assert!(value.is_finite(), "finite WKB coordinate");
                *scale = scale.max(value.abs());
            }
        }
    }
}

/// Compare the complete SF1 result with the preserved donor text.
///
/// Keys and row order are exact. Each donor area lexeme is parsed to
/// binary64; area1, area2 and overlap_area lie within the overlay area
/// tolerance of it (8 eps x S^2, S the pair's largest coordinate
/// magnitude), and iou is the query's binary64 expression over the result's
/// own areas. Rust's `Display` spelling plays no part.
pub fn assert_sf1(result: &GroupedHostResult, oracle_tsv: &str) {
    let lines = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(
        lines.first().copied(),
        Some("building_1\tbuilding_2\tarea1\tarea2\toverlap_area\tiou")
    );
    assert_eq!(lines.len(), 38, "header plus all 37 SF1 rows");
    assert_contract(result, 37);

    let keys_1 = int64_values(result, 0);
    let keys_2 = int64_values(result, 1);
    let areas_1 = float64_values(result, 2);
    let areas_2 = float64_values(result, 3);
    let overlaps = float64_values(result, 4);
    let ious = float64_values(result, 5);
    let scales = sf1_scales();

    for (row, line) in lines[1..].iter().enumerate() {
        let expected = line.split('\t').collect::<Vec<_>>();
        assert_eq!(
            expected.len(),
            6,
            "oracle column count at ordered row {row}"
        );
        assert_all_valid(result, row);
        assert_eq!(
            keys_1[row],
            expected[0].parse::<i64>().expect("building_1 int64"),
            "building_1 at ordered row {row}"
        );
        assert_eq!(
            keys_2[row],
            expected[1].parse::<i64>().expect("building_2 int64"),
            "building_2 at ordered row {row}"
        );
        assert_sf1_row(
            [areas_1[row], areas_2[row], overlaps[row], ious[row]],
            &expected[2..],
            sf1_scale(&scales, keys_1[row], keys_2[row]),
            row,
        );
    }
    assert_order(keys_1, keys_2, ious);
}

fn sf1_scale(scales: &HashMap<(i64, i64), f64>, key_1: i64, key_2: i64) -> f64 {
    *scales
        .get(&(key_1, key_2))
        .unwrap_or_else(|| panic!("no SF1 pair geometry for ({key_1}, {key_2})"))
}

/// One SF1 row's area1, area2, overlap_area and iou against the donor's
/// four lexemes at scale `s`.
fn assert_sf1_row(actual: [f64; 4], expected_text: &[&str], s: f64, row: usize) {
    for (column, field) in ["area1", "area2", "overlap_area"].into_iter().enumerate() {
        let expected = expected_text[column]
            .parse::<f64>()
            .expect("finite float lexeme");
        assert!(
            overlay_tolerance::area_within(actual[column], expected, s),
            "{field} at ordered row {row}: {} is not within 8 eps x S^2 (S = {s}) of the donor's {}",
            actual[column],
            expected_text[column]
        );
    }
    let [area_1, area_2, overlap, iou] = actual;
    let union = area_1 + area_2 - overlap;
    let query = if overlap == 0.0 {
        0.0
    } else if union == 0.0 {
        1.0
    } else {
        overlap / union
    };
    assert_eq!(
        iou.to_bits(),
        query.to_bits(),
        "iou at ordered row {row} is not the query's expression over its areas"
    );
}

pub fn assert_small_exact(result: &GroupedHostResult, expected: &serde_json::Value) {
    let rows = expected["rows"].as_array().expect("small rows");
    assert_contract(result, u64::try_from(rows.len()).unwrap());

    let keys_1 = int64_values(result, 0);
    let keys_2 = int64_values(result, 1);
    let areas_1 = float64_values(result, 2);
    let areas_2 = float64_values(result, 3);
    let overlaps = float64_values(result, 4);
    let ious = float64_values(result, 5);
    for (row, expected) in rows.iter().enumerate() {
        assert_all_valid(result, row);
        assert_eq!(keys_1[row], expected["building_1"].as_i64().unwrap());
        assert_eq!(keys_2[row], expected["building_2"].as_i64().unwrap());
        assert_float_json(areas_1[row], &expected["area1"], "area1", row);
        assert_float_json(areas_2[row], &expected["area2"], "area2", row);
        assert_float_json(
            overlaps[row],
            &expected["overlap_area"],
            "overlap_area",
            row,
        );
        assert_float_json(ious[row], &expected["iou"], "iou", row);
    }
    assert_order(keys_1, keys_2, ious);
}

/// Compare the complete checked-in public local-file result. The renamed
/// layout deliberately changes every public field name and reorders the six
/// semantic values; the oracle rows retain canonical semantic keys so that
/// equivalence is explicit rather than presentation-dependent.
pub fn assert_local_exact(
    result: &GroupedHostResult,
    expected: &serde_json::Value,
    layout: Layout,
) {
    let rows = expected["rows"].as_array().expect("local rows");
    assert_eq!(result.row_count(), u64::try_from(rows.len()).unwrap());
    assert_eq!(result.columns().len(), 6);
    let fields = result
        .columns()
        .iter()
        .map(|column| column.field())
        .collect::<Vec<_>>();
    let schema = expected["result_schema"]
        .as_array()
        .expect("local result schema");
    assert_eq!(schema.len(), 6);
    for (ordinal, ((field, oracle), expected_name)) in
        fields.iter().zip(schema).zip(layout.fields()).enumerate()
    {
        assert_eq!(
            field.name, *expected_name,
            "field name at ordinal {ordinal}"
        );
        assert_eq!(oracle["name"], *expected_name);
        let nullable = oracle["nullable"].as_bool().expect("schema nullable");
        let expected_type = match oracle["type"].as_str().expect("schema type") {
            "int64" => ValueType::int64(nullable),
            "float64" => ValueType::float64(nullable),
            value => panic!("unexpected Q9 oracle type {value}"),
        };
        assert_eq!(
            field.value_type, expected_type,
            "field type at ordinal {ordinal}"
        );
    }

    let [key_1_column, key_2_column, area_1_column, area_2_column, overlap_column, iou_column] =
        layout.semantic_ordinals();
    let keys_1 = int64_values(result, key_1_column);
    let keys_2 = int64_values(result, key_2_column);
    let areas_1 = float64_values(result, area_1_column);
    let areas_2 = float64_values(result, area_2_column);
    let overlaps = float64_values(result, overlap_column);
    let ious = float64_values(result, iou_column);
    for (row, expected) in rows.iter().enumerate() {
        for column in 0..6 {
            assert!(
                validity(result, column, row),
                "Q9 filtered result must be valid at column {column}, ordered row {row}"
            );
        }
        assert_eq!(keys_1[row], expected["building_1"].as_i64().unwrap());
        assert_eq!(keys_2[row], expected["building_2"].as_i64().unwrap());
        assert_float_bits(areas_1[row], &expected["area1"], "area1", row);
        assert_float_bits(areas_2[row], &expected["area2"], "area2", row);
        assert_float_bits(
            overlaps[row],
            &expected["overlap_area"],
            "overlap_area",
            row,
        );
        assert_float_bits(ious[row], &expected["iou"], "iou", row);
    }
    assert_order(keys_1, keys_2, ious);
}

/// Parse public `cugeo-geometry-query` TSV and compare its typed values with the pinned
/// SF1 oracle as `assert_sf1` does. Float spelling is irrelevant; both sides
/// are parsed to binary64.
pub fn assert_sf1_tsv(actual_tsv: &str, oracle_tsv: &str) {
    let actual = actual_tsv.lines().collect::<Vec<_>>();
    let oracle = oracle_tsv.lines().collect::<Vec<_>>();
    assert_eq!(oracle.len(), 38, "header plus all 37 SF1 rows");
    assert_eq!(actual.len(), oracle.len(), "complete Q9 TSV row count");
    assert_eq!(actual[0], CANONICAL_FIELDS.join("\t"));
    assert_eq!(oracle[0], actual[0]);

    let mut keys_1 = Vec::with_capacity(37);
    let mut keys_2 = Vec::with_capacity(37);
    let mut ious = Vec::with_capacity(37);
    let scales = sf1_scales();
    for row in 0..37 {
        let actual_values = actual[row + 1].split('\t').collect::<Vec<_>>();
        let expected_values = oracle[row + 1].split('\t').collect::<Vec<_>>();
        assert_eq!(actual_values.len(), 6, "actual column count at row {row}");
        assert_eq!(expected_values.len(), 6, "oracle column count at row {row}");
        assert!(
            actual_values.iter().all(|value| *value != "\\N"),
            "Q9 SF1 result is non-null at row {row}"
        );
        let key_1 = actual_values[0].parse::<i64>().expect("building_1 int64");
        let key_2 = actual_values[1].parse::<i64>().expect("building_2 int64");
        assert_eq!(key_1, expected_values[0].parse::<i64>().unwrap());
        assert_eq!(key_2, expected_values[1].parse::<i64>().unwrap());
        keys_1.push(key_1);
        keys_2.push(key_2);
        let floats: [f64; 4] = std::array::from_fn(|column| {
            actual_values[column + 2]
                .parse::<f64>()
                .expect("finite actual float")
        });
        assert_sf1_row(
            floats,
            &expected_values[2..],
            sf1_scale(&scales, key_1, key_2),
            row,
        );
        ious.push(floats[3]);
    }
    assert_order(&keys_1, &keys_2, &ious);
}

/// Validate the profile the public CLI writes for a complete query, whatever
/// plan Select chose. Discovery, the stage program and the end-to-end event
/// appear once; the `select`, `parquet_read` and `wkb_decode` events at least
/// once, and the first of each in pipeline order. Every timing is a finite,
/// non-negative number. Each `select` event names its plan (`selection`) and
/// its fused implementations (`fused`). Every Parquet read and WKB decode
/// covers `expected_source_rows` rows, and the stage program publishes
/// `expected_final_rows`.
pub fn assert_complete_profile(stderr: &str, expected_source_rows: u64, expected_final_rows: u64) {
    let events = stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|event| event["cugeo_geometry_cudf_query_profile"].as_u64() == Some(1))
        .collect::<Vec<_>>();
    let all = |stage: &str| {
        let matching = events
            .iter()
            .filter(|event| event["stage"].as_str() == Some(stage))
            .collect::<Vec<_>>();
        assert!(!matching.is_empty(), "a {stage} profile event: {stderr}");
        matching
    };
    let event = |stage: &str| {
        let matching = all(stage);
        assert_eq!(matching.len(), 1, "one {stage} profile event: {stderr}");
        matching[0]
    };
    let elapsed = |event: &serde_json::Value, field: &str| {
        let value = event[field]
            .as_f64()
            .unwrap_or_else(|| panic!("profile field {field} must be a JSON number: {event}"));
        assert!(value.is_finite() && value >= 0.0, "profile field {field}");
    };
    let count = |event: &serde_json::Value, field: &str| {
        event[field]
            .as_u64()
            .unwrap_or_else(|| panic!("profile field {field} must be u64: {event}"))
    };

    elapsed(event("schema_discovery"), "elapsed_ms");
    for select in all("select") {
        assert!(
            select["selection"].is_string(),
            "select names its plan: {select}"
        );
        assert!(
            select["fused"]
                .as_array()
                .is_some_and(|fused| fused.iter().all(serde_json::Value::is_string)),
            "select lists its fused implementations: {select}"
        );
    }
    for stage in ["parquet_read", "wkb_decode"] {
        for event in all(stage) {
            elapsed(event, "elapsed_ms");
            assert_eq!(
                count(event, "rows"),
                expected_source_rows,
                "{stage}: {event}"
            );
        }
    }
    let program = event("operator");
    assert_eq!(program["operator"], "stage_program");
    elapsed(program, "elapsed_ms");
    assert_eq!(
        count(program, "result_rows"),
        expected_final_rows,
        "result_rows: {program}"
    );
    elapsed(event("end_to_end"), "elapsed_ms");

    let position = |stage: &str| {
        events
            .iter()
            .position(|event| event["stage"].as_str() == Some(stage))
            .unwrap()
    };
    let order = [
        "schema_discovery",
        "select",
        "parquet_read",
        "wkb_decode",
        "operator",
        "end_to_end",
    ];
    for pair in order.windows(2) {
        assert!(
            position(pair[0]) < position(pair[1]),
            "{} before {}: {stderr}",
            pair[0],
            pair[1]
        );
    }
}

fn assert_all_valid(result: &GroupedHostResult, row: usize) {
    for (column, name) in CANONICAL_FIELDS.iter().enumerate() {
        assert!(
            validity(result, column, row),
            "Q9 rejects null result values: {} at ordered row {row}",
            name
        );
    }
}

fn assert_float_json(actual: f64, expected: &serde_json::Value, field: &str, row: usize) {
    let text = expected["text"].as_str().expect("float text");
    let expected_bits =
        u64::from_str_radix(expected["ieee754_bits"].as_str().expect("float bits"), 16)
            .expect("hexadecimal float bits");
    let parsed = text.parse::<f64>().expect("float text parses");
    assert!(parsed.is_finite(), "small fixture {field} must be finite");
    assert_eq!(
        parsed.to_bits(),
        expected_bits,
        "small fixture {field} text/bits integrity at ordered row {row}"
    );
    assert!(
        actual.is_finite(),
        "Q9 rejects non-finite {field} at ordered row {row}"
    );
    assert_eq!(
        actual.to_bits(),
        expected_bits,
        "{field} IEEE-754 bits at ordered row {row}"
    );
}

fn assert_float_bits(actual: f64, expected: &serde_json::Value, field: &str, row: usize) {
    let expected_bits =
        u64::from_str_radix(expected["ieee754_bits"].as_str().expect("float bits"), 16)
            .expect("hexadecimal float bits");
    assert!(
        actual.is_finite(),
        "Q9 rejects non-finite {field} at ordered row {row}"
    );
    assert_eq!(
        actual.to_bits(),
        expected_bits,
        "{field} IEEE-754 bits at ordered row {row}"
    );
}

fn assert_order(keys_1: &[i64], keys_2: &[i64], ious: &[f64]) {
    for row in 1..ious.len() {
        assert!(
            ious[row - 1] > ious[row]
                || (ious[row - 1].to_bits() == ious[row].to_bits()
                    && (keys_1[row - 1], keys_2[row - 1]) <= (keys_1[row], keys_2[row])),
            "Q9 order at row {row} must be iou DESC, building_1 ASC, building_2 ASC"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{
        assert_complete_profile, assert_sf1, assert_sf1_tsv, assert_small_exact, sf1_scales,
        CANONICAL_FIELDS,
    };
    use cugeo_geometry_execution::{
        data::HostColumnValues,
        grouped_request::{GroupedHostColumn, GroupedHostResult},
    };
    use cugeo_geometry_plan::{Field, FieldId, ValueType};

    const SMALL: &str = include_str!("../fixtures/spatialbench-q9/small-expected.json");
    const SF1: &str = include_str!("../fixtures/spatialbench-q9/sf1-expected.tsv");

    fn bits(value: &serde_json::Value) -> f64 {
        f64::from_bits(u64::from_str_radix(value["ieee754_bits"].as_str().unwrap(), 16).unwrap())
    }

    fn result_from_rows(
        rows: &[serde_json::Value],
        override_iou: Option<(usize, f64)>,
        invalid: Option<(usize, usize)>,
    ) -> GroupedHostResult {
        let field = |id, name: &str, value_type| Field {
            id: FieldId(id),
            name: name.into(),
            value_type,
        };
        let keys_1 = rows
            .iter()
            .map(|row| row["building_1"].as_i64().unwrap())
            .collect::<Vec<_>>();
        let keys_2 = rows
            .iter()
            .map(|row| row["building_2"].as_i64().unwrap())
            .collect::<Vec<_>>();
        let float_column = |name: &str| rows.iter().map(|row| bits(&row[name])).collect::<Vec<_>>();
        let areas_1 = float_column("area1");
        let areas_2 = float_column("area2");
        let overlaps = float_column("overlap_area");
        let mut ious = float_column("iou");
        if let Some((row, value)) = override_iou {
            ious[row] = value;
        }
        let validity = |column| {
            invalid.and_then(|(invalid_column, invalid_row)| {
                (column == invalid_column).then(|| {
                    let mut values = vec![1_u8; rows.len()];
                    values[invalid_row] = 0;
                    values
                })
            })
        };
        GroupedHostResult::new(
            u64::try_from(rows.len()).unwrap(),
            vec![
                GroupedHostColumn::new(
                    field(0, CANONICAL_FIELDS[0], ValueType::int64(true)),
                    HostColumnValues::Int64(keys_1.into()),
                    validity(0),
                ),
                GroupedHostColumn::new(
                    field(1, CANONICAL_FIELDS[1], ValueType::int64(true)),
                    HostColumnValues::Int64(keys_2.into()),
                    validity(1),
                ),
                GroupedHostColumn::new(
                    field(2, CANONICAL_FIELDS[2], ValueType::float64(true)),
                    HostColumnValues::Float64(areas_1.into()),
                    validity(2),
                ),
                GroupedHostColumn::new(
                    field(3, CANONICAL_FIELDS[3], ValueType::float64(true)),
                    HostColumnValues::Float64(areas_2.into()),
                    validity(3),
                ),
                GroupedHostColumn::new(
                    field(4, CANONICAL_FIELDS[4], ValueType::float64(true)),
                    HostColumnValues::Float64(overlaps.into()),
                    validity(4),
                ),
                GroupedHostColumn::new(
                    field(5, CANONICAL_FIELDS[5], ValueType::float64(true)),
                    HostColumnValues::Float64(ious.into()),
                    validity(5),
                ),
            ],
        )
    }

    fn sf1_result() -> GroupedHostResult {
        result_from_rows(&sf1_rows(), None, None)
    }

    fn sf1_rows() -> Vec<serde_json::Value> {
        SF1
            .lines()
            .skip(1)
            .map(|line| {
                let values = line.split('\t').collect::<Vec<_>>();
                serde_json::json!({
                    "building_1": values[0].parse::<i64>().unwrap(),
                    "building_2": values[1].parse::<i64>().unwrap(),
                    "area1": { "ieee754_bits": format!("{:016x}", values[2].parse::<f64>().unwrap().to_bits()) },
                    "area2": { "ieee754_bits": format!("{:016x}", values[3].parse::<f64>().unwrap().to_bits()) },
                    "overlap_area": { "ieee754_bits": format!("{:016x}", values[4].parse::<f64>().unwrap().to_bits()) },
                    "iou": { "ieee754_bits": format!("{:016x}", values[5].parse::<f64>().unwrap().to_bits()) }
                })
            })
            .collect::<Vec<_>>()
    }

    /// SF1 rows with row 0's area1 moved by `delta` and its iou recomputed
    /// by the query's expression.
    fn sf1_moved_area(delta: f64) -> GroupedHostResult {
        let mut rows = sf1_rows();
        let area_1 = bits(&rows[0]["area1"]) + delta;
        let area_2 = bits(&rows[0]["area2"]);
        let overlap = bits(&rows[0]["overlap_area"]);
        let iou = overlap / (area_1 + area_2 - overlap);
        rows[0]["area1"]["ieee754_bits"] = format!("{:016x}", area_1.to_bits()).into();
        rows[0]["iou"]["ieee754_bits"] = format!("{:016x}", iou.to_bits()).into();
        result_from_rows(&rows, None, None)
    }

    fn complete_profile(selection: &str, source_rows: u64, result_rows: u64) -> String {
        [
            r#"{"cugeo_geometry_cudf_query_profile":1,"stage":"schema_discovery","elapsed_ms":1.0}"#.to_owned(),
            format!(
                r#"{{"cugeo_geometry_cudf_query_profile":1,"selection":"{selection}","fused":[],"stage":"select"}}"#
            ),
            format!(
                r#"{{"cugeo_geometry_cudf_query_profile":1,"stage":"parquet_read","rows":{source_rows},"columns":2,"elapsed_ms":2.0}}"#
            ),
            format!(
                r#"{{"cugeo_geometry_cudf_query_profile":1,"stage":"wkb_decode","rows":{source_rows},"payload_bytes":500,"elapsed_ms":3.0}}"#
            ),
            format!(
                r#"{{"cugeo_geometry_cudf_query_profile":1,"stage":"operator","operator":"stage_program","elapsed_ms":4.0,"result_rows":{result_rows}}}"#
            ),
            r#"{"cugeo_geometry_cudf_query_profile":1,"stage":"end_to_end","elapsed_ms":20.0}"#.to_owned(),
        ]
        .join("\n")
    }

    const SELECTION: &str =
        "stage:READ,READ,PROJECT,PROJECT,SPATIAL_JOIN,PROJECT,PROJECT,TOP_K,RESULT";

    #[test]
    fn small_fixture_covers_case_precedence_ties_and_bounded_topk() {
        let expected: serde_json::Value = serde_json::from_str(SMALL).unwrap();
        let rows = expected["rows"].as_array().unwrap();
        assert_eq!(expected["limit"], 5);
        assert_eq!(rows[0]["case"], "union_zero");
        assert_eq!(rows[4]["case"], "overlap_negative_zero");

        for row in rows {
            let area1 = bits(&row["area1"]);
            let area2 = bits(&row["area2"]);
            let overlap = bits(&row["overlap_area"]);
            let union = area1 + area2 - overlap;
            let calculated = if overlap == 0.0 {
                0.0
            } else if union == 0.0 {
                1.0
            } else {
                overlap / union
            };
            assert_eq!(calculated.to_bits(), bits(&row["iou"]).to_bits());
        }
        assert_eq!(
            bits(&rows[4]["overlap_area"]).to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(bits(&rows[4]["iou"]).to_bits(), 0.0_f64.to_bits());
        let precedence_area1 = bits(&rows[4]["area1"]);
        let precedence_area2 = bits(&rows[4]["area2"]);
        let precedence_overlap = bits(&rows[4]["overlap_area"]);
        let precedence_union = precedence_area1 + precedence_area2 - precedence_overlap;
        assert_eq!(precedence_overlap, 0.0, "overlap-zero guard is true");
        assert_eq!(precedence_union, 0.0, "union-zero guard is also true");
        let overlap_first = if precedence_overlap == 0.0 {
            0.0
        } else if precedence_union == 0.0 {
            1.0
        } else {
            precedence_overlap / precedence_union
        };
        let union_first_mutant = if precedence_union == 0.0 {
            1.0
        } else if precedence_overlap == 0.0 {
            0.0
        } else {
            precedence_overlap / precedence_union
        };
        assert_eq!(overlap_first.to_bits(), bits(&rows[4]["iou"]).to_bits());
        assert_ne!(
            union_first_mutant.to_bits(),
            bits(&rows[4]["iou"]).to_bits(),
            "reversing the canonical CASE guards must be observable"
        );

        let mut candidates = rows.iter().collect::<Vec<_>>();
        candidates.push(&expected["discarded_after_limit"]);
        candidates.sort_by(|left, right| {
            bits(&right["iou"])
                .total_cmp(&bits(&left["iou"]))
                .then_with(|| {
                    left["building_1"]
                        .as_i64()
                        .cmp(&right["building_1"].as_i64())
                })
                .then_with(|| {
                    left["building_2"]
                        .as_i64()
                        .cmp(&right["building_2"].as_i64())
                })
        });
        assert_eq!(
            candidates[..5]
                .iter()
                .map(|row| (row["building_1"].as_i64(), row["building_2"].as_i64()))
                .collect::<Vec<_>>(),
            rows.iter()
                .map(|row| (row["building_1"].as_i64(), row["building_2"].as_i64()))
                .collect::<Vec<_>>()
        );

        assert_small_exact(&result_from_rows(rows, None, None), &expected);
    }

    #[test]
    fn complete_sf1_verifier_accepts_the_donor_rows() {
        assert_sf1(&sf1_result(), SF1);
    }

    #[test]
    fn sf1_scales_cover_every_row() {
        let scales = sf1_scales();
        for line in SF1.lines().skip(1) {
            let values = line.split('\t').collect::<Vec<_>>();
            let key = (values[0].parse().unwrap(), values[1].parse().unwrap());
            assert!(scales.get(&key).is_some_and(|s| s.is_finite() && *s > 0.0));
        }
    }

    #[test]
    fn sf1_verifier_accepts_an_area_within_the_tolerance() {
        let s = sf1_scales()[&(7562, 18534)];
        assert_sf1(&sf1_moved_area(4.0 * f64::EPSILON * s * s), SF1);
    }

    #[test]
    #[should_panic(expected = "area1 at ordered row 0")]
    fn sf1_verifier_rejects_an_area_beyond_the_tolerance() {
        let s = sf1_scales()[&(7562, 18534)];
        assert_sf1(&sf1_moved_area(16.0 * f64::EPSILON * s * s), SF1);
    }

    #[test]
    #[should_panic(expected = "iou at ordered row 0 is not the query's expression")]
    fn sf1_verifier_rejects_an_iou_not_from_its_areas() {
        let mut rows = sf1_rows();
        let iou = bits(&rows[0]["iou"]);
        rows[0]["iou"]["ieee754_bits"] =
            format!("{:016x}", f64::from_bits(iou.to_bits() + 1).to_bits()).into();
        assert_sf1(&result_from_rows(&rows, None, None), SF1);
    }

    #[test]
    #[should_panic(expected = "Q9 rejects null result values")]
    fn result_verifier_rejects_nulls() {
        let expected: serde_json::Value = serde_json::from_str(SMALL).unwrap();
        let rows = expected["rows"].as_array().unwrap();
        assert_small_exact(&result_from_rows(rows, None, Some((5, 0))), &expected);
    }

    #[test]
    #[should_panic(expected = "Q9 rejects non-finite iou")]
    fn result_verifier_rejects_nan() {
        let expected: serde_json::Value = serde_json::from_str(SMALL).unwrap();
        let rows = expected["rows"].as_array().unwrap();
        assert_small_exact(
            &result_from_rows(rows, Some((0, f64::NAN)), None),
            &expected,
        );
    }

    #[test]
    #[should_panic(expected = "iou IEEE-754 bits")]
    fn result_verifier_distinguishes_signed_zero() {
        let expected: serde_json::Value = serde_json::from_str(SMALL).unwrap();
        let rows = expected["rows"].as_array().unwrap();
        assert_small_exact(&result_from_rows(rows, Some((4, -0.0)), None), &expected);
    }

    #[test]
    fn rust_display_is_not_the_donor_tsv_format() {
        let source = "2.4373780229964538e-05";
        let value = source.parse::<f64>().unwrap();
        assert_eq!(format!("{value}"), "0.000024373780229964538");
        assert_ne!(format!("{value}"), source);
    }

    #[test]
    fn public_tsv_parser_compares_binary64_not_spelling() {
        let actual = SF1
            .lines()
            .map(|line| {
                if line.starts_with("building_1") {
                    return line.to_owned();
                }
                line.split('\t')
                    .enumerate()
                    .map(|(column, value)| {
                        if column < 2 {
                            value.to_owned()
                        } else {
                            value.parse::<f64>().unwrap().to_string()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\t")
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert_sf1_tsv(&actual, SF1);
    }

    #[test]
    fn complete_profile_accepts_every_plan() {
        for selection in [
            SELECTION,
            "stage:READ,READ,SPATIAL_JOIN,PROJECT,TOP_K,RESULT",
        ] {
            assert_complete_profile(&complete_profile(selection, 17, 100), 17, 100);
        }
    }

    #[test]
    #[should_panic(expected = "result_rows")]
    fn complete_profile_rejects_another_result_row_count() {
        assert_complete_profile(&complete_profile(SELECTION, 17, 99), 17, 100);
    }

    #[test]
    #[should_panic(expected = "parquet_read")]
    fn complete_profile_rejects_the_wrong_source_scale() {
        assert_complete_profile(&complete_profile(SELECTION, 16, 100), 17, 100);
    }

    #[test]
    fn complete_profile_requires_every_stage_event() {
        let profile = complete_profile(SELECTION, 17, 100);
        for stage in [
            "schema_discovery",
            "select",
            "parquet_read",
            "wkb_decode",
            "operator",
            "end_to_end",
        ] {
            let missing = profile
                .lines()
                .filter(|line| !line.contains(&format!("\"stage\":\"{stage}\"")))
                .collect::<Vec<_>>()
                .join("\n");
            let rejected = std::panic::catch_unwind(|| assert_complete_profile(&missing, 17, 100));
            assert!(
                rejected.is_err(),
                "a profile without {stage} must be rejected"
            );
        }
    }

    #[test]
    #[should_panic(expected = "select lists its fused implementations")]
    fn complete_profile_requires_the_fused_list() {
        let profile = complete_profile(SELECTION, 17, 100).replace("\"fused\":[],", "");
        assert_complete_profile(&profile, 17, 100);
    }

    #[test]
    #[should_panic(expected = "wkb_decode before operator")]
    fn complete_profile_rejects_events_out_of_order() {
        let mut lines = complete_profile(SELECTION, 17, 100)
            .lines()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        lines.swap(3, 4);
        assert_complete_profile(&lines.join("\n"), 17, 100);
    }
}
