// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The TSV writer's text for float8, date and timestamp values against the
//! text PostgreSQL prints for the same values.
//!
//! Replaying the checked-in `query-output-text` sweeps through
//! `write_tsv`: float8 values (Infinity, NaN, negative zero, subnormals, the
//! positional/scientific switch, every power of ten and of two, random bit
//! patterns, integers above 2^53 and exact decimal ties), dates (the year 1
//! BC/AD boundary, the Julian/Gregorian boundary, the range limits) and
//! timestamps. The generator keeps those boundary values in the sweeps. Expected text is `psql` output recorded by
//! `crates/execution/tests/fixtures/query-output-text`.

use cugeo_geometry_execution::{
    data::HostColumnValues,
    grouped_request::{GroupedHostColumn, GroupedHostResult},
    query_cli::write_tsv,
};
use cugeo_geometry_plan::{Field, FieldId, TimeUnit, ValueType};
use std::{fs, path::PathBuf, sync::Arc};

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/query-output-text")
        .join(name);
    fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn manifest_count(key: &str) -> usize {
    let manifest: serde_json::Value = serde_json::from_str(&fixture("manifest.json")).unwrap();
    manifest[key].as_u64().unwrap() as usize
}

/// The `(key, text)` rows of a sweep file.
fn sweep(name: &str, count_key: &str) -> Vec<(String, String)> {
    let rows: Vec<(String, String)> = fixture(name)
        .lines()
        .map(|line| {
            let (key, text) = line.split_once('\t').unwrap();
            (key.to_owned(), text.to_owned())
        })
        .collect();
    assert_eq!(rows.len(), manifest_count(count_key), "{name}");
    rows
}

/// What `write_tsv` prints, one line per row, for a one-column result.
fn printed(value_type: ValueType, values: HostColumnValues, rows: usize) -> Vec<String> {
    let column = GroupedHostColumn::new(
        Field {
            id: FieldId(1),
            name: "v".into(),
            value_type,
        },
        values,
        None,
    );
    let mut output = Vec::new();
    write_tsv(
        &GroupedHostResult::new(rows as u64, vec![column]),
        &mut output,
    )
    .unwrap();
    let text = String::from_utf8(output).unwrap();
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some("v"));
    lines.map(str::to_owned).collect()
}

fn assert_text(name: &str, rows: &[(String, String)], printed: &[String]) {
    assert_eq!(printed.len(), rows.len(), "{name}");
    let wrong: Vec<String> = rows
        .iter()
        .zip(printed)
        .filter(|((_, expected), actual)| expected != *actual)
        .take(10)
        .map(|((key, expected), actual)| format!("{key}: PostgreSQL {expected}, written {actual}"))
        .collect();
    assert!(wrong.is_empty(), "{name}:\n{}", wrong.join("\n"));
}

#[test]
fn float8_text_matches_postgresql() {
    let rows = sweep("float8-text.tsv", "float8_values");
    let values: Vec<f64> = rows.iter().map(|(key, _)| key.parse().unwrap()).collect();
    let printed = printed(
        ValueType::float64(false),
        HostColumnValues::Float64(Arc::from(values)),
        rows.len(),
    );
    assert_text("float8", &rows, &printed);
}

#[test]
fn date_text_matches_postgresql() {
    let rows = sweep("date-text.tsv", "date_values");
    let days: Vec<i32> = rows.iter().map(|(key, _)| key.parse().unwrap()).collect();
    let printed = printed(
        ValueType::date(false),
        HostColumnValues::Int32(Arc::from(days)),
        rows.len(),
    );
    assert_text("date", &rows, &printed);
}

#[test]
fn timestamp_text_matches_postgresql() {
    let rows = sweep("timestamp-text.tsv", "timestamp_values");
    let micros: Vec<i64> = rows.iter().map(|(key, _)| key.parse().unwrap()).collect();
    let printed = printed(
        ValueType::timestamp(TimeUnit::Microsecond, false),
        HostColumnValues::Int64(Arc::from(micros)),
        rows.len(),
    );
    assert_text("timestamp", &rows, &printed);
}
