// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! A CSV text column with Int64 (large string) offsets is read like one with
//! Int32 offsets. libcudf's CSV reader chooses Int64 offsets for a strings
//! column above LIBCUDF_LARGE_STRINGS_THRESHOLD bytes (read on every use),
//! so a 1-byte threshold gives every non-empty text column Int64 offsets
//! without a 2 GiB file. The oracle is computed here from the generated rows,
//! as in `csv_query_live.rs`. The threshold is process environment, so the
//! module holds exactly one test, which tools/live_tests.py runs alone in its
//! process.
//!
//! NULL names are unquoted empty fields. Empty text is not covered: the CSV
//! source contract (`api.h`, `docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md`) does not
//! define how an empty field reads, so it has no oracle.

use cugeo_geometry_execution::{
    grouped_request::GroupedHostResult,
    query_cli::{execute_local_file_query, LocalFileQueryRequest, NativeQueryBootstrap},
    source::{CsvGeometry, CsvSourceOptions, LocalFileCatalog},
};
use std::{collections::BTreeMap, fmt::Write as _, fs, path::Path};

const THRESHOLD: &str = "LIBCUDF_LARGE_STRINGS_THRESHOLD";
const CENTER: (f64, f64) = (5.0, 5.0);
const RADIUS: f64 = 2.5;

/// One generated row: id, name (None for NULL) and XY.
type Row = (i64, Option<String>, (f64, f64));

/// Row `id`: a NULL name for every eleventh row, else a name of one of seven
/// groups that holds the delimiter, a doubled quote and a two-byte UTF-8
/// character; and a Point on a grid whose distances to `CENTER` are never
/// within 1e-6 of `RADIUS`.
fn rows() -> Vec<Row> {
    (1..=240_i64)
        .map(|id| {
            let name = (id % 11 != 0)
                .then(|| format!("café {}, \"lot\" {}", id % 7, "x".repeat((id % 5) as usize)));
            let point = (
                (id % 16) as f64 * 0.625 + 0.3,
                (id / 16) as f64 * 0.625 + 0.2,
            );
            (id, name, point)
        })
        .collect()
}

fn write_csv(path: &Path, rows: &[Row]) {
    let mut text = String::from("id,name,lon,lat\n");
    for (id, name, (x, y)) in rows {
        let field = name.as_ref().map_or_else(String::new, |name| {
            format!("\"{}\"", name.replace('"', "\"\""))
        });
        writeln!(text, "{id},{field},{x},{y}").unwrap();
    }
    fs::write(path, text).unwrap();
}

fn run(path: &Path, sql: &str, threshold: Option<&str>) -> GroupedHostResult {
    match threshold {
        Some(value) => std::env::set_var(THRESHOLD, value),
        None => std::env::remove_var(THRESHOLD),
    }
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_csv(
            "pts",
            path,
            CsvSourceOptions::new(
                CsvGeometry::PointXy {
                    x: "lon".into(),
                    y: "lat".into(),
                },
                0,
            ),
        )
        .unwrap();
    let request = LocalFileQueryRequest {
        sql: sql.to_owned(),
        sql_path: path.with_file_name("query.sql"),
        file_catalog: catalog,
    };
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let result = execute_local_file_query(&request, &bootstrap);
    std::env::remove_var(THRESHOLD);
    result.unwrap_or_else(|error| {
        panic!("CSV query must execute (threshold {threshold:?}): {error}\n{sql}")
    })
}

/// The text values of column `index`, None where its validity marks NULL.
fn names(result: &GroupedHostResult, index: usize) -> Vec<Option<String>> {
    let column = &result.columns()[index];
    let values = column.text_values().unwrap();
    let valid = |row: usize| column.validity().is_none_or(|bytes| bytes[row] != 0);
    (0..values.len())
        .map(|row| valid(row).then(|| values[row].clone()))
        .collect()
}

fn id_name_rows(result: &GroupedHostResult) -> Vec<(i64, Option<String>)> {
    let ids = result.columns()[0].int64_values().unwrap();
    ids.iter().copied().zip(names(result, 1)).collect()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn csv_text_with_int64_offsets_is_read_like_int32() {
    let directory =
        std::env::temp_dir().join(format!("sx-csv-large-offsets-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("points.csv");
    let rows = rows();
    write_csv(&path, &rows);

    // The text column is projected, filtered on by a spatial predicate and
    // returned.
    let distance_sql = format!(
        "SELECT p.id AS id, p.name AS name FROM pts p \
         WHERE ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromText('POINT ({} {})'), {RADIUS}) \
         ORDER BY id",
        CENTER.0, CENTER.1
    );
    let within = rows
        .iter()
        .filter(|(_, _, (x, y))| (x - CENTER.0).hypot(y - CENTER.1) <= RADIUS)
        .map(|(id, name, _)| (*id, name.clone()))
        .collect::<Vec<_>>();
    assert!(
        within.len() > 20 && within.len() < rows.len(),
        "the oracle selects some rows"
    );
    assert!(
        within.iter().any(|(_, name)| name.is_none()),
        "the selected rows include NULL names"
    );

    // The text column is compared with a constant.
    let wanted = rows[9].1.clone().unwrap();
    let equality_sql = format!(
        "SELECT p.id AS id, p.name AS name FROM pts p WHERE p.name = '{}' ORDER BY id",
        wanted.replace('\'', "''")
    );
    // A NULL name equals no constant.
    let equal = rows
        .iter()
        .filter(|(_, name, _)| name.as_deref() == Some(wanted.as_str()))
        .map(|(id, name, _)| (*id, name.clone()))
        .collect::<Vec<_>>();
    assert!(equal.len() > 1, "the constant matches duplicate names");

    // The text column is a grouping key and an output column; the NULL names
    // form one group.
    let group_sql = "SELECT p.name AS name, count(*) AS n FROM pts p GROUP BY p.name";
    let mut groups = BTreeMap::<Option<String>, i64>::new();
    for (_, name, _) in &rows {
        *groups.entry(name.clone()).or_default() += 1;
    }

    for threshold in [None, Some("1")] {
        assert_eq!(
            id_name_rows(&run(&path, &distance_sql, threshold)),
            within,
            "ST_DWithin rows (threshold {threshold:?})"
        );
        assert_eq!(
            id_name_rows(&run(&path, &equality_sql, threshold)),
            equal,
            "name equality rows (threshold {threshold:?})"
        );
        let grouped = run(&path, group_sql, threshold);
        let keys = names(&grouped, 0);
        let counts = grouped.columns()[1].int64_values().unwrap();
        assert_eq!(
            keys.len(),
            groups.len(),
            "one row per name (threshold {threshold:?})"
        );
        let observed = keys
            .into_iter()
            .zip(counts.iter().copied())
            .collect::<BTreeMap<_, _>>();
        assert_eq!(observed, groups, "name groups (threshold {threshold:?})");
    }
    fs::remove_dir_all(&directory).ok();
}
