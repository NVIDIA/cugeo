// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! ST_Distance and ST_DWithin of two Points from SQL, through the public
//! local-file path on the GPU, on every plan that measures them over the same
//! rows: per-row operands over an equality join's pairs, a constant operand
//! (an `ST_Point` literal or a one-row scalar subquery) on either side, the
//! equality join's DWithin residual and the keyless Point x Point DWithin
//! join, whole and in 3-row scan chunks.
//!
//! The agreement of those plans with the Point/Point value of
//! `backends/cuda/contracts/distance-pairs.md`, computed here: `+0`
//! only for finite IEEE-equal Points (`-0` equals `+0`), the gap itself for
//! distinct Points whose squared distance underflows, NULL for a Point with a
//! NaN or infinite coordinate (equal ones included), and DWithin TRUE when the
//! radius is at least the distance, every pair matching at `FLT_MAX`. The reference
//! 3.6.4 differs only on the underflowing gap, where it reports 0 and
//! DWithin(..., 0) TRUE (`docs/implementation/postgis-differences.md`).

use cugeo_geometry_execution::{
    data::HostColumnValues,
    grouped_request::GroupedHostResult,
    query_cli::{execute_local_file_query, LocalFileQueryRequest, NativeQueryBootstrap},
    source::{CsvGeometry, CsvSourceOptions, LocalFileCatalog},
};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const FLT_MAX: f64 = 3.402_823_466_385_288_6e38;
const INF: f64 = f64::INFINITY;

/// The `l` and `r` Point of each row id.
const POINTS: [((f64, f64), (f64, f64)); 7] = [
    ((0.0, 0.0), (0.0, 1e-170)),
    ((INF, 2.0), (INF, 2.0)),
    ((1.5, -2.0), (1.5, -2.0)),
    ((-INF, -INF), (-INF, -INF)),
    ((0.0, 0.0), (3.0, 4.0)),
    ((-0.0, 0.0), (0.0, 0.0)),
    ((f64::NAN, 1.0), (f64::NAN, 1.0)),
];

/// The contract's Point/Point distance; None is NULL. A sum of squares below
/// `f64::MIN_POSITIVE` is taken again on the differences scaled by `2^600`.
fn distance(p: (f64, f64), q: (f64, f64)) -> Option<f64> {
    if ![p.0, p.1, q.0, q.1].iter().all(|v| v.is_finite()) {
        return None;
    }
    if p == q {
        return Some(0.0);
    }
    let (up, down) = (f64::from_bits(1623 << 52), f64::from_bits(423 << 52));
    let (dx, dy) = (q.0 - p.0, q.1 - p.1);
    let d = if dx * dx + dy * dy < f64::MIN_POSITIVE {
        let (dx, dy) = (dx * up, dy * up);
        (dx * dx + dy * dy).sqrt() * down
    } else {
        (dx * dx + dy * dy).sqrt()
    };
    (d < FLT_MAX).then_some(d)
}

/// DWithin below and at `FLT_MAX`: a NULL distance is the `FLT_MAX` start.
fn within(p: (f64, f64), q: (f64, f64), radius: f64) -> bool {
    radius >= distance(p, q).unwrap_or(FLT_MAX)
}

fn hex_point((x, y): (f64, f64)) -> String {
    let mut bytes = vec![1u8, 1, 0, 0, 0];
    bytes.extend_from_slice(&x.to_le_bytes());
    bytes.extend_from_slice(&y.to_le_bytes());
    bytes.iter().fold(String::new(), |mut text, byte| {
        use std::fmt::Write;
        write!(text, "{byte:02x}").unwrap();
        text
    })
}

fn fixture() -> PathBuf {
    let directory =
        std::env::temp_dir().join(format!("sx-point-distance-plans-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    for (table, side) in [("l", 0), ("r", 1)] {
        let mut csv = String::from("id,k,wkb\n");
        for (id, pair) in POINTS.iter().enumerate() {
            let point = if side == 0 { pair.0 } else { pair.1 };
            csv += &format!("{id},0,{}\n", hex_point(point));
        }
        fs::write(directory.join(format!("{table}.csv")), csv).unwrap();
    }
    directory
}

fn run(directory: &Path, sql: &str) -> GroupedHostResult {
    let mut catalog = LocalFileCatalog::new();
    for table in ["l", "r"] {
        catalog
            .insert_csv(
                table,
                directory.join(format!("{table}.csv")),
                CsvSourceOptions::new(
                    CsvGeometry::HexWkb {
                        column: "wkb".into(),
                    },
                    0,
                ),
            )
            .unwrap();
    }
    run_catalog(directory, sql, catalog)
}

fn run_catalog(directory: &Path, sql: &str, catalog: LocalFileCatalog) -> GroupedHostResult {
    let request = LocalFileQueryRequest {
        sql: sql.to_owned(),
        sql_path: directory.join("query.sql"),
        file_catalog: catalog,
    };
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    execute_local_file_query(&request, &bootstrap)
        .unwrap_or_else(|error| panic!("the query must execute: {error}\n{sql}"))
}

fn ids(result: &GroupedHostResult, column: usize) -> Vec<usize> {
    let column = &result.columns()[column];
    assert!(column.validity().is_none_or(|v| v.iter().all(|&b| b != 0)));
    column
        .int64_values()
        .unwrap()
        .iter()
        .map(|&id| usize::try_from(id).unwrap())
        .collect()
}

/// The bits of each value, None for NULL.
fn distances(result: &GroupedHostResult, column: usize) -> Vec<Option<u64>> {
    let column = &result.columns()[column];
    let HostColumnValues::Float64(values) = column.values() else {
        panic!("ST_Distance is double precision");
    };
    values
        .iter()
        .enumerate()
        .map(|(row, value)| {
            column
                .validity()
                .is_none_or(|v| v[row] != 0)
                .then_some(value.to_bits())
        })
        .collect()
}

fn bits(value: Option<f64>) -> Option<u64> {
    value.map(f64::to_bits)
}

fn sql_float(value: f64) -> String {
    format!("CAST({value:?} AS DOUBLE PRECISION)")
}

/// Constant Point operands and their Points: `ST_Point` literals of finite
/// Points (Normalize folds no non-finite literal), and scalar subqueries
/// reading one `r` row, an infinite Point included.
fn constants() -> Vec<(String, (f64, f64))> {
    let mut constants: Vec<_> = [(0.0, 1e-170), (1.5, -2.0)]
        .into_iter()
        .map(|(x, y)| {
            (
                format!("ST_Point({}, {})", sql_float(x), sql_float(y)),
                (x, y),
            )
        })
        .collect();
    for id in [0, 1, 2] {
        constants.push((
            format!("(SELECT ST_GeomFromWKB(r.geometry) FROM r WHERE r.id = {id})"),
            POINTS[id].1,
        ));
    }
    constants
}

const L: &str = "ST_GeomFromWKB(l.geometry)";
const R: &str = "ST_GeomFromWKB(r.geometry)";

fn check_plans(directory: &Path, label: &str) {
    let all = |f: &dyn Fn(usize, usize) -> bool| -> Vec<(usize, usize)> {
        (0..POINTS.len())
            .flat_map(|i| (0..POINTS.len()).map(move |j| (i, j)))
            .filter(|&(i, j)| f(i, j))
            .collect()
    };

    let result = run(
        directory,
        &format!("SELECT l.id, r.id, ST_Distance({L}, {R}) FROM l JOIN r ON l.k = r.k"),
    );
    let observed: BTreeMap<_, _> = ids(&result, 0)
        .into_iter()
        .zip(ids(&result, 1))
        .zip(distances(&result, 2))
        .collect();
    let expected: BTreeMap<_, _> = all(&|_, _| true)
        .into_iter()
        .map(|(i, j)| ((i, j), bits(distance(POINTS[i].0, POINTS[j].1))))
        .collect();
    assert_eq!(
        observed, expected,
        "{label}: per-row ST_Distance over pairs"
    );

    for (point, constant) in constants() {
        for (sql, left) in [
            (
                format!("SELECT l.id, ST_Distance({L}, {point}) FROM l ORDER BY l.id"),
                true,
            ),
            (
                format!("SELECT l.id, ST_Distance({point}, {L}) FROM l ORDER BY l.id"),
                false,
            ),
        ] {
            let result = run(directory, &sql);
            assert_eq!(ids(&result, 0), (0..POINTS.len()).collect::<Vec<_>>());
            let expected: Vec<_> = POINTS
                .iter()
                .map(|&(p, _)| {
                    bits(if left {
                        distance(p, constant)
                    } else {
                        distance(constant, p)
                    })
                })
                .collect();
            assert_eq!(distances(&result, 1), expected, "{label}: {sql}");
        }
    }

    for radius in [0.0, 1e-300, 5.0, FLT_MAX] {
        let r = sql_float(radius);
        let expected = all(&|i, j| within(POINTS[i].0, POINTS[j].1, radius));
        for on in [
            format!("ST_DWithin({L}, {R}, {r})"),
            format!("l.k = r.k AND ST_DWithin({L}, {R}, {r})"),
        ] {
            let result = run(
                directory,
                &format!("SELECT l.id, r.id FROM l JOIN r ON {on}"),
            );
            let mut observed: Vec<_> = ids(&result, 0).into_iter().zip(ids(&result, 1)).collect();
            observed.sort_unstable();
            assert_eq!(observed, expected, "{label}: JOIN ON {on}");
        }
        for (point, constant) in constants() {
            let sql =
                format!("SELECT l.id FROM l WHERE ST_DWithin({L}, {point}, {r}) ORDER BY l.id");
            let expected: Vec<_> = (0..POINTS.len())
                .filter(|&i| within(POINTS[i].0, constant, radius))
                .collect();
            assert_eq!(ids(&run(directory, &sql), 0), expected, "{label}: {sql}");
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn point_distance_plans_agree_on_tiny_gaps_and_nonfinite_points() {
    let directory = fixture();
    for chunk_rows in [None, Some("3")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        check_plans(&directory, &format!("chunks {chunk_rows:?}"));
    }
    std::env::remove_var(CHUNK_ROWS);
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn dwithin_radius_columns_csv_match_point_model() {
    check_radius_columns_csv(&[(
        "CASE WHEN id % 3 = 0 THEN NULL::float8 WHEN id % 3 = 1 THEN 5.0 ELSE 0.0 END",
        |id| match id % 3 {
            0 => None,
            1 => Some(5.0),
            _ => Some(0.0),
        },
    )]);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn dwithin_radius_columns_csv_all_null_and_required() {
    check_radius_columns_csv(&[
        ("CASE WHEN id >= 0 THEN NULL::float8 ELSE 0.0 END", |_| None),
        ("id * 0.0 + 5.0", |_| Some(5.0)),
    ]);
}

type RadiusModel = fn(usize) -> Option<f64>;

fn check_radius_columns_csv(radii: &[(&str, RadiusModel)]) {
    let directory = std::env::temp_dir().join(format!("sx-radius-columns-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let points: Vec<_> = POINTS
        .iter()
        .enumerate()
        .filter(|(_, (p, _))| p.0.is_finite() && p.1.is_finite())
        .collect();
    let mut csv = String::from("id,x,y\n");
    for (id, (point, _)) in &points {
        use std::fmt::Write;
        writeln!(csv, "{id},{:.17e},{:.17e}", point.0, point.1).unwrap();
    }
    let file = directory.join("points.csv");
    fs::write(&file, csv).unwrap();
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_csv(
            "l",
            &file,
            CsvSourceOptions::new(
                CsvGeometry::PointXy {
                    x: "x".into(),
                    y: "y".into(),
                },
                0,
            ),
        )
        .unwrap();
    for chunk_rows in [None, Some("3")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for (radius, expected_radius) in radii {
            for nulls in [false, true] {
                let predicate =
                    "ST_DWithin(ST_GeomFromWKB(l.geometry), ST_Point(3.0, 4.0), l.radius)";
                let condition = if nulls {
                    format!("{predicate} IS NULL")
                } else {
                    predicate.to_owned()
                };
                let sql = format!(
                    "SELECT l.id FROM \
                (SELECT *, {radius} AS radius FROM l) l \
                WHERE {condition} ORDER BY l.id"
                );
                let expected: Vec<_> = points
                    .iter()
                    .copied()
                    .filter_map(|(id, (point, _))| {
                        let radius = expected_radius(id);
                        let keep =
                            radius.map_or(nulls, |r| !nulls && within(*point, (3.0, 4.0), r));
                        keep.then_some(id)
                    })
                    .collect();
                assert_eq!(
                    ids(&run_catalog(&directory, &sql, catalog.clone()), 0),
                    expected,
                    "{sql} chunks {chunk_rows:?}"
                );
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    fs::remove_dir_all(&directory).unwrap();
}
