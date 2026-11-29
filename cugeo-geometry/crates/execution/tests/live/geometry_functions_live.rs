// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The per-row geometry functions, FLOOR, checked float8 division and
//! EXTRACT/date_part through the public local-file path on the GPU, against
//! PostgreSQL's rows.
//!
//! Equality/LEFT joins of required and nullable Point/Polygon sources compare
//! complete Buffer/Centroid geometry and payload bags, including duplicates,
//! source and outer NULLs, beside raw/decoded/unread Reads and direct controls.
//!
//! The `geometry-functions-retained` projections run over a registered Point
//! table and two Parquet inputs, whole and in 1-row chunks, with fusion on and
//! off: Boolean rows of a Buffer behind AND/OR, an EWKT geometry CASE whose
//! Buffer arm runs only on the rows the CASE selects, and the Buffer-style
//! projections (round styles, the invalid style on demanded rows only, strict
//! NULL operands, filters, a zero-row input and schemas). Each answers the
//! captured rows or raises the captured XX000. A `y` cell is the PostgreSQL
//! name of its column's logical type.
//!
//! Cells compare by their column kind: `d` cells (float8send hex) bit for
//! bit, `l` cells (lengths, float8send hex) by `within_length_tolerance`,
//! `m` pair metrics and `k` pair metrics / 1000 by the propagated pair band,
//! `c` cells, Centroid Points and ordinates, by CENTROID's agreement
//! allowance of the geometry each row's centroid is of, the row of the
//! case's table its first cell names (`centroid_batch`;
//! `tests/support/buffer_geometry_comparison.py`), other float cells to
//! 1e-12 relative (PostgreSQL and Rust spell some doubles differently),
//! buffer areas and
//! ordinates to 1e-9. Other geometry cells and the julian date_part cells (shortest
//! round-trip text, so bit for bit) compare as exact text, except the Buffer
//! EWKB cells of `buffer_columns` and of a retained case's `buffer` column,
//! which compare by the BUFFER tolerance
//! (`tests/support/buffer_geometry_comparison.py`; ring starts and sibling
//! order free) in full row bags.

use crate::buffer_comparison;
use crate::postgres_errors;
use cugeo_geometry_execution::failure::RefusalClass;

use postgres_errors::ErrorCase;

use cugeo_geometry_execution::{
    data::{
        arrow::{copy_schema, ArrowArray, ArrowDeviceArray, ArrowSchema, ARROW_FLAG_NULLABLE},
        c_abi::cugeo_geometry_cudf_status_name,
    },
    file_query::RejectionLayer,
    file_query::ResultGeometryEncoding,
    grouped_request::GroupedHostResult,
    native_grouped_request::ArrowProducerRecords,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap, QuerySession, SessionMemory,
    },
    source::{FileRelation, LocalFileCatalog},
};
use cugeo_geometry_plan::DataType;
use std::{fmt::Write, fs, path::PathBuf};

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/geometry-functions")
}

struct Case {
    name: String,
    kinds: Vec<u8>,
    ordered: bool,
    /// The error of a case PostgreSQL rejects.
    error: Option<ErrorCase>,
    refusal: Option<Refusal>,
    /// The registered table the case reads, and the query whose session
    /// result it is.
    registered: Option<(String, String)>,
    buffer: Option<BufferColumn>,
}

/// A Buffer column compared by the BUFFER tolerance: its index in a row, its
/// distance, and the WKB hex of the input rows by the id a row's first cell
/// names.
struct BufferColumn {
    column: usize,
    distance: f64,
    sources: serde_json::Value,
}

/// A capability cuGeo refuses where PostgreSQL answers. With a native
/// `code` and `reason`, the native image refuses with that status and its
/// message names the reason; without them the planner refuses, before any
/// native call.
struct Refusal {
    code: Option<String>,
    reason: Option<String>,
}

impl Refusal {
    /// Panics, naming `label`, unless `error` is this capability refusal:
    /// the native image's when `code` is set, else the planner's.
    fn check(&self, label: &str, error: &LocalFileQueryError) {
        let failure = error
            .stage_failure()
            .unwrap_or_else(|| panic!("{label}: no query stage raised the failure: {error}"));
        let layer = if self.code.is_some() {
            RejectionLayer::Native
        } else {
            RejectionLayer::Planner
        };
        assert_eq!(
            (
                failure.layer(),
                failure
                    .native_status()
                    .and_then(cugeo_geometry_cudf_status_name),
                failure.refusal_class(),
            ),
            (
                layer,
                self.code.as_deref(),
                Some(RefusalClass::MissingCapability),
            ),
            "{label}: {error}"
        );
        if let Some(reason) = &self.reason {
            let text = error.to_string();
            assert!(text.contains(reason), "{label}: {text}");
        }
    }
}

fn cases() -> Vec<Case> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    cases_from(&manifest)
}

fn cases_from(manifest: &serde_json::Value) -> Vec<Case> {
    let cases: Vec<Case> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            name: case["name"].as_str().unwrap().to_owned(),
            kinds: case["kinds"].as_str().unwrap().bytes().collect(),
            ordered: case["ordered"].as_bool().unwrap(),
            error: (!case["error"].is_null()).then(|| ErrorCase::parse(&case["error"])),
            refusal: (!case["refusal"].is_null()).then(|| Refusal {
                code: case["refusal"]["code"].as_str().map(str::to_owned),
                reason: case["refusal"]["reason"].as_str().map(str::to_owned),
            }),
            registered: case["registered"].as_object().map(|tables| {
                assert_eq!(tables.len(), 1, "one registered table per case");
                let (table, sql) = tables.iter().next().unwrap();
                (table.clone(), sql.as_str().unwrap().to_owned())
            }),
            buffer: (!case["buffer"].is_null()).then(|| BufferColumn {
                column: case["buffer"]["column"].as_u64().unwrap() as usize,
                distance: case["buffer"]["distance"].as_f64().unwrap(),
                sources: manifest["sources"][case["input"].as_str().unwrap()].clone(),
            }),
        })
        .collect();
    cases
}

fn run(
    case: &Case,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<String, LocalFileQueryError> {
    let sql_path = root().join(format!("{}.sql", case.name));
    let sql = fs::read_to_string(&sql_path).unwrap();
    run_sql(case, bootstrap, fusion, &sql)
}

fn run_sql(
    case: &Case,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
    sql: &str,
) -> Result<String, LocalFileQueryError> {
    let sql_path = root().join(format!("{}.sql", case.name));
    let file_catalog = file_catalog();
    if let Some((table, source)) = &case.registered {
        return run_registered(bootstrap, fusion, &file_catalog, table, source, sql);
    }
    let request = LocalFileQueryRequest {
        sql: sql.to_owned(),
        sql_path,
        file_catalog,
    };
    let select = SelectOptions {
        fusion,
        ..SelectOptions::default()
    };
    let result = execute_local_file_query_with_options(
        &request,
        bootstrap,
        &[],
        select,
        &UniqueKeys::new(),
        0,
        None,
    )?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    let tsv = String::from_utf8(tsv).unwrap();
    Ok(tsv.split_once('\n').map_or("", |(_, body)| body).to_owned())
}

/// `sql` over `table`, registered in one session as the result of `source`
/// over `files`, its geometry published as `geoarrow.wkb` with the CRS its
/// facts name, so the registered column is Geometry of that SRID. (An EWKB
/// result registers as Binary whose rows carry the SRID.)
fn run_registered(
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
    files: &LocalFileCatalog,
    table: &str,
    source: &str,
    sql: &str,
) -> Result<String, LocalFileQueryError> {
    let mut session = QuerySession::new(
        bootstrap.clone(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: None,
            device_reserve: None,
        },
    )
    .unwrap()
    .with_select_options(SelectOptions {
        fusion,
        ..SelectOptions::default()
    });
    let rows = session.execute(source, files, ResultGeometryEncoding::IsoWkb)?;
    let registered = session.register_result(&rows, &[])?;
    drop(rows);
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_registered(FileRelation::new(table).unwrap(), registered)
        .unwrap();
    let mut result = session.execute(sql, &catalog, ResultGeometryEncoding::Ewkb)?;
    let mut tsv = Vec::new();
    write_tsv(&result.export_host().unwrap(), &mut tsv).unwrap();
    let tsv = String::from_utf8(tsv).unwrap();
    Ok(tsv.split_once('\n').map_or("", |(_, body)| body).to_owned())
}

/// Every Parquet input of the fixture, by its table name.
fn file_catalog() -> LocalFileCatalog {
    let mut file_catalog = LocalFileCatalog::new();
    for table in [
        "shapes",
        "plain",
        "flat",
        "knots",
        "lines",
        "tracks",
        "legs",
        "edges",
        "paths",
        "covers",
        "collections",
        "ordinates",
        "bounds",
        "join_point_required",
        "join_point_nullable",
        "join_polygon_required",
        "join_polygon_nullable",
    ] {
        file_catalog
            .insert_file(table, root().join(format!("{table}.parquet")))
            .unwrap();
    }
    file_catalog
}

/// An upper bound of the segment count of every row the fixture's `l` cells
/// measure: the longest, `paths` id 1, has 10,000 vertices. A bound above a
/// row's count only widens its band.
const LENGTH_SEGMENTS: u32 = 9_999;

/// The reference agreement band of LENGTH and PERIMETER
/// (`backends/cuda/contracts/geometry-functions.md`, "Length and
/// perimeter"): `got` within 1e-13 max(1, R) + (n - 1) 2^-53 R of the reference's
/// value R = `expected`, n = `LENGTH_SEGMENTS`; a zero R exactly +0, an
/// infinite one infinite.
fn within_length_tolerance(got: f64, expected: f64) -> bool {
    if got.is_sign_negative() || got.is_nan() {
        return false;
    }
    if expected == 0.0 || expected.is_infinite() {
        return got.to_bits() == expected.to_bits();
    }
    let rounding = f64::from(LENGTH_SEGMENTS - 1) * f64::EPSILON / 2.0;
    got.is_finite()
        && (got - expected).abs() <= 1e-13 * expected.abs().max(1.0) + rounding * expected.abs()
}

/// Point-pair finite band in input units, propagated through division by `divisor`.
fn within_pair_metric_tolerance(got: f64, expected: f64, divisor: f64) -> bool {
    if expected.is_nan() {
        return got.is_nan();
    }
    if expected == 0.0 || !expected.is_finite() || !got.is_finite() {
        return got.to_bits() == expected.to_bits();
    }
    let raw = expected * divisor;
    let error = 1e-14 * raw.abs().max(1.0) / divisor;
    let rounding = if divisor == 1.0 {
        0.0
    } else {
        2.0 * f64::EPSILON * (expected.abs() + error)
    };
    got > 0.0 && (got - expected).abs() <= error + rounding
}

/// Whether one cell matches its expected text under its column kind.
fn same_cell(actual: &str, expected: &str, kind: u8) -> bool {
    if matches!(kind, b'd' | b'l' | b'm' | b'k') {
        return (actual == "\\N" && expected == "\\N")
            || matches!((actual.parse::<f64>(), u64::from_str_radix(expected, 16)),
            (Ok(a), Ok(e)) if if kind == b'd' {
                a.to_bits() == e
            } else if kind == b'l' {
                within_length_tolerance(a, f64::from_bits(e))
            } else {
                within_pair_metric_tolerance(a, f64::from_bits(e), if kind == b'k' { 1000.0 } else { 1.0 })
            });
    }
    if actual == expected {
        return true;
    }
    let Some(tolerance) = relative_tolerance(kind) else {
        return false;
    };
    match (actual.parse::<f64>(), expected.parse::<f64>()) {
        (Ok(a), Ok(e)) if a.is_finite() && e.is_finite() => {
            (a - e).abs() <= tolerance * a.abs().max(e.abs())
        }
        _ => false,
    }
}

/// The relative tolerance of a finite Float8 cell of `kind`; None where the
/// cell compares as exact text.
fn relative_tolerance(kind: u8) -> Option<f64> {
    match kind {
        b'f' => Some(1e-12),
        b'a' => Some(1e-9),
        _ => None,
    }
}

/// Point-distance model over the pinned reference centroid capture. EMPTY
/// cannot match, and NULL stays NULL.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn derived_centroids_reach_dwithin_operands() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let reference = fs::read_to_string(root().join("centroids.tsv")).unwrap();
    assert!(!reference.is_empty());
    let mut expected = String::new();
    for line in reference.lines() {
        let cells: Vec<_> = line.split('\t').collect();
        let value = match cells[3] {
            "\\N" => "\\N",
            "true" => "false",
            "false" => {
                let x: f64 = cells[1].parse().unwrap();
                let y: f64 = cells[2].parse().unwrap();
                if x * x + y * y <= 9.0 {
                    "true"
                } else {
                    "false"
                }
            }
            other => panic!("unknown reference row state: {other}"),
        };
        writeln!(expected, "{}\t{value}", cells[0]).unwrap();
    }
    for chunk_rows in [None, Some("7")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let mut file_catalog = LocalFileCatalog::new();
            file_catalog
                .insert_file("shapes", root().join("shapes.parquet"))
                .unwrap();
            let request = LocalFileQueryRequest {
                sql: "SELECT id, ST_DWithin(ST_Centroid(ST_GeomFromWKB(geom)),ST_GeomFromText('POINT(0 0)'),3.0) AS near FROM shapes ORDER BY id".into(),
                sql_path: root().join("centroids.sql"),
                file_catalog,
            };
            let select = SelectOptions {
                fusion,
                ..SelectOptions::default()
            };
            let result = execute_local_file_query_with_options(
                &request,
                &bootstrap,
                &[],
                select,
                &UniqueKeys::new(),
                0,
                None,
            )
            .unwrap();
            let mut tsv = Vec::new();
            write_tsv(&result, &mut tsv).unwrap();
            let tsv = String::from_utf8(tsv).unwrap();
            assert_eq!(
                tsv.split_once('\n').unwrap().1,
                expected,
                "{fusion:?} chunks {chunk_rows:?}"
            );
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

/// Rows in order (ordered cases), else each sorted by its text; the float
/// cells of a multiset compare after sorting, which holds because no two
/// expected rows differ only below the tolerance.
fn compare(label: &str, case: &Case, actual: &str, expected: &str) {
    assert!(
        !case.kinds.contains(&b'c'),
        "{label}: kind c cells compare in the comparison batch"
    );
    let mut actual: Vec<&str> = actual.lines().collect();
    let mut expected: Vec<&str> = expected.lines().collect();
    if !case.ordered {
        actual.sort_unstable();
        expected.sort_unstable();
    }
    assert_eq!(actual.len(), expected.len(), "{label}: {actual:#?}");
    for (row, (a, e)) in actual.iter().zip(&expected).enumerate() {
        let (cells, wanted): (Vec<&str>, Vec<&str>) =
            (a.split('\t').collect(), e.split('\t').collect());
        assert_eq!(cells.len(), case.kinds.len(), "{label} row {row}: {a}");
        assert_eq!(
            wanted.len(),
            case.kinds.len(),
            "{label} expected row {row}: {e}"
        );
        let matches = cells
            .iter()
            .zip(&wanted)
            .zip(&case.kinds)
            .all(|((a, e), kind)| same_cell(a, e, *kind));
        assert!(matches, "{label} row {row}:\n  got  {a}\n  want {e}");
    }
}

/// The Parquet input and the per-column Buffer distances (None: an exact
/// cell) of a case whose Buffer EWKB cells compare by the BUFFER tolerance;
/// None for every other case. The first column is the input row's id.
fn buffer_columns(name: &str) -> Option<(&'static str, Vec<Option<f64>>)> {
    if matches!(name, "buffers-quad-segs-4" | "buffers-quad-segs-16") {
        return Some(("shapes", vec![None, Some(0.5), Some(-0.25)]));
    }
    let table = [
        "join_point_required",
        "join_point_nullable",
        "join_polygon_required",
        "join_polygon_nullable",
    ]
    .into_iter()
    .find(|table| name.starts_with(&format!("{table}-buffer-")))?;
    let mut distances = vec![None, None, Some(0.001)];
    if name.ends_with("-raw") {
        distances.insert(2, None);
    }
    Some((table, distances))
}

fn comparison_batch_matches(batch: &[(String, &Case, String, String)]) -> Vec<bool> {
    assert!(!batch.is_empty(), "missing comparison batches");
    let batches: Vec<_> = batch
        .iter()
        .map(|(label, case, actual, expected)| {
            let (input, distances) = match &case.buffer {
                Some(buffer) => {
                    let mut distances = vec![None; case.kinds.len()];
                    distances[buffer.column] = Some(buffer.distance);
                    (serde_json::json!({"sources": buffer.sources}), distances)
                }
                None => {
                    let Some((table, distances)) = buffer_columns(&case.name) else {
                        return centroid_batch(label, case, actual, expected);
                    };
                    (
                        serde_json::json!({"table": table, "column": "geom"}),
                        distances,
                    )
                }
            };
            assert_eq!(
                case.kinds.len(),
                distances.len(),
                "{label}: Buffer witness schema"
            );
            assert!(
                case.kinds[0] == b'i'
                    && distances
                        .iter()
                        .zip(&case.kinds)
                        .all(|(d, kind)| d.is_none() || matches!(kind, b't' | b's')),
                "{label}: Buffer witness schema"
            );
            let rows = |text: &str| {
                text.lines()
                    .map(|line| {
                        let cells: Vec<_> = line.split('\t').map(str::to_owned).collect();
                        assert_eq!(cells.len(), case.kinds.len(), "{label}: {line}");
                        cells
                    })
                    .collect::<Vec<_>>()
            };
            let areas = vec![None::<f64>; distances.len()];
            let mut request = serde_json::json!({"actual": rows(actual), "expected": rows(expected),
            "distances": distances, "areas": areas, "ordered": case.ordered});
            request
                .as_object_mut()
                .unwrap()
                .extend(input.as_object().unwrap().clone());
            request
        })
        .collect();
    buffer_comparison::matches(&root(), &batches)
}

/// The comparison request of a case with kind c cells, read in full row
/// bags: each kind c cell compares within CENTROID's agreement allowance of
/// the geometry whose centroid it holds. That is the `geom` of the row of the
/// case's table (the first fixture table its SQL reads FROM) its first cell
/// names, its box for `ST_Centroid(ST_Envelope(...))`, or the one literal of
/// `ST_Centroid(ST_GeomFromText(...))`; a case that mixes them is refused.
/// Its other cells compare as `same_cell` does.
fn centroid_batch(label: &str, case: &Case, actual: &str, expected: &str) -> serde_json::Value {
    let sql = fs::read_to_string(root().join(format!("{}.sql", case.name))).unwrap();
    let table = sql
        .split("FROM ")
        .skip(1)
        .filter_map(|rest| rest.split_whitespace().next())
        .find(|table| root().join(format!("{table}.parquet")).exists())
        .unwrap_or_else(|| panic!("{label}: no table"));
    let literal = sql
        .split("ST_Centroid(ST_GeomFromText('")
        .nth(1)
        .map(|rest| polygon_ewkb(rest.split('\'').next().unwrap()));
    let envelope = sql.contains("ST_Centroid(ST_Envelope(ST_GeomFromWKB(");
    let row = sql.contains("ST_Centroid(ST_GeomFromWKB(");
    assert!(
        case.kinds[0] == b'i'
            && !case.kinds.contains(&b'd')
            && usize::from(literal.is_some()) + usize::from(envelope) + usize::from(row) == 1,
        "{label}: one centroid source per case, and no kind d cell"
    );
    let centroids: Vec<usize> = (0..case.kinds.len())
        .filter(|&column| case.kinds[column] == b'c')
        .collect();
    let source = literal.or(envelope.then(|| "envelope".to_owned()));
    let sources: serde_json::Map<String, serde_json::Value> = centroids
        .iter()
        .filter_map(|column| Some((column.to_string(), source.clone()?.into())))
        .collect();
    let rows = |text: &str| -> Vec<Vec<String>> {
        text.lines()
            .map(|line| line.split('\t').map(str::to_owned).collect())
            .collect()
    };
    let facts = vec![None::<f64>; case.kinds.len()];
    let relative: Vec<_> = case
        .kinds
        .iter()
        .map(|&kind| relative_tolerance(kind))
        .collect();
    serde_json::json!({"actual": rows(actual), "expected": rows(expected), "table": table,
        "column": "geom", "distances": facts, "areas": facts, "centroids": centroids,
        "centroid_sources": sources, "relative": relative, "ordered": case.ordered})
}

/// The EWKB hex of a one-ring `POLYGON ((x y, ...))` literal.
fn polygon_ewkb(wkt: &str) -> String {
    let ring = wkt
        .strip_prefix("POLYGON ((")
        .and_then(|rest| rest.strip_suffix("))"))
        .unwrap_or_else(|| panic!("not a one-ring POLYGON literal: {wkt}"));
    let points: Vec<Vec<f64>> = ring
        .split(',')
        .map(|point| {
            point
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    let mut bytes = vec![1u8];
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(u32::try_from(points.len()).unwrap().to_le_bytes());
    for point in &points {
        assert_eq!(point.len(), 2, "an XY vertex: {wkt}");
        bytes.extend(point[0].to_le_bytes());
        bytes.extend(point[1].to_le_bytes());
    }
    bytes.iter().fold(String::new(), |mut text, byte| {
        write!(text, "{byte:02x}").unwrap();
        text
    })
}

fn compare_batch(batch: &[(String, &Case, String, String)]) {
    for ((label, _, actual, expected), matched) in batch.iter().zip(comparison_batch_matches(batch))
    {
        assert!(
            matched,
            "{label}: full row bags differ\n  got {actual}\n  want {expected}"
        );
    }
}

#[test]
fn pair_metric_cells_compare_by_units_and_classification() {
    let hex = |value: f64| format!("{:016x}", value.to_bits());
    assert!(same_cell(
        &f64::from_bits(5.0_f64.to_bits() + 1).to_string(),
        &hex(5.0),
        b'm'
    ));
    assert!(same_cell("0.00500000000000001", &hex(0.005), b'k'));
    assert!(!same_cell("0.005000000000001", &hex(0.005), b'k'));
    assert!(!same_cell("1e-15", &hex(1e-25), b'k'));
    for kind in [b'm', b'k'] {
        assert!(same_cell("0", &hex(0.0), kind));
        assert!(!same_cell("-0", &hex(0.0), kind));
        assert!(!same_cell("1e-300", &hex(0.0), kind));
        assert!(!same_cell("0", &hex(1e-300), kind));
        assert!(same_cell("inf", &hex(f64::INFINITY), kind));
        assert!(!same_cell("1e300", &hex(f64::INFINITY), kind));
        assert!(same_cell("NaN", &hex(f64::NAN), kind));
        assert!(!same_cell("NaN", &hex(1.0), kind));
        assert!(!same_cell("\\N", &hex(1.0), kind));
    }
}

/// `l` cells pass within the LENGTH tolerance and fail outside it; zero and
/// infinity stay exact; `d` cells stay bit for bit.
#[test]
fn length_cells_compare_within_the_tolerance() {
    let hex = |value: f64| format!("{:016x}", value.to_bits());
    assert!(same_cell("1.0000000000012", &hex(1.0), b'l'));
    assert!(!same_cell("1.0000000000014", &hex(1.0), b'l'));
    assert!(same_cell("1e200", &hex(1e200 * (1.0 + 1.2e-12)), b'l'));
    assert!(!same_cell("1e200", &hex(1e200 * (1.0 + 1.4e-12)), b'l'));
    assert!(!same_cell("0.00000000000005", &hex(0.0), b'l'));
    assert!(same_cell("0", &hex(0.0), b'l') && !same_cell("-0", &hex(0.0), b'l'));
    assert!(same_cell("0", &hex(1e-20), b'l') && !same_cell("-0", &hex(1e-20), b'l'));
    assert!(same_cell("inf", &hex(f64::INFINITY), b'l'));
    assert!(!same_cell("1e308", &hex(f64::INFINITY), b'l'));
    assert!(!same_cell("NaN", &hex(1.0), b'l') && !same_cell("\\N", &hex(1.0), b'l'));
    assert!(!same_cell("1.00000000000005", &hex(1.0), b'd'));
}

#[test]
fn buffer_comparison_keeps_rows_and_transport_fail_closed() {
    let case = Case {
        name: "buffers-quad-segs-4".to_owned(),
        kinds: b"itt".to_vec(),
        ordered: false,
        error: None,
        refusal: None,
        registered: None,
        buffer: None,
    };
    let point = "010100000000000000000000000000000000000000";
    let other = "0101000000000000000000f03f0000000000000000";
    let rows = format!("1\t{point}\t\\N\n2\t{other}\t{point}\n2\t{other}\t{point}");
    let reversed = rows.lines().rev().collect::<Vec<_>>().join("\n");
    let mut batch = vec![("host bags".to_owned(), &case, reversed, rows.clone())];
    for changed in [
        rows.replacen("1\t", "9\t", 1),
        rows.replace(point, other),
        rows.replacen("\\N", point, 1),
        format!("1\t{other}\t\\N\n2\t{point}\t{point}\n2\t{other}\t{point}"),
        rows.lines().take(2).collect::<Vec<_>>().join("\n"),
        format!("{rows}\n2\t{other}\t{point}"),
    ] {
        batch.push(("host changed rows".to_owned(), &case, changed, rows.clone()));
    }
    let matched = comparison_batch_matches(&batch);
    assert!(matched[0]);
    assert!(matched[1..].iter().all(|value| !value));
    let malformed = rows.replacen("1\t", "1\textra\t", 1);
    assert!(std::panic::catch_unwind(|| compare_batch(&[(
        "host malformed rows".to_owned(),
        &case,
        malformed,
        rows.clone(),
    )]))
    .is_err());
    assert!(std::panic::catch_unwind(|| comparison_batch_matches(&[])).is_err());
    assert!(!same_cell("arbitrary text", "different text", b't'));
    for reply in [
        b"[]".as_slice(),
        b"null",
        b"[1]",
        b"[\"true\"]",
        b"not json",
    ] {
        assert!(std::panic::catch_unwind(|| buffer_comparison::reply(reply, 1)).is_err());
    }
    assert_eq!(buffer_comparison::reply(b"[true]", 1), [true]);
}

/// `rows` with the float cell `column` of the row whose first cell is `id`
/// replaced by `cell(value)`.
fn changed(rows: &str, id: &str, column: usize, cell: impl Fn(f64) -> String) -> String {
    rows.lines()
        .map(|line| {
            let mut cells: Vec<String> = line.split('\t').map(str::to_owned).collect();
            if cells[0] == id {
                cells[column] = cell(cells[column].parse().unwrap());
            }
            cells.join("\t")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Every case with kind c cells matches its own expected rows, so each names
/// its centroids' source. In `centroids`, row 5 (LINESTRING(0 0,3 4,3 8): M 8,
/// n 3) admits (1e-13 + 2u) 8 = 8.02e-13: half of it passes, and 5e-12, inside
/// the allowance of the case's largest row, does not; nor do a NaN, a NULL or
/// a missing row. The literal POLYGON((0 0,4 0,4 2,0 0)) of
/// `derivations-of-literals` admits (1e-13 + 3u) 4 = 4.0e-13 whatever row;
/// its kind a cell beside it admits 1e-9 relative.
#[test]
fn centroid_cells_compare_per_row() {
    let cases = cases();
    let named = |name: &str| cases.iter().find(|case| case.name == name).unwrap();
    let rows = |name: &str| fs::read_to_string(root().join(format!("{name}.tsv"))).unwrap();
    let mut batch: Vec<_> = cases
        .iter()
        .filter(|case| case.error.is_none() && case.refusal.is_none() && case.kinds.contains(&b'c'))
        .map(|case| (case.name.clone(), case, rows(&case.name), rows(&case.name)))
        .collect();
    let checked = batch.len();
    let centroids = rows("centroids");
    let literals = rows("derivations-of-literals");
    for (cell, matches) in [
        (
            changed(&centroids, "5", 1, |x| (x + 4e-13).to_string()),
            true,
        ),
        (
            changed(&centroids, "5", 1, |x| (x + 5e-12).to_string()),
            false,
        ),
        (
            changed(&centroids, "5", 2, |y| (y - 5e-12).to_string()),
            false,
        ),
        (changed(&centroids, "5", 1, |_| "NaN".to_owned()), false),
        (changed(&centroids, "5", 1, |_| "\\N".to_owned()), false),
        (
            centroids
                .lines()
                .filter(|line| !line.starts_with("5\t"))
                .collect::<Vec<_>>()
                .join("\n"),
            false,
        ),
    ] {
        batch.push((
            format!("centroids {matches}"),
            named("centroids"),
            cell,
            centroids.clone(),
        ));
    }
    for (cell, matches) in [
        (
            changed(&literals, "1", 2, |x| (x + 2e-13).to_string()),
            true,
        ),
        (
            changed(&literals, "1", 2, |x| (x + 1e-12).to_string()),
            false,
        ),
        (
            changed(&literals, "1", 1, |a| (a * (1.0 + 5e-10)).to_string()),
            true,
        ),
        (
            changed(&literals, "1", 1, |a| (a * (1.0 + 2e-9)).to_string()),
            false,
        ),
        (changed(&literals, "1", 1, |_| "NaN".to_owned()), false),
    ] {
        batch.push((
            format!("literal {matches}"),
            named("derivations-of-literals"),
            cell,
            literals.clone(),
        ));
    }
    let matched = comparison_batch_matches(&batch);
    assert!(checked > 30 && matched[..checked].iter().all(|m| *m));
    assert_eq!(
        matched[checked..],
        [true, false, false, false, false, false, true, false, true, false, false]
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn pair_join_buffer_constancy_matches_postgresql() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases: Vec<_> = cases()
        .into_iter()
        .filter(|case| case.name.starts_with("pair-buffer-"))
        .collect();
    assert!(!cases.is_empty(), "missing pair-join Buffer cases");
    for chunk in [None, Some("1"), Some("7")] {
        match chunk {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in &cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} chunk rows {chunk:?}", case.name);
                let outcome = run(case, &bootstrap, fusion);
                if let Some(refusal) = &case.refusal {
                    refusal.check(&label, &outcome.expect_err(&label));
                } else {
                    let actual = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
                    let expected =
                        fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
                    compare(&label, case, &actual, &expected);
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn column_constructors_match_postgresql() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases: Vec<_> = cases()
        .into_iter()
        .filter(|case| case.name.starts_with("constructor-"))
        .collect();
    assert!(!cases.is_empty());
    for chunk in [None, Some("1"), Some("7")] {
        match chunk {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in &cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} chunk {chunk:?}", case.name);
                let actual = run(case, &bootstrap, fusion);
                match (&case.error, &case.refusal) {
                    (Some(error), _) => {
                        error.check(&label, &actual.expect_err(&label));
                    }
                    (None, Some(refusal)) => refusal.check(&label, &actual.expect_err(&label)),
                    (None, None) => {
                        let expected =
                            fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
                        compare(
                            &label,
                            case,
                            &actual.unwrap_or_else(|error| panic!("{label}: {error}")),
                            &expected,
                        );
                    }
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn srid_labels_match_postgresql() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases: Vec<_> = cases()
        .into_iter()
        .filter(|case| case.name.starts_with("set-srid-"))
        .collect();
    assert!(!cases.is_empty());
    let mut batch = Vec::new();
    for chunk_rows in [None, Some("1"), Some("7")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in &cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} chunk rows {chunk_rows:?}", case.name);
                let outcome = run(case, &bootstrap, fusion);
                match (&case.error, &case.refusal) {
                    (Some(error), _) => {
                        error.check(&label, &outcome.expect_err(&label));
                    }
                    (None, Some(refusal)) => refusal.check(&label, &outcome.expect_err(&label)),
                    (None, None) => {
                        let actual = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
                        let expected =
                            fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
                        if case.kinds.contains(&b'c') {
                            batch.push((label, case, actual, expected));
                        } else {
                            compare(&label, case, &actual, &expected);
                        }
                    }
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    compare_batch(&batch);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geometry_functions_match_postgresql() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases: Vec<_> = cases()
        .into_iter()
        .filter(|case| {
            !case.name.starts_with("constructor-") && !case.name.starts_with("set-srid-")
        })
        .collect();
    let mut batch = Vec::new();
    for chunk_rows in [None, Some("1"), Some("7")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in &cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} chunk rows {chunk_rows:?}", case.name);
                let outcome = run(case, &bootstrap, fusion);
                match (&case.error, &case.refusal) {
                    (Some(error), _) => {
                        error.check(&label, &outcome.expect_err(&label));
                    }
                    (None, Some(refusal)) => refusal.check(&label, &outcome.expect_err(&label)),
                    (None, None) => {
                        let actual = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
                        let expected =
                            fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
                        if buffer_columns(&case.name).is_some() || case.kinds.contains(&b'c') {
                            batch.push((label, case, actual, expected));
                        } else {
                            compare(&label, case, &actual, &expected);
                        }
                    }
                }
            }
        }
        for (name, style) in [
            ("point-buffers", "quad_segs=8"),
            (
                "buffers-of-every-family",
                "endcap=round join=round side=both",
            ),
            (
                "buffer-non-finite-distances-of-empty-and-null-rows",
                "quad_segs=8",
            ),
        ] {
            let case = cases.iter().find(|case| case.name == name).unwrap();
            let base = fs::read_to_string(root().join(format!("{name}.sql"))).unwrap();
            let sql = base
                .replace("), 0.5)", &format!("), 0.5, '{style}')"))
                .replace("), -1.0)", &format!("), -1.0, '{style}')"))
                .replace("), -0.25)", &format!("), -0.25, '{style}')"))
                .replace("'NaN'::float8)", &format!("'NaN'::float8, '{style}')"))
                .replace(
                    "'Infinity'::float8)",
                    &format!("'Infinity'::float8, '{style}')"),
                )
                .replace(
                    "'-Infinity'::float8)",
                    &format!("'-Infinity'::float8, '{style}')"),
                );
            assert_ne!(sql, base, "{name}: missing Buffer call to discriminate");
            let expected = fs::read_to_string(root().join(format!("{name}.tsv"))).unwrap();
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{name} {style} {fusion:?} chunk rows {chunk_rows:?}");
                let actual = run_sql(case, &bootstrap, fusion, &sql)
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                compare(&label, case, &actual, &expected);
            }
        }
        let name = "buffer-non-finite-distance-of-one-point";
        let case = cases.iter().find(|case| case.name == name).unwrap();
        let base = fs::read_to_string(root().join(format!("{name}.sql"))).unwrap();
        let sql = base.replace("'NaN'::float8)", "'NaN'::float8, 'quad_segs=8')");
        assert_ne!(sql, base, "{name}: missing Buffer call to discriminate");
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let label = format!("{name} quad_segs=8 {fusion:?} chunk rows {chunk_rows:?}");
            let error = run_sql(case, &bootstrap, fusion, &sql).expect_err(&label);
            case.error.as_ref().unwrap().check(&label, &error);
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    compare_batch(&batch);
}

/// The expected rows of a retained case, empty for a case PostgreSQL rejects.
fn retained_expected(fixture: &std::path::Path, case: &Case) -> String {
    if case.error.is_some() {
        return String::new();
    }
    fs::read_to_string(fixture.join(format!("{}.tsv", case.name))).unwrap()
}

/// The result's rows as TSV, with each `y` column's cells the PostgreSQL
/// name of the column's logical type (`pg_typeof`).
fn retained_rows(result: &GroupedHostResult, case: &Case) -> String {
    let mut bytes = Vec::new();
    write_tsv(result, &mut bytes).unwrap();
    let tsv = String::from_utf8(bytes).unwrap();
    let body = tsv.split_once('\n').unwrap().1;
    let typed: Vec<_> = (0..case.kinds.len())
        .filter(|&column| case.kinds[column] == b'y')
        .collect();
    if typed.is_empty() {
        return body.to_owned();
    }
    body.lines()
        .map(|line| {
            let mut cells: Vec<_> = line.split('\t').map(str::to_owned).collect();
            for &column in &typed {
                cells[column] = match &result.columns()[column].field().value_type.data {
                    DataType::Geometry(_) => "geometry",
                    DataType::Float64 => "double precision",
                    DataType::Int32 => "integer",
                    other => panic!("{}: no PostgreSQL name for {other:?}", case.name),
                }
                .to_owned();
            }
            cells.join("\t") + "\n"
        })
        .collect()
}

/// Panics, naming each failing row set's label, unless every row set is its
/// capture's: Buffer columns by the BUFFER tolerance in one comparison, every
/// other cell as text.
fn compare_retained(rows: &[(String, &Case, String, String)]) {
    for (label, case, actual, expected) in rows {
        if case.buffer.is_none() {
            compare(label, case, actual, expected);
        }
    }
    let buffered: Vec<_> = rows
        .iter()
        .filter(|(_, case, ..)| case.buffer.is_some())
        .cloned()
        .collect();
    if !buffered.is_empty() {
        compare_batch(&buffered);
    }
}

/// Panics, naming `label`, unless `outcome` is the capture's: the expected
/// rows, or the failure the case records.
fn check_retained(
    label: &str,
    case: &Case,
    expected: &str,
    outcome: Result<&str, &LocalFileQueryError>,
) {
    match (&case.error, outcome) {
        (None, Ok(actual)) => compare_retained(&[(
            label.to_owned(),
            case,
            actual.to_owned(),
            expected.to_owned(),
        )]),
        (Some(error), Err(failure)) => {
            error.check(label, failure);
        }
        (None, Err(failure)) => panic!("{label}: PostgreSQL answers, cuGeo raised: {failure}"),
        (Some(_), Ok(actual)) => panic!("{label}: PostgreSQL raises, cuGeo answered:\n{actual}"),
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn retained_buffer_projections_match_capture() {
    let fixture = root().with_file_name("geometry-functions-retained");
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.join("manifest.json")).unwrap()).unwrap();
    let cases = cases_from(&manifest);
    assert!(!cases.is_empty(), "missing retained projections");
    eprintln!(
        "{} retained capability holds: not compared",
        manifest["holds"].as_array().unwrap().len()
    );
    for chunk in [None, Some("1")] {
        match chunk {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let mut session = QuerySession::new(
                NativeQueryBootstrap::from_process_env().unwrap(),
                0,
                SessionMemory {
                    device_memory_limit_bytes: 0,
                    device_allocator: None,
                    device_reserve: None,
                },
            )
            .unwrap()
            .with_select_options(SelectOptions {
                fusion,
                ..SelectOptions::default()
            });
            let (schema, batch) = retained_point_roots(&manifest, Default::default());
            // SAFETY: the roots own live storage and are moved only into these records.
            let records = unsafe { ArrowProducerRecords::new(schema, vec![batch]) };
            let table = session.register_arrow(records, &[], false).unwrap();
            let mut catalog = LocalFileCatalog::new();
            catalog
                .insert_registered(FileRelation::new("retained").unwrap(), table)
                .unwrap();
            for input in ["retained_wkb", "retained_none"] {
                catalog
                    .insert_file(input, fixture.join(format!("{input}.parquet")))
                    .unwrap();
            }
            let outcomes: Vec<_> = cases
                .iter()
                .map(|case| {
                    let sql =
                        fs::read_to_string(fixture.join(format!("{}.sql", case.name))).unwrap();
                    session
                        .execute(&sql, &catalog, ResultGeometryEncoding::Ewkb)
                        .map(|mut result| retained_rows(&result.export_host().unwrap(), case))
                })
                .collect();
            let mut answered = Vec::new();
            for (case, outcome) in cases.iter().zip(&outcomes) {
                let label = format!("{} {fusion:?} chunk rows {chunk:?}", case.name);
                let expected = retained_expected(&fixture, case);
                match (&case.error, outcome) {
                    (None, Ok(actual)) => {
                        answered.push((label, case, actual.clone(), expected));
                    }
                    _ => check_retained(&label, case, &expected, outcome.as_deref()),
                }
            }
            compare_retained(&answered);
            let error = outcomes.iter().find_map(|o| o.as_ref().err());
            let rows = outcomes.iter().find_map(|o| o.as_deref().ok());
            let (error, rows) = (
                error.expect("a case that raises"),
                rows.expect("a row case"),
            );
            for case in &cases {
                let expected = retained_expected(&fixture, case);
                let wrong = if case.error.is_some() {
                    Ok(rows)
                } else {
                    Err(error)
                };
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_retained(
                        &case.name, case, &expected, wrong
                    )))
                    .is_err(),
                    "{}: the other outcome passed",
                    case.name
                );
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

#[test]
fn constructor_rows_keep_association_and_fail_closed() {
    for case in cases()
        .into_iter()
        .filter(|case| case.name == "constructor-makepoint" || case.name == "constructor-fanout")
    {
        let expected = fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
        let actual = expected
            .lines()
            .map(|row| {
                row.split('\t')
                    .zip(&case.kinds)
                    .map(|(cell, kind)| {
                        if *kind == b'd' && cell != "\\N" {
                            f64::from_bits(u64::from_str_radix(cell, 16).unwrap()).to_string()
                        } else {
                            cell.to_owned()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\t")
            })
            .collect::<Vec<_>>()
            .join("\n");
        compare(&case.name, &case, &actual, &expected);
        let rows: Vec<_> = actual.lines().collect();
        let mut changed: Vec<_> = rows[0].split('\t').collect();
        changed[1] = "wrong payload";
        let wrong_payload = format!("{}\n{}", changed.join("\t"), rows[1..].join("\n"));
        changed[1] = rows[0].split('\t').nth(1).unwrap();
        changed[2] = "\\N";
        let wrong_null = format!("{}\n{}", changed.join("\t"), rows[1..].join("\n"));
        for actual in [rows[1..].join("\n"), wrong_payload, wrong_null] {
            assert!(
                std::panic::catch_unwind(|| compare(&case.name, &case, &actual, &expected))
                    .is_err()
            );
        }
    }
}

/// `text` with `change` applied to the cell of `column` in every row; None
/// when no cell changes.
fn change_cells(
    text: &str,
    column: usize,
    change: impl Fn(&str) -> Option<String>,
) -> Option<String> {
    let mut changed = false;
    let rows: Vec<_> = text
        .lines()
        .map(|line| {
            let mut cells: Vec<_> = line.split('\t').map(str::to_owned).collect();
            if let Some(cell) = change(&cells[column]) {
                cells[column] = cell;
                changed = true;
            }
            cells.join("\t")
        })
        .collect();
    changed.then(|| rows.join("\n") + "\n")
}

/// The second vertex of the EWKB polygon `hex` moved by 1e-6 in x, far beyond
/// the BUFFER tolerance of a ring of this size; the ring stays closed.
fn moved_vertex(hex: &str) -> Option<String> {
    const HEADER: &str = "0103000020e6100000";
    if !hex.starts_with(HEADER) || hex.len() <= 82 {
        return None;
    }
    let x = f64::from_le_bytes(
        (0..8)
            .map(|i| u8::from_str_radix(&hex[66 + 2 * i..68 + 2 * i], 16).unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap(),
    ) + 1e-6;
    let mut bytes = String::new();
    for byte in x.to_le_bytes() {
        write!(bytes, "{byte:02x}").unwrap();
    }
    Some(format!("{}{bytes}{}", &hex[..66], &hex[82..]))
}

#[test]
fn retained_capture_rows_keep_association_and_fail_closed() {
    const EMPTY: &str = "0103000020e610000000000000";
    let fixture = root().with_file_name("geometry-functions-retained");
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.join("manifest.json")).unwrap()).unwrap();
    let cases = cases_from(&manifest);
    let (mut accepted, mut rejected) = (Vec::new(), Vec::new());
    let mut controls = std::collections::BTreeSet::new();
    for case in &cases {
        let expected = retained_expected(&fixture, case);
        if case.error.is_some() {
            for answered in ["", "1\tSRID=4326;POINT(0 0)\n"] {
                assert!(
                    std::panic::catch_unwind(|| check_retained(
                        &case.name,
                        case,
                        &expected,
                        Ok(answered)
                    ))
                    .is_err(),
                    "{}: rows passed as the recorded error",
                    case.name
                );
            }
            controls.insert("missing error");
            continue;
        }
        let rows: Vec<_> = expected.lines().collect();
        let mut wrong = Vec::new();
        if rows.is_empty() {
            wrong.push(("rows for none", "1\tSRID=4326;POINT(0 0)\n".to_owned()));
        } else {
            wrong.push(("dropped row", rows[..rows.len() - 1].join("\n")));
            wrong.push(("duplicated row", format!("{expected}{}\n", rows[0])));
            if rows.len() > 1 {
                wrong.push((
                    "reordered rows",
                    rows.iter().rev().copied().collect::<Vec<_>>().join("\n"),
                ));
            }
            for column in 1..case.kinds.len() {
                if case.buffer.as_ref().is_some_and(|b| b.column == column) {
                    continue;
                }
                wrong.extend(
                    change_cells(&expected, column, |_| Some("changed".to_owned()))
                        .map(|text| ("changed cell", text)),
                );
            }
        }
        if let Some(buffer) = &case.buffer {
            let column = buffer.column;
            let controls_of: [(&str, Option<String>); 3] = [
                (
                    "moved vertex",
                    change_cells(&expected, column, moved_vertex),
                ),
                (
                    "dropped SRID",
                    change_cells(&expected, column, |cell| {
                        cell.strip_prefix("0103000020e6100000")
                            .map(|rest| format!("0103000000{rest}"))
                    }),
                ),
                (
                    "NULL as EMPTY",
                    change_cells(&expected, column, |cell| {
                        (cell == "\\N").then(|| EMPTY.to_owned())
                    }),
                ),
            ];
            wrong.extend(
                controls_of
                    .into_iter()
                    .filter_map(|(name, text)| text.map(|text| (name, text))),
            );
            accepted.push((case.name.clone(), case, expected.clone(), expected.clone()));
        } else {
            check_retained(&case.name, case, &expected, Ok(&expected));
        }
        for (name, actual) in wrong {
            assert_ne!(actual, expected, "{}: {name} changes nothing", case.name);
            controls.insert(name);
            if case.buffer.is_some() {
                rejected.push((
                    format!("{}: {name}", case.name),
                    case,
                    actual,
                    expected.clone(),
                ));
            } else {
                assert!(
                    std::panic::catch_unwind(|| check_retained(
                        &case.name,
                        case,
                        &expected,
                        Ok(&actual)
                    ))
                    .is_err(),
                    "{}: {name} {actual:?} passed",
                    case.name
                );
            }
        }
        if case.kinds == b"ib" {
            for actual in [
                expected.replace("true", "\\N").replace("false", "\\N"),
                expected.replace("true", "1").replace("false", "0"),
            ] {
                assert!(
                    std::panic::catch_unwind(|| check_retained(
                        &case.name,
                        case,
                        &expected,
                        Ok(&actual)
                    ))
                    .is_err(),
                    "{}: {actual:?} passed",
                    case.name
                );
            }
        }
    }
    assert!(comparison_batch_matches(&accepted).iter().all(|&m| m));
    for (matched, (label, ..)) in comparison_batch_matches(&rejected).iter().zip(&rejected) {
        assert!(!matched, "{label} passed");
    }
    for control in [
        "moved vertex",
        "dropped SRID",
        "NULL as EMPTY",
        "missing error",
        "rows for none",
    ] {
        assert!(controls.contains(control), "no case exercises {control}");
    }
}

struct RetainedPoints {
    ids: Vec<i32>,
    xy: Vec<f64>,
    validity: Vec<u8>,
    buffers: [[*const std::ffi::c_void; 2]; 4],
    children: [ArrowArray; 3],
    pointers: [*mut ArrowArray; 3],
    releases: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

unsafe extern "C" fn release_retained_child(array: *mut ArrowArray) {
    // SAFETY: the root owns child storage; a child release only marks its record.
    unsafe { (*array).release = None };
}

unsafe extern "C" fn release_retained_points(array: *mut ArrowArray) {
    // SAFETY: private_data is the unique Box moved into this live root.
    unsafe {
        let owned = Box::from_raw((*array).private_data.cast::<RetainedPoints>());
        (*array).release = None;
        owned
            .releases
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        drop(owned);
    }
}

unsafe extern "C" fn release_retained_schema(schema: *mut ArrowSchema) {
    // SAFETY: the temporary schema borrows storage until copy_schema completes.
    unsafe { (*schema).release = None };
}

/// Own native Point roots from the fixture owner's typed ordinate-bit trees.
/// NULL validity is independent of EMPTY NaN ordinates; no WKB is decoded.
fn retained_point_roots(
    manifest: &serde_json::Value,
    releases: std::sync::Arc<std::sync::atomic::AtomicUsize>,
) -> (ArrowSchema, ArrowDeviceArray) {
    type Row = (i32, Option<(u32, u32, i32, [String; 2])>);
    let rows: Vec<Row> = serde_json::from_value(manifest["input"]["rows"].clone()).unwrap();
    assert!(!rows.is_empty(), "missing retained input rows");
    let mut owned = Box::new(RetainedPoints {
        ids: Vec::new(),
        xy: Vec::new(),
        validity: vec![0; rows.len().div_ceil(8)],
        buffers: [[std::ptr::null(); 2]; 4],
        children: std::array::from_fn(|_| ArrowArray::default()),
        pointers: [std::ptr::null_mut(); 3],
        releases,
    });
    let mut nulls = 0;
    for (row, (id, point)) in rows.into_iter().enumerate() {
        owned.ids.push(id);
        if let Some((family, axes, srid, bits)) = point {
            assert_eq!((family, axes, srid), (1, 0, 4326));
            owned
                .xy
                .extend(bits.map(|bits| f64::from_bits(u64::from_str_radix(&bits, 16).unwrap())));
            owned.validity[row / 8] |= 1 << (row % 8);
        } else {
            owned.xy.extend([0.0; 2]);
            nulls += 1;
        }
    }
    let length = owned.ids.len() as i64;
    owned.buffers[1][1] = owned.ids.as_ptr().cast();
    owned.buffers[2][0] = owned.validity.as_ptr().cast();
    owned.buffers[3][1] = owned.xy.as_ptr().cast();
    for (i, buffers) in [1, 2, 3].into_iter().enumerate() {
        owned.children[i] = ArrowArray {
            length: if i == 2 { 2 * length } else { length },
            null_count: if i == 1 { nulls } else { 0 },
            n_buffers: if i == 1 { 1 } else { 2 },
            buffers: owned.buffers[buffers].as_mut_ptr(),
            release: Some(release_retained_child),
            ..ArrowArray::default()
        };
        owned.pointers[i] = &mut owned.children[i];
    }
    owned.children[1].n_children = 1;
    owned.children[1].children = &mut owned.pointers[2];
    let mut metadata = 2_i32.to_ne_bytes().to_vec();
    for (key, value) in manifest["input"]["metadata"].as_object().unwrap() {
        for text in [key.as_str(), value.as_str().unwrap()] {
            metadata.extend((text.len() as i32).to_ne_bytes());
            metadata.extend(text.as_bytes());
        }
    }
    let mut fields: [ArrowSchema; 3] = std::array::from_fn(|_| ArrowSchema::default());
    for (field, (format, name)) in
        fields
            .iter_mut()
            .zip([(c"i", c"i"), (c"+w:2", c"g"), (c"g", c"xy")])
    {
        field.format = format.as_ptr();
        field.name = name.as_ptr();
        field.release = Some(release_retained_schema);
    }
    fields[1].metadata = metadata.as_ptr().cast();
    fields[1].flags = ARROW_FLAG_NULLABLE;
    fields[1].n_children = 1;
    let mut coordinate = &mut fields[2] as *mut ArrowSchema;
    fields[1].children = &mut coordinate;
    let mut pointers = fields.each_mut().map(|field| field as *mut ArrowSchema);
    let schema = ArrowSchema {
        format: c"+s".as_ptr(),
        n_children: 2,
        children: pointers.as_mut_ptr(),
        release: Some(release_retained_schema),
        ..ArrowSchema::default()
    };
    // SAFETY: all borrowed schema strings, children and metadata remain live through the deep copy.
    let schema = unsafe { copy_schema(&schema) }.unwrap();
    let array = ArrowArray {
        length,
        n_buffers: 1,
        n_children: 2,
        buffers: owned.buffers[0].as_mut_ptr(),
        children: owned.pointers.as_mut_ptr(),
        release: Some(release_retained_points),
        private_data: Box::into_raw(owned).cast(),
        ..ArrowArray::default()
    };
    (
        schema,
        ArrowDeviceArray {
            array,
            ..ArrowDeviceArray::default()
        },
    )
}
#[test]
fn retained_point_records_preserve_input_and_release_once() {
    let path = root()
        .with_file_name("geometry-functions-retained")
        .join("manifest.json");
    let manifest: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let rows = manifest["input"]["rows"].as_array().unwrap();
    let releases = std::sync::Arc::<std::sync::atomic::AtomicUsize>::default();
    let (schema, batch) = retained_point_roots(&manifest, releases.clone());
    let children = batch.array.children;
    let fields = schema.children;
    // SAFETY: the roots own live storage and are moved into its release owner.
    let records = unsafe { ArrowProducerRecords::new(schema, vec![batch]) };
    // SAFETY: records keeps every referenced child and buffer live through these reads.
    unsafe {
        let id = &**children;
        let geometry = &**children.add(1);
        let coordinates = &**geometry.children;
        let ids = std::slice::from_raw_parts((*id.buffers.add(1)).cast::<i32>(), rows.len());
        let xy =
            std::slice::from_raw_parts((*coordinates.buffers.add(1)).cast::<f64>(), 2 * rows.len());
        let mask = *(*geometry.buffers).cast::<u8>();
        assert_eq!(std::ffi::CStr::from_ptr((**fields.add(1)).format), c"+w:2");
        for (row, input) in rows.iter().enumerate() {
            assert_eq!(ids[row], input[0].as_i64().unwrap() as i32);
            assert_eq!((mask >> row) & 1 != 0, !input[1].is_null());
            if !input[1].is_null() {
                for axis in 0..2 {
                    let bits =
                        u64::from_str_radix(input[1][3][axis].as_str().unwrap(), 16).unwrap();
                    assert_eq!(xy[2 * row + axis].to_bits(), bits);
                }
            }
        }
    }
    assert_eq!(releases.load(std::sync::atomic::Ordering::SeqCst), 0);
    drop(records);
    assert_eq!(releases.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// Literal controls grade unchanged geometry/radius pairs, strictness grades
/// NULL, and an integer-coordinate model grades a positive boundary.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn dwithin_radius_columns_match_literal_postgis_controls() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let case = cases()
        .into_iter()
        .find(|c| c.name == "distances-of-every-family")
        .unwrap();
    let zero = fs::read_to_string(root().join("dwithin-negative-zero-radius.tsv")).unwrap();
    let positive = fs::read_to_string(root().join("distances-of-every-family.tsv")).unwrap();
    let controls: Vec<_> = zero
        .lines()
        .zip(positive.lines())
        .map(|(zero, positive)| {
            let (id, zero) = zero.split_once('\t').unwrap();
            let cells: Vec<_> = positive.split('\t').collect();
            assert_eq!(id, cells[0]);
            (id.parse::<i64>().unwrap(), zero, cells[3])
        })
        .collect();
    assert!(!controls.is_empty());
    let mut expected = String::new();
    for (id, zero, positive) in &controls {
        let value = match id % 3 {
            0 => "\\N",
            1 => zero,
            _ => positive,
        };
        writeln!(expected, "{id}\t{value}").unwrap();
    }
    let source = "(SELECT *, CASE WHEN id % 3 = 0 THEN NULL::float8 \
                  WHEN id % 3 = 1 THEN '-0'::float8 ELSE 1.5 END AS radius FROM plain) s";
    let g = "ST_GeomFromWKB(s.geom)";
    let point = "ST_GeomFromText('POINT (2 1)')";
    for chunks in [None, Some("3")] {
        match chunks {
            Some(n) => std::env::set_var(CHUNK_ROWS, n),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for operands in [format!("{g}, {point}"), format!("{point}, {g}")] {
                let predicate = format!("ST_DWithin({operands}, s.radius)");
                let sql = format!("SELECT id, {predicate} AS nearby FROM {source} ORDER BY id");
                assert_eq!(
                    run_sql(&case, &bootstrap, fusion, &sql).unwrap(),
                    expected,
                    "{sql} {chunks:?} {fusion:?}"
                );
                let sql = format!("SELECT id FROM {source} WHERE {predicate} ORDER BY id");
                let kept: String = expected
                    .lines()
                    .filter_map(|row| {
                        let (id, value) = row.split_once('\t').unwrap();
                        (value == "true").then(|| format!("{id}\n"))
                    })
                    .collect();
                assert_eq!(
                    run_sql(&case, &bootstrap, fusion, &sql).unwrap(),
                    kept,
                    "{sql} {chunks:?} {fusion:?}"
                );
            }
            // The line (2,2)-(2,5) is exactly one unit from (2,1).
            let sql = format!(
                "SELECT id, ST_DWithin({g}, {point}, s.radius) FROM \
                (SELECT *, CASE WHEN id = 6 THEN 1.0::float8 ELSE 0.0 END AS radius FROM plain) s \
                WHERE id IN (6, 7) ORDER BY id"
            );
            assert_eq!(
                run_sql(&case, &bootstrap, fusion, &sql).unwrap(),
                "6\ttrue\n7\ttrue\n"
            );
            for operands in ["g, ST_Point(2.0, 1.0)", "ST_Point(2.0, 1.0), g"] {
                let source = "(SELECT id, ST_GeomFromWKB(geom) AS g, CASE id WHEN 1 THEN 'NaN'::float8 WHEN 2 THEN 'Infinity'::float8 WHEN 3 THEN '-Infinity'::float8 ELSE NULL::float8 END AS radius FROM join_polygon_required) s";
                let predicate =
                    format!("CASE WHEN id = 3 THEN false ELSE ST_DWithin({operands}, radius) END");
                let sql = format!("SELECT id, {predicate} FROM {source} ORDER BY id");
                assert_eq!(
                    run_sql(&case, &bootstrap, fusion, &sql).unwrap(),
                    "1\tfalse\n2\ttrue\n3\tfalse\n4\t\\N\n",
                    "{sql} {chunks:?} {fusion:?}"
                );
                let sql = format!("SELECT id FROM {source} WHERE {predicate} ORDER BY id");
                assert_eq!(
                    run_sql(&case, &bootstrap, fusion, &sql).unwrap(),
                    "2\n",
                    "{sql} {chunks:?} {fusion:?}"
                );
            }
            let source = "(SELECT *, CASE WHEN id % 2 = 0 THEN 2.0 ELSE NULL::float8 END AS radius FROM plain) a";
            let target = "(SELECT *, CASE WHEN id % 2 = 0 THEN 2.0 ELSE NULL::float8 END AS radius FROM knots) b";
            let reference =
                fs::read_to_string(root().join("pair-distances-of-every-family.tsv")).unwrap();
            for (side, radius_id) in [("a", 0), ("b", 1)] {
                let sql = format!("SELECT a.id, b.id, ST_DWithin(ST_GeomFromWKB(b.geom), ST_GeomFromWKB(a.geom), {side}.radius) \
                                   FROM {source} JOIN {target} ON a.id % 5 = b.id");
                let mut paired: Vec<_> = reference
                    .lines()
                    .map(|row| {
                        let cells: Vec<_> = row.split('\t').collect();
                        let id: i64 = cells[radius_id].parse().unwrap();
                        format!(
                            "{}\t{}\t{}",
                            cells[0],
                            cells[1],
                            if id % 2 == 0 { cells[3] } else { "\\N" }
                        )
                    })
                    .collect();
                paired.sort();
                let actual = run_sql(&case, &bootstrap, fusion, &sql).unwrap();
                let mut actual: Vec<_> = actual.lines().map(str::to_owned).collect();
                actual.sort();
                assert_eq!(actual, paired, "{sql} {chunks:?} {fusion:?}");
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn dwithin_radius_columns_preserve_lazy_row_errors() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let all_cases = cases();
    let case = all_cases
        .iter()
        .find(|c| c.name == "dwithin-negative-radius")
        .unwrap();
    let reference = fs::read_to_string(root().join("distances-of-every-family.tsv")).unwrap();
    let values: Vec<_> = reference
        .lines()
        .map(|row| {
            let cells: Vec<_> = row.split('\t').collect();
            (cells[0], if cells[0] == "6" { "\\N" } else { cells[3] })
        })
        .collect();
    let source =
        "(SELECT *, CASE WHEN id = 1 THEN -1.0::float8 WHEN id = 6 THEN NULL::float8 ELSE 1.5 END AS radius FROM plain) s";
    let predicate = "ST_DWithin(ST_GeomFromWKB(s.geom), ST_GeomFromText('POINT (2 1)'), s.radius)";
    let mut filtered = String::new();
    let mut selected = String::new();
    let mut case_rows = String::new();
    let mut null_rows = String::new();
    for (id, value) in &values {
        if *id != "1" {
            writeln!(filtered, "{id}\t{value}").unwrap();
            writeln!(null_rows, "{id}\t\\N").unwrap();
            if *value == "true" {
                writeln!(selected, "{id}").unwrap();
            }
        }
        writeln!(
            case_rows,
            "{id}\t{}",
            if *id == "1" { "false" } else { value }
        )
        .unwrap();
    }
    for chunks in [None, Some("3")] {
        match chunks {
            Some(n) => std::env::set_var(CHUNK_ROWS, n),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for (sql, expected) in [
                (format!("SELECT id, {predicate} FROM {source} WHERE id <> 1 ORDER BY id"), filtered.clone()),
                (format!("SELECT * FROM (SELECT id, {predicate} AS nearby FROM {source}) q WHERE id <> 1 ORDER BY id"), filtered.clone()),
                (format!("SELECT id, CASE WHEN id <> 1 THEN {predicate} ELSE false END FROM {source} ORDER BY id"), case_rows.clone()),
                (format!("SELECT id FROM {source} WHERE {predicate} AND id <> 1 ORDER BY id"), selected.clone()),
                (format!("SELECT id FROM {source} WHERE id <> 1 AND {predicate} ORDER BY id"), selected.clone()),
                (format!("SELECT id FROM {source} WHERE {predicate} OR id = 1 ORDER BY id"), format!("1\n{selected}")),
                (format!("SELECT id, {predicate} FROM {source} ORDER BY id DESC LIMIT 1"), "20\tfalse\n".to_owned()),
                ("SELECT id, nearby FROM (SELECT id, ST_DWithin(ST_SetSRID(ST_GeomFromWKB(geom), 4326), ST_GeomFromText('POINT (2 1)'), radius) AS nearby FROM (SELECT *, CASE WHEN id = 1 THEN 1.5 ELSE NULL::float8 END AS radius FROM plain) s) q WHERE id <> 1 ORDER BY id".to_owned(),
                 null_rows.clone()),
                ("SELECT id, ST_DWithin(ST_SetSRID(ST_GeomFromWKB(geom), 4326), ST_GeomFromText('POINT (2 1)'), radius) FROM (SELECT *, CASE WHEN id = 1 THEN 1.5 ELSE NULL::float8 END AS radius FROM plain) s ORDER BY id DESC LIMIT 1".to_owned(),
                 "20\t\\N\n".to_owned()),
            ] {
                assert_eq!(run_sql(case, &bootstrap, fusion, &sql).unwrap_or_else(|error| panic!("{sql} {chunks:?} {fusion:?}: {error}")), expected, "{sql} {chunks:?} {fusion:?}");
            }
            let sql = "SELECT id, ST_DWithin(ST_SetSRID(ST_GeomFromWKB(geom), 4326), ST_Point(2.0, 1.0), radius) FROM (SELECT *, CASE WHEN id = 1 THEN -1.0::float8 ELSE 1.5 END AS radius FROM plain) s ORDER BY id";
            case.error
                .as_ref()
                .unwrap()
                .check(sql, &run_sql(case, &bootstrap, fusion, sql).unwrap_err());
            for name in [
                "dwithin-negative-radius",
                "dwithin-negative-radius-of-empty-rows",
                "dwithin-negative-radius-of-null-rows",
            ] {
                let control = all_cases.iter().find(|c| c.name == name).unwrap();
                let sql = fs::read_to_string(root().join(format!("{name}.sql"))).unwrap();
                let radius = if name == "dwithin-negative-radius-of-empty-rows" {
                    "-0.5"
                } else {
                    "-1.0"
                };
                let sql = sql.replace(radius, "s.radius").replace("FROM plain", &format!("FROM (SELECT *, CASE WHEN id > 0 THEN {radius}::float8 ELSE 1.5 END AS radius FROM plain) s"));
                for sql in [
                    sql.clone(),
                    sql.replace(&format!("{radius}::float8"), "'-Infinity'::float8"),
                ] {
                    let actual = run_sql(control, &bootstrap, fusion, &sql);
                    if let Some(error) = &control.error {
                        error.check(&sql, &actual.unwrap_err());
                    } else {
                        assert_eq!(
                            actual.unwrap(),
                            fs::read_to_string(root().join(format!("{name}.tsv"))).unwrap()
                        );
                    }
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn dwithin_radius_columns_are_topology_join_residuals() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut case = cases()
        .into_iter()
        .find(|c| c.name == "dwithin-negative-radius")
        .unwrap();
    let negative = case.error.take().unwrap();
    case.kinds = b"ii".to_vec();
    case.ordered = true;
    // Fixture rectangles [3i, 3i+1] x [0, 1] intersect exactly themselves.
    // Their self-distance is zero, so any nonnegative radius keeps that pair.
    for chunks in [None, Some("3")] {
        match chunks {
            Some(n) => std::env::set_var(CHUNK_ROWS, n),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for operands in ["p.g, q.g", "q.g, p.g"] {
                for radius in ["p.r", "q.r"] {
                    let within = format!("ST_DWithin({operands}, {radius})");
                    let intersects = format!("ST_Intersects({operands})");
                    for condition in [
                        format!("{within} AND {intersects}"),
                        format!("{intersects} AND {within}"),
                    ] {
                        for (r, keep_first, guard) in [
                            ("id * 1000.0", true, ""),
                            (
                                "CASE WHEN id = 1 THEN NULL::float8 ELSE 1000.0 END",
                                false,
                                "",
                            ),
                            (
                                "CASE WHEN id = 1 THEN -1.0::float8 ELSE 1000.0 END",
                                false,
                                " AND p.id <> 1",
                            ),
                        ] {
                            let source = format!("(SELECT id, ST_GeomFromWKB(geom) AS g, {r} AS r FROM join_polygon_required)");
                            let condition = format!("{condition}{guard}");
                            for join in ["JOIN", "LEFT JOIN", "EXISTS"] {
                                let sql = if join == "EXISTS" {
                                    format!("SELECT p.id FROM {source} p WHERE EXISTS (SELECT 1 FROM {source} q WHERE {condition}) ORDER BY p.id")
                                } else {
                                    format!("SELECT p.id, q.id FROM {source} p {join} {source} q ON {condition} ORDER BY p.id, q.id")
                                };
                                let expected: String = (1..=4)
                                    .filter_map(|id| {
                                        let matched = id != 1 || keep_first;
                                        if join == "EXISTS" {
                                            matched.then(|| format!("{id}\n"))
                                        } else if matched {
                                            Some(format!("{id}\t{id}\n"))
                                        } else {
                                            (join == "LEFT JOIN").then(|| format!("{id}\t\\N\n"))
                                        }
                                    })
                                    .collect();
                                case.kinds = if join == "EXISTS" {
                                    b"i".to_vec()
                                } else {
                                    b"ii".to_vec()
                                };
                                let label = format!("{sql} {chunks:?} {fusion:?}");
                                let actual = run_sql(&case, &bootstrap, fusion, &sql)
                                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                                compare(&label, &case, &actual, &expected);
                            }
                        }
                        let source = "(SELECT id, ST_GeomFromWKB(geom) AS g, id * -1.0 AS r FROM join_polygon_required)";
                        for sql in [
                            format!("SELECT p.id, q.id FROM {source} p JOIN {source} q ON {condition}"),
                            format!("SELECT p.id, q.id FROM {source} p LEFT JOIN {source} q ON {condition}"),
                            format!("SELECT p.id FROM {source} p WHERE EXISTS (SELECT 1 FROM {source} q WHERE {condition})"),
                        ] {
                            negative.check(&sql, &run_sql(&case, &bootstrap, fusion, &sql).unwrap_err());
                        }
                    }
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}
