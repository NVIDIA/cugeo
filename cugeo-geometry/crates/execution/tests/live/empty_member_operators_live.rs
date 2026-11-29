// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Every geometry-carrying SQL operator over Multi geometry with EMPTY
//! members, through the public local-file path on the GPU, against
//! PostgreSQL's rows.
//!
//! A case whose ORDER BY is total compares its rows in order; the others as
//! multisets. A distance-valued column compares within the distance band
//! (`distance_band.rs`), and a Buffer area cell the manifest names
//! (`buffer_areas`) by the BUFFER tolerance
//! (`tests/support/buffer_geometry_comparison.py`), and a centroid cell the
//! manifest names (`centroids`) by the CENTROID tolerance against its input
//! row (same comparer); every other cell exactly.
//! A case with Buffer area cells declares no distance-valued column. Every
//! case must read a row with an EMPTY member: the manifest lists those rows'
//! ids from the reference's ST_GeometryN, the test finds them in the CSV hex WKB it
//! reads, and a case none of whose tables holds one fails.
//! The query profile must show each chunked Parquet run of a case marked
//! streams reading in more than one chunk; each partitioned Parquet run on the
//! default route of a case marked partitioned reading a region input in more
//! than one partition and, when also chunked, restoring stored partitions for
//! the later chunks (the forced-generic route partitions nothing); and no
//! fusion in any forced-generic run.

use crate::buffer_comparison;
use crate::distance_band::{canonical, Band};
use cugeo_geometry_execution::{
    data::arrow::ArrowStreamReader,
    data::HostColumnValues,
    file_query::ResultGeometryEncoding,
    grouped_request::GroupedHostResult,
    native_grouped_request::{HostResultTable, RegisteredTable},
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{write_tsv, NativeQueryBootstrap, QuerySession, SessionMemory},
    source::{CsvGeometry, CsvSourceOptions, FileRelation, LocalFileCatalog},
};
use std::{collections::BTreeMap, fmt::Write as _, fs, path::PathBuf, process::Command, sync::Arc};

const CHILD: &str = "SPATIAL_EXECUTION_EMPTY_MEMBER_OPERATORS_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const PARTITION_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS";
const RUN_MARK: &str = "empty-member-operators-run ";
const TEST: &str = "empty_member_operators_live::empty_member_operators_match_postgresql";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/empty-member-operators")
}

struct Case {
    name: String,
    geometry: bool,
    streams: bool,
    partitioned: bool,
    ordered: bool,
    geoarrow: bool,
    native: bool,
    parquet_only: bool,
    /// Column types, `f` for Float64.
    types: String,
    band: Band,
    /// Tables read and the ids of their rows with an EMPTY member.
    reads: BTreeMap<String, Vec<i64>>,
    /// Per column, the distance of the Buffer whose area the cell holds;
    /// None when every cell compares as text.
    buffer_areas: Option<Vec<Option<f64>>>,
    /// Columns that hold a centroid or its ordinate.
    centroids: Vec<usize>,
}

struct Manifest {
    /// Tables and whether one geometry type at one dimension fills them.
    tables: Vec<(String, bool)>,
    cases: Vec<Case>,
}

fn manifest() -> Manifest {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let tables = manifest["tables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|table| {
            (
                table["name"].as_str().unwrap().to_owned(),
                table["native"].as_bool().unwrap(),
            )
        })
        .collect();
    let cases: Vec<Case> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let flag = |key: &str| case[key].as_bool().unwrap();
            Case {
                name: case["name"].as_str().unwrap().to_owned(),
                geometry: flag("geometry"),
                streams: flag("streams"),
                partitioned: flag("partitioned"),
                ordered: flag("ordered"),
                geoarrow: flag("geoarrow"),
                native: flag("native"),
                parquet_only: flag("parquet_only"),
                types: case["types"].as_str().unwrap().to_owned(),
                band: Band::of(&manifest, case),
                reads: case["reads"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(table, ids)| {
                        let ids = ids.as_array().unwrap().iter();
                        (table.clone(), ids.map(|id| id.as_i64().unwrap()).collect())
                    })
                    .collect(),
                buffer_areas: serde_json::from_value(case["buffer_areas"].clone()).unwrap(),
                centroids: serde_json::from_value(case["centroids"].clone()).unwrap(),
            }
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    Manifest { tables, cases }
}

/// Whether the ISO WKB record at `bytes[*at..]` is EMPTY, and whether it is a
/// Multi with an EMPTY member; advances `at` past it.
fn walk(bytes: &[u8], at: &mut usize) -> (bool, bool) {
    let little = bytes[*at] == 1;
    let word = |at: usize| -> [u8; 4] { bytes[at..at + 4].try_into().unwrap() };
    let count = |at: &mut usize| {
        let raw = word(*at);
        *at += 4;
        (if little {
            u32::from_le_bytes(raw)
        } else {
            u32::from_be_bytes(raw)
        }) as usize
    };
    *at += 1;
    let code = count(at);
    let axes = [2, 3, 3, 4][code / 1000];
    match code % 1000 {
        1 => {
            let ordinates = &bytes[*at..*at + 8 * axes];
            *at += 8 * axes;
            let nan = |ordinate: &[u8]| {
                let raw: [u8; 8] = ordinate.try_into().unwrap();
                f64::from_bits(if little {
                    u64::from_le_bytes(raw)
                } else {
                    u64::from_be_bytes(raw)
                })
                .is_nan()
            };
            (ordinates.chunks(8).all(nan), false)
        }
        2 => {
            let points = count(at);
            *at += 8 * axes * points;
            (points == 0, false)
        }
        3 => {
            let rings = count(at);
            for _ in 0..rings {
                let points = count(at);
                *at += 8 * axes * points;
            }
            (rings == 0, false)
        }
        4..=6 => {
            let members = count(at);
            let mut empty_member = false;
            for _ in 0..members {
                empty_member |= walk(bytes, at).0;
            }
            (members == 0, empty_member)
        }
        other => panic!("WKB type {other}"),
    }
}

/// The ids of `table`'s rows with an EMPTY Multi member, read from its CSV hex WKB.
fn empty_member_ids(table: &str) -> Vec<i64> {
    let text = fs::read_to_string(root().join(format!("{table}.csv"))).unwrap();
    text.lines()
        .skip(1)
        .filter_map(|line| {
            let mut fields = line.splitn(3, ',');
            let id: i64 = fields.next()?.parse().unwrap();
            let hex = fields.next()?;
            let bytes: Vec<u8> = (0..hex.len() / 2)
                .map(|at| u8::from_str_radix(&hex[2 * at..2 * at + 2], 16).unwrap())
                .collect();
            (!bytes.is_empty() && walk(&bytes, &mut 0).1).then_some(id)
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Parquet,
    CsvHex,
    CsvWkt,
    Native,
}

fn catalog(tables: &[String], source: Source) -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    for table in tables {
        let csv = |column: &str, wkt: bool| {
            let column = column.to_owned();
            CsvSourceOptions::new(
                if wkt {
                    CsvGeometry::Wkt { column }
                } else {
                    CsvGeometry::HexWkb { column }
                },
                0,
            )
        };
        match source {
            Source::Parquet => catalog
                .insert_file(table, root().join(format!("{table}.parquet")))
                .unwrap(),
            Source::CsvHex => catalog
                .insert_csv(
                    table,
                    root().join(format!("{table}.csv")),
                    csv("wkb", false),
                )
                .unwrap(),
            Source::CsvWkt => catalog
                .insert_csv(table, root().join(format!("{table}.csv")), csv("wkt", true))
                .unwrap(),
            Source::Native => {}
        }
    }
    catalog
}

/// A session of `fusion`'s route holding every native table: a WKB read of
/// the table, exported as GeoArrow and registered.
fn session(
    manifest: &Manifest,
    fusion: Fusion,
) -> (QuerySession, BTreeMap<String, RegisteredTable>) {
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory::default(),
    )
    .unwrap()
    .with_select_options(SelectOptions {
        fusion,
        ..SelectOptions::default()
    });
    let mut registered = BTreeMap::new();
    for (table, _) in manifest.tables.iter().filter(|(_, native)| *native) {
        let sql = format!("SELECT id, ST_GeomFromWKB(geometry) AS geometry FROM {table}");
        let catalog = catalog(std::slice::from_ref(table), Source::Parquet);
        let mut result = session
            .execute(&sql, &catalog, ResultGeometryEncoding::GeoArrow)
            .unwrap_or_else(|error| panic!("{table} as GeoArrow: {error}"));
        let host = Arc::new(
            result
                .export_host_table(None)
                .unwrap_or_else(|error| panic!("{table} GeoArrow export: {error}")),
        );
        let stream = HostResultTable::arrow_stream(&host).unwrap();
        // SAFETY: the stream is live and moved here.
        let mut reader = unsafe { ArrowStreamReader::of_array_stream(stream) };
        let schema = reader.schema().unwrap();
        let table_registered = session
            .register_arrow_batches(schema, &[], false, || reader.pull())
            .unwrap();
        registered.insert(table.clone(), table_registered);
    }
    (session, registered)
}

fn rows(tsv: &str, case: &Case) -> Vec<Vec<String>> {
    let mut rows: Vec<_> = tsv
        .lines()
        .map(|line| canonical(line, &case.types))
        .collect();
    if !case.ordered {
        rows.sort_unstable();
    }
    rows
}

/// `result`'s rows, tab-separated, NULL as `\N`: an Int64 cell in decimal
/// and a Binary cell (an ISO WKB geometry) as the lowercase hex PostgreSQL's
/// `encode(..., 'hex')` writes.
fn binary_tsv(result: &GroupedHostResult) -> String {
    let mut tsv = String::new();
    for row in 0..usize::try_from(result.row_count()).unwrap() {
        for (index, column) in result.columns().iter().enumerate() {
            if index != 0 {
                tsv.push('\t');
            }
            if column.validity().is_some_and(|validity| validity[row] == 0) {
                tsv.push_str("\\N");
                continue;
            }
            match column.values() {
                HostColumnValues::Int64(values) => write!(tsv, "{}", values[row]).unwrap(),
                HostColumnValues::Binary(values) => {
                    for byte in &values[row] {
                        write!(tsv, "{byte:02x}").unwrap();
                    }
                }
                other => panic!("unexpected result column {other:?}"),
            }
        }
        tsv.push('\n');
    }
    tsv
}

/// What the profile showed for one run: the chunks of each planned scan, the
/// partitions of each partitioned execution, the restores of each partition
/// cache and the fusions of each selection.
#[derive(Default)]
struct Seen {
    label: String,
    chunks: Vec<u64>,
    partitions: Vec<u64>,
    restores: Vec<u64>,
    fused: Vec<usize>,
}

/// One delivery of a case: its source, scan chunk rows and partition rows.
#[derive(Clone, Copy)]
struct Leg {
    source: Source,
    chunk_rows: Option<&'static str>,
    partition_rows: Option<&'static str>,
}

fn legs(case: &Case) -> Vec<Leg> {
    let mut legs = vec![
        Leg {
            source: Source::Parquet,
            chunk_rows: None,
            partition_rows: None,
        },
        Leg {
            source: Source::Parquet,
            chunk_rows: Some("5"),
            partition_rows: None,
        },
    ];
    if !case.parquet_only {
        for source in [Source::CsvHex, Source::CsvWkt] {
            legs.push(Leg {
                source,
                chunk_rows: None,
                partition_rows: None,
            });
        }
    }
    if case.partitioned {
        for chunk_rows in [None, Some("5")] {
            legs.push(Leg {
                source: Source::Parquet,
                chunk_rows,
                partition_rows: Some("2"),
            });
        }
    }
    if case.native {
        legs.push(Leg {
            source: Source::Native,
            chunk_rows: None,
            partition_rows: None,
        });
    }
    legs
}

/// The result encodings a case runs in: EWKB and, for a geometry result, ISO
/// WKB and, where one GeoArrow type carries it, native GeoArrow.
fn encodings(case: &Case) -> Vec<ResultGeometryEncoding> {
    let mut encodings = vec![ResultGeometryEncoding::Ewkb];
    if case.geometry {
        encodings.push(ResultGeometryEncoding::IsoWkb);
    }
    if case.geoarrow {
        encodings.push(ResultGeometryEncoding::GeoArrow);
    }
    encodings
}

fn fusions() -> [Fusion; 2] {
    [Fusion::Enabled, Fusion::Disabled]
}

fn label(case: &Case, leg: Leg, encoding: ResultGeometryEncoding, fusion: Fusion) -> String {
    format!(
        "{} {:?} {encoding:?} {fusion:?} chunk rows {:?} partition rows {:?}",
        case.name, leg.source, leg.chunk_rows, leg.partition_rows
    )
}

/// Every run in order.
fn runs(cases: &[Case]) -> Vec<(String, &Case, Leg, ResultGeometryEncoding, Fusion)> {
    let mut runs = Vec::new();
    for fusion in fusions() {
        for case in cases {
            for leg in legs(case) {
                for encoding in encodings(case) {
                    runs.push((
                        label(case, leg, encoding, fusion),
                        case,
                        leg,
                        encoding,
                        fusion,
                    ));
                }
            }
        }
    }
    runs
}

fn set_knob(name: &str, value: Option<&str>) {
    match value {
        Some(value) => std::env::set_var(name, value),
        None => std::env::remove_var(name),
    }
}

fn child() {
    let manifest = manifest();
    let mut failures = Vec::new();
    let mut buffered = Vec::new();
    for fusion in fusions() {
        let (mut session, registered) = session(&manifest, fusion);
        for case in &manifest.cases {
            let sql = fs::read_to_string(root().join(format!("{}.sql", case.name))).unwrap();
            let tables: Vec<String> = case.reads.keys().cloned().collect();
            for leg in legs(case) {
                set_knob(CHUNK_ROWS, leg.chunk_rows);
                set_knob(PARTITION_ROWS, leg.partition_rows);
                for encoding in encodings(case) {
                    let label = label(case, leg, encoding, fusion);
                    eprintln!("{RUN_MARK}{label}");
                    let mut catalog = catalog(&tables, leg.source);
                    if leg.source == Source::Native {
                        for table in &tables {
                            catalog
                                .insert_registered(
                                    FileRelation::new(table).unwrap(),
                                    registered[table].clone(),
                                )
                                .unwrap();
                        }
                    }
                    let outcome = session
                        .execute(&sql, &catalog, encoding)
                        .map_err(|error| error.to_string())
                        .and_then(|mut result| {
                            result.export_host().map_err(|error| error.to_string())
                        });
                    let tsv = match (outcome, encoding) {
                        (Err(error), _) => {
                            failures.push(format!("{label}: {error}"));
                            continue;
                        }
                        (Ok(result), ResultGeometryEncoding::Ewkb) => {
                            let mut tsv = Vec::new();
                            write_tsv(&result, &mut tsv).unwrap();
                            let tsv = String::from_utf8(tsv).unwrap();
                            tsv.split_once('\n').map_or("", |(_, body)| body).to_owned()
                        }
                        (Ok(result), _) => binary_tsv(&result),
                    };
                    let stem = match leg.source {
                        Source::Native => format!("{}-native", case.name),
                        _ => case.name.clone(),
                    };
                    let file = match encoding {
                        ResultGeometryEncoding::IsoWkb => format!("{stem}-iso.tsv"),
                        _ => format!("{stem}.tsv"),
                    };
                    let mut expected = fs::read_to_string(root().join(file)).unwrap();
                    if encoding == ResultGeometryEncoding::GeoArrow {
                        expected = expected
                            .lines()
                            .map(|row| {
                                let cells: Vec<String> = row
                                    .split('\t')
                                    .map(|cell| {
                                        if cell == "\\N" {
                                            cell.to_owned()
                                        } else {
                                            cell.to_lowercase()
                                        }
                                    })
                                    .collect();
                                cells.join("\t") + "\n"
                            })
                            .collect();
                    }
                    if let Some(areas) = &case.buffer_areas {
                        buffered.push((label, comparison_batch(case, areas, &tsv, &expected), tsv));
                    } else if !case.centroids.is_empty() {
                        let areas = vec![None; case.types.len()];
                        buffered.push((
                            label,
                            comparison_batch(case, &areas, &tsv, &expected),
                            tsv,
                        ));
                    } else if !case.band.rows_match(
                        &rows(&tsv, case),
                        &rows(&expected, case),
                        &case.types,
                    ) {
                        failures.push(format!("{label}:\n{tsv}"));
                    }
                }
            }
            set_knob(CHUNK_ROWS, None);
            set_knob(PARTITION_ROWS, None);
        }
    }
    let batches: Vec<_> = buffered.iter().map(|(_, batch, _)| batch.clone()).collect();
    for ((label, _, tsv), matched) in buffered
        .iter()
        .zip(buffer_comparison::matches(&root(), &batches))
    {
        if !matched {
            failures.push(format!("{label}:\n{tsv}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The comparison request of a case whose Buffer area cells compare by the
/// BUFFER tolerance, whose centroid cells compare by the CENTROID tolerance
/// and whose other cells compare as text; its rows' first cell is the id of
/// a row of the one table it reads.
fn comparison_batch(
    case: &Case,
    areas: &[Option<f64>],
    actual: &str,
    expected: &str,
) -> serde_json::Value {
    let tables: Vec<_> = case.reads.keys().collect();
    assert_eq!(
        tables.len(),
        1,
        "{}: a Buffer area or centroid case reads one table",
        case.name
    );
    assert!(
        case.band.distances.is_empty(),
        "{}: a Buffer area or centroid case declares no distance column",
        case.name
    );
    let cells = |tsv: &str| -> Vec<Vec<String>> {
        tsv.lines()
            .map(|line| line.split('\t').map(str::to_owned).collect())
            .collect()
    };
    serde_json::json!({"actual": cells(actual), "expected": cells(expected), "table": tables[0],
        "column": "geometry", "distances": vec![None::<f64>; areas.len()], "areas": areas,
        "centroids": case.centroids, "ordered": case.ordered})
}

#[test]
fn every_case_reads_a_row_with_an_empty_member() {
    let manifest = manifest();
    for (table, _) in &manifest.tables {
        let found = empty_member_ids(table);
        for case in manifest
            .cases
            .iter()
            .filter(|case| case.reads.contains_key(table))
        {
            assert_eq!(
                case.reads[table], found,
                "{}: rows of {table} with an EMPTY member",
                case.name
            );
        }
    }
    for case in &manifest.cases {
        assert!(
            case.reads.values().any(|ids| !ids.is_empty()),
            "{} reads no row with an EMPTY member",
            case.name
        );
    }
}

/// The native profile goes to the process's stderr, so the test reruns its
/// own binary as a child that executes every run (announcing it on stderr)
/// and checks the scans each run planned.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn empty_member_operators_match_postgresql() {
    if std::env::var_os(CHILD).is_some() {
        child();
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            TEST,
            "--exact",
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
        .env_remove(CHUNK_ROWS)
        .env_remove(PARTITION_ROWS)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child failed: {}\n{stderr}",
        output.status
    );
    let mut seen: Vec<Seen> = Vec::new();
    for line in stderr.lines() {
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            seen.push(Seen {
                label: label.to_owned(),
                ..Seen::default()
            });
            continue;
        }
        // Events before the first run belong to registering the native tables.
        let Some(run) = seen.last_mut() else { continue };
        if line.contains("\"stage\":\"scan_plan\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            run.chunks.push(value["chunks"].as_u64().unwrap());
        } else if line.contains("\"stage\":\"region_partitions\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            run.partitions.push(value["partitions"].as_u64().unwrap());
        } else if line.contains("\"stage\":\"partition_cache\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            run.restores.push(value["restores"].as_u64().unwrap());
        } else if line.contains("\"stage\":\"select\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            run.fused.push(value["fused"].as_array().unwrap().len());
        }
    }
    let manifest = manifest();
    let expected = runs(&manifest.cases);
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    for (seen, (want, case, leg, _, fusion)) in seen.iter().zip(&expected) {
        let label = &seen.label;
        assert_eq!(label, want);
        if matches!(fusion, Fusion::Disabled) {
            assert!(
                !seen.fused.is_empty() && seen.fused.iter().all(|&fused| fused == 0),
                "{label}: fusions {:?}",
                seen.fused
            );
        }
        if leg.source != Source::Parquet {
            continue;
        }
        if case.streams && leg.chunk_rows.is_some() {
            assert!(
                seen.chunks.iter().any(|&chunks| chunks > 1),
                "{label}: chunks {:?}",
                seen.chunks
            );
        }
        if case.partitioned && leg.partition_rows.is_some() && matches!(fusion, Fusion::Enabled) {
            assert!(
                seen.partitions.iter().any(|&partitions| partitions > 1),
                "{label}: partitions {:?}",
                seen.partitions
            );
            if leg.chunk_rows.is_some() {
                assert!(
                    seen.restores.iter().any(|&restores| restores > 0),
                    "{label}: partition restores {:?}",
                    seen.restores
                );
            }
        }
    }
}
