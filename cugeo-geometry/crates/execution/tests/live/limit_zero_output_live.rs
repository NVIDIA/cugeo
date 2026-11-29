// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Rows/errors come from pinned SQL captures or independent retained input models.
//! Unordered prefixes admit captured conditions, never error-driven skipping.
//! Process-wide environment knobs require this module's lock.

use crate::caller_device_pool::CallerDevicePool;
use crate::postgres_errors::ErrorCase;
use cugeo_geometry_execution::{
    data::c_abi::cugeo_geometry_cudf_status_name,
    failure::RefusalClass,
    file_query::{RejectionLayer, ResultGeometryEncoding},
    native_grouped_request::{ArrowGeometryColumn, ArrowGeometryEncoding, ArrowProducerRecords},
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap, QuerySession, SessionMemory,
    },
    source::{CsvGeometry, CsvSourceOptions, FileRelation, FileSource, LocalFileCatalog},
};
use std::{fs, path::PathBuf, process::Command, sync::Mutex};

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const PARTITION_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS";
const STREAM_FAULT: &str = "CUGEO_GEOMETRY_CUDF_TEST_STREAM_FAULT";

static KNOBS: Mutex<()> = Mutex::new(());

/// One delivery of the inputs: scan chunk rows, partition rows, stream fault.
type Leg = (
    Option<&'static str>,
    Option<&'static str>,
    Option<&'static str>,
);

const LEGS: [Leg; 6] = [
    (None, None, None),
    (Some("1"), None, None),
    (Some("2"), None, None),
    (Some("2"), None, Some("empty-chunk")),
    (None, Some("2"), None),
    (Some("2"), Some("2"), None),
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/limit-zero-output")
}

fn manifest() -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap()
}

fn tables(manifest: &serde_json::Value) -> Vec<String> {
    manifest["tables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|table| table.as_str().unwrap().to_owned())
        .collect()
}

/// The manifest's error cases: name, SQL file, PostgreSQL's error and the
/// query stage cuGeo reports it at.
fn errors(manifest: &serde_json::Value) -> Vec<(String, String, ErrorCase, String)> {
    let errors: Vec<_> = manifest["errors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            (
                case["name"].as_str().unwrap().to_owned(),
                case["sql"].as_str().unwrap().to_owned(),
                ErrorCase::parse(&case["error"]),
                case["stage"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    assert!(!errors.is_empty(), "the manifest lists no error case");
    errors
}

fn gaps(manifest: &serde_json::Value) -> Vec<(String, String, String, String, String)> {
    let gaps: Vec<_> = manifest["gaps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|gap| {
            let text = |value: &serde_json::Value| value.as_str().unwrap().to_owned();
            (
                text(&gap["name"]),
                text(&gap["sql"]),
                text(&gap["expected"]),
                text(&gap["failure"]["code"]),
                text(&gap["failure"]["stage"]),
            )
        })
        .collect();
    assert!(!gaps.is_empty(), "the manifest lists no gap");
    gaps
}

/// The failure of a gap's run, `label`: none when it fails with the native
/// status `code` at query stage `stage`, as the gap records, refused as a
/// missing capability.
fn gap_failure(
    label: &str,
    outcome: Result<String, LocalFileQueryError>,
    expected: &str,
    code: &str,
    stage: &str,
) -> Option<String> {
    let error = match outcome {
        Ok(tsv) if tsv == expected => {
            return Some(format!(
                "{label}: answers as PostGIS, so the gap is closed; make it a case in \
                 crates/execution/tests/fixtures/limit-zero-output/manifest.json"
            ))
        }
        Ok(tsv) => return Some(format!("{label}: returned {tsv:?}; PostGIS {expected:?}")),
        Err(error) => error,
    };
    let failure = error.stage_failure();
    let observed = failure.map(|failure| {
        (
            failure.layer(),
            failure
                .native_status()
                .and_then(cugeo_geometry_cudf_status_name),
            failure.stage().as_str(),
            failure.refusal_class(),
        )
    });
    (observed
        != Some((
            RejectionLayer::Native,
            Some(code),
            stage,
            Some(RefusalClass::MissingCapability),
        )))
    .then(|| format!("{label}: expected {code}, a missing capability, at {stage}: {error}"))
}

/// The manifest's Parquet tables and file sources, each under its name: a
/// CSV source declares its WKT column, at SRID 0.
fn file_catalog(manifest: &serde_json::Value) -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    for name in tables(manifest) {
        catalog
            .insert_file(&name, root().join(format!("{name}.parquet")))
            .unwrap();
    }
    for source in manifest["sources"].as_array().unwrap() {
        let name = source["name"].as_str().unwrap();
        let path = root().join(source["file"].as_str().unwrap());
        match source["wkt"].as_str() {
            Some(column) => {
                let options = CsvSourceOptions::new(
                    CsvGeometry::Wkt {
                        column: column.to_owned(),
                    },
                    0,
                );
                catalog.insert_csv(name, path, options).unwrap();
            }
            None => catalog.insert_file(name, path).unwrap(),
        }
    }
    catalog
}

fn request(sql: &str, file_catalog: &LocalFileCatalog) -> LocalFileQueryRequest {
    let sql_path = root().join(sql);
    let file_catalog = file_catalog.clone();
    LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    }
}

fn set_knob(name: &str, value: Option<&str>) {
    match value {
        Some(value) => std::env::set_var(name, value),
        None => std::env::remove_var(name),
    }
}

fn run(
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<String, LocalFileQueryError> {
    let select = SelectOptions {
        fusion,
        ..SelectOptions::default()
    };
    let result = execute_local_file_query_with_options(
        request,
        bootstrap,
        &[],
        select,
        &UniqueKeys::new(),
        0,
        None,
    )?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(String::from_utf8(tsv).unwrap())
}

fn case_failure(
    label: &str,
    case: &serde_json::Value,
    outcome: Result<String, LocalFileQueryError>,
    expected: &str,
) -> Option<String> {
    match outcome {
        Ok(tsv) if tsv == expected => None,
        Ok(tsv) => Some(format!("{label}: expected {expected:?}, got {tsv:?}")),
        Err(error) => match case.get("delivery_error") {
            Some(condition) => {
                for field in ["oracle_sql", "model", "stage"] {
                    assert!(condition[field]
                        .as_str()
                        .is_some_and(|text| !text.is_empty()));
                }
                ErrorCase::parse(condition).check_at(
                    label,
                    &error,
                    condition["stage"].as_str().unwrap(),
                );
                None
            }
            None => Some(format!("{label}: {error}")),
        },
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn counts_over_a_limit_without_columns_match_postgis() {
    let _knobs = KNOBS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let manifest = manifest();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let catalog = file_catalog(&manifest);
    let mut failures = Vec::new();
    for case in manifest["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let request = request(case["sql"].as_str().unwrap(), &catalog);
        let expected = fs::read_to_string(root().join(case["expected"].as_str().unwrap())).unwrap();
        for (chunk_rows, partition_rows, fault) in LEGS {
            set_knob(CHUNK_ROWS, chunk_rows);
            set_knob(PARTITION_ROWS, partition_rows);
            set_knob(STREAM_FAULT, fault);
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!(
                    "{name} {fusion:?} chunk rows {chunk_rows:?} partition rows \
                     {partition_rows:?} fault {fault:?}"
                );
                failures.extend(case_failure(
                    &label,
                    case,
                    run(&request, &bootstrap, fusion),
                    &expected,
                ));
            }
        }
        for knob in [CHUNK_ROWS, PARTITION_ROWS, STREAM_FAULT] {
            std::env::remove_var(knob);
        }
    }
    for (name, sql, error_case, stage) in errors(&manifest) {
        let request = request(&sql, &catalog);
        for (chunk_rows, partition_rows, fault) in LEGS {
            set_knob(CHUNK_ROWS, chunk_rows);
            set_knob(PARTITION_ROWS, partition_rows);
            set_knob(STREAM_FAULT, fault);
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!(
                    "{name} {fusion:?} chunk rows {chunk_rows:?} partition rows \
                     {partition_rows:?} fault {fault:?}"
                );
                match run(&request, &bootstrap, fusion) {
                    Ok(tsv) => failures.push(format!("{label}: returned {tsv:?}, not an error")),
                    Err(error) => {
                        error_case.check_at(&label, &error, &stage);
                    }
                }
            }
        }
        for knob in [CHUNK_ROWS, PARTITION_ROWS, STREAM_FAULT] {
            std::env::remove_var(knob);
        }
    }
    for (name, sql, expected, code, stage) in gaps(&manifest) {
        let request = request(&sql, &catalog);
        let expected = fs::read_to_string(root().join(expected)).unwrap();
        for (chunk_rows, partition_rows, fault) in LEGS {
            set_knob(CHUNK_ROWS, chunk_rows);
            set_knob(PARTITION_ROWS, partition_rows);
            set_knob(STREAM_FAULT, fault);
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!(
                    "{name} {fusion:?} chunk rows {chunk_rows:?} partition rows \
                     {partition_rows:?} fault {fault:?}"
                );
                let outcome = run(&request, &bootstrap, fusion);
                failures.extend(gap_failure(&label, outcome, &expected, &code, &stage));
            }
        }
        for knob in [CHUNK_ROWS, PARTITION_ROWS, STREAM_FAULT] {
            std::env::remove_var(knob);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// How `damaged` is registered in a session from its file's rows.
#[derive(Clone, Copy, Debug)]
enum Registration {
    /// The Result of a query over the file, `d_geom` plain binary.
    Result,
    /// That Result's device export, copied, `d_geom` declared WKB.
    DeclaredWkb,
}

/// Registered tables remain resident; streaming/partitioning legs split other inputs.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn damaged_cases_over_a_registered_table_match_postgis() {
    let _knobs = KNOBS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let manifest = manifest();
    let tables = tables(&manifest);
    let cases: Vec<&serde_json::Value> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["name"].as_str().unwrap().starts_with("damaged-"))
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no damaged-* case");
    let errors: Vec<_> = errors(&manifest)
        .into_iter()
        .filter(|(name, _, _, _)| name.starts_with("damaged-"))
        .collect();
    assert!(
        !errors.is_empty(),
        "the manifest lists no damaged-* error case"
    );
    let gaps: Vec<_> = gaps(&manifest)
        .into_iter()
        .filter(|(name, ..)| name.starts_with("damaged-"))
        .collect();
    assert!(!gaps.is_empty(), "the manifest lists no damaged-* gap");
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut failures = Vec::new();
    for registration in [Registration::Result, Registration::DeclaredWkb] {
        let mut session =
            QuerySession::new(bootstrap.clone(), 0, SessionMemory::default()).unwrap();
        let mut file = LocalFileCatalog::new();
        file.insert_file("damaged", root().join("damaged.parquet"))
            .unwrap();
        let mut rows = session
            .execute(
                "SELECT d_id, d_geom FROM damaged",
                &file,
                ResultGeometryEncoding::Ewkb,
            )
            .unwrap();
        let damaged = match registration {
            Registration::Result => session.register_result(&rows, &[]).unwrap(),
            Registration::DeclaredWkb => {
                // SAFETY: an unbound export whose roots the records own.
                let export = unsafe { rows.export_device(None) }.unwrap();
                let (schema, array) = export.into_roots();
                // SAFETY: the roots were moved out of their export.
                let records = unsafe { ArrowProducerRecords::new(schema, vec![array]) };
                let wkb = [ArrowGeometryColumn {
                    name: "d_geom".to_owned(),
                    encoding: ArrowGeometryEncoding::Wkb,
                }];
                session.register_arrow(records, &wkb, true).unwrap()
            }
        };
        let mut catalog = LocalFileCatalog::new();
        for name in tables.iter().filter(|name| *name != "damaged") {
            catalog
                .insert_file(name, root().join(format!("{name}.parquet")))
                .unwrap();
        }
        catalog
            .insert_registered(FileRelation::new("damaged").unwrap(), damaged)
            .unwrap();
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let sql = fs::read_to_string(root().join(case["sql"].as_str().unwrap())).unwrap();
            let expected =
                fs::read_to_string(root().join(case["expected"].as_str().unwrap())).unwrap();
            for (chunk_rows, partition_rows, fault) in LEGS {
                set_knob(CHUNK_ROWS, chunk_rows);
                set_knob(PARTITION_ROWS, partition_rows);
                set_knob(STREAM_FAULT, fault);
                let label = format!(
                    "{name} {registration:?} chunk rows {chunk_rows:?} partition rows \
                     {partition_rows:?} fault {fault:?}"
                );
                let result = session
                    .execute(&sql, &catalog, ResultGeometryEncoding::Ewkb)
                    .and_then(|mut result| {
                        let host = result
                            .export_host()
                            .map_err(|error| LocalFileQueryError::Native(Box::new(error)))?;
                        let mut tsv = Vec::new();
                        write_tsv(&host, &mut tsv).unwrap();
                        Ok(String::from_utf8(tsv).unwrap())
                    });
                failures.extend(case_failure(&label, case, result, &expected));
            }
        }
        for (name, sql, error_case, stage) in &errors {
            let sql = fs::read_to_string(root().join(sql)).unwrap();
            for (chunk_rows, partition_rows, fault) in LEGS {
                set_knob(CHUNK_ROWS, chunk_rows);
                set_knob(PARTITION_ROWS, partition_rows);
                set_knob(STREAM_FAULT, fault);
                let label = format!(
                    "{name} {registration:?} chunk rows {chunk_rows:?} partition rows \
                     {partition_rows:?} fault {fault:?}"
                );
                match session.execute(&sql, &catalog, ResultGeometryEncoding::Ewkb) {
                    Ok(_) => failures.push(format!("{label}: returned rows, not an error")),
                    Err(error) => {
                        error_case.check_at(&label, &error, stage);
                    }
                }
            }
        }
        for (name, sql, expected, code, stage) in &gaps {
            let sql = fs::read_to_string(root().join(sql)).unwrap();
            let expected = fs::read_to_string(root().join(expected)).unwrap();
            for (chunk_rows, partition_rows, fault) in LEGS {
                set_knob(CHUNK_ROWS, chunk_rows);
                set_knob(PARTITION_ROWS, partition_rows);
                set_knob(STREAM_FAULT, fault);
                let label = format!(
                    "{name} {registration:?} chunk rows {chunk_rows:?} partition rows \
                     {partition_rows:?} fault {fault:?}"
                );
                let outcome = match session.execute(&sql, &catalog, ResultGeometryEncoding::Ewkb) {
                    Ok(mut result) => match result.export_host() {
                        Ok(host) => {
                            let mut tsv = Vec::new();
                            write_tsv(&host, &mut tsv).unwrap();
                            Ok(String::from_utf8(tsv).unwrap())
                        }
                        Err(error) => {
                            failures.push(format!("{label}: {error}"));
                            continue;
                        }
                    },
                    Err(error) => Err(error),
                };
                failures.extend(gap_failure(&label, outcome, &expected, code, stage));
            }
        }
        for knob in [CHUNK_ROWS, PARTITION_ROWS, STREAM_FAULT] {
            std::env::remove_var(knob);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A registered table that keeps its geometry column decoded (a Result
/// published as GeoArrow), read by nothing but a LIMIT 0, loads as zero rows
/// without exporting that column as WKB: under a caller pool capped at half
/// the column's ISO WKB export (21 bytes and an Int32 offset per Point) over
/// what the session holds, the query runs and returns PostgreSQL's header and
/// no row. The pattern is `query_session_live`'s
/// `under_a_limit_a_query_that_names_a_held_zone_keeps_its_geometry`.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn an_unread_decoded_registered_table_runs_under_a_cap_below_its_export() {
    const GIB: u64 = 1 << 30;
    const ROWS: u64 = 661 * 661;
    let pool = CallerDevicePool::new(16 * GIB);
    let memory = SessionMemory {
        device_memory_limit_bytes: 0,
        device_allocator: Some(pool.allocator()),
        device_reserve: None,
    };
    let mut session =
        QuerySession::new(NativeQueryBootstrap::from_process_env().unwrap(), 0, memory).unwrap();
    let mut files = LocalFileCatalog::new();
    files
        .insert_file(
            "trip",
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/spatialbench-q5-local-files/trip.parquet"),
        )
        .unwrap();
    let points = session
        .execute(
            "SELECT ST_GeomFromWKB(b.t_dropoffloc) AS g FROM trip a \
             JOIN trip b ON a.t_tripkey % 1 = b.t_tripkey % 1",
            &files,
            ResultGeometryEncoding::GeoArrow,
        )
        .unwrap();
    assert_eq!(points.info().row_count, ROWS);
    let table = session.register_result(&points, &[]).unwrap();
    drop(points);
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_registered(FileRelation::new("t").unwrap(), table)
        .unwrap();

    let export = ROWS * 21 + (ROWS + 1) * 4;
    let refusals = pool.refusals();
    pool.set_cap(Some(pool.live().0 + export / 2));
    let outcome = session.execute(
        "SELECT ST_X(ST_GeomFromWKB(g)) AS x FROM t LIMIT 0",
        &catalog,
        ResultGeometryEncoding::Ewkb,
    );
    pool.set_cap(None);
    let mut result = outcome.unwrap_or_else(|error| {
        panic!(
            "refused {} allocations under the cap: {error}",
            pool.refusals() - refusals
        )
    });
    let mut tsv = Vec::new();
    write_tsv(&result.export_host().unwrap(), &mut tsv).unwrap();
    assert_eq!(String::from_utf8(tsv).unwrap(), "x\n");
    drop((result, catalog, session));
    assert_eq!(pool.live(), (0, 0));
}

/// The input and chunk count of every `scan_plan` event of `cugeo-geometry-query` running
/// case `name` under the given knobs.
fn scan_plans(name: &str, tables: &[String], knobs: &[(&str, &str)]) -> Vec<(String, u64)> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"));
    command
        .arg("--sql")
        .arg(root().join(format!("{name}.sql")))
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1");
    for table in tables {
        command.arg("--table").arg(format!(
            "{table}={}",
            root().join(format!("{table}.parquet")).display()
        ));
    }
    for (knob, value) in knobs {
        command.env(knob, value);
    }
    let output = command.output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{name}: {stderr}");
    stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|event| event["stage"] == "scan_plan")
        .map(|event| {
            (
                event["input"].as_str().unwrap().to_owned(),
                event["chunks"].as_u64().unwrap(),
            )
        })
        .collect()
}

/// Cases whose first input streams in chunks under the chunk knob, and
/// the cases whose input is split into partitions under the partition knob:
/// (case, input). The legs above run these cases too, so a count they return
/// went through the split input.
const STREAMED: [(&str, &str); 6] = [
    ("scan-below", "points"),
    ("filtered-below", "points"),
    ("sorted-below", "points"),
    ("region-join-below", "points"),
    ("lateral-knn-k2-below", "points"),
    ("dwithin-join-below", "points"),
];
const PARTITIONED: [(&str, &str); 1] = [("dwithin-join-below", "anchors")];

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn the_forced_chunks_and_partitions_split_their_inputs() {
    let _knobs = KNOBS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let manifest = manifest();
    let tables = tables(&manifest);
    let names: Vec<&str> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| case["name"].as_str().unwrap())
        .collect();
    for (name, input, knob) in STREAMED
        .iter()
        .map(|(name, input)| (name, input, CHUNK_ROWS))
        .chain(
            PARTITIONED
                .iter()
                .map(|(name, input)| (name, input, PARTITION_ROWS)),
        )
    {
        assert!(names.contains(name), "{name} is not a fixture case");
        let plans = scan_plans(name, &tables, &[(knob, "2")]);
        let chunks = plans
            .iter()
            .filter(|(planned, _)| planned == input)
            .map(|(_, chunks)| *chunks)
            .max();
        assert!(
            chunks.is_some_and(|chunks| chunks > 1),
            "{name} under {knob}=2 planned {plans:?} for {input}"
        );
    }
}

fn wkb_arrow_metadata() -> Vec<u8> {
    let pairs = [
        ("ARROW:extension:name", "geoarrow.wkb"),
        (
            "ARROW:extension:metadata",
            "{\"crs\":\"4326\",\"crs_type\":\"srid\"}",
        ),
    ];
    let mut bytes = (pairs.len() as i32).to_ne_bytes().to_vec();
    for (key, value) in pairs {
        for text in [key, value] {
            bytes.extend_from_slice(&(text.len() as i32).to_ne_bytes());
            bytes.extend_from_slice(text.as_bytes());
        }
    }
    bytes
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn typed_geometry_sources_preserve_rejections() {
    let _knobs = KNOBS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let corpus: serde_json::Value =
        serde_json::from_slice(&fs::read(root().join("typed.json")).unwrap()).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let metadata = wkb_arrow_metadata();
    let mut checked = 0;
    for chunk in [None, Some("1")] {
        set_knob(CHUNK_ROWS, chunk);
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for kind in ["geojson", "csv", "arrow"] {
                let mut session = QuerySession::new(bootstrap.clone(), 0, SessionMemory::default())
                    .unwrap()
                    .with_select_options(SelectOptions {
                        fusion,
                        ..SelectOptions::default()
                    });
                let mut catalog = LocalFileCatalog::new();
                match kind {
                    "geojson" => catalog
                        .insert_file("t", root().join("typed.geojson"))
                        .unwrap(),
                    "csv" => catalog
                        .insert_csv(
                            "t",
                            root().join("typed.csv"),
                            CsvSourceOptions::new(
                                CsvGeometry::Wkt {
                                    column: "wkt".to_owned(),
                                },
                                4326,
                            ),
                        )
                        .unwrap(),
                    _ => {
                        let mut raw_catalog = LocalFileCatalog::new();
                        raw_catalog
                            .insert_file("raw", root().join("typed.parquet"))
                            .unwrap();
                        let mut raw = session
                            .execute(
                                "SELECT d_id, geometry FROM raw",
                                &raw_catalog,
                                ResultGeometryEncoding::Ewkb,
                            )
                            .unwrap();
                        // SAFETY: the export owns its schema and device array, and registration
                        // copies both columns before the metadata buffer can be released.
                        let export = unsafe { raw.export_device(None) }.unwrap();
                        let (schema, array) = export.into_roots();
                        assert_eq!(schema.n_children, 2);
                        // SAFETY: both child pointers belong to this live two-field export;
                        // the metadata uses Arrow's length-prefixed key/value encoding.
                        unsafe {
                            (**schema.children.add(1)).metadata = metadata.as_ptr().cast();
                        }
                        // SAFETY: these unbound roots were moved from their export.
                        let records = unsafe { ArrowProducerRecords::new(schema, vec![array]) };
                        let registered = session.register_arrow(records, &[], true).unwrap();
                        catalog
                            .insert_registered(FileRelation::new("t").unwrap(), registered)
                            .unwrap();
                    }
                }
                let fixture = &corpus[kind];
                let cases = fixture["cases"].as_array().unwrap();
                let order = fixture["order_divergences"].as_array().unwrap();
                assert!(!cases.is_empty() && !order.is_empty());
                for case in cases.iter().chain(order) {
                    let label = format!("{} {kind} {fusion:?} chunk={chunk:?}", case["name"]);
                    let mut result = session
                        .execute(
                            case["sql"].as_str().unwrap(),
                            &catalog,
                            ResultGeometryEncoding::Ewkb,
                        )
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    let mut tsv = Vec::new();
                    write_tsv(&result.export_host().unwrap(), &mut tsv).unwrap();
                    let observed = String::from_utf8(tsv).unwrap();
                    let expected = case["expected"].as_str().unwrap();
                    assert_eq!(observed.lines().next(), expected.lines().next(), "{label}");
                    let mut observed: Vec<_> = observed.lines().skip(1).collect();
                    let mut expected: Vec<_> = expected.lines().skip(1).collect();
                    observed.sort_unstable();
                    expected.sort_unstable();
                    assert_eq!(observed, expected, "{label}");
                    checked += 1;
                }
                let errors = fixture["errors"].as_array().unwrap();
                assert!(!errors.is_empty());
                for case in errors {
                    let label = format!("{} {kind} {fusion:?} chunk={chunk:?}", case["name"]);
                    let error = match session.execute(
                        case["sql"].as_str().unwrap(),
                        &catalog,
                        ResultGeometryEncoding::Ewkb,
                    ) {
                        Err(error) => error,
                        Ok(_) => panic!("{label}: accepted rejected geometry"),
                    };
                    ErrorCase::parse(case).check(&label, &error);
                    let failure = error.stage_failure().unwrap();
                    assert_eq!(failure.layer(), RejectionLayer::Native, "{label}: {error}");
                    assert_eq!(
                        failure
                            .native_status()
                            .and_then(cugeo_geometry_cudf_status_name),
                        case["code"].as_str(),
                        "{label}: {error}"
                    );
                    assert_eq!(failure.stage().as_str(), "input_load", "{label}: {error}");
                    checked += 1;
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    println!("typed geometry: {checked} checks");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn nonnullable_registered_wkb_keeps_rejected_rows_distinct_from_nulls() {
    use cugeo_geometry_execution::data::arrow::ARROW_FLAG_NULLABLE;
    let _knobs = KNOBS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let corpus: serde_json::Value =
        serde_json::from_slice(&fs::read(root().join("typed.json")).unwrap()).unwrap();
    let fixture = &corpus["arrow"];
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let metadata = wkb_arrow_metadata();
    let mut checked = 0;
    for chunk in [None, Some("1")] {
        set_knob(CHUNK_ROWS, chunk);
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for genuine_null in [false, true] {
                let mut session = QuerySession::new(bootstrap.clone(), 0, SessionMemory::default())
                    .unwrap()
                    .with_select_options(SelectOptions {
                        fusion,
                        ..SelectOptions::default()
                    });
                let mut files = LocalFileCatalog::new();
                files
                    .insert_file("raw", root().join("typed.parquet"))
                    .unwrap();
                let sql = if genuine_null {
                    "SELECT d_id, geometry FROM raw"
                } else {
                    "SELECT d_id, geometry FROM raw WHERE geometry IS NOT NULL"
                };
                let mut raw = session
                    .execute(sql, &files, ResultGeometryEncoding::Ewkb)
                    .unwrap();
                // SAFETY: the live export owns both children, and registration copies
                // their data and schema before this metadata buffer is released.
                let export = unsafe { raw.export_device(None) }.unwrap();
                let (schema, array) = export.into_roots();
                assert_eq!(schema.n_children, 2);
                // SAFETY: the schema belongs to this two-column export. Clearing
                // Arrow's nullable flag supplies the declared source contract.
                unsafe {
                    let geometry = &mut **schema.children.add(1);
                    geometry.metadata = metadata.as_ptr().cast();
                    geometry.flags &= !ARROW_FLAG_NULLABLE;
                }
                // SAFETY: the unbound roots and release callbacks moved from the export.
                let records = unsafe { ArrowProducerRecords::new(schema, vec![array]) };
                let registration = session.register_arrow(records, &[], true);
                if genuine_null {
                    let error = match registration {
                        Err(error) => error,
                        Ok(_) => panic!("nonnullable source accepted genuine NULL"),
                    };
                    assert_eq!(
                        error
                            .stage_failure()
                            .and_then(|failure| failure.native_status())
                            .and_then(cugeo_geometry_cudf_status_name),
                        Some("CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH"),
                        "{error}"
                    );
                    checked += 1;
                    continue;
                }
                let mut catalog = LocalFileCatalog::new();
                catalog
                    .insert_registered(FileRelation::new("t").unwrap(), registration.unwrap())
                    .unwrap();
                for case in fixture["cases"].as_array().unwrap() {
                    let name = case["name"].as_str().unwrap();
                    if name.ends_with("-enough") && name != "sorted-enough" {
                        continue;
                    }
                    let mut result = session
                        .execute(
                            case["sql"].as_str().unwrap(),
                            &catalog,
                            ResultGeometryEncoding::Ewkb,
                        )
                        .unwrap_or_else(|error| {
                            panic!("{name} {fusion:?} chunk={chunk:?}: {error}")
                        });
                    let mut actual = Vec::new();
                    write_tsv(&result.export_host().unwrap(), &mut actual).unwrap();
                    let actual = String::from_utf8(actual).unwrap();
                    let expected = case["expected"].as_str().unwrap();
                    assert_eq!(actual.lines().next(), expected.lines().next());
                    let mut actual: Vec<_> = actual.lines().skip(1).collect();
                    // The input is the pinned table with its genuine NULL row (ID 3)
                    // removed before the nonnullable declaration is supplied.
                    let mut expected: Vec<_> = expected
                        .lines()
                        .skip(1)
                        .filter(|line| line.split('\t').next() != Some("3"))
                        .collect();
                    actual.sort_unstable();
                    expected.sort_unstable();
                    assert_eq!(actual, expected, "{name} {fusion:?} chunk={chunk:?}");
                    checked += 1;
                }
                for case in fixture["errors"].as_array().unwrap() {
                    let name = case["name"].as_str().unwrap();
                    if name.contains("prefix") || name == "null-required" {
                        continue;
                    }
                    let outcome = session.execute(
                        case["sql"].as_str().unwrap(),
                        &catalog,
                        ResultGeometryEncoding::Ewkb,
                    );
                    let error = match outcome {
                        Err(error) => error,
                        Ok(_) => panic!("{} exported a rejected row as NULL", case["name"]),
                    };
                    assert_eq!(
                        error
                            .stage_failure()
                            .and_then(|failure| failure.native_status())
                            .and_then(cugeo_geometry_cudf_status_name),
                        Some("CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH"),
                        "{error}"
                    );
                    checked += 1;
                }
                let mut result = session
                    .execute(
                        "SELECT geometry FROM t WHERE d_id <> 2",
                        &catalog,
                        ResultGeometryEncoding::Ewkb,
                    )
                    .unwrap();
                let host = result.export_host().unwrap();
                assert!(!host.columns()[0].field().value_type.nullable);
            }
        }
    }
    set_knob(CHUNK_ROWS, None);
    assert_ne!(checked, 0);
    println!("nonnullable registered WKB: {checked} public checks");
}

fn reader_types(fields: &[cugeo_geometry_plan::Field], expected: &serde_json::Value) {
    use cugeo_geometry_plan::DataType;
    let actual: Vec<_> = fields
        .iter()
        .map(|field| match &field.value_type.data {
            DataType::Int64 => "bigint",
            DataType::Int32 => "integer",
            DataType::Float64 => "double precision",
            DataType::Text { .. } => "text",
            DataType::Binary => "bytea",
            DataType::Geometry(geometry) => {
                assert!(
                    geometry.axes.contains(&cugeo_geometry_plan::Axes::XY),
                    "{}: {geometry:?}",
                    field.name
                );
                "geometry"
            }
            other => panic!("unexpected reader result type {other:?}"),
        })
        .collect();
    let expected: Vec<_> = expected
        .as_array()
        .unwrap()
        .iter()
        .map(|kind| kind.as_str().unwrap())
        .collect();
    assert_eq!(actual, expected, "reader output types");
}

fn reader_tsv(
    session: &mut QuerySession,
    catalog: &LocalFileCatalog,
    sql: &str,
    chunked: bool,
    types: Option<&serde_json::Value>,
) -> Result<(String, bool), LocalFileQueryError> {
    if !chunked {
        let mut result = session.execute(sql, catalog, ResultGeometryEncoding::Ewkb)?;
        if let Some(types) = types {
            reader_types(result.fields(), types);
        }
        let mut output = Vec::new();
        let host = result
            .export_host()
            .map_err(|error| LocalFileQueryError::Native(Box::new(error)))?;
        write_tsv(&host, &mut output)?;
        return Ok((String::from_utf8(output).unwrap(), false));
    }
    let mut chunks = session.execute_chunked(sql, catalog, ResultGeometryEncoding::Ewkb, 1)?;
    if let Some(types) = types {
        reader_types(chunks.fields(), types);
    }
    let streamed = chunks.streamed();
    let mut output = chunks
        .fields()
        .iter()
        .map(|field| field.name.as_str())
        .collect::<Vec<_>>()
        .join("\t")
        + "\n";
    while let Some(mut result) = chunks.read_chunk()? {
        let mut text = Vec::new();
        let host = result
            .export_host()
            .map_err(|error| LocalFileQueryError::Native(Box::new(error)))?;
        write_tsv(&host, &mut text)?;
        let text = String::from_utf8(text).unwrap();
        output.push_str(text.split_once('\n').unwrap().1);
    }
    Ok((output, streamed))
}

fn reader_demand_queries(matrix: bool) {
    let _knobs = KNOBS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let library = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let scratch = std::env::temp_dir().join(format!(
        "cugeo-reader-demand-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&scratch).unwrap();
    let owner = |mode: &str, path: &std::path::Path| {
        let output = Command::new("uv")
            .args(["run", "--frozen", "--no-sync", "--project"])
            .arg(&library)
            .args(["python", "-B"])
            .arg(library.join("tools/wkb_decode_input_model.py"))
            .args(if mode == "inputs" {
                vec!["--corpus", "source-rejections", "--output"]
            } else {
                vec!["--observations"]
            })
            .arg(path)
            .env("UV_OFFLINE", "1")
            .env("UV_NO_BUILD", "1")
            .env("UV_PYTHON_DOWNLOADS", "never")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{mode}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    };
    let generated: serde_json::Value = serde_json::from_slice(&owner("inputs", &scratch)).unwrap();
    let corpus: serde_json::Value =
        serde_json::from_slice(&fs::read(root().join("typed.json")).unwrap()).unwrap();
    let specs = corpus["readers"].as_array().unwrap();
    assert!(!specs.is_empty());
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let legs = if matrix {
        vec![
            (None, Fusion::Enabled),
            (Some("1"), Fusion::Enabled),
            (None, Fusion::Disabled),
            (Some("1"), Fusion::Disabled),
        ]
    } else {
        vec![(None, Fusion::Enabled)]
    };
    let mut observations = Vec::new();
    let mut checked_errors = 0;
    let mut streamed = 0;
    for (chunk, fusion) in legs {
        set_knob(CHUNK_ROWS, chunk);
        for (spec, input) in specs.iter().zip(generated.as_array().unwrap()) {
            let name = spec["name"].as_str().unwrap();
            let mut recorded = spec.as_object().unwrap().clone();
            recorded.remove("cases");
            recorded.remove("errors");
            assert_eq!(
                serde_json::Value::Object(recorded),
                *input,
                "{name}: independent input metadata"
            );
            let mut source: FileSource = serde_json::from_value(input["source"].clone()).unwrap();
            source.path = scratch.join(&source.path);
            let mut catalog = LocalFileCatalog::new();
            catalog.insert_file_source("public", "raw", source).unwrap();
            let mut session = QuerySession::new(bootstrap.clone(), 0, SessionMemory::default())
                .unwrap()
                .with_select_options(SelectOptions {
                    fusion,
                    ..SelectOptions::default()
                });
            let prefix = format!(
                "WITH t AS (SELECT {} FROM raw) ",
                spec["select"].as_str().unwrap()
            );
            let cases = spec["cases"].as_array().unwrap();
            let errors = spec["errors"].as_array().unwrap();
            assert!(!cases.is_empty() && !errors.is_empty());
            for chunked in [false, true] {
                for case in cases {
                    let label = format!(
                        "{name} {} {fusion:?} scan={chunk:?} chunked={chunked}",
                        case["name"]
                    );
                    let sql = prefix.clone() + case["sql"].as_str().unwrap();
                    let (actual, was_streamed) =
                        reader_tsv(&mut session, &catalog, &sql, chunked, Some(&case["types"]))
                            .unwrap_or_else(|error| panic!("{label}: {error}"));
                    streamed += usize::from(was_streamed);
                    observations.push(serde_json::json!({"source": name, "case": case["name"], "label": label, "actual": actual}));
                }
                for case in errors {
                    let label = format!(
                        "{name} {} {fusion:?} scan={chunk:?} chunked={chunked}",
                        case["name"]
                    );
                    let sql = prefix.clone() + case["sql"].as_str().unwrap();
                    let error = match reader_tsv(&mut session, &catalog, &sql, chunked, None) {
                        Err(error) => error,
                        Ok(_) => panic!("{label}: demanded rejected geometry succeeded"),
                    };
                    assert_eq!(
                        error
                            .stage_failure()
                            .and_then(|failure| failure.native_status())
                            .and_then(cugeo_geometry_cudf_status_name),
                        case["code"].as_str(),
                        "{label}: {error}"
                    );
                    checked_errors += 1;
                }
            }
        }
    }
    assert_eq!(specs.len(), generated.as_array().unwrap().len());
    set_knob(CHUNK_ROWS, None);
    let path = scratch.join("observations.json");
    fs::write(&path, serde_json::to_vec(&observations).unwrap()).unwrap();
    print!("{}", String::from_utf8_lossy(&owner("compare", &path)));
    assert_ne!(checked_errors, 0);
    println!("reader demand: {checked_errors} demanded errors; {streamed} actual streamed results; inputs {}", scratch.display());
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY and locked fixture tools; run tools/live_tests.py"]
fn reader_geometry_errors_follow_public_result_demand() {
    reader_demand_queries(false);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY and locked fixture tools; tier:nightly; run tools/live_tests.py"]
fn reader_geometry_demand_across_scan_and_fusion_modes() {
    reader_demand_queries(true);
}
