// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! WKB and EWKB rows decoded by one-argument `ST_GeomFromWKB`, each keeping
//! its record's SRID, through the public local-file path on the GPU against
//! PostgreSQL's rows and errors.
//!
//! Owns: running the checked-in `wkb-row-srid` queries over Parquet tables
//! of ISO WKB, EWKB with SRID 4326, nonpositive SRIDs (decoded as 0), SRIDs
//! above 999999 (clamped as PostGIS clamps them) and mixed SRIDs, on the
//! default route and forced generic, each table read whole and in 1-row
//! chunks: the decoded geometry published (EWKB as the query CLI's text,
//! PostgreSQL's ST_AsEWKB, and ISO WKB, PostgreSQL's ST_AsBinary), per-row
//! functions, ST_Centroid, ST_SetSRID and ST_Transform of the decoded rows,
//! ST_Intersects against a literal and over a join, with their SRIDs equal
//! and different. Does not own: the fixture and its expected rows and
//! errors (`crates/execution/tests/fixtures/wkb-row-srid`).
//!
//! A case whose ORDER BY is total compares its rows in order; the others
//! compare as multisets. A case PostgreSQL rejects must fail with its
//! recorded error. A case with a refusal (a geometry column whose rows
//! carry different SRIDs) must be refused as a missing capability, read
//! whole by the decode and in chunks by the stage that sees chunks of one
//! column carry different SRIDs; Transform, on an image built without it.
//! Centroid Point coordinates compare within the manifest's relative
//! tolerance, with an absolute floor at unit scale. SRIDs, types, NULL,
//! EMPTY and copied geometry compare exactly.
//! Transform uses the loaded image's verified build report to select rows
//! or the missing-executor refusal. Its XY compares within 1e-6 metres of
//! horizontal error (backends/cudf/contracts/expressions.md).

use crate::postgres_errors::ErrorCase;
use cugeo_geometry_execution::{
    data::{
        c_abi::{cugeo_geometry_cudf_status_name, CUGEO_GEOMETRY_CUDF_BUILD_ARCHITECTURE},
        HostColumnValues,
    },
    failure::RefusalClass,
    file_query::{RejectionLayer, ResultGeometryEncoding},
    grouped_request::GroupedHostResult,
    native_grouped_request::NativeBuildComponent,
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{
        execute_local_file_query_configured, native_build_identity, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use sha2::{Digest, Sha256};
use std::{fmt::Write as _, fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_WKB_ROW_SRID_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const TEST: &str = "wkb_row_srid_live::wkb_row_srids_match_postgresql";
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wkb-row-srid")
}

/// A capability cuGeo refuses where PostgreSQL answers: the native status
/// (none where the planner refuses) and reason of a whole read, and of a
/// read in chunks.
struct Refusal {
    code: Option<String>,
    reason: String,
    chunked_code: Option<String>,
    chunked_reason: String,
}

const TRANSFORM: &str = "transform-wgs";

/// How a computed geometry column's coordinates compare: within a relative
/// tolerance, or within metres of horizontal error.
#[derive(Clone, Copy)]
enum Tolerance {
    Relative(f64),
    Metres(f64),
}

struct Case {
    name: String,
    geometry: bool,
    coordinate_tolerance: Option<Tolerance>,
    ordered: bool,
    error: Option<ErrorCase>,
    refusal: Option<Refusal>,
}

fn cases(with_transform: bool) -> Vec<Case> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let text = |value: &serde_json::Value| value.as_str().unwrap().to_owned();
    let mut cases: Vec<Case> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            name: text(&case["name"]),
            geometry: case["geometry"].as_bool().unwrap(),
            coordinate_tolerance: case["coordinate_tolerance"]
                .as_f64()
                .map(Tolerance::Relative),
            ordered: case["ordered"].as_bool().unwrap(),
            error: (!case["error"].is_null()).then(|| ErrorCase::parse(&case["error"])),
            refusal: (!case["refusal"].is_null()).then(|| Refusal {
                code: case["refusal"]["code"].as_str().map(str::to_owned),
                reason: text(&case["refusal"]["reason"]),
                chunked_code: case["refusal"]["chunked_code"].as_str().map(str::to_owned),
                chunked_reason: text(&case["refusal"]["chunked_reason"]),
            }),
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    assert!(cases.iter().any(|case| case.error.is_some()));
    assert!(cases.iter().any(|case| case.refusal.is_some()));
    if with_transform {
        let transform = cases
            .iter_mut()
            .find(|case| case.name == TRANSFORM)
            .unwrap();
        transform.refusal = None;
        transform.coordinate_tolerance = Some(Tolerance::Metres(1e-6));
    }
    cases
}

fn transform_case(with_transform: bool) -> Case {
    cases(with_transform)
        .into_iter()
        .find(|case| case.name == TRANSFORM)
        .unwrap()
}

/// Whether the loaded native image executes ST_Transform, from its verified
/// build report.
pub(crate) fn with_transform(bootstrap: &NativeQueryBootstrap) -> bool {
    let identity = native_build_identity(bootstrap).unwrap();
    let directory = bootstrap.library.parent().unwrap();
    let report = directory.join("cugeo-geometry-cudf-build-identity.json");
    let report = if report.is_file() {
        report
    } else {
        directory.join("../share/cugeo-geometry-cudf/cugeo-geometry-cudf-build-identity.json")
    };
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(&report).unwrap_or_else(|error| {
            panic!(
                "{}: cannot establish Transform profile: {error}",
                report.display()
            )
        }))
        .unwrap();
    let component = identity
        .component(CUGEO_GEOMETRY_CUDF_BUILD_ARCHITECTURE)
        .unwrap();
    let enabled = transform_profile(&report, component);
    eprintln!(
        "native identity: {}; Transform enabled: {enabled}",
        serde_json::to_string(&identity).unwrap()
    );
    enabled
}

fn transform_profile(report: &serde_json::Value, component: &NativeBuildComponent) -> bool {
    let architecture = report["components"]
        .as_array()
        .unwrap()
        .iter()
        .find(|record| record["kind"] == CUGEO_GEOMETRY_CUDF_BUILD_ARCHITECTURE)
        .unwrap();
    assert_eq!(architecture["name"], component.name);
    assert_eq!(architecture["version"], component.version);
    let properties = architecture["properties"].as_array().unwrap();
    let hex = |text: &str| {
        text.bytes().fold(String::new(), |mut hex, b| {
            write!(hex, "{b:02x}").unwrap();
            hex
        })
    };
    // backends/cudf/BUILD_IDENTITY.md defines this stream; its digest
    // binds the option below to the image execution will load.
    let mut stream = format!(
        "spatial-cudf/build-component\nkind={}\nname={}\nversion={}\nproperty-count={}\n",
        component.kind,
        component.name,
        hex(&component.version),
        properties.len()
    );
    for property in properties {
        writeln!(
            stream,
            "{}={}",
            property["key"].as_str().unwrap(),
            hex(property["value"].as_str().unwrap())
        )
        .unwrap();
    }
    assert_eq!(
        Sha256::digest(stream.as_bytes()).as_slice(),
        component.identity.bytes,
        "build report does not describe the loaded image's architecture"
    );
    let options: Vec<_> = properties
        .iter()
        .filter(|p| p["key"] == "option.with_cugeo_proj")
        .collect();
    assert_eq!(
        options.len(),
        1,
        "missing or duplicate Transform build option"
    );
    match options[0]["value"].as_str() {
        Some("ON") => true,
        Some("OFF") => false,
        other => panic!("unknown Transform build option: {other:?}"),
    }
}

fn catalog() -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    let mut tables = 0;
    for entry in fs::read_dir(root()).unwrap() {
        let path = entry.unwrap().path();
        if path
            .extension()
            .is_some_and(|extension| extension == "parquet")
        {
            let table = path.file_stem().unwrap().to_str().unwrap().to_owned();
            catalog.insert_file(table, path).unwrap();
            tables += 1;
        }
    }
    assert!(tables != 0, "the fixture holds no Parquet table");
    catalog
}

fn rows(tsv: &str, ordered: bool) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    if !ordered {
        rows.sort_unstable();
    }
    rows
}

fn same_computed_geometry(actual: &str, expected: &str, tolerance: Tolerance) -> bool {
    let geometry = |hex: &str| -> Option<(Vec<u8>, Vec<[f64; 2]>)> {
        let bytes = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok())
            .collect::<Option<Vec<_>>>()?;
        let little = match bytes.first()? {
            0 => false,
            1 => true,
            _ => return None,
        };
        let word = bytes.get(1..5)?.try_into().ok()?;
        let kind = if little {
            u32::from_le_bytes(word)
        } else {
            u32::from_be_bytes(word)
        };
        let offset = 5 + if kind & 0x20000000 != 0 { 4 } else { 0 };
        let mut metadata = bytes.get(..offset)?.to_vec();
        let mut at = offset;
        let mut coordinates = Vec::new();
        let mut count = |at: &mut usize| -> Option<u32> {
            let bits = bytes.get(*at..*at + 4)?.try_into().ok()?;
            metadata.extend_from_slice(&bytes[*at..*at + 4]);
            *at += 4;
            Some(if little {
                u32::from_le_bytes(bits)
            } else {
                u32::from_be_bytes(bits)
            })
        };
        match kind & !0x20000000 {
            1 => {
                coordinates.push(at);
                at += 16;
            }
            3 => {
                let rings = count(&mut at)?;
                for _ in 0..rings {
                    let size = count(&mut at)?;
                    let end = at.checked_add(usize::try_from(size).ok()?.checked_mul(16)?)?;
                    if end > bytes.len() {
                        return None;
                    }
                    coordinates.extend((0..size).map(|i| at + i as usize * 16));
                    at = end;
                }
            }
            _ => return None,
        }
        if at != bytes.len() {
            return None;
        }
        let mut points = Vec::new();
        for start in coordinates {
            let mut point = [0.0; 2];
            for (axis, coordinate) in point.iter_mut().enumerate() {
                let at = start + axis * 8;
                let bits = bytes[at..at + 8].try_into().ok()?;
                *coordinate = if little {
                    f64::from_le_bytes(bits)
                } else {
                    f64::from_be_bytes(bits)
                };
            }
            points.push(point);
        }
        Some((metadata, points))
    };
    match (geometry(actual), geometry(expected)) {
        (Some((header, coordinates)), Some((wanted, reference))) if header == wanted => {
            coordinates.len() == reference.len()
                && coordinates.iter().zip(reference).all(|(a, e)| {
                    if let Tolerance::Metres(limit) = tolerance {
                        if a.iter().chain(&e).all(|v| v.is_finite()) {
                            return (a[0] - e[0]).hypot(a[1] - e[1]) <= limit;
                        }
                    }
                    a.iter().zip(e).all(|(&a, e)| {
                        a == e
                            || (a.is_nan() && e.is_nan())
                            || match tolerance {
                                Tolerance::Relative(relative) => {
                                    a.is_finite()
                                        && e.is_finite()
                                        && (a - e).abs() <= relative * e.abs().max(1.0)
                                }
                                Tolerance::Metres(_) => false,
                            }
                    })
                })
        }
        _ => false,
    }
}

fn compare(label: &str, case: &Case, actual: &str, expected: &str) {
    let actual = rows(actual, case.ordered);
    let expected = rows(expected, case.ordered);
    assert_eq!(actual.len(), expected.len(), "{label}: row count");
    for (row, wanted) in actual.iter().zip(expected) {
        let cells: Vec<_> = row.split('\t').collect();
        let reference: Vec<_> = wanted.split('\t').collect();
        assert_eq!(cells.len(), reference.len(), "{label}: column count");
        for (column, (cell, value)) in cells.iter().zip(reference).enumerate() {
            let matches = match (column, case.coordinate_tolerance) {
                (1, Some(tolerance)) if *cell != "\\N" && value != "\\N" => {
                    same_computed_geometry(cell, value, tolerance)
                }
                _ => *cell == value,
            };
            assert!(matches, "{label}: {row} != {wanted}");
        }
    }
}

#[test]
#[ignore = "live: checks captured geometry and build-profile comparisons; run tools/live_tests.py"]
fn transform_profile_and_computed_geometry_controls_reject_violations() {
    let vectors: serde_json::Value = serde_json::from_slice(
        &fs::read(root().join("../../../../../backends/cudf/tests/identity-fixtures.json"))
            .unwrap(),
    )
    .unwrap();
    for vector in vectors["fixtures"].as_array().unwrap() {
        let architecture = vector["components"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["kind"] == CUGEO_GEOMETRY_CUDF_BUILD_ARCHITECTURE)
            .unwrap();
        let component = NativeBuildComponent {
            kind: CUGEO_GEOMETRY_CUDF_BUILD_ARCHITECTURE,
            name: architecture["name"].as_str().unwrap().into(),
            version: architecture["version"].as_str().unwrap().into(),
            identity: cugeo_geometry_execution::data::c_abi::digest256_from_lower_hex(
                architecture["digest_sha256"].as_str().unwrap(),
            )
            .unwrap(),
        };
        let enabled = vector["name"] == "native";
        assert_eq!(transform_profile(vector, &component), enabled);
        let mut wrong = vector.clone();
        let architecture = wrong["components"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|c| c["kind"] == CUGEO_GEOMETRY_CUDF_BUILD_ARCHITECTURE)
            .unwrap();
        let option = architecture["properties"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|p| p["key"] == "option.with_cugeo_proj")
            .unwrap();
        option["value"] = serde_json::json!(if enabled { "OFF" } else { "ON" });
        assert!(std::panic::catch_unwind(|| transform_profile(&wrong, &component)).is_err());
    }
    let unhex = |hex: &str| -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    };
    let hex = |bytes: &[u8]| {
        let mut hex = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            write!(hex, "{byte:02X}").unwrap();
        }
        hex
    };
    // The last vertex's coordinate `axis`, moved by `delta`.
    let shifted = |geometry: &str, axis: usize, delta: f64| {
        let mut bytes = unhex(geometry);
        let at = bytes.len() - 16 + axis * 8;
        let value = f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        bytes[at..at + 8].copy_from_slice(&(value + delta).to_le_bytes());
        hex(&bytes)
    };

    let capture = fs::read_to_string(root().join("centroid-wgs.tsv")).unwrap();
    let expected = capture.lines().next().unwrap().split('\t').nth(1).unwrap();
    let relative = Tolerance::Relative(1e-12);
    assert!(same_computed_geometry(
        &shifted(expected, 0, 1e-13),
        expected,
        relative
    ));
    assert!(!same_computed_geometry(
        &shifted(expected, 0, 1e-6),
        expected,
        relative
    ));
    let mut bytes = unhex(expected);
    bytes[5] ^= 1;
    assert!(!same_computed_geometry(&hex(&bytes), expected, relative));
    assert!(!same_computed_geometry("\\N", expected, relative));
    assert!(!same_computed_geometry("", "", relative));

    for enabled in [false, true] {
        let case = transform_case(enabled);
        for encoding in [ResultGeometryEncoding::Ewkb, ResultGeometryEncoding::IsoWkb] {
            for chunk_rows in [None, Some("1")] {
                assert!(std::panic::catch_unwind(|| {
                    let wrong = if enabled {
                        Err(LocalFileQueryError::Query("missing executor".into()))
                    } else {
                        Ok(GroupedHostResult::new(0, Vec::new()))
                    };
                    check_outcome(
                        "wrong Transform profile outcome",
                        &case,
                        encoding,
                        chunk_rows,
                        wrong,
                    );
                })
                .is_err());
            }
        }
    }

    // Rows 1 (Point), 3 (Polygon), 5 (Point with NaN coordinates) and 6
    // (EMPTY Polygon) of the stored capture.
    let case = transform_case(true);
    for suffix in [".tsv", "-iso.tsv"] {
        let capture = fs::read_to_string(root().join(format!("{}{suffix}", case.name))).unwrap();
        let cell = |id: usize| {
            capture
                .lines()
                .nth(id - 1)
                .unwrap()
                .split('\t')
                .nth(1)
                .unwrap()
        };
        let with = |id: usize, geometry: &str| {
            capture
                .lines()
                .enumerate()
                .map(|(row, line)| match row + 1 == id {
                    true => format!("{id}\t{geometry}\n"),
                    false => format!("{line}\n"),
                })
                .collect::<String>()
        };
        let rejected = |wrong: &str| {
            std::panic::catch_unwind(|| compare("wrong Transform row", &case, wrong, &capture))
                .is_err()
        };
        compare("Transform capture", &case, &capture, &capture);
        for id in [1, 3] {
            for axis in [0, 1] {
                let label = format!("Transform row {id} axis {axis}");
                let near = with(id, &shifted(cell(id), axis, 0.5e-6));
                compare(&label, &case, &near, &capture);
                assert!(
                    rejected(&with(id, &shifted(cell(id), axis, 2e-6))),
                    "{label}"
                );
            }
        }
        for (id, other) in [(1, 5), (5, 1), (3, 6), (6, 3), (6, 5)] {
            assert!(rejected(&with(id, cell(other))), "row {id} as row {other}");
        }
        assert!(rejected(&capture.replacen("1\t", "99\t", 1)));
        assert!(rejected(&capture.replacen("7\t\\N", "7\t00", 1)));
    }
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

fn execute(
    case: &Case,
    encoding: ResultGeometryEncoding,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<GroupedHostResult, LocalFileQueryError> {
    let sql_path = root().join(format!("{}.sql", case.name));
    let request = LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog: catalog(),
    };
    execute_local_file_query_configured(&request, bootstrap, &[], |config| {
        config.select = SelectOptions {
            fusion,
            ..SelectOptions::default()
        };
        config.result_geometry_encoding = encoding;
    })
}

fn text(result: &GroupedHostResult, encoding: ResultGeometryEncoding) -> String {
    match encoding {
        ResultGeometryEncoding::IsoWkb => binary_tsv(result),
        _ => {
            let mut tsv = Vec::new();
            write_tsv(result, &mut tsv).unwrap();
            let tsv = String::from_utf8(tsv).unwrap();
            tsv.split_once('\n').map_or("", |(_, body)| body).to_owned()
        }
    }
}

/// Panics, naming `label`, unless `error` is a missing-capability refusal
/// whose message names `reason`: the native image's with status `code`,
/// else the planner's.
pub(crate) fn check_refusal(
    label: &str,
    error: &LocalFileQueryError,
    code: Option<&str>,
    reason: &str,
) {
    let failure = error
        .stage_failure()
        .unwrap_or_else(|| panic!("{label}: no query stage raised the failure: {error}"));
    assert_eq!(
        (
            failure.layer(),
            failure
                .native_status()
                .and_then(cugeo_geometry_cudf_status_name),
            failure.refusal_class(),
            failure.sqlstate(),
        ),
        (
            if code.is_some() {
                RejectionLayer::Native
            } else {
                RejectionLayer::Planner
            },
            code,
            Some(RefusalClass::MissingCapability),
            Some("0A000"),
        ),
        "{label}: {error}"
    );
    let text = error.to_string();
    assert!(text.contains(reason), "{label}: {text}");
}

fn check_outcome(
    label: &str,
    case: &Case,
    encoding: ResultGeometryEncoding,
    chunk_rows: Option<&str>,
    outcome: Result<GroupedHostResult, LocalFileQueryError>,
) {
    match (&case.error, &case.refusal, outcome) {
        (Some(expected), None, Err(error)) => {
            expected.check(label, &error);
        }
        (None, Some(refusal), Err(error)) => match chunk_rows {
            None => check_refusal(label, &error, refusal.code.as_deref(), &refusal.reason),
            Some(_) => check_refusal(
                label,
                &error,
                refusal.chunked_code.as_deref(),
                &refusal.chunked_reason,
            ),
        },
        (None, None, Ok(result)) => {
            if matches!(case.coordinate_tolerance, Some(Tolerance::Metres(_))) {
                assert_eq!(
                    result
                        .columns()
                        .iter()
                        .map(|column| column.field().name.as_str())
                        .collect::<Vec<_>>(),
                    ["id", "g"],
                    "{label}: column labels"
                );
            }
            let tsv = text(&result, encoding);
            let file = match encoding {
                ResultGeometryEncoding::IsoWkb => format!("{}-iso.tsv", case.name),
                _ => format!("{}.tsv", case.name),
            };
            let expected = fs::read_to_string(root().join(file)).unwrap();
            compare(label, case, &tsv, &expected);
        }
        (_, _, Ok(_)) => panic!("{label}: answered where it must fail"),
        (_, _, Err(error)) => panic!("{label}: {error}"),
    }
}

fn child() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = cases(with_transform(&bootstrap));
    let mut checked = 0;
    for chunk_rows in [None, Some("1")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in &cases {
            for encoding in [ResultGeometryEncoding::Ewkb, ResultGeometryEncoding::IsoWkb] {
                if encoding == ResultGeometryEncoding::IsoWkb && !case.geometry {
                    continue;
                }
                for fusion in [Fusion::Enabled, Fusion::Disabled] {
                    let label = format!(
                        "{} {encoding:?} {fusion:?} chunk rows {chunk_rows:?}",
                        case.name
                    );
                    let outcome = execute(case, encoding, &bootstrap, fusion);
                    check_outcome(&label, case, encoding, chunk_rows, outcome);
                    checked += 1;
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    eprintln!("wkb-row-srid runs checked: {checked}");
}

/// The scan chunk size is read from the process environment, so the test
/// reruns its own binary as a child that sets it per run.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn wkb_row_srids_match_postgresql() {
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
        .env_remove(CHUNK_ROWS)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child failed: {}\n{stderr}",
        output.status
    );
    assert!(
        stderr.contains("wkb-row-srid runs checked: "),
        "the child checked no run:\n{stderr}"
    );
    eprint!("{stderr}");
}
