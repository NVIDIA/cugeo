// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! ST_SRID, ST_AsBinary and ST_AsEWKB, run through the public local-file
//! path on the GPU against the reference's rows, byte for byte.
//!
//! A case whose ORDER BY is total compares its rows in order; the others
//! compare as multisets, NULLs included. Every chunked run of a case whose
//! input streams (the declared-Point `points`) must read it in more than
//! one chunk.

use cugeo_geometry_execution::{
    data::{
        arrow::{copy_schema, ArrowArray, ArrowDeviceArray, ArrowSchema, ARROW_FLAG_NULLABLE},
        c_abi::cugeo_geometry_cudf_status_name,
    },
    failure::RefusalClass,
    file_query::{RejectionLayer, ResultGeometryEncoding},
    grouped_request::GroupedHostResult,
    native_grouped_request::ArrowProducerRecords,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap, QuerySession, SessionMemory,
    },
    source::{FileRelation, LocalFileCatalog},
};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_WKB_OUTPUT_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "wkb-output-run ";
const TEST: &str = "wkb_output_live::wkb_output_matches_postgis";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wkb-output")
}

/// A capability cuGeo refuses where the reference answers: the native status
/// `code`, and a `reason` its message names.
struct Refusal {
    code: String,
    reason: String,
}

struct Case {
    name: String,
    streams: bool,
    ordered: bool,
    refusal: Option<Refusal>,
}

fn manifest() -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap()
}

/// The manifest's cases over the file tables (`registered` false) or over
/// the registered GeoArrow column (true).
fn cases_over(registered: bool) -> Vec<Case> {
    let cases: Vec<Case> = manifest()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["registered"].as_bool().unwrap() == registered)
        .map(|case| Case {
            name: case["name"].as_str().unwrap().to_owned(),
            streams: case["streams"].as_bool().unwrap(),
            ordered: case["ordered"].as_bool().unwrap(),
            refusal: (!case["refusal"].is_null()).then(|| Refusal {
                code: case["refusal"]["code"].as_str().unwrap().to_owned(),
                reason: case["refusal"]["reason"].as_str().unwrap().to_owned(),
            }),
        })
        .collect();
    assert!(
        cases.iter().any(|case| case.refusal.is_none()),
        "the manifest lists no answered case (registered: {registered})"
    );
    cases
}

fn cases() -> Vec<Case> {
    cases_over(false)
}

fn rows(tsv: &str, ordered: bool) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    if !ordered {
        rows.sort_unstable();
    }
    rows
}

fn execute(
    sql: String,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<GroupedHostResult, LocalFileQueryError> {
    let mut file_catalog = LocalFileCatalog::new();
    for (relation, file) in [
        ("shapes", "shapes.parquet"),
        ("points", "points.parquet"),
        ("solids", "solids.parquet"),
        ("areas", "areas.parquet"),
        ("places", "places.fgb"),
    ] {
        file_catalog
            .insert_file(relation, root().join(file))
            .unwrap();
    }
    let request = LocalFileQueryRequest {
        sql,
        sql_path: root().join("manifest.json"),
        file_catalog,
    };
    let select = SelectOptions {
        fusion,
        ..SelectOptions::default()
    };
    execute_local_file_query_with_options(
        &request,
        bootstrap,
        &[],
        select,
        &UniqueKeys::new(),
        0,
        None,
    )
}

/// Panics, naming `label`, unless `error` is `refusal`: a native
/// missing-capability refusal with its status, naming its reason.
fn check_refusal(label: &str, refusal: &Refusal, error: &LocalFileQueryError) {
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
        ),
        (
            RejectionLayer::Native,
            Some(refusal.code.as_str()),
            Some(RefusalClass::MissingCapability),
        ),
        "{label}: {error}"
    );
    let text = error.to_string();
    assert!(text.contains(&refusal.reason), "{label}: {text}");
}

/// Every (case, chunk rows, fusion) run in order; `None` reads every table whole.
fn runs(cases: &[Case]) -> Vec<(String, &Case, Option<&'static str>, Fusion)> {
    let mut runs = Vec::new();
    for chunk_rows in [None, Some("7")] {
        for case in cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} chunk rows {chunk_rows:?}", case.name);
                runs.push((label, case, chunk_rows, fusion));
            }
        }
    }
    runs
}

fn child() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    eprintln!(
        "native identity: {}",
        serde_json::to_string(
            &cugeo_geometry_execution::query_cli::native_build_identity(&bootstrap).unwrap()
        )
        .unwrap()
    );
    let cases = cases();
    for (label, case, chunk_rows, fusion) in runs(&cases) {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        eprintln!("{RUN_MARK}{label}");
        let sql = fs::read_to_string(root().join(format!("{}.sql", case.name))).unwrap();
        let outcome = execute(sql, &bootstrap, fusion);
        if let Some(refusal) = &case.refusal {
            check_refusal(&label, refusal, &outcome.expect_err(&label));
            continue;
        }
        let result = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        let tsv = String::from_utf8(tsv).unwrap();
        let expected = fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
        let body = tsv.split_once('\n').map_or("", |(_, body)| body);
        assert_eq!(
            rows(body, case.ordered),
            rows(&expected, case.ordered),
            "{label}:\n{tsv}"
        );
    }
    std::env::remove_var(CHUNK_ROWS);
}

// The native profile reaches only stderr, so a child process runs the cases.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn wkb_output_matches_postgis() {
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
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child failed: {}\n{stderr}",
        output.status
    );
    let mut seen: Vec<(String, Vec<u64>)> = Vec::new();
    for line in stderr.lines() {
        if line.starts_with("native identity:") {
            eprintln!("{line}");
        }
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            seen.push((label.to_owned(), Vec::new()));
        } else if line.contains("\"operator\":\"stage_program\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            let chunks = value["input_chunks"].as_u64().unwrap();
            seen.last_mut()
                .expect("a profile line before any run")
                .1
                .push(chunks);
        }
    }
    let cases = cases();
    let expected = runs(&cases);
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    for ((label, chunks), (want, case, chunk_rows, _)) in seen.iter().zip(&expected) {
        assert_eq!(label, want);
        eprintln!("{label}: input_chunks={chunks:?}");
        if case.refusal.is_some() {
            continue;
        }
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if chunk_rows.is_some() && case.streams {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        }
    }
}

/// The registered GeoArrow Points (`geoarrow.point`, separated x/y as a
/// FixedSizeList<2>) and their Int32 ids, owned by the root's private data.
struct RegisteredPoints {
    ids: Vec<i32>,
    xy: Vec<f64>,
    validity: Vec<u8>,
    buffers: [[*const std::ffi::c_void; 2]; 4],
    children: [ArrowArray; 3],
    pointers: [*mut ArrowArray; 3],
}

unsafe extern "C" fn release_child(array: *mut ArrowArray) {
    // SAFETY: the root owns child storage; a child release only marks its record.
    unsafe { (*array).release = None };
}

unsafe extern "C" fn release_points(array: *mut ArrowArray) {
    // SAFETY: private_data is the unique Box moved into this live root.
    unsafe {
        drop(Box::from_raw(
            (*array).private_data.cast::<RegisteredPoints>(),
        ));
        (*array).release = None;
    }
}

unsafe extern "C" fn release_schema(schema: *mut ArrowSchema) {
    // SAFETY: the temporary schema borrows storage until copy_schema completes.
    unsafe { (*schema).release = None };
}

/// The manifest's `registered` rows as a struct of `id` (Int32) and `g`
/// (a nullable `geoarrow.point` with the manifest's extension metadata).
fn registered_points(registered: &serde_json::Value) -> (ArrowSchema, ArrowDeviceArray) {
    type Row = (i32, Option<[String; 2]>);
    let rows: Vec<Row> = serde_json::from_value(registered["rows"].clone()).unwrap();
    assert!(!rows.is_empty(), "the manifest lists no registered rows");
    let mut owned = Box::new(RegisteredPoints {
        ids: Vec::new(),
        xy: Vec::new(),
        validity: vec![0; rows.len().div_ceil(8)],
        buffers: [[std::ptr::null(); 2]; 4],
        children: std::array::from_fn(|_| ArrowArray::default()),
        pointers: [std::ptr::null_mut(); 3],
    });
    let mut nulls = 0;
    for (row, (id, point)) in rows.into_iter().enumerate() {
        owned.ids.push(id);
        match point {
            Some(bits) => {
                owned.xy.extend(
                    bits.map(|bits| f64::from_bits(u64::from_str_radix(&bits, 16).unwrap())),
                );
                owned.validity[row / 8] |= 1 << (row % 8);
            }
            None => {
                owned.xy.extend([0.0; 2]);
                nulls += 1;
            }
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
            release: Some(release_child),
            ..ArrowArray::default()
        };
        owned.pointers[i] = &mut owned.children[i];
    }
    owned.children[1].n_children = 1;
    owned.children[1].children = &mut owned.pointers[2];
    let mut metadata = 2_i32.to_ne_bytes().to_vec();
    for (key, value) in registered["metadata"].as_object().unwrap() {
        for text in [key.as_str(), value.as_str().unwrap()] {
            metadata.extend((text.len() as i32).to_ne_bytes());
            metadata.extend(text.as_bytes());
        }
    }
    let mut fields: [ArrowSchema; 3] = std::array::from_fn(|_| ArrowSchema::default());
    for (field, (format, name)) in
        fields
            .iter_mut()
            .zip([(c"i", c"id"), (c"+w:2", c"g"), (c"g", c"xy")])
    {
        field.format = format.as_ptr();
        field.name = name.as_ptr();
        field.release = Some(release_schema);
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
        release: Some(release_schema),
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
        release: Some(release_points),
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

/// ST_SRID, ST_AsBinary and ST_AsEWKB of a registered GeoArrow column whose
/// SRID is 4326: the SRID the column declares reaches ST_SRID and the EWKB
/// header, in both byte orders.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn registered_srid_rows_match_postgis() {
    let manifest = manifest();
    let cases = cases_over(true);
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
            let (schema, batch) = registered_points(&manifest["registered"]);
            // SAFETY: the roots own live storage and are moved only into these records.
            let records = unsafe { ArrowProducerRecords::new(schema, vec![batch]) };
            let table = session.register_arrow(records, &[], false).unwrap();
            let mut catalog = LocalFileCatalog::new();
            catalog
                .insert_registered(FileRelation::new("registered").unwrap(), table)
                .unwrap();
            for case in &cases {
                let label = format!("{} {fusion:?} chunk rows {chunk:?}", case.name);
                let sql = fs::read_to_string(root().join(format!("{}.sql", case.name))).unwrap();
                let mut result = session
                    .execute(&sql, &catalog, ResultGeometryEncoding::Ewkb)
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let mut tsv = Vec::new();
                write_tsv(&result.export_host().unwrap(), &mut tsv).unwrap();
                let tsv = String::from_utf8(tsv).unwrap();
                let expected =
                    fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
                let body = tsv.split_once('\n').map_or("", |(_, body)| body);
                assert_eq!(
                    rows(body, case.ordered),
                    rows(&expected, case.ordered),
                    "{label}:\n{tsv}"
                );
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}
