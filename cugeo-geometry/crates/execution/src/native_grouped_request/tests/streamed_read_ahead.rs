// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A streamed scan reads its next chunk on a worker while native execution
//! holds the current one, when its input share holds two chunks. Rows across
//! chunk boundaries match the complete-input result, a refusal raised
//! mid-stream frees the chunk read ahead, a budget that holds one chunk
//! scans serially, a scan whose read ahead ran out of memory reads the rest
//! serially, and a scan of native geometry answers as it does serially. The chunking and fault knobs are process environment
//! variables; tools/live_tests.py runs each test alone in its process.

use super::super::streaming::{
    READ_AHEAD_DISCARDED, READ_AHEAD_EXHAUSTED, READ_AHEAD_SCANS, READ_AHEAD_STARTED,
};
use super::*;
use crate::{
    file_query::{FileQueryAdapter, FileQueryConfig, FileQueryError},
    query_cli::write_tsv,
    source::LocalFileCatalog,
};
use std::path::PathBuf;

const GIB: u64 = 1 << 30;
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const FAULT: &str = "CUGEO_GEOMETRY_CUDF_TEST_STREAM_FAULT";

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        std::env::remove_var(CHUNK_ROWS);
        std::env::remove_var(FAULT);
    }
}

/// One Q10 execution over the checked-in local files ([`execute`]).
fn q10(
    device_memory_limit_bytes: u64,
    chunk_rows: Option<u64>,
    fault: Option<&str>,
) -> (Result<Vec<u8>, FileQueryError>, u64, u64) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spatialbench-q10-local-files");
    execute(
        &std::fs::read_to_string(root.join("q10.sql")).unwrap(),
        &[
            ("trip", root.join("trip.parquet")),
            ("zone", root.join("zone.parquet")),
        ],
        device_memory_limit_bytes,
        chunk_rows,
        fault,
    )
}

/// One execution of `sql` over `tables` on a fresh runtime with a 4 GiB
/// input envelope, and the chunks it started and discarded reading ahead.
/// Every context allocation is released once the runtime drops.
fn execute(
    sql: &str,
    tables: &[(&str, PathBuf)],
    device_memory_limit_bytes: u64,
    chunk_rows: Option<u64>,
    fault: Option<&str>,
) -> (Result<Vec<u8>, FileQueryError>, u64, u64) {
    let _reset = Reset;
    match chunk_rows {
        Some(rows) => std::env::set_var(CHUNK_ROWS, rows.to_string()),
        None => std::env::remove_var(CHUNK_ROWS),
    }
    match fault {
        Some(fault) => std::env::set_var(FAULT, fault),
        None => std::env::remove_var(FAULT),
    }
    let pool = caller_device_pool::CallerDevicePool::new(2 * GIB);
    let mut resources = NativeGroupedResources::phase4_development();
    resources.input_device_bytes = 4 * GIB;
    resources.composite_device_bytes = 8 * GIB;
    resources.device_memory_limit_bytes = device_memory_limit_bytes;
    let mut config = NativeGroupedRuntimeConfig::new(resources);
    config.device_allocator = Some(pool.allocator());
    let library = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    // SAFETY: the live runner supplies the exact built public native image.
    let mut runtime = unsafe { NativeGroupedRequestRuntime::load(library, config) }.unwrap();
    let mut files = LocalFileCatalog::new();
    for (input, path) in tables {
        files.insert_file(*input, path).unwrap();
    }
    let discovery = runtime
        .discover_local_file_catalog(
            crate::file_query::sql_source_assignments(&files).unwrap(),
            GroupedRequestLimits::default(),
        )
        .unwrap();
    let mut config = FileQueryConfig::new(
        crate::file_query::install_sql_sources(&discovery, SqlCatalog::default())
            .unwrap()
            .0,
    );
    config.geometry_hints = discovery.geometry_hints().clone();
    config.observed_families = discovery.observed_families().clone();
    let mut adapter = FileQueryAdapter::new(runtime, config);
    let started = READ_AHEAD_STARTED.with(std::cell::Cell::get);
    let discarded = READ_AHEAD_DISCARDED.with(std::cell::Cell::get);
    let result = adapter
        .execute(sql, discovery.bound_catalog())
        .map(|result| {
            let mut tsv = Vec::new();
            write_tsv(&result, &mut tsv).unwrap();
            tsv
        });
    drop(adapter);
    assert_eq!(
        pool.live(),
        (0, 0),
        "every chunk, read ahead or not, is released with its context"
    );
    (
        result,
        READ_AHEAD_STARTED.with(std::cell::Cell::get) - started,
        READ_AHEAD_DISCARDED.with(std::cell::Cell::get) - discarded,
    )
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn chunks_read_ahead_keep_rows_across_boundaries_and_a_refusal_frees_them() {
    let (complete, started, _) = q10(0, None, None);
    let complete = complete.unwrap();
    assert_eq!(started, 0, "a complete input is not streamed");
    // Every zone group, NULL-argument rows included, crosses chunk boundaries.
    for rows in [1, 3, 7, 14] {
        let (streamed, started, _) = q10(0, Some(rows), None);
        assert_eq!(streamed.unwrap(), complete, "{rows}-row chunks");
        assert!(started > 0, "{rows}-row chunks read ahead");
    }
    // A producer refusal on the first pull leaves the chunk read ahead for
    // it unreturned: dropping the stream frees it.
    let (refused, started, discarded) = q10(0, Some(4), Some("producer-error"));
    let error = refused.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected streamed producer failure"),
        "{error}"
    );
    assert!(started > 0 && discarded > 0, "{started} {discarded}");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_budget_that_holds_one_chunk_scans_serially_at_the_same_size() {
    let (complete, _, _) = q10(GIB, None, None);
    let complete = complete.unwrap();
    // Under a 1 GiB limit a chunk's share is 256 MiB, which one chunk fills.
    let (streamed, started, _) = q10(GIB, Some(3), None);
    assert_eq!(streamed.unwrap(), complete);
    assert_eq!(started, 0, "a share one chunk fills reads serially");
    // The same chunks read ahead once the share holds two.
    let (streamed, started, _) = q10(8 * GIB, Some(3), None);
    assert_eq!(streamed.unwrap(), complete);
    assert!(started > 0);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_scan_whose_read_ahead_ran_out_of_memory_reads_the_rest_serially() {
    let (complete, _, _) = q10(0, None, None);
    let complete = complete.unwrap();
    let count = |counter: &'static std::thread::LocalKey<std::cell::Cell<u64>>| {
        counter.with(std::cell::Cell::get)
    };
    let (scans, exhausted) = (count(&READ_AHEAD_SCANS), count(&READ_AHEAD_EXHAUSTED));
    // Every chunk read ahead fails as out of device memory; its pull reads
    // it again serially.
    let (streamed, started, _) = q10(0, Some(3), Some("ahead-exhausted"));
    assert_eq!(streamed.unwrap(), complete);
    let (scans, exhausted) = (
        count(&READ_AHEAD_SCANS) - scans,
        count(&READ_AHEAD_EXHAUSTED) - exhausted,
    );
    assert!(scans > 0 && started > 0, "{scans} {started}");
    assert!(
        exhausted <= scans,
        "{exhausted} failed reads ahead over {scans} scans"
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_streamed_native_geometry_metric_answers_as_its_serial_scan() {
    // 28,672 native GeoArrow Point pairs streamed in 1,024-row chunks
    // through a point-pair metric.
    let dataset = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cudf/tests/fixtures/native_geoarrow/point-pair.parquet");
    let sql = "SELECT SUM(ST_Distance(geom, other)) AS d FROM n";
    let tables = [("n", dataset)];
    let (serial, _, _) = execute(sql, &tables, GIB, Some(1024), None);
    let (roomy, _, _) = execute(sql, &tables, 0, Some(1024), None);
    let serial = serial.unwrap();
    assert_eq!(roomy.unwrap(), serial);
}
