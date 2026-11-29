// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The process device pool's reserve across queries of one process: an
//! embedding (`execute_sql`) has it returned when each query's native
//! context is released, before the call returns, the local-file query entry
//! points (process owners) retain it, a retained reserve neither grows from
//! one identical query to the next nor survives an explicit release, and
//! every query's rows stay exact. The release reports the bytes the reserve
//! query reported.

use cugeo_geometry_execution::{
    native_grouped_request::{
        NativeGroupedRequestRuntime, NativeGroupedResources, NativeGroupedRuntimeConfig,
        PreloadedImage,
    },
    query_cli::{
        execute_local_file_query, execute_sql, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const MIB: u64 = 1 << 20;

fn q8() -> LocalFileQueryRequest {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spatialbench-q8-local-files");
    let sql_path = root.join("q8.sql");
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("trip", root.join("trip.parquet"))
        .unwrap();
    file_catalog
        .insert_file("building", root.join("building-nonnull.parquet"))
        .unwrap();
    LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    }
}

fn tsv(result: &cugeo_geometry_execution::grouped_request::GroupedHostResult) -> String {
    assert_eq!(result.row_count(), 100);
    let mut out = Vec::new();
    write_tsv(result, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn the_reserve_is_released_for_embeddings_and_retained_for_process_owners() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    // SAFETY: process bootstrap supplies the explicitly selected image path.
    let image: PreloadedImage =
        unsafe { NativeGroupedRequestRuntime::preload(&bootstrap.library) }.unwrap();
    let request = q8();

    // An embedding keeps the backend's default: releasing each query's native
    // context returns the pool's free blocks before `execute_sql` returns, so
    // the process holds none between queries.
    let expected = tsv(&execute_sql(&request.sql, &request.file_catalog, &bootstrap).unwrap());
    assert_eq!(image.device_reserve_bytes(0).unwrap(), 0);
    assert_eq!(
        tsv(&execute_sql(&request.sql, &request.file_catalog, &bootstrap).unwrap()),
        expected
    );
    assert_eq!(image.device_reserve_bytes(0).unwrap(), 0);

    // A process owner retains them; the next identical query reuses them
    // rather than growing the pool.
    assert_eq!(
        tsv(&execute_local_file_query(&request, &bootstrap).unwrap()),
        expected
    );
    let retained = image.device_reserve_bytes(0).unwrap();
    assert!(retained > 0, "the query left no reserve to retain");
    for _ in 0..3 {
        assert_eq!(
            tsv(&execute_local_file_query(&request, &bootstrap).unwrap()),
            expected
        );
        let again = image.device_reserve_bytes(0).unwrap();
        assert!(
            again <= retained + 64 * MIB,
            "the retained reserve grew from {retained} to {again} bytes"
        );
    }

    // An explicit release returns all of it, and reports what it returned.
    let before = image.device_reserve_bytes(0).unwrap();
    let mut config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    config.expected_backend_digest = bootstrap.expected_backend_digest;
    // SAFETY: as for the preload above.
    let runtime = unsafe { NativeGroupedRequestRuntime::load(&bootstrap.library, config) }.unwrap();
    assert_eq!(runtime.release_device_reserve(0).unwrap(), before);
    assert_eq!(image.device_reserve_bytes(0).unwrap(), 0);
    // A device the process never used has no pool.
    assert_eq!(image.device_reserve_bytes(63).unwrap(), 0);
    assert_eq!(runtime.release_device_reserve(63).unwrap(), 0);
    drop(runtime);

    // The policy is the process's: an embedding query after the owner's
    // choice retains too, and its rows are unchanged.
    assert_eq!(
        tsv(&execute_sql(&request.sql, &request.file_catalog, &bootstrap).unwrap()),
        expected
    );
    assert!(image.device_reserve_bytes(0).unwrap() > 0);
    println!("retained reserve after the owner's first query: {retained} bytes");
}
