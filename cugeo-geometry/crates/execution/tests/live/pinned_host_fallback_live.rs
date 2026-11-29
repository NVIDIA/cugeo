// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Pinned-host staging inside libcudf is only copy staging, so a failed
//! pinned-host allocation must not fail a query: every session's context
//! wraps libcudf's process pinned resource in the backend's fallback, which
//! serves it from pageable memory, and the query's result is unchanged. When
//! pageable memory cannot serve it either, the query fails with
//! `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`, a resource limit naming host memory, and
//! the session stays usable. Failures are injected in-process
//! through the test-support DSO (a pinned resource that refuses the way a
//! failed `cudaHostAlloc` reports it, then a pageable source that refuses as
//! host exhaustion does); no real memory pressure is created. libcudf's pinned
//! resource is process-wide, so the phases run in one test, in order.

use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::{
    data::c_abi::{
        CugeoGeometryCudfDiagnostic, CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES,
        CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDF_SUCCESS,
    },
    file_query::ResultGeometryEncoding,
    native_grouped_request::PinnedHostStaging,
    query_cli::{
        write_tsv, ExhaustedMemory, LocalFileQueryError, NativeQueryBootstrap, QuerySession,
        SessionMemory,
    },
    source::LocalFileCatalog,
};
use libloading::Library;
use std::{fs, path::PathBuf};

type Toggle = unsafe extern "C" fn(u32, *mut CugeoGeometryCudfDiagnostic) -> i32;
type Refusals = unsafe extern "C" fn(*mut u64, *mut CugeoGeometryCudfDiagnostic) -> i32;

fn diagnostic() -> CugeoGeometryCudfDiagnostic {
    CugeoGeometryCudfDiagnostic {
        status: CUGEO_GEOMETRY_CUDF_SUCCESS,
        message: [0; CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES as usize],
        ..CugeoGeometryCudfDiagnostic::new()
    }
}

struct Q8 {
    sql: String,
    catalog: LocalFileCatalog,
}

impl Q8 {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/spatialbench-q8-local-files");
        let mut catalog = LocalFileCatalog::new();
        catalog
            .insert_file("trip", root.join("trip.parquet"))
            .unwrap();
        catalog
            .insert_file("building", root.join("building-nonnull.parquet"))
            .unwrap();
        Self {
            sql: fs::read_to_string(root.join("q8.sql")).unwrap(),
            catalog,
        }
    }

    /// Q8 on `session`: its row count and TSV text.
    fn run(&self, session: &mut QuerySession) -> Result<(u64, String), LocalFileQueryError> {
        let mut result = session.execute(&self.sql, &self.catalog, ResultGeometryEncoding::Ewkb)?;
        let host = result.export_host().unwrap();
        let mut tsv = Vec::new();
        write_tsv(&host, &mut tsv).unwrap();
        Ok((host.row_count(), String::from_utf8(tsv).unwrap()))
    }
}

fn session() -> QuerySession {
    QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: None,
            device_reserve: None,
        },
    )
    .unwrap()
}

fn staging(session: &QuerySession) -> PinnedHostStaging {
    session
        .pinned_host_staging()
        .expect("the session has run a query")
        .unwrap()
}

struct Support {
    _library: Library,
    refuse: Toggle,
    refusals: Refusals,
    pageable_refuse: Toggle,
}

impl Support {
    fn load() -> Self {
        let path = std::env::var_os("CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO")
            .expect("CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO is required");
        // SAFETY: the build-tree test-support DSO shares this process's
        // libcudf and stays loaded while its function pointers are used.
        let library = unsafe { Library::new(path) }.unwrap();
        // SAFETY: backends/cudf/tests/test_support.h declares these signatures.
        let (refuse, refusals, pageable_refuse) = unsafe {
            (
                *library
                    .get::<Toggle>(b"cugeo_geometry_cudf_test_pinned_host_refuse\0")
                    .unwrap(),
                *library
                    .get::<Refusals>(b"cugeo_geometry_cudf_test_pinned_host_refusals\0")
                    .unwrap(),
                *library
                    .get::<Toggle>(b"cugeo_geometry_cudf_test_pinned_host_pageable_refuse\0")
                    .unwrap(),
            )
        };
        Self {
            _library: library,
            refuse,
            refusals,
            pageable_refuse,
        }
    }

    fn set(&self, toggle: Toggle, on: bool) {
        let mut diag = diagnostic();
        // SAFETY: the diagnostic is live for the call.
        assert_eq!(
            unsafe { toggle(u32::from(on), &mut diag) },
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
    }

    fn refusals(&self) -> u64 {
        let mut refused = 0_u64;
        let mut diag = diagnostic();
        // SAFETY: the output and diagnostic are live for the call.
        assert_eq!(
            unsafe { (self.refusals)(&mut refused, &mut diag) },
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        refused
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run tools/live_tests.py"]
fn every_session_serves_refused_pinned_staging_from_pageable_memory_until_that_fails_too() {
    let q8 = Q8::new();
    let mut baseline_session = session();
    let (rows, expected) = q8.run(&mut baseline_session).unwrap();
    assert_eq!(rows, 100);
    let before = staging(&baseline_session);
    assert!(
        before.wrapped,
        "a session's context did not wrap: {before:?}"
    );
    assert_eq!(before.host_allocation_failures, 0, "{before:?}");

    let support = Support::load();

    // Pinned staging refused: the next context wraps the refusing resource,
    // and its fallback serves every refusal from pageable memory.
    support.set(support.refuse, true);
    let mut degraded_session = session();
    let refused_before = support.refusals();
    let (rows, degraded) = q8.run(&mut degraded_session).unwrap();
    assert!(
        support.refusals() > refused_before,
        "the query never requested pinned-host staging, so the injection is vacuous"
    );
    assert_eq!(rows, 100);
    assert_eq!(degraded, expected);
    let served = staging(&degraded_session);
    assert!(served.wrapped, "{served:?}");
    assert!(
        served.pageable_allocations > before.pageable_allocations,
        "the session's fallback served no pageable block: {served:?}"
    );
    assert_eq!(served.host_allocation_failures, 0, "{served:?}");

    // Pageable memory refused too: real host exhaustion.
    support.set(support.pageable_refuse, true);
    let mut exhausted_session = session();
    match q8.run(&mut exhausted_session) {
        Err(error @ LocalFileQueryError::ResourceLimit { .. }) => {
            let rendered = error.to_string();
            let LocalFileQueryError::ResourceLimit {
                error: failure,
                memory,
            } = error
            else {
                unreachable!()
            };
            assert_eq!(memory, ExhaustedMemory::Host, "{rendered}");
            assert_eq!(
                failure.native_status(),
                Some(CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED),
                "{rendered}"
            );
            assert_eq!(
                failure.refusal_class(),
                Some(RefusalClass::ResourceLimit),
                "{rendered}"
            );
            assert!(failure.exhausts_host_memory(), "{rendered}");
            assert!(!failure.exhausts_device_memory(), "{rendered}");
            assert_eq!(failure.sqlstate(), Some("53200"), "{rendered}");
            assert!(rendered.contains("host memory"), "{rendered}");
        }
        Err(other) => panic!("expected a host resource limit, got {other:?}"),
        Ok(_) => panic!("a query ran with neither pinned nor pageable staging"),
    }
    // The process's staging, sampled through another session's image.
    let failed = staging(&baseline_session);
    assert!(
        failed.host_allocation_failures > 0,
        "the failure was not counted: {failed:?}"
    );

    // The host recovers: the same session answers exactly again.
    support.set(support.pageable_refuse, false);
    support.set(support.refuse, false);
    let (rows, recovered) = q8.run(&mut exhausted_session).unwrap();
    assert_eq!(rows, 100);
    assert_eq!(recovered, expected);
    println!("pinned-host staging: {served:?} after refusals; {failed:?} after pageable refusals");
}
