// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! A query session on the GPU: its queries share one native context, whose
//! results stay valid after the session closes; a query that runs out of
//! device memory under the session's limit fails with
//! `LocalFileQueryError::ResourceLimit`, naming the bytes and results the
//! session's live results retain, and the session stays usable; a device
//! export keeps its result's bytes counted, after the result is dropped,
//! until its array root and each child moved out of it are released; its
//! schema root counts none; a caller's pool adds the bytes it reports unlent
//! to each query's budget, so a query that fits only in the pool's reserve
//! runs without a refusal; a caller's pool that panics fails
//! a query as one that refuses, and the native context still releases it.
//! Under an integrated device's bound, a query runs on the reserve its
//! pool already holds, a byte the reserve lends is charged once, and a pool
//! that grows on demand and reports no reserve grows by at most the bound.
//!
//! A prepared geometry object keeps its decoded geometry and region index on
//! the session's context across queries: a second query over it decodes and
//! indexes nothing and returns the same rows; a query that does not read it
//! counts its idle index and geometry as free when it is sized and leaves
//! them retained when it fits, and a query whose region input fits only
//! without them reclaims them before the input is decoded; a streamed result
//! keeps what it reads leased until its stream ends; an allocation through
//! the session's context that needs the memory evicts them in place, and an
//! attempt that runs out of device memory all the same evicts them and runs
//! again, as the caller pool's allocation trace shows;
//! a change to its file fails the next query with `CUGEO_GEOMETRY_CUDF_IO_ERROR`; dropping
//! it or closing the session returns its bytes, and earlier results stay
//! readable. A table registered from Arrow or from a Result is such an
//! object too, without a file to watch.
//!
//! Every GPU test runs twice: on the process device pool, and on a caller's
//! device pool (`support/caller_device_pool.rs`) the session allocates
//! from, which must lend the bytes the session counts and get every one back,
//! and be released by the native context, once the session, its results and
//! exports are gone.

use crate::caller_device_pool;
use crate::failure_codes;
use crate::spatialbench_q10_result as q10_result;
use crate::spatialbench_q5_result as q5_result;
use cugeo_geometry_execution::failure::RefusalClass;

use caller_device_pool::{CallerDevicePool, PoolEvent};
use cugeo_geometry_execution::{
    data::arrow::ArrowStreamReader,
    data::c_abi::{
        CugeoGeometryCudfPreparedGeometryInfo, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
    },
    file_query::{FileQueryStage, ResultGeometryEncoding},
    grouped_request::GroupedHostResult,
    native_grouped_request::{
        ArrowGeometryColumn, ArrowGeometryEncoding, ArrowProducerRecords, CallerDeviceAllocator,
        DeviceMemoryResource, DeviceReservePolicy, HostResultTable, NativeGroupedRequestRuntime,
        PreparedGeometry, RegisteredTable,
    },
    query_cli::{
        accepted_image, ExhaustedMemory, LocalFileQueryError, NativeQueryBootstrap, QuerySession,
        SessionMemory, SessionResult,
    },
    source::{FileRelation, FileSource, LocalFileCatalog},
};
use std::{
    collections::BTreeMap,
    ffi::c_void,
    fs,
    path::PathBuf,
    ptr::NonNull,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

const GIB: u64 = 1 << 30;

/// Runs `test` with a session memory of `limit` on the process device pool,
/// then on a caller's pool. `test` gets the caller's pool, if any, and must
/// drop every session, result and export it makes.
fn each_memory(limit: u64, mut test: impl FnMut(SessionMemory, Option<&CallerDevicePool>)) {
    test(
        SessionMemory {
            device_memory_limit_bytes: limit,
            device_allocator: None,
            device_reserve: None,
        },
        None,
    );
    let pool = CallerDevicePool::new(16 * GIB);
    test(
        SessionMemory {
            device_memory_limit_bytes: limit,
            device_allocator: Some(pool.allocator()),
            device_reserve: None,
        },
        Some(&pool),
    );
    assert!(
        pool.peak_bytes() > 0,
        "the session allocated from the caller's pool"
    );
    assert_eq!(pool.live(), (0, 0), "the caller's pool got every byte back");
    assert_eq!(
        Arc::strong_count(&pool),
        1,
        "the native context released the caller's pool"
    );
}

fn unlimited() -> SessionMemory {
    SessionMemory::default()
}

/// Every SF1 zone boundary twice: about 2.8 GB of WKB in one result column.
const DOUBLED_ZONES: &str = "SELECT ST_GeomFromWKB(z.z_boundary) AS g FROM zone z \
     JOIN v ON v.id / 2 = z.z_zonekey % 1";

fn catalog(zone: String) -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file(
            "v",
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/device-export/values.parquet"),
        )
        .unwrap();
    catalog.insert_file("zone", PathBuf::from(zone)).unwrap();
    catalog
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn a_query_that_exhausts_the_session_limit_is_a_resource_limit() {
    let Ok(zone) = std::env::var("SPATIALBENCH_ZONE_PARQUET") else {
        println!("SKIP: SPATIALBENCH_ZONE_PARQUET is not set");
        return;
    };
    let catalog = catalog(zone);
    each_memory(2 * GIB, |memory, pool| {
        let mut session =
            QuerySession::new(NativeQueryBootstrap::from_process_env().unwrap(), 0, memory)
                .unwrap();
        let held = session
            .execute(
                "SELECT id, t FROM v",
                &catalog,
                ResultGeometryEncoding::Ewkb,
            )
            .unwrap();
        let retained = held.info().retained_device_bytes;
        assert!(retained > 0);
        if let Some(pool) = pool {
            assert!(
                pool.live().0 >= retained,
                "{:?} lent for {retained}",
                pool.live()
            );
        }

        match session.execute(DOUBLED_ZONES, &catalog, ResultGeometryEncoding::Ewkb) {
            Err(LocalFileQueryError::ResourceLimit {
                error,
                memory:
                    ExhaustedMemory::Device {
                        retained_device_bytes,
                        retained_results,
                    },
            }) => {
                assert_eq!(retained_device_bytes, retained, "{error}");
                assert_eq!(retained_results, 1, "{error}");
                assert_eq!(
                    error.refusal_class(),
                    Some(RefusalClass::ResourceLimit),
                    "{error}"
                );
                assert!(error.exhausts_device_memory(), "{error}");
            }
            Err(other) => panic!("expected a resource limit, got {other:?}"),
            Ok(result) => panic!(
                "a {}-byte result ran under a {}-byte limit",
                result.info().retained_device_bytes,
                2 * GIB
            ),
        }

        drop(held);
        assert_eq!(session.retained_device_bytes(), (0, 0));
        let count = session
            .execute(
                "SELECT COUNT(*) AS n FROM zone",
                &catalog,
                ResultGeometryEncoding::Ewkb,
            )
            .unwrap()
            .export_host()
            .unwrap();
        assert_eq!(count.columns()[0].int64_values(), Some(&[156_095][..]));
    });
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_device_export_keeps_its_result_counted_until_its_array_is_released() {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file(
            "v",
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/device-export/values.parquet"),
        )
        .unwrap();
    for schema_first in [true, false] {
        each_memory(0, |memory, pool| {
            let mut session =
                QuerySession::new(NativeQueryBootstrap::from_process_env().unwrap(), 0, memory)
                    .unwrap();
            let ledger = session.ledger();
            let mut result = session
                .execute(
                    "SELECT id, t FROM v",
                    &catalog,
                    ResultGeometryEncoding::Ewkb,
                )
                .unwrap();
            let retained = result.info().retained_device_bytes;
            assert!(retained > 0);
            assert_eq!(ledger.retained_device_bytes(), (retained, 1));

            // SAFETY: an unbound export names no caller stream.
            let export = unsafe { result.export_device(None) }.unwrap();
            // SAFETY: as above.
            let dropped = unsafe { result.export_device(None) }.unwrap();
            drop(result);
            assert_eq!(session.retained_device_bytes(), (retained, 1));
            drop(dropped);
            assert_eq!(session.retained_device_bytes(), (retained, 1));

            let (mut schema, mut array) = export.into_roots();
            if schema_first {
                // SAFETY: into_roots handed over both live roots; each is
                // released once.
                unsafe { cugeo_geometry_execution::data::arrow::release_schema(&mut schema) };
                assert_eq!(session.retained_device_bytes(), (retained, 1));
            }
            // SAFETY: as above.
            unsafe { cugeo_geometry_execution::data::arrow::release_device_array(&mut array) };
            assert_eq!(session.retained_device_bytes(), (0, 0));
            assert_eq!(ledger.retained_device_bytes(), (0, 0));
            // The schema root holds no device memory: a consumer that keeps
            // it, or never releases it, gets the pool's bytes back.
            if let Some(pool) = pool {
                drop(session);
                assert_eq!(pool.live(), (0, 0));
            }
            if !schema_first {
                assert_eq!(schema.n_children, 2);
                // SAFETY: as above.
                unsafe { cugeo_geometry_execution::data::arrow::release_schema(&mut schema) };
            }
        });
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_session_runs_every_query_in_one_context_that_outlives_its_close() {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file(
            "v",
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/device-export/values.parquet"),
        )
        .unwrap();
    each_memory(0, |memory, pool| {
        let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
        let mut session = QuerySession::new(bootstrap.clone(), 0, memory.clone()).unwrap();
        let mut first = session
            .execute("SELECT id FROM v", &catalog, ResultGeometryEncoding::Ewkb)
            .unwrap();
        let second = session
            .execute("SELECT t FROM v", &catalog, ResultGeometryEncoding::Ewkb)
            .unwrap();
        assert_eq!(
            first.cuda_context().context_identity,
            second.cuda_context().context_identity
        );
        let expected = first.export_host().unwrap();

        session.close();
        assert!(matches!(
            session.execute("SELECT id FROM v", &catalog, ResultGeometryEncoding::Ewkb),
            Err(LocalFileQueryError::SessionClosed)
        ));
        drop(second);
        drop(session);
        let after = first.export_host().unwrap();
        assert_eq!(
            after.columns()[0].int64_values(),
            expected.columns()[0].int64_values()
        );

        if let Some(pool) = pool {
            assert!(pool.live().0 >= first.info().retained_device_bytes);
        }

        let mut other = QuerySession::new(bootstrap, 0, memory).unwrap();
        let third = other
            .execute("SELECT id FROM v", &catalog, ResultGeometryEncoding::Ewkb)
            .unwrap();
        assert_ne!(
            third.cuda_context().context_identity,
            first.cuda_context().context_identity
        );
    });
}

#[test]
fn a_limit_below_the_native_minimum_is_a_configuration_error() {
    // The session does not touch the image before its first query.
    let bootstrap = NativeQueryBootstrap {
        library: PathBuf::from("never-loaded"),
        expected_backend_digest: None,
        #[cfg(feature = "test-device-allocator")]
        device_allocator_library: None,
    };
    let minimum = u64::from(
        cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES,
    );
    let limit = |device_memory_limit_bytes| SessionMemory {
        device_memory_limit_bytes,
        device_allocator: None,
        device_reserve: None,
    };
    match QuerySession::new(bootstrap.clone(), 0, limit(minimum - 1)) {
        Err(LocalFileQueryError::DeviceMemoryLimitBelowMinimum {
            limit,
            minimum: floor,
        }) => {
            assert_eq!((limit, floor), (minimum - 1, minimum));
        }
        other => panic!("expected a configuration error, got {other:?}"),
    }
    assert!(QuerySession::new(bootstrap.clone(), 0, limit(minimum)).is_ok());
    assert!(QuerySession::new(bootstrap, 0, unlimited()).is_ok());
}

/// Real queries complete under an unlimited and a limited session, on the
/// process pool and on a caller's, and the envelopes the native context runs
/// them under are the ones the session reports: one device budget for every
/// domain, the limit's cap on the limited session's, and a limited session's
/// budget the same across its queries. What the budgets are as the device's
/// free memory changes is checked exactly against a fake driver in
/// `native_grouped_request_symbols`.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn real_queries_run_under_the_envelopes_an_unlimited_and_a_limited_session_report() {
    const LIMIT: u64 = 4 * GIB;
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file(
            "v",
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/device-export/values.parquet"),
        )
        .unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let run = |session: &mut QuerySession| {
        session
            .execute("SELECT id FROM v", &catalog, ResultGeometryEncoding::Ewkb)
            .unwrap();
        session.query_resources().unwrap()
    };

    each_memory(0, |memory, _| {
        let mut unlimited = QuerySession::new(bootstrap.clone(), 0, memory.clone()).unwrap();
        let mut limited = QuerySession::new(
            bootstrap.clone(),
            0,
            SessionMemory {
                device_memory_limit_bytes: LIMIT,
                ..memory
            },
        )
        .unwrap();
        for resources in [run(&mut unlimited), run(&mut unlimited)] {
            assert_ne!(resources.input_device_bytes, 0);
            assert_eq!(resources.spatial_device_bytes, resources.input_device_bytes);
            assert_eq!(resources.device_memory_limit_bytes, 0);
        }
        let first = run(&mut limited);
        assert_eq!(run(&mut limited), first);
        assert_ne!(first.input_device_bytes, 0);
        assert!(first.input_device_bytes <= LIMIT);
        assert_eq!(first.spatial_device_bytes, first.input_device_bytes);
        assert_eq!(first.device_memory_limit_bytes, LIMIT);
    });
}

/// The native library's test hook that caps the free bytes cugeo-geometry-cudf
/// admission and `cugeo_geometry_cudf_device_free_get` read
/// (`backends/cudf/contracts/device-memory.md`).
const DEVICE_FREE_CAP: &str = "CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES";

/// [`DEVICE_FREE_CAP`] set to `bytes` while it lives. Set between queries,
/// while the session's context runs no call.
struct FreeCap;

impl FreeCap {
    fn set(bytes: u64) -> Self {
        std::env::set_var(DEVICE_FREE_CAP, bytes.to_string());
        Self
    }
}

impl Drop for FreeCap {
    fn drop(&mut self) {
        std::env::remove_var(DEVICE_FREE_CAP);
    }
}

/// The native library's test hook that reports every device as integrated
/// (`backends/cudf/contracts/device-memory.md`).
const DEVICE_INTEGRATED: &str = "CUGEO_GEOMETRY_CUDF_TEST_DEVICE_INTEGRATED";

/// [`DEVICE_INTEGRATED`] set while it lives.
struct Integrated;

impl Integrated {
    fn set() -> Self {
        std::env::set_var(DEVICE_INTEGRATED, "1");
        Self
    }
}

impl Drop for Integrated {
    fn drop(&mut self) {
        std::env::remove_var(DEVICE_INTEGRATED);
    }
}

/// On an integrated device, a session without a limit runs under its
/// context's bound: the device's allocatable bytes, less the host's reserve,
/// read when the context is created. Each query's envelopes are sized from
/// the free bytes read when it starts, and may exceed that bound. The query
/// still runs: the bound limits the bytes the context takes, not its
/// envelopes.
///
/// The test hook reports the device as integrated. With the free reading
/// capped at 4 GiB, the bound is the 1 GiB minimum, below the about 2 GiB a
/// query is sized from. The rows equal the same query's rows without the
/// hook.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn without_a_limit_an_integrated_session_runs_a_query_sized_above_its_bound() {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file(
            "v",
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/device-export/values.parquet"),
        )
        .unwrap();
    const QUERY: &str = "SELECT id, t FROM v";
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let expected = {
        let mut session = QuerySession::new(bootstrap.clone(), 0, unlimited()).unwrap();
        let mut result = session
            .execute(QUERY, &catalog, ResultGeometryEncoding::Ewkb)
            .unwrap();
        let host = result.export_host().unwrap();
        host.columns()[0].int64_values().unwrap().to_vec()
    };
    assert!(!expected.is_empty());
    each_memory(0, |memory, _| {
        let _integrated = Integrated::set();
        let _cap = FreeCap::set(4 * GIB);
        let mut session = QuerySession::new(bootstrap.clone(), 0, memory).unwrap();
        let mut result = session
            .execute(QUERY, &catalog, ResultGeometryEncoding::Ewkb)
            .unwrap();
        let sized = session.query_resources().unwrap();
        assert!(
            sized.export_device_bytes > GIB,
            "the query's export envelope, {} bytes, exceeds the 1 GiB bound",
            sized.export_device_bytes
        );
        let host = result.export_host().unwrap();
        assert_eq!(host.columns()[0].int64_values().unwrap(), expected);
        // SAFETY: an unbound export names no caller stream.
        let export = unsafe { result.export_device(None) }.unwrap();
        drop(export);
    });
}

/// Every SF1 zone boundary decoded: about 1.4 GB of EWKB in one result column.
const ZONES: &str = "SELECT ST_GeomFromWKB(z_boundary) AS g FROM zone";

/// Device 0's total memory, from the driver.
fn device_total_bytes() -> u64 {
    type CuInit = unsafe extern "C" fn(u32) -> i32;
    type CuDeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
    type CuDeviceTotalMem = unsafe extern "C" fn(*mut usize, i32) -> i32;
    // SAFETY: the driver library's documented entry points, called with live
    // outputs.
    unsafe {
        let driver = libloading::Library::new("libcuda.so.1").unwrap();
        assert_eq!(driver.get::<CuInit>(b"cuInit\0").unwrap()(0), 0);
        let mut device = 0;
        assert_eq!(
            driver.get::<CuDeviceGet>(b"cuDeviceGet\0").unwrap()(&mut device, 0),
            0
        );
        let mut total = 0usize;
        let get_total = driver
            .get::<CuDeviceTotalMem>(b"cuDeviceTotalMem_v2\0")
            .unwrap();
        assert_eq!(get_total(&mut total, device), 0);
        total as u64
    }
}

/// The host reserve an integrated device's bound leaves below the free
/// reading (`backends/cudf/contracts/device-memory.md`).
fn host_memory_reserve() -> u64 {
    (device_total_bytes() / 8).max(2 * GIB)
}

/// The decoded zones of a session on `memory` with no hook set: the rows a
/// query under an integrated bound must equal.
fn unbounded_zones(catalog: &LocalFileCatalog, memory: SessionMemory) -> GroupedHostResult {
    let mut session =
        QuerySession::new(NativeQueryBootstrap::from_process_env().unwrap(), 0, memory).unwrap();
    let mut zones = session
        .execute(ZONES, catalog, ResultGeometryEncoding::Ewkb)
        .unwrap();
    zones.export_host().unwrap()
}

/// A session without a limit on `memory`, taken as integrated, with its free
/// reading capped at 1 GiB: its bound is the 1 GiB minimum. Runs the decoded
/// zones, which need more than the bound, and returns them.
fn bounded_zones(
    catalog: &LocalFileCatalog,
    memory: SessionMemory,
) -> Result<GroupedHostResult, LocalFileQueryError> {
    let _integrated = Integrated::set();
    let _cap = FreeCap::set(GIB);
    let mut session =
        QuerySession::new(NativeQueryBootstrap::from_process_env().unwrap(), 0, memory).unwrap();
    let mut zones = session.execute(ZONES, catalog, ResultGeometryEncoding::Ewkb)?;
    assert!(
        zones.info().retained_device_bytes > GIB,
        "the decoded zones, {} bytes, need more than the 1 GiB bound",
        zones.info().retained_device_bytes
    );
    Ok(zones.export_host().unwrap())
}

/// Under an integrated device's bound, a query runs on the reserve its
/// upstream already holds: the bound limits only the bytes taken beyond it.
/// With the bound at 1 GiB, the decoded zones run on the process pool's
/// reserve (kept from an earlier query under the retain policy) and on a
/// caller pool's 8 GiB reserve, with rows equal to the same query's without
/// the hook, and the caller pool refuses nothing.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn under_the_integrated_bound_a_query_runs_on_the_reserve_its_upstream_holds() {
    let Ok(zone) = std::env::var("SPATIALBENCH_ZONE_PARQUET") else {
        println!("SKIP: SPATIALBENCH_ZONE_PARQUET is not set");
        return;
    };
    if !device_free_holds(16 * GIB, "the reserves and the query take") {
        return;
    }
    let catalog = catalog(zone);
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let (image, _) = accepted_image(&bootstrap).unwrap();
    image
        .set_device_reserve_policy(DeviceReservePolicy::Retain)
        .unwrap();
    // Also the warm-up: its blocks stay in the process pool's reserve.
    let expected = unbounded_zones(&catalog, unlimited());
    let on_process_pool = bounded_zones(&catalog, unlimited())
        .unwrap_or_else(|error| panic!("the query on the process pool's reserve: {error:?}"));
    image
        .set_device_reserve_policy(DeviceReservePolicy::Release)
        .unwrap();
    assert!(
        on_process_pool == expected,
        "the process pool's rows differ"
    );
    drop(on_process_pool);

    let pool = CallerDevicePool::new(16 * GIB);
    pool.reserve(8 * GIB);
    let on_caller_pool = bounded_zones(
        &catalog,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: Some(pool.allocator()),
            device_reserve: None,
        },
    )
    .unwrap_or_else(|error| panic!("the query on the caller pool's reserve: {error:?}"));
    assert!(on_caller_pool == expected, "the caller pool's rows differ");
    assert_eq!(pool.refusals(), 0, "the pool refused nothing");
    assert_eq!(pool.live(), (0, 0));
}

/// Under an integrated device's bound, a byte the upstream's reserve lends
/// is charged once. A caller pool whose reserve is a quarter more than the
/// decoded zones' peak on it, and which cannot grow, runs them under a
/// 1 GiB bound: they borrow more of the reserve than half of the bound plus
/// the reserve, which a limit of the bound plus the unlent reserve would
/// refuse. Rows equal the same query's without the hook.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn under_the_integrated_bound_a_query_borrows_most_of_its_upstreams_reserve() {
    let Ok(zone) = std::env::var("SPATIALBENCH_ZONE_PARQUET") else {
        println!("SKIP: SPATIALBENCH_ZONE_PARQUET is not set");
        return;
    };
    if !device_free_holds(16 * GIB, "the reserve and the query take") {
        return;
    }
    let catalog = catalog(zone);
    let measured = CallerDevicePool::new(16 * GIB);
    let expected = unbounded_zones(
        &catalog,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: Some(measured.allocator()),
            device_reserve: None,
        },
    );
    let peak = measured.peak_bytes();
    drop(measured);
    assert!(
        peak > GIB,
        "the zones' peak, {peak} bytes, is above the bound"
    );
    let reserve = (peak + peak / 4).div_ceil(1 << 20) << 20;
    let pool = CallerDevicePool::new(reserve);
    pool.reserve(reserve);
    let got = bounded_zones(
        &catalog,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: Some(pool.allocator()),
            device_reserve: None,
        },
    )
    .unwrap_or_else(|error| panic!("the query borrowing the reserve: {error:?}"));
    let borrowed = pool.peak_bytes();
    println!("peak {peak} bytes unbounded; reserve {reserve}; borrowed {borrowed}");
    assert!(
        borrowed > (GIB + reserve) / 2,
        "the query borrowed {borrowed} of the {reserve}-byte reserve, not more than a double \
         charge would allow"
    );
    assert!(got == expected, "the rows differ");
    assert_eq!(pool.refusals(), 0, "the pool refused nothing");
    assert_eq!(pool.live(), (0, 0));
}

/// Under an integrated device's bound, an upstream that grows on demand and
/// reports no reserve lends nothing: the bytes it grows by are bounded. With
/// the free reading capped at the host reserve plus 1 GiB (a 1 GiB bound,
/// and room enough for the session to size the query from), the decoded
/// zones, larger than the bound, fail as a resource limit, and the caller
/// pool lends at most the bound.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn under_the_integrated_bound_growth_past_it_fails_back_to_the_engine() {
    let Ok(zone) = std::env::var("SPATIALBENCH_ZONE_PARQUET") else {
        println!("SKIP: SPATIALBENCH_ZONE_PARQUET is not set");
        return;
    };
    let cap = host_memory_reserve() + GIB;
    if !device_free_holds(cap + 2 * GIB, "the free reading and the query take") {
        return;
    }
    let catalog = catalog(zone);
    let pool = CallerDevicePool::new(16 * GIB);
    pool.set_reports_available(false);
    let refused = {
        let _integrated = Integrated::set();
        let _cap = FreeCap::set(cap);
        let mut session = QuerySession::new(
            NativeQueryBootstrap::from_process_env().unwrap(),
            0,
            SessionMemory {
                device_memory_limit_bytes: 0,
                device_allocator: Some(pool.allocator()),
                device_reserve: None,
            },
        )
        .unwrap();
        match session.execute(ZONES, &catalog, ResultGeometryEncoding::Ewkb) {
            Err(LocalFileQueryError::ResourceLimit { error, .. }) => error,
            Err(other) => panic!("expected a resource limit, got {other:?}"),
            Ok(result) => panic!(
                "a {}-byte result grew the pool past the bound",
                result.info().retained_device_bytes
            ),
        }
    };
    assert_eq!(
        refused.refusal_class(),
        Some(RefusalClass::ResourceLimit),
        "{refused}"
    );
    assert!(refused.exhausts_device_memory(), "{refused}");
    assert!(
        matches!(
            refused.native_status(),
            Some(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED | CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED)
        ),
        "{refused}"
    );
    assert!(
        pool.peak_bytes() <= GIB,
        "the pool lent {} bytes past the 1 GiB bound",
        pool.peak_bytes()
    );
    assert_eq!(pool.live(), (0, 0));
}

/// A caller's pool lends the reserve it reports: with the device's free
/// reading capped at 1 GiB, a session without a limit sizes a query from
/// that alone (less half of it as headroom), so the decoded zones, larger
/// than that budget, fail as a resource limit while the pool reports
/// nothing; once it reports its 8 GiB reserve the same query runs from it
/// without a refusal. The cap is set once a first query has created the
/// session's context, so it bounds what each query is sized from and nothing
/// the context fixed when it was created. The test holds the pool's 8 GiB of
/// device memory and no more, on a discrete or an integrated device, and
/// skips on a device with less free.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn a_caller_pool_lends_its_reserve_to_queries() {
    const FREE: u64 = GIB;
    const RESERVE: u64 = 8 * GIB;
    let Ok(zone) = std::env::var("SPATIALBENCH_ZONE_PARQUET") else {
        println!("SKIP: SPATIALBENCH_ZONE_PARQUET is not set");
        return;
    };
    if !device_free_holds(RESERVE, "the pool's reserve takes") {
        return;
    }
    let catalog = catalog(zone);
    let pool = CallerDevicePool::new(RESERVE);
    pool.reserve(RESERVE);
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: Some(pool.allocator()),
            device_reserve: None,
        },
    )
    .unwrap();
    let mut counted = session
        .execute(
            "SELECT COUNT(*) AS n FROM zone",
            &catalog,
            ResultGeometryEncoding::Ewkb,
        )
        .unwrap();
    assert_eq!(counted.export_host().unwrap().row_count(), 1);
    drop(counted);
    let free_cap = FreeCap::set(FREE);

    pool.set_reports_available(false);
    match session.execute(ZONES, &catalog, ResultGeometryEncoding::Ewkb) {
        Err(LocalFileQueryError::ResourceLimit { error, .. }) => {
            assert_eq!(
                error.refusal_class(),
                Some(RefusalClass::ResourceLimit),
                "{error}"
            );
            assert!(error.exhausts_device_memory(), "{error}");
        }
        Err(other) => panic!("expected a resource limit, got {other:?}"),
        Ok(result) => panic!(
            "a {}-byte result ran without the pool's reserve",
            result.info().retained_device_bytes
        ),
    }
    assert_eq!(pool.live(), (0, 0), "the refused query returned its blocks");

    pool.set_reports_available(true);
    let refusals = pool.refusals();
    let mut zones = session
        .execute(ZONES, &catalog, ResultGeometryEncoding::Ewkb)
        .unwrap_or_else(|error| panic!("the query on the pool's reserve failed: {error:?}"));
    assert_eq!(pool.refusals(), refusals, "the pool refused nothing");
    assert_eq!(zones.export_host().unwrap().row_count(), 156_095);
    drop(free_cap);

    drop(zones);
    drop(session);
    assert_eq!(pool.live(), (0, 0));
    assert_eq!(Arc::strong_count(&pool), 1);
}

/// A caller's pool whose `available_bytes` always panics, whose `allocate`
/// and `deallocate` panic while `allocations_panic` is set (`deallocate`
/// after it has freed the block), and whose drop panics.
struct PanickingPool {
    pool: Arc<CallerDevicePool>,
    allocations_panic: AtomicBool,
}

impl PanickingPool {
    fn panic_if_set(&self, call: &str) {
        if self.allocations_panic.load(Ordering::Relaxed) {
            panic!("the test pool's {call} panicked");
        }
    }
}

impl DeviceMemoryResource for PanickingPool {
    fn allocate(&self, bytes: u64, alignment: u64, stream: usize) -> Option<NonNull<c_void>> {
        self.panic_if_set("allocate");
        self.pool.allocate(bytes, alignment, stream)
    }

    fn deallocate(&self, pointer: NonNull<c_void>, bytes: u64, alignment: u64, stream: usize) {
        self.pool.deallocate(pointer, bytes, alignment, stream);
        self.panic_if_set("deallocate");
    }

    fn available_bytes(&self) -> Option<u64> {
        panic!("the test pool's available_bytes panicked");
    }
}

impl Drop for PanickingPool {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            panic!("the test pool's drop panicked");
        }
    }
}

/// `DeviceMemoryResource`: a panic in `available_bytes` counts as `None`, so
/// queries run as on a pool that reports nothing; one in `allocate` counts as
/// a refusal, and one in `deallocate` is contained; the session holds the
/// resource until its context is released, which contains a panic in the
/// resource's drop.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_caller_pool_that_panics_fails_a_query_as_one_that_refuses() {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file(
            "v",
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/device-export/values.parquet"),
        )
        .unwrap();
    let pool = CallerDevicePool::new(16 * GIB);
    pool.set_reports_available(false);
    let resource = Arc::new(PanickingPool {
        pool: Arc::clone(&pool),
        allocations_panic: AtomicBool::new(false),
    });
    let held = Arc::downgrade(&resource);
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: Some(CallerDeviceAllocator::new(resource.clone())),
            device_reserve: None,
        },
    )
    .unwrap();
    let kept = session
        .execute("SELECT id FROM v", &catalog, ResultGeometryEncoding::Ewkb)
        .unwrap();
    let freed = session
        .execute("SELECT t FROM v", &catalog, ResultGeometryEncoding::Ewkb)
        .unwrap();

    const QUERY: &str = "SELECT id, t FROM v";
    pool.set_refuses_allocations(true);
    let refused = session
        .execute(QUERY, &catalog, ResultGeometryEncoding::Ewkb)
        .err()
        .expect("a pool that refuses every allocation fails the query");
    pool.set_refuses_allocations(false);
    resource.allocations_panic.store(true, Ordering::Relaxed);
    let panicked = session
        .execute(QUERY, &catalog, ResultGeometryEncoding::Ewkb)
        .err()
        .expect("a pool that panics on every allocation fails the query");
    // A refused allocation fails the query as out of device memory.
    assert_eq!(
        failure_codes::codes(&refused).and_then(|codes| codes.refusal_class),
        Some(RefusalClass::ResourceLimit),
        "{refused}"
    );
    assert_eq!(
        failure_codes::codes(&panicked),
        failure_codes::codes(&refused),
        "{panicked}"
    );

    drop(freed);
    drop(session);
    drop(resource);
    assert!(
        held.upgrade().is_some(),
        "the context of a live result holds the resource"
    );
    drop(kept);
    assert!(
        held.upgrade().is_none(),
        "the native context released the resource"
    );
    assert_eq!(pool.live(), (0, 0), "the pool got every byte back");
    assert_eq!(Arc::strong_count(&pool), 1);
}

const Q10_LOCAL_SQL: &str = include_str!("../fixtures/spatialbench-q10-local-files/q10.sql");
const Q10_LOCAL_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q10-local-files/q10-expected.json");
/// A dense SPATIAL_JOIN over every zone that forms its pairs.
const SF1_PAIRS_SQL: &str = "SELECT t.t_tripkey, z.z_zonekey \
     FROM trip t JOIN zone z \
     ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
     ORDER BY t.t_tripkey, z.z_zonekey LIMIT 20";

fn q10_files() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q10-local-files")
}

/// `trip` read from `trip`, and `zone` from `zone`'s prepared object.
fn prepared_catalog(trip: PathBuf, zone: &PreparedGeometry) -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    catalog.insert_file("trip", trip).unwrap();
    catalog
        .insert_prepared(FileRelation::new("zone").unwrap(), zone)
        .unwrap();
    catalog
}

/// The description of the Parquet file or dataset at `path`.
fn parquet(path: impl Into<PathBuf>) -> FileSource {
    FileSource {
        path: path.into(),
        format: None,
        options: serde_json::Map::new(),
    }
}

fn plain_catalog(trip: PathBuf, zone: PathBuf) -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    catalog.insert_file("trip", trip).unwrap();
    catalog.insert_file("zone", zone).unwrap();
    catalog
}

/// The object's (decodes, geometry hits) and native record once a query
/// materialized it.
fn retained(object: &PreparedGeometry) -> (u64, u64, CugeoGeometryCudfPreparedGeometryInfo) {
    let info = object
        .info()
        .unwrap()
        .expect("the session's context holds the object");
    (
        info.decodes,
        info.geometry_hits,
        info.native.expect("a query materialized the object"),
    )
}

/// (index preparations, index hits, index evictions, index retained).
fn index_counters(native: &CugeoGeometryCudfPreparedGeometryInfo) -> (u64, u64, u64, u32) {
    (
        native.index_preparations,
        native.index_hits,
        native.index_evictions,
        native.index_retained,
    )
}

fn local_q10(session: &mut QuerySession, catalog: &LocalFileCatalog) -> SessionResult {
    session
        .execute(Q10_LOCAL_SQL, catalog, ResultGeometryEncoding::Ewkb)
        .unwrap()
}

/// The (trip, zone) rows of `result`.
fn pairs(result: &mut SessionResult) -> Vec<(i64, i64)> {
    let host = result.export_host().unwrap();
    let column = |index: usize| host.columns()[index].int64_values().unwrap().to_vec();
    let pairs = column(0).into_iter().zip(column(1)).collect::<Vec<_>>();
    assert_eq!(pairs.len(), 20);
    pairs
}

fn sf1_pairs(session: &mut QuerySession, catalog: &LocalFileCatalog) -> Vec<(i64, i64)> {
    pairs(
        &mut session
            .execute(SF1_PAIRS_SQL, catalog, ResultGeometryEncoding::Ewkb)
            .unwrap(),
    )
}

/// Bytes of the blocks in `held` that `events` free.
fn freed_of(held: &BTreeMap<u64, u64>, events: &[PoolEvent]) -> u64 {
    events
        .iter()
        .filter_map(|event| match event {
            PoolEvent::Free { base, bytes } if held.contains_key(base) => Some(*bytes),
            _ => None,
        })
        .sum()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_prepared_zone_is_decoded_and_indexed_once_across_queries() {
    let expected: serde_json::Value = serde_json::from_str(Q10_LOCAL_EXPECTED).unwrap();
    let root = q10_files();
    each_memory(0, |memory, pool| {
        let mut session =
            QuerySession::new(NativeQueryBootstrap::from_process_env().unwrap(), 0, memory)
                .unwrap();
        let zone = session
            .prepare_geometry(&parquet(root.join("zone.parquet")), "z_boundary")
            .unwrap();
        let unread = zone.info().unwrap().unwrap();
        assert_eq!((unread.decodes, unread.geometry_hits), (0, 0));
        assert!(unread.native.is_none(), "nothing is read before a query");
        let catalog = prepared_catalog(root.join("trip.parquet"), &zone);

        let mut first = local_q10(&mut session, &catalog);
        let rows = q10_result::assert_small_exact(&first.export_host().unwrap(), &expected);
        let (decodes, hits, native) = retained(&zone);
        assert_eq!((decodes, hits), (1, 0));
        assert_eq!(index_counters(&native), (1, 0, 0, 1));
        assert_eq!(native.file_count, 1);
        assert!(native.geometry_device_bytes > 0 && native.index_device_bytes > 0);

        let mut second = local_q10(&mut session, &catalog);
        assert_eq!(
            q10_result::assert_small_exact(&second.export_host().unwrap(), &expected),
            rows
        );
        let (decodes, hits, native) = retained(&zone);
        assert_eq!((decodes, hits), (1, 1), "the second query decodes nothing");
        assert_eq!(
            index_counters(&native),
            (1, 1, 0, 1),
            "the second query prepares no index"
        );

        // Without a limit, a query that does not name the object and fits
        // beside it leaves its geometry and index retained, and the next
        // query that names it uses both.
        let plain = plain_catalog(root.join("trip.parquet"), root.join("zone.parquet"));
        let mut other = local_q10(&mut session, &plain);
        q10_result::assert_small_exact(&other.export_host().unwrap(), &expected);
        let (decodes, hits, kept) = retained(&zone);
        assert_eq!((decodes, hits), (1, 1));
        assert_eq!(index_counters(&kept), (1, 1, 0, 1));
        assert_eq!(kept.geometry_device_bytes, native.geometry_device_bytes);
        let mut again = local_q10(&mut session, &catalog);
        q10_result::assert_small_exact(&again.export_host().unwrap(), &expected);
        let (decodes, hits, native) = retained(&zone);
        assert_eq!((decodes, hits), (1, 2));
        assert_eq!(
            index_counters(&native),
            (1, 2, 0, 1),
            "a retained index serves its next use"
        );

        // Dropping the object returns its geometry and index; results stay.
        let lent = pool.map(|pool| pool.live().0);
        drop(zone);
        if let (Some(pool), Some(lent)) = (pool, lent) {
            let returned = lent - pool.live().0;
            assert!(
                returned >= native.geometry_device_bytes + native.index_device_bytes,
                "dropping the object returned {returned} bytes of {native:?}"
            );
        }
        for result in [&mut first, &mut second, &mut again] {
            assert_eq!(
                q10_result::assert_small_exact(&result.export_host().unwrap(), &expected),
                rows
            );
        }
        let error = session
            .execute(Q10_LOCAL_SQL, &catalog, ResultGeometryEncoding::Ewkb)
            .err()
            .expect("the query fails");
        let codes = failure_codes::codes(&error).expect("a query stage failure");
        assert_eq!(
            (codes.stage, codes.native_status),
            (FileQueryStage::InputLoad, None),
            "{error}"
        );
    });
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn closing_a_session_releases_its_prepared_geometry_and_keeps_its_results() {
    let expected: serde_json::Value = serde_json::from_str(Q10_LOCAL_EXPECTED).unwrap();
    let root = q10_files();
    each_memory(0, |memory, pool| {
        let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
        let mut session = QuerySession::new(bootstrap.clone(), 0, memory.clone()).unwrap();
        let zone = session
            .prepare_geometry(&parquet(root.join("zone.parquet")), "z_boundary")
            .unwrap();
        let catalog = prepared_catalog(root.join("trip.parquet"), &zone);
        let mut result = local_q10(&mut session, &catalog);
        let rows = q10_result::assert_small_exact(&result.export_host().unwrap(), &expected);
        let (_, _, native) = retained(&zone);
        let lent = pool.map(|pool| pool.live().0);

        session.close();
        assert!(zone.info().unwrap().is_none(), "the context is gone");
        if let (Some(pool), Some(lent)) = (pool, lent) {
            let returned = lent - pool.live().0;
            assert!(
                returned >= native.geometry_device_bytes + native.index_device_bytes,
                "closing returned {returned} bytes of {native:?}"
            );
            assert!(pool.live().0 >= result.info().retained_device_bytes);
        }
        assert_eq!(
            q10_result::assert_small_exact(&result.export_host().unwrap(), &expected),
            rows
        );

        // Another session's context does not hold the object.
        let mut other = QuerySession::new(bootstrap, 0, memory).unwrap();
        let error = other
            .execute(Q10_LOCAL_SQL, &catalog, ResultGeometryEncoding::Ewkb)
            .err()
            .expect("the query fails");
        let codes = failure_codes::codes(&error).expect("a query stage failure");
        assert_eq!(
            (codes.stage, codes.native_status),
            (FileQueryStage::InputLoad, None),
            "{error}"
        );
    });
}

/// How a registered zone table is made from a query over `zone.parquet`.
#[derive(Clone, Copy, Debug)]
enum ZoneRegistration {
    /// The result, as a source.
    Result,
    /// The result's host table, through an Arrow C stream (uploaded).
    HostArrow,
    /// The result's device export, one CUDA batch, borrowed or copied.
    DeviceArrow { copy: bool },
}

const ZONE_COLUMNS_SQL: &str = "SELECT z_zonekey, z_name, z_boundary FROM zone";
const ZONE_GEOMETRY_SQL: &str =
    "SELECT z_zonekey, z_name, ST_GeomFromWKB(z_boundary) AS z_boundary FROM zone";

/// `zone`'s Q10 columns registered in `session` as `registration` says.
fn registered_zone(
    session: &mut QuerySession,
    zone: PathBuf,
    registration: ZoneRegistration,
) -> RegisteredTable {
    registered_zone_as(session, zone, registration, ResultGeometryEncoding::Ewkb)
}

/// `zone`'s Q10 columns, `z_boundary` decoded under GeoArrow, published in
/// `encoding` and registered in `session` as `registration` says; a binary
/// `z_boundary` is declared WKB.
fn registered_zone_as(
    session: &mut QuerySession,
    zone: PathBuf,
    registration: ZoneRegistration,
    encoding: ResultGeometryEncoding,
) -> RegisteredTable {
    let mut catalog = LocalFileCatalog::new();
    catalog.insert_file("zone", zone).unwrap();
    let geoarrow = encoding == ResultGeometryEncoding::GeoArrow;
    let sql = if geoarrow {
        ZONE_GEOMETRY_SQL
    } else {
        ZONE_COLUMNS_SQL
    };
    let mut columns = session.execute(sql, &catalog, encoding).unwrap();
    let declared = [ArrowGeometryColumn {
        name: "z_boundary".to_owned(),
        encoding: ArrowGeometryEncoding::Wkb,
    }];
    let wkb: &[ArrowGeometryColumn] = if geoarrow { &[] } else { &declared };
    match registration {
        ZoneRegistration::Result => session.register_result(&columns, &[]).unwrap(),
        ZoneRegistration::HostArrow => {
            let table = Arc::new(columns.export_host_table(None).unwrap());
            let stream = HostResultTable::arrow_stream(&table).unwrap();
            // SAFETY: the stream is live and moved here.
            let mut reader = unsafe { ArrowStreamReader::of_array_stream(stream) };
            let schema = reader.schema().unwrap();
            session
                .register_arrow_batches(schema, wkb, false, || reader.pull())
                .unwrap()
        }
        ZoneRegistration::DeviceArrow { copy } => {
            // SAFETY: an unbound export whose roots the records own.
            let export = unsafe { columns.export_device(None) }.unwrap();
            let (schema, array) = export.into_roots();
            // SAFETY: the roots were moved out of their export.
            let records = unsafe { ArrowProducerRecords::new(schema, vec![array]) };
            session.register_arrow(records, wkb, copy).unwrap()
        }
    }
}

/// The registered table's (decodes, geometry hits) and native record for
/// `z_boundary`, its only geometry column, once the table retains it.
fn registered_retained(
    table: &RegisteredTable,
) -> (u64, u64, CugeoGeometryCudfPreparedGeometryInfo) {
    let columns = table
        .prepared_geometry()
        .unwrap()
        .expect("the session is open");
    assert_eq!(columns.len(), 1, "{columns:?}");
    let (column, info) = &columns[0];
    assert_eq!(column, "z_boundary");
    (
        info.decodes,
        info.geometry_hits,
        info.native.expect("the table retains the column"),
    )
}

/// A zone registered from Arrow, or from a Result, is a prepared geometry
/// object: Q10 over it returns the PostgreSQL rows, which equal Q10 over
/// the files, and its second run decodes and indexes nothing. Dropping the
/// table returns its geometry and index bytes and leaves the results
/// readable.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_registered_zone_is_decoded_and_indexed_once_across_queries() {
    let expected: serde_json::Value = serde_json::from_str(Q10_LOCAL_EXPECTED).unwrap();
    let root = q10_files();
    for registration in [
        ZoneRegistration::Result,
        ZoneRegistration::HostArrow,
        ZoneRegistration::DeviceArrow { copy: false },
        ZoneRegistration::DeviceArrow { copy: true },
    ] {
        each_memory(0, |memory, pool| {
            let mut session =
                QuerySession::new(NativeQueryBootstrap::from_process_env().unwrap(), 0, memory)
                    .unwrap();
            let plain = plain_catalog(root.join("trip.parquet"), root.join("zone.parquet"));
            let mut from_files = local_q10(&mut session, &plain);
            let file_rows =
                q10_result::assert_small_exact(&from_files.export_host().unwrap(), &expected);

            let zone = registered_zone(&mut session, root.join("zone.parquet"), registration);
            assert!(
                zone.prepared_geometry()
                    .unwrap()
                    .is_some_and(|columns| columns.is_empty()),
                "{registration:?}"
            );
            let mut catalog = LocalFileCatalog::new();
            catalog
                .insert_file("trip", root.join("trip.parquet"))
                .unwrap();
            catalog
                .insert_registered(FileRelation::new("zone").unwrap(), zone.clone())
                .unwrap();

            let mut first = local_q10(&mut session, &catalog);
            let rows = q10_result::assert_small_exact(&first.export_host().unwrap(), &expected);
            assert_eq!(rows, file_rows, "{registration:?}");
            let (decodes, hits, native) = registered_retained(&zone);
            assert_eq!((decodes, hits), (1, 0), "{registration:?}");
            assert_eq!(index_counters(&native), (1, 0, 0, 1), "{registration:?}");
            assert_eq!(native.file_count, 0, "a registered table has no files");
            assert!(native.geometry_device_bytes > 0 && native.index_device_bytes > 0);

            let mut second = local_q10(&mut session, &catalog);
            assert_eq!(
                q10_result::assert_small_exact(&second.export_host().unwrap(), &expected),
                rows,
                "{registration:?}"
            );
            let (decodes, hits, native) = registered_retained(&zone);
            assert_eq!(
                (decodes, hits),
                (1, 1),
                "{registration:?}: the second query decodes nothing"
            );
            assert_eq!(
                index_counters(&native),
                (1, 1, 0, 1),
                "{registration:?}: the second query prepares no index"
            );

            // Without a limit, a query that does not name the table and fits
            // beside it leaves its geometry and index retained, and the next
            // query that names it uses both.
            let mut other = local_q10(&mut session, &plain);
            q10_result::assert_small_exact(&other.export_host().unwrap(), &expected);
            let (_, _, kept) = registered_retained(&zone);
            assert_eq!(index_counters(&kept), (1, 1, 0, 1), "{registration:?}");
            assert_eq!(kept.geometry_device_bytes, native.geometry_device_bytes);
            let mut again = local_q10(&mut session, &catalog);
            q10_result::assert_small_exact(&again.export_host().unwrap(), &expected);
            let (decodes, hits, native) = registered_retained(&zone);
            assert_eq!((decodes, hits), (1, 2), "{registration:?}");
            assert_eq!(index_counters(&native), (1, 2, 0, 1), "{registration:?}");

            // Dropping the table returns its geometry and index; results stay.
            let lent = pool.map(|pool| pool.live().0);
            drop(catalog);
            drop(zone);
            if let (Some(pool), Some(lent)) = (pool, lent) {
                let returned = lent - pool.live().0;
                assert!(
                    returned >= native.geometry_device_bytes + native.index_device_bytes,
                    "{registration:?}: dropping the table returned {returned} bytes of {native:?}"
                );
            }
            for result in [&mut from_files, &mut first, &mut second, &mut again] {
                assert_eq!(
                    q10_result::assert_small_exact(&result.export_host().unwrap(), &expected),
                    rows
                );
            }
        });
    }
}

/// A zone registered from native GeoArrow, as a Result, host Arrow or
/// device Arrow, keeps its geometry decoded from registration: no load
/// decodes it, Q10 over it returns the PostgreSQL rows, which equal Q10 over
/// the files, its second run indexes nothing, and a query that does not name
/// the table and fits beside it keeps both the index and the geometry.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_native_geoarrow_zone_is_kept_decoded_from_registration() {
    let expected: serde_json::Value = serde_json::from_str(Q10_LOCAL_EXPECTED).unwrap();
    let root = q10_files();
    for registration in [
        ZoneRegistration::Result,
        ZoneRegistration::HostArrow,
        ZoneRegistration::DeviceArrow { copy: false },
    ] {
        each_memory(0, |memory, _| {
            let mut session =
                QuerySession::new(NativeQueryBootstrap::from_process_env().unwrap(), 0, memory)
                    .unwrap();
            let plain = plain_catalog(root.join("trip.parquet"), root.join("zone.parquet"));
            let mut from_files = local_q10(&mut session, &plain);
            let file_rows =
                q10_result::assert_small_exact(&from_files.export_host().unwrap(), &expected);

            let zone = registered_zone_as(
                &mut session,
                root.join("zone.parquet"),
                registration,
                ResultGeometryEncoding::GeoArrow,
            );
            let (decodes, hits, native) = registered_retained(&zone);
            assert_eq!((decodes, hits), (0, 0), "{registration:?}");
            assert_eq!(index_counters(&native), (0, 0, 0, 0), "{registration:?}");
            assert!(native.geometry_device_bytes > 0, "{registration:?}");
            let mut catalog = LocalFileCatalog::new();
            catalog
                .insert_file("trip", root.join("trip.parquet"))
                .unwrap();
            catalog
                .insert_registered(FileRelation::new("zone").unwrap(), zone.clone())
                .unwrap();

            for (run, counters) in [(1, (1, 0, 0, 1)), (2, (1, 1, 0, 1))] {
                let mut result = local_q10(&mut session, &catalog);
                assert_eq!(
                    q10_result::assert_small_exact(&result.export_host().unwrap(), &expected),
                    file_rows,
                    "{registration:?}"
                );
                let (decodes, hits, native) = registered_retained(&zone);
                assert_eq!((decodes, hits), (0, run), "{registration:?}");
                assert_eq!(index_counters(&native), counters, "{registration:?}");
            }

            let mut other = local_q10(&mut session, &plain);
            q10_result::assert_small_exact(&other.export_host().unwrap(), &expected);
            let (_, _, kept) = registered_retained(&zone);
            assert_eq!(index_counters(&kept), (1, 1, 0, 1), "{registration:?}");
            assert_eq!(kept.geometry_device_bytes, native.geometry_device_bytes);
        });
    }
}

#[derive(Clone, Copy, Debug)]
enum FileChange {
    StatusChangeTime,
    ModificationTime,
    Size,
    Inode,
}

/// Change one change detector of `path` and show that it moved.
fn change_file(change: FileChange, path: &std::path::Path) {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let before = fs::metadata(path).unwrap();
    let modified = before.modified().unwrap();
    match change {
        FileChange::StatusChangeTime => {
            // The status-change clock ticks coarsely: toggle until it moves.
            while fs::metadata(path).unwrap().ctime_nsec() == before.ctime_nsec()
                && fs::metadata(path).unwrap().ctime() == before.ctime()
            {
                std::thread::sleep(std::time::Duration::from_millis(5));
                let mode = before.permissions().mode();
                fs::set_permissions(path, fs::Permissions::from_mode(mode ^ 0o100)).unwrap();
                fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
            }
        }
        FileChange::ModificationTime => {
            let file = fs::File::options().write(true).open(path).unwrap();
            file.set_modified(modified + std::time::Duration::from_secs(7))
                .unwrap();
        }
        FileChange::Size => {
            use std::io::Write;
            fs::File::options()
                .append(true)
                .open(path)
                .unwrap()
                .write_all(b"\0")
                .unwrap();
        }
        FileChange::Inode => {
            let copy = path.with_extension("copy");
            fs::copy(path, &copy).unwrap();
            fs::File::options()
                .write(true)
                .open(&copy)
                .unwrap()
                .set_modified(modified)
                .unwrap();
            fs::rename(&copy, path).unwrap();
        }
    }
    let after = fs::metadata(path).unwrap();
    let moved = match change {
        FileChange::StatusChangeTime => {
            (after.ctime(), after.ctime_nsec()) != (before.ctime(), before.ctime_nsec())
                && after.ino() == before.ino()
                && after.size() == before.size()
                && after.modified().unwrap() == modified
        }
        FileChange::ModificationTime => {
            after.modified().unwrap() != modified
                && after.ino() == before.ino()
                && after.size() == before.size()
        }
        FileChange::Size => after.size() != before.size() && after.ino() == before.ino(),
        FileChange::Inode => {
            after.ino() != before.ino()
                && after.size() == before.size()
                && after.modified().unwrap() == modified
        }
    };
    assert!(moved, "{change:?} moved only its detector");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_changed_prepared_file_fails_the_next_query_with_an_io_error() {
    let expected: serde_json::Value = serde_json::from_str(Q10_LOCAL_EXPECTED).unwrap();
    let root = q10_files();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for change in [
        FileChange::StatusChangeTime,
        FileChange::ModificationTime,
        FileChange::Size,
        FileChange::Inode,
    ] {
        let directory = std::env::temp_dir().join(format!(
            "cugeo-prepared-geometry-{}-{change:?}",
            std::process::id()
        ));
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join("zone.parquet");
        fs::copy(root.join("zone.parquet"), &path).unwrap();
        let mut session = QuerySession::new(bootstrap.clone(), 0, unlimited()).unwrap();
        let zone = session
            .prepare_geometry(&parquet(&path), "z_boundary")
            .unwrap();
        let catalog = prepared_catalog(root.join("trip.parquet"), &zone);
        let mut result = local_q10(&mut session, &catalog);
        let rows = q10_result::assert_small_exact(&result.export_host().unwrap(), &expected);

        change_file(change, &path);
        let error = session
            .execute(Q10_LOCAL_SQL, &catalog, ResultGeometryEncoding::Ewkb)
            .err()
            .expect("the query fails");
        let codes = failure_codes::codes(&error).expect("a query stage failure");
        assert_eq!(
            codes.native_status,
            Some("CUGEO_GEOMETRY_CUDF_IO_ERROR"),
            "{change:?}: {error}"
        );
        assert_eq!(
            q10_result::assert_small_exact(&result.export_host().unwrap(), &expected),
            rows
        );
        drop(zone);
        fs::remove_dir_all(&directory).unwrap();
    }
}

fn sf1_paths() -> Option<(PathBuf, PathBuf)> {
    match (
        std::env::var_os("SPATIALBENCH_TRIP_PARQUET"),
        std::env::var_os("SPATIALBENCH_ZONE_PARQUET"),
    ) {
        (Some(trip), Some(zone)) => Some((trip.into(), zone.into())),
        _ => {
            println!("SKIP: SPATIALBENCH_TRIP_PARQUET or SPATIALBENCH_ZONE_PARQUET is not set");
            None
        }
    }
}

/// Without a limit, a query that does not name a prepared object and fits
/// beside it leaves the object's idle index and geometry retained: nothing
/// is evicted before the query is sized, and the query reads its own region
/// input whole, as in a session that retains nothing. The device has room
/// for both here; [`without_a_limit_q10_reclaims_idle_state_to_read_its_zone_whole`]
/// shows the idle state counted as free.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn without_a_limit_a_query_that_fits_leaves_idle_retained_state_retained() {
    let Some((trip, zone_path)) = sf1_paths() else {
        return;
    };
    let pool = CallerDevicePool::new(64 * GIB);
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let memory = SessionMemory {
        device_memory_limit_bytes: 0,
        device_allocator: Some(pool.allocator()),
        device_reserve: None,
    };
    let mut session = QuerySession::new(bootstrap.clone(), 0, memory.clone()).unwrap();
    let first = session
        .prepare_geometry(&parquet(&zone_path), "z_boundary")
        .unwrap();
    let rows = sf1_pairs(&mut session, &prepared_catalog(trip.clone(), &first));
    let (_, _, held_info) = retained(&first);
    assert_eq!(index_counters(&held_info), (1, 0, 0, 1));

    let second = session
        .prepare_geometry(&parquet(&zone_path), "z_boundary")
        .unwrap();
    assert_eq!(
        sf1_pairs(&mut session, &prepared_catalog(trip.clone(), &second)),
        rows
    );
    assert_eq!(pool.refusals(), 0);
    let (decodes, _, kept) = retained(&first);
    assert_eq!(decodes, 1);
    assert_eq!(
        index_counters(&kept),
        (1, 0, 0, 1),
        "no allocation needed the idle index"
    );
    // A complete read of the second object's zone input materializes it; a
    // spilled (partitioned) read would not.
    let (decodes, _, _) = retained(&second);
    assert_eq!(decodes, 1, "the query read its region input whole");
    drop((first, second, session));
    assert_eq!(pool.live(), (0, 0));

    // The same query in a session that retains nothing else.
    let mut fresh = QuerySession::new(bootstrap, 0, memory).unwrap();
    let alone = fresh
        .prepare_geometry(&parquet(&zone_path), "z_boundary")
        .unwrap();
    assert_eq!(sf1_pairs(&mut fresh, &prepared_catalog(trip, &alone)), rows);
    assert_eq!(
        retained(&alone).0,
        1,
        "and so does it without retained state"
    );
    assert_eq!(pool.refusals(), 0);
    drop((alone, fresh));
    assert_eq!(pool.live(), (0, 0));
}

/// Under a limit, a query that runs out of device memory evicts the idle
/// index of a prepared object it does not name and runs again: the caller
/// pool's trace shows the refusal, then the index's blocks freed, then the
/// query completing, with no `ResourceLimit`. The pool is capped below the
/// query's peak over what the session holds by half the index.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn under_a_limit_a_query_that_fits_only_without_idle_indexes_evicts_them() {
    let Some((trip, zone_path)) = sf1_paths() else {
        return;
    };
    let pool = CallerDevicePool::new(64 * GIB);
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 48 * GIB,
            device_allocator: Some(pool.allocator()),
            device_reserve: None,
        },
    )
    .unwrap();
    let zone = session
        .prepare_geometry(&parquet(&zone_path), "z_boundary")
        .unwrap();
    let rows = sf1_pairs(&mut session, &prepared_catalog(trip.clone(), &zone));
    let (_, _, held_info) = retained(&zone);
    let index = held_info.index_device_bytes;
    assert!(index > 0);

    // The plain query's peak over what the session holds, twice.
    let plain = plain_catalog(trip.clone(), zone_path);
    let mut peak = 0;
    for _ in 0..2 {
        let lent = pool.live().0;
        pool.reset_peak();
        assert_eq!(sf1_pairs(&mut session, &plain), rows);
        peak = peak.max(pool.peak_bytes() - lent);
    }
    let (_, _, native) = retained(&zone);
    assert_eq!(
        index_counters(&native),
        (1, 0, 0, 1),
        "with a limit, queries that fit leave idle indexes retained"
    );

    let held = pool.live_blocks();
    let lent = pool.live().0;
    let mark = pool.events().len();
    pool.set_cap(Some(lent + peak - index / 2));
    let refusals = pool.refusals();
    let completed = session.execute(SF1_PAIRS_SQL, &plain, ResultGeometryEncoding::Ewkb);
    pool.set_cap(None);
    let mut completed = completed.unwrap_or_else(|error| {
        panic!("the query that fits without the idle index failed: {error:?}")
    });
    assert_eq!(pairs(&mut completed), rows);
    assert!(
        pool.refusals() > refusals,
        "the capped pool refused the first attempt"
    );
    let events = &pool.events()[mark..];
    let refused = events
        .iter()
        .position(|event| matches!(event, PoolEvent::Refuse { .. }))
        .expect("a refusal in the trace");
    let evicted = freed_of(&held, &events[refused..]);
    assert!(
        evicted >= index,
        "{evicted} bytes of the session's held blocks freed after the refusal, index {index}"
    );
    let (decodes, _, native) = retained(&zone);
    assert_eq!(decodes, 1);
    assert_eq!(index_counters(&native), (1, 0, 1, 0));
    assert_eq!(
        native.geometry_device_bytes,
        held_info.geometry_device_bytes
    );
    drop(completed);

    assert_eq!(
        sf1_pairs(&mut session, &prepared_catalog(trip, &zone)),
        rows
    );
    let (decodes, hits, native) = retained(&zone);
    assert_eq!((decodes, hits), (1, 1));
    assert_eq!(index_counters(&native), (2, 0, 1, 1));
    drop((zone, session));
    assert_eq!(pool.live(), (0, 0));
}

/// A zone held by a session: a prepared object of `zone.parquet`, or a
/// table registered from a Result of its columns.
enum HeldZone {
    Prepared(PreparedGeometry),
    Registered(RegisteredTable),
}

impl HeldZone {
    fn of(session: &mut QuerySession, zone: &std::path::Path, registered: bool) -> Self {
        if registered {
            Self::Registered(registered_zone(
                session,
                zone.to_owned(),
                ZoneRegistration::Result,
            ))
        } else {
            Self::Prepared(
                session
                    .prepare_geometry(&parquet(zone), "z_boundary")
                    .unwrap(),
            )
        }
    }

    /// `trip` read from `trip`, and `zone` from this object.
    fn catalog(&self, trip: PathBuf) -> LocalFileCatalog {
        match self {
            Self::Prepared(zone) => prepared_catalog(trip, zone),
            Self::Registered(zone) => {
                let mut catalog = LocalFileCatalog::new();
                catalog.insert_file("trip", trip).unwrap();
                catalog
                    .insert_registered(FileRelation::new("zone").unwrap(), zone.clone())
                    .unwrap();
                catalog
            }
        }
    }

    /// `catalog` with this object also named as `relation`.
    fn named_in(&self, mut catalog: LocalFileCatalog, relation: &str) -> LocalFileCatalog {
        let relation = FileRelation::new(relation).unwrap();
        match self {
            Self::Prepared(zone) => catalog.insert_prepared(relation, zone).unwrap(),
            Self::Registered(zone) => catalog.insert_registered(relation, zone.clone()).unwrap(),
        }
        catalog
    }

    /// (decodes, geometry evictions, the native record while materialized).
    fn retained(&self) -> (u64, u64, Option<CugeoGeometryCudfPreparedGeometryInfo>) {
        let info = match self {
            Self::Prepared(zone) => zone.info().unwrap().expect("the context holds the zone"),
            Self::Registered(zone) => {
                let mut columns = zone
                    .prepared_geometry()
                    .unwrap()
                    .expect("the session is open");
                assert_eq!(columns.len(), 1, "{columns:?}");
                columns.pop().unwrap().1
            }
        };
        (info.decodes, info.geometry_evictions, info.native)
    }
}

/// Runs the plain SF1 query over `trip` and `zone_path` under a pool cap
/// that it fits only once the idle geometry of `zone` is evicted, and shows
/// that it ran, returned `rows` and evicted that geometry: the capped pool
/// refused, the geometry and index blocks were freed and `zone` holds no
/// geometry. The cap is the query's peak over what the session holds, less
/// the index and half the geometry. With `named`, the query's catalog also
/// names `zone`, as a relation the query does not read.
fn evict_idle_geometry_under_a_cap(
    session: &mut QuerySession,
    pool: &CallerDevicePool,
    zone: &HeldZone,
    trip: &std::path::Path,
    zone_path: &std::path::Path,
    rows: &[(i64, i64)],
    named: bool,
) {
    let (decodes, evictions, held) = zone.retained();
    let held = held.expect("the zone holds its geometry");
    let (geometry, index) = (held.geometry_device_bytes, held.index_device_bytes);
    assert!(geometry > 0 && index > 0);

    // The plain query's peak over what the session holds, twice.
    let plain = plain_catalog(trip.to_owned(), zone_path.to_owned());
    let plain = if named {
        zone.named_in(plain, "held_zone")
    } else {
        plain
    };
    let mut peak = 0;
    for _ in 0..2 {
        let lent = pool.live().0;
        pool.reset_peak();
        assert_eq!(sf1_pairs(session, &plain), rows);
        peak = peak.max(pool.peak_bytes() - lent);
    }

    let blocks = pool.live_blocks();
    let lent = pool.live().0;
    let mark = pool.events().len();
    pool.set_cap(Some(lent + peak - index - geometry / 2));
    let refusals = pool.refusals();
    let completed = session.execute(SF1_PAIRS_SQL, &plain, ResultGeometryEncoding::Ewkb);
    pool.set_cap(None);
    let mut completed = completed.unwrap_or_else(|error| {
        panic!("the query that fits without the idle geometry failed: {error:?}")
    });
    assert_eq!(pairs(&mut completed), rows);
    assert!(
        pool.refusals() > refusals,
        "the capped pool refused the first attempt"
    );
    let events = &pool.events()[mark..];
    let refused = events
        .iter()
        .position(|event| matches!(event, PoolEvent::Refuse { .. }))
        .expect("a refusal in the trace");
    let evicted = freed_of(&blocks, &events[refused..]);
    assert!(
        evicted >= geometry + index,
        "{evicted} bytes of the session's held blocks freed after the refusal, geometry \
         {geometry}, index {index}"
    );
    let after = zone.retained();
    assert_eq!((after.0, after.1), (decodes, evictions + 1));
    assert!(after.2.is_none(), "the evicted zone holds no geometry");
}

const Q5_SQL: &str = include_str!("../fixtures/spatialbench-q5/q5.sql");
const Q5_SF1_EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q5/sf1-expected.tsv");
/// Stderr lines a [`profiled_child`] writes around the query its test grades.
const CAPPED_QUERY_BEGIN: &str = "CAPPED_QUERY_BEGIN";
const CAPPED_QUERY_END: &str = "CAPPED_QUERY_END";
/// Set in a [`profiled_child`].
const PROFILED_CHILD: &str = "CUGEO_TEST_PROFILED_CHILD";

/// The query profile records among `lines`: every line that names
/// `cugeo_geometry_cudf_query_profile` must be one.
fn profile_records<'a>(lines: impl IntoIterator<Item = &'a str>) -> Vec<serde_json::Value> {
    lines
        .into_iter()
        .filter(|line| line.contains("\"cugeo_geometry_cudf_query_profile\""))
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line)
                .unwrap_or_else(|error| panic!("unreadable profile record {line:?}: {error}"))
        })
        .collect()
}

/// Runs `test` of this binary again as a child process with
/// `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`, and returns the profile records it wrote to its
/// standard error between [`CAPPED_QUERY_BEGIN`] and [`CAPPED_QUERY_END`],
/// which must both be there, with a `select` among them; `None`, printing
/// the child's SKIP line, when it skipped. The child runs `test` with
/// [`PROFILED_CHILD`] set.
fn profiled_child(test: &str) -> Option<Vec<serde_json::Value>> {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            &format!("query_session_live::{test}"),
            "--exact",
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(PROFILED_CHILD, "1")
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "child failed: {}\n{stdout}\n{stderr}",
        output.status
    );
    if let Some(skip) = stdout
        .lines()
        .find_map(|line| line.find("SKIP:").map(|at| &line[at..]))
    {
        println!("\n{skip}");
        return None;
    }
    let lines = stderr.lines().collect::<Vec<_>>();
    let begin = lines
        .iter()
        .position(|line| *line == CAPPED_QUERY_BEGIN)
        .unwrap_or_else(|| panic!("no {CAPPED_QUERY_BEGIN} line: {stderr}"));
    let end = begin
        + lines[begin..]
            .iter()
            .position(|line| *line == CAPPED_QUERY_END)
            .unwrap_or_else(|| panic!("no {CAPPED_QUERY_END} line: {stderr}"));
    let capped = profile_records(lines[begin + 1..end].iter().copied());
    assert!(
        capped.iter().any(|value| value["stage"] == "select"),
        "the capped query's profile was captured: {stderr}"
    );
    Some(capped)
}

/// SpatialBench Q5 over SF1 `trip` and `customer` files, graded against the
/// upstream SF1 answer, with `zone` registered and named but not read.
fn sf1_q5(session: &mut QuerySession, catalog: &LocalFileCatalog) {
    let mut result = session
        .execute(Q5_SQL, catalog, ResultGeometryEncoding::Ewkb)
        .unwrap_or_else(|error| panic!("Q5 failed: {error:?}"));
    q5_result::assert_sf1(&result.export_host().unwrap(), Q5_SF1_EXPECTED_TSV);
}

/// Under a limit, Q5 beside the idle retained geometry of a registered zone,
/// with the caller's pool capped so that Q5 fits only once that geometry is
/// released, evicts the geometry when one of its allocations is refused and
/// completes in its first attempt with the SF1 answer. The cap is Q5's peak
/// over what the session holds, less the zone's index and half its geometry.
/// The query profile (`CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`, the `prepared_eviction`,
/// `reclaim_retry` and `partition_fallback` stages of
/// crates/execution/README.md) shows it: one `prepared_eviction` of
/// trigger `allocation` with one geometry, and no `reclaim_retry` or
/// `partition_fallback`, either of which would mean the attempt ran again.
/// The profile goes to the process's stderr, so the test reruns its own
/// binary as a child.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET and SPATIALBENCH_CUSTOMER_PARQUET; run tools/live_tests.py"]
fn under_a_limit_q5_beside_idle_geometry_it_does_not_fit_with_runs_once() {
    if std::env::var_os(PROFILED_CHILD).is_some() {
        q5_beside_idle_geometry_child();
        return;
    }
    let Some(capped) =
        profiled_child("under_a_limit_q5_beside_idle_geometry_it_does_not_fit_with_runs_once")
    else {
        return;
    };
    let stage = |name: &str| {
        capped
            .iter()
            .filter(|value| value["stage"] == name)
            .collect::<Vec<_>>()
    };
    assert!(stage("reclaim_retry").is_empty(), "{capped:#?}");
    assert!(stage("partition_fallback").is_empty(), "{capped:#?}");
    let evictions = stage("prepared_eviction");
    assert_eq!(evictions.len(), 1, "{capped:#?}");
    assert_eq!(evictions[0]["trigger"], "allocation", "{capped:#?}");
    assert_eq!(evictions[0]["geometries"], 1, "{capped:#?}");
}

fn q5_beside_idle_geometry_child() {
    let Some((trip, zone_path)) = sf1_paths() else {
        return;
    };
    let Some(customer) = std::env::var_os("SPATIALBENCH_CUSTOMER_PARQUET") else {
        println!("SKIP: SPATIALBENCH_CUSTOMER_PARQUET is not set");
        return;
    };
    if !sf1_eviction_fits() {
        return;
    }
    let pool = CallerDevicePool::new(64 * GIB);
    let mut session = limited_session(&pool);
    let zone = HeldZone::of(&mut session, &zone_path, true);
    sf1_pairs(&mut session, &zone.catalog(trip.clone()));
    let (decodes, evictions, held) = zone.retained();
    assert_eq!((decodes, evictions), (1, 0));
    let held = held.expect("the zone holds its geometry");
    let (geometry, index) = (held.geometry_device_bytes, held.index_device_bytes);
    assert!(geometry > 0 && index > 0);

    let mut q5 = LocalFileCatalog::new();
    q5.insert_file("trip", trip).unwrap();
    q5.insert_file("customer", PathBuf::from(customer)).unwrap();
    let q5 = zone.named_in(q5, "zone");
    // Q5's peak over what the session holds, twice; it fits beside the zone.
    let mut peak = 0;
    for _ in 0..2 {
        let lent = pool.live().0;
        pool.reset_peak();
        sf1_q5(&mut session, &q5);
        peak = peak.max(pool.peak_bytes() - lent);
    }
    assert_eq!(
        zone.retained().1,
        0,
        "uncapped, Q5 leaves the zone retained"
    );

    let lent = pool.live().0;
    pool.set_cap(Some(lent + peak - index - geometry / 2));
    let refusals = pool.refusals();
    eprintln!("{CAPPED_QUERY_BEGIN}");
    let completed = session.execute(Q5_SQL, &q5, ResultGeometryEncoding::Ewkb);
    eprintln!("{CAPPED_QUERY_END}");
    pool.set_cap(None);
    let mut completed = completed.unwrap_or_else(|error| {
        panic!("Q5, which fits without the idle geometry, failed: {error:?}")
    });
    q5_result::assert_sf1(&completed.export_host().unwrap(), Q5_SF1_EXPECTED_TSV);
    assert!(pool.refusals() > refusals, "the capped pool refused Q5");
    let (decodes, evictions, after) = zone.retained();
    assert_eq!((decodes, evictions), (1, 1));
    assert!(after.is_none(), "the evicted zone holds no geometry");
    drop((completed, q5, zone, session));
    assert_eq!(pool.live(), (0, 0));
}

const Q10_SQL: &str = include_str!("../fixtures/spatialbench-q10/q10.sql");
const Q10_SF1_EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q10/sf1-expected.tsv");

/// Without a limit, SF1 Q10 over files beside the idle retained geometry
/// and index of a prepared zone it does not read, on a device whose free
/// reading ([`DEVICE_FREE_CAP`]) is 2 GB: Q10's zone input (an estimated
/// 1.41 GB, held at twice that) fits only once the idle index is released.
/// The session counts the idle state as free when it sizes Q10, and before
/// the cugeo-geometry-cuda child decodes the zone it reclaims the shortfall, so Q10
/// reads its zone whole in its one attempt and returns the PostgreSQL rows.
/// The query profile (crates/execution/README.md) shows it: one
/// `prepared_eviction` of trigger `child`, every zone `scan_plan` in one
/// chunk, and no `reclaim_retry` or `partition_fallback`. Sized without the
/// idle state, Q10's envelopes are too small and it retries and partitions;
/// without the reclaim, its zone is read in partitions. The pool holds at
/// most 16 GiB; the test skips on a device with less free.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn without_a_limit_q10_reclaims_idle_state_to_read_its_zone_whole() {
    if std::env::var_os(PROFILED_CHILD).is_some() {
        q10_beside_idle_state_child();
        return;
    }
    let Some(profile) =
        profiled_child("without_a_limit_q10_reclaims_idle_state_to_read_its_zone_whole")
    else {
        return;
    };
    let stage = |name: &str| {
        profile
            .iter()
            .filter(|value| value["stage"] == name)
            .collect::<Vec<_>>()
    };
    assert!(stage("reclaim_retry").is_empty(), "{profile:#?}");
    assert!(stage("partition_fallback").is_empty(), "{profile:#?}");
    let evictions = stage("prepared_eviction");
    assert_eq!(evictions.len(), 1, "{profile:#?}");
    assert_eq!(evictions[0]["trigger"], "child", "{profile:#?}");
    let zone_plans = stage("scan_plan")
        .into_iter()
        .filter(|value| value["input"] == "zone")
        .collect::<Vec<_>>();
    assert!(!zone_plans.is_empty(), "{profile:#?}");
    assert!(
        zone_plans.iter().all(|value| value["chunks"] == 1),
        "{profile:#?}"
    );
}

fn q10_beside_idle_state_child() {
    const FREE: u64 = 2_000_000_000;
    let Some((trip, zone_path)) = sf1_paths() else {
        return;
    };
    if !device_free_holds(16 * GIB, "the pool can hold") {
        return;
    }
    let pool = CallerDevicePool::new(16 * GIB);
    // Its unlent slabs then count nowhere: the capped reading and the idle
    // state are all the session sizes from.
    pool.set_reports_available(false);
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: Some(pool.allocator()),
            device_reserve: None,
        },
    )
    .unwrap();
    let zone = session
        .prepare_geometry(&parquet(&zone_path), "z_boundary")
        .unwrap();
    sf1_pairs(&mut session, &prepared_catalog(trip.clone(), &zone));
    let (_, _, held) = retained(&zone);
    assert_eq!(index_counters(&held), (1, 0, 0, 1));

    let files = plain_catalog(trip, zone_path);
    let free_cap = FreeCap::set(FREE);
    eprintln!("{CAPPED_QUERY_BEGIN}");
    let q10 = session.execute(Q10_SQL, &files, ResultGeometryEncoding::Ewkb);
    eprintln!("{CAPPED_QUERY_END}");
    drop(free_cap);
    let mut q10 = q10.unwrap_or_else(|error| panic!("Q10 beside the idle state failed: {error:?}"));
    q10_result::assert_sf1(&q10.export_host().unwrap(), Q10_SF1_EXPECTED_TSV);
    let (decodes, _, native) = retained(&zone);
    assert_eq!(decodes, 1);
    assert_eq!(
        index_counters(&native),
        (1, 0, 1, 0),
        "Q10 released the idle index"
    );
    assert_eq!(native.geometry_device_bytes, held.geometry_device_bytes);
    drop((q10, zone, session));
    assert_eq!(pool.live(), (0, 0));
}

/// Whether the device has the free memory the SF1 eviction tests need:
/// a zone held while a query decodes and indexes another (a pool peak of
/// about 12.3 GB, with the memory the query takes outside the pool) does
/// not fit beside a 16 GB device's reserve. Prints a SKIP line otherwise.
fn sf1_eviction_fits() -> bool {
    device_free_holds(24 * GIB, "a held SF1 zone and a query beside it need")
}

/// Whether the device's free memory, read before any cap is set, is at
/// least `minimum` bytes, which `need` names. Prints a SKIP line otherwise.
fn device_free_holds(minimum: u64, need: &str) -> bool {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    // SAFETY: process bootstrap supplies the explicitly selected image path.
    let image = unsafe { NativeGroupedRequestRuntime::preload(&bootstrap.library) }.unwrap();
    // The reading the sessions size from: on an integrated device it counts
    // the page cache the kernel reclaims for device allocations.
    let free = image.device_free_bytes(0).unwrap();
    if free < minimum {
        // Under --nocapture libtest has begun this line with the test's name;
        // tools/live_tests.py reports a skip only for a line that starts
        // with SKIP.
        println!(
            "\nSKIP: {free} bytes free, under the {} GiB {need}",
            minimum / GIB
        );
        return false;
    }
    true
}

fn limited_session(pool: &Arc<CallerDevicePool>) -> QuerySession {
    QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 48 * GIB,
            device_allocator: Some(pool.allocator()),
            device_reserve: None,
        },
    )
    .unwrap()
}

/// Under a limit, a query that does not fit even once idle indexes are
/// evicted evicts the retained geometry of the objects it does not name and
/// runs again, before it would fall back to partitions
/// ([`evict_idle_geometry_under_a_cap`]). The next query that names the
/// object decodes its column again, from its file or its registered WKB, and
/// returns the same rows.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn under_a_limit_a_query_that_fits_only_without_idle_geometry_evicts_it() {
    let Some((trip, zone_path)) = sf1_paths() else {
        return;
    };
    if !sf1_eviction_fits() {
        return;
    }
    for registered in [false, true] {
        let pool = CallerDevicePool::new(64 * GIB);
        let mut session = limited_session(&pool);
        let zone = HeldZone::of(&mut session, &zone_path, registered);
        let rows = sf1_pairs(&mut session, &zone.catalog(trip.clone()));
        let (decodes, evictions, held) = zone.retained();
        assert_eq!((decodes, evictions), (1, 0), "registered: {registered}");
        let geometry = held.expect("the query kept the zone").geometry_device_bytes;
        evict_idle_geometry_under_a_cap(
            &mut session,
            &pool,
            &zone,
            &trip,
            &zone_path,
            &rows,
            false,
        );

        assert_eq!(sf1_pairs(&mut session, &zone.catalog(trip.clone())), rows);
        let (decodes, evictions, native) = zone.retained();
        assert_eq!(
            (decodes, evictions),
            (2, 1),
            "registered: {registered}: the next query decodes the zone again"
        );
        let native = native.expect("and keeps it");
        assert_eq!(native.geometry_device_bytes, geometry);
        drop((zone, session));
        assert_eq!(pool.live(), (0, 0));
    }
}

/// A query leases only what its plan reads: a prepared object or registered
/// table its catalog names but its SQL does not read keeps no lease, so
/// under a limit the query evicts that object's idle geometry and runs
/// ([`evict_idle_geometry_under_a_cap`]).
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn a_query_evicts_the_idle_geometry_of_a_relation_it_names_but_does_not_read() {
    let Some((trip, zone_path)) = sf1_paths() else {
        return;
    };
    if !sf1_eviction_fits() {
        return;
    }
    for registered in [false, true] {
        let pool = CallerDevicePool::new(64 * GIB);
        let mut session = limited_session(&pool);
        let zone = HeldZone::of(&mut session, &zone_path, registered);
        let rows = sf1_pairs(&mut session, &zone.catalog(trip.clone()));
        evict_idle_geometry_under_a_cap(&mut session, &pool, &zone, &trip, &zone_path, &rows, true);
        drop((zone, session));
        assert_eq!(pool.live(), (0, 0), "registered: {registered}");
    }
}

/// The zone's key and boundary, and the boundary again as `z_copy`.
const ZONE_TWO_GEOMETRIES_SQL: &str =
    "SELECT z_zonekey, z_boundary, z_boundary AS z_copy FROM zone";

/// A query leases a registered table's geometry columns one by one: under a
/// limit, a query that projects `z_boundary` evicts the idle geometry and
/// index of the same table's `z_copy`, which an earlier query decoded, and
/// keeps its own. The cap is the query's peak over what the session holds,
/// less `z_copy`'s index and half its geometry.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn a_query_evicts_the_idle_geometry_of_a_registered_column_it_does_not_read() {
    let Some((trip, zone_path)) = sf1_paths() else {
        return;
    };
    if !sf1_eviction_fits() {
        return;
    }
    let pool = CallerDevicePool::new(64 * GIB);
    let mut session = limited_session(&pool);
    let mut files = LocalFileCatalog::new();
    files.insert_file("zone", zone_path).unwrap();
    let columns = session
        .execute(
            ZONE_TWO_GEOMETRIES_SQL,
            &files,
            ResultGeometryEncoding::Ewkb,
        )
        .unwrap();
    let zone = session.register_result(&columns, &[]).unwrap();
    drop(columns);
    let mut catalog = LocalFileCatalog::new();
    catalog.insert_file("trip", trip).unwrap();
    catalog
        .insert_registered(FileRelation::new("zone").unwrap(), zone.clone())
        .unwrap();
    let copy_sql = SF1_PAIRS_SQL.replace("z.z_boundary", "z.z_copy");
    let run = |session: &mut QuerySession, sql: &str| {
        pairs(
            &mut session
                .execute(sql, &catalog, ResultGeometryEncoding::Ewkb)
                .unwrap(),
        )
    };
    let rows = run(&mut session, &copy_sql);
    assert_eq!(run(&mut session, SF1_PAIRS_SQL), rows);
    let column = |name: &str| {
        zone.prepared_geometry()
            .unwrap()
            .expect("the session is open")
            .into_iter()
            .find(|(column, _)| column == name)
            .unwrap_or_else(|| panic!("{name} is retained"))
            .1
    };
    let copy = column("z_copy");
    let held = copy.native.expect("z_copy holds its geometry");
    let (geometry, index) = (held.geometry_device_bytes, held.index_device_bytes);
    assert!(geometry > 0 && index > 0);
    assert_eq!((copy.decodes, copy.geometry_evictions), (1, 0));

    let mut peak = 0;
    for _ in 0..2 {
        let lent = pool.live().0;
        pool.reset_peak();
        assert_eq!(run(&mut session, SF1_PAIRS_SQL), rows);
        peak = peak.max(pool.peak_bytes() - lent);
    }
    let lent = pool.live().0;
    pool.set_cap(Some(lent + peak - index - geometry / 2));
    let refusals = pool.refusals();
    let completed = session.execute(SF1_PAIRS_SQL, &catalog, ResultGeometryEncoding::Ewkb);
    pool.set_cap(None);
    let mut completed = completed.unwrap_or_else(|error| {
        panic!("the query that fits without z_copy's geometry failed: {error:?}")
    });
    assert_eq!(pairs(&mut completed), rows);
    drop(completed);
    assert!(
        pool.refusals() > refusals,
        "the capped pool refused the first attempt"
    );
    let copy = column("z_copy");
    assert_eq!((copy.decodes, copy.geometry_evictions), (1, 1));
    assert!(
        copy.native.is_none(),
        "the evicted z_copy holds no geometry"
    );
    let boundary = column("z_boundary");
    assert_eq!((boundary.decodes, boundary.geometry_evictions), (1, 0));
    assert!(boundary.native.is_some(), "z_boundary keeps its geometry");
    drop((catalog, zone, session));
    assert_eq!(pool.live(), (0, 0));
}

/// A prepared object whose geometry was evicted still watches its files: a
/// change to a file after the eviction fails the next query that names the
/// object with `CUGEO_GEOMETRY_CUDF_IO_ERROR`, before anything is decoded again. The zone
/// is a private copy of the SF1 zone files.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn a_file_changed_after_its_geometry_was_evicted_fails_the_next_query_with_an_io_error() {
    let Some((trip, zone_source)) = sf1_paths() else {
        return;
    };
    let directory =
        std::env::temp_dir().join(format!("cugeo-evicted-geometry-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    // Removes the copy when the test ends, passing or not.
    struct Remove(PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _remove = Remove(directory.clone());
    let (zone_path, changed) = if zone_source.is_dir() {
        let copy = directory.join("zone");
        fs::create_dir_all(&copy).unwrap();
        let mut files = fs::read_dir(&zone_source)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "parquet")
            })
            .collect::<Vec<_>>();
        files.sort();
        assert!(!files.is_empty(), "{zone_source:?} holds Parquet files");
        for file in &files {
            fs::copy(file, copy.join(file.file_name().unwrap())).unwrap();
        }
        let changed = copy.join(files.last().unwrap().file_name().unwrap());
        (copy, changed)
    } else {
        let copy = directory.join("zone.parquet");
        fs::copy(&zone_source, &copy).unwrap();
        (copy.clone(), copy)
    };

    let pool = CallerDevicePool::new(64 * GIB);
    let mut session = limited_session(&pool);
    let zone = HeldZone::of(&mut session, &zone_path, false);
    let rows = sf1_pairs(&mut session, &zone.catalog(trip.clone()));
    evict_idle_geometry_under_a_cap(&mut session, &pool, &zone, &trip, &zone_path, &rows, false);

    change_file(FileChange::ModificationTime, &changed);
    let error = session
        .execute(
            SF1_PAIRS_SQL,
            &zone.catalog(trip.clone()),
            ResultGeometryEncoding::Ewkb,
        )
        .err()
        .expect("the query fails");
    let codes = failure_codes::codes(&error).expect("a query stage failure");
    assert_eq!(
        codes.native_status,
        Some("CUGEO_GEOMETRY_CUDF_IO_ERROR"),
        "{error}"
    );
    let (decodes, evictions, native) = zone.retained();
    assert_eq!((decodes, evictions), (1, 1), "nothing was decoded again");
    assert!(native.is_none());
    drop((zone, session));
    assert_eq!(pool.live(), (0, 0));
}

/// Under a limit, a query that names a held zone and runs out of device
/// memory never evicts what it is using: the capped pool refuses, the query
/// partitions (or fails with `ResourceLimit`), and the zone keeps its
/// geometry, with no eviction and no second decode. The pool is capped at
/// half the named query's peak over what the session holds.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn under_a_limit_a_query_that_names_a_held_zone_keeps_its_geometry() {
    let Some((trip, zone_path)) = sf1_paths() else {
        return;
    };
    for registered in [false, true] {
        let pool = CallerDevicePool::new(64 * GIB);
        let mut session = limited_session(&pool);
        let zone = HeldZone::of(&mut session, &zone_path, registered);
        let named = zone.catalog(trip.clone());
        let rows = sf1_pairs(&mut session, &named);
        let mut peak = 0;
        for _ in 0..2 {
            let lent = pool.live().0;
            pool.reset_peak();
            assert_eq!(sf1_pairs(&mut session, &named), rows);
            peak = peak.max(pool.peak_bytes() - lent);
        }
        let (decodes, evictions, held) = zone.retained();
        assert_eq!((decodes, evictions), (1, 0), "registered: {registered}");
        let geometry = held.expect("the query kept the zone").geometry_device_bytes;

        let refusals = pool.refusals();
        pool.set_cap(Some(pool.live().0 + peak / 2));
        let outcome = session.execute(SF1_PAIRS_SQL, &named, ResultGeometryEncoding::Ewkb);
        pool.set_cap(None);
        assert!(
            pool.refusals() > refusals,
            "registered: {registered}: the capped pool refused"
        );
        match outcome {
            Ok(mut completed) => assert_eq!(pairs(&mut completed), rows),
            Err(LocalFileQueryError::ResourceLimit { .. }) => {}
            Err(error) => panic!("registered: {registered}: {error:?}"),
        }
        let (decodes, evictions, native) = zone.retained();
        assert_eq!(
            (decodes, evictions),
            (1, 0),
            "registered: {registered}: the running query's zone was evicted"
        );
        assert_eq!(
            native
                .expect("the zone keeps its geometry")
                .geometry_device_bytes,
            geometry
        );
        drop((named, zone, session));
        assert_eq!(pool.live(), (0, 0));
    }
}

/// Every (trip, zone) pair of the SF1 pickups within a zone, unordered: a
/// SPATIAL_JOIN whose result streams by trip chunks.
const SF1_ALL_PAIRS_SQL: &str = "SELECT t.t_tripkey, z.z_zonekey \
     FROM trip t JOIN zone z \
     ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";

/// The (trip, zone) rows of a host result, sorted.
fn sorted_pairs(
    host: &cugeo_geometry_execution::grouped_request::GroupedHostResult,
) -> Vec<(i64, i64)> {
    let column = |index: usize| host.columns()[index].int64_values().unwrap().to_vec();
    let mut pairs = column(0).into_iter().zip(column(1)).collect::<Vec<_>>();
    pairs.sort_unstable();
    pairs
}

/// A streamed result keeps the leases of what it reads until its stream
/// ends: under a limit, a prepared zone read through `execute_chunked`, one
/// small chunk at a time, keeps its geometry while a query between two
/// chunks needs that memory. The pool is capped so that the query between
/// the chunks fits only once the zone's index and half its geometry are
/// released; it refuses, and then partitions or fails with `ResourceLimit`,
/// but evicts nothing. The chunks hold, as a bag, the rows of the same query
/// run whole. The pool holds at most 16 GiB; the test skips on a device
/// with less free.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn a_streamed_result_keeps_the_geometry_it_reads_until_its_stream_ends() {
    const CHUNK_BYTES: u64 = 8 << 20;
    let Some((trip, zone_path)) = sf1_paths() else {
        return;
    };
    if !device_free_holds(16 * GIB, "the pool can hold") {
        return;
    }
    let pool = CallerDevicePool::new(16 * GIB);
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 16 * GIB,
            device_allocator: Some(pool.allocator()),
            device_reserve: None,
        },
    )
    .unwrap();
    let zone = HeldZone::of(&mut session, &zone_path, false);
    let named = zone.catalog(trip.clone());
    let whole = sorted_pairs(
        &session
            .execute(SF1_ALL_PAIRS_SQL, &named, ResultGeometryEncoding::Ewkb)
            .unwrap()
            .export_host()
            .unwrap(),
    );
    assert!(!whole.is_empty());
    let (decodes, evictions, held) = zone.retained();
    assert_eq!((decodes, evictions), (1, 0));
    let held = held.expect("the query kept the zone");
    let (geometry, index) = (held.geometry_device_bytes, held.index_device_bytes);
    assert!(geometry > 0 && index > 0);

    let mut chunks = session
        .execute_chunked(
            SF1_ALL_PAIRS_SQL,
            &named,
            ResultGeometryEncoding::Ewkb,
            CHUNK_BYTES,
        )
        .unwrap();
    assert!(chunks.streamed());
    let mut rows = Vec::new();
    let mut read = |chunks: &mut cugeo_geometry_execution::query_cli::SessionChunks| {
        let mut chunk = chunks.read_chunk().unwrap()?;
        rows.extend(sorted_pairs(&chunk.export_host().unwrap()));
        Some(())
    };
    read(&mut chunks).expect("a first chunk");

    // The plain query's peak over what the session holds with the stream
    // open, twice.
    let plain = plain_catalog(trip, zone_path);
    let rows_alone = sf1_pairs(&mut session, &plain);
    let mut peak = 0;
    for _ in 0..2 {
        let lent = pool.live().0;
        pool.reset_peak();
        assert_eq!(sf1_pairs(&mut session, &plain), rows_alone);
        peak = peak.max(pool.peak_bytes() - lent);
    }
    let refusals = pool.refusals();
    pool.set_cap(Some(pool.live().0 + peak - index - geometry / 2));
    let between = session.execute(SF1_PAIRS_SQL, &plain, ResultGeometryEncoding::Ewkb);
    pool.set_cap(None);
    assert!(pool.refusals() > refusals, "the capped pool refused");
    match between {
        Ok(mut completed) => assert_eq!(pairs(&mut completed), rows_alone),
        Err(LocalFileQueryError::ResourceLimit { .. }) => {}
        Err(error) => panic!("the query between the chunks: {error:?}"),
    }
    let (decodes, evictions, native) = zone.retained();
    assert_eq!(
        (decodes, evictions),
        (1, 0),
        "a query between the chunks evicted the streamed zone's geometry"
    );
    assert_eq!(
        native
            .expect("the zone keeps its geometry")
            .geometry_device_bytes,
        geometry
    );

    while read(&mut chunks).is_some() {}
    rows.sort_unstable();
    assert_eq!(rows, whole, "the chunks hold the whole result's rows");
    drop((chunks, named, zone, session));
    assert_eq!(pool.live(), (0, 0));
}

/// A zone column decoded under one kind binds its retained geometry only
/// for loads under that kind: Q10 decodes the registered zone as regions
/// and keeps it, a query whose zone side is a constant subquery decodes the
/// column again under the family-discovering kind without binding it, and a
/// second Q10 binds it. Each query returns the rows it returns over the
/// files, and Q10 the PostgreSQL rows.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_registered_column_binds_its_geometry_only_under_its_decode_kind() {
    const CONSTANT_ZONE_SQL: &str = "SELECT COUNT(*) AS trips FROM trip t \
         WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), \
         (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'negative' LIMIT 1))";
    let expected: serde_json::Value = serde_json::from_str(Q10_LOCAL_EXPECTED).unwrap();
    let root = q10_files();
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        unlimited(),
    )
    .unwrap();
    let plain = plain_catalog(root.join("trip.parquet"), root.join("zone.parquet"));
    let mut constant_from_files = session
        .execute(CONSTANT_ZONE_SQL, &plain, ResultGeometryEncoding::Ewkb)
        .unwrap();
    let constant_rows = constant_from_files.export_host().unwrap();

    let zone = registered_zone(
        &mut session,
        root.join("zone.parquet"),
        ZoneRegistration::Result,
    );
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("trip", root.join("trip.parquet"))
        .unwrap();
    catalog
        .insert_registered(FileRelation::new("zone").unwrap(), zone.clone())
        .unwrap();
    let mut first = local_q10(&mut session, &catalog);
    let rows = q10_result::assert_small_exact(&first.export_host().unwrap(), &expected);
    let (decodes, hits, _) = registered_retained(&zone);
    assert_eq!((decodes, hits), (1, 0));

    let mut constant = session
        .execute(CONSTANT_ZONE_SQL, &catalog, ResultGeometryEncoding::Ewkb)
        .unwrap();
    assert_eq!(constant.export_host().unwrap(), constant_rows);
    let (decodes, hits, _) = registered_retained(&zone);
    assert_eq!(
        (decodes, hits),
        (1, 0),
        "a load under another kind binds nothing"
    );

    let mut second = local_q10(&mut session, &catalog);
    assert_eq!(
        q10_result::assert_small_exact(&second.export_host().unwrap(), &expected),
        rows
    );
    let (decodes, hits, _) = registered_retained(&zone);
    assert_eq!((decodes, hits), (1, 1));
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn native_source_export_outlives_session_and_rejects_new_work() {
    use cugeo_geometry_execution::data::arrow::{
        release_array, release_schema, ArrowArray, ArrowSchema,
    };
    use std::ffi::CStr;

    fn snapshot(
        schema: &ArrowSchema,
        array: &ArrowArray,
        output: &mut Vec<(String, i64, Vec<u8>)>,
    ) {
        // SAFETY: these independently owned CPU records came from the checked
        // native exporter and remain live throughout the traversal.
        let format = unsafe { CStr::from_ptr(schema.format.cast()) }
            .to_str()
            .unwrap();
        assert_eq!(
            array.null_count, 0,
            "the polygon fixture has no NULL geometry or coordinates"
        );
        let bytes = match format {
            "+s" => 0,
            "+L" => (array.length as usize + 1) * 8,
            "g" => array.length as usize * 8,
            other => panic!("unqualified polygon layout {other}"),
        };
        let values = if bytes == 0 {
            vec![]
        } else {
            // SAFETY: the exporter supplies the exact list/coordinate extent above.
            unsafe { std::slice::from_raw_parts((*array.buffers.add(1)).cast::<u8>(), bytes) }
                .to_vec()
        };
        output.push((format.into(), array.length, values));
        for child in 0..array.n_children as usize {
            // SAFETY: trusted schema/array child counts agree and their roots own them.
            unsafe {
                snapshot(
                    &**schema.children.add(child),
                    &**array.children.add(child),
                    output,
                )
            };
        }
    }

    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("zone", q10_files().join("zone.parquet"))
        .unwrap();
    each_memory(0, |memory, pool| {
        let mut session =
            QuerySession::new(NativeQueryBootstrap::from_process_env().unwrap(), 0, memory)
                .unwrap();
        let result = session
            .execute(ZONES, &catalog, ResultGeometryEncoding::Ewkb)
            .unwrap();
        let registered = session.register_result(&result, &[]).unwrap();
        let source = session.geometry_source(&registered, &[0]).unwrap();
        assert!(source.row_count() != 0);
        drop(registered);
        drop(result);
        let (mut schema, array) = source.export_geometry(0, true).unwrap();
        let mut array = array.unwrap();
        let mut expected = Vec::new();
        snapshot(&schema, &array, &mut expected);
        // SAFETY: this frame owns both live CPU Arrow roots.
        unsafe {
            release_array(&mut array);
            release_schema(&mut schema);
        }
        session.close();
        assert!(matches!(
            session.geometry_source(&source, &[0]),
            Err(LocalFileQueryError::SessionClosed)
        ));
        drop(session);
        let (mut schema, array) = source.export_geometry(0, true).unwrap();
        let mut array = array.unwrap();
        drop(source);
        let mut actual = Vec::new();
        snapshot(&schema, &array, &mut actual);
        assert_eq!(actual, expected);
        // SAFETY: export is independent of the released source and Session.
        unsafe {
            release_array(&mut array);
            release_schema(&mut schema);
        }
        if let Some(pool) = pool {
            assert_eq!(pool.live(), (0, 0));
        }
    });
}
