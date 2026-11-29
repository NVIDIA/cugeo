// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `PreparedGeometry::info` call that ends holding the last reference to
//! its object's material, because the context closed while it ran, frees
//! that state through the caller's resource with no lock held: the
//! resource's `deallocate` calls `info` on the same object again, which
//! returns `None` for the removed entry. The call is parked at
//! [`super::info_hook`] while the session closes, so the order is fixed.
//! The Q10 rows are checked against the PostgreSQL fixture.
//!
//! Retained geometry whose material another reference holds is not
//! released: while an `info` call holds the material, the device reclaimer
//! counts and releases only the object's index, and `evict_idle_geometry`
//! releases nothing, since that reference would keep the geometry's device
//! bytes; once the call returns, the geometry is released. The call is
//! parked before the release order is read, and, separately, after it is
//! read but before the geometry is taken: from the caller resource's
//! `deallocate` of the evicted index.

#[allow(dead_code)] // Only the Q10 assertions.
#[path = "../../../tests/support/spatialbench_q10_result.rs"]
mod q10_result;

use super::{evict_idle_geometry, info_hook, reclaim, PreparedRegistry};
use crate::native_grouped_request::tests::caller_device_pool::CallerDevicePool;
use crate::{
    data::c_abi::CugeoGeometryCudfPreparedGeometryInfo,
    file_query::ResultGeometryEncoding,
    native_grouped_request::{CallerDeviceAllocator, DeviceMemoryResource, PreparedGeometry},
    query_cli::{NativeQueryBootstrap, QuerySession, SessionMemory},
    source::{FileRelation, FileSource, LocalFileCatalog},
};
use std::{
    ffi::c_void,
    path::PathBuf,
    ptr::NonNull,
    sync::{mpsc, Arc, Mutex},
    thread::{self, JoinHandle, ThreadId},
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(60);

/// A caller's pool whose `deallocate`, while `prepared` is set, calls
/// `info` on that object after each free and records the calling thread
/// and whether `info` returned `Ok(None)`.
struct Observing {
    pool: Arc<CallerDevicePool>,
    prepared: Mutex<Option<Arc<PreparedGeometry>>>,
    calls: Mutex<Vec<(ThreadId, bool)>>,
}

impl DeviceMemoryResource for Observing {
    fn allocate(&self, bytes: u64, alignment: u64, stream: usize) -> Option<NonNull<c_void>> {
        self.pool.allocate(bytes, alignment, stream)
    }

    fn deallocate(&self, pointer: NonNull<c_void>, bytes: u64, alignment: u64, stream: usize) {
        self.pool.deallocate(pointer, bytes, alignment, stream);
        let prepared = self.prepared.lock().unwrap().clone();
        if let Some(prepared) = prepared {
            let removed = matches!(prepared.info(), Ok(None));
            self.calls
                .lock()
                .unwrap()
                .push((thread::current().id(), removed));
        }
    }

    fn available_bytes(&self) -> Option<u64> {
        self.pool.available_bytes()
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn info_holding_the_last_material_reference_frees_it_with_no_lock_held() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spatialbench-q10-local-files");
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("q10-expected.json")).unwrap())
            .unwrap();
    let pool = CallerDevicePool::new(16 << 30);
    let resource = Arc::new(Observing {
        pool: Arc::clone(&pool),
        prepared: Mutex::default(),
        calls: Mutex::default(),
    });
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: Some(CallerDeviceAllocator::new(
                Arc::clone(&resource) as Arc<dyn DeviceMemoryResource>
            )),
            device_reserve: None,
        },
    )
    .unwrap();
    let zone = Arc::new(
        session
            .prepare_geometry(
                &FileSource {
                    path: root.join("zone.parquet"),
                    format: None,
                    options: serde_json::Map::new(),
                },
                "z_boundary",
            )
            .unwrap(),
    );
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("trip", root.join("trip.parquet"))
        .unwrap();
    catalog
        .insert_prepared(FileRelation::new("zone").unwrap(), &zone)
        .unwrap();
    let sql = std::fs::read_to_string(root.join("q10.sql")).unwrap();
    let mut result = session
        .execute(&sql, &catalog, ResultGeometryEncoding::Ewkb)
        .unwrap();
    q10_result::assert_small_exact(&result.export_host().unwrap(), &expected);
    drop(result);
    let held = zone
        .info()
        .unwrap()
        .unwrap()
        .native
        .expect("the query kept the zone");
    assert!(held.geometry_device_bytes > 0 && held.index_retained != 0);

    *resource.prepared.lock().unwrap() = Some(Arc::clone(&zone));
    let (reached, parked) = mpsc::channel();
    let (resume, resumed) = mpsc::channel();
    info_hook::park_next(zone.id(), reached, resumed);
    let (done, finished) = mpsc::channel();
    let reader = {
        let zone = Arc::clone(&zone);
        thread::spawn(move || {
            let read = zone.info().map(|info| info.is_some());
            let _ = done.send((thread::current().id(), read));
        })
    };
    parked
        .recv_timeout(WAIT)
        .expect("info reached its ordering point");
    // The context goes; the parked call's clone is the material's last
    // reference.
    session.close();
    drop(session);
    resume.send(()).unwrap();
    let (reader_thread, read) = match finished.recv_timeout(WAIT) {
        Ok(finished) => finished,
        Err(mpsc::RecvTimeoutError::Timeout) => {
            // The reader is blocked holding a lock that dropping these takes.
            std::mem::forget((zone, resource, pool));
            panic!("info blocked while freeing the last reference to its material");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let panic = reader
                .join()
                .expect_err("the reader sends before it returns");
            std::panic::resume_unwind(panic);
        }
    };
    reader.join().unwrap();
    assert!(
        read.unwrap(),
        "the parked call read the entry before the close"
    );

    let calls = std::mem::take(&mut *resource.calls.lock().unwrap());
    let on_reader = calls
        .iter()
        .filter(|(thread, _)| *thread == reader_thread)
        .collect::<Vec<_>>();
    assert!(
        !on_reader.is_empty(),
        "the parked call freed the material's state through the resource"
    );
    assert!(
        on_reader.iter().all(|(_, removed)| *removed),
        "info on the removed entry is None: {calls:?}"
    );
    *resource.prepared.lock().unwrap() = None;
    drop(zone);
    drop(resource);
    assert_eq!(pool.live(), (0, 0), "the caller's pool got every byte back");
}

type OnFree = Box<dyn FnOnce() + Send>;

/// A caller's pool that runs `on_free`, once, after the next block it frees.
struct Hooked {
    pool: Arc<CallerDevicePool>,
    on_free: Mutex<Option<OnFree>>,
}

impl DeviceMemoryResource for Hooked {
    fn allocate(&self, bytes: u64, alignment: u64, stream: usize) -> Option<NonNull<c_void>> {
        self.pool.allocate(bytes, alignment, stream)
    }

    fn deallocate(&self, pointer: NonNull<c_void>, bytes: u64, alignment: u64, stream: usize) {
        self.pool.deallocate(pointer, bytes, alignment, stream);
        let on_free = self.on_free.lock().unwrap().take();
        if let Some(on_free) = on_free {
            on_free();
        }
    }

    fn available_bytes(&self) -> Option<u64> {
        self.pool.available_bytes()
    }
}

/// An `info` call on `zone`, on its own thread, parked once it holds the
/// object's material; resume it through the returned sender.
fn parked_info(zone: &Arc<PreparedGeometry>) -> (mpsc::Sender<()>, JoinHandle<()>) {
    let (reached, parked) = mpsc::channel();
    let (resume, resumed) = mpsc::channel();
    info_hook::park_next(zone.id(), reached, resumed);
    let reader = {
        let zone = Arc::clone(zone);
        thread::spawn(move || {
            assert!(
                zone.info().unwrap().is_some(),
                "the parked call read the entry"
            );
        })
    };
    parked
        .recv_timeout(WAIT)
        .expect("info reached its ordering point");
    (resume, reader)
}

/// (decodes, geometry evictions, the native record while materialized).
fn retained(zone: &PreparedGeometry) -> (u64, u64, Option<CugeoGeometryCudfPreparedGeometryInfo>) {
    let info = zone.info().unwrap().expect("the context holds the zone");
    (info.decodes, info.geometry_evictions, info.native)
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geometry_another_reference_holds_is_not_counted_or_released() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spatialbench-q10-local-files");
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("q10-expected.json")).unwrap())
            .unwrap();
    let pool = CallerDevicePool::new(16 << 30);
    let resource = Arc::new(Hooked {
        pool: Arc::clone(&pool),
        on_free: Mutex::default(),
    });
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: Some(CallerDeviceAllocator::new(
                Arc::clone(&resource) as Arc<dyn DeviceMemoryResource>
            )),
            device_reserve: None,
        },
    )
    .unwrap();
    let zone = Arc::new(
        session
            .prepare_geometry(
                &FileSource {
                    path: root.join("zone.parquet"),
                    format: None,
                    options: serde_json::Map::new(),
                },
                "z_boundary",
            )
            .unwrap(),
    );
    let registry = zone.registry.upgrade().expect("the session is open");
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("trip", root.join("trip.parquet"))
        .unwrap();
    catalog
        .insert_prepared(FileRelation::new("zone").unwrap(), &zone)
        .unwrap();
    let sql = std::fs::read_to_string(root.join("q10.sql")).unwrap();
    let q10 = |session: &mut QuerySession| {
        let mut result = session
            .execute(&sql, &catalog, ResultGeometryEncoding::Ewkb)
            .unwrap();
        q10_result::assert_small_exact(&result.export_host().unwrap(), &expected);
    };
    let held = |registry: &Mutex<PreparedRegistry>, zone: &PreparedGeometry| {
        let (_, _, native) = retained(zone);
        let native = native.expect("the zone holds its geometry");
        assert!(native.geometry_device_bytes > 0 && native.index_retained != 0);
        assert_eq!(
            reclaim::reclaimable(registry),
            native.geometry_device_bytes + native.index_device_bytes,
            "an idle zone nothing else references is reclaimable whole"
        );
        native
    };

    // Parked before the release order is read.
    q10(&mut session);
    let native = held(&registry, &zone);
    let (resume, reader) = parked_info(&zone);
    assert_eq!(
        reclaim::reclaimable(&registry),
        native.index_device_bytes,
        "geometry an info call holds is not reclaimable"
    );
    let pressure = reclaim::reclaim(&registry, u64::MAX);
    assert_eq!(
        (
            pressure.indexes,
            pressure.geometries,
            pressure.released_bytes
        ),
        (1, 0, native.index_device_bytes),
        "the reclaimer releases only the index of geometry an info call holds"
    );
    assert_eq!(
        evict_idle_geometry(&registry).unwrap(),
        0,
        "evict_idle_geometry releases no geometry an info call holds"
    );
    resume.send(()).unwrap();
    reader.join().unwrap();
    let (decodes, evictions, kept) = retained(&zone);
    assert_eq!((decodes, evictions), (1, 0));
    let kept = kept.expect("the zone kept its geometry");
    assert_eq!(kept.geometry_device_bytes, native.geometry_device_bytes);
    assert_eq!(
        evict_idle_geometry(&registry).unwrap(),
        native.geometry_device_bytes,
        "once the call returns, the geometry is released"
    );
    let (_, evictions, gone) = retained(&zone);
    assert_eq!(evictions, 1);
    assert!(gone.is_none());

    // Parked after the order is read, before the geometry is taken: the
    // index the reclaimer releases first is freed through the resource.
    q10(&mut session);
    let native = held(&registry, &zone);
    let (started, start) = mpsc::channel();
    *resource.on_free.lock().unwrap() = Some(Box::new({
        let zone = Arc::clone(&zone);
        move || {
            let _ = started.send(parked_info(&zone));
        }
    }));
    let pressure = reclaim::reclaim(&registry, u64::MAX);
    let (resume, reader) = start
        .try_recv()
        .expect("evicting the index freed a block through the resource");
    assert_eq!(
        (
            pressure.indexes,
            pressure.geometries,
            pressure.released_bytes
        ),
        (1, 0, native.index_device_bytes),
        "geometry an info call took after the order was read is not released"
    );
    resume.send(()).unwrap();
    reader.join().unwrap();
    let (decodes, evictions, kept) = retained(&zone);
    assert_eq!((decodes, evictions), (2, 1));
    assert!(kept.is_some(), "the zone kept its geometry");
    let pressure = reclaim::reclaim(&registry, u64::MAX);
    assert_eq!(
        (pressure.geometries, pressure.released_bytes),
        (1, native.geometry_device_bytes),
        "once the call returns, the reclaimer releases the geometry"
    );

    drop(registry);
    drop(session);
    drop(zone);
    drop(resource);
    assert_eq!(pool.live(), (0, 0), "the caller's pool got every byte back");
}
