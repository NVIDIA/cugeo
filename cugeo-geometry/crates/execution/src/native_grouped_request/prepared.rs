// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A context's prepared geometry objects (the caller's
//! [`PreparedGeometry`] handles and the geometry columns of its registered
//! tables, the native `cugeo_geometry_cudf_prepared_geometry` each materializes, the
//! queries leasing them and their geometry/index eviction), and whether a
//! projected Parquet or registered load binds one.

use super::*;
use std::sync::{MutexGuard, PoisonError, Weak};

static NEXT_PREPARED_ID: AtomicU64 = AtomicU64::new(1);

/// A caller's prepared geometry object: one geometry column of one Parquet
/// file or dataset, held on one session's native context across queries.
///
/// The first query whose load of a relation mapped to it
/// ([`crate::source::LocalFileCatalog::insert_prepared`]) decodes the column
/// whole keeps that source and its decoded geometry in the context. While
/// the geometry is retained, later loads of the column under the same decode
/// kind, policy and SRID bind it without reading or decoding the column, and
/// a join over every row of it reuses the region index the context retains
/// for it. A load that reads part of the source (a row range, a row filter or
/// a row-group prune), or decodes the column under another kind, policy or
/// SRID, reads and decodes as without the object. Results are the same
/// either way.
///
/// The context keeps the object's identity and source until the handle is
/// dropped or the context goes (the session closes or replaces it). Idle
/// decoded geometry and its index may be evicted under memory pressure.
/// After geometry eviction, the next complete load decodes it again from
/// the retained source; an evicted index is prepared again on its next use.
///
/// Once a query kept the source, a change to any of its files (device,
/// inode, size, modification or status-change time) fails every later
/// query naming the object with `CUGEO_GEOMETRY_CUDF_IO_ERROR`. Dropping the handle on
/// any thread releases the retained state. Active query leases protect the
/// geometry and index they use until the query returns; a streamed result
/// holds those leases until its stream is exhausted, closed or dropped.
pub struct PreparedGeometry {
    registry: Weak<Mutex<PreparedRegistry>>,
    id: crate::source::PreparedGeometryId,
    path: PathBuf,
    column: String,
}

/// The origin of a registry entry: the Parquet file or dataset of a
/// [`PreparedGeometry`], or a registered table (by its process-unique key),
/// whose entries are made per geometry column by the loads that decode it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PreparedOrigin {
    File(PathBuf),
    Registered(u64),
}

/// A key for a registered table's registry entries, unique in the process.
pub(super) fn registered_key() -> u64 {
    NEXT_PREPARED_ID.fetch_add(1, Ordering::Relaxed)
}

/// What a context retains for a [`PreparedGeometry`] or a registered
/// table's geometry column, and its counters.
#[derive(Clone, Copy, Debug)]
pub struct PreparedGeometryInfo {
    /// Loads that decoded the column for the object: 1 once materialized,
    /// one more after each geometry eviction that a later load decoded again;
    /// 0 for a registered column kept decoded since registration.
    pub decodes: u64,
    /// Loads that bound the retained geometry instead of reading and
    /// decoding the column.
    pub geometry_hits: u64,
    /// Retained geometries released to make room for a query that needed
    /// the device memory: when one of its allocations was refused
    /// ([`ContextReclaimer`]) or an attempt ran out
    /// ([`NativeGroupedContext::evict_idle_geometry`]).
    pub geometry_evictions: u64,
    /// The record of the native object holding the decoded geometry now
    /// (`cugeo_geometry_cudf_prepared_geometry_info`); `None` before a load materialized
    /// it and after its geometry was evicted. Each decode makes a new
    /// object, with its own identity and index counters; the three counters
    /// above span them all.
    pub native: Option<crate::data::c_abi::CugeoGeometryCudfPreparedGeometryInfo>,
}

impl fmt::Debug for PreparedGeometry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedGeometry")
            .field("id", &self.id)
            .field("path", &self.path)
            .field("column", &self.column)
            .finish_non_exhaustive()
    }
}

impl PreparedGeometry {
    pub fn id(&self) -> crate::source::PreparedGeometryId {
        self.id
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn column(&self) -> &str {
        &self.column
    }

    /// The object's retained state and counters; `None` once its context is
    /// gone.
    ///
    /// # Errors
    /// Returns native prepared-object information errors; an absent context or
    /// retained entry is `Ok(None)`.
    pub fn info(&self) -> Result<Option<PreparedGeometryInfo>, NativeGroupedRequestError> {
        let Some(registry) = self.registry.upgrade() else {
            return Ok(None);
        };
        let (decodes, geometry_hits, geometry_evictions, material) = {
            let registry = lock(&registry);
            let Some(entry) = registry.entry(self.id) else {
                return Ok(None);
            };
            (
                entry.decodes,
                entry.hits,
                entry.geometry_evictions,
                entry.material.clone(),
            )
        };
        #[cfg(test)]
        info_hook::reached(self.id);
        // `material` may be the last reference once the context is gone:
        // dropping it frees through the caller's resource, whose callbacks
        // may call `info`, so no lock is held here.
        let native = material
            .map(|material| material.object.info())
            .transpose()?;
        Ok(Some(PreparedGeometryInfo {
            decodes,
            geometry_hits,
            geometry_evictions,
            native,
        }))
    }
}

impl Drop for PreparedGeometry {
    fn drop(&mut self) {
        let Some(registry) = self.registry.upgrade() else {
            return;
        };
        let removed = {
            let mut registry = lock(&registry);
            let position = registry
                .entries
                .iter()
                .position(|entry| entry.id == self.id);
            position.map(|position| registry.entries.remove(position))
        };
        drop(removed);
    }
}

/// A finished query's leases, kept while its result still executes
/// ([`NativeGroupedContext::hold_leases`]): no reclaim or eviction releases
/// the retained state of what it reads. Dropping it ends the leases.
pub struct PreparedLeaseHold {
    registry: Weak<Mutex<PreparedRegistry>>,
    stamp: u64,
}

impl PreparedLeaseHold {
    /// Hold the leases `registry`'s running query has now.
    fn of_running(registry: &Arc<Mutex<PreparedRegistry>>) -> Self {
        Self {
            registry: Arc::downgrade(registry),
            stamp: lock(registry).hold(),
        }
    }
}

impl Drop for PreparedLeaseHold {
    fn drop(&mut self) {
        if let Some(registry) = self.registry.upgrade() {
            lock(&registry).release_hold(self.stamp);
        }
    }
}

/// The retained state of each geometry column of registered table `key`
/// that the table keeps decoded or a load decoded at least once (a column
/// whose decodes all failed is not listed), the kept columns first, then by
/// column in the order loads first planned them; `None` once the context is
/// gone.
pub(super) fn registered_info(
    registry: &Weak<Mutex<PreparedRegistry>>,
    key: u64,
) -> Result<Option<Vec<(String, PreparedGeometryInfo)>>, NativeGroupedRequestError> {
    let Some(registry) = registry.upgrade() else {
        return Ok(None);
    };
    let entries = {
        let registry = lock(&registry);
        registry
            .entries
            .iter()
            .filter(|entry| {
                entry.origin == PreparedOrigin::Registered(key)
                    && (entry.decodes > 0 || entry.stored)
            })
            .map(|entry| {
                (
                    entry.column.clone(),
                    entry.decodes,
                    entry.hits,
                    entry.geometry_evictions,
                    entry.material.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    // As in `PreparedGeometry::info`, a material may be the last reference
    // once the context is gone, so its native calls and drop run unlocked.
    entries
        .into_iter()
        .map(
            |(column, decodes, geometry_hits, geometry_evictions, material)| {
                let native = material
                    .map(|material| material.object.info())
                    .transpose()?;
                Ok((
                    column,
                    PreparedGeometryInfo {
                        decodes,
                        geometry_hits,
                        geometry_evictions,
                        native,
                    },
                ))
            },
        )
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// Remove registered table `key`'s entries from `registry`, freeing what it
/// retains for them; a running query keeps what it uses until it returns,
/// and a streamed result until its stream is exhausted, closed or dropped.
pub(super) fn release_registered(registry: &Weak<Mutex<PreparedRegistry>>, key: u64) {
    let Some(registry) = registry.upgrade() else {
        return;
    };
    let removed = {
        let mut registry = lock(&registry);
        let (removed, kept) = std::mem::take(&mut registry.entries)
            .into_iter()
            .partition(|entry| entry.origin == PreparedOrigin::Registered(key));
        registry.entries = kept;
        removed
    };
    drop::<Vec<PreparedEntry>>(removed);
}

/// An ordering point in [`PreparedGeometry::info`], after it holds the
/// object's material and has unlocked the registry: the next call on one
/// object signals `reached` and waits for `resume`.
#[cfg(test)]
pub(super) mod info_hook {
    use std::sync::{mpsc, Mutex, PoisonError};

    type Parked = (
        crate::source::PreparedGeometryId,
        mpsc::Sender<()>,
        mpsc::Receiver<()>,
    );

    static PARKED: Mutex<Option<Parked>> = Mutex::new(None);

    /// Park the next `info` call on object `id`.
    pub(in crate::native_grouped_request) fn park_next(
        id: crate::source::PreparedGeometryId,
        reached: mpsc::Sender<()>,
        resume: mpsc::Receiver<()>,
    ) {
        *PARKED.lock().unwrap_or_else(PoisonError::into_inner) = Some((id, reached, resume));
    }

    pub(super) fn reached(id: crate::source::PreparedGeometryId) {
        let parked = {
            let mut parked = PARKED.lock().unwrap_or_else(PoisonError::into_inner);
            match &*parked {
                Some((parked_id, ..)) if *parked_id == id => parked.take(),
                _ => None,
            }
        };
        if let Some((_, reached, resume)) = parked {
            let _ = reached.send(());
            let _ = resume.recv();
        }
    }
}

mod reclaim;
#[cfg(test)]
mod release_tests;

#[cfg(test)]
mod lease_tests {
    use super::*;

    /// A registry whose running query leases a prepared object and a
    /// registered table's column.
    fn leasing_registry() -> PreparedRegistry {
        let object = crate::source::PreparedGeometryId(1);
        let mut registry = PreparedRegistry::default();
        registry.entries.push(PreparedEntry::new(
            object,
            PreparedOrigin::File("zone.parquet".into()),
            "z_boundary".to_owned(),
        ));
        registry.entries.push(PreparedEntry::new(
            crate::source::PreparedGeometryId(2),
            PreparedOrigin::Registered(7),
            "z_boundary".to_owned(),
        ));
        registry.running.objects.push(object);
        registry.running.columns.push((7, "z_boundary".to_owned()));
        registry
    }

    fn all_leased(registry: &Mutex<PreparedRegistry>) -> bool {
        let registry = lock(registry);
        registry.entries.iter().all(|entry| registry.leased(entry))
    }

    fn none_leased(registry: &Mutex<PreparedRegistry>) -> bool {
        let registry = lock(registry);
        !registry.entries.iter().any(|entry| registry.leased(entry))
    }

    #[test]
    fn a_lease_hold_keeps_the_leases_until_it_is_dropped() {
        let registry = Arc::new(Mutex::new(leasing_registry()));
        let hold = PreparedLeaseHold::of_running(&registry);
        lock(&registry).running = Leases::default();
        assert!(all_leased(&registry));
        drop(hold);
        assert!(none_leased(&registry));
    }

    #[test]
    fn held_leases_outlive_the_running_query_until_released() {
        let mut registry = leasing_registry();
        let stamp = registry.hold();
        registry.running = Leases::default();
        assert!(registry.entries.iter().all(|entry| registry.leased(entry)));
        registry.release_hold(stamp);
        assert!(!registry.entries.iter().any(|entry| registry.leased(entry)));
    }
}

pub(super) use reclaim::ContextReclaimer;

fn lock(registry: &Mutex<PreparedRegistry>) -> MutexGuard<'_, PreparedRegistry> {
    registry.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What one query leases: until it is planned, every object and registered
/// table its catalog names (`objects`, `tables`); once planned, the objects
/// and registered table columns its inputs read (`objects`, `columns`).
#[derive(Clone, Default)]
struct Leases {
    objects: Vec<crate::source::PreparedGeometryId>,
    tables: Vec<u64>,
    columns: Vec<(u64, String)>,
}

impl Leases {
    fn covers(&self, entry: &PreparedEntry) -> bool {
        self.objects.contains(&entry.id)
            || matches!(entry.origin, PreparedOrigin::Registered(key)
                if self.tables.contains(&key)
                    || self
                        .columns
                        .iter()
                        .any(|(table, column)| *table == key && *column == entry.column))
    }
}

/// A context's prepared geometry objects and what is leased: the running
/// query's leases, and those of earlier queries whose results still execute
/// ([`PreparedLeaseHold`]).
#[derive(Default)]
pub(super) struct PreparedRegistry {
    entries: Vec<PreparedEntry>,
    running: Leases,
    /// Held leases, each by the stamp it was held at.
    held: Vec<(u64, Leases)>,
    /// The last stamp given to an entry's use ([`PreparedEntry::last_use`]).
    clock: u64,
    /// What the device reclaimer evicted since the last query began.
    pressure: reclaim::Pressure,
}

impl PreparedRegistry {
    /// A stamp later than every one given before.
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn entry(&self, id: crate::source::PreparedGeometryId) -> Option<&PreparedEntry> {
        self.entries.iter().find(|entry| entry.id == id)
    }

    fn entry_mut(&mut self, id: crate::source::PreparedGeometryId) -> Option<&mut PreparedEntry> {
        self.entries.iter_mut().find(|entry| entry.id == id)
    }

    /// Hold the running query's leases until [`Self::release_hold`] of the
    /// stamp this returns.
    fn hold(&mut self) -> u64 {
        let stamp = self.tick();
        self.held.push((stamp, self.running.clone()));
        stamp
    }

    fn release_hold(&mut self, stamp: u64) {
        self.held.retain(|(held, _)| *held != stamp);
    }

    /// Whether the running query or a held lease covers the entry.
    fn leased(&self, entry: &PreparedEntry) -> bool {
        self.running.covers(entry) || self.held.iter().any(|(_, leases)| leases.covers(entry))
    }
}

struct PreparedEntry {
    id: crate::source::PreparedGeometryId,
    origin: PreparedOrigin,
    column: String,
    decodes: u64,
    hits: u64,
    geometry_evictions: u64,
    /// When a load last bound or materialized the entry's geometry, by the
    /// registry's clock: the device reclaimer releases the least recent
    /// first.
    last_use: u64,
    material: Option<Arc<PreparedMaterial>>,
    /// The material is the registered table's own storage of the column
    /// (`cugeo_geometry_cudf_table_get_source_geometry`), made at registration: no WKB
    /// remains to decode it again from, so it is never evicted.
    stored: bool,
    /// The Parquet source the first materialization read; kept through
    /// geometry eviction, so a later load decodes the same files again and
    /// their change detectors still apply. `None` for a registered table.
    source: Option<RetainedParquetSource>,
}

impl PreparedEntry {
    /// Whether the registry holds the only Rust reference to the entry's
    /// material and to its geometry, so that taking the material frees them:
    /// another reference (an `info` call or a load in flight) keeps them.
    fn material_unshared(&self) -> bool {
        self.material.as_ref().is_some_and(|material| {
            Arc::strong_count(material) == 1 && Arc::strong_count(&material.geometry) == 1
        })
    }

    fn new(id: crate::source::PreparedGeometryId, origin: PreparedOrigin, column: String) -> Self {
        Self {
            id,
            origin,
            column,
            decodes: 0,
            hits: 0,
            geometry_evictions: 0,
            last_use: 0,
            material: None,
            stored: false,
            source: None,
        }
    }
}

pub(super) struct PreparedDecode {
    kind: u32,
    pub(super) srid: DecodeSrid,
    policy: cugeo_geometry_plan::functions::WkbDecodePolicy,
    preserves_axes: bool,
}

/// A materialized object: the native object, and the Rust reference to the
/// canonical geometry, SDK facts and optional genuine decode provenance.
///
/// `Send` and `Sync` are derived, not asserted: every field is plain data or
/// a handle whose own impls state why it may cross threads, so a field that
/// is `Rc` or otherwise thread-affine does not compile. The registry, and so
/// a context between queries, then reaches no such state through an object.
pub(super) struct PreparedMaterial {
    object: NativePreparedGeometry,
    pub(super) geometry: Arc<NativeGeometry>,
    pub(super) info: CugeoGeometryCudaGeometryInfo,
    pub(super) report: Option<CugeoGeometryCudaCudaWkbDecodeReport>,
    pub(super) present_families: u32,
    pub(super) decode: PreparedDecode,
    pub(super) owner: CugeoGeometryCudfIdentity,
}

const _: () = {
    const fn shared_across_threads<T: Send + Sync>() {}
    shared_across_threads::<PreparedMaterial>();
    shared_across_threads::<Mutex<PreparedRegistry>>();
    shared_across_threads::<PreparedGeometry>();
};

/// A context's own reference to the Parquet source a materialized object
/// read. Rust never reads through it: it only compares the source with a
/// load's and takes a further reference for a query
/// ([`retained_source`]).
pub(super) struct RetainedParquetSource(NativeParquetSourceHandle);

impl RetainedParquetSource {
    pub(super) fn raw(&self) -> *mut CugeoGeometryCudfParquetSource {
        self.0.raw
    }
}

// SAFETY: the handle owns one reference to the source, whose retain and
// release the image counts thread-safely; this wrapper exposes only the
// pointer value, so no thread reads or changes the source through it.
unsafe impl Send for RetainedParquetSource {}
// SAFETY: as `Send`: a shared reference yields the pointer value only.
unsafe impl Sync for RetainedParquetSource {}

struct NativePreparedGeometry {
    image: Arc<LoadedImage>,
    raw: *mut crate::data::c_abi::CugeoGeometryCudfPreparedGeometry,
}

// SAFETY: the handle owns one reference to the native object, whose retain,
// release, information, source check and eviction may run on any thread
// (`cugeo_geometry_cudf_prepared_geometry` in cugeo/geometry/cudf/api.h).
unsafe impl Send for NativePreparedGeometry {}
// SAFETY: as `Send`; the object serializes its own state.
unsafe impl Sync for NativePreparedGeometry {}

impl NativePreparedGeometry {
    fn info(
        &self,
    ) -> Result<crate::data::c_abi::CugeoGeometryCudfPreparedGeometryInfo, NativeGroupedRequestError>
    {
        let mut info = crate::data::c_abi::CugeoGeometryCudfPreparedGeometryInfo {
            identity: CugeoGeometryCudfIdentity::ZERO,
            geometry_version: CugeoGeometryCudfIdentity::ZERO,
            row_count: 0,
            file_count: 0,
            geometry_device_bytes: 0,
            index_device_bytes: 0,
            index_retained: 0,
            index_leases: 0,
            index_preparations: 0,
            index_hits: 0,
            index_evictions: 0,
            ..crate::data::c_abi::CugeoGeometryCudfPreparedGeometryInfo::new()
        };
        let mut diagnostic = new_diagnostic();
        // SAFETY: the object is live and the output initialized.
        let status = unsafe {
            (self.image.symbols.prepared_geometry_get_info)(self.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_prepared_geometry_get_info",
            status,
            &diagnostic,
        )?;
        Ok(info)
    }

    fn check_source(&self) -> Result<(), NativeGroupedRequestError> {
        let mut diagnostic = new_diagnostic();
        // SAFETY: the object is live.
        let status = unsafe {
            (self.image.symbols.prepared_geometry_check_source)(self.raw, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_prepared_geometry_check_source",
            status,
            &diagnostic,
        )
    }

    fn evict_index(&self) -> Result<u64, NativeGroupedRequestError> {
        let mut evicted = 0_u64;
        let mut diagnostic = new_diagnostic();
        // SAFETY: the object and output are live.
        let status = unsafe {
            (self.image.symbols.prepared_geometry_evict_index)(
                self.raw,
                &mut evicted,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_prepared_geometry_evict_index",
            status,
            &diagnostic,
        )?;
        Ok(evicted)
    }
}

impl Drop for NativePreparedGeometry {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the created reference.
        unsafe { (self.image.symbols.prepared_geometry_release)(self.raw) };
    }
}

/// How a projected load uses a prepared geometry object for one of its
/// geometry projections.
pub(super) enum PreparedLoad {
    /// Bind the retained geometry to geometry projection `geometry`.
    Hit {
        geometry: usize,
        material: Arc<PreparedMaterial>,
    },
    /// Decode geometry projection `geometry` and keep it as the object's.
    Materialize {
        geometry: usize,
        id: crate::source::PreparedGeometryId,
    },
}

impl NativeGroupedContext {
    /// Presence in a retained native geometry column, including typed EMPTY.
    /// Reads stored registration facts only; foreign tables and columns without
    /// retained native geometry fail. NULL and zero-row columns return false.
    pub(crate) fn geometry_has_present(
        &self,
        table: &RegisteredTable,
        column: &str,
    ) -> Result<bool, NativeGroupedRequestError> {
        const OPERATION: &str = "registered geometry presence";
        NativeGroupedRequestRuntime::require_registered_context(self, table, OPERATION)?;
        lock(&self.prepared)
            .entries
            .iter()
            .find(|entry| {
                entry.stored
                    && entry.origin == PreparedOrigin::Registered(table.prepared_key())
                    && entry.column == column
            })
            .and_then(|entry| entry.material.as_ref())
            .map(|material| material.present_families != 0)
            .ok_or_else(|| NativeGroupedRequestError {
                status: Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT),
                ..NativeGroupedRequestError::contract(
                    OPERATION,
                    "column is not retained as native geometry",
                )
            })
    }

    /// Register a prepared geometry object for `column` of the Parquet
    /// source at `path`; nothing is read until a query loads it.
    pub fn prepare_geometry(&mut self, path: PathBuf, column: String) -> PreparedGeometry {
        let id =
            crate::source::PreparedGeometryId(NEXT_PREPARED_ID.fetch_add(1, Ordering::Relaxed));
        lock(&self.prepared).entries.push(PreparedEntry::new(
            id,
            PreparedOrigin::File(path.clone()),
            column.clone(),
        ));
        PreparedGeometry {
            registry: Arc::downgrade(&self.prepared),
            id,
            path,
            column,
        }
    }

    /// Lease the objects and registered tables `sources` names to the query
    /// about to run, until [`Self::lease_reads`] narrows the leases to what
    /// its plan reads: each object must be live in this context, at the path
    /// its relation maps. A materialized object's source files are checked
    /// (`cugeo_geometry_cudf_prepared_geometry_check_source`) and its source becomes the
    /// context's source for that path, so discovery and every load read it.
    ///
    /// # Errors
    /// Returns a contract error for absent/mismatched prepared objects or native
    /// stale-source/I/O failures while checking retained files.
    pub fn begin_prepared<'a>(
        &mut self,
        sources: impl Iterator<Item = &'a crate::source::BoundParquetSource>,
    ) -> Result<(), NativeGroupedRequestError> {
        let mut leased = Vec::new();
        {
            let mut registry = lock(&self.prepared);
            registry.running = Leases::default();
            registry.take_pressure();
            for source in sources {
                if let Some(table) = source.registered() {
                    registry.running.tables.push(table.prepared_key());
                }
                let Some(id) = source.prepared() else {
                    continue;
                };
                let entry = registry
                    .entry(id)
                    .filter(|entry| {
                        source
                            .path()
                            .is_some_and(|path| entry.origin == PreparedOrigin::File(path.to_owned()))
                    })
                    .ok_or_else(|| {
                        NativeGroupedRequestError::contract(
                            "lease prepared geometry",
                            format!(
                                "relation {} names prepared geometry {} that this session's context does not hold for {}",
                                source.relation(),
                                id.0,
                                source.path().map_or_else(
                                    || "a registered table".to_owned(),
                                    |path| path.display().to_string()
                                )
                            ),
                        )
                    })?;
                let PreparedOrigin::File(path) = &entry.origin else {
                    unreachable!("the filter admits only a file origin");
                };
                let source = entry
                    .source
                    .as_ref()
                    .map(|source| retained_source(&self.image, source.raw()));
                leased.push((path.clone(), entry.material.clone(), source));
                registry.running.objects.push(id);
            }
        }
        for (path, material, source) in leased {
            if let Some(material) = material {
                material.object.check_source()?;
            }
            // An evicted object's source checks its files when the load
            // reads it again.
            let Some(source) = source else {
                continue;
            };
            if !self
                .parquet_sources
                .iter()
                .any(|(opened, _)| *opened == path)
            {
                self.parquet_sources.push((path, Rc::new(source)));
            }
        }
        Ok(())
    }

    /// Narrow the running query's leases to what its planned `inputs` read:
    /// each geometry column a registered input projects, and each object a
    /// Parquet input names whose column its projection reads. Every other
    /// object and registered column becomes idle, so a reclaim may release it.
    pub(super) fn lease_reads<'a>(
        &self,
        inputs: impl Iterator<
            Item = (
                &'a crate::source::BoundParquetSource,
                &'a GroupedInputProjection,
            ),
        >,
    ) {
        let mut objects = Vec::new();
        let mut columns = Vec::new();
        let mut registry = lock(&self.prepared);
        for (source, projection) in inputs {
            let read = geometry_columns(projection);
            if let Some(table) = source.registered() {
                let key = table.prepared_key();
                columns.extend(read.iter().map(|column| (key, (*column).to_owned())));
            } else if let Some(id) = source.prepared() {
                if registry
                    .entry(id)
                    .is_some_and(|entry| read.contains(&entry.column.as_str()))
                {
                    objects.push(id);
                }
            }
        }
        registry.running.objects.retain(|id| objects.contains(id));
        registry.running.tables.clear();
        registry.running.columns = columns;
    }

    /// Keep the running query's leases past [`Self::end_prepared`] for a
    /// result that still executes after the query returns (a streamed
    /// result's chunks), until the hold is dropped.
    pub fn hold_leases(&self) -> PreparedLeaseHold {
        PreparedLeaseHold::of_running(&self.prepared)
    }

    /// End the running query's leases, and report in the query profile what
    /// the device reclaimer evicted while it ran.
    pub fn end_prepared(&mut self) {
        let pressure = {
            let mut registry = lock(&self.prepared);
            registry.running = Leases::default();
            registry.take_pressure()
        };
        if query_profile_enabled() && pressure != reclaim::Pressure::default() {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"prepared_eviction\",\"trigger\":\"allocation\",\"indexes\":{},\"geometries\":{},\"released_bytes\":{}}}",
                pressure.indexes, pressure.geometries, pressure.released_bytes
            );
        }
    }

    /// The bytes the device reclaimer could release now: the retained state
    /// of every object and registered table column no query leases.
    pub fn reclaimable_bytes(&self) -> u64 {
        reclaim::reclaimable(&self.prepared)
    }

    /// Release idle retained state in the device reclaimer's order until at
    /// least `bytes` are released or none is left, before work the
    /// cugeo-geometry-cuda child allocates (whose allocations the reclaimer is not
    /// called for), and return the bytes released. The query profile reports
    /// it as one `prepared_eviction` of trigger `child`.
    pub(super) fn reclaim_before_child_work(&self, bytes: u64) -> u64 {
        let pressure = reclaim::reclaim(&self.prepared, bytes);
        if query_profile_enabled() && pressure != reclaim::Pressure::default() {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"prepared_eviction\",\"trigger\":\"child\",\"indexes\":{},\"geometries\":{},\"released_bytes\":{}}}",
                pressure.indexes, pressure.geometries, pressure.released_bytes
            );
        }
        pressure.released_bytes
    }

    /// Evict the retained index of every object and registered table column
    /// no query leases, and return the bytes released.
    ///
    /// # Errors
    /// Propagates native index-eviction errors.
    pub fn evict_idle_prepared(&self) -> Result<u64, NativeGroupedRequestError> {
        let idle = {
            let registry = lock(&self.prepared);
            registry
                .entries
                .iter()
                .filter(|entry| !registry.leased(entry))
                .filter_map(|entry| entry.material.clone())
                .collect::<Vec<_>>()
        };
        idle.iter().try_fold(0_u64, |total, material| {
            Ok(total.saturating_add(material.object.evict_index()?))
        })
    }

    /// Release the retained geometry, with its index, of every object and
    /// registered table column no query leases and nothing else references
    /// (an `info` call or a load in flight would keep it, see
    /// [`PreparedEntry::material_unshared`]), and return the bytes released.
    /// The entry keeps its counters and, for a file, its source: the next
    /// load that reads the column whole decodes it again from that source,
    /// or from the registered table's WKB, and keeps it. A column a
    /// registered table keeps decoded has no WKB and is not released.
    ///
    /// # Errors
    /// Propagates errors while releasing idle retained geometry and indexes.
    pub fn evict_idle_geometry(&self) -> Result<u64, NativeGroupedRequestError> {
        evict_idle_geometry(&self.prepared)
    }

    /// How a load of `source` uses prepared geometry, one element per
    /// geometry projection it binds, for a `complete` load (one holding
    /// every row of its source) only: for a Parquet source read through
    /// `parquet_source`, the object the relation names; for a registered
    /// table, each of its geometry columns. A load of a row range neither
    /// binds a column's geometry nor keeps its own as the column's.
    /// Projection `i` decodes as
    /// `kinds[i]` with `srids[i]`; a retained geometry decoded otherwise is
    /// not used, and the load decodes as without it.
    pub(super) fn prepared_loads(
        &mut self,
        source: &crate::source::BoundParquetSource,
        projection: &GroupedInputProjection,
        parquet_source: Option<&NativeParquetSourceHandle>,
        complete: bool,
        kinds: &[u32],
        srids: &[DecodeSrid],
    ) -> Vec<PreparedLoad> {
        let column = |index: usize| geometry_column(projection, index);
        let mut registry = lock(&self.prepared);
        let mut loads = Vec::new();
        match (source.registered(), source.prepared(), parquet_source) {
            (Some(table), _, None) if complete => {
                if !table.prepared_in(&self.prepared) {
                    return loads;
                }
                let key = table.prepared_key();
                for index in 0..projection.geometries().len() {
                    let Some(name) = column(index) else {
                        continue;
                    };
                    let stamp = registry.tick();
                    let position = registry.entries.iter().position(|entry| {
                        entry.origin == PreparedOrigin::Registered(key) && entry.column == name
                    });
                    let entry = match position {
                        Some(position) => &mut registry.entries[position],
                        None => {
                            registry.entries.push(PreparedEntry::new(
                                crate::source::PreparedGeometryId(registered_key()),
                                PreparedOrigin::Registered(key),
                                name.to_owned(),
                            ));
                            registry.entries.last_mut().expect("just pushed")
                        }
                    };
                    entry.last_use = stamp;
                    loads.extend(entry_load(entry, index, None, kinds, srids, projection));
                }
            }
            (None, Some(id), Some(parquet_source)) if complete => {
                let stamp = registry.tick();
                let Some(entry) = registry.entry_mut(id) else {
                    return loads;
                };
                let Some(index) = (0..projection.geometries().len())
                    .find(|index| column(*index) == Some(entry.column.as_str()))
                else {
                    return loads;
                };
                entry.last_use = stamp;
                loads.extend(entry_load(
                    entry,
                    index,
                    Some(parquet_source.raw),
                    kinds,
                    srids,
                    projection,
                ));
            }
            _ => {}
        }
        loads
    }

    /// Keep `geometry`, decoded as `kind` with the SRID in `info` from a complete read
    /// of `parquet_source` or from a registered table's column, as object
    /// `id`'s, unless the object is gone or already materialized.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn materialize_prepared(
        &mut self,
        id: crate::source::PreparedGeometryId,
        parquet_source: Option<&NativeParquetSourceHandle>,
        geometry: &Arc<NativeGeometry>,
        info: &CugeoGeometryCudaGeometryInfo,
        report: Option<&CugeoGeometryCudaCudaWkbDecodeReport>,
        present_families: u32,
        kind: u32,
        srid: DecodeSrid,
        policy: cugeo_geometry_plan::functions::WkbDecodePolicy,
        preserves_axes: bool,
    ) -> Result<Option<CugeoGeometryCudfIdentity>, NativeGroupedRequestError> {
        // Native calls run unlocked: they allocate and free through the
        // caller's resource, whose callbacks may take the registry lock.
        let column = {
            let registry = lock(&self.prepared);
            match registry.entry(id) {
                Some(entry) if entry.material.is_none() => entry.column.clone(),
                _ => return Ok(None),
            }
        };
        let material = Arc::new(self.prepared_material(
            parquet_source.map(|source| (source, column.as_str())),
            geometry,
            info,
            report,
            present_families,
            PreparedDecode {
                kind,
                srid,
                policy,
                preserves_axes,
            },
        )?);
        let owner = material.owner;
        let mut source = parquet_source
            .map(|source| RetainedParquetSource(retained_source(&self.image, source.raw)));
        let unused = {
            let mut registry = lock(&self.prepared);
            let stamp = registry.tick();
            match registry.entry_mut(id) {
                Some(entry) if entry.material.is_none() => {
                    entry.decodes += 1;
                    entry.last_use = stamp;
                    entry.material = Some(material);
                    if entry.source.is_none() {
                        entry.source = source.take();
                    }
                    None
                }
                _ => Some(material),
            }
        };
        // Released unlocked, as above.
        drop(source);
        Ok(unused.is_none().then_some(owner))
    }
}

impl NativeGroupedContext {
    /// A native object over `geometry`, decoded as `kind` with the SRID in `info` and
    /// its facts; `source` names the Parquet source and column a complete
    /// read of which the geometry was decoded from.
    #[allow(clippy::too_many_arguments)]
    fn prepared_material(
        &self,
        source: Option<(&NativeParquetSourceHandle, &str)>,
        geometry: &Arc<NativeGeometry>,
        info: &CugeoGeometryCudaGeometryInfo,
        report: Option<&CugeoGeometryCudaCudaWkbDecodeReport>,
        present_families: u32,
        decode: PreparedDecode,
    ) -> Result<PreparedMaterial, NativeGroupedRequestError> {
        let mut desc = crate::data::c_abi::CugeoGeometryCudfPreparedGeometryDesc {
            geometry: geometry.raw.cast(),
            ..crate::data::c_abi::CugeoGeometryCudfPreparedGeometryDesc::new()
        };
        if let Some((source, column)) = source {
            desc.source = source.raw;
            desc.field_name = bytes(column.as_bytes());
        }
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context, geometry, source and descriptor are live for
        // this synchronous call.
        let status = unsafe {
            (self.image.symbols.prepared_geometry_create)(
                self.raw,
                &desc,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_prepared_geometry_create",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_prepared_geometry_create"));
        }
        let object = NativePreparedGeometry {
            image: Arc::clone(&self.image),
            raw,
        };
        let owner = object.info()?.identity;
        Ok(PreparedMaterial {
            object,
            geometry: Arc::clone(geometry),
            info: *info,
            report: report.copied(),
            present_families,
            decode,
            owner,
        })
    }

    /// Whether a complete load of `table` that decodes its column `column`
    /// as `kind` with `srid` binds the geometry the table keeps decoded for
    /// it, as [`Self::prepared_loads`] would. Nothing is counted or changed.
    pub(super) fn binds_stored_geometry(
        &self,
        table: &RegisteredTable,
        column: &str,
        kind: u32,
        srid: DecodeSrid,
        value_type: &ValueType,
    ) -> bool {
        let origin = PreparedOrigin::Registered(table.prepared_key());
        table.prepared_in(&self.prepared)
            && lock(&self.prepared).entries.iter().any(|entry| {
                entry.stored
                    && entry.origin == origin
                    && entry.column == column
                    && entry
                        .material
                        .as_ref()
                        .is_some_and(|material| binds(material, true, kind, srid, value_type))
            })
    }

    /// Keep column `column` of registered table `key`, which the table holds
    /// as `geometry` decoded as `kind` with `srid`, as the table's prepared
    /// geometry for that column, with no decode counted. The entry is never
    /// evicted and lives until the table's last clone is dropped.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn keep_registered_geometry(
        &self,
        key: u64,
        column: String,
        geometry: &Arc<NativeGeometry>,
        info: &CugeoGeometryCudaGeometryInfo,
        report: Option<&CugeoGeometryCudaCudaWkbDecodeReport>,
        present_families: u32,
        kind: u32,
        srid: i32,
    ) -> Result<(), NativeGroupedRequestError> {
        // Native calls run unlocked, as in `materialize_prepared`.
        let material = Arc::new(self.prepared_material(
            None,
            geometry,
            info,
            report,
            present_families,
            PreparedDecode {
                kind,
                srid: DecodeSrid::Declared(srid),
                policy: cugeo_geometry_plan::functions::WkbDecodePolicy::Unary,
                preserves_axes: true,
            },
        )?);
        let mut entry = PreparedEntry::new(
            crate::source::PreparedGeometryId(registered_key()),
            PreparedOrigin::Registered(key),
            column,
        );
        entry.material = Some(material);
        entry.stored = true;
        let mut registry = lock(&self.prepared);
        entry.last_use = registry.tick();
        registry.entries.push(entry);
        Ok(())
    }
}

/// How a load uses `entry` for geometry projection `geometry`, decoded as
/// `kinds[geometry]` with `srids[geometry]` from `source` (none for a
/// registered table): materialize an unmaterialized entry, bind a retained
/// geometry of the same source, kind, SRID and decode policy, or neither.
/// A column a registered table keeps decoded, as `CUGEO_GEOMETRY_CUDA_ANY`, also binds for the kind
/// of its layout (`CUGEO_GEOMETRY_CUDA_POINT` or `CUGEO_GEOMETRY_CUDA_REGION`), which a decode as that
/// kind lays out the same way.
fn entry_load(
    entry: &mut PreparedEntry,
    geometry: usize,
    source: Option<*mut CugeoGeometryCudfParquetSource>,
    kinds: &[u32],
    srids: &[DecodeSrid],
    projection: &GroupedInputProjection,
) -> Option<PreparedLoad> {
    match &entry.material {
        None => Some(PreparedLoad::Materialize {
            geometry,
            id: entry.id,
        }),
        Some(material)
            if entry.source.as_ref().map(RetainedParquetSource::raw) == source
                && binds(
                    material,
                    entry.stored,
                    kinds[geometry],
                    srids[geometry],
                    projection.geometries()[geometry].value_type(),
                )
                && material.decode.policy == projection.geometries()[geometry].policy()
                && (entry.stored
                    || material.decode.preserves_axes
                        == projection.geometries()[geometry].preserves_geography_axes()) =>
        {
            entry.hits += 1;
            Some(PreparedLoad::Hit {
                geometry,
                material: Arc::clone(material),
            })
        }
        Some(_) => None,
    }
}

/// Whether `material` (the registered table's own storage when `stored`)
/// binds a load decoding as `kind` under `srid`. Recorded geometry carries
/// its observed label; a declared load with that label has the same values.
/// A records-labeled load binds declared geometry only at SRID zero.
fn binds(
    material: &PreparedMaterial,
    stored: bool,
    kind: u32,
    srid: DecodeSrid,
    value_type: &ValueType,
) -> bool {
    (material.decode.kind == kind || (stored && material.info.kind == kind))
        && geometry_label_mode_matches(value_type, &material.info.identity)
        && match srid {
            DecodeSrid::Declared(srid) => material.info.identity.srid == srid,
            DecodeSrid::Records => {
                material.decode.srid == DecodeSrid::Records || material.info.identity.srid == 0
            }
        }
}

/// [`NativeGroupedContext::evict_idle_geometry`] over `registry`.
fn evict_idle_geometry(
    registry: &Mutex<PreparedRegistry>,
) -> Result<u64, NativeGroupedRequestError> {
    let evicted = {
        let mut registry = lock(registry);
        let idle = registry
            .entries
            .iter()
            .map(|entry| !entry.stored && !registry.leased(entry) && entry.material_unshared())
            .collect::<Vec<_>>();
        registry
            .entries
            .iter_mut()
            .zip(idle)
            .filter(|(_, idle)| *idle)
            .filter_map(|(entry, _)| {
                let material = entry.material.take()?;
                entry.geometry_evictions += 1;
                Some(material)
            })
            .collect::<Vec<_>>()
    };
    // Native calls and frees run unlocked, as in `materialize_prepared`.
    let released = evicted.iter().try_fold(0_u64, |total, material| {
        let info = material.object.info()?;
        Ok::<_, NativeGroupedRequestError>(
            total
                .saturating_add(info.geometry_device_bytes)
                .saturating_add(info.index_device_bytes),
        )
    })?;
    drop(evicted);
    Ok(released)
}

/// The name of the field geometry projection `index` of `projection` binds.
fn geometry_column(projection: &GroupedInputProjection, index: usize) -> Option<&str> {
    let field = projection.geometries()[index].field();
    projection
        .fields()
        .iter()
        .find(|candidate| candidate.id == field)
        .map(|field| field.name.as_str())
}

/// The names of the fields `projection`'s geometry projections bind.
fn geometry_columns(projection: &GroupedInputProjection) -> Vec<&str> {
    (0..projection.geometries().len())
        .filter_map(|index| geometry_column(projection, index))
        .collect()
}

/// A new Rust reference to the live source `raw`.
fn retained_source(
    image: &Arc<LoadedImage>,
    raw: *mut CugeoGeometryCudfParquetSource,
) -> NativeParquetSourceHandle {
    // SAFETY: `raw` is a live source of this image; the handle owns the new
    // reference.
    unsafe { (image.symbols.parquet_source_retain)(raw) };
    NativeParquetSourceHandle {
        image: Arc::clone(image),
        raw,
    }
}

impl NativeGroupedRequestRuntime {
    /// Release state the context retains for later queries that the running
    /// query does not use, one tier per call: the retained index of every
    /// prepared geometry object and registered table column it does not
    /// lease (what its plan reads, [`NativeGroupedContext::lease_reads`]), or,
    /// when no such index was released, their retained geometry. Returns the
    /// bytes released; 0 when nothing was left to release.
    pub(super) fn reclaim_retained(
        &self,
        context: &mut NativeGroupedContext,
    ) -> Result<u64, NativeGroupedRequestError> {
        let (released, tier) = match context.evict_idle_prepared()? {
            0 => (context.evict_idle_geometry()?, "geometry"),
            released => (released, "index"),
        };
        if query_profile_enabled() && released != 0 {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"prepared_eviction\",\"trigger\":\"attempt\",\"tier\":\"{tier}\",\"released_bytes\":{released}}}"
            );
        }
        Ok(released)
    }
}
