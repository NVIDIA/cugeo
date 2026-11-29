// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Arrow sources and results registered as source tables of a native
//! context (`cugeo_geometry_cudf_table_import_arrow`, and batch by batch
//! `cugeo_geometry_cudf_table_import_arrow_begin`), the producer records a registration
//! borrows, and the column selection a query reads from one.
//!
//! The caller supplies producer records or pulls batches.

use super::*;
use crate::contain_panic;
use crate::data::arrow::{release_device_array, release_schema, ArrowDeviceArray, ArrowSchema};
use crate::data::c_abi::{
    CugeoGeometryCudfArrowGeometryDeclaration, CugeoGeometryCudfArrowImport,
    CugeoGeometryCudfArrowImportBeginDesc, CugeoGeometryCudfArrowTableImportDesc,
    CugeoGeometryCudfExternalOwnerDesc, CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB,
    CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB, CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY,
    CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT,
};

/// One Arrow producer's records: a struct schema and its record batches, CPU
/// or CUDA. The value owns them and runs each release exactly once, when it
/// is dropped, on whatever thread drops it.
pub struct ArrowProducerRecords {
    pub(super) schema: ArrowSchema,
    pub(super) batches: Vec<ArrowDeviceArray>,
}

// SAFETY: Arrow C Data and Device records may be released from any thread,
// and the value is never shared; it only moves to the thread that drops it.
unsafe impl Send for ArrowProducerRecords {}

impl ArrowProducerRecords {
    /// Take ownership of `schema` and `batches`.
    ///
    /// # Safety
    ///
    /// Each record is live (or released) and moved out of its producer: no
    /// one else releases it, and its buffers stay valid until its release.
    pub unsafe fn new(schema: ArrowSchema, batches: Vec<ArrowDeviceArray>) -> Self {
        Self { schema, batches }
    }
}

impl Drop for ArrowProducerRecords {
    fn drop(&mut self) {
        for batch in &mut self.batches {
            // SAFETY: this value owns the batch; a released one is a no-op.
            unsafe { release_device_array(batch) };
        }
        // SAFETY: as above.
        unsafe { release_schema(&mut self.schema) };
    }
}

/// One Arrow record batch moved out of its producer, released when dropped
/// unless taken.
struct ProducerBatch(ArrowDeviceArray);

impl ProducerBatch {
    fn is_cuda(&self) -> bool {
        self.0.device_type == crate::data::arrow::ARROW_DEVICE_CUDA
    }

    fn take(mut self) -> ArrowDeviceArray {
        std::mem::take(&mut self.0)
    }
}

impl Drop for ProducerBatch {
    fn drop(&mut self) {
        // SAFETY: this value owns the batch; a taken or released one is a no-op.
        unsafe { release_device_array(&mut self.0) };
    }
}

/// The failure of a registration whose batches a producer hands over one at
/// a time ([`NativeGroupedRequestRuntime::register_arrow_batches`]): the
/// producer's own, after which no batch was pulled, or the registration's.
#[derive(Debug)]
pub enum ArrowBatchesError<P, R> {
    Producer(P),
    Registration(R),
}

/// An Arrow source registered batch by batch
/// (`cugeo_geometry_cudf_table_import_arrow_begin`): each appended batch is normalized
/// into device storage the import owns, which counts toward the context's
/// input envelope, and is released before [`Self::append`] returns. It owns
/// its schema, which the native import borrows. Dropping it unfinished frees
/// everything it holds.
pub struct ArrowSourceImport {
    image: Arc<LoadedImage>,
    raw: *mut CugeoGeometryCudfArrowImport,
    context_identity: CugeoGeometryCudfIdentity,
    device_ordinal: i32,
    cuda_context: usize,
    schema: Box<ArrowSchema>,
}

impl Drop for ArrowSourceImport {
    fn drop(&mut self) {
        // SAFETY: this value owns the import; the schema it borrows outlives it.
        unsafe { (self.image.symbols.arrow_import_release)(self.raw) };
        // SAFETY: this value owns the schema, which nothing borrows any more.
        unsafe { release_schema(&mut self.schema) };
    }
}

impl ArrowSourceImport {
    /// Normalize `batch`, a record batch of the import's schema moved out of
    /// its producer, and release it, on success or failure. A failure ends
    /// the import: every later append and the finish fail with it.
    ///
    /// # Errors
    /// Returns the native import error for schema, buffer, context, decode or
    /// resource failure; releases the supplied batch on either outcome.
    pub fn append(&mut self, batch: ArrowDeviceArray) -> Result<(), NativeGroupedRequestError> {
        const OPERATION: &str = "cugeo_geometry_cudf_table_import_arrow_append";
        let batch = ProducerBatch(batch);
        let access = batch_access(self.device_ordinal, self.cuda_context, &batch.0);
        let mut diagnostic = new_diagnostic();
        // SAFETY: the import, the batch and the access are live for the
        // blocking call, which reads the batch only while it runs.
        let status = unsafe {
            (self.image.symbols.table_import_arrow_append)(
                self.raw,
                ptr::from_ref(&batch.0).cast(),
                &access,
                &mut diagnostic,
            )
        };
        drop(batch);
        check_status(OPERATION, status, &diagnostic)
    }
}

/// The CUDA access of `batch` for a context on `device_ordinal` and
/// `cuda_context`: its sync event, or ready.
fn batch_access(
    device_ordinal: i32,
    cuda_context: usize,
    batch: &ArrowDeviceArray,
) -> CugeoGeometryCudfCudaAccess {
    let event = if batch.device_type == crate::data::arrow::ARROW_DEVICE_CUDA
        && !batch.sync_event.is_null()
    {
        // SAFETY: a CUDA batch's non-null sync_event points at its
        // producer's cudaEvent_t, live with the batch.
        unsafe { *batch.sync_event.cast::<usize>() }
    } else {
        0
    };
    CugeoGeometryCudfCudaAccess {
        device_ordinal,
        producer_kind: if event == 0 {
            CUGEO_GEOMETRY_CUDF_PRODUCER_READY
        } else {
            CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT
        },
        cuda_context,
        producer_handle: event,
        ..CugeoGeometryCudfCudaAccess::new()
    }
}

/// The native declarations of `geometries`; their names borrow `geometries`.
fn declarations(
    geometries: &[ArrowGeometryColumn],
) -> Vec<CugeoGeometryCudfArrowGeometryDeclaration> {
    geometries
        .iter()
        .map(|column| CugeoGeometryCudfArrowGeometryDeclaration {
            column_name: bytes(column.name.as_bytes()),
            encoding: match column.encoding {
                ArrowGeometryEncoding::Wkb => CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB,
                ArrowGeometryEncoding::Ewkb => CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB,
            },
            ..CugeoGeometryCudfArrowGeometryDeclaration::new()
        })
        .collect()
}

/// How a column named as geometry encodes its binary values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrowGeometryEncoding {
    /// ISO WKB.
    Wkb,
    /// EWKB, whose rows may carry an SRID.
    Ewkb,
}

/// What loads of a registered table's projected columns allocate on the
/// device (`registered_load_bytes`). A borrowed column counts nothing: a
/// selection shares the registration's storage. A geometry column read as
/// WKB counts its decode: at least [`DECODED_POINT_BYTES`] a row, or its WKB
/// bytes less a [`WKB_HEADER_BYTES`] header a row (the coordinates and counts
/// left decode to coordinates and offsets no wider). A column the table keeps
/// decoded counts the WKB a selection exports for it and that WKB's decode,
/// except where a complete load binds the kept geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RegisteredLoadBytes {
    /// Every row, loaded in row ranges.
    pub(super) range: u64,
    /// Every row, in one complete load.
    pub(super) complete: u64,
}

/// Upper bound for blocking WKB export. WKB storage retains nested headers
/// and all axes in its payload bound; root SRID insertion adds at most four
/// bytes per row. Normalized XY storage uses row, part, ring and vertex counts.
pub(super) fn exported_wkb_bound(info: &CugeoGeometryCudaGeometryInfo) -> u64 {
    if info.kind == CUGEO_GEOMETRY_CUDA_WKB {
        return info
            .wkb_payload_bytes
            .saturating_add(4_u64.saturating_mul(info.rows));
    }
    const COUNT_BYTES: u64 = 4;
    let point = WKB_HEADER_BYTES + DECODED_POINT_BYTES;
    if info.kind == CUGEO_GEOMETRY_CUDA_POINT {
        return point.saturating_mul(info.rows);
    }
    point
        .saturating_mul(info.rows.saturating_add(info.parts))
        .saturating_add(COUNT_BYTES.saturating_mul(info.rings))
        .saturating_add(DECODED_POINT_BYTES.saturating_mul(info.vertices))
}

/// A binary column registered as geometry by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrowGeometryColumn {
    pub name: String,
    pub encoding: ArrowGeometryEncoding,
}

/// A source table registered in one native context: an Arrow source or an
/// earlier result, normalized to the canonical column layouts. It is
/// immutable, holds its own table and row-domain identities, and keeps its
/// device storage (and any producer buffers it borrows) until the last clone
/// is dropped. Queries of the context that registered it read it; any other
/// context refuses it with `CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH`. Clones compare equal.
///
/// It is also a prepared geometry object of that context. A planar XY
/// native GeoArrow column is kept decoded from registration, with no WKB
/// (`cugeo_geometry_cudf_table_import_arrow`), and is never evicted. For any other
/// geometry column the first load that decodes it keeps the decoded geometry
/// in the context under the table's identity. While that geometry is
/// retained, later loads under the same decode kind and SRID bind it instead
/// of decoding the WKB again; a join over every row of that column, in table
/// order, reuses the region index the context retains for it. Results are the
/// same either way.
///
/// Retained decoded geometry and indexes count toward the context's device
/// memory and are listed by [`Self::prepared_geometry`]. Idle indexes and
/// geometry rebuildable from the table's WKB may be evicted under memory
/// pressure and rebuilt on their next use. Eviction preserves the table's
/// identity and source storage. Dropping the last clone or the context
/// releases retained prepared state; active query leases protect what they
/// use until the query returns, and a streamed result holds those leases
/// until its stream is exhausted, closed or dropped.
///
/// Nothing detects writes to borrowed producer buffers, which the Arrow C
/// Device contract forbids while the table is live.
/// A paired occurrence view retains the original registration and immutable
/// maps. Its row count and discovery describe the selected domain; projected
/// loading retains the original geometry and binds the maps to execution.
#[derive(Clone)]
pub struct RegisteredTable(
    pub(super) Arc<RegisteredTableHandle>,
    pub(super) Option<Arc<super::geometry_occurrences::GeometryOccurrences>>,
);

pub(super) struct RegisteredTableHandle {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfTable,
    context_identity: CugeoGeometryCudfIdentity,
    device_ordinal: i32,
    row_count: u64,
    column_count: u64,
    owned_device_bytes: u64,
    prepared: std::sync::Weak<Mutex<prepared::PreparedRegistry>>,
    prepared_key: u64,
}

// SAFETY: the native table's reference count is atomic, the table is never
// written after registration, its accessors read immutable metadata, and its
// release enters the table's own CUDA context and returns its storage to the
// context's memory coordinator under that coordinator's lock. `prepared` is a
// `Weak<Mutex<PreparedRegistry>>`, `Send` and `Sync` because the registry is
// (asserted in `prepared`); `prepared_geometry` reads it and `Drop` changes
// it only under that mutex.
unsafe impl Send for RegisteredTableHandle {}
// SAFETY: as above; every method takes `&self` and reads immutable state or
// the registry under its mutex.
unsafe impl Sync for RegisteredTableHandle {}

impl Drop for RegisteredTableHandle {
    fn drop(&mut self) {
        prepared::release_registered(&self.prepared, self.prepared_key);
        // SAFETY: this handle owns one reference to the live table.
        unsafe { (self.image.symbols.table_release)(self.raw) };
    }
}

impl fmt::Debug for RegisteredTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RegisteredTable")
            .field("device_ordinal", &self.0.device_ordinal)
            .field("row_count", &self.0.row_count)
            .field("column_count", &self.0.column_count)
            .field("owned_device_bytes", &self.0.owned_device_bytes)
            .finish()
    }
}

impl PartialEq for RegisteredTable {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            && match (&self.1, &other.1) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }
}

impl Eq for RegisteredTable {}

impl RegisteredTable {
    pub(crate) fn without_geometry_occurrences(&self) -> Self {
        Self(self.0.clone(), None)
    }

    pub fn device_ordinal(&self) -> i32 {
        self.0.device_ordinal
    }

    pub fn row_count(&self) -> u64 {
        self.1
            .as_ref()
            .map_or(self.0.row_count, |map| map.row_count)
    }

    pub fn column_count(&self) -> u64 {
        self.0.column_count
    }

    /// Device bytes the registration allocated and owns: normalized and
    /// copied columns. Producer buffers it borrows and geometry it keeps
    /// decoded are not counted.
    pub fn owned_device_bytes(&self) -> u64 {
        self.0.owned_device_bytes
    }

    /// What the context retains for each geometry column kept decoded or a
    /// load decoded at least once, by column name: empty before the first
    /// such decode for a table that keeps no column decoded, and
    /// `None` once the context is gone (its session closed), as
    /// [`PreparedGeometry::info`] reports. A column whose decodes all failed
    /// is not listed.
    ///
    /// # Errors
    /// Returns native prepared-object information errors; an absent context or
    /// retained entry is `Ok(None)`.
    pub fn prepared_geometry(
        &self,
    ) -> Result<Option<Vec<(String, PreparedGeometryInfo)>>, NativeGroupedRequestError> {
        prepared::registered_info(&self.0.prepared, self.0.prepared_key)
    }

    pub(super) fn prepared_key(&self) -> u64 {
        self.0.prepared_key
    }

    /// Whether `registry` is the one of the context that registered the table.
    pub(super) fn prepared_in(&self, registry: &Arc<Mutex<prepared::PreparedRegistry>>) -> bool {
        std::ptr::eq(self.0.prepared.as_ptr(), Arc::as_ptr(registry))
    }
}

unsafe extern "C" fn release_producer_records(state: *mut c_void) {
    // SAFETY: `state` is the box `register_arrow` leaked into the owner, which
    // calls this once.
    let records = unsafe { Box::from_raw(state.cast::<ArrowProducerRecords>()) };
    let _ = contain_panic(|| drop(records));
}

struct OwnerReference<'a> {
    image: &'a LoadedImage,
    raw: *mut CugeoGeometryCudfExternalOwner,
}

impl Drop for OwnerReference<'_> {
    fn drop(&mut self) {
        // SAFETY: this value holds one reference to the live owner.
        unsafe { (self.image.symbols.external_owner_release)(self.raw) };
    }
}

impl NativeGroupedRequestRuntime {
    /// Order prior work on the caller-owned live `producer_stream` before
    /// later work on public cuDF default stream, before invoking a cuDF producer.
    /// The current CUDA context must match `context`; it is preserved.
    ///
    /// # Safety
    /// `producer_stream` is a live CUDA stream handle (or CUDA default stream)
    /// and remains live for the complete call.
    ///
    /// # Errors
    /// Returns context/image mismatch or the native stream-ordering failure.
    pub unsafe fn order_cudf_producer(
        &self,
        context: &NativeGroupedContext,
        producer_stream: u64,
    ) -> Result<(), NativeGroupedRequestError> {
        const OPERATION: &str = "cugeo_geometry_cudf_context_order_cudf_producer";
        if !Arc::ptr_eq(&self.image, &context.image) {
            return Err(NativeGroupedRequestError {
                status: Some(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH),
                ..NativeGroupedRequestError::contract(OPERATION, "context belongs to another image")
            });
        }
        let mut diagnostic = new_diagnostic();
        // SAFETY: the caller keeps the stream live and context owns its handle.
        let status = unsafe {
            (self.image.symbols.context_order_cudf_producer)(
                context.raw,
                producer_stream,
                &mut diagnostic,
            )
        };
        check_status(OPERATION, status, &diagnostic)
    }

    /// Register `records` as a source table of `context`: the native call
    /// normalizes every column on the device and blocks until it is done.
    /// Without `copy`, a single CUDA batch whose layout is canonical is
    /// borrowed and `records` lives until the table is released; otherwise
    /// every column is copied and `records` is released before this returns.
    /// On failure `records` is released before this returns.
    ///
    /// # Errors
    /// Returns native schema/buffer/decode, context, resource or import failures,
    /// or a contract error for invalid producer records or null success handles.
    pub fn register_arrow(
        &self,
        context: &NativeGroupedContext,
        records: ArrowProducerRecords,
        geometries: &[ArrowGeometryColumn],
        copy: bool,
    ) -> Result<RegisteredTable, NativeGroupedRequestError> {
        const OPERATION: &str = "cugeo_geometry_cudf_table_import_arrow";
        let access = records
            .batches
            .iter()
            .map(|batch| {
                batch_access(
                    context.info.device_ordinal,
                    context.info.cuda_context,
                    batch,
                )
            })
            .collect::<Vec<_>>();
        let declarations = declarations(geometries);
        let records = Box::new(records);
        let schema: *const ArrowSchema = &records.schema;
        let batch_count = records.batches.len() as u64;
        let batches = pointer_or_null(&records.batches);
        let state = Box::into_raw(records);
        let owner_desc = CugeoGeometryCudfExternalOwnerDesc {
            state: state.cast(),
            release: Some(release_producer_records),
            ..CugeoGeometryCudfExternalOwnerDesc::new()
        };
        let mut owner = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the descriptor and outputs are live; on success the owner
        // takes `state` and runs its release once.
        let status = unsafe {
            (self.image.symbols.external_owner_create)(&owner_desc, &mut owner, &mut diagnostic)
        };
        if status != CUGEO_GEOMETRY_CUDF_SUCCESS || owner.is_null() {
            // SAFETY: no owner took `state`, so this is its only reference.
            drop(unsafe { Box::from_raw(state) });
            check_status(
                "cugeo_geometry_cudf_external_owner_create",
                status,
                &diagnostic,
            )?;
            return Err(null_success("cugeo_geometry_cudf_external_owner_create"));
        }
        let owner = OwnerReference {
            image: &self.image,
            raw: owner,
        };
        let desc = CugeoGeometryCudfArrowTableImportDesc {
            flags: if copy {
                CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY
            } else {
                0
            },
            schema: schema.cast(),
            batch_count,
            batches: if batch_count == 0 {
                ptr::null()
            } else {
                batches.cast()
            },
            batch_access: pointer_or_null(&access),
            geometry_count: declarations.len() as u64,
            geometries: pointer_or_null(&declarations),
            storage_owner: owner.raw,
            input_id: bytes(b"arrow"),
            row_domain_name: bytes(b"arrow-rows"),
            ..CugeoGeometryCudfArrowTableImportDesc::new()
        };
        let table = self.import_registered(context, &desc, OPERATION);
        drop(owner);
        table
    }

    /// Begin registering a source of `schema`, a struct schema moved out of
    /// its producer, in `context`, batch by batch ([`ArrowSourceImport`]).
    /// `geometries` names binary columns that hold WKB or EWKB. On failure
    /// `schema` is released before this returns.
    ///
    /// # Errors
    /// Returns native schema/buffer/decode, context, resource or import failures,
    /// or a contract error for invalid producer records or null success handles.
    pub fn begin_arrow_import(
        &self,
        context: &NativeGroupedContext,
        schema: ArrowSchema,
        geometries: &[ArrowGeometryColumn],
    ) -> Result<ArrowSourceImport, NativeGroupedRequestError> {
        const OPERATION: &str = "cugeo_geometry_cudf_table_import_arrow_begin";
        let mut import = ArrowSourceImport {
            image: Arc::clone(&self.image),
            raw: ptr::null_mut(),
            context_identity: context.info.context_identity,
            device_ordinal: context.info.device_ordinal,
            cuda_context: context.info.cuda_context,
            schema: Box::new(schema),
        };
        let declarations = declarations(geometries);
        let desc = CugeoGeometryCudfArrowImportBeginDesc {
            schema: ptr::from_ref(&*import.schema).cast(),
            geometry_count: declarations.len() as u64,
            geometries: pointer_or_null(&declarations),
            input_id: bytes(b"arrow"),
            row_domain_name: bytes(b"arrow-rows"),
            ..CugeoGeometryCudfArrowImportBeginDesc::new()
        };
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context, descriptor and outputs are live for the call;
        // the schema, boxed, stays in place until the import is released.
        let status = unsafe {
            (self.image.symbols.table_import_arrow_begin)(
                context.raw,
                &desc,
                &mut import.raw,
                &mut diagnostic,
            )
        };
        check_status(OPERATION, status, &diagnostic)?;
        if import.raw.is_null() {
            return Err(null_success(OPERATION));
        }
        Ok(import)
    }

    /// The table of every batch `import` appended, in order, as a source
    /// table of `context`, the context that began it. Any other context is
    /// refused with `CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH`, and the import released.
    ///
    /// # Errors
    /// Returns native schema/buffer/decode, context, resource or import failures,
    /// or a contract error for invalid producer records or null success handles.
    pub fn finish_arrow_import(
        &self,
        context: &NativeGroupedContext,
        import: ArrowSourceImport,
    ) -> Result<RegisteredTable, NativeGroupedRequestError> {
        const OPERATION: &str = "cugeo_geometry_cudf_table_import_arrow_finish";
        if import.context_identity != context.info.context_identity {
            return Err(NativeGroupedRequestError {
                status: Some(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH),
                ..NativeGroupedRequestError::contract(
                    OPERATION,
                    "the Arrow source import began in another native context; finish it in \
                     the context that began it",
                )
            });
        }
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the import and outputs are live for the blocking call.
        let status = unsafe {
            (self.image.symbols.table_import_arrow_finish)(import.raw, &mut raw, &mut diagnostic)
        };
        drop(import);
        self.registered_table(context, raw, OPERATION, status, &diagnostic)
    }

    /// Register the batches `next` pulls, of `schema`, as a source table of
    /// `context`, one batch at a time: each is normalized and released
    /// before the next is pulled ([`ArrowSourceImport`]), so the producer
    /// holds one batch at a time. `next` returns `Ok(None)` at the end of the
    /// source. When `copy` is false and the first batch is CUDA, it is held
    /// until the second is pulled, and a source of that one batch is
    /// registered by [`Self::register_arrow`], which borrows it. A producer
    /// error or a registration failure ends the registration with no later
    /// pull; every batch and the schema are released before this returns,
    /// but for a borrowed batch, which the table keeps.
    ///
    /// # Errors
    /// Returns `Producer` for a failed pull; `Registration` for schema/buffer/decode,
    /// context, resource or import failures, including invalid records or null
    /// success handles.
    pub fn register_arrow_batches<E>(
        &self,
        context: &NativeGroupedContext,
        schema: ArrowSchema,
        geometries: &[ArrowGeometryColumn],
        copy: bool,
        mut next: impl FnMut() -> Result<Option<ArrowDeviceArray>, E>,
    ) -> Result<RegisteredTable, ArrowBatchesError<E, NativeGroupedRequestError>> {
        let mut schema = Some(schema);
        let release = |schema: &mut Option<ArrowSchema>| {
            if let Some(mut schema) = schema.take() {
                // SAFETY: the schema was moved out of its producer and is owned here.
                unsafe { release_schema(&mut schema) };
            }
        };
        let mut pull = || next().map(|batch| batch.map(ProducerBatch));
        let first = match pull() {
            Ok(first) => first,
            Err(error) => {
                release(&mut schema);
                return Err(ArrowBatchesError::Producer(error));
            }
        };
        let mut held = Vec::with_capacity(2);
        held.extend(first);
        if !copy && held.first().is_some_and(ProducerBatch::is_cuda) {
            match pull() {
                Ok(None) => {
                    let batch = held.pop().map(ProducerBatch::take);
                    // SAFETY: the schema and the batch were moved out of
                    // their producer and are owned here.
                    let records = unsafe {
                        ArrowProducerRecords::new(
                            schema.take().unwrap_or_default(),
                            Vec::from_iter(batch),
                        )
                    };
                    return self
                        .register_arrow(context, records, geometries, false)
                        .map_err(ArrowBatchesError::Registration);
                }
                Ok(Some(second)) => held.push(second),
                Err(error) => {
                    drop(held);
                    release(&mut schema);
                    return Err(ArrowBatchesError::Producer(error));
                }
            }
        }
        let schema = schema.take().unwrap_or_default();
        let mut import = self
            .begin_arrow_import(context, schema, geometries)
            .map_err(ArrowBatchesError::Registration)?;
        let mut held = held.into_iter();
        loop {
            let batch = match held.next() {
                Some(batch) => batch,
                None => match pull() {
                    Ok(Some(batch)) => batch,
                    Ok(None) => break,
                    Err(error) => return Err(ArrowBatchesError::Producer(error)),
                },
            };
            import
                .append(batch.take())
                .map_err(ArrowBatchesError::Registration)?;
        }
        self.finish_arrow_import(context, import)
            .map_err(ArrowBatchesError::Registration)
    }

    /// Register `result`, a result of `context`, as a source table with a new
    /// row domain. The table retains the result's storage.
    ///
    /// # Errors
    /// Returns context/image or result-contract mismatch, or native registration failures.
    pub fn register_result(
        &self,
        context: &NativeGroupedContext,
        result: &NativeGroupedResult,
        source_geometry: &[SourceGeometryDeclaration],
    ) -> Result<RegisteredTable, NativeGroupedRequestError> {
        let declarations = source_geometry
            .iter()
            .map(
                |column| crate::data::c_abi::CugeoGeometryCudfSourceGeometryCrs {
                    struct_size: std::mem::size_of::<
                        crate::data::c_abi::CugeoGeometryCudfSourceGeometryCrs,
                    >() as u32,
                    state: column.crs_state,
                    format: column.crs_format,
                    srid: column.srid,
                    column_name: bytes(column.name.as_bytes()),
                    definition: CugeoGeometryCudfBytes {
                        data: pointer_or_null(column.crs.as_bytes()),
                        size: column.crs.len() as u64,
                    },
                    reserved: [0; 2],
                },
            )
            .collect::<Vec<_>>();
        let desc = CugeoGeometryCudfArrowTableImportDesc {
            geometry_crs_count: declarations.len() as u64,
            geometry_crs: pointer_or_null(&declarations),
            result: result.raw,
            input_id: bytes(b"result"),
            row_domain_name: bytes(b"result-rows"),
            ..CugeoGeometryCudfArrowTableImportDesc::new()
        };
        self.import_registered(context, &desc, "cugeo_geometry_cudf_table_import_arrow")
    }

    fn import_registered(
        &self,
        context: &NativeGroupedContext,
        desc: &CugeoGeometryCudfArrowTableImportDesc,
        operation: &'static str,
    ) -> Result<RegisteredTable, NativeGroupedRequestError> {
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context, descriptor and everything it points at are live
        // for the blocking call; the output is initialized.
        let status = unsafe {
            (self.image.symbols.table_import_arrow)(context.raw, desc, &mut raw, &mut diagnostic)
        };
        self.registered_table(context, raw, operation, status, &diagnostic)
    }

    /// The registered table `operation` returned with `status`: its handle,
    /// with the geometry it keeps decoded kept as prepared geometry.
    pub(super) fn registered_table(
        &self,
        context: &NativeGroupedContext,
        raw: *mut CugeoGeometryCudfTable,
        operation: &'static str,
        status: i32,
        diagnostic: &CugeoGeometryCudfDiagnostic,
    ) -> Result<RegisteredTable, NativeGroupedRequestError> {
        check_status(operation, status, diagnostic)?;
        if raw.is_null() {
            return Err(null_success(operation));
        }
        let mut diagnostic = new_diagnostic();
        let mut handle = RegisteredTableHandle {
            image: Arc::clone(&self.image),
            raw,
            context_identity: context.info.context_identity,
            device_ordinal: context.info.device_ordinal,
            row_count: 0,
            column_count: 0,
            owned_device_bytes: 0,
            prepared: Arc::downgrade(&context.prepared),
            prepared_key: prepared::registered_key(),
        };
        let mut info = table_info();
        // SAFETY: the table and initialized output are live.
        let status =
            unsafe { (self.image.symbols.table_get_info)(handle.raw, &mut info, &mut diagnostic) };
        check_status("cugeo_geometry_cudf_table_get_info", status, &diagnostic)?;
        handle.row_count = info.row_count;
        handle.column_count = info.column_count;
        handle.owned_device_bytes = info.owned_device_bytes;
        let table = RegisteredTable(Arc::new(handle), None);
        self.keep_source_geometry(context, &table)?;
        Ok(table)
    }

    /// Exact WKB equality classes of the selected geometry columns. Labels are
    /// local to each input column/call; NULL rows have NULL labels. The returned
    /// ordinary scalar source owns its storage independently of `table`.
    ///
    /// # Errors
    /// Returns context, geometry-column or native factorization/resource errors.
    pub fn factorize_geometry(
        &self,
        context: &NativeGroupedContext,
        table: &RegisteredTable,
        ordinals: &[u64],
    ) -> Result<RegisteredTable, NativeGroupedRequestError> {
        const OPERATION: &str = "cugeo_geometry_cudf_table_factorize_geometry";
        Self::require_registered_context(context, table, OPERATION)?;
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source, ordinal slice and initialized outputs remain live
        // through the blocking call; native admission checks every ordinal.
        let status = unsafe {
            (self.image.symbols.table_factorize_geometry)(
                table.0.raw,
                pointer_or_null(ordinals),
                ordinals.len() as u64,
                &mut raw,
                &mut diagnostic,
            )
        };
        self.registered_table(context, raw, OPERATION, status, &diagnostic)
    }

    /// Gather decoded geometry through an owned Arrow CUDA uint64 occurrence map.
    /// `map_source` supplies the source identity and extent captured for the map;
    /// a foreign owner, version or extent publishes no output. Repeated positions
    /// and the uint64 NULL sentinel retain their positional meaning.
    ///
    /// # Errors
    /// Returns context, selection-map or native gather/resource errors.
    pub fn gather_geometry(
        &self,
        context: &NativeGroupedContext,
        table: &RegisteredTable,
        map_source: &RegisteredTable,
        map: ArrowProducerRecords,
    ) -> Result<RegisteredTable, NativeGroupedRequestError> {
        const OPERATION: &str = "cugeo_geometry_cudf_table_gather_geometry";
        Self::require_registered_context(context, table, OPERATION)?;
        Self::require_registered_context(context, map_source, OPERATION)?;
        if map.batches.len() != 1 {
            return Err(NativeGroupedRequestError::contract(
                OPERATION,
                "one map column is required",
            ));
        }
        let mut expected = table_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the retained map source and initialized output are live.
        let status = unsafe {
            (self.image.symbols.table_get_info)(map_source.0.raw, &mut expected, &mut diagnostic)
        };
        check_status("cugeo_geometry_cudf_table_get_info", status, &diagnostic)?;
        let mut raw = ptr::null_mut();
        // SAFETY: map owns the schema, device record and producer through the
        // blocking call; both source handles remain retained throughout it.
        let status = unsafe {
            (self.image.symbols.table_gather_geometry)(
                table.0.raw,
                &expected,
                (&map.schema as *const ArrowSchema).cast(),
                (&map.batches[0] as *const ArrowDeviceArray).cast(),
                &mut raw,
                &mut diagnostic,
            )
        };
        self.registered_table(context, raw, OPERATION, status, &diagnostic)
    }

    /// Keep each column `table` holds as decoded geometry
    /// (`cugeo_geometry_cudf_table_get_source_geometry`) as its prepared geometry.
    fn keep_source_geometry(
        &self,
        context: &NativeGroupedContext,
        table: &RegisteredTable,
    ) -> Result<(), NativeGroupedRequestError> {
        let mut diagnostic = new_diagnostic();
        for ordinal in 0..table.0.column_count {
            let mut kept = CugeoGeometryCudfSourceGeometryInfo::new();
            let mut raw = ptr::null_mut();
            let mut info = CugeoGeometryCudaGeometryInfo::default();
            let mut report = CugeoGeometryCudaCudaWkbDecodeReport::default();
            // SAFETY: the table and initialized outputs are live.
            let status = unsafe {
                (self.image.symbols.table_get_source_geometry)(
                    table.0.raw,
                    ordinal,
                    &mut kept,
                    &mut raw,
                    &mut info,
                    &mut report,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_table_get_source_geometry",
                status,
                &diagnostic,
            )?;
            if raw.is_null() {
                continue;
            }
            let geometry = Arc::new(NativeGeometry {
                image: Arc::clone(&self.image),
                raw,
            });
            let mut column = parquet_column_info();
            // SAFETY: the table and initialized output are live.
            let status = unsafe {
                (self.image.symbols.table_get_source_column_info)(
                    table.0.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_table_get_source_column_info",
                status,
                &diagnostic,
            )?;
            let name = String::from_utf8(borrowed_bytes(column.name)?).map_err(|_| {
                NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_table_get_source_column_info",
                    "a registered column name is not UTF-8",
                )
            })?;
            context.keep_registered_geometry(
                table.0.prepared_key,
                name,
                &geometry,
                &info,
                (kept.has_decode_report == 1).then_some(&report),
                kept.present_family_mask,
                kept.kind,
                kept.srid,
            )?;
        }
        Ok(())
    }

    pub(super) fn require_registered_context(
        context: &NativeGroupedContext,
        table: &RegisteredTable,
        operation: &'static str,
    ) -> Result<(), NativeGroupedRequestError> {
        if table.0.context_identity == context.info.context_identity {
            return Ok(());
        }
        Err(NativeGroupedRequestError {
            status: Some(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH),
            ..NativeGroupedRequestError::contract(
                operation,
                "the table was registered in another session's native context; register it in \
                 the session that queries it",
            )
        })
    }

    /// The registered table's row count and source column records, as
    /// Parquet discovery reports them.
    pub(super) fn discover_registered_columns(
        &self,
        context: &NativeGroupedContext,
        table: &RegisteredTable,
    ) -> Result<
        (
            file_sources::DiscoveredSource,
            Option<u64>,
            Vec<CugeoGeometryCudfParquetColumnInfo>,
        ),
        NativeGroupedRequestError,
    > {
        Self::require_registered_context(context, table, "discover registered source schema")?;
        if table.0.column_count > u64::from(u32::MAX) {
            return Err(NativeGroupedRequestError::contract(
                "discover registered source schema",
                "source has more addressable fields than FieldId",
            ));
        }
        let selection = table.1.as_ref();
        let count = if selection.is_some() {
            1
        } else {
            table.0.column_count
        };
        let mut columns = Vec::with_capacity(count as usize);
        let mut diagnostic = new_diagnostic();
        for projected in 0..count {
            let ordinal = selection.map_or(projected, |map| map.ordinal);
            let mut column = parquet_column_info();
            // SAFETY: the table and initialized output are live.
            let status = unsafe {
                (self.image.symbols.table_get_source_column_info)(
                    table.0.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_table_get_source_column_info",
                status,
                &diagnostic,
            )?;
            if selection.is_some() {
                if column.ordinal != ordinal {
                    return Err(NativeGroupedRequestError::contract(
                        "discover registered source schema",
                        "geometry occurrence source column ordinal differs",
                    ));
                }
                column.ordinal = projected;
            }
            columns.push(column);
        }
        Ok((
            file_sources::DiscoveredSource::Registered(table.clone()),
            Some(table.row_count()),
            columns,
        ))
    }

    /// The ordinals of the registered table's columns `projection` reads,
    /// in its order, without projected field `omitted`.
    fn registered_ordinals(
        &self,
        table: &RegisteredTable,
        projection: &GroupedInputProjection,
        omitted: &[usize],
    ) -> Result<Vec<u64>, NativeGroupedRequestError> {
        let mut ordinals = Vec::with_capacity(projection.fields().len());
        let mut diagnostic = new_diagnostic();
        for (projected, field) in projection.fields().iter().enumerate() {
            if omitted.contains(&projected) {
                continue;
            }
            let mut found = None;
            for ordinal in 0..table.0.column_count {
                let mut column = parquet_column_info();
                // SAFETY: the table and initialized output are live.
                let status = unsafe {
                    (self.image.symbols.table_get_source_column_info)(
                        table.0.raw,
                        ordinal,
                        &mut column,
                        &mut diagnostic,
                    )
                };
                check_status(
                    "cugeo_geometry_cudf_table_get_source_column_info",
                    status,
                    &diagnostic,
                )?;
                if borrowed_bytes(column.name)? == field.name.as_bytes() {
                    found = Some(ordinal);
                    break;
                }
            }
            ordinals.push(found.ok_or_else(|| {
                NativeGroupedRequestError::contract(
                    "select registered source columns",
                    format!("projected field {} is not a registered column", field.name),
                )
            })?);
        }
        Ok(ordinals)
    }

    /// What loads of the registered table's columns `projection` reads
    /// allocate on the device, which decide whether it is read in row ranges
    /// and size them. Nothing is allocated or copied.
    pub(super) fn registered_load_bytes(
        &self,
        context: &NativeGroupedContext,
        table: &RegisteredTable,
        projection: &GroupedInputProjection,
    ) -> Result<RegisteredLoadBytes, NativeGroupedRequestError> {
        Self::require_registered_context(context, table, "size registered source columns")?;
        if table.1.is_some() {
            return self.registered_load_bytes(
                context,
                &RegisteredTable(table.0.clone(), None),
                projection,
            );
        }
        let rows = table.row_count();
        let decoded = |wkb_bytes: u64| {
            DECODED_POINT_BYTES
                .saturating_mul(rows)
                .max(wkb_bytes.saturating_sub(WKB_HEADER_BYTES.saturating_mul(rows)))
        };
        let ordinals = self.registered_ordinals(table, projection, &[])?;
        let mut load = RegisteredLoadBytes {
            range: 0,
            complete: 0,
        };
        let mut diagnostic = new_diagnostic();
        for (field, ordinal) in projection.fields().iter().zip(ordinals) {
            let geometry = projection
                .geometries()
                .iter()
                .find(|geometry| geometry.field() == field.id);
            let mut kept = CugeoGeometryCudfSourceGeometryInfo::new();
            let mut raw = ptr::null_mut();
            let mut info = CugeoGeometryCudaGeometryInfo::default();
            let mut report = CugeoGeometryCudaCudaWkbDecodeReport::default();
            // SAFETY: the table and initialized outputs are live.
            let status = unsafe {
                (self.image.symbols.table_get_source_geometry)(
                    table.0.raw,
                    ordinal,
                    &mut kept,
                    &mut raw,
                    &mut info,
                    &mut report,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_table_get_source_geometry",
                status,
                &diagnostic,
            )?;
            if !raw.is_null() {
                drop(NativeGeometry {
                    image: Arc::clone(&self.image),
                    raw,
                });
                let exported = exported_wkb_bound(&info);
                let both = exported.saturating_add(decoded(exported));
                load.range = load.range.saturating_add(both);
                let binds = match geometry {
                    Some(geometry) => context.binds_stored_geometry(
                        table,
                        &field.name,
                        geometry_decode_kind(geometry.role()),
                        decode_srid(geometry.value_type())?,
                        geometry.value_type(),
                    ),
                    None => false,
                };
                // A complete load leaves a bound column out of the selection
                // only when it is the load's one geometry and no Read reads
                // its WKB (`load_parquet_projected`).
                let omitted = binds && geometry.is_some_and(|geometry| !geometry.keeps_wkb());
                let complete = match (omitted, binds) {
                    (true, _) => 0,
                    (false, true) => exported,
                    (false, false) => both,
                };
                load.complete = load.complete.saturating_add(complete);
                continue;
            }
            if geometry.is_none() {
                continue;
            }
            let mut view = table_cuda_column_view();
            view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
            // SAFETY: the table and initialized output are live; the view
            // is read here only for its byte extents.
            let status = unsafe {
                (self.image.symbols.table_borrow_column_cuda)(
                    table.0.raw,
                    ordinal,
                    &mut view,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_table_borrow_column_cuda",
                status,
                &diagnostic,
            )?;
            load.range = load.range.saturating_add(decoded(view.chars_bytes));
            load.complete = load.complete.saturating_add(decoded(view.chars_bytes));
        }
        Ok(load)
    }

    /// A scanner table of the registered table's columns `projection` reads,
    /// in its order, without projected field `omitted`, over `rows` of the
    /// table, counted from its first row. A range of every row shares the
    /// registered storage and identities; any other shares the storage under
    /// fresh identities. With `rows` empty it holds none of the table's
    /// rows, under fresh identities, and shares nothing. An occurrence
    /// projection of a physically empty source preserves its identity.
    pub(super) fn select_registered(
        &self,
        context: &NativeGroupedContext,
        table: &RegisteredTable,
        projection: &GroupedInputProjection,
        omitted: &[usize],
        rows: CugeoGeometryCudfParquetRowRange,
        preserve_empty_source_identity: bool,
    ) -> Result<streaming::NativeScannerTable, NativeGroupedRequestError> {
        let zero_rows = rows.row_count == 0 && !preserve_empty_source_identity;
        let operation = if zero_rows {
            "cugeo_geometry_cudf_table_select_source_columns_zero_rows"
        } else {
            "cugeo_geometry_cudf_table_select_source_columns"
        };
        Self::require_registered_context(context, table, "select registered source columns")?;
        let ordinals = self.registered_ordinals(table, projection, omitted)?;
        let mut diagnostic = new_diagnostic();
        let mut raw = ptr::null_mut();
        // SAFETY: the table, ordinals, row range and outputs are live for the call.
        let status = unsafe {
            if zero_rows {
                (self.image.symbols.table_select_source_columns_zero_rows)(
                    table.0.raw,
                    pointer_or_null(&ordinals),
                    ordinals.len() as u64,
                    &mut raw,
                    &mut diagnostic,
                )
            } else {
                (self.image.symbols.table_select_source_columns)(
                    table.0.raw,
                    pointer_or_null(&ordinals),
                    ordinals.len() as u64,
                    &rows,
                    &mut raw,
                    &mut diagnostic,
                )
            }
        };
        check_status(operation, status, &diagnostic)?;
        if raw.is_null() {
            return Err(null_success(operation));
        }
        Ok(streaming::NativeScannerTable {
            image: Arc::clone(&self.image),
            raw,
        })
    }
}

#[cfg(test)]
mod result_tests;
