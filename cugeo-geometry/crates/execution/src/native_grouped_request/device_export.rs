// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Arrow C Device export of a retained native result
//! (`cugeo_geometry_cudf_result_export_arrow_device`), the roots it returns, and the count
//! of their schema roots not yet released.

use super::*;
use crate::contain_panic;
use crate::data::arrow::{
    release_device_array, release_schema, ArrowArray, ArrowArrayRelease, ArrowDeviceArray,
    ArrowSchema, ArrowSchemaRelease,
};
use crate::data::c_abi::{
    CugeoGeometryCudfArrowExportOptions, CugeoGeometryCudfCudaConsumer,
    CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION,
};
use std::{
    any::Any,
    os::raw::c_void,
    sync::atomic::{AtomicU64, Ordering},
};

/// A value the array root, and each child moved out of it, keeps alive until
/// it is released. A panic in its drop there is contained.
pub type ExportHold = Arc<dyn Any + Send + Sync>;

static LIVE_SCHEMAS: AtomicU64 = AtomicU64::new(0);

/// Schema roots of device exports in this process not yet released: each
/// export ([`NativeGroupedResult::export_device`]) adds one, and the release
/// of its schema root, by whichever holder runs it (the export, a consumer,
/// or the array side of a lent schema, [`NativeArrowDeviceExport::lend_schema`]),
/// removes it. A consumer that never releases a schema it took leaves it
/// counted, as it leaves the schema's host storage live.
pub fn live_device_export_schemas() -> u64 {
    LIVE_SCHEMAS.load(Ordering::Acquire)
}

/// The Arrow type a Decimal result column exports as, in every schema,
/// device and host export (`cugeo_geometry_cudf_arrow_export_options.decimal_width`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArrowDecimalWidth {
    /// decimal64 (`d:p,s,64`) up to precision 18, the storage itself;
    /// decimal128 (`d:p,s`) above.
    #[default]
    ByPrecision,
    /// decimal128 at every precision; a device export widens a Decimal of
    /// precision up to 18 into export-owned memory, 16 bytes a row, admitted
    /// against the context's export budget and freed with the export.
    Decimal128,
}

impl ArrowDecimalWidth {
    pub(super) fn options(self) -> CugeoGeometryCudfArrowExportOptions {
        CugeoGeometryCudfArrowExportOptions {
            decimal_width: match self {
                Self::ByPrecision => CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION,
                Self::Decimal128 => CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128,
            },
            ..CugeoGeometryCudfArrowExportOptions::new()
        }
    }
}

/// The CUDA identity of the context a result retains: the context a bound
/// device export's stream must belong to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeResultCudaContext {
    pub device_ordinal: i32,
    pub cuda_context: usize,
    pub context_identity: CugeoGeometryCudfIdentity,
}

impl NativeResultCudaContext {
    pub(super) fn of(info: &CugeoGeometryCudfContextInfo) -> Self {
        Self {
            device_ordinal: info.device_ordinal,
            cuda_context: info.cuda_context,
            context_identity: info.context_identity,
        }
    }
}

/// The Arrow C Device schema and array roots of one result: a struct with one
/// child per result field, in result order, on the result's device. The
/// array root holds the result, and so its context, until it is released; the
/// schema root holds only its host type metadata, so a consumer that never
/// releases it keeps no device memory live. Either may be released first. A
/// child moved out of the array root holds the result until it is released
/// too; the array root's release releases the children still in it. Dropping
/// the export releases any root still live.
/// The array's buffers are the result's (a Boolean column is a bitmap the
/// export allocates); releasing the array frees result storage only when it
/// held the result's last reference.
pub struct NativeArrowDeviceExport {
    _image: Arc<LoadedImage>,
    schema: ArrowSchema,
    array: ArrowDeviceArray,
}

impl NativeArrowDeviceExport {
    pub fn schema(&self) -> &ArrowSchema {
        &self.schema
    }

    pub fn device_array(&self) -> &ArrowDeviceArray {
        &self.array
    }

    pub fn release_schema(&mut self) {
        // SAFETY: this export exclusively owns the published schema root.
        unsafe { release_schema(&mut self.schema) };
    }

    pub fn release_device_array(&mut self) {
        // SAFETY: this export exclusively owns the published device root.
        unsafe { release_device_array(&mut self.array) };
    }

    /// Make the live array root, and each of its children, keep `held` until
    /// its release callback has run, whoever runs it: dropping this export,
    /// [`Self::release_device_array`], a consumer of [`Self::into_roots`], or
    /// the array root's release for a child still in it. An array root moved
    /// per the Arrow C Data interface keeps it, and so does a child the
    /// consumer moves out of it. The schema root keeps nothing.
    pub fn hold(&mut self, held: &ExportHold) {
        hold_root(&mut self.array.array, held);
    }

    /// Move the schema root into a value the array root, and each child moved
    /// out of it, keeps (as [`Self::hold`]), and return a lent copy of the
    /// schema root for a consumer that may never release a schema it takes.
    /// The lent root names the owned schema's storage, which stays valid
    /// until the array root and every child moved out of it are released; the
    /// owned schema is released once, after the last of them. The lent
    /// root's release only marks it released, so a consumer that releases it,
    /// before or after the array, releases nothing else. With either root
    /// already released, returns a released root and changes nothing.
    pub fn lend_schema(&mut self) -> ArrowSchema {
        lend_schema(&mut self.schema, &mut self.array.array)
    }

    /// Hand both live roots to a consumer, which must release each exactly
    /// once. The image their release callbacks live in stays mapped for the
    /// life of the process.
    pub fn into_roots(mut self) -> (ArrowSchema, ArrowDeviceArray) {
        (
            std::mem::take(&mut self.schema),
            std::mem::take(&mut self.array),
        )
    }
}

/// Make a live array root, and each child still in it, keep `held` until its
/// release callback has run.
fn hold_root(root: &mut ArrowArray, held: &ExportHold) {
    if root.release.is_none() {
        return;
    }
    let children = usize::try_from(root.n_children).unwrap_or(0);
    for index in 0..children {
        // SAFETY: a live root published by the native export names
        // `n_children` live child pointers.
        let child = unsafe { &mut **root.children.add(index) };
        hold_array(child, held);
    }
    hold_array(root, held);
}

/// Move `schema` into a value `array` holds (`hold_root`) and return a lent
/// copy of it (`NativeArrowDeviceExport::lend_schema`).
fn lend_schema(schema: &mut ArrowSchema, array: &mut ArrowArray) -> ArrowSchema {
    if schema.release.is_none() || array.release.is_none() {
        return ArrowSchema::default();
    }
    let owned = LentSchema(std::mem::take(schema));
    let lent = ArrowSchema {
        format: owned.0.format,
        name: owned.0.name,
        metadata: owned.0.metadata,
        flags: owned.0.flags,
        n_children: owned.0.n_children,
        children: owned.0.children,
        dictionary: owned.0.dictionary,
        release: Some(release_lent_schema),
        private_data: ptr::null_mut(),
    };
    let held: ExportHold = Arc::new(owned);
    hold_root(array, &held);
    lent
}

/// A schema root a lent copy names, released when the last array root or
/// child that holds it is released.
struct LentSchema(ArrowSchema);

// SAFETY: the schema root is only released, never read, through this value,
// and a native export's schema release may run on any thread.
unsafe impl Send for LentSchema {}
// SAFETY: as for Send; a shared reference reads nothing.
unsafe impl Sync for LentSchema {}

impl Drop for LentSchema {
    fn drop(&mut self) {
        // SAFETY: this value exclusively owns the moved schema root.
        unsafe { release_schema(&mut self.0) };
    }
}

/// A lent schema root's release: the root owns nothing, so marking it
/// released is all.
unsafe extern "C" fn release_lent_schema(schema: *mut ArrowSchema) {
    let _ = contain_panic(|| {
        // SAFETY: the Arrow release contract passes the live lent root.
        unsafe { (*schema).release = None };
    });
}

/// Wrap a live array's release so it keeps `held` until that release runs.
fn hold_array(array: &mut ArrowArray, held: &ExportHold) {
    if let Some(release) = array.release {
        let wrapped = Box::new(HeldRoot {
            release,
            private_data: array.private_data,
            _held: Arc::clone(held),
        });
        array.private_data = Box::into_raw(wrapped).cast();
        array.release = Some(release_held_array);
    }
}

impl Drop for NativeArrowDeviceExport {
    fn drop(&mut self) {
        self.release_schema();
        self.release_device_array();
    }
}

/// An array's own release callback and private data, and what it holds.
struct HeldRoot {
    release: ArrowArrayRelease,
    private_data: *mut c_void,
    _held: ExportHold,
}

/// Restore the array's own callback and private data, run it, then drop the
/// hold.
unsafe extern "C" fn release_held_array(array: *mut ArrowArray) {
    let _ = contain_panic(|| {
        // SAFETY: the Arrow release contract passes the live array whose
        // private_data `hold` set to a boxed `HeldRoot`; it is released once.
        let array = unsafe { &mut *array };
        let held = unsafe { Box::from_raw(array.private_data.cast::<HeldRoot>()) };
        array.release = Some(held.release);
        array.private_data = held.private_data;
        // SAFETY: the array is as its producer published it.
        unsafe { (held.release)(array) };
    });
}

/// Count a live schema root in [`live_device_export_schemas`] until its
/// release runs.
fn count_schema(schema: &mut ArrowSchema) {
    if let Some(release) = schema.release {
        let counted = Box::new(CountedSchema {
            release,
            private_data: schema.private_data,
        });
        schema.private_data = Box::into_raw(counted).cast();
        schema.release = Some(release_counted_schema);
        LIVE_SCHEMAS.fetch_add(1, Ordering::AcqRel);
    }
}

/// A schema root's own release callback and private data.
struct CountedSchema {
    release: ArrowSchemaRelease,
    private_data: *mut c_void,
}

/// Restore the schema's own callback and private data, run it, then uncount
/// the root.
unsafe extern "C" fn release_counted_schema(schema: *mut ArrowSchema) {
    let _ = contain_panic(|| {
        // SAFETY: the Arrow release contract passes the live schema whose
        // private_data `count_schema` set to a boxed `CountedSchema`; it is
        // released once.
        let schema = unsafe { &mut *schema };
        let counted = unsafe { Box::from_raw(schema.private_data.cast::<CountedSchema>()) };
        schema.release = Some(counted.release);
        schema.private_data = counted.private_data;
        // SAFETY: the schema is as its producer published it.
        unsafe { (counted.release)(schema) };
    });
    LIVE_SCHEMAS.fetch_sub(1, Ordering::AcqRel);
}

impl NativeGroupedResult {
    /// The CUDA identity of the context this result retains.
    pub fn cuda_context(&self) -> NativeResultCudaContext {
        self.cuda_context
    }

    /// Export this result through the Arrow C Device interface.
    ///
    /// With `stream`, the export is bound to that stream of the result's CUDA
    /// context, or with `CU_STREAM_LEGACY` (1) to the context's legacy default
    /// stream, whatever context the calling thread has current: the stream
    /// waits for the result before this returns, and releasing the array root
    /// synchronizes it; a capturing stream is `CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`. Without
    /// one, the export is unbound: a reader waits on the array's `sync_event`
    /// first and completes its reads before releasing the array, whose release
    /// synchronizes only `sync_event`. A child moved out of the array root and
    /// released after it is unbound either way: the release that frees the
    /// storage synchronizes no consumer stream. Errors carry the native status;
    /// an export that exceeds the context's export budget is
    /// `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`.
    ///
    /// # Safety
    ///
    /// A `stream` must be `CU_STREAM_LEGACY` or a live CUDA stream of this
    /// result's context that stays live until the array root is released.
    /// Device memory the roots name may be read only as the Arrow C Device
    /// interface allows and only until the array root is released, or, through
    /// a child moved out of it, until that child is released; reads of such a
    /// child enqueued after the array root's release must complete before the
    /// child is released.
    ///
    /// # Errors
    /// Returns native export/limit errors or a contract error for invalid consumer
    /// context/stream metadata or missing/invalid returned Arrow roots.
    pub unsafe fn export_device(
        &mut self,
        stream: Option<usize>,
        decimal_width: ArrowDecimalWidth,
    ) -> Result<NativeArrowDeviceExport, NativeGroupedRequestError> {
        let options = decimal_width.options();
        let consumer = stream.map(|stream| CugeoGeometryCudfCudaConsumer {
            device_ordinal: self.cuda_context.device_ordinal,
            cuda_context: self.cuda_context.cuda_context,
            consumer_stream: stream,
            context_identity: self.cuda_context.context_identity,
            ..CugeoGeometryCudfCudaConsumer::new()
        });
        let mut schema = ArrowSchema::default();
        let mut array = ArrowDeviceArray::default();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the result is live, the consumer (when bound) names a stream
        // the caller keeps live, and the two output roots are distinct.
        let status = unsafe {
            (self.image.symbols.result_export_arrow_device)(
                self.raw,
                consumer.as_ref().map_or(ptr::null(), |value| value),
                &options,
                &mut schema,
                &mut array,
                &mut diagnostic,
            )
        };
        let export = NativeArrowDeviceExport {
            _image: Arc::clone(&self.image),
            schema,
            array,
        };
        check_status(
            "cugeo_geometry_cudf_result_export_arrow_device",
            status,
            &diagnostic,
        )?;
        if export.schema.release.is_none() || export.array.array.release.is_none() {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_export_arrow_device",
                "native Arrow export returned a released root",
            ));
        }
        let mut export = export;
        count_schema(&mut export.schema);
        Ok(export)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        count_schema, hold_root, lend_schema, live_device_export_schemas, ArrowArray, ArrowSchema,
        ExportHold,
    };
    use std::{
        ptr,
        sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            Arc,
        },
    };

    /// The release calls each fake root counts.
    #[derive(Default)]
    struct Releases {
        schema: AtomicUsize,
        array: AtomicUsize,
        child: AtomicUsize,
    }

    impl Releases {
        fn counts(&self) -> (usize, usize, usize) {
            (
                self.schema.load(Ordering::SeqCst),
                self.array.load(Ordering::SeqCst),
                self.child.load(Ordering::SeqCst),
            )
        }
    }

    unsafe extern "C" fn release_schema_root(schema: *mut ArrowSchema) {
        // SAFETY: the fake root's private data is the test's live Releases.
        let schema = unsafe { &mut *schema };
        let releases = unsafe { &*schema.private_data.cast::<Releases>() };
        releases.schema.fetch_add(1, Ordering::SeqCst);
        schema.release = None;
    }

    unsafe extern "C" fn release_child(child: *mut ArrowArray) {
        // SAFETY: as for release_schema_root.
        let child = unsafe { &mut *child };
        let releases = unsafe { &*child.private_data.cast::<Releases>() };
        releases.child.fetch_add(1, Ordering::SeqCst);
        child.release = None;
    }

    /// As the Arrow C Data interface requires: releases the child still in
    /// the root, not one moved out of it.
    unsafe extern "C" fn release_array_root(root: *mut ArrowArray) {
        // SAFETY: as for release_schema_root; the root names one child.
        let root = unsafe { &mut *root };
        let child = unsafe { &mut **root.children };
        if let Some(release) = child.release {
            unsafe { release(child) };
        }
        let releases = unsafe { &*root.private_data.cast::<Releases>() };
        releases.array.fetch_add(1, Ordering::SeqCst);
        root.release = None;
    }

    /// A schema root and an array root with one child, as a producer
    /// publishes them.
    struct Roots {
        releases: Box<Releases>,
        schema: ArrowSchema,
        array: ArrowArray,
        _child: Box<ArrowArray>,
        _children: Box<[*mut ArrowArray; 1]>,
    }

    impl Roots {
        fn new() -> Self {
            let releases = Box::<Releases>::default();
            let private = ptr::from_ref(releases.as_ref()).cast_mut().cast();
            let mut child = Box::new(ArrowArray {
                release: Some(release_child),
                private_data: private,
                ..ArrowArray::default()
            });
            let mut children = Box::new([ptr::from_mut(child.as_mut())]);
            Self {
                schema: ArrowSchema {
                    format: c"+s".as_ptr(),
                    n_children: 1,
                    release: Some(release_schema_root),
                    private_data: private,
                    ..ArrowSchema::default()
                },
                array: ArrowArray {
                    n_children: 1,
                    children: children.as_mut_ptr(),
                    release: Some(release_array_root),
                    private_data: private,
                    ..ArrowArray::default()
                },
                releases,
                _child: child,
                _children: children,
            }
        }

        fn release_array(&mut self) {
            let release = self.array.release.expect("live array root");
            // SAFETY: the test releases its live array root once.
            unsafe { release(&mut self.array) };
        }
    }

    fn release_lent(lent: &mut ArrowSchema) {
        let release = lent.release.expect("live lent root");
        // SAFETY: the test releases its live lent root once.
        unsafe { release(lent) };
        assert!(lent.release.is_none());
    }

    /// `ExportHold`: a panic in the hold's drop is contained, and the array
    /// root and its child are released as without the hold.
    #[test]
    fn a_hold_whose_drop_panics_is_released_with_its_array() {
        struct PanicsOnDrop(Arc<AtomicBool>);
        impl Drop for PanicsOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
                panic!("the test hold's drop panicked");
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let mut roots = Roots::new();
        let held: ExportHold = Arc::new(PanicsOnDrop(dropped.clone()));
        hold_root(&mut roots.array, &held);
        drop(held);
        roots.release_array();
        assert!(dropped.load(Ordering::SeqCst), "the last holder dropped it");
        assert!(roots.array.release.is_none());
        assert_eq!(roots.releases.counts(), (0, 1, 1));
    }

    #[test]
    fn a_hold_whose_drop_panics_with_a_payload_whose_drop_panics_is_released() {
        struct PanicsOnDrop;
        impl Drop for PanicsOnDrop {
            fn drop(&mut self) {
                std::panic::panic_any(crate::error::PanicsWhenDropped);
            }
        }
        let mut roots = Roots::new();
        let held: ExportHold = Arc::new(PanicsOnDrop);
        hold_root(&mut roots.array, &held);
        drop(held);
        roots.release_array();
        assert!(roots.array.release.is_none());
        assert_eq!(roots.releases.counts(), (0, 1, 1));
    }

    #[test]
    fn the_array_release_releases_the_lent_schema_once() {
        let mut roots = Roots::new();
        let mut lent = lend_schema(&mut roots.schema, &mut roots.array);
        assert!(roots.schema.release.is_none());
        assert_eq!(lent.format, c"+s".as_ptr());
        assert_eq!(lent.n_children, 1);
        assert!(lent.private_data.is_null());
        assert_eq!(roots.releases.counts(), (0, 0, 0));
        roots.release_array();
        assert_eq!(roots.releases.counts(), (1, 1, 1));
        release_lent(&mut lent);
        assert_eq!(roots.releases.counts(), (1, 1, 1));
    }

    #[test]
    fn releasing_the_lent_schema_first_releases_nothing_else() {
        let mut roots = Roots::new();
        let mut lent = lend_schema(&mut roots.schema, &mut roots.array);
        release_lent(&mut lent);
        assert_eq!(roots.releases.counts(), (0, 0, 0));
        roots.release_array();
        assert_eq!(roots.releases.counts(), (1, 1, 1));
    }

    #[test]
    fn a_child_moved_out_keeps_the_schema_until_its_release() {
        let mut roots = Roots::new();
        let mut lent = lend_schema(&mut roots.schema, &mut roots.array);
        // SAFETY: the Arrow C Data interface's move: copy the child out and
        // mark the slot released.
        let slot = unsafe { &mut **roots.array.children };
        let mut moved = unsafe { ptr::read(slot) };
        slot.release = None;
        roots.release_array();
        assert_eq!(roots.releases.counts(), (0, 1, 0));
        let release = moved.release.expect("live moved child");
        // SAFETY: the test releases the moved child once.
        unsafe { release(&mut moved) };
        assert_eq!(roots.releases.counts(), (1, 1, 1));
        release_lent(&mut lent);
        assert_eq!(roots.releases.counts(), (1, 1, 1));
    }

    #[test]
    fn lending_beside_a_released_array_changes_nothing() {
        let mut roots = Roots::new();
        roots.release_array();
        let lent = lend_schema(&mut roots.schema, &mut roots.array);
        assert!(lent.release.is_none());
        assert!(roots.schema.release.is_some());
        let release = roots.schema.release.expect("live schema root");
        // SAFETY: the test releases its live schema root once.
        unsafe { release(&mut roots.schema) };
        assert_eq!(roots.releases.counts(), (1, 1, 1));
    }

    #[test]
    fn a_counted_schema_stays_counted_until_its_owner_releases_it() {
        // No other test counts a schema, so the process-wide count moves
        // only with this one.
        let before = live_device_export_schemas();
        let mut roots = Roots::new();
        count_schema(&mut roots.schema);
        assert_eq!(live_device_export_schemas(), before + 1);
        let mut lent = lend_schema(&mut roots.schema, &mut roots.array);
        release_lent(&mut lent);
        assert_eq!(live_device_export_schemas(), before + 1);
        assert_eq!(roots.releases.counts(), (0, 0, 0));
        roots.release_array();
        assert_eq!(live_device_export_schemas(), before);
        assert_eq!(roots.releases.counts(), (1, 1, 1));
    }
}
