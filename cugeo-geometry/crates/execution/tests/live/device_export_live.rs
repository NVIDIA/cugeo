// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The Arrow C Device export of session results on the GPU, checked cell by
//! cell against the same result's host export.
//!
//! Every test runs on the process device pool and again on a caller's device
//! pool (`support/caller_device_pool.rs`) the session allocates from.
//!
//! Cells compare exactly: the device copy of each value against the host
//! export's bytes; a Decimal's host text is compared as its scaled integer.
//! Rows of the over-2-GiB column that start past the 2^31 offset also
//! compare with the zone file's WKB rewritten in little-endian byte order.

use crate::caller_device_pool;

use caller_device_pool::CallerDevicePool;
use cugeo_geometry_execution::{
    data::{
        arrow::{ArrowArray, ArrowSchema, ARROW_FLAG_NULLABLE},
        HostColumnValues,
    },
    file_query::ResultGeometryEncoding,
    grouped_request::GroupedHostResult,
    native_grouped_request::{
        ArrowDecimalWidth, HostResultColumn, HostResultValues, NativeArrowDeviceExport,
    },
    query_cli::{write_tsv, NativeQueryBootstrap, QuerySession, SessionMemory, SessionResult},
    source::LocalFileCatalog,
};
use cugeo_geometry_plan::{DataType, Field, PropertyState, TimeUnit};
use libloading::Library;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::CStr,
    fmt::Write,
    os::raw::c_void,
    path::PathBuf,
    sync::Arc,
};

const ALL_TYPES: &str = "SELECT id, b, i4, i8, f8, d10, d18, d18 * d18 AS n, t, bin, \
     ST_GeomFromWKB(geom) AS g, dt, ts_ms, ts_us, ts_us - ts_ms AS dur \
     FROM v ORDER BY id";
const CALLER_POOL_MAX_BYTES: u64 = 16 << 30;

type CuCtxPushCurrent = unsafe extern "C" fn(usize) -> i32;
type CuCtxPopCurrent = unsafe extern "C" fn(*mut usize) -> i32;
type CuMemcpyDtoHAsync = unsafe extern "C" fn(*mut c_void, u64, usize, usize) -> i32;
type CuStreamSynchronize = unsafe extern "C" fn(usize) -> i32;
type CuEventSynchronize = unsafe extern "C" fn(usize) -> i32;
type CuStreamCreate = unsafe extern "C" fn(*mut usize, u32) -> i32;
type CuStreamDestroy = unsafe extern "C" fn(usize) -> i32;
type CuStreamBeginCapture = unsafe extern "C" fn(usize, u32) -> i32;
type CuStreamEndCapture = unsafe extern "C" fn(usize, *mut usize) -> i32;
type CuStreamIsCapturing = unsafe extern "C" fn(usize, *mut u32) -> i32;
type CuGraphDestroy = unsafe extern "C" fn(usize) -> i32;
type CuThreadExchangeStreamCaptureMode = unsafe extern "C" fn(*mut u32) -> i32;

// Thread-local, not global: a global-mode capture would fail the other tests
// this harness runs on other threads. Either mode prohibits a synchronization
// on the capturing thread unless that thread is in relaxed mode.
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 1;
const CU_STREAM_CAPTURE_MODE_RELAXED: u32 = 2;
const CU_STREAM_CAPTURE_STATUS_ACTIVE: u32 = 1;

/// Where a test reads an export: the result's CUDA context and the stream the
/// reads run on (0, the legacy default stream, for an unbound export; the
/// bound stream otherwise, so the release that synchronizes it orders them).
#[derive(Clone, Copy)]
struct Device {
    context: usize,
    stream: usize,
}

struct CudaDriver {
    library: Library,
}

impl CudaDriver {
    fn load() -> Self {
        // SAFETY: libcuda is the process CUDA driver the native backend uses;
        // the library stays loaded for every call resolved below.
        let library = unsafe { Library::new("libcuda.so.1") }
            .expect("live execution requires the CUDA driver library");
        Self { library }
    }

    fn call<F: Copy>(&self, name: &[u8]) -> F {
        // SAFETY: each name is the CUDA driver entry point of type `F`.
        *unsafe { self.library.get::<F>(name) }
            .unwrap_or_else(|_| panic!("CUDA driver is missing {name:?}"))
    }

    /// Run `body` with `context` current on this thread.
    fn in_context<T>(&self, context: usize, body: impl FnOnce() -> T) -> T {
        // SAFETY: `context` is the live CUDA context a result retains.
        let status = unsafe { self.call::<CuCtxPushCurrent>(b"cuCtxPushCurrent_v2\0")(context) };
        assert_eq!(status, 0, "cuCtxPushCurrent_v2 failed with {status}");
        let output = body();
        let mut popped = 0;
        // SAFETY: paired with the push above; the output storage is live.
        let status = unsafe { self.call::<CuCtxPopCurrent>(b"cuCtxPopCurrent_v2\0")(&mut popped) };
        assert_eq!(status, 0, "cuCtxPopCurrent_v2 failed with {status}");
        output
    }

    /// `bytes` bytes at device address `source`, copied on `at.stream` and
    /// complete on return.
    fn copy(&self, at: Device, source: *const c_void, bytes: usize) -> Vec<u8> {
        let mut host = vec![0u8; bytes];
        if bytes == 0 {
            return host;
        }
        assert!(!source.is_null(), "a nonempty device buffer has no address");
        self.in_context(at.context, || {
            // SAFETY: `source` names `bytes` live device bytes of a root the
            // caller holds; `host` is writable for `bytes` and outlives the
            // synchronization below.
            let status = unsafe {
                self.call::<CuMemcpyDtoHAsync>(b"cuMemcpyDtoHAsync_v2\0")(
                    host.as_mut_ptr().cast(),
                    source as usize as u64,
                    bytes,
                    at.stream,
                )
            };
            assert_eq!(status, 0, "cuMemcpyDtoHAsync_v2 failed with {status}");
            // SAFETY: `at.stream` is a live stream of `at.context`.
            let status =
                unsafe { self.call::<CuStreamSynchronize>(b"cuStreamSynchronize\0")(at.stream) };
            assert_eq!(status, 0, "cuStreamSynchronize failed with {status}");
        });
        host
    }

    fn wait_event(&self, context: usize, event: *mut c_void) {
        assert!(!event.is_null(), "an unbound export has no sync_event");
        self.in_context(context, || {
            // SAFETY: an unbound export's sync_event addresses a live CUevent.
            let status = unsafe {
                self.call::<CuEventSynchronize>(b"cuEventSynchronize\0")(*event.cast::<usize>())
            };
            assert_eq!(status, 0, "cuEventSynchronize failed with {status}");
        });
    }

    fn create_stream(&self, context: usize) -> usize {
        self.in_context(context, || {
            let mut stream = 0;
            // SAFETY: the output storage is live; flag 1 is non-blocking.
            let status =
                unsafe { self.call::<CuStreamCreate>(b"cuStreamCreate\0")(&mut stream, 1) };
            assert_eq!(status, 0, "cuStreamCreate failed with {status}");
            stream
        })
    }

    /// Begin a thread-local capture of `stream` on this thread.
    fn begin_capture(&self, context: usize, stream: usize) {
        self.in_context(context, || {
            // SAFETY: `stream` is a live, non-capturing stream of `context`.
            let status = unsafe {
                self.call::<CuStreamBeginCapture>(b"cuStreamBeginCapture_v2\0")(
                    stream,
                    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            };
            assert_eq!(status, 0, "cuStreamBeginCapture_v2 failed with {status}");
        });
    }

    /// Run `body` with this thread in relaxed capture mode, so the test's own
    /// copies and synchronizations do not end a capture on this thread.
    fn relaxed<T>(&self, body: impl FnOnce() -> T) -> T {
        let exchange =
            self.call::<CuThreadExchangeStreamCaptureMode>(b"cuThreadExchangeStreamCaptureMode\0");
        let mut mode = CU_STREAM_CAPTURE_MODE_RELAXED;
        // SAFETY: the output storage is live.
        let status = unsafe { exchange(&mut mode) };
        assert_eq!(
            status, 0,
            "cuThreadExchangeStreamCaptureMode failed with {status}"
        );
        let output = body();
        // SAFETY: as above; restores the mode the first exchange returned.
        let status = unsafe { exchange(&mut mode) };
        assert_eq!(
            status, 0,
            "cuThreadExchangeStreamCaptureMode failed with {status}"
        );
        output
    }

    fn capture_status(&self, context: usize, stream: usize) -> u32 {
        self.in_context(context, || {
            let mut capture = u32::MAX;
            // SAFETY: `stream` is live; the output storage is live.
            let status = unsafe {
                self.call::<CuStreamIsCapturing>(b"cuStreamIsCapturing\0")(stream, &mut capture)
            };
            assert_eq!(status, 0, "cuStreamIsCapturing failed with {status}");
            capture
        })
    }

    /// End the capture of `stream` and destroy its graph; the driver status.
    fn end_capture(&self, context: usize, stream: usize) -> i32 {
        self.in_context(context, || {
            let mut graph = 0;
            // SAFETY: `stream` is capturing on this thread; the output is live.
            let status = unsafe {
                self.call::<CuStreamEndCapture>(b"cuStreamEndCapture\0")(stream, &mut graph)
            };
            if graph != 0 {
                // SAFETY: the capture produced `graph`, which nothing else holds.
                let destroyed = unsafe { self.call::<CuGraphDestroy>(b"cuGraphDestroy\0")(graph) };
                assert_eq!(destroyed, 0, "cuGraphDestroy failed with {destroyed}");
            }
            status
        })
    }

    fn destroy_stream(&self, context: usize, stream: usize) {
        self.in_context(context, || {
            // SAFETY: `stream` was created above and no root names it any more.
            let status = unsafe { self.call::<CuStreamDestroy>(b"cuStreamDestroy_v2\0")(stream) };
            assert_eq!(status, 0, "cuStreamDestroy_v2 failed with {status}");
        });
    }
}

fn fixture() -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file(
            "v",
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/device-export/values.parquet"),
        )
        .unwrap();
    catalog
}

fn session(memory: &SessionMemory) -> QuerySession {
    QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        memory.clone(),
    )
    .unwrap()
}

/// Runs `test` on the process device pool, then on a caller's pool, which
/// must get every byte back and be released once `test` has dropped its
/// sessions, results and exports.
fn each_memory(mut test: impl FnMut(&SessionMemory)) {
    test(&SessionMemory::default());
    let pool = CallerDevicePool::new(CALLER_POOL_MAX_BYTES);
    test(&SessionMemory {
        device_memory_limit_bytes: 0,
        device_allocator: Some(pool.allocator()),
        device_reserve: None,
    });
    assert!(
        pool.peak_bytes() > 0,
        "the session allocated from the caller's pool"
    );
    assert_eq!(pool.live(), (0, 0), "the caller's pool got every byte back");
    assert_eq!(
        std::sync::Arc::strong_count(&pool),
        1,
        "the native context released the caller's pool"
    );
}

fn run(
    session: &mut QuerySession,
    sql: &str,
    catalog: &LocalFileCatalog,
    encoding: ResultGeometryEncoding,
) -> SessionResult {
    session
        .execute(sql, catalog, encoding)
        .unwrap_or_else(|error| panic!("{sql}: {error}"))
}

/// One exported field: its schema and each row's value bytes (NULL as None).
#[derive(Debug, PartialEq)]
struct DeviceColumn {
    name: String,
    format: String,
    metadata: BTreeMap<String, String>,
    cells: Vec<Option<Vec<u8>>>,
}

fn text(pointer: *const std::os::raw::c_char) -> String {
    assert!(!pointer.is_null());
    // SAFETY: a live root's format and name are NUL-terminated strings.
    unsafe { CStr::from_ptr(pointer) }
        .to_str()
        .unwrap()
        .to_owned()
}

pub(super) fn metadata(blob: *const std::os::raw::c_char) -> BTreeMap<String, String> {
    let mut entries = BTreeMap::new();
    if blob.is_null() {
        return entries;
    }
    // Arrow C metadata is an int32 pair count, then int32-length prefixed
    // keys and values, all inside the live schema.
    let mut at = blob.cast::<u8>();
    let count = read_int32(&mut at);
    for _ in 0..count {
        let key = read_string(&mut at);
        let value = read_string(&mut at);
        entries.insert(key, value);
    }
    entries
}

fn read_int32(at: &mut *const u8) -> usize {
    // SAFETY: `at` addresses an int32 inside a live metadata blob.
    let value = unsafe { at.cast::<i32>().read_unaligned() };
    // SAFETY: the blob continues after the int32.
    *at = unsafe { at.add(4) };
    usize::try_from(value).unwrap()
}

fn read_string(at: &mut *const u8) -> String {
    let size = read_int32(at);
    // SAFETY: `size` bytes of the live blob follow the length prefix.
    let bytes = unsafe { std::slice::from_raw_parts(*at, size) };
    // SAFETY: the blob continues after the string.
    *at = unsafe { at.add(size) };
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[derive(Debug, PartialEq)]
struct SchemaDescription {
    format: String,
    name: Option<String>,
    metadata: BTreeMap<String, String>,
    flags: i64,
    children: Vec<SchemaDescription>,
    dictionary: Option<Box<SchemaDescription>>,
}

fn describe_schema(schema: &ArrowSchema) -> SchemaDescription {
    assert!(schema.release.is_some());
    let children = usize::try_from(schema.n_children).unwrap();
    assert!(children == 0 || !schema.children.is_null());
    SchemaDescription {
        format: text(schema.format),
        name: (!schema.name.is_null()).then(|| text(schema.name)),
        metadata: metadata(schema.metadata),
        flags: schema.flags,
        children: (0..children)
            .map(|index| {
                // SAFETY: the live Arrow schema names n_children live nodes.
                describe_schema(unsafe { &**schema.children.add(index) })
            })
            .collect(),
        dictionary: (!schema.dictionary.is_null()).then(|| {
            // SAFETY: a nonnull dictionary belongs to the live schema.
            Box::new(describe_schema(unsafe { &*schema.dictionary }))
        }),
    }
}

fn assert_expected_schema(
    schema: &SchemaDescription,
    fields: &[Field],
    iso: bool,
    decimal_width: ArrowDecimalWidth,
) {
    assert_eq!(schema.format, "+s");
    assert_eq!(schema.flags, 0);
    assert!(schema.dictionary.is_none());
    assert_eq!(schema.children.len(), fields.len());
    for (child, field) in schema.children.iter().zip(fields) {
        assert_eq!(child.name.as_deref(), Some(field.name.as_str()));
        let (format, extra) =
            expected_format(&field.name, &field.value_type.data, iso, decimal_width);
        assert_eq!(child.format, format, "{}", field.name);
        assert_eq!(
            child.flags,
            if field.value_type.nullable {
                ARROW_FLAG_NULLABLE
            } else {
                0
            },
            "{}",
            field.name
        );
        assert!(child.children.is_empty() && child.dictionary.is_none());
        let mut expected = BTreeMap::from([("spatial-cudf.field-id".into(), field.id.to_string())]);
        for identity in ["column-owner", "column-version"] {
            let mut words = [0u64; 2];
            for (index, suffix) in ["hi", "lo"].into_iter().enumerate() {
                let key = format!("spatial-cudf.{identity}-{suffix}");
                let word = child
                    .metadata
                    .get(&key)
                    .expect("schema identity metadata")
                    .parse::<u64>()
                    .expect("schema identities are decimal uint64 words");
                words[index] = word;
                expected.insert(key, word.to_string());
            }
            assert_ne!(words, [0, 0], "{} {identity}", field.name);
        }
        if let Some((key, value)) = extra {
            expected.insert(key.into(), value.into());
        }
        if iso && matches!(field.value_type.data, DataType::Geometry(_)) {
            expected.insert("ARROW:extension:metadata".into(), "{}".into());
        }
        if !iso && unknown_crs(&field.value_type.data) {
            expected.insert("ARROW:extension:name".into(), "geoarrow.wkb".into());
            expected.insert("ARROW:extension:metadata".into(), "{\"crs\":null}".into());
        }
        assert_eq!(child.metadata, expected, "{}", field.name);
    }
}

fn schema_survives_refused_array_allocation() {
    let resource = CallerDevicePool::new(CALLER_POOL_MAX_BYTES);
    for predicate in ["", " WHERE id < 0"] {
        let memory = SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: Some(resource.allocator()),
            device_reserve: None,
        };
        let mut session = session(&memory);
        let mut result = run(
            &mut session,
            &format!("SELECT b, t, bin, ST_GeomFromWKB(geom) AS g FROM v{predicate}"),
            &fixture(),
            ResultGeometryEncoding::Ewkb,
        );
        eprintln!(
            "schema refusal fixture preparation peak: {} bytes",
            resource.peak_bytes()
        );
        let before = resource.live();
        let refusals = resource.refusals();
        resource.set_refuses_allocations(true);
        let schema = result
            .arrow_schema()
            .expect("schema needs no device allocation");
        // cugeo_geometry_cudf_result_export_arrow_schema promises no device buffers.
        assert_eq!(resource.refusals(), refusals);
        assert_eq!(resource.live(), before);
        let expected = describe_schema(schema.schema());
        assert_expected_schema(
            &expected,
            result.fields(),
            false,
            ArrowDecimalWidth::ByPrecision,
        );
        // SAFETY: unbound array export names no caller stream.
        let failure = unsafe { result.export_device(None) }
            .err()
            .expect("the allocator refuses Boolean or empty offsets storage");
        assert!(matches!(
            failure.status(),
            Some(
                cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
                    | cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
            )
        ));
        assert_ne!(resource.refusals(), refusals);
        assert_eq!(resource.live(), before, "failed array export is atomic");
        drop(result);
        drop(session);
        drop(memory);
        assert_eq!(resource.live(), (0, 0));
        assert_eq!(
            describe_schema(schema.schema()),
            expected,
            "the host schema copy is independent of the session"
        );
        resource.set_refuses_allocations(false);
    }
    assert_eq!(
        Arc::strong_count(&resource),
        1,
        "native contexts released the allocator owner"
    );
}

fn bit(bitmap: &[u8], row: usize) -> bool {
    bitmap[row / 8] & (1 << (row % 8)) != 0
}

/// The value width of a fixed-width Arrow format; None for an offsets type.
fn width(format: &str) -> Option<usize> {
    match format {
        "U" | "Z" => None,
        "i" | "tdD" => Some(4),
        "l" | "g" | "tDm" | "tDu" => Some(8),
        format if format.starts_with("d:") && !format.ends_with(",64") => Some(16),
        format if format.starts_with("ts") || format.starts_with("d:") => Some(8),
        other => panic!("unexpected exported format {other}"),
    }
}

/// Every field of `export`, copied from the device.
fn read(driver: &CudaDriver, at: Device, export: &NativeArrowDeviceExport) -> Vec<DeviceColumn> {
    read_fields(driver, at, export, |_| true)
}

/// The fields of `export` whose ordinal `keep` accepts, copied from the device.
fn read_fields(
    driver: &CudaDriver,
    at: Device,
    export: &NativeArrowDeviceExport,
    keep: impl Fn(usize) -> bool,
) -> Vec<DeviceColumn> {
    let schema = export.schema();
    let device = export.device_array();
    assert_eq!(text(schema.format), "+s");
    assert_eq!(device.device_type, 2, "ARROW_DEVICE_CUDA");
    let root = &device.array;
    assert_eq!(root.n_children, schema.n_children);
    assert_eq!(root.offset, 0);
    let rows = usize::try_from(root.length).unwrap();
    (0..usize::try_from(schema.n_children).unwrap())
        .filter(|&index| keep(index))
        .map(|index| {
            // SAFETY: a live struct root has n_children live children.
            let (field, array): (&ArrowSchema, &ArrowArray) =
                unsafe { (&**schema.children.add(index), &**root.children.add(index)) };
            assert_eq!(usize::try_from(array.length).unwrap(), rows);
            assert_eq!(array.offset, 0);
            let format = text(field.format);
            // SAFETY: a live array has n_buffers buffer addresses.
            let buffers = unsafe {
                std::slice::from_raw_parts(array.buffers, usize::try_from(array.n_buffers).unwrap())
            };
            let validity =
                (!buffers[0].is_null()).then(|| driver.copy(at, buffers[0], rows.div_ceil(8)));
            let valid = |row| validity.as_ref().is_none_or(|bitmap| bit(bitmap, row));
            let nulls = (0..rows).filter(|&row| !valid(row)).count();
            assert_eq!(array.null_count, i64::try_from(nulls).unwrap(), "{format}");
            let cells = if format == "b" {
                assert_eq!(buffers.len(), 2);
                let values = driver.copy(at, buffers[1], rows.div_ceil(8));
                (0..rows)
                    .map(|row| valid(row).then(|| vec![u8::from(bit(&values, row))]))
                    .collect()
            } else if let Some(width) = width(&format) {
                assert_eq!(buffers.len(), 2);
                let values = driver.copy(at, buffers[1], rows * width);
                (0..rows)
                    .map(|row| valid(row).then(|| values[row * width..(row + 1) * width].to_vec()))
                    .collect()
            } else {
                assert_eq!(buffers.len(), 3);
                let offsets: Vec<i64> = driver
                    .copy(at, buffers[1], (rows + 1) * 8)
                    .chunks_exact(8)
                    .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
                    .collect();
                assert_eq!(offsets[0], 0);
                let chars = driver.copy(at, buffers[2], usize::try_from(offsets[rows]).unwrap());
                (0..rows)
                    .map(|row| {
                        valid(row).then(|| {
                            chars[offsets[row] as usize..offsets[row + 1] as usize].to_vec()
                        })
                    })
                    .collect()
            };
            DeviceColumn {
                name: text(field.name),
                format,
                metadata: metadata(field.metadata),
                cells,
            }
        })
        .collect()
}

/// The bytes one value of a Decimal of `precision` exports with at
/// `decimal_width`.
fn decimal_value_bytes(precision: u8, decimal_width: ArrowDecimalWidth) -> usize {
    match decimal_width {
        ArrowDecimalWidth::ByPrecision if precision <= 18 => 8,
        _ => 16,
    }
}

/// A Decimal's host text as its scaled integer's `bytes` little-endian bytes.
fn decimal_bytes(text: &str, scale: u8, bytes: usize) -> Vec<u8> {
    let (integer, fraction) = text.split_once('.').unwrap_or((text, ""));
    assert_eq!(fraction.len(), usize::from(scale), "{text}");
    let value = format!("{integer}{fraction}").parse::<i128>().unwrap();
    match bytes {
        8 => i64::try_from(value).unwrap().to_le_bytes().to_vec(),
        _ => value.to_le_bytes().to_vec(),
    }
}

/// The host export's cells in the byte form of a device copy at
/// `decimal_width`.
fn host_cells(
    host: &GroupedHostResult,
    decimal_width: ArrowDecimalWidth,
) -> Vec<(String, Vec<Option<Vec<u8>>>)> {
    host_fields(host, decimal_width, |_| true)
}

/// [`host_cells`] of the columns whose ordinal `keep` accepts.
fn host_fields(
    host: &GroupedHostResult,
    decimal_width: ArrowDecimalWidth,
    keep: impl Fn(usize) -> bool,
) -> Vec<(String, Vec<Option<Vec<u8>>>)> {
    host.columns()
        .iter()
        .enumerate()
        .filter(|&(index, _)| keep(index))
        .map(|(_, column)| {
            let rows = usize::try_from(host.row_count()).unwrap();
            let valid = |row: usize| column.validity().is_none_or(|validity| validity[row] != 0);
            let data = &column.field().value_type.data;
            let value = |row: usize| -> Vec<u8> {
                match column.values() {
                    HostColumnValues::Boolean(values) => vec![values[row]],
                    HostColumnValues::Int32(values) => values[row].to_le_bytes().to_vec(),
                    HostColumnValues::Int64(values) => values[row].to_le_bytes().to_vec(),
                    HostColumnValues::Float64(values) => values[row].to_le_bytes().to_vec(),
                    HostColumnValues::Text(values) => match data {
                        DataType::Decimal { precision, scale } => decimal_bytes(
                            &values[row],
                            *scale,
                            decimal_value_bytes(*precision, decimal_width),
                        ),
                        _ => values[row].as_bytes().to_vec(),
                    },
                    HostColumnValues::Binary(values) => values[row].clone(),
                }
            };
            (
                column.field().name.clone(),
                (0..rows)
                    .map(|row| valid(row).then(|| value(row)))
                    .collect(),
            )
        })
        .collect()
}

/// The Arrow format and type metadata field `name` of `data` exports with.
/// Sources admit no UTC-adjusted timestamp, so none exports as `ts?:UTC`.
fn expected_format(
    name: &str,
    data: &DataType,
    iso: bool,
    decimal_width: ArrowDecimalWidth,
) -> (String, Option<(&'static str, &'static str)>) {
    let unit = |unit: &TimeUnit| match unit {
        TimeUnit::Millisecond => 'm',
        TimeUnit::Microsecond => 'u',
    };
    match data {
        DataType::Boolean => ("b".into(), None),
        DataType::Int32 => ("i".into(), None),
        DataType::Int64 => ("l".into(), None),
        DataType::Float64 => ("g".into(), None),
        DataType::Decimal { precision, scale } => {
            match decimal_value_bytes(*precision, decimal_width) {
                8 => (format!("d:{precision},{scale},64"), None),
                _ => (format!("d:{precision},{scale}"), None),
            }
        }
        DataType::Numeric => ("U".into(), Some(("spatial-cudf.logical-type", "numeric"))),
        DataType::Text { .. } => ("U".into(), None),
        DataType::Binary => ("Z".into(), None),
        DataType::Geometry(_) if iso => {
            ("Z".into(), Some(("ARROW:extension:name", "geoarrow.wkb")))
        }
        DataType::Geometry(_) => ("Z".into(), Some(("spatial-cudf.geometry-encoding", "ewkb"))),
        DataType::Date => ("tdD".into(), None),
        DataType::Duration { unit: u } => (format!("tD{}", unit(u)), None),
        DataType::Timestamp { unit: u } => (format!("ts{}:", unit(u)), None),
        other => panic!("{name}: no stored result type {other:?}"),
    }
}

/// Whether `data` is Geometry of Unknown CRS. Its EWKB export publishing
/// SRID 0 also carries `geoarrow.wkb` with `{"crs":null}`
/// (backends/cudf/contracts/geometry-results.md); every fixture WKB
/// row lacks an SRID, so each such field here publishes SRID 0.
fn unknown_crs(data: &DataType) -> bool {
    matches!(data, DataType::Geometry(geometry) if geometry
        .properties
        .iter()
        .any(|property| property.id == "spatial:crs" && property.value == PropertyState::Unknown))
}

/// Export `result` (bound to `stream` or unbound), copy it, and check it
/// against the host export: names, formats, metadata and every cell.
fn check(
    driver: &CudaDriver,
    result: &mut SessionResult,
    stream: Option<usize>,
    iso: bool,
) -> Vec<DeviceColumn> {
    let context = result.cuda_context().cuda_context;
    // SAFETY: `stream` is a live stream of the result's context until the
    // export is dropped below.
    let export = unsafe { result.export_device(stream) }.unwrap();
    let schema = result.arrow_schema().unwrap();
    let metadata_description = describe_schema(schema.schema());
    assert_expected_schema(
        &metadata_description,
        result.fields(),
        iso,
        result.decimal_width(),
    );
    assert_eq!(
        metadata_description,
        describe_schema(export.schema()),
        "metadata-only schema agrees with the complete device schema"
    );
    if stream.is_none() {
        driver.wait_event(context, export.device_array().sync_event);
    }
    let device = read(
        driver,
        Device {
            context,
            stream: stream.unwrap_or(0),
        },
        &export,
    );
    drop(export);
    let host = result.export_host().unwrap();
    for column in host.columns() {
        let geometry = matches!(column.field().value_type.data, DataType::Geometry(_));
        let encoding = match iso {
            true => ResultGeometryEncoding::IsoWkb,
            false => ResultGeometryEncoding::Ewkb,
        };
        assert_eq!(
            column.geometry_encoding(),
            geometry.then_some(encoding),
            "{}",
            column.field().name
        );
    }
    let expected = host_cells(&host, result.decimal_width());
    assert_eq!(device.len(), expected.len());
    for ((column, field), (name, cells)) in device.iter().zip(result.fields()).zip(&expected) {
        assert_eq!(&column.name, name);
        let (format, extra) =
            expected_format(name, &field.value_type.data, iso, result.decimal_width());
        assert_eq!(column.format, format, "{name}");
        assert!(
            column.metadata.contains_key("spatial-cudf.field-id"),
            "{name}"
        );
        if let Some((key, value)) = extra {
            assert_eq!(
                column.metadata.get(key).map(String::as_str),
                Some(value),
                "{name}"
            );
        }
        assert_eq!(&column.cells, cells, "{name}");
    }
    device
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn every_type_round_trips_against_the_host_export() {
    each_memory(|memory| {
        let driver = CudaDriver::load();
        let catalog = fixture();
        let mut session = session(memory);

        let mut result = run(
            &mut session,
            ALL_TYPES,
            &catalog,
            ResultGeometryEncoding::Ewkb,
        );
        let ewkb = check(&driver, &mut result, None, false);
        assert_eq!(ewkb[0].cells.len(), 10);
        for column in &ewkb[1..] {
            assert_eq!(column.cells[9], None, "{}: row 9 is NULL", column.name);
        }
        let names: Vec<_> = ewkb.iter().map(|column| column.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "id", "b", "i4", "i8", "f8", "d10", "d18", "n", "t", "bin", "g", "dt", "ts_ms",
                "ts_us", "dur"
            ]
        );

        let mut iso = run(
            &mut session,
            ALL_TYPES,
            &catalog,
            ResultGeometryEncoding::IsoWkb,
        );
        let iso = check(&driver, &mut iso, None, true);
        // XY geometry with SRID 0 has the same EWKB and ISO WKB bytes.
        assert_eq!(iso[10].cells, ewkb[10].cells);

        let mut empty = run(
            &mut session,
            "SELECT t, bin, ST_GeomFromWKB(geom) AS g, i8 FROM v WHERE id < 0",
            &catalog,
            ResultGeometryEncoding::Ewkb,
        );
        assert!(check(&driver, &mut empty, None, false)
            .iter()
            .all(|column| column.cells.is_empty()));

        let mut nulls = run(
            &mut session,
            "SELECT ST_GeomFromWKB(geom) AS g, t FROM v WHERE geom IS NULL",
            &catalog,
            ResultGeometryEncoding::Ewkb,
        );
        let nulls = check(&driver, &mut nulls, None, false);
        assert_eq!(nulls[0].cells, [None]);

        let mut duplicates = run(
            &mut session,
            "SELECT id AS x, i4 AS x, t AS x FROM v ORDER BY id",
            &catalog,
            ResultGeometryEncoding::Ewkb,
        );
        let duplicates = check(&driver, &mut duplicates, None, false);
        assert!(duplicates.iter().all(|column| column.name == "x"));
    });
    schema_survives_refused_array_allocation();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exports_outlive_their_result_and_session_in_any_release_order() {
    each_memory(|memory| {
        let driver = CudaDriver::load();
        let catalog = fixture();
        let mut session = session(memory);
        let mut result = run(
            &mut session,
            ALL_TYPES,
            &catalog,
            ResultGeometryEncoding::Ewkb,
        );
        let context = result.cuda_context().cuda_context;
        let reference = check(&driver, &mut result, None, false);

        // Bound to a second stream of the result's context.
        let stream = driver.create_stream(context);
        assert_eq!(check(&driver, &mut result, Some(stream), false), reference);

        // Repeated exports live at once, released in either order and root by root.
        // SAFETY: unbound exports name no caller stream.
        let mut first = unsafe { result.export_device(None) }.unwrap();
        // SAFETY: as above.
        let mut second = unsafe { result.export_device(None) }.unwrap();
        driver.wait_event(context, first.device_array().sync_event);
        driver.wait_event(context, second.device_array().sync_event);
        first.release_device_array();
        assert_eq!(read_schema_names(&first), reference_names(&reference));
        assert_eq!(
            read(&driver, Device { context, stream: 0 }, &second),
            reference
        );
        second.release_schema();
        drop(first);
        drop(second);

        // Roots outlive the result and its session.
        // SAFETY: bound to `stream`, which outlives the export.
        let export = unsafe { result.export_device(Some(stream)) }.unwrap();
        drop(result);
        session.close();
        drop(session);
        assert_eq!(
            read(&driver, Device { context, stream }, &export),
            reference
        );
        let (mut schema, mut array) = export.into_roots();
        // SAFETY: into_roots handed over both live roots; each is released once.
        unsafe {
            cugeo_geometry_execution::data::arrow::release_device_array(&mut array);
            cugeo_geometry_execution::data::arrow::release_schema(&mut schema);
        }
        driver.destroy_stream(context, stream);
    });
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_child_moved_out_of_an_export_outlives_its_root_and_result() {
    each_memory(|memory| {
        for bound in [false, true] {
            moved_children_outlive_their_root(memory, bound);
        }
    });
}

/// Move both children out of an export (bound to a stream the test destroys
/// after the root's release, or unbound), release the roots and drop the
/// result, then read and release the children while other queries reuse the
/// context's memory. The session counts the result until the last child is
/// released, and the context stays usable.
fn moved_children_outlive_their_root(memory: &SessionMemory, bound: bool) {
    let driver = CudaDriver::load();
    let catalog = fixture();
    let mut session = session(memory);
    let mut result = run(
        &mut session,
        "SELECT id, b FROM v ORDER BY id",
        &catalog,
        ResultGeometryEncoding::Ewkb,
    );
    let retained = result.info().retained_device_bytes;
    let context = result.cuda_context().cuda_context;
    let stream = bound.then(|| driver.create_stream(context));
    let at = Device {
        context,
        stream: stream.unwrap_or(0),
    };
    // SAFETY: a bound `stream` is a live stream of the result's context until
    // it is destroyed below, after the array root's release.
    let export = unsafe { result.export_device(stream) }.unwrap();
    if !bound {
        driver.wait_event(context, export.device_array().sync_event);
    }
    let (mut schema, mut array) = export.into_roots();
    let rows = usize::try_from(array.array.length).unwrap();
    // Move both children out, as the Arrow C data interface allows: copy each
    // and mark its slot released. `id` aliases the result's values; `b` is a
    // bitmap the export allocated.
    // SAFETY: the root is live with two children.
    let mut moved: Vec<ArrowArray> = (0..2)
        .map(|slot| unsafe {
            let child = *array.array.children.add(slot);
            let copy = std::ptr::read(child);
            (*child).release = None;
            copy
        })
        .collect();
    let buffer = |at: Device, child: &ArrowArray, bytes: usize| {
        // SAFETY: a live child's buffer 1 holds its values.
        driver.copy(at, unsafe { *child.buffers.add(1) }, bytes)
    };
    let ids = buffer(at, &moved[0], rows * 8);
    let bits = buffer(at, &moved[1], rows.div_ceil(8));
    // SAFETY: into_roots handed over both live roots; each is released once.
    unsafe {
        cugeo_geometry_execution::data::arrow::release_device_array(&mut array);
        cugeo_geometry_execution::data::arrow::release_schema(&mut schema);
    }
    drop(result);
    assert_eq!(session.retained_device_bytes(), (retained, 1));
    if let Some(stream) = stream {
        driver.destroy_stream(context, stream);
    }
    let at = Device { context, stream: 0 };
    // Queries that allocate from the same context, with results kept, would
    // reuse freed storage.
    let churn: Vec<SessionResult> = (0..4)
        .map(|_| {
            run(
                &mut session,
                "SELECT id * 7 + 3 AS a, NOT b AS c FROM v ORDER BY id DESC",
                &catalog,
                ResultGeometryEncoding::Ewkb,
            )
        })
        .collect();
    assert_eq!(buffer(at, &moved[0], rows * 8), ids);
    assert_eq!(buffer(at, &moved[1], rows.div_ceil(8)), bits);
    assert_eq!(
        ids.chunks(8)
            .map(|value| i64::from_le_bytes(value.try_into().unwrap()))
            .collect::<Vec<_>>(),
        (0..rows as i64).collect::<Vec<_>>()
    );
    drop(churn);
    assert_eq!(session.retained_device_bytes(), (retained, 1));
    let (last, first) = moved.split_at_mut(1);
    // SAFETY: each moved child is live and released once.
    unsafe { first[0].release.unwrap()(&mut first[0]) };
    assert!(first[0].release.is_none());
    assert_eq!(session.retained_device_bytes(), (retained, 1));
    // SAFETY: as above.
    unsafe { last[0].release.unwrap()(&mut last[0]) };
    assert!(last[0].release.is_none());
    assert_eq!(session.retained_device_bytes(), (0, 0));
    // The last release retired the export cleanly: the context still runs
    // queries.
    drop(run(
        &mut session,
        "SELECT id FROM v ORDER BY id",
        &catalog,
        ResultGeometryEncoding::Ewkb,
    ));
    session.close();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exports_leave_a_stream_capture_intact() {
    each_memory(|memory| {
        let driver = CudaDriver::load();
        let catalog = fixture();
        let mut session = session(memory);
        let mut result = run(
            &mut session,
            ALL_TYPES,
            &catalog,
            ResultGeometryEncoding::Ewkb,
        );
        let context = result.cuda_context().cuda_context;
        let reference = check(&driver, &mut result, None, false);
        let capturing = driver.create_stream(context);
        // SAFETY: an unbound export names no caller stream.
        let export = unsafe { result.export_device(None) }.unwrap();
        driver.wait_event(context, export.device_array().sync_event);

        driver.begin_capture(context, capturing);
        // A capturing consumer stream is refused before the export waits on it.
        // SAFETY: `capturing` is a live stream of the result's context.
        let Err(refused) = (unsafe { result.export_device(Some(capturing)) }) else {
            panic!("a capturing consumer stream was exported to");
        };
        assert_eq!(
            refused.status(),
            Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT),
            "{refused}"
        );
        // An unbound export and the release of the last roots (the exports and
        // then the result) run on the capturing thread, where synchronizing
        // another stream is prohibited.
        // SAFETY: an unbound export names no caller stream.
        let during = unsafe { result.export_device(None) }.unwrap();
        let copied = driver.relaxed(|| {
            driver.wait_event(context, during.device_array().sync_event);
            read(&driver, Device { context, stream: 0 }, &during)
        });
        assert!(
            copied == reference,
            "an export made during the capture differs"
        );
        drop(result);
        drop(during);
        drop(export);
        assert_eq!(
            driver.capture_status(context, capturing),
            CU_STREAM_CAPTURE_STATUS_ACTIVE
        );
        assert_eq!(driver.end_capture(context, capturing), 0);

        // Neither quarantined the context. A new result has new column
        // identities, so its metadata differs.
        let cells = |columns: Vec<DeviceColumn>| -> Vec<(String, Vec<Option<Vec<u8>>>)> {
            columns
                .into_iter()
                .map(|column| (column.name, column.cells))
                .collect()
        };
        let mut again = run(
            &mut session,
            ALL_TYPES,
            &catalog,
            ResultGeometryEncoding::Ewkb,
        );
        let reference = cells(reference);
        assert!(cells(check(&driver, &mut again, None, false)) == reference);
        assert!(cells(check(&driver, &mut again, Some(capturing), false)) == reference);
        drop(again);
        driver.destroy_stream(context, capturing);
    });
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn iso_wkb_and_ewkb_match_postgis_byte_for_byte() {
    each_memory(|memory| {
        let driver = CudaDriver::load();
        let fixtures =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/device-export");
        let mut catalog = LocalFileCatalog::new();
        catalog
            .insert_file("planar", fixtures.join("planar.parquet"))
            .unwrap();
        let oracle: BTreeMap<String, BTreeMap<String, Vec<Option<String>>>> = serde_json::from_str(
            &std::fs::read_to_string(fixtures.join("geometry-postgis.json")).unwrap(),
        )
        .unwrap();
        let oracle = &oracle["planar"];
        let hex = |cells: &[Option<Vec<u8>>]| -> Vec<Option<String>> {
            cells
                .iter()
                .map(|cell| {
                    cell.as_ref().map(|bytes| {
                        bytes.iter().fold(String::new(), |mut text, byte| {
                            write!(text, "{byte:02x}").unwrap();
                            text
                        })
                    })
                })
                .collect()
        };
        let mut session = session(memory);
        // (requested encoding, the reference oracle, published as ISO WKB).
        let cases = [
            (ResultGeometryEncoding::IsoWkb, "iso_wkb", true),
            (ResultGeometryEncoding::Ewkb, "ewkb", false),
        ];
        for (encoding, expected, iso) in cases {
            let sql = "SELECT id, ST_GeomFromWKB(geom) AS g FROM planar ORDER BY id";
            let mut result = run(&mut session, sql, &catalog, encoding);
            let columns = check(&driver, &mut result, None, iso);
            assert_eq!(columns[1].name, "g");
            assert_eq!(hex(&columns[1].cells), oracle[expected], "{expected}");
            // One-argument ST_GeomFromWKB has Unknown CRS and the planar rows
            // carry no SRID, so both encodings publish SRID 0.
            let extension = columns[1].metadata.get("ARROW:extension:metadata");
            assert_eq!(
                extension.map(String::as_str),
                Some(if iso { "{}" } else { "{\"crs\":null}" }),
                "{expected}"
            );
        }
    });
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn decimal_widths_match_postgresql() {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wide-decimal");
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures.join("manifest.json")).unwrap())
            .unwrap();
    let cases: Vec<String> = manifest["width_cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| case.as_str().unwrap().to_owned())
        .collect();
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("d", fixtures.join("d.parquet"))
        .unwrap();
    each_memory(|memory| {
        let driver = CudaDriver::load();
        let mut published = BTreeSet::new();
        for decimal_width in [
            ArrowDecimalWidth::ByPrecision,
            ArrowDecimalWidth::Decimal128,
        ] {
            let mut session = session(memory).with_decimal_width(decimal_width);
            for case in &cases {
                let label = format!("{case} {decimal_width:?}");
                let sql = std::fs::read_to_string(fixtures.join(format!("{case}.sql"))).unwrap();
                let expected =
                    std::fs::read_to_string(fixtures.join(format!("{case}.tsv"))).unwrap();
                let mut result = run(
                    &mut session,
                    sql.trim_end(),
                    &catalog,
                    ResultGeometryEncoding::Ewkb,
                );
                assert_eq!(result.decimal_width(), decimal_width, "{label}");
                for field in result.fields() {
                    if let DataType::Decimal { precision, .. } = field.value_type.data {
                        published.insert((
                            format!("{decimal_width:?}"),
                            precision,
                            decimal_value_bytes(precision, decimal_width),
                        ));
                    }
                }
                let device = check(&driver, &mut result, None, false);
                let header: Vec<_> = device.iter().map(|column| column.name.as_str()).collect();
                let device_text = tsv(
                    &header,
                    device[0].cells.len(),
                    device.iter().map(|column| {
                        move |row: usize| {
                            column.cells[row]
                                .as_deref()
                                .map(|bytes| arrow_text(&column.format, bytes))
                        }
                    }),
                );
                assert_eq!(device_text, expected, "{label}: device export");

                let table = result.export_host_table(None).unwrap();
                let rows = usize::try_from(table.row_count()).unwrap();
                for column in table.columns() {
                    let stored = match column.values() {
                        HostResultValues::Decimal64 { .. } => Some(8),
                        HostResultValues::Decimal128 { .. } => Some(16),
                        _ => None,
                    };
                    let expected_bytes = match column.field().value_type.data {
                        DataType::Decimal { precision, .. } => {
                            Some(decimal_value_bytes(precision, decimal_width))
                        }
                        _ => None,
                    };
                    assert_eq!(stored, expected_bytes, "{label}: {}", column.field().name);
                }
                let host_table_text = tsv(
                    &header,
                    rows,
                    table
                        .columns()
                        .iter()
                        .map(|column| move |row: usize| host_table_cell(column, row)),
                );
                assert_eq!(host_table_text, expected, "{label}: host table");

                let mut host = Vec::new();
                write_tsv(&result.export_host().unwrap(), &mut host).unwrap();
                assert_eq!(
                    String::from_utf8(host).unwrap(),
                    expected,
                    "{label}: host export"
                );
            }
        }
        let expected: BTreeSet<_> = [1, 18, 19, 38]
            .into_iter()
            .flat_map(|precision| {
                [
                    ArrowDecimalWidth::ByPrecision,
                    ArrowDecimalWidth::Decimal128,
                ]
                .map(|width| {
                    (
                        format!("{width:?}"),
                        precision,
                        decimal_value_bytes(precision, width),
                    )
                })
            })
            .collect();
        assert!(
            expected.is_subset(&published),
            "the fixture published {published:?}, not every precision edge at both widths"
        );
    });
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn streamed_decimal_widths_match_postgresql() {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wide-decimal");
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures.join("manifest.json")).unwrap())
            .unwrap();
    let cases: Vec<String> = manifest["streamed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| case.as_str().unwrap().to_owned())
        .collect();
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("d", fixtures.join("d.parquet"))
        .unwrap();
    each_memory(|memory| {
        let driver = CudaDriver::load();
        let mut published = BTreeSet::new();
        for decimal_width in [
            ArrowDecimalWidth::ByPrecision,
            ArrowDecimalWidth::Decimal128,
        ] {
            let mut session = session(memory).with_decimal_width(decimal_width);
            for case in &cases {
                let label = format!("{case} {decimal_width:?}");
                let sql = std::fs::read_to_string(fixtures.join(format!("{case}.sql"))).unwrap();
                let expected =
                    std::fs::read_to_string(fixtures.join(format!("{case}.tsv"))).unwrap();
                // A 1-byte chunk_read_limit gives one row per chunk.
                let mut chunks = session
                    .execute_chunked(sql.trim_end(), &catalog, ResultGeometryEncoding::Ewkb, 1)
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                assert!(chunks.streamed(), "{label}: delivered by a result stream");
                let stream_schema = describe_schema(chunks.arrow_schema().schema());
                assert_expected_schema(&stream_schema, chunks.fields(), false, decimal_width);
                for field in chunks.fields() {
                    if let DataType::Decimal { precision, .. } = field.value_type.data {
                        published.insert((
                            format!("{decimal_width:?}"),
                            precision,
                            decimal_value_bytes(precision, decimal_width),
                        ));
                    }
                }
                let mut text = String::new();
                let mut batches = 0;
                while let Some(mut result) = chunks
                    .read_chunk()
                    .unwrap_or_else(|error| panic!("{label}: {error}"))
                {
                    batches += 1;
                    assert_eq!(result.decimal_width(), decimal_width, "{label}");
                    let device = check(&driver, &mut result, None, false);
                    let batch_schema = describe_schema(result.arrow_schema().unwrap().schema());
                    assert_eq!(
                        without_column_identities(&batch_schema),
                        without_column_identities(&stream_schema),
                        "{label}: batch {batches} has the stream's schema"
                    );
                    let header: Vec<_> = device.iter().map(|column| column.name.as_str()).collect();
                    let batch_text = tsv(
                        &header,
                        device[0].cells.len(),
                        device.iter().map(|column| {
                            move |row: usize| {
                                column.cells[row]
                                    .as_deref()
                                    .map(|bytes| arrow_text(&column.format, bytes))
                            }
                        }),
                    );
                    match text.is_empty() {
                        true => text = batch_text,
                        false => text += batch_text.split_once('\n').unwrap().1,
                    }
                }
                assert!(batches > 1, "{label}: {batches} chunk");
                assert_eq!(text, expected, "{label}: device export of the chunks");
            }
        }
        let expected: BTreeSet<_> = [1, 18, 19, 38]
            .into_iter()
            .flat_map(|precision| {
                [
                    ArrowDecimalWidth::ByPrecision,
                    ArrowDecimalWidth::Decimal128,
                ]
                .map(|width| {
                    (
                        format!("{width:?}"),
                        precision,
                        decimal_value_bytes(precision, width),
                    )
                })
            })
            .collect();
        assert!(
            expected.is_subset(&published),
            "the streamed cases published {published:?}, not every precision edge at both widths"
        );
    });
}

/// `schema` without the column owner and version identities each result has
/// its own of.
fn without_column_identities(schema: &SchemaDescription) -> SchemaDescription {
    let mut metadata = schema.metadata.clone();
    metadata.retain(|key, _| {
        !key.starts_with("spatial-cudf.column-owner")
            && !key.starts_with("spatial-cudf.column-version")
    });
    SchemaDescription {
        format: schema.format.clone(),
        name: schema.name.clone(),
        metadata,
        flags: schema.flags,
        children: schema
            .children
            .iter()
            .map(without_column_identities)
            .collect(),
        dictionary: schema
            .dictionary
            .as_deref()
            .map(|dictionary| Box::new(without_column_identities(dictionary))),
    }
}

/// Tab-separated text of `columns`, `rows` rows each, under `header`, as
/// `psql -X -A -F <tab>` prints it with NULL as `\N`.
fn tsv<F: Fn(usize) -> Option<String>>(
    header: &[&str],
    rows: usize,
    columns: impl Iterator<Item = F>,
) -> String {
    let columns: Vec<F> = columns.collect();
    let mut text = header.join("\t") + "\n";
    for row in 0..rows {
        let cells: Vec<String> = columns
            .iter()
            .map(|cell| cell(row).unwrap_or_else(|| "\\N".into()))
            .collect();
        text += &(cells.join("\t") + "\n");
    }
    text
}

/// The PostgreSQL text of one exported value of Arrow `format`: an Int64,
/// a decimal64 or decimal128 at its scale, or UTF-8 text.
fn arrow_text(format: &str, bytes: &[u8]) -> String {
    if format == "l" {
        return i64::from_le_bytes(bytes.try_into().unwrap()).to_string();
    }
    if format == "U" {
        return String::from_utf8(bytes.to_vec()).unwrap();
    }
    let parameters = format
        .strip_prefix("d:")
        .unwrap_or_else(|| panic!("no text for format {format}"));
    let scale = parameters.split(',').nth(1).unwrap().parse().unwrap();
    let value = match bytes.len() {
        8 => i128::from(i64::from_le_bytes(bytes.try_into().unwrap())),
        16 => i128::from_le_bytes(bytes.try_into().unwrap()),
        other => panic!("{format}: {other}-byte value"),
    };
    HostResultValues::decimal_text(value, scale)
}

/// The PostgreSQL text of host table `column`'s `row`, None when NULL.
fn host_table_cell(column: &HostResultColumn, row: usize) -> Option<String> {
    column.is_valid(row).then(|| match column.values() {
        HostResultValues::Int64(values) => values[row].to_string(),
        HostResultValues::Decimal64 { values, scale } => {
            HostResultValues::decimal_text(values[row].into(), *scale)
        }
        HostResultValues::Decimal128 { values, scale } => {
            HostResultValues::decimal_text(values[row], *scale)
        }
        HostResultValues::Text { offsets, bytes } => {
            String::from_utf8(HostResultValues::slice(offsets, bytes, row).to_vec()).unwrap()
        }
        _ => panic!("{}: no text for this column", column.field().name),
    })
}

fn read_schema_names(export: &NativeArrowDeviceExport) -> Vec<String> {
    let schema = export.schema();
    (0..usize::try_from(schema.n_children).unwrap())
        // SAFETY: the schema root is live.
        .map(|index| text(unsafe { &**schema.children.add(index) }.name))
        .collect()
}

fn reference_names(reference: &[DeviceColumn]) -> Vec<String> {
    reference.iter().map(|column| column.name.clone()).collect()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY and SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn a_geometry_column_over_2_gib_exports_with_int64_offsets() {
    let Ok(zone) = std::env::var("SPATIALBENCH_ZONE_PARQUET") else {
        println!("SKIP: SPATIALBENCH_ZONE_PARQUET is not set");
        return;
    };
    // An oracle independent of the geometry path: the zone file's WKB, read
    // as bytea, in little-endian byte order. Its boundaries are XY with SRID
    // 0, whose EWKB is that WKB, so rows past the 2^31 offset compare to it
    // exactly. Its session is closed before the join's, so the two never
    // hold device memory at once.
    let by_key: BTreeMap<i64, Vec<u8>> = {
        let mut catalog = LocalFileCatalog::new();
        catalog.insert_file("zone", PathBuf::from(&zone)).unwrap();
        let source = run(
            &mut session(&SessionMemory::default()),
            "SELECT z_zonekey, z_boundary FROM zone",
            &catalog,
            ResultGeometryEncoding::Ewkb,
        )
        .export_host()
        .unwrap();
        let keys = source.columns()[0].int64_values().unwrap();
        let HostColumnValues::Binary(wkb) = source.columns()[1].values() else {
            panic!("z_boundary exports to host as binary");
        };
        keys.iter()
            .copied()
            .zip(wkb.iter().map(|wkb| little_endian_xy_wkb(wkb)))
            .collect()
    };
    each_memory(|memory| {
        let driver = CudaDriver::load();
        let mut catalog = fixture();
        catalog.insert_file("zone", PathBuf::from(&zone)).unwrap();
        let mut session = session(memory);
        let mut result = run(
            &mut session,
            // Rows 0 and 1 of `v` match every zone: each boundary twice.
            "SELECT z.z_zonekey, ST_GeomFromWKB(z.z_boundary) AS g, v.id, z.z_name \
         FROM zone z JOIN v ON v.id / 2 = z.z_zonekey % 1",
            &catalog,
            ResultGeometryEncoding::Ewkb,
        );
        let context = result.cuda_context().cuda_context;
        // SAFETY: an unbound export names no caller stream.
        let export = unsafe { result.export_device(None) }.unwrap();
        driver.wait_event(context, export.device_array().sync_event);
        let at = Device { context, stream: 0 };
        let scalars = read_fields(&driver, at, &export, |index| index != 1);
        // SAFETY: the root is live and has four children.
        let column = unsafe { &**export.device_array().array.children.add(1) };
        let rows = usize::try_from(column.length).unwrap();
        assert_eq!(column.n_buffers, 3);
        // SAFETY: an offsets column has three buffers.
        let buffers = unsafe { std::slice::from_raw_parts(column.buffers, 3) };
        let offsets: Vec<i64> = driver
            .copy(at, buffers[1], (rows + 1) * 8)
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let payload = offsets[rows];
        assert!(
            payload > i64::from(i32::MAX),
            "{payload} bytes is not over 2 GiB"
        );

        let host = result.export_host().unwrap();
        assert_eq!(scalars.len(), 3);
        for (device, (name, cells)) in scalars.iter().zip(host_fields(
            &host,
            ArrowDecimalWidth::ByPrecision,
            |index| index != 1,
        )) {
            assert_eq!(device.name, name);
            assert_eq!(device.cells, cells, "{name}");
        }
        let HostColumnValues::Binary(values) = host.columns()[1].values() else {
            panic!("geometry exports to host as binary");
        };
        // SpatialBench zone boundaries are never NULL.
        assert_eq!(column.null_count, 0);
        assert!(host.columns()[1]
            .validity()
            .is_none_or(|validity| validity.iter().all(|&valid| valid != 0)));
        for (row, value) in values.iter().enumerate() {
            assert_eq!(
                offsets[row + 1] - offsets[row],
                i64::try_from(value.len()).unwrap(),
                "row {row}"
            );
        }
        for row in [0, 1, rows / 2, rows - 1] {
            let start = usize::try_from(offsets[row]).unwrap();
            let bytes = driver.copy(
                at,
                // SAFETY: the row lies inside the live payload buffer.
                unsafe { buffers[2].cast::<u8>().add(start) }.cast(),
                values[row].len(),
            );
            assert_eq!(bytes, values[row], "row {row}");
        }

        let result_keys = host.columns()[0].int64_values().unwrap();
        let past = (0..rows)
            .filter(|&row| offsets[row] > i64::from(i32::MAX))
            .collect::<Vec<_>>();
        assert!(!past.is_empty(), "no row starts past 2^31");
        for row in [past[0], past[past.len() / 2], past[past.len() - 1]] {
            let start = usize::try_from(offsets[row]).unwrap();
            let bytes = driver.copy(
                at,
                // SAFETY: the row lies inside the live payload buffer.
                unsafe { buffers[2].cast::<u8>().add(start) }.cast(),
                values[row].len(),
            );
            assert!(
                bytes == by_key[&result_keys[row]],
                "row {row} (zone {}) differs from the file's WKB",
                result_keys[row]
            );
        }
        println!(
            "over 2 GiB: {rows} rows, {payload} geometry payload bytes, {} retained device bytes",
            result.info().retained_device_bytes
        );
    });
}

/// `wkb`, an XY geometry in either byte order, rewritten in little-endian
/// byte order (what the reference's ST_AsEWKB returns for it at SRID 0).
fn little_endian_xy_wkb(wkb: &[u8]) -> Vec<u8> {
    fn word(input: &[u8], at: &mut usize, little: bool) -> [u8; 4] {
        let mut bytes: [u8; 4] = input[*at..*at + 4].try_into().unwrap();
        if !little {
            bytes.reverse();
        }
        *at += 4;
        bytes
    }
    fn count(input: &[u8], at: &mut usize, little: bool, output: &mut Vec<u8>) -> usize {
        let bytes = word(input, at, little);
        output.extend_from_slice(&bytes);
        u32::from_le_bytes(bytes) as usize
    }
    fn points(input: &[u8], at: &mut usize, little: bool, n: usize, output: &mut Vec<u8>) {
        for _ in 0..2 * n {
            let mut bytes: [u8; 8] = input[*at..*at + 8].try_into().unwrap();
            if !little {
                bytes.reverse();
            }
            output.extend_from_slice(&bytes);
            *at += 8;
        }
    }
    fn geometry(input: &[u8], at: &mut usize, output: &mut Vec<u8>) {
        let little = input[*at] == 1;
        *at += 1;
        output.push(1);
        let kind = count(input, at, little, output);
        match kind {
            1 => points(input, at, little, 1, output),
            2 => {
                let n = count(input, at, little, output);
                points(input, at, little, n, output);
            }
            3 => {
                for _ in 0..count(input, at, little, output) {
                    let n = count(input, at, little, output);
                    points(input, at, little, n, output);
                }
            }
            4..=7 => {
                for _ in 0..count(input, at, little, output) {
                    geometry(input, at, output);
                }
            }
            other => panic!("not an XY WKB geometry type: {other}"),
        }
    }
    let mut output = Vec::with_capacity(wkb.len());
    let mut at = 0;
    geometry(wkb, &mut at, &mut output);
    assert_eq!(at, wkb.len(), "trailing WKB bytes");
    output
}
