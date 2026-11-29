// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sessions, retained results, their Arrow exports and host tables, and
//! typed query errors.

use crate::capsules::{new_capsule, retain_python_producer, take_capsule};
use crate::handle_slot::HandleSlot;
use crate::memory_resource::Interrupted;
use cugeo_geometry_execution as sx;
use cugeo_geometry_execution::data::arrow::{
    device_batch_stream, one_device_batch_stream, ArrowArray, ArrowArrayStream, ArrowDeviceArray,
    ArrowDeviceArrayStream, ArrowSchema, ArrowStreamError, ArrowStreamReader, DeviceBatchSource,
    ARROW_DEVICE_CUDA,
};
use cugeo_geometry_execution::native_grouped_request::{
    ArrowBatchesError, ArrowDecimalWidth, ArrowGeometryColumn, ArrowGeometryEncoding,
    ArrowProducerRecords, HostResultTable, HostResultValues, NativeGroupedRequestError,
};
use pyo3::{
    exceptions::{PyBaseException, PyNotImplementedError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyAny, PyBool, PyBytes, PyDict, PyInt, PyString, PyTuple},
    IntoPyObjectExt,
};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pyo3::create_exception!(
    cugeo.geometry._rust,
    QueryError,
    pyo3::exceptions::PyRuntimeError
);

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedFileSource {
    schema: String,
    name: String,
    source: sx::source::FileSource,
}

/// The catalog of a query: the file sources `sources_json` describes and
/// the `prepared` geometry objects and `registered` tables, each under its
/// (schema, name).
fn source_catalog(
    sql: &str,
    sources_json: &str,
    prepared: &[(String, String, Py<PreparedGeometry>)],
    registered: &[(String, String, Py<RegisteredTable>)],
) -> PyResult<sx::source::LocalFileCatalog> {
    if sql.trim().is_empty() || sql.contains('\0') {
        return Err(PyValueError::new_err(
            "SQL must be nonempty text without NUL",
        ));
    }
    let sources: Vec<NamedFileSource> = serde_json::from_str(sources_json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    if sources.is_empty() && prepared.is_empty() && registered.is_empty() {
        return Err(PyValueError::new_err("supply at least one table"));
    }
    let catalog_error = |error: sx::source::FileCatalogError| {
        query_error(sx::query_cli::LocalFileQueryError::Failed(
            sx::file_query::FileQueryError::source_binding(&error),
        ))
    };
    let mut catalog = sx::source::LocalFileCatalog::new();
    for source in sources {
        catalog
            .insert_file_source(source.schema, source.name, source.source)
            .map_err(catalog_error)?;
    }
    for (schema, name, object) in prepared {
        let relation = sx::source::FileRelation::qualified(schema.clone(), name.clone())
            .map_err(catalog_error)?;
        let object = object
            .get()
            .inner
            .get()
            .ok_or_else(|| PyValueError::new_err("the prepared geometry was released"))?;
        catalog
            .insert_prepared(relation, &object)
            .map_err(catalog_error)?;
    }
    for (schema, name, table) in registered {
        let relation = sx::source::FileRelation::qualified(schema.clone(), name.clone())
            .map_err(catalog_error)?;
        catalog
            .insert_registered(relation, table.get().table()?)
            .map_err(catalog_error)?;
    }
    Ok(catalog)
}

/// A producer stream's failure at input load, which is no refusal.
fn stream_error(error: ArrowStreamError) -> PyErr {
    new_query_error(
        error.to_string(),
        ErrorFields {
            stage: Some(sx::file_query::FileQueryStage::InputLoad.as_str()),
            ..ErrorFields::default()
        },
    )
}

/// The geometry declarations of a registration: (column name, "wkb" or
/// "ewkb") pairs; another encoding is a ValueError.
fn geometry_columns(geometry: Vec<(String, String)>) -> PyResult<Vec<ArrowGeometryColumn>> {
    geometry
        .into_iter()
        .map(|(name, encoding)| {
            let encoding = match encoding.as_str() {
                "wkb" => ArrowGeometryEncoding::Wkb,
                "ewkb" => ArrowGeometryEncoding::Ewkb,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "geometry encoding must be \"wkb\" or \"ewkb\", not {other:?}"
                    )))
                }
            };
            Ok(ArrowGeometryColumn { name, encoding })
        })
        .collect()
}

/// The typed fields of a `QueryError`; `None` (or false) where the failure
/// has none.
#[derive(Default)]
struct ErrorFields {
    refusal_class: Option<&'static str>,
    stage: Option<&'static str>,
    layer: Option<&'static str>,
    native_status: Option<i32>,
    sql_code: Option<String>,
    sqlstate: Option<&'static str>,
    retained_device_bytes: Option<u64>,
    device_memory_exhausted: bool,
    host_memory_exhausted: bool,
    conflicting_library: Option<&'static str>,
    deciding: sx::failure::DecidingFields,
}

/// The `QueryError` attributes and their values on an error no query stage
/// raised, set on the type so every instance has them.
pub(crate) fn query_error_type(py: Python<'_>) -> PyResult<Bound<'_, pyo3::types::PyType>> {
    let error = py.get_type::<QueryError>();
    for name in [
        "refusal_class",
        "stage",
        "layer",
        "native_status",
        "sql_code",
        "sqlstate",
        "retained_device_bytes",
        "conflicting_library",
        "deciding_origin",
        "deciding_code",
        "deciding_subject",
        "deciding_source",
        "deciding_payload",
    ] {
        error.setattr(name, py.None())?;
    }
    error.setattr("device_memory_exhausted", false)?;
    error.setattr("host_memory_exhausted", false)?;
    Ok(error)
}

impl ErrorFields {
    fn of_stage(error: &sx::file_query::FileQueryError) -> Self {
        Self {
            refusal_class: error.refusal_class().map(|class| class.as_str()),
            stage: Some(error.stage().as_str()),
            layer: Some(error.layer().as_str()),
            native_status: error.native_status(),
            sql_code: error.sql_code().map(|code| format!("{code:?}")),
            sqlstate: error.sqlstate(),
            retained_device_bytes: None,
            device_memory_exhausted: error.exhausts_device_memory(),
            host_memory_exhausted: error.exhausts_host_memory(),
            conflicting_library: None,
            deciding: sx::failure::DecidingFields::of(error.cause()),
        }
    }

    /// A failure of a retained result's export during `stage`: `"export"`
    /// for a device export or its schema, `"host_export"` for the host
    /// copy. A native call's failure names the native layer and its status;
    /// a check Rust makes of the native output names neither.
    fn of_export(stage: &'static str, error: &NativeGroupedRequestError) -> Self {
        Self {
            stage: Some(stage),
            ..Self::of_native(error)
        }
    }

    /// A failure outside any query stage: the native layer and status of a
    /// native call's failure, none for a check Rust makes.
    fn of_native(error: &NativeGroupedRequestError) -> Self {
        Self {
            refusal_class: error.refusal_class().map(sx::failure::RefusalClass::as_str),
            stage: None,
            layer: error.layer().map(sx::file_query::RejectionLayer::as_str),
            native_status: error.status(),
            sql_code: None,
            sqlstate: error.sqlstate(),
            retained_device_bytes: None,
            device_memory_exhausted: error.exhausts_device_memory(),
            host_memory_exhausted: error.exhausts_host_memory(),
            conflicting_library: None,
            deciding: sx::failure::DecidingFields::default(),
        }
    }
}

/// A `QueryError` carrying `fields` as attributes. If the attributes cannot
/// be set, that failure is returned instead.
fn new_query_error(message: String, fields: ErrorFields) -> PyErr {
    Python::attach(|py| {
        let out = QueryError::new_err(message);
        let attributes = || -> PyResult<()> {
            let value = out.value(py);
            value.setattr("refusal_class", fields.refusal_class)?;
            value.setattr("stage", fields.stage)?;
            value.setattr("layer", fields.layer)?;
            value.setattr("native_status", fields.native_status)?;
            value.setattr("sql_code", fields.sql_code)?;
            value.setattr("sqlstate", fields.sqlstate)?;
            value.setattr("retained_device_bytes", fields.retained_device_bytes)?;
            value.setattr("device_memory_exhausted", fields.device_memory_exhausted)?;
            value.setattr("host_memory_exhausted", fields.host_memory_exhausted)?;
            let deciding = json(py, &fields.deciding)?;
            for name in [
                "deciding_origin",
                "deciding_code",
                "deciding_subject",
                "deciding_source",
                "deciding_payload",
            ] {
                value.setattr(name, deciding.get_item(name)?)?;
            }
            value.setattr("conflicting_library", fields.conflicting_library)
        };
        match attributes() {
            Ok(()) => out,
            Err(failure) => failure,
        }
    })
}

/// A query on a closed session, or a session configuration no release of
/// results fixes, is a ValueError. Every other failure is a `QueryError`
/// whose attributes classify it: `refusal_class`, `stage`, `layer`,
/// `native_status`, `sql_code`, `sqlstate`, `device_memory_exhausted`,
/// `host_memory_exhausted`, `deciding_origin`, `deciding_code`, `deciding_subject`,
/// `deciding_source`, `deciding_payload`; deciding fields are None without a cause.
/// A session resource limit on device memory also
/// carries `retained_device_bytes`.
/// A native failure outside any query stage, at bootstrap or while sizing
/// a query, maps through `ErrorFields::of_native`: with a native status, the
/// native layer, that status, its refusal class and exhaustion flags. A
/// check Rust makes there has no layer or status; one that found no free
/// device memory has `refusal_class` `"resource_limit"` and
/// `device_memory_exhausted`, the others neither. A session's query that
/// exhausts memory while sizing is its resource limit, with
/// `retained_device_bytes` on device memory. An image another
/// component's library keeps from loading has `refusal_class`
/// `"missing_capability"` and `conflicting_library`, that library's soname.
/// A frontend export refusal has its Rust-owned export stage, frontend layer,
/// class, SQLSTATE and host-exhaustion flag, without a native status or SQL code.
/// Other failures no query stage raised have every attribute None and both
/// exhaustion flags false.
pub(crate) fn query_error(error: sx::query_cli::LocalFileQueryError) -> PyErr {
    use sx::query_cli::LocalFileQueryError;
    if matches!(
        error,
        LocalFileQueryError::SessionClosed
            | LocalFileQueryError::DeviceMemoryLimitBelowMinimum { .. }
    ) {
        return PyValueError::new_err(error.to_string());
    }
    let mut fields = match (error.stage_failure(), error.native_failure()) {
        (Some(stage), _) => ErrorFields::of_stage(stage),
        (None, Some(native)) => ErrorFields::of_native(native),
        (None, None) => ErrorFields::default(),
    };
    fields.stage = error.stage();
    fields.layer = error.layer().map(sx::file_query::RejectionLayer::as_str);
    fields.device_memory_exhausted = error.exhausts_device_memory();
    fields.host_memory_exhausted = error.exhausts_host_memory();
    fields.refusal_class = error.refusal_class().map(|class| class.as_str());
    fields.sqlstate = error.sqlstate();
    if let LocalFileQueryError::ConflictingLibrary(conflict) = &error {
        fields.conflicting_library = Some(conflict.soname);
    }
    if let LocalFileQueryError::ResourceLimit {
        memory:
            sx::query_cli::ExhaustedMemory::Device {
                retained_device_bytes,
                ..
            },
        ..
    } = &error
    {
        fields.retained_device_bytes = Some(*retained_device_bytes);
    }
    new_query_error(error.to_string(), fields)
}

/// A frontend export refusal marshaled from Rust, without a SQL code,
/// native status or memory exhaustion.
#[pyfunction]
pub(crate) fn missing_capability_error(py: Python<'_>, message: String) -> Py<PyBaseException> {
    query_error(sx::query_cli::LocalFileQueryError::FrontendExport(
        sx::failure::FrontendExportFailure::missing_capability(message),
    ))
    .into_value(py)
}

/// A frontend export resource limit with no native status or SQL code.
#[pyfunction]
pub(crate) fn resource_limit_error(
    py: Python<'_>,
    message: String,
    host_memory_exhausted: bool,
) -> Py<PyBaseException> {
    query_error(sx::query_cli::LocalFileQueryError::FrontendExport(
        sx::failure::FrontendExportFailure::resource_limit(message, host_memory_exhausted),
    ))
    .into_value(py)
}

const DEVICE_EXPORT: &str = "export";
const HOST_EXPORT: &str = "host_export";

/// A native failure outside any query stage, such as reading a prepared
/// geometry object's counters.
pub(crate) fn native_error(error: NativeGroupedRequestError) -> PyErr {
    let fields = ErrorFields::of_native(&error);
    new_query_error(error.to_string(), fields)
}

fn export_error(stage: &'static str, error: NativeGroupedRequestError) -> PyErr {
    let fields = ErrorFields::of_export(stage, &error);
    new_query_error(error.to_string(), fields)
}

/// A schema that cannot be copied, at `stage`.
fn schema_copy_error(stage: &'static str, error: impl std::fmt::Display) -> PyErr {
    let fields = ErrorFields {
        stage: Some(stage),
        ..ErrorFields::default()
    };
    new_query_error(error.to_string(), fields)
}

/// One device's query session (`sx::query_cli::QuerySession`), which owns
/// the device's native context for its queries. The process bootstrap
/// (`CUGEO_GEOMETRY_CUDF_LIBRARY` and the optional digest pin) is read when the
/// session is created; CUDA is first touched by a query. Calls serialize on
/// the session's lock, with the GIL released while they run;
/// `retained_device_bytes` reads the session's ledger without that lock.
#[pyclass(name = "Session", module = "cugeo.geometry._rust")]
pub(crate) struct Session {
    inner: Arc<Mutex<sx::query_cli::QuerySession>>,
    ledger: sx::query_cli::RetainedLedger,
    interrupted: Interrupted,
}

#[pymethods]
impl Session {
    /// A `device_memory_limit` that is nonzero and below
    /// `MINIMUM_DEVICE_MEMORY_LIMIT_BYTES` is a ValueError. A
    /// `memory_resource` (see `memory_resource.rs`) supplies the session's
    /// device memory instead of the process device pool; one without
    /// callable `allocate` and `deallocate` is a TypeError. `decimal_width`
    /// is `"precision"` (decimal64 up to precision 18, decimal128 above) or
    /// `"decimal128"` (every Decimal), the Arrow type of every result's
    /// Decimal columns; any other value is a ValueError. `device_reserve`
    /// is `None`, an int of bytes from 1 to 2**64 - 1 or `"limit"`, the
    /// process device pool's growth each time the session opens its native
    /// context; a value of another type, `bool` included, is a TypeError, and
    /// another string or an int outside that range is a ValueError.
    #[new]
    #[pyo3(signature = (device=0, device_memory_limit=0, memory_resource=None, decimal_width="precision", device_reserve=None))]
    fn new(
        device: i32,
        device_memory_limit: u64,
        memory_resource: Option<&Bound<'_, PyAny>>,
        decimal_width: &str,
        device_reserve: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if device < 0 {
            return Err(PyValueError::new_err(
                "device must be a CUDA device ordinal",
            ));
        }
        let decimal_width = match decimal_width {
            "precision" => ArrowDecimalWidth::ByPrecision,
            "decimal128" => ArrowDecimalWidth::Decimal128,
            _ => {
                return Err(PyValueError::new_err(
                    "decimal_width must be 'precision' or 'decimal128'",
                ))
            }
        };
        let device_reserve = device_reserve.map(device_reserve_request).transpose()?;
        let (device_allocator, interrupted) = match memory_resource {
            Some(resource) => {
                let (allocator, interrupted) =
                    crate::memory_resource::caller_device_allocator(resource)?;
                (Some(allocator), interrupted)
            }
            None => (None, Interrupted::default()),
        };
        let memory = sx::query_cli::SessionMemory {
            device_memory_limit_bytes: device_memory_limit,
            device_allocator,
            device_reserve,
        };
        let bootstrap =
            sx::query_cli::NativeQueryBootstrap::from_process_env().map_err(query_error)?;
        let session = sx::query_cli::QuerySession::new(bootstrap, device, memory)
            .map_err(query_error)?
            .with_decimal_width(decimal_width);
        Ok(Self {
            ledger: session.ledger(),
            inner: Arc::new(Mutex::new(session)),
            interrupted,
        })
    }

    /// Execute SQL over generic file-source descriptions, prepared geometry
    /// objects and tables registered in this session, each
    /// `(schema, name, object)`, and return the result retained on the
    /// device, its geometry in `geometry_encoding` ("auto", "geoarrow",
    /// "wkb" or "ewkb"; ValueError otherwise). A released object or table is
    /// a ValueError.
    #[pyo3(signature = (
        sql,
        sources_json,
        prepared=Vec::new(),
        registered=Vec::new(),
        geometry_encoding="auto",
    ))]
    fn execute(
        &self,
        py: Python<'_>,
        sql: String,
        sources_json: &str,
        prepared: Vec<(String, String, Py<PreparedGeometry>)>,
        registered: Vec<(String, String, Py<RegisteredTable>)>,
        geometry_encoding: &str,
    ) -> PyResult<DeviceResult> {
        self.submit_whole(
            py,
            geometry_encoding,
            || source_catalog(&sql, sources_json, &prepared, &registered),
            |session, catalog, encoding| session.execute(&sql, &catalog, encoding),
        )
    }

    /// `execute` whose result is read in chunks through a
    /// [`ChunkedReader`], after libcudf's chunked readers:
    /// `chunk_read_limit` bounds each chunk's retained device bytes, at least
    /// one row per chunk (0: the plan chooses the chunks). A plan whose
    /// result does not stream returns its whole result as the one chunk. The
    /// first chunk is computed before this returns.
    #[pyo3(signature = (
        sql,
        sources_json,
        prepared=Vec::new(),
        registered=Vec::new(),
        geometry_encoding="auto",
        chunk_read_limit=0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn execute_chunked(
        &self,
        py: Python<'_>,
        sql: String,
        sources_json: &str,
        prepared: Vec<(String, String, Py<PreparedGeometry>)>,
        registered: Vec<(String, String, Py<RegisteredTable>)>,
        geometry_encoding: &str,
        chunk_read_limit: u64,
    ) -> PyResult<ChunkedReader> {
        self.submit_chunked(
            py,
            geometry_encoding,
            || source_catalog(&sql, sources_json, &prepared, &registered),
            |session, catalog, encoding| {
                session.execute_chunked(&sql, &catalog, encoding, chunk_read_limit)
            },
        )
    }

    /// A prepared geometry object for geometry column `column` of the
    /// Parquet source `source_json` describes (a `FileSource`), held on this
    /// session's native context, which this opens on first use. A
    /// description no prepared object reads is a `QueryError` at
    /// `source_binding`.
    fn prepare_geometry(
        &self,
        py: Python<'_>,
        source_json: &str,
        column: String,
    ) -> PyResult<PreparedGeometry> {
        let source: sx::source::FileSource = serde_json::from_str(source_json)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        if column.is_empty() || column.contains('\0') {
            return Err(PyValueError::new_err(
                "geometry column must be nonempty text without NUL",
            ));
        }
        let prepared = py.detach(|| self.lock().prepare_geometry(&source, column));
        if let Some(interrupt) = self.interrupted.take() {
            py.detach(|| drop(prepared));
            return Err(interrupt);
        }
        Ok(PreparedGeometry {
            inner: HandleSlot::new(prepared.map_err(query_error)?),
        })
    }

    /// Order explicit prior producer work before Python calls cuDF's export.
    /// None uses cuDF's ordinary default stream semantics. The current CUDA
    /// context is preserved; native handoff errors retain their typed status.
    #[pyo3(signature = (stream=None))]
    fn prepare_cudf_producer(
        &self,
        py: Python<'_>,
        stream: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let stream = stream.map(stream_handle).transpose()?;
        py.detach(|| {
            let mut session = self.lock();
            if session.is_closed() {
                return Err(PyValueError::new_err("the session is closed"));
            }
            if let Some(stream) = stream {
                // SAFETY: the caller supplies a live stream and retains it
                // across this call and the subsequent producer export.
                unsafe { session.order_cudf_producer(stream as u64) }.map_err(query_error)?;
            }
            Ok(())
        })
    }

    /// Register a real cuDF device batch with a schema-only adaptation.
    /// The moved original array releases under the GIL exactly once; owner
    /// retains the producer, conversion storage and optional Python stream.
    fn register_cudf_array(
        &self,
        py: Python<'_>,
        schema: &Bound<'_, PyAny>,
        array: &Bound<'_, PyAny>,
        owner: Py<PyAny>,
        copy: bool,
    ) -> PyResult<RegisteredTable> {
        let (schema, array) = take_pair::<ArrowDeviceArray>(schema, array)?;
        let array = retain_python_producer(array, owner);
        // SAFETY: both records were moved out of their capsules and the
        // wrapper retains every Python owner until the original release.
        let records = unsafe { ArrowProducerRecords::new(schema, vec![array]) };
        self.register(py, records, &[], copy)
    }

    /// Register the records of an `__arrow_c_device_array__` producer:
    /// `schema` and `array` capsules, moved out here.
    /// `geometry` lists `(column, encoding)` pairs naming binary columns that
    /// hold `"wkb"` or `"ewkb"` geometry; any other encoding raises
    /// `ValueError`. GeoArrow extension columns are found from the schema
    /// without being listed.
    /// A CUDA batch is borrowed: the returned table keeps the producer's
    /// buffers alive until it is released, and those buffers must not be
    /// written meanwhile. Columns that need normalizing are copied either way.
    /// With `copy=True`, every column is copied and the producer is released
    /// before this returns. A refused input raises the `QueryError` of its
    /// refusal class. The producer's release runs exactly once on every path.
    fn register_device_array(
        &self,
        py: Python<'_>,
        schema: &Bound<'_, PyAny>,
        array: &Bound<'_, PyAny>,
        geometry: Vec<(String, String)>,
        copy: bool,
    ) -> PyResult<RegisteredTable> {
        let geometries = geometry_columns(geometry)?;
        let (schema, array) = take_pair::<ArrowDeviceArray>(schema, array)?;
        // SAFETY: both records were moved out of their capsules.
        let records = unsafe { ArrowProducerRecords::new(schema, vec![array]) };
        self.register(py, records, &geometries, copy)
    }

    /// Register the records of an `__arrow_c_array__` producer: host
    /// `schema` and `array` capsules, moved out here.
    /// `geometry` lists `(column, encoding)` pairs naming binary columns that
    /// hold `"wkb"` or `"ewkb"` geometry; any other encoding raises
    /// `ValueError`. GeoArrow extension columns are found from the schema
    /// without being listed.
    /// Host buffers are always uploaded, so `copy` changes nothing, and the
    /// producer is released before this returns. Errors are as for
    /// `register_device_array`.
    fn register_array(
        &self,
        py: Python<'_>,
        schema: &Bound<'_, PyAny>,
        array: &Bound<'_, PyAny>,
        geometry: Vec<(String, String)>,
        copy: bool,
    ) -> PyResult<RegisteredTable> {
        let geometries = geometry_columns(geometry)?;
        let (schema, array) = take_pair::<ArrowArray>(schema, array)?;
        let array = ArrowDeviceArray {
            array,
            ..ArrowDeviceArray::default()
        };
        // SAFETY: both records were moved out of their capsules.
        let records = unsafe { ArrowProducerRecords::new(schema, vec![array]) };
        self.register(py, records, &geometries, copy)
    }

    /// Register the host batches of an `arrow_array_stream` capsule, read
    /// one at a time: each batch is uploaded and released before the next
    /// is pulled. The stream is released exactly once, here.
    /// `geometry` lists `(column, encoding)` pairs naming binary columns that
    /// hold `"wkb"` or `"ewkb"` geometry; any other encoding raises
    /// `ValueError`. GeoArrow extension columns are found from the schema
    /// without being listed.
    /// Host batches are always uploaded, so `copy` changes nothing. Errors are
    /// as for `register_device_array`; a stream error raises `QueryError`, and
    /// a batch that takes the rows past the per-table row limit is a
    /// `resource_limit` refusal raised before any later batch is pulled.
    fn register_stream(
        &self,
        py: Python<'_>,
        stream: &Bound<'_, PyAny>,
        geometry: Vec<(String, String)>,
        copy: bool,
    ) -> PyResult<RegisteredTable> {
        let geometries = geometry_columns(geometry)?;
        let stream: ArrowArrayStream = take_capsule(stream)?;
        // SAFETY: the stream was moved out of its capsule.
        let reader = unsafe { ArrowStreamReader::of_array_stream(stream) };
        self.register_batches(py, reader, &geometries, copy)
    }

    /// Register the batches of an `arrow_device_array_stream` capsule, read
    /// one at a time: each batch is copied and released before the next is
    /// pulled. The stream is released exactly once, here.
    /// `geometry` lists `(column, encoding)` pairs naming binary columns that
    /// hold `"wkb"` or `"ewkb"` geometry; any other encoding raises
    /// `ValueError`. GeoArrow extension columns are found from the schema
    /// without being listed.
    /// Only a stream of a single CUDA batch is borrowed, as for
    /// `register_device_array`, unless `copy=True`: without `copy`, a first
    /// CUDA batch is held until the second is pulled. Errors are as for
    /// `register_device_array`; a stream error raises `QueryError`, and a
    /// batch that takes the rows past the per-table row limit is a
    /// `resource_limit` refusal raised before any later batch is pulled.
    fn register_device_stream(
        &self,
        py: Python<'_>,
        stream: &Bound<'_, PyAny>,
        geometry: Vec<(String, String)>,
        copy: bool,
    ) -> PyResult<RegisteredTable> {
        let geometries = geometry_columns(geometry)?;
        let stream: ArrowDeviceArrayStream = take_capsule(stream)?;
        // SAFETY: the stream was moved out of its capsule.
        let reader = unsafe { ArrowStreamReader::of_device_stream(stream) };
        self.register_batches(py, reader, &geometries, copy)
    }

    /// Project declared columns through the shared typed geometry route.
    /// Input belongs to this session. Output retains native storage and row
    /// order, NULL/EMPTY and CRS; it remains readable after session closure.
    /// Closed sessions raise ValueError; typed/native refusals remain QueryError.
    fn geometry_source(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        ordinals: Vec<u64>,
    ) -> PyResult<RegisteredTable> {
        let rows = rows.table()?;
        let result = py.detach(|| self.lock().geometry_source(&rows, &ordinals));
        let table = self.registered(py, result)?;
        table
            .table()?
            .require_geometry_execution()
            .map_err(|error| {
                if error.is_capability_gap() {
                    query_error(sx::query_cli::LocalFileQueryError::FrontendExport(
                        sx::failure::FrontendExportFailure::missing_capability(error.to_string()),
                    ))
                } else {
                    native_error(error)
                }
            })?;
        Ok(table)
    }

    fn project_geometry(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        columns: Vec<String>,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::Project { columns },
        )
    }

    fn geometry_is_null(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        columns: Vec<String>,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::IsNull { columns },
        )
    }

    fn geometry_has_present(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: &str,
    ) -> PyResult<bool> {
        let rows = rows.table()?;
        let result = py.detach(|| self.lock().geometry_has_present(&rows, column));
        if let Some(interrupt) = self.interrupted.take() {
            return Err(interrupt);
        }
        result.map_err(query_error)
    }

    fn geometry_type(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::GeometryType { column },
        )
    }

    fn geometry_npoints(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::NPoints { column },
        )
    }

    fn geometry_is_empty(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::IsEmpty { column },
        )
    }

    /// Return 1-based left/right occurrence ranks through the shared typed join.
    /// Both retained tables must belong to this live Session. `left` and `right`
    /// are physical source names; `left_join` adds one NULL right rank for each
    /// unmatched left occurrence. The Result owns its numeric columns.
    fn geometry_join(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        left: String,
        other: &RegisteredTable,
        right: String,
        left_join: bool,
    ) -> PyResult<DeviceResult> {
        let how = if left_join {
            sx::engine::EngineJoin::Left
        } else {
            sx::engine::EngineJoin::Inner
        };
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(other),
            sx::engine::geometry::GeometryRequest::Join { left, right, how },
        )
    }

    /// Exact native all-minimum occurrence ranks and distance, with inclusive cutoff.
    #[pyo3(signature = (rows, left, other, right, max_distance=None))]
    fn geometry_nearest(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        left: String,
        other: &RegisteredTable,
        right: String,
        max_distance: Option<f64>,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(other),
            sx::engine::geometry::GeometryRequest::Nearest {
                left,
                right,
                max_distance,
            },
        )
    }

    fn geometry_area(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::Area { column },
        )
    }

    fn geometry_length(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::Length { column },
        )
    }

    #[pyo3(signature = (rows, column, distance, resolution))]
    fn geometry_buffer(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        distance: Option<f64>,
        resolution: i32,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::Buffer {
                column,
                distance,
                resolution,
            },
        )
    }

    /// Relabel through native SetSrid and retain a separate complete source CRS.
    /// Input belongs to this live Session; None declares unknown CRS at SRID zero.
    fn geometry_set_srid(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        srid: i32,
        crs: Option<String>,
    ) -> PyResult<DeviceResult> {
        use sx::data::c_abi::{
            CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON,
            CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_NONE, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL,
            CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT,
        };
        let mut result = crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::SetSrid { column, srid },
        )?;
        let declaration = result.source_geometry.first_mut().ok_or_else(|| {
            PyValueError::new_err("missing relabelled source geometry declaration")
        })?;
        declaration.srid = srid;
        declaration.crs_state = if crs.is_some() {
            CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT
        } else {
            CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL
        };
        declaration.crs_format = if crs.is_some() {
            CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON
        } else {
            CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_NONE
        };
        declaration.crs = crs.unwrap_or_default();
        Ok(result)
    }

    fn geometry_centroid(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::Centroid { column },
        )
    }

    fn geometry_envelope(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::Envelope { column },
        )
    }

    fn geometry_bounds(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            None,
            sx::engine::geometry::GeometryRequest::Bounds { column },
        )
    }

    fn geometry_paired_intersects(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        left: String,
        right_rows: &RegisteredTable,
        right: String,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(right_rows),
            sx::engine::geometry::GeometryRequest::Paired {
                left,
                right,
                operation: cugeo_geometry_plan::catalog::Operation::Intersects,
            },
        )
    }

    fn geometry_paired_distance(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        left: String,
        right_rows: &RegisteredTable,
        right: String,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(right_rows),
            sx::engine::geometry::GeometryRequest::Paired {
                left,
                right,
                operation: cugeo_geometry_plan::catalog::Operation::Distance,
            },
        )
    }

    fn geometry_mapped_paired(
        &self,
        py: Python<'_>,
        sources: (Py<RegisteredTable>, Py<RegisteredTable>),
        columns: (String, String),
        selections: &Bound<'_, PyTuple>,
        operation: &str,
    ) -> PyResult<DeviceResult> {
        let operation = match operation {
            "Intersects" => cugeo_geometry_plan::catalog::Operation::Intersects,
            "Distance" => cugeo_geometry_plan::catalog::Operation::Distance,
            _ => {
                return Err(PyValueError::new_err(
                    "unsupported paired geometry operation",
                ))
            }
        };
        let rows = sources.0.borrow(py).table()?;
        let right = sources.1.borrow(py).table()?;
        if selections.len() != 2 {
            return Err(PyValueError::new_err(
                "two geometry occurrence maps are required",
            ));
        }
        let mut maps = Vec::with_capacity(2);
        for item in selections.iter() {
            let (ordinal, schema, array): (u64, Bound<'_, PyAny>, Bound<'_, PyAny>) =
                item.extract()?;
            let (schema, array) = take_pair::<ArrowDeviceArray>(&schema, &array)?;
            let array = retain_python_producer(array, item.unbind());
            // SAFETY: take_pair moved both records; the wrapper releases the
            // cuDF producer under the GIL, including native failure retirement.
            maps.push((ordinal, unsafe {
                ArrowProducerRecords::new(schema, vec![array])
            }));
        }
        let (right_ordinal, right_map) = maps.pop().expect("two maps");
        let (left_ordinal, left_map) = maps.pop().expect("two maps");
        let selected = py
            .detach(|| {
                self.lock().geometry_occurrences([
                    (&rows, left_ordinal, left_map),
                    (&right, right_ordinal, right_map),
                ])
            })
            .map_err(query_error)?;
        crate::geometry::submit_owned(
            py,
            self,
            &selected[0],
            Some(&selected[1]),
            sx::engine::geometry::GeometryRequest::Paired {
                operation,
                left: columns.0,
                right: columns.1,
            },
            true,
        )
    }

    fn geometry_intersects(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        scalar: &RegisteredTable,
        scalar_left: bool,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(scalar),
            sx::engine::geometry::GeometryRequest::Intersects {
                column,
                scalar_left,
            },
        )
    }

    fn geometry_within(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        scalar: &RegisteredTable,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(scalar),
            sx::engine::geometry::GeometryRequest::Within { column },
        )
    }

    fn geometry_contains(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        scalar: &RegisteredTable,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(scalar),
            sx::engine::geometry::GeometryRequest::Contains { column },
        )
    }

    fn geometry_covers(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        scalar: &RegisteredTable,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(scalar),
            sx::engine::geometry::GeometryRequest::Covers { column },
        )
    }

    fn geometry_covered_by(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        scalar: &RegisteredTable,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(scalar),
            sx::engine::geometry::GeometryRequest::CoveredBy { column },
        )
    }

    fn geometry_touches(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        scalar: &RegisteredTable,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(scalar),
            sx::engine::geometry::GeometryRequest::Touches { column },
        )
    }

    fn geometry_disjoint(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        scalar: &RegisteredTable,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(scalar),
            sx::engine::geometry::GeometryRequest::Disjoint { column },
        )
    }

    fn geometry_distance(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        scalar: &RegisteredTable,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(scalar),
            sx::engine::geometry::GeometryRequest::Distance { column },
        )
    }

    fn geometry_dwithin(
        &self,
        py: Python<'_>,
        rows: &RegisteredTable,
        column: String,
        scalar: &RegisteredTable,
        radius: f64,
    ) -> PyResult<DeviceResult> {
        crate::geometry::submit(
            py,
            self,
            rows,
            Some(scalar),
            sx::engine::geometry::GeometryRequest::DWithin { column, radius },
        )
    }

    fn factorize_geometry(
        &self,
        py: Python<'_>,
        source: &RegisteredTable,
        ordinals: Vec<u64>,
    ) -> PyResult<RegisteredTable> {
        let source = source.table()?;
        let keys = py.detach(|| self.lock().factorize_geometry(&source, &ordinals));
        self.registered(py, keys)
    }

    fn gather_geometry(
        &self,
        py: Python<'_>,
        source: &RegisteredTable,
        map_source: &RegisteredTable,
        schema: &Bound<'_, PyAny>,
        array: &Bound<'_, PyAny>,
    ) -> PyResult<RegisteredTable> {
        let source = source.table()?;
        let map_source = map_source.table()?;
        let (schema, array) = take_pair::<ArrowDeviceArray>(schema, array)?;
        // SAFETY: both records were moved out of their capsules.
        let records = unsafe { ArrowProducerRecords::new(schema, vec![array]) };
        let gathered = py.detach(|| self.lock().gather_geometry(&source, &map_source, records));
        self.registered(py, gathered)
    }

    #[pyo3(signature = (source_json, columns, declarations, geometry_is_name, active_geometry))]
    fn read_file(
        &self,
        py: Python<'_>,
        source_json: &str,
        columns: Option<Vec<String>>,
        declarations: Vec<(String, String)>,
        geometry_is_name: bool,
        active_geometry: Option<String>,
    ) -> PyResult<(DeviceResult, String)> {
        crate::dataframe::read_file(
            py,
            self,
            source_json,
            columns,
            declarations,
            geometry_is_name,
            active_geometry,
        )
    }

    /// Register `result`, a result of this session, as a source table with
    /// a new row domain. The returned table retains the result's device
    /// storage until its own `release`, independently of `result`. A text or
    /// binary column of at most 2^31 - 1 payload bytes gets 32-bit offsets,
    /// copied when the result's offsets are 64-bit or do not start at zero; a
    /// larger one keeps 64-bit offsets. Geometry columns register as WKB with
    /// 32-bit offsets. A released `result` raises `ValueError`; a refusal
    /// raises the `QueryError` of its class.
    fn register_result(&self, py: Python<'_>, result: &DeviceResult) -> PyResult<RegisteredTable> {
        let registered = py.detach(|| {
            let guard = result.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard
                .as_ref()
                .map(|inner| self.lock().register_result(inner, &result.source_geometry))
        });
        let registered = match registered {
            Some(registered) => registered,
            None => return Err(PyValueError::new_err("the device result was released")),
        };
        self.registered(py, registered)
    }

    /// Refuse further queries and release the session's reference to its
    /// native context; returned results stay valid.
    fn close(&self, py: Python<'_>) {
        py.detach(|| self.lock().close());
    }

    #[getter]
    fn closed(&self, py: Python<'_>) -> bool {
        py.detach(|| self.lock().is_closed())
    }

    #[getter]
    fn device(&self, py: Python<'_>) -> i32 {
        py.detach(|| self.lock().device_ordinal())
    }

    /// The reservation made when the session's native context last opened,
    /// as a dict, or None (see `QuerySession::device_reservation`); waits
    /// for a running query.
    #[getter]
    fn device_reservation<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(reservation) = py.detach(|| self.lock().device_reservation()) else {
            return Ok(None);
        };
        let record = PyDict::new(py);
        record.set_item("outcome", reservation.outcome.name())?;
        record.set_item("requested_bytes", reservation.requested_bytes)?;
        record.set_item("target_bytes", reservation.target_bytes)?;
        record.set_item("reserve_before_bytes", reservation.reserve_before_bytes)?;
        record.set_item("reserve_after_bytes", reservation.reserve_after_bytes)?;
        record.set_item("elapsed_ms", reservation.elapsed_ns as f64 / 1.0e6)?;
        record.set_item("cuda_status", reservation.cuda_status)?;
        Ok(Some(record))
    }

    /// Device bytes retained by this session's live results and their
    /// device exports; does not wait for a running query.
    #[getter]
    fn retained_device_bytes(&self) -> u64 {
        self.ledger.retained_device_bytes().0
    }
}

/// A session's `device_reserve`: an int of bytes from 1 to 2**64 - 1 or
/// `"limit"`. Any other type, `bool` included, is a `TypeError` before any
/// value is read; any other string, one that is not valid UTF-8 included, or
/// int is a `ValueError`.
fn device_reserve_request(
    value: &Bound<'_, PyAny>,
) -> PyResult<sx::query_cli::DeviceReserveRequest> {
    if let Ok(text) = value.cast::<PyString>() {
        return match text.to_str() {
            Ok("limit") => Ok(sx::query_cli::DeviceReserveRequest::Limit),
            _ => Err(PyValueError::new_err(
                "device_reserve must be an int of bytes from 1 to 2**64 - 1, or 'limit'",
            )),
        };
    }
    if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(
            "device_reserve must be an int number of bytes or 'limit'",
        ));
    }
    match value.extract::<u64>() {
        Ok(bytes) if bytes > 0 => Ok(sx::query_cli::DeviceReserveRequest::Bytes(bytes)),
        _ => Err(PyValueError::new_err(
            "device_reserve must be an int of bytes from 1 to 2**64 - 1, or 'limit'",
        )),
    }
}

fn result_geometry_encoding(name: &str) -> PyResult<sx::file_query::ResultGeometryEncoding> {
    Ok(match name {
        "auto" => sx::file_query::ResultGeometryEncoding::Auto,
        "geoarrow" => sx::file_query::ResultGeometryEncoding::GeoArrow,
        "wkb" => sx::file_query::ResultGeometryEncoding::IsoWkb,
        "ewkb" => sx::file_query::ResultGeometryEncoding::Ewkb,
        other => {
            return Err(PyValueError::new_err(format!(
            "geometry_encoding must be \"auto\", \"geoarrow\", \"wkb\" or \"ewkb\", not {other:?}"
        )))
        }
    })
}

/// The column names, PostgreSQL type names and JSON type metadata of
/// `fields`.
fn field_tuples(
    py: Python<'_>,
    fields: &[cugeo_geometry_plan::Field],
) -> PyResult<(Py<PyTuple>, Py<PyTuple>, Py<PyTuple>)> {
    let columns = PyTuple::new(py, fields.iter().map(|field| field.name.as_str()))?;
    let types = PyTuple::new(
        py,
        fields
            .iter()
            .map(|field| sx::query_cli::postgres_type_name(&field.value_type.data)),
    )?;
    let type_metadata = json(
        py,
        &fields
            .iter()
            .map(|field| &field.value_type)
            .collect::<Vec<_>>(),
    )?;
    let type_metadata = PyTuple::new(py, type_metadata.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
    Ok((columns.unbind(), types.unbind(), type_metadata.unbind()))
}

impl Session {
    pub(crate) fn submit_chunked<T: Send>(
        &self,
        py: Python<'_>,
        geometry_encoding: &str,
        acquire: impl FnOnce() -> PyResult<T>,
        execute: impl FnOnce(
                &mut sx::query_cli::QuerySession,
                T,
                sx::file_query::ResultGeometryEncoding,
            )
                -> Result<sx::query_cli::SessionChunks, sx::query_cli::LocalFileQueryError>
            + Send,
    ) -> PyResult<ChunkedReader> {
        let encoding = result_geometry_encoding(geometry_encoding)?;
        let sources = acquire()?;
        let chunks = py.detach(|| execute(&mut self.lock(), sources, encoding));
        if let Some(interrupt) = self.interrupted.take() {
            py.detach(|| drop(chunks));
            return Err(interrupt);
        }
        let chunks = chunks.map_err(query_error)?;
        let (columns, types, type_metadata) = field_tuples(py, chunks.fields())?;
        Ok(ChunkedReader {
            session: Arc::clone(&self.inner),
            streamed: chunks.streamed(),
            schema: chunks.arrow_schema(),
            chunks: Mutex::new(Some(OpenChunks {
                chunks,
                unread: None,
            })),
            interrupted: self.interrupted.clone(),
            columns,
            types,
            type_metadata,
        })
    }

    fn register(
        &self,
        py: Python<'_>,
        records: ArrowProducerRecords,
        geometries: &[ArrowGeometryColumn],
        copy: bool,
    ) -> PyResult<RegisteredTable> {
        let registered = py.detach(|| self.lock().register_arrow(records, geometries, copy));
        self.registered(py, registered)
    }

    /// Register the batches `reader` hands out, pulled one at a time with the
    /// GIL held, under the session's lock taken with the GIL released.
    fn register_batches(
        &self,
        py: Python<'_>,
        mut reader: ArrowStreamReader,
        geometries: &[ArrowGeometryColumn],
        copy: bool,
    ) -> PyResult<RegisteredTable> {
        let registered = py.detach(|| {
            let schema =
                Python::attach(|_| reader.schema()).map_err(ArrowBatchesError::Producer)?;
            self.lock()
                .register_arrow_batches(schema, geometries, copy, || {
                    Python::attach(|_| reader.pull())
                })
        });
        drop(reader);
        match registered {
            Ok(table) => self.registered(py, Ok(table)),
            Err(ArrowBatchesError::Registration(error)) => self.registered(py, Err(error)),
            Err(ArrowBatchesError::Producer(error)) => match self.interrupted.take() {
                Some(interrupt) => Err(interrupt),
                None => Err(stream_error(error)),
            },
        }
    }

    fn registered(
        &self,
        py: Python<'_>,
        registered: Result<
            sx::native_grouped_request::RegisteredTable,
            sx::query_cli::LocalFileQueryError,
        >,
    ) -> PyResult<RegisteredTable> {
        if let Some(interrupt) = self.interrupted.take() {
            py.detach(|| drop(registered));
            return Err(interrupt);
        }
        let table = registered.map_err(query_error)?;
        Ok(RegisteredTable {
            row_count: table.row_count(),
            column_count: table.column_count(),
            device: table.device_ordinal(),
            owned_device_bytes: table.owned_device_bytes(),
            inner: HandleSlot::new(table),
        })
    }

    fn lock(&self) -> MutexGuard<'_, sx::query_cli::QuerySession> {
        lock_session(&self.inner)
    }
}

impl Session {
    pub(crate) fn submit_whole<T: Send>(
        &self,
        py: Python<'_>,
        geometry_encoding: &str,
        acquire: impl FnOnce() -> PyResult<T>,
        execute: impl FnOnce(
                &mut sx::query_cli::QuerySession,
                T,
                sx::file_query::ResultGeometryEncoding,
            )
                -> Result<sx::query_cli::SessionResult, sx::query_cli::LocalFileQueryError>
            + Send,
    ) -> PyResult<DeviceResult> {
        let encoding = result_geometry_encoding(geometry_encoding)?;
        let sources = acquire()?;
        let result = py.detach(|| execute(&mut self.lock(), sources, encoding));
        if let Some(interrupt) = self.interrupted.take() {
            py.detach(|| drop(result));
            return Err(interrupt);
        }
        DeviceResult::new(py, result.map_err(query_error)?, self.interrupted.clone())
    }
}

fn lock_session(
    session: &Mutex<sx::query_cli::QuerySession>,
) -> MutexGuard<'_, sx::query_cli::QuerySession> {
    // A panic inside a session call leaves the session as the failed query
    // does: file sources are released on every path.
    session.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A query result read in chunks (`sx::query_cli::SessionChunks`), from
/// SQL or dataframe collection. Each chunk is a `DeviceResult` with this
/// reader's columns and Arrow schema, valid after the reader is closed. An
/// unordered result's chunks hold its multiset of rows, an ORDER BY
/// result's chunks its rows in order; a streamed result has at least one row
/// per chunk, or one zero-row chunk. Each read computes its chunk on the
/// session's context under the session's lock, with the GIL released, and no
/// method waits on a lock with the GIL held: the stream's producer thread
/// takes the GIL to allocate through a Python memory resource. A failure
/// ends the reader: each later read raises it again. A KeyboardInterrupt the
/// memory resource raised during a read is raised by that read, and the
/// chunk it computed is returned by the next read. `close`, garbage
/// collection or a device stream export of the reader cancels the work not
/// yet done.
#[pyclass(name = "ChunkedReader", module = "cugeo.geometry._rust")]
pub(crate) struct ChunkedReader {
    session: Arc<Mutex<sx::query_cli::QuerySession>>,
    chunks: Mutex<Option<OpenChunks>>,
    schema: Arc<sx::data::arrow::SchemaCopy>,
    interrupted: Interrupted,
    streamed: bool,
    columns: Py<PyTuple>,
    types: Py<PyTuple>,
    type_metadata: Py<PyTuple>,
}

/// A reader's chunks and a chunk read but not handed out, which the next
/// read returns first.
struct OpenChunks {
    chunks: sx::query_cli::SessionChunks,
    unread: Option<sx::query_cli::SessionResult>,
}

impl OpenChunks {
    fn has_next(&mut self) -> Result<bool, sx::query_cli::LocalFileQueryError> {
        if self.unread.is_some() {
            return Ok(true);
        }
        self.chunks.has_next()
    }

    fn read_chunk(
        &mut self,
    ) -> Result<Option<sx::query_cli::SessionResult>, sx::query_cli::LocalFileQueryError> {
        match self.unread.take() {
            Some(chunk) => Ok(Some(chunk)),
            None => self.chunks.read_chunk(),
        }
    }
}

impl Drop for ChunkedReader {
    fn drop(&mut self) {
        let mut taken = self
            .chunks
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if taken.is_some() {
            let session = Arc::clone(&self.session);
            let _ = Python::try_attach(|py| {
                release_detached(py, || {
                    let _session = lock_session(&session);
                    drop(taken.take());
                })
            });
        }
    }
}

impl ChunkedReader {
    /// Run `call` on the open chunks with the session locked and the GIL
    /// released; `None` once the reader is closed. A KeyboardInterrupt the
    /// session's memory resource raised meanwhile is raised instead, after
    /// `keep` has had `call`'s outcome (with the GIL released).
    fn with_chunks<T: Send>(
        &self,
        py: Python<'_>,
        call: impl FnOnce(&mut OpenChunks) -> T + Send,
        keep: impl FnOnce(&Self, Option<T>) + Send,
    ) -> PyResult<Option<T>> {
        let outcome = py.detach(|| {
            let _session = lock_session(&self.session);
            self.lock_chunks().as_mut().map(call)
        });
        if let Some(interrupt) = self.interrupted.take() {
            py.detach(|| keep(self, outcome));
            return Err(interrupt);
        }
        Ok(outcome)
    }

    /// The chunks' lock; callers hold it only with the GIL released.
    fn lock_chunks(&self) -> MutexGuard<'_, Option<OpenChunks>> {
        self.chunks.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn is_closed(&self, py: Python<'_>) -> bool {
        py.detach(|| self.lock_chunks().is_none())
    }
}

/// `work` with the GIL released when this thread holds it, as a callback of
/// an Arrow stream may be called by a consumer that holds it; directly when
/// no interpreter can be attached.
fn without_gil<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    let mut work = Some(work);
    let detached = Python::try_attach(|py| {
        let work = &mut work;
        py.detach(move || work.take().map(|work| work()))
    })
    .flatten();
    match (detached, work) {
        (Some(outcome), _) => outcome,
        (None, Some(work)) => work(),
        (None, None) => unreachable!("the work ran but returned nothing"),
    }
}

/// The chunks of a reader exported as an Arrow C device stream; each pull
/// reads one chunk under the session's lock, with the GIL released, and
/// exports it unbound.
struct ChunkSource {
    session: Arc<Mutex<sx::query_cli::QuerySession>>,
    chunks: Option<OpenChunks>,
}

impl ChunkSource {
    fn pull(&mut self) -> Result<Option<ArrowDeviceArray>, String> {
        let _session = lock_session(&self.session);
        let Some(chunks) = self.chunks.as_mut() else {
            return Ok(None);
        };
        let Some(mut chunk) = chunks.read_chunk().map_err(|error| error.to_string())? else {
            return Ok(None);
        };
        // SAFETY: the export is unbound; Arrow consumers read the device
        // memory only as the Arrow C Device interface allows.
        let export = unsafe { chunk.export_device(None) }.map_err(|error| error.to_string())?;
        let (mut schema, array) = export.into_roots();
        crate::capsules::CapsuleRoot::release(&mut schema);
        Ok(Some(array))
    }
}

impl DeviceBatchSource for ChunkSource {
    fn next_batch(&mut self) -> Result<Option<ArrowDeviceArray>, String> {
        struct Pulled(Result<Option<ArrowDeviceArray>, String>);
        // SAFETY: the pulled array owns its roots, which may be released on
        // any thread; it moves back to the calling thread unshared.
        unsafe impl Send for Pulled {}
        without_gil(|| Pulled(self.pull())).0
    }
}

impl Drop for ChunkSource {
    fn drop(&mut self) {
        if let Some(chunks) = self.chunks.take() {
            let session = &self.session;
            without_gil(move || {
                let _session = lock_session(session);
                drop(chunks);
            });
        }
    }
}

#[pymethods]
impl ChunkedReader {
    /// Whether a chunk is left to read. Exact: on a streamed result it
    /// computes the next chunk, which `read_chunk` then returns. False once
    /// closed. A failure is a `QueryError`.
    fn has_next(&self, py: Python<'_>) -> PyResult<bool> {
        self.with_chunks(py, |chunks| chunks.has_next(), |_, outcome| drop(outcome))?
            .transpose()
            .map(|next| next.unwrap_or(false))
            .map_err(query_error)
    }

    /// The next chunk, or None once every chunk was read or the reader is
    /// closed. A failure is a `QueryError`.
    fn read_chunk(&self, py: Python<'_>) -> PyResult<Option<DeviceResult>> {
        let chunk = self
            .with_chunks(
                py,
                |chunks| chunks.read_chunk(),
                |reader, outcome| {
                    if let Some(Ok(Some(chunk))) = outcome {
                        if let Some(open) = reader.lock_chunks().as_mut() {
                            open.unread = Some(chunk);
                        }
                    }
                },
            )?
            .transpose()
            .map_err(query_error)?
            .flatten();
        chunk
            .map(|chunk| DeviceResult::new(py, chunk, self.interrupted.clone()))
            .transpose()
    }

    /// Whether the chunks come from a result stream rather than one whole
    /// result.
    #[getter]
    fn streamed(&self) -> bool {
        self.streamed
    }

    #[getter]
    fn columns(&self, py: Python<'_>) -> Py<PyTuple> {
        self.columns.clone_ref(py)
    }

    #[getter]
    fn types(&self, py: Python<'_>) -> Py<PyTuple> {
        self.types.clone_ref(py)
    }

    #[getter]
    fn type_metadata(&self, py: Python<'_>) -> Py<PyTuple> {
        self.type_metadata.clone_ref(py)
    }

    /// A fresh `arrow_schema` capsule of every chunk's Arrow schema. A
    /// closed reader is a ValueError.
    fn schema_capsule<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.is_closed(py) {
            return Err(PyValueError::new_err("the chunked reader was closed"));
        }
        let schema = self
            .schema
            .copy()
            .map_err(|error| schema_copy_error(DEVICE_EXPORT, error))?;
        new_capsule(py, schema)
    }

    /// A fresh `arrow_device_array_stream` capsule over the chunks not yet
    /// read, each exported unbound; it takes the chunks, so the reader is
    /// closed afterwards. Each `get_next` reads one chunk on the calling
    /// thread under the session's lock, with the GIL released; a failed read
    /// or export returns `EIO` with the failure's message and ends the
    /// stream (see `device_batch_stream`). A KeyboardInterrupt the
    /// session's memory resource raised during a pull is raised by the
    /// session's next call. A closed reader is a ValueError.
    fn device_stream_capsule<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let schema = self
            .schema
            .copy()
            .map_err(|error| schema_copy_error(DEVICE_EXPORT, error))?;
        let Some(chunks) = py.detach(|| self.lock_chunks().take()) else {
            return Err(PyValueError::new_err("the chunked reader was closed"));
        };
        let source = ChunkSource {
            session: Arc::clone(&self.session),
            chunks: Some(chunks),
        };
        new_capsule(
            py,
            device_batch_stream(ARROW_DEVICE_CUDA, schema, Box::new(source)),
        )
    }

    /// Cancel the work not yet done and drop a chunk computed but not read;
    /// chunks already read stay valid. Raises a KeyboardInterrupt the
    /// session's memory resource held.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let _session = lock_session(&self.session);
            let taken = self.lock_chunks().take();
            drop(taken);
        });
        self.interrupted.take().map_or(Ok(()), Err)
    }

    /// Whether the reader was closed or its chunks exported as a stream.
    #[getter]
    fn closed(&self, py: Python<'_>) -> bool {
        self.is_closed(py)
    }
}

/// A prepared geometry object of one session
/// (`sx::native_grouped_request::PreparedGeometry`). Its retained state
/// lives on the session's native context until `release`, garbage
/// collection, or the context's end; either release runs with the GIL
/// released. The handle sits in a [`HandleSlot`], so no method holds a lock
/// while it reads or drops the handle.
#[pyclass(frozen, name = "PreparedGeometry", module = "cugeo.geometry._rust")]
pub(crate) struct PreparedGeometry {
    inner: HandleSlot<sx::native_grouped_request::PreparedGeometry>,
}

impl Drop for PreparedGeometry {
    fn drop(&mut self) {
        let mut taken = self.inner.take_mut();
        if taken.is_some() {
            // Releasing retained device state can synchronize a stream.
            let _ = Python::try_attach(|py| py.detach(|| drop(taken.take())));
        }
    }
}

#[pymethods]
impl PreparedGeometry {
    /// The object's counters and retained bytes as a dict, or None once it
    /// is released or its session's context is gone. Before a query
    /// materialized it, `materialized` is False and every other value 0.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let info = py.detach(|| self.inner.get().map(|object| object.info()));
        let info = match info {
            None => return Ok(None),
            Some(info) => info.map_err(native_error)?,
        };
        info.map(|info| stats_dict(py, &info)).transpose()
    }

    /// Release the object's retained state now; a running query keeps what
    /// it uses until it returns. Later queries naming it are a ValueError.
    fn release(&self, py: Python<'_>) {
        py.detach(|| {
            drop(self.inner.take());
        });
    }
}

/// A prepared geometry object's counters and retained bytes as the dict
/// `cugeo.geometry.PreparedGeometryStats` takes. `decodes`, `geometry_hits`
/// and `geometry_evictions` span the object's life; the other values are
/// the native record of the geometry held now, 0 or False while none is.
fn stats_dict<'py>(
    py: Python<'py>,
    info: &sx::native_grouped_request::PreparedGeometryInfo,
) -> PyResult<Bound<'py, PyDict>> {
    let native = info.native;
    let count = |field: fn(&sx::data::c_abi::CugeoGeometryCudfPreparedGeometryInfo) -> u64| {
        native.as_ref().map_or(0, field)
    };
    let stats = PyDict::new(py);
    stats.set_item("materialized", native.is_some())?;
    stats.set_item("decodes", info.decodes)?;
    stats.set_item("geometry_hits", info.geometry_hits)?;
    stats.set_item("geometry_evictions", info.geometry_evictions)?;
    stats.set_item("row_count", count(|native| native.row_count))?;
    stats.set_item("file_count", count(|native| native.file_count))?;
    stats.set_item(
        "geometry_device_bytes",
        count(|native| native.geometry_device_bytes),
    )?;
    stats.set_item(
        "index_device_bytes",
        count(|native| native.index_device_bytes),
    )?;
    stats.set_item(
        "index_retained",
        native.is_some_and(|native| native.index_retained != 0),
    )?;
    stats.set_item(
        "index_preparations",
        count(|native| native.index_preparations),
    )?;
    stats.set_item("index_hits", count(|native| native.index_hits))?;
    stats.set_item("index_evictions", count(|native| native.index_evictions))?;
    Ok(stats)
}

/// Run `release` with the GIL released, from a deallocator. A release can
/// run an Arrow producer's release callback, which may be Python code, so the
/// exception being raised while the object is collected is set aside for it
/// and restored after.
fn release_detached(py: Python<'_>, release: impl FnOnce() + Send) {
    let pending = PyErr::take(py);
    py.detach(release);
    if let Some(pending) = pending {
        pending.restore(py);
    }
}

/// The schema root and the array root moved out of a pair of capsules; a
/// root already taken is released when the other cannot be.
fn take_pair<A: crate::capsules::CapsuleRoot + Default>(
    schema: &Bound<'_, PyAny>,
    array: &Bound<'_, PyAny>,
) -> PyResult<(ArrowSchema, A)> {
    use crate::capsules::CapsuleRoot;
    let mut schema: ArrowSchema = take_capsule(schema)?;
    match take_capsule::<A>(array) {
        Ok(array) => Ok((schema, array)),
        Err(error) => {
            schema.release();
            Err(error)
        }
    }
}

/// A source table registered in one session: an Arrow source or an earlier
/// result on the session's device. It holds the table's device storage, and
/// any producer buffers it borrows, until `release` or garbage collection,
/// independently of its session; either releases it with the GIL released.
///
/// The handle sits in a [`HandleSlot`], so no method holds a lock while it
/// reads or drops the handle.
#[pyclass(frozen, name = "RegisteredTable", module = "cugeo.geometry._rust")]
pub(crate) struct RegisteredTable {
    inner: HandleSlot<sx::native_grouped_request::RegisteredTable>,
    row_count: u64,
    column_count: u64,
    device: i32,
    owned_device_bytes: u64,
}

impl Drop for RegisteredTable {
    fn drop(&mut self) {
        let mut taken = self.inner.take_mut();
        if taken.is_some() {
            // Releasing the native table synchronizes its stream.
            let _ = Python::try_attach(|py| release_detached(py, || drop(taken.take())));
        }
    }
}

impl RegisteredTable {
    pub(crate) fn table(&self) -> PyResult<sx::native_grouped_request::RegisteredTable> {
        self.inner
            .get()
            .map(|table| (*table).clone())
            .ok_or_else(|| PyValueError::new_err("the registered table was released"))
    }
}

#[pymethods]
impl RegisteredTable {
    #[getter]
    fn row_count(&self) -> u64 {
        self.row_count
    }

    #[getter]
    fn column_count(&self) -> u64 {
        self.column_count
    }

    #[getter]
    fn device(&self) -> i32 {
        self.device
    }

    /// Device bytes the registration allocated: normalized and copied
    /// columns, not borrowed producer buffers.
    #[getter]
    fn owned_device_bytes(&self) -> u64 {
        self.owned_device_bytes
    }

    /// What the session retains for each geometry column a query decoded at
    /// least once, as a dict of column name to the dict `stats_dict` builds;
    /// None once the table is released or its session is closed. A column
    /// whose decodes all failed is not listed. Does not wait for a running
    /// query.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let info = py.detach(|| self.inner.get().map(|table| table.prepared_geometry()));
        let Some(columns) = info.transpose().map_err(native_error)?.flatten() else {
            return Ok(None);
        };
        let stats = PyDict::new(py);
        for (column, info) in &columns {
            stats.set_item(column, stats_dict(py, info)?)?;
        }
        Ok(Some(stats))
    }

    fn geometry_metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let fields = self.table()?.geometry_fields().map_err(native_error)?;
        json(py, &fields).map(Bound::unbind)
    }

    fn geometry_schema<'py>(&self, py: Python<'py>, ordinal: u64) -> PyResult<Bound<'py, PyAny>> {
        let table = self.table()?;
        let (schema, _) = table
            .export_geometry(ordinal, false)
            .map_err(native_error)?;
        new_capsule(py, schema)
    }

    fn geometry_array<'py>(
        &self,
        py: Python<'py>,
        ordinal: u64,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let table = self.table()?;
        struct Export((ArrowSchema, Option<ArrowArray>));
        // SAFETY: the returned CPU records are independently owned and their
        // release callbacks are thread independent. They are moved, never shared.
        unsafe impl Send for Export {}
        let Export((schema, array)) = py
            .detach(|| table.export_geometry(ordinal, true).map(Export))
            .map_err(native_error)?;
        let array = new_capsule(
            py,
            array.ok_or_else(|| PyValueError::new_err("missing geometry array"))?,
        );
        let schema = new_capsule(py, schema)?;
        Ok((schema, array?))
    }

    /// Drop this object's hold on the table; a query running with it keeps
    /// it until the query returns. Later queries naming it fail.
    fn release(&self, py: Python<'_>) {
        py.detach(|| {
            drop(self.inner.take());
        });
    }
}

/// A query result retained on the device. It holds one reference to the
/// native result (and so to its session's native context and the image)
/// until `release` or garbage collection, independently of its session.
/// Either releases it with the GIL released, except during interpreter
/// shutdown. The schema attributes read the result's fields, not its data.
#[pyclass(name = "DeviceResult", module = "cugeo.geometry._rust")]
pub(crate) struct DeviceResult {
    inner: Mutex<Option<sx::query_cli::SessionResult>>,
    interrupted: Interrupted,
    row_count: u64,
    columns: Py<PyTuple>,
    types: Py<PyTuple>,
    type_metadata: Py<PyTuple>,
    pub(crate) source_geometry: Vec<sx::native_grouped_request::SourceGeometryDeclaration>,
}

impl Drop for DeviceResult {
    fn drop(&mut self) {
        let mut taken = self
            .inner
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if taken.is_some() {
            // Releasing the native result synchronizes its stream.
            let _ = Python::try_attach(|py| release_detached(py, || drop(taken.take())));
        }
    }
}

impl DeviceResult {
    fn new(
        py: Python<'_>,
        result: sx::query_cli::SessionResult,
        interrupted: Interrupted,
    ) -> PyResult<Self> {
        let (columns, types, type_metadata) = field_tuples(py, result.fields())?;
        Ok(Self {
            source_geometry: Vec::new(),
            row_count: result.info().row_count,
            inner: Mutex::new(Some(result)),
            interrupted,
            columns,
            types,
            type_metadata,
        })
    }

    /// Run `call` on the live result with the GIL released; its failure is
    /// a `QueryError` of `stage`. A KeyboardInterrupt the session's memory
    /// resource raised meanwhile is raised instead, after `call`'s outcome is
    /// dropped (which releases what it owns).
    fn with_result<T: Send>(
        &self,
        py: Python<'_>,
        stage: &'static str,
        call: impl FnOnce(&mut sx::query_cli::SessionResult) -> Result<T, NativeGroupedRequestError>
            + Send,
    ) -> PyResult<T> {
        let outcome = py.detach(|| {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard.as_mut().map(call)
        });
        if let Some(interrupt) = self.interrupted.take() {
            py.detach(|| drop(outcome));
            return Err(interrupt);
        }
        match outcome {
            Some(result) => result.map_err(|error| export_error(stage, error)),
            None => Err(PyValueError::new_err("the device result was released")),
        }
    }

    fn schema_root(&self, py: Python<'_>) -> PyResult<ArrowSchema> {
        let schema = self.with_result(py, DEVICE_EXPORT, |result| result.arrow_schema())?;
        schema
            .copy()
            .map_err(|error| schema_copy_error(DEVICE_EXPORT, error))
    }

    /// One export's roots; with `lend`, the schema root is a lent copy of the
    /// schema the array owns (`NativeArrowDeviceExport::lend_schema`).
    fn device_roots(
        &self,
        py: Python<'_>,
        stream: Option<usize>,
        lend: bool,
    ) -> PyResult<(ArrowSchema, ArrowDeviceArray)> {
        struct Export(sx::native_grouped_request::NativeArrowDeviceExport);
        // SAFETY: the export owns its roots, which may be released on any
        // thread; it moves back to the calling thread unshared.
        unsafe impl Send for Export {}
        // The export keeps ownership until the call has finished, so an
        // interrupted call releases its roots by dropping it.
        let export = self.with_result(py, DEVICE_EXPORT, |result| {
            // SAFETY: a bound stream is CU_STREAM_LEGACY or the caller's live
            // stream of the result's context (checked natively), which the
            // caller keeps live until the array is released; Python consumers read the
            // device memory only as the Arrow C Device interface allows.
            unsafe { result.export_device(stream) }.map(Export)
        })?;
        let mut export = export.0;
        if !lend {
            return Ok(export.into_roots());
        }
        let lent = export.lend_schema();
        let (_, array) = export.into_roots();
        Ok((lent, array))
    }
}

/// The handle of `stream`: an int, or an object whose `__cuda_stream__()`
/// returns `(0, handle)`.
fn stream_handle(stream: &Bound<'_, PyAny>) -> PyResult<usize> {
    if stream.hasattr("__cuda_stream__")? {
        let (version, handle): (u32, usize) = stream.call_method0("__cuda_stream__")?.extract()?;
        if version != 0 {
            return Err(PyValueError::new_err(format!(
                "__cuda_stream__ protocol version {version} is not supported"
            )));
        }
        return Ok(handle);
    }
    if stream.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyTypeError::new_err(
            "stream must be an int CUDA stream handle or have __cuda_stream__",
        ));
    }
    stream.extract::<usize>().map_err(|_| {
        PyTypeError::new_err("stream must be an int CUDA stream handle or have __cuda_stream__")
    })
}

#[pymethods]
impl DeviceResult {
    #[getter]
    fn row_count(&self) -> u64 {
        self.row_count
    }

    #[pyo3(signature = (geometry=None))]
    fn geometry_output(&self, py: Python<'_>, geometry: Option<&str>) -> PyResult<usize> {
        let selected = py.detach(|| {
            let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard
                .as_ref()
                .map(|result| sx::query_cli::geometry_output(result.fields(), geometry))
        });
        selected
            .ok_or_else(|| PyValueError::new_err("the device result was released"))?
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[getter]
    fn columns(&self, py: Python<'_>) -> Py<PyTuple> {
        self.columns.clone_ref(py)
    }

    #[getter]
    fn types(&self, py: Python<'_>) -> Py<PyTuple> {
        self.types.clone_ref(py)
    }

    #[getter]
    fn type_metadata(&self, py: Python<'_>) -> Py<PyTuple> {
        self.type_metadata.clone_ref(py)
    }

    /// Copy selected result columns in ordinal order; None copies every column.
    /// The independently owned host table retains schema and row count.
    #[pyo3(signature = (ordinals=None))]
    fn host_table(&self, py: Python<'_>, ordinals: Option<Vec<usize>>) -> PyResult<HostTable> {
        if ordinals.as_ref().is_some_and(|values| {
            values
                .iter()
                .any(|&ordinal| ordinal >= self.columns.bind(py).len())
        }) {
            return Err(PyValueError::new_err(
                "host export column ordinal exceeds result",
            ));
        }
        let table = self.with_result(py, HOST_EXPORT, |result| {
            result.export_host_table(ordinals.as_deref())
        })?;
        Ok(HostTable {
            inner: Arc::new(table),
        })
    }

    /// A fresh `arrow_schema` capsule for the result's device export.
    fn schema_capsule<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let schema = self.schema_root(py)?;
        new_capsule(py, schema)
    }

    /// Fresh `arrow_schema` and `arrow_device_array` capsules of one export,
    /// bound to `stream` (an int handle or a `__cuda_stream__` object) or
    /// unbound. The array capsule's root holds the result until it is
    /// released; the schema capsule's root holds only the schema. With
    /// `lend_schema`, for a consumer that never releases the schema it takes,
    /// the array root and each child moved out of it own the schema instead,
    /// and the schema capsule's root is a copy that stays valid while they
    /// live and whose release releases nothing else.
    #[pyo3(signature = (stream=None, *, lend_schema=false))]
    fn device_array_capsules<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'py, PyAny>>,
        lend_schema: bool,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let stream = stream.map(stream_handle).transpose()?;
        let (schema, array) = self.device_roots(py, stream, lend_schema)?;
        let array = new_capsule(py, array);
        let schema = new_capsule(py, schema)?;
        PyTuple::new(py, [schema, array?])
    }

    /// A fresh `arrow_device_array_stream` capsule over one unbound export.
    fn device_stream_capsule<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (schema, array) = self.device_roots(py, None, false)?;
        new_capsule(
            py,
            one_device_batch_stream(ARROW_DEVICE_CUDA, schema, array),
        )
    }

    /// Release the native result now; later calls other than `release` fail.
    /// Raises a KeyboardInterrupt the session's memory resource held.
    fn release(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let taken = self
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            drop(taken);
        });
        self.interrupted.take().map_or(Ok(()), Err)
    }

    /// Device bytes the native result retains, or 0 once released.
    #[getter]
    fn retained_device_bytes(&self, py: Python<'_>) -> u64 {
        py.detach(|| {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
                .map_or(0, |result| result.info().retained_device_bytes)
        })
    }
}

/// A result's columnar host copy: Arrow buffers in host memory, owned
/// independently of the result and its session.
#[pyclass(frozen, name = "HostTable", module = "cugeo.geometry._rust")]
pub(crate) struct HostTable {
    inner: Arc<HostResultTable>,
}

#[pymethods]
impl HostTable {
    #[getter]
    fn row_count(&self) -> u64 {
        self.inner.row_count()
    }

    /// A fresh `arrow_schema` capsule.
    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let schema = self
            .inner
            .schema()
            .copy()
            .map_err(|error| schema_copy_error(HOST_EXPORT, error))?;
        new_capsule(py, schema)
    }

    /// A fresh `arrow_array_stream` capsule of one batch that borrows the
    /// table's buffers. `requested_schema` is not applied: the stream
    /// performs no casts.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = requested_schema;
        let stream = HostResultTable::arrow_stream(&self.inner)
            .map_err(|error| export_error(HOST_EXPORT, error))?;
        new_capsule(py, stream)
    }

    /// The rows as tuples of Python values: None for NULL; bool, int, float,
    /// str and bytes (a native GeoArrow geometry as ISO WKB); Decimal and Numeric as lossless text; Date as int days;
    /// Timestamp and Duration as int ticks. Profiled as `python_convert`.
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let start = std::time::Instant::now();
        let table = &self.inner;
        let rows = usize::try_from(table.row_count())
            .map_err(|_| PyValueError::new_err("result row count is not host-addressable"))?;
        let mut out = Vec::with_capacity(rows);
        let columns = table.columns();
        let mut values = Vec::with_capacity(columns.len());
        for row in 0..rows {
            values.clear();
            for column in columns {
                if !column.is_valid(row) {
                    values.push(py.None());
                    continue;
                }
                values.push(match column.values() {
                    HostResultValues::Boolean(bitmap) => {
                        HostResultValues::boolean(bitmap, row).into_py_any(py)?
                    }
                    HostResultValues::Int32(values) => values[row].into_py_any(py)?,
                    HostResultValues::Int64(values) => values[row].into_py_any(py)?,
                    HostResultValues::Float64(values) => values[row].into_py_any(py)?,
                    HostResultValues::Decimal64 { values, scale } => {
                        HostResultValues::decimal_text(values[row].into(), *scale)
                            .into_py_any(py)?
                    }
                    HostResultValues::Decimal128 { values, scale } => {
                        HostResultValues::decimal_text(values[row], *scale).into_py_any(py)?
                    }
                    HostResultValues::Text { offsets, bytes } => {
                        let text = HostResultValues::slice(offsets, bytes, row);
                        // The table checked every row boundary of its UTF-8.
                        std::str::from_utf8(text)
                            .map_err(|error| PyValueError::new_err(error.to_string()))?
                            .into_py_any(py)?
                    }
                    HostResultValues::Binary { offsets, bytes } => {
                        PyBytes::new(py, HostResultValues::slice(offsets, bytes, row))
                            .into_any()
                            .unbind()
                    }
                    HostResultValues::GeoArrow(geoarrow) => {
                        PyBytes::new(py, &geoarrow.iso_wkb(row)).into_any().unbind()
                    }
                });
            }
            out.push(PyTuple::new(py, values.drain(..))?);
        }
        let rows = PyTuple::new(py, out)?;
        if sx::native_grouped_request::query_profile_enabled() {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"python_convert\",\"elapsed_ms\":{:.3},\"rows\":{}}}",
                sx::native_grouped_request::query_profile_ms(start),
                table.row_count(),
            );
        }
        Ok(rows)
    }
}

/// Reject keyword arguments of the Arrow PyCapsule protocol this producer
/// does not understand: any with a value other than None.
#[pyfunction]
#[pyo3(signature = (**kwargs))]
pub(crate) fn check_capsule_kwargs(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    let Some(kwargs) = kwargs else {
        return Ok(());
    };
    for (key, value) in kwargs.iter() {
        if !value.is_none() {
            return Err(PyNotImplementedError::new_err(format!(
                "unsupported Arrow PyCapsule keyword {key}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn json<'py, T: serde::Serialize>(
    py: Python<'py>,
    value: &T,
) -> PyResult<Bound<'py, PyAny>> {
    let text = serde_json::to_string(value).map_err(|e| PyValueError::new_err(e.to_string()))?;
    py.import("json")?.call_method1("loads", (text,))
}

/// The build identity of the image a `Session` would load, as JSON-ready
/// Python objects, plus the canonical path of that image. Uses the same
/// process bootstrap (and digest pin) as `Session`; CUDA is not touched.
#[pyfunction]
pub(crate) fn build_identity(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    #[derive(serde::Serialize)]
    struct Report {
        library: String,
        #[serde(flatten)]
        identity: sx::native_grouped_request::NativeBuildIdentity,
    }
    enum Failure {
        Bootstrap(sx::query_cli::LocalFileQueryError),
        Path(String),
    }
    let report = py
        .detach(|| {
            let bootstrap = sx::query_cli::NativeQueryBootstrap::from_process_env()
                .map_err(Failure::Bootstrap)?;
            let identity =
                sx::query_cli::native_build_identity(&bootstrap).map_err(Failure::Bootstrap)?;
            let library = std::fs::canonicalize(&bootstrap.library)
                .map_err(|error| {
                    Failure::Path(format!(
                        "cannot resolve {}: {error}",
                        bootstrap.library.display()
                    ))
                })?
                .into_os_string()
                .into_string()
                .map_err(|path| Failure::Path(format!("library path {path:?} is not UTF-8")))?;
            Ok(Report { library, identity })
        })
        .map_err(|failure| match failure {
            Failure::Bootstrap(error) => query_error(error),
            Failure::Path(message) => new_query_error(message, ErrorFields::default()),
        })?;
    json(py, &report)
}

/// Schema roots of device exports in this process not yet released
/// (`cugeo_geometry_execution::native_grouped_request::live_device_export_schemas`):
/// one per export from its creation until whichever holder releases its
/// schema root runs that release.
#[pyfunction]
pub(crate) fn live_device_export_schemas() -> u64 {
    sx::native_grouped_request::live_device_export_schemas()
}

/// Set the process-wide device reserve policy, "release" or "retain"
/// (ValueError otherwise, before the image is loaded), on the image a
/// `Session` would load, under the same bootstrap and digest pin. A failure
/// to load or accept the image is a bootstrap `QueryError`; the native
/// setter's failure carries its `native_status` and the native layer. CUDA
/// is not touched.
#[pyfunction]
pub(crate) fn set_device_reserve_policy(py: Python<'_>, policy: &str) -> PyResult<()> {
    let policy = match policy {
        "release" => sx::native_grouped_request::DeviceReservePolicy::Release,
        "retain" => sx::native_grouped_request::DeviceReservePolicy::Retain,
        other => {
            return Err(PyValueError::new_err(format!(
                "policy must be \"release\" or \"retain\", not {other:?}"
            )))
        }
    };
    let (image, _) = py
        .detach(|| {
            let bootstrap = sx::query_cli::NativeQueryBootstrap::from_process_env()?;
            sx::query_cli::accepted_image(&bootstrap)
        })
        .map_err(query_error)?;
    py.detach(|| image.set_device_reserve_policy(policy))
        .map_err(native_error)
}

/// The cugeo-geometry-cudf status codes a `QueryError.native_status` can hold, by
/// C enumerator name without the `CUGEO_GEOMETRY_CUDF_` prefix: every status but success.
pub(crate) fn native_status_codes(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let codes = PyDict::new(py);
    for &(name, code) in sx::data::c_abi::CUGEO_GEOMETRY_CUDF_STATUSES {
        if code != sx::data::c_abi::CUGEO_GEOMETRY_CUDF_SUCCESS {
            codes.set_item(
                name.strip_prefix("CUGEO_GEOMETRY_CUDF_").unwrap_or(name),
                code,
            )?;
        }
    }
    Ok(codes)
}
