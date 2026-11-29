// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Loaded-image runtime for the bounded Phase 5 ordinary-projection adapter.
//!
//! The runtime uses only the public cugeo-geometry-cudf ABI: exact-image identity,
//! record compilation, synchronous ordinary HOST snapshot import,
//! `cugeo_geometry_cudf_execute`, and typed host result export. It does not make this
//! implemented slice qualified or operational.

use crate::{
    data::{
        arrow::{release_device_array, release_schema, ArrowDeviceArray, ArrowSchema},
        c_abi::{
            host_export_storage, CugeoGeometryCudfArrowExportOptions,
            CugeoGeometryCudfBuildIdentityInfo, CugeoGeometryCudfBytes, CugeoGeometryCudfContext,
            CugeoGeometryCudfContextDesc, CugeoGeometryCudfContextInfo,
            CugeoGeometryCudfCudaConsumer, CugeoGeometryCudfDiagnostic, CugeoGeometryCudfDigest256,
            CugeoGeometryCudfExecuteDesc, CugeoGeometryCudfExecutionInput,
            CugeoGeometryCudfIdentity, CugeoGeometryCudfMemoryEnvelope,
            CugeoGeometryCudfMutableHostColumnDesc, CugeoGeometryCudfMutableHostTableDesc,
            CugeoGeometryCudfOwnedProgramDesc, CugeoGeometryCudfProgram,
            CugeoGeometryCudfProgramInfo, CugeoGeometryCudfResult,
            CugeoGeometryCudfResultContractIdentity, CugeoGeometryCudfResultInfo,
            CugeoGeometryCudfTable, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
            CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES, CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
            CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, CUGEO_GEOMETRY_CUDF_MEMORY_EXPORT,
            CUGEO_GEOMETRY_CUDF_MEMORY_INPUT, CUGEO_GEOMETRY_CUDF_MEMORY_RELATIONAL,
            CUGEO_GEOMETRY_CUDF_MEMORY_SPATIAL, CUGEO_GEOMETRY_CUDF_OP_READ,
            CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE, CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA,
            CUGEO_GEOMETRY_CUDF_SHAPE_RELATION, CUGEO_GEOMETRY_CUDF_SUCCESS,
            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
            CUGEO_GEOMETRY_CUDF_TYPE_INT32, CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        },
        BoundInput, CugeoGeometryCudfOwnedInputDesc, HostValidity,
    },
    native_grouped_request::{
        open_image, validated_build_identity, ConflictingLibrary, ImageLoadFailure,
        NativeSpatialIdentity,
    },
    planning::physical::capability::{CapabilityLimits, ImplementationIdentity},
    projection_request::{
        ProjectionHostColumn, ProjectionHostResult, ProjectionHostValues, ProjectionRequestLimits,
        ProjectionRequestRuntime, ProjectionRetainedResult,
    },
};
use cugeo_geometry_plan::{DataType, Field};
use libloading::Library;
use std::{
    collections::BTreeMap,
    error::Error as StdError,
    ffi::OsStr,
    fmt,
    mem::size_of,
    path::Path,
    ptr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

/// The implementation identity an ordinary-projection program lowered for the
/// loaded image carries on every stage: the image's complete backend digest
/// and the profiles the image implements.
///
/// Native compilation and execution perform admission separately.
///
/// # Errors
/// Returns a contract error if the generated implementation identity is invalid.
pub fn projection_implementation_identity(
    complete_backend_digest: CugeoGeometryCudfDigest256,
    limits: CapabilityLimits,
) -> Result<ImplementationIdentity, NativeProjectionRequestError> {
    let digest =
        complete_backend_digest
            .bytes
            .iter()
            .fold(String::with_capacity(64), |mut text, byte| {
                use std::fmt::Write as _;
                let _ = write!(text, "{byte:02x}");
                text
            });
    ImplementationIdentity::try_new(
        "cugeo-geometry-cudf",
        "libcudf-cugeo-geometry-cuda",
        1,
        &digest,
        "spatial-cudf-v1",
        crate::grouped_request::cugeo_geometry_cudf_profiles(),
        BTreeMap::new(),
        BTreeMap::from([("loaded-libcugeo-geometry-cudf".into(), digest.clone())]),
        limits,
    )
    .map_err(|error| {
        NativeProjectionRequestError::contract(
            "build ordinary projection implementation identity",
            error.to_string(),
        )
    })
}

/// Native memory budgets for this one-table ordinary projection path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeProjectionResources {
    pub device_ordinal: i32,
    pub input_device_bytes: u64,
    pub relational_device_bytes: u64,
    pub export_device_bytes: u64,
    pub composite_device_bytes: u64,
}

impl NativeProjectionResources {
    pub const fn development() -> Self {
        const MIB: u64 = 1024 * 1024;
        Self {
            device_ordinal: 0,
            input_device_bytes: 64 * MIB,
            relational_device_bytes: 64 * MIB,
            export_device_bytes: MIB,
            composite_device_bytes: 129 * MIB + 16,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NativeProjectionRuntimeConfig {
    pub resources: NativeProjectionResources,
    pub expected_backend_digest: CugeoGeometryCudfDigest256,
}

impl NativeProjectionRuntimeConfig {
    pub fn new(
        resources: NativeProjectionResources,
        expected_backend_digest: CugeoGeometryCudfDigest256,
    ) -> Self {
        Self {
            resources,
            expected_backend_digest,
        }
    }
}

#[derive(Debug)]
pub struct NativeProjectionRequestError {
    operation: &'static str,
    status: Option<i32>,
    detail: String,
    /// The resident library that kept the image from loading.
    conflicting_library: Option<Box<ConflictingLibrary>>,
}

impl NativeProjectionRequestError {
    fn load(operation: &'static str, detail: impl fmt::Display) -> Self {
        Self {
            operation,
            status: None,
            detail: detail.to_string(),
            conflicting_library: None,
        }
    }

    /// An image that did not load.
    fn image_load(failure: ImageLoadFailure) -> Self {
        let detail = failure.to_string();
        Self {
            conflicting_library: failure.into_conflict().map(Box::new),
            ..Self::load("load libcugeo_geometry_cudf", detail)
        }
    }

    fn native(
        operation: &'static str,
        status: i32,
        diagnostic: &CugeoGeometryCudfDiagnostic,
    ) -> Self {
        let message = diagnostic
            .message
            .iter()
            .take_while(|byte| **byte != 0)
            .map(|byte| byte.to_ne_bytes()[0])
            .collect::<Vec<_>>();
        Self {
            operation,
            status: Some(status),
            detail: String::from_utf8_lossy(&message).into_owned(),
            conflicting_library: None,
        }
    }

    fn contract(operation: &'static str, detail: impl Into<String>) -> Self {
        Self {
            operation,
            status: None,
            detail: detail.into(),
            conflicting_library: None,
        }
    }

    /// The library another component loaded into the process first, under a
    /// soname the image needs, that kept the image from loading; the image
    /// cannot load in this process.
    pub fn conflicting_library(&self) -> Option<&ConflictingLibrary> {
        self.conflicting_library.as_deref()
    }

    pub const fn operation(&self) -> &'static str {
        self.operation
    }

    pub const fn status(&self) -> Option<i32> {
        self.status
    }
}

impl fmt::Display for NativeProjectionRequestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(status) = self.status {
            write!(
                formatter,
                "{} failed with cugeo-geometry-cudf status {status}: {}",
                self.operation, self.detail
            )
        } else {
            write!(formatter, "{} failed: {}", self.operation, self.detail)
        }
    }
}

impl StdError for NativeProjectionRequestError {}

type GetBuildIdentity = crate::data::c_abi::CugeoGeometryCudfGetBuildIdentity;
type ContextCreate = unsafe extern "C" fn(
    *const CugeoGeometryCudfContextDesc,
    *mut *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ContextGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfContextInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ContextRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfContext);
type ProgramCompile = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const crate::data::c_abi::CugeoGeometryCudfProgramDesc,
    *mut *mut CugeoGeometryCudfProgram,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ProgramGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfProgram,
    *mut CugeoGeometryCudfProgramInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ProgramRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfProgram);
type TableImport = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const crate::data::c_abi::CugeoGeometryCudfTableDesc,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfTable);
type Execute = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfProgram,
    *const CugeoGeometryCudfExecuteDesc,
    *mut *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfResultInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultToHost = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfMutableHostTableDesc,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultExportArrowDevice = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *const CugeoGeometryCudfCudaConsumer,
    *const CugeoGeometryCudfArrowExportOptions,
    *mut ArrowSchema,
    *mut ArrowDeviceArray,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfResult);

struct NativeSymbols {
    get_build_identity: GetBuildIdentity,
    context_create: ContextCreate,
    context_get_info: ContextGetInfo,
    context_release: ContextRelease,
    program_compile: ProgramCompile,
    program_get_info: ProgramGetInfo,
    program_release: ProgramRelease,
    table_import: TableImport,
    table_release: TableRelease,
    execute: Execute,
    result_get_info: ResultGetInfo,
    result_to_host: ResultToHost,
    result_export_arrow_device: ResultExportArrowDevice,
    result_release: ResultRelease,
}

impl NativeSymbols {
    unsafe fn load(library: &Library) -> Result<Self, NativeProjectionRequestError> {
        macro_rules! symbol {
            ($ty:ty, $name:literal) => {{
                // SAFETY: exact current C ABI image selection is delegated to load's caller.
                let resolved = unsafe { library.get::<$ty>(concat!($name, "\0").as_bytes()) }
                    .map_err(|error| NativeProjectionRequestError::load($name, error))?;
                *resolved
            }};
        }
        Ok(Self {
            get_build_identity: symbol!(GetBuildIdentity, "cugeo_geometry_cudf_get_build_identity"),
            context_create: symbol!(ContextCreate, "cugeo_geometry_cudf_context_create"),
            context_get_info: symbol!(ContextGetInfo, "cugeo_geometry_cudf_context_get_info"),
            context_release: symbol!(ContextRelease, "cugeo_geometry_cudf_context_release"),
            program_compile: symbol!(
                ProgramCompile,
                "cugeo_geometry_cudf_program_compile_records"
            ),
            program_get_info: symbol!(ProgramGetInfo, "cugeo_geometry_cudf_program_get_info"),
            program_release: symbol!(ProgramRelease, "cugeo_geometry_cudf_program_release"),
            table_import: symbol!(TableImport, "cugeo_geometry_cudf_table_import"),
            table_release: symbol!(TableRelease, "cugeo_geometry_cudf_table_release"),
            execute: symbol!(Execute, "cugeo_geometry_cudf_execute"),
            result_get_info: symbol!(ResultGetInfo, "cugeo_geometry_cudf_result_get_info"),
            result_to_host: symbol!(ResultToHost, "cugeo_geometry_cudf_result_to_host"),
            result_export_arrow_device: symbol!(
                ResultExportArrowDevice,
                "cugeo_geometry_cudf_result_export_arrow_device"
            ),
            result_release: symbol!(ResultRelease, "cugeo_geometry_cudf_result_release"),
        })
    }
}

struct LoadedImage {
    _library: Library,
    symbols: NativeSymbols,
}

/// Concrete runtime for one exact loaded public cugeo-geometry-cudf image.
pub struct NativeProjectionRequestRuntime {
    image: Arc<LoadedImage>,
    config: NativeProjectionRuntimeConfig,
    backend_digest: CugeoGeometryCudfDigest256,
    spatial: NativeSpatialIdentity,
}

impl NativeProjectionRequestRuntime {
    /// # Safety
    ///
    /// `path` must identify the trusted current C ABI image selected by bootstrap and
    /// its transitive native dependencies must remain ABI-compatible.
    ///
    /// # Errors
    /// Returns loader/symbol, ABI/build identity or configuration errors,
    /// including a backend digest mismatch; propagates native bootstrap failures.
    pub unsafe fn load(
        path: impl AsRef<OsStr>,
        config: NativeProjectionRuntimeConfig,
    ) -> Result<Self, NativeProjectionRequestError> {
        validate_config(&config)?;
        // SAFETY: delegated to the caller by this method's safety contract.
        let library = unsafe { open_image(Path::new(path.as_ref())) }
            .map_err(NativeProjectionRequestError::image_load)?;
        // SAFETY: the trusted selected image implements the exact public signature.
        let symbols = unsafe { NativeSymbols::load(&library) }?;
        let image = Arc::new(LoadedImage {
            _library: library,
            symbols,
        });
        let mut build = build_identity_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: output records remain live for the synchronous call.
        let status = unsafe {
            (image.symbols.get_build_identity)(
                CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST.as_ptr(),
                64,
                &mut build,
                &mut diagnostic,
            )
        };
        if status != CUGEO_GEOMETRY_CUDF_SUCCESS {
            return Err(NativeProjectionRequestError {
                operation: "cugeo_geometry_cudf_get_build_identity",
                status: Some(status),
                detail: "native discovery handshake failed".into(),
                conflicting_library: None,
            });
        }
        let backend_digest = config.expected_backend_digest;
        if backend_digest != build.complete_backend_digest {
            return Err(NativeProjectionRequestError::contract(
                "cugeo_geometry_cudf_get_build_identity",
                "loaded image differs from the bootstrapped backend digest",
            ));
        }
        let (_, spatial) = validated_build_identity(&build).map_err(|detail| {
            NativeProjectionRequestError::contract("cugeo_geometry_cudf_get_build_identity", detail)
        })?;
        Ok(Self {
            image,
            config,
            backend_digest,
            spatial,
        })
    }

    pub const fn complete_backend_digest(&self) -> CugeoGeometryCudfDigest256 {
        self.backend_digest
    }
}

pub struct NativeProjectionContext {
    image: Arc<LoadedImage>,
    raw: *mut CugeoGeometryCudfContext,
    info: CugeoGeometryCudfContextInfo,
    namespace: u64,
    next_identity: u64,
}

impl NativeProjectionContext {
    fn identity(&mut self) -> Result<CugeoGeometryCudfIdentity, NativeProjectionRequestError> {
        let value = self.next_identity;
        self.next_identity = self.next_identity.checked_add(1).ok_or_else(|| {
            NativeProjectionRequestError::contract(
                "request identity allocation",
                "request-local identity space exhausted",
            )
        })?;
        Ok(CugeoGeometryCudfIdentity::new(self.namespace, value))
    }
}

impl Drop for NativeProjectionContext {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the caller reference.
        unsafe { (self.image.symbols.context_release)(self.raw) };
    }
}

pub struct NativeProjectionProgram {
    image: Arc<LoadedImage>,
    raw: *mut CugeoGeometryCudfProgram,
    info: CugeoGeometryCudfProgramInfo,
    /// The relation ID of the program's one Read.
    read: u64,
}

impl Drop for NativeProjectionProgram {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the caller reference.
        unsafe { (self.image.symbols.program_release)(self.raw) };
    }
}

pub struct NativeProjectionTable {
    image: Arc<LoadedImage>,
    raw: *mut CugeoGeometryCudfTable,
    input_id: Vec<u8>,
    table_version: CugeoGeometryCudfIdentity,
    table_owner: CugeoGeometryCudfIdentity,
    row_domain_version: CugeoGeometryCudfIdentity,
    row_domain_owner: CugeoGeometryCudfIdentity,
}

impl Drop for NativeProjectionTable {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the caller reference.
        unsafe { (self.image.symbols.table_release)(self.raw) };
    }
}

pub struct NativeProjectionResult {
    image: Arc<LoadedImage>,
    raw: *mut CugeoGeometryCudfResult,
    contract: CugeoGeometryCudfResultContractIdentity,
    result_version: CugeoGeometryCudfIdentity,
    result_owner: CugeoGeometryCudfIdentity,
    row_domain_version: CugeoGeometryCudfIdentity,
    row_domain_owner: CugeoGeometryCudfIdentity,
    consumer_context: NativeProjectionConsumerContext,
    context_raw: *mut CugeoGeometryCudfContext,
}

/// CUDA identity retained by one native result for downstream consumers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeProjectionConsumerContext {
    pub device_ordinal: i32,
    pub cuda_context: usize,
    pub execution_stream: usize,
    pub context_identity: CugeoGeometryCudfIdentity,
}

/// Independently owned Arrow C Device schema and array roots.
///
/// Either root may be released first. Dropping the wrapper releases any root
/// that remains live.
pub struct NativeProjectionArrowExport {
    _image: Arc<LoadedImage>,
    schema: ArrowSchema,
    array: ArrowDeviceArray,
}

impl NativeProjectionArrowExport {
    pub fn schema(&self) -> &ArrowSchema {
        &self.schema
    }

    pub fn device_array(&self) -> &ArrowDeviceArray {
        &self.array
    }

    pub fn release_schema(&mut self) {
        // SAFETY: this wrapper exclusively owns the published schema base.
        unsafe { release_schema(&mut self.schema) };
    }

    pub fn release_device_array(&mut self) {
        // SAFETY: this wrapper exclusively owns the published device base.
        unsafe { release_device_array(&mut self.array) };
    }
}

impl Drop for NativeProjectionArrowExport {
    fn drop(&mut self) {
        self.release_schema();
        self.release_device_array();
    }
}

impl ProjectionRetainedResult<'_, NativeProjectionRequestRuntime> {
    /// Consumer identity retained by the result after the caller context
    /// handle has been released.
    pub fn consumer_context(&self) -> NativeProjectionConsumerContext {
        self.result
            .as_ref()
            .expect("retained result is live")
            .consumer_context
    }

    /// Export this result as independently owned Arrow C Device roots.
    ///
    /// # Safety
    ///
    /// `consumer.consumer_stream` must be a live stream in the declared CUDA
    /// context and must remain live until both returned roots retire.
    ///
    /// # Errors
    /// Returns native export/limit errors or a contract error for invalid consumer
    /// context/stream metadata or missing/invalid returned Arrow roots.
    pub unsafe fn export_arrow_device(
        &mut self,
        consumer: &CugeoGeometryCudfCudaConsumer,
    ) -> Result<NativeProjectionArrowExport, NativeProjectionRequestError> {
        let result = self.result.as_mut().expect("retained result is live");
        let expected = result.consumer_context;
        if consumer.struct_size as usize != size_of::<CugeoGeometryCudfCudaConsumer>()
            || consumer.device_ordinal != expected.device_ordinal
            || consumer.reserved0 != 0
            || consumer.cuda_context != expected.cuda_context
            || consumer.consumer_stream == 0
            || consumer.context_identity != expected.context_identity
            || consumer.reserved != [0; 4]
        {
            return Err(NativeProjectionRequestError::contract(
                "cugeo_geometry_cudf_result_export_arrow_device",
                "CUDA consumer differs from the retained result context",
            ));
        }
        let mut schema = ArrowSchema::default();
        let mut array = ArrowDeviceArray::default();
        let mut diagnostic = new_diagnostic();
        let status = check_status(
            "cugeo_geometry_cudf_result_export_arrow_device",
            // SAFETY: the retained result and caller-validated consumer remain
            // live and the two writable output bases are distinct.
            unsafe {
                (result.image.symbols.result_export_arrow_device)(
                    result.raw,
                    consumer,
                    ptr::null(),
                    &mut schema,
                    &mut array,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        );
        if let Err(error) = status {
            // SAFETY: contain a trusted backend violation if an error returned
            // partially published roots instead of the required clear bases.
            unsafe {
                release_schema(&mut schema);
                release_device_array(&mut array);
            }
            return Err(error);
        }
        if schema.release.is_none() || array.array.release.is_none() {
            // SAFETY: successful native publication transferred any live roots.
            unsafe {
                release_schema(&mut schema);
                release_device_array(&mut array);
            }
            return Err(NativeProjectionRequestError::contract(
                "cugeo_geometry_cudf_result_export_arrow_device",
                "native Arrow export returned a released root",
            ));
        }
        Ok(NativeProjectionArrowExport {
            _image: Arc::clone(&result.image),
            schema,
            array,
        })
    }

    /// Build-tree test support only. The returned address remains valid only
    /// while this retained result is live. Native result construction retains
    /// the exact `cugeo_geometry_cudf_context` object, so releasing the original caller
    /// context reference does not invalidate this identity.
    ///
    /// # Safety
    ///
    /// The address may be passed only to matching build-tree test-support
    /// functions from this result's exact loaded image. It must not be
    /// released, stored beyond this borrow, or treated as general ABI handles.
    #[doc(hidden)]
    pub unsafe fn test_support_context_handle(&self) -> *mut CugeoGeometryCudfContext {
        let result = self.result.as_ref().expect("retained result is live");
        result.context_raw
    }
}

impl Drop for NativeProjectionResult {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the caller reference.
        unsafe { (self.image.symbols.result_release)(self.raw) };
    }
}

impl ProjectionRequestRuntime for NativeProjectionRequestRuntime {
    type Error = NativeProjectionRequestError;
    type Context = NativeProjectionContext;
    type Program = NativeProjectionProgram;
    type Table = NativeProjectionTable;
    type Result = NativeProjectionResult;

    fn complete_backend_digest(&self) -> CugeoGeometryCudfDigest256 {
        self.backend_digest
    }

    fn native_status(error: &Self::Error) -> Option<i32> {
        error.status()
    }

    fn create_context(
        &mut self,
        limits: ProjectionRequestLimits,
    ) -> Result<Self::Context, Self::Error> {
        let spatial = &self.spatial;
        let resources = self.config.resources;
        let desc = CugeoGeometryCudfContextDesc {
            device_ordinal: resources.device_ordinal,
            pinned_host_policy: CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE,
            process_id: u64::from(std::process::id()),
            maximum_rows: limits.maximum_rows,
            input_device_bytes: resources.input_device_bytes,
            spatial_device_bytes: 0,
            relational_device_bytes: resources.relational_device_bytes,
            export_device_bytes: resources.export_device_bytes,
            composite_device_bytes: resources.composite_device_bytes,
            pinned_host_bytes: 0,
            device_memory_limit_bytes: 0,
            spatial_provider: bytes(&spatial.provider),
            spatial_profile: bytes(&spatial.profile),
            spatial_qualification_digest: spatial.qualification_digest,
            complete_backend_digest: self.backend_digest,
            device_allocator: ptr::null(),
            host_allocator: ptr::null(),
            ..CugeoGeometryCudfContextDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: descriptor and output storage remain live.
        check_status(
            "cugeo_geometry_cudf_context_create",
            unsafe { (self.image.symbols.context_create)(&desc, &mut raw, &mut diagnostic) },
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_context_create"));
        }
        let mut context = NativeProjectionContext {
            image: Arc::clone(&self.image),
            raw,
            info: context_info(),
            namespace: next_namespace(),
            next_identity: 1,
        };
        check_status(
            "cugeo_geometry_cudf_context_get_info",
            // SAFETY: context and output record remain live.
            unsafe {
                (self.image.symbols.context_get_info)(
                    context.raw,
                    &mut context.info,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        if context.info.complete_backend_digest != self.backend_digest
            || context.info.device_ordinal != resources.device_ordinal
            || context.info.pinned_host_policy != CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE
            || context.info.maximum_rows != limits.maximum_rows
            || context.info.process_id != u64::from(std::process::id())
            || context.info.input_device_bytes != resources.input_device_bytes
            || context.info.spatial_device_bytes != 0
            || context.info.relational_device_bytes != resources.relational_device_bytes
            || context.info.export_device_bytes != resources.export_device_bytes
            || context.info.composite_device_bytes != resources.composite_device_bytes
            || context.info.pinned_host_bytes != 0
            || context.info.spatial_qualification_digest != spatial.qualification_digest
            || context.info.context_identity.is_zero()
            || context.info.cuda_context == 0
            || context.info.execution_stream == 0
        {
            return Err(NativeProjectionRequestError::contract(
                "cugeo_geometry_cudf_context_get_info",
                "created context differs from the requested image/process/row envelope",
            ));
        }
        Ok(context)
    }

    fn compile_program(
        &mut self,
        context: &mut Self::Context,
        program: &CugeoGeometryCudfOwnedProgramDesc,
    ) -> Result<Self::Program, Self::Error> {
        let [read] = program
            .operations()
            .iter()
            .filter(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ)
            .map(|operation| operation.subject_id)
            .collect::<Vec<_>>()[..]
        else {
            return Err(NativeProjectionRequestError::contract(
                "cugeo_geometry_cudf_program_compile_records",
                "an ordinary projection program reads exactly one input",
            ));
        };
        let mut descriptor = program.descriptor();
        descriptor.required_backend_digest = self.backend_digest;
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        check_status(
            "cugeo_geometry_cudf_program_compile_records",
            // SAFETY: the owned descriptor and its backing arrays are live.
            unsafe {
                (self.image.symbols.program_compile)(
                    context.raw,
                    &descriptor,
                    &mut raw,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_program_compile_records"));
        }
        let mut native = NativeProjectionProgram {
            image: Arc::clone(&self.image),
            raw,
            info: program_info(),
            read,
        };
        check_status(
            "cugeo_geometry_cudf_program_get_info",
            // SAFETY: program and output record remain live.
            unsafe {
                (self.image.symbols.program_get_info)(native.raw, &mut native.info, &mut diagnostic)
            },
            &diagnostic,
        )?;
        if native.info.bound_backend_digest != self.backend_digest
            || native.info.program_identity.is_zero()
            || native.info.physical_program_seal != descriptor.physical_program_seal
            || native.info.result_contract_digest != descriptor.result_contract_digest
        {
            return Err(NativeProjectionRequestError::contract(
                "cugeo_geometry_cudf_program_get_info",
                "compiled identity, seal, result contract, or backend binding differs from the descriptor",
            ));
        }
        Ok(native)
    }

    fn import_table(
        &mut self,
        context: &mut Self::Context,
        _program: &mut Self::Program,
        input: &BoundInput,
    ) -> Result<Self::Table, Self::Error> {
        let owned =
            CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(input).map_err(|error| {
                NativeProjectionRequestError::contract(
                    "describe ordinary host input",
                    error.to_string(),
                )
            })?;
        let descriptor = owned.descriptor();
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the owned descriptor retains every source byte through the
        // complete synchronous snapshot import.
        check_status(
            "cugeo_geometry_cudf_table_import",
            unsafe {
                (self.image.symbols.table_import)(
                    context.raw,
                    &descriptor,
                    &mut raw,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_table_import"));
        }
        Ok(NativeProjectionTable {
            image: Arc::clone(&self.image),
            raw,
            input_id: input.input().as_str().as_bytes().to_vec(),
            table_version: descriptor.table_version,
            table_owner: descriptor.table_owner,
            row_domain_version: descriptor.row_domain_version,
            row_domain_owner: descriptor.row_domain_owner,
        })
    }

    fn execute(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        input: &mut Self::Table,
    ) -> Result<Self::Result, Self::Error> {
        let inputs = [execution_input(input, program.read)];
        let resources = self.config.resources;
        let envelopes = [
            // The synchronous table import has already charged and retained its
            // complete snapshot. Every projected column, a direct Field included,
            // is materialized as owned result storage in the query-local
            // relational resource.
            memory_envelope(CUGEO_GEOMETRY_CUDF_MEMORY_INPUT, 0),
            memory_envelope(CUGEO_GEOMETRY_CUDF_MEMORY_SPATIAL, 0),
            memory_envelope(
                CUGEO_GEOMETRY_CUDF_MEMORY_RELATIONAL,
                resources.relational_device_bytes,
            ),
            memory_envelope(
                CUGEO_GEOMETRY_CUDF_MEMORY_EXPORT,
                resources.export_device_bytes,
            ),
        ];
        let result_version = context.identity()?;
        let result_owner = context.identity()?;
        let row_domain_version = input.row_domain_version;
        let row_domain_owner = input.row_domain_owner;
        let contract = CugeoGeometryCudfResultContractIdentity {
            algorithm: CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
            result_contract: program.info.result_contract_digest,
            physical_program_seal: program.info.physical_program_seal,
        };
        let descriptor = CugeoGeometryCudfExecuteDesc {
            input_count: 1,
            inputs: inputs.as_ptr(),
            envelope_count: envelopes.len() as u64,
            envelopes: envelopes.as_ptr(),
            parameter_count: 0,
            parameters: ptr::null(),
            expected_program_identity: program.info.program_identity,
            result_version,
            result_owner,
            result_row_domain_version: row_domain_version,
            result_row_domain_owner: row_domain_owner,
            result_contract: contract,
            ..CugeoGeometryCudfExecuteDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: every handle and descriptor span remains live for execution.
        check_status(
            "cugeo_geometry_cudf_execute",
            unsafe {
                (self.image.symbols.execute)(
                    context.raw,
                    program.raw,
                    &descriptor,
                    &mut raw,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_execute"));
        }
        Ok(NativeProjectionResult {
            image: Arc::clone(&self.image),
            raw,
            contract,
            result_version,
            result_owner,
            row_domain_version,
            row_domain_owner,
            consumer_context: NativeProjectionConsumerContext {
                device_ordinal: context.info.device_ordinal,
                cuda_context: context.info.cuda_context,
                execution_stream: context.info.execution_stream,
                context_identity: context.info.context_identity,
            },
            context_raw: context.raw,
        })
    }

    fn validate_result(
        &mut self,
        result: &mut Self::Result,
        expected_fields: &[Field],
        expected_row_count: u64,
        maximum_rows: u64,
    ) -> Result<(), Self::Error> {
        validated_result_info(result, expected_fields, expected_row_count, maximum_rows)?;
        Ok(())
    }

    fn export_host(
        &mut self,
        result: &mut Self::Result,
        expected_fields: &[Field],
        expected_row_count: u64,
        maximum_rows: u64,
    ) -> Result<ProjectionHostResult, Self::Error> {
        let info =
            validated_result_info(result, expected_fields, expected_row_count, maximum_rows)?;
        let rows = usize::try_from(info.row_count).map_err(|_| {
            NativeProjectionRequestError::contract(
                "cugeo_geometry_cudf_result_to_host",
                "result row count is not host-addressable",
            )
        })?;
        let mut storage = expected_fields
            .iter()
            .map(|field| HostStorage::new(&field.value_type.data, rows))
            .collect::<Result<Vec<_>, _>>()?;
        let mut columns = expected_fields
            .iter()
            .zip(&mut storage)
            .map(|(field, storage)| host_column_desc(field, info.row_count, storage))
            .collect::<Result<Vec<_>, _>>()?;
        let mut table = CugeoGeometryCudfMutableHostTableDesc {
            shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
            row_count: info.row_count,
            column_count: columns.len() as u64,
            columns: pointer_or_null_mut(&mut columns),
            ..CugeoGeometryCudfMutableHostTableDesc::new()
        };
        let mut diagnostic = new_diagnostic();
        // SAFETY: every destination descriptor and allocation remains live and
        // has exact typed capacity for the synchronous copy.
        let status =
            unsafe { (self.image.symbols.result_to_host)(result.raw, &mut table, &mut diagnostic) };
        let storage = host_export_storage(status, storage);
        check_status("cugeo_geometry_cudf_result_to_host", status, &diagnostic)?;
        let storage = storage.ok_or_else(|| {
            NativeProjectionRequestError::contract(
                "cugeo_geometry_cudf_result_to_host",
                "success withheld storage",
            )
        })?;
        Ok(ProjectionHostResult::new(
            info.row_count,
            expected_fields
                .iter()
                .cloned()
                .zip(storage)
                .map(|(field, storage)| {
                    let validity = if field.value_type.nullable {
                        HostValidity::Bytes(Arc::from(storage.validity))
                    } else {
                        HostValidity::AllValid
                    };
                    ProjectionHostColumn::new(field, storage.values.into_public(), validity)
                })
                .collect(),
        ))
    }

    fn release_result(&mut self, result: Self::Result) {
        drop(result);
    }

    fn release_table(&mut self, table: Self::Table) {
        drop(table);
    }

    fn release_program(&mut self, program: Self::Program) {
        drop(program);
    }

    fn release_context(&mut self, context: Self::Context) {
        drop(context);
    }
}

fn validated_result_info(
    result: &NativeProjectionResult,
    expected_fields: &[Field],
    expected_row_count: u64,
    maximum_rows: u64,
) -> Result<CugeoGeometryCudfResultInfo, NativeProjectionRequestError> {
    let mut info = result_info();
    let mut diagnostic = new_diagnostic();
    // SAFETY: result and output metadata remain live.
    check_status(
        "cugeo_geometry_cudf_result_get_info",
        unsafe { (result.image.symbols.result_get_info)(result.raw, &mut info, &mut diagnostic) },
        &diagnostic,
    )?;
    validate_result_row_count(info.row_count, expected_row_count, maximum_rows)?;
    if info.shape != CUGEO_GEOMETRY_CUDF_SHAPE_RELATION
        || info.residency != CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA
        || info.column_count != expected_fields.len() as u64
        || info.contract != result.contract
        || info.result_version != result.result_version
        || info.result_owner != result.result_owner
        || info.row_domain_version != result.row_domain_version
        || info.row_domain_owner != result.row_domain_owner
    {
        return Err(NativeProjectionRequestError::contract(
            "cugeo_geometry_cudf_result_get_info",
            "native result metadata, row domain, or bounds differ from the request contract",
        ));
    }
    Ok(info)
}

fn validate_result_row_count(
    actual: u64,
    expected: u64,
    maximum: u64,
) -> Result<(), NativeProjectionRequestError> {
    if actual > maximum {
        return Err(NativeProjectionRequestError::contract(
            "cugeo_geometry_cudf_result_get_info",
            "native result row count exceeds the configured maximum before host allocation",
        ));
    }
    if actual != expected {
        return Err(NativeProjectionRequestError::contract(
            "cugeo_geometry_cudf_result_get_info",
            "native result row count differs from the imported input domain",
        ));
    }
    Ok(())
}

struct HostStorage {
    values: HostStorageValues,
    validity: Vec<u8>,
}

enum HostStorageValues {
    Boolean(Vec<u8>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    Float64(Vec<f64>),
}

impl HostStorageValues {
    fn len(&self) -> usize {
        match self {
            Self::Boolean(values) => values.len(),
            Self::Int32(values) => values.len(),
            Self::Int64(values) => values.len(),
            Self::Float64(values) => values.len(),
        }
    }

    fn into_public(self) -> ProjectionHostValues {
        match self {
            Self::Boolean(values) => ProjectionHostValues::Boolean(values),
            Self::Int32(values) => ProjectionHostValues::Int32(values),
            Self::Int64(values) => ProjectionHostValues::Int64(values),
            Self::Float64(values) => {
                ProjectionHostValues::Float64Bits(values.into_iter().map(f64::to_bits).collect())
            }
        }
    }
}

impl HostStorage {
    fn new(data_type: &DataType, rows: usize) -> Result<Self, NativeProjectionRequestError> {
        let values = match data_type {
            DataType::Boolean => HostStorageValues::Boolean(vec![0; rows]),
            DataType::Int32 => HostStorageValues::Int32(vec![0; rows]),
            DataType::Int64 => HostStorageValues::Int64(vec![0; rows]),
            DataType::Float64 => HostStorageValues::Float64(vec![0.0; rows]),
            _ => {
                return Err(NativeProjectionRequestError::contract(
                    "cugeo_geometry_cudf_result_to_host",
                    "ordinary projection result contains an unsupported logical type",
                ))
            }
        };
        Ok(Self {
            values,
            validity: vec![0; rows],
        })
    }
}

fn host_column_desc(
    field: &Field,
    row_count: u64,
    storage: &mut HostStorage,
) -> Result<CugeoGeometryCudfMutableHostColumnDesc, NativeProjectionRequestError> {
    let (logical_type, values, width) = match &mut storage.values {
        HostStorageValues::Boolean(values) => (
            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
            pointer_or_null_mut(values).cast(),
            1,
        ),
        HostStorageValues::Int32(values) => (
            CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            pointer_or_null_mut(values).cast(),
            size_of::<i32>(),
        ),
        HostStorageValues::Int64(values) => (
            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            pointer_or_null_mut(values).cast(),
            size_of::<i64>(),
        ),
        HostStorageValues::Float64(values) => (
            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
            pointer_or_null_mut(values).cast(),
            size_of::<f64>(),
        ),
    };
    let values_bytes = storage
        .values
        .len()
        .checked_mul(width)
        .and_then(|value| u64::try_from(value).ok())
        .ok_or_else(|| {
            NativeProjectionRequestError::contract(
                "cugeo_geometry_cudf_result_to_host",
                "host result allocation size overflow",
            )
        })?;
    let type_metadata =
        crate::data::c_abi::logical_type_metadata(&field.value_type).map_err(|error| {
            NativeProjectionRequestError::contract("host result type", error.to_string())
        })?;
    if type_metadata.logical_type != logical_type {
        return Err(NativeProjectionRequestError::contract(
            "host result type",
            "host storage does not match the exact result logical type",
        ));
    }
    Ok(CugeoGeometryCudfMutableHostColumnDesc {
        field_id: field.id.0,
        logical_type,
        decimal_precision: type_metadata.decimal_precision,
        decimal_scale: type_metadata.decimal_scale,
        time_unit: type_metadata.time_unit,
        timestamp_adjusted_to_utc: type_metadata.timestamp_adjusted_to_utc,
        type_digest: type_metadata.type_digest,
        nullable: u32::from(field.value_type.nullable),
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        field_name: bytes(field.name.as_bytes()),
        row_count,
        values,
        values_bytes,
        text_offsets: ptr::null_mut(),
        text_offsets_bytes: 0,
        text_chars: ptr::null_mut(),
        text_chars_bytes: 0,
        validity: if field.value_type.nullable {
            pointer_or_null_mut(&mut storage.validity)
        } else {
            ptr::null_mut()
        },
        validity_bytes: if field.value_type.nullable {
            storage.validity.len() as u64
        } else {
            0
        },
        ..CugeoGeometryCudfMutableHostColumnDesc::new()
    })
}

fn execution_input(table: &NativeProjectionTable, read: u64) -> CugeoGeometryCudfExecutionInput {
    CugeoGeometryCudfExecutionInput {
        input_id: bytes(&table.input_id),
        read_id: read,
        table: table.raw,
        table_version: table.table_version,
        table_owner: table.table_owner,
        ..CugeoGeometryCudfExecutionInput::new()
    }
}

fn memory_envelope(domain: u32, bytes: u64) -> CugeoGeometryCudfMemoryEnvelope {
    CugeoGeometryCudfMemoryEnvelope {
        domain,
        bytes,
        ..CugeoGeometryCudfMemoryEnvelope::new()
    }
}

fn validate_config(
    config: &NativeProjectionRuntimeConfig,
) -> Result<(), NativeProjectionRequestError> {
    let resources = config.resources;
    let domains = [
        resources.input_device_bytes,
        resources.relational_device_bytes,
        resources.export_device_bytes,
    ];
    if resources.device_ordinal < 0
        || config.expected_backend_digest.bytes == [0; 32]
        || domains
            .iter()
            .any(|&bytes| bytes == 0 || bytes > resources.composite_device_bytes)
    {
        return Err(NativeProjectionRequestError::contract(
            "validate runtime bootstrap",
            "backend identity or checked native resource envelopes are invalid or incomplete",
        ));
    }
    Ok(())
}

fn check_status(
    operation: &'static str,
    status: i32,
    diagnostic: &CugeoGeometryCudfDiagnostic,
) -> Result<(), NativeProjectionRequestError> {
    if status == CUGEO_GEOMETRY_CUDF_SUCCESS {
        Ok(())
    } else {
        let status =
            if diagnostic.status == CUGEO_GEOMETRY_CUDF_SUCCESS || diagnostic.status == status {
                status
            } else {
                diagnostic.status
            };
        Err(NativeProjectionRequestError::native(
            operation,
            operation_status(status, diagnostic),
            diagnostic,
        ))
    }
}

fn operation_status(status: i32, _diagnostic: &CugeoGeometryCudfDiagnostic) -> i32 {
    status
}

fn null_success(operation: &'static str) -> NativeProjectionRequestError {
    NativeProjectionRequestError::contract(operation, "native success returned a null handle")
}

fn bytes(value: &[u8]) -> CugeoGeometryCudfBytes {
    CugeoGeometryCudfBytes {
        data: value.as_ptr(),
        size: value.len() as u64,
    }
}

fn pointer_or_null_mut<T>(values: &mut [T]) -> *mut T {
    if values.is_empty() {
        ptr::null_mut()
    } else {
        values.as_mut_ptr()
    }
}

fn new_diagnostic() -> CugeoGeometryCudfDiagnostic {
    CugeoGeometryCudfDiagnostic {
        status: CUGEO_GEOMETRY_CUDF_SUCCESS,
        message: [0; CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES as usize],
        ..CugeoGeometryCudfDiagnostic::new()
    }
}

fn build_identity_info() -> CugeoGeometryCudfBuildIdentityInfo {
    CugeoGeometryCudfBuildIdentityInfo {
        component_count: 0,
        components: ptr::null(),
        complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ..CugeoGeometryCudfBuildIdentityInfo::new()
    }
}

fn context_info() -> CugeoGeometryCudfContextInfo {
    CugeoGeometryCudfContextInfo {
        device_ordinal: -1,
        pinned_host_policy: 0,
        process_id: 0,
        maximum_rows: 0,
        input_device_bytes: 0,
        spatial_device_bytes: 0,
        relational_device_bytes: 0,
        export_device_bytes: 0,
        composite_device_bytes: 0,
        pinned_host_bytes: 0,
        device_memory_limit_bytes: 0,
        cuda_context: 0,
        execution_stream: 0,
        context_identity: CugeoGeometryCudfIdentity::ZERO,
        spatial_qualification_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ..CugeoGeometryCudfContextInfo::new()
    }
}

fn program_info() -> CugeoGeometryCudfProgramInfo {
    CugeoGeometryCudfProgramInfo {
        contract_digest: [0; 64],
        operation_count: 0,
        reference_count: 0,
        program_identity: CugeoGeometryCudfIdentity::ZERO,
        physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        result_contract_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        bound_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        normalized_record_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ..CugeoGeometryCudfProgramInfo::new()
    }
}

fn result_info() -> CugeoGeometryCudfResultInfo {
    CugeoGeometryCudfResultInfo {
        shape: 0,
        residency: 0,
        row_count: 0,
        column_count: 0,
        contract: CugeoGeometryCudfResultContractIdentity {
            algorithm: 0,
            result_contract: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        },
        result_version: CugeoGeometryCudfIdentity::ZERO,
        result_owner: CugeoGeometryCudfIdentity::ZERO,
        row_domain_version: CugeoGeometryCudfIdentity::ZERO,
        row_domain_owner: CugeoGeometryCudfIdentity::ZERO,
        retained_device_bytes: 0,
        retained_host_bytes: 0,
        ..CugeoGeometryCudfResultInfo::new()
    }
}

static NEXT_NAMESPACE: AtomicU64 = AtomicU64::new(1);

fn next_namespace() -> u64 {
    let value =
        (u64::from(std::process::id()) << 32) ^ NEXT_NAMESPACE.fetch_add(1, Ordering::Relaxed);
    if value == 0 {
        1
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_config_requires_backend_pin_and_domains_within_shared_budget() {
        let zero_pin = NativeProjectionRuntimeConfig::new(
            NativeProjectionResources::development(),
            CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        );
        assert!(validate_config(&zero_pin).is_err());

        // Every domain may use the whole shared budget.
        let shared = NativeProjectionResources {
            input_device_bytes: 64 << 20,
            relational_device_bytes: 64 << 20,
            export_device_bytes: 64 << 20,
            composite_device_bytes: 64 << 20,
            ..NativeProjectionResources::development()
        };
        assert!(validate_config(&NativeProjectionRuntimeConfig::new(
            shared,
            CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        ))
        .is_ok());

        let oversized = NativeProjectionRuntimeConfig::new(
            NativeProjectionResources {
                input_device_bytes: u64::MAX,
                ..NativeProjectionResources::development()
            },
            CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        );
        assert!(validate_config(&oversized).is_err());
    }

    #[test]
    fn native_row_count_rejects_mismatch_and_oversize_before_allocation() {
        let mismatch = validate_result_row_count(2, 1, 3).unwrap_err();
        assert!(mismatch.to_string().contains("imported input domain"));

        let oversize = validate_result_row_count(4, 4, 3).unwrap_err();
        assert!(oversize.to_string().contains("before host allocation"));
    }
}
