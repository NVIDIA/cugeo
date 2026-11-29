// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The parity tests' Rust mirror of the Arrow C Data structs and of the
//! cugeo-geometry-cudf public, test-support and cugeo-geometry-cuda entry points they call
//! by symbol: constants, `#[repr(C)]` records and function-pointer types.

use super::*;

use cugeo_geometry_cuda::raw as sdk_raw;
pub use sdk_raw::{
    ContractDigestFn as CugeoGeometryCudaContractDigest, Diagnostic as CugeoGeometryCudaDiagnostic,
    GeometryDesc as CugeoGeometryCudaGeometryDesc,
    GeometryIdentity as CugeoGeometryCudaGeometryIdentity,
    MemoryInfo as CugeoGeometryCudaMemoryInfo,
    CONTRACT_DIGEST as CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,
};

pub const ARROW_FLAG_NULLABLE: i64 = 2;
pub const ARROW_DEVICE_CPU: i32 = 1;
pub const ARROW_DEVICE_CUDA: i32 = 2;
pub const CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_CREATE: u32 = 1;
pub const CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_RECORD: u32 = 2;
pub const CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_STREAM_SYNCHRONIZE: u32 = 3;
pub const CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_DESTROY: u32 = 4;
pub const CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_NONE: u32 = 0;
pub const CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_SCHEMA_RELEASE: u32 = 1;
pub const CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONTEXT_POP: u32 = 11;
pub const CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_CREATE: u32 = 1;
pub const CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_RECORD: u32 = 2;
pub const CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_CONTEXT_POP: u32 = 3;
pub const CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_CONTEXT_POP: u32 = 7;
pub const CUGEO_GEOMETRY_CUDF_TEST_MEMORY_CATEGORY_COUNT: usize = 10;
pub const CUGEO_GEOMETRY_CUDF_TEST_MEMORY_PROCESS_DEVICE: usize = 0;
pub const CUGEO_GEOMETRY_CUDF_TEST_MEMORY_PROCESS_PINNED_HOST: usize = 4;
pub const CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_OWNED: usize = 5;

pub const CUGEO_GEOMETRY_CUDF_TEST_MEMORY_INPUT_EXTERNAL: usize = 6;
#[cfg(feature = "cudf-request")]
pub const CUGEO_GEOMETRY_CUDF_TEST_MEMORY_RESULT_SPATIAL: usize = 7;
pub const CUGEO_GEOMETRY_CUDF_TEST_MEMORY_RESULT_RELATIONAL: usize = 8;
pub const CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE: usize = 9;
pub const CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES: u64 = 4096;

pub type ArrowSchemaRelease = unsafe extern "C" fn(*mut ArrowSchema);
pub type ArrowArrayRelease = unsafe extern "C" fn(*mut ArrowArray);

#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<ArrowSchemaRelease>,
    pub private_data: *mut c_void,
}

impl Default for ArrowSchema {
    fn default() -> Self {
        Self {
            format: ptr::null(),
            name: ptr::null(),
            metadata: ptr::null(),
            flags: 0,
            n_children: 0,
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }
}

#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<ArrowArrayRelease>,
    pub private_data: *mut c_void,
}

impl Default for ArrowArray {
    fn default() -> Self {
        Self {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: ptr::null_mut(),
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }
}

#[repr(C)]
pub struct ArrowDeviceArray {
    pub array: ArrowArray,
    pub device_id: i64,
    pub device_type: i32,
    pub sync_event: *mut c_void,
    pub reserved: [i64; 3],
}

impl Default for ArrowDeviceArray {
    fn default() -> Self {
        Self {
            array: ArrowArray::default(),
            device_id: -1,
            device_type: ARROW_DEVICE_CPU,
            sync_event: ptr::null_mut(),
            reserved: [0; 3],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CugeoGeometryCudfTestMemoryCounter {
    pub live: u64,
    pub peak: u64,
    pub total: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CugeoGeometryCudfTestContextMemoryTelemetry {
    pub struct_size: u32,

    pub admitted_device_bytes: u64,
    pub available_device_bytes: u64,
    pub live_queries: u64,
    pub admitted_queries: u64,
    pub live_input_reservations: u64,
    pub unique_external_input_allocations: u64,
    pub live_result_reservations: u64,
    pub published_result_reservations: u64,
    pub retired_result_reservations: u64,
    pub live_export_reservations: u64,
    pub peak_live_export_reservations: u64,
    pub admitted_export_reservations: u64,
    pub rejected_export_reservations: u64,
    pub live_export_resource_adaptors: u64,
    pub constructed_export_resource_adaptors: u64,
    pub destroyed_export_resource_adaptors: u64,
    pub categories:
        [CugeoGeometryCudfTestMemoryCounter; CUGEO_GEOMETRY_CUDF_TEST_MEMORY_CATEGORY_COUNT],
    pub reserved: [u64; 4],
}

impl CugeoGeometryCudfTestContextMemoryTelemetry {
    pub fn output() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,

            admitted_device_bytes: u64::MAX,
            available_device_bytes: u64::MAX,
            live_queries: u64::MAX,
            admitted_queries: u64::MAX,
            live_input_reservations: u64::MAX,
            unique_external_input_allocations: u64::MAX,
            live_result_reservations: u64::MAX,
            published_result_reservations: u64::MAX,
            retired_result_reservations: u64::MAX,
            live_export_reservations: u64::MAX,
            peak_live_export_reservations: u64::MAX,
            admitted_export_reservations: u64::MAX,
            rejected_export_reservations: u64::MAX,
            live_export_resource_adaptors: u64::MAX,
            constructed_export_resource_adaptors: u64::MAX,
            destroyed_export_resource_adaptors: u64::MAX,
            categories: [CugeoGeometryCudfTestMemoryCounter {
                live: u64::MAX,
                peak: u64::MAX,
                total: u64::MAX,
            }; CUGEO_GEOMETRY_CUDF_TEST_MEMORY_CATEGORY_COUNT],
            reserved: [u64::MAX; 4],
        }
    }
}

#[cfg(feature = "cudf-request")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CugeoGeometryCudfTestResultMemoryTelemetry {
    pub struct_size: u32,

    pub result_id: u64,
    pub external_envelope_bytes: u64,
    pub spatial_envelope_bytes: u64,
    pub relational_envelope_bytes: u64,
    pub retained_spatial_device_bytes: u64,
    pub peak_spatial_device_bytes: u64,
    pub retained_relational_device_bytes: u64,
    pub unique_relational_allocations: u64,
    pub export_device_ceiling_bytes: u64,
    pub relational_charged_live_bytes: u64,
    pub relational_upstream_live_bytes: u64,
    pub relational_upstream_peak_bytes: u64,
    pub relational_upstream_total_bytes: u64,
    pub relational_upstream_live_allocations: u64,
    pub relational_upstream_peak_allocations: u64,
    pub relational_upstream_total_allocations: u64,
    pub reserved: [u64; 2],
}

#[cfg(feature = "cudf-request")]
impl CugeoGeometryCudfTestResultMemoryTelemetry {
    pub fn output() -> Self {
        // Every payload field is overwritten by the native output contract.
        Self {
            struct_size: size_of::<Self>() as u32,

            result_id: u64::MAX,
            external_envelope_bytes: u64::MAX,
            spatial_envelope_bytes: u64::MAX,
            relational_envelope_bytes: u64::MAX,
            retained_spatial_device_bytes: u64::MAX,
            peak_spatial_device_bytes: u64::MAX,
            retained_relational_device_bytes: u64::MAX,
            unique_relational_allocations: u64::MAX,
            export_device_ceiling_bytes: u64::MAX,
            relational_charged_live_bytes: u64::MAX,
            relational_upstream_live_bytes: u64::MAX,
            relational_upstream_peak_bytes: u64::MAX,
            relational_upstream_total_bytes: u64::MAX,
            relational_upstream_live_allocations: u64::MAX,
            relational_upstream_peak_allocations: u64::MAX,
            relational_upstream_total_allocations: u64::MAX,
            reserved: [u64::MAX; 2],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CugeoGeometryCudfTestCurrentResourceTelemetry {
    pub struct_size: u32,

    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub total_bytes: u64,
    pub live_allocations: u64,
    pub peak_allocations: u64,
    pub total_allocations: u64,
    pub sentinel_bytes: u64,
    pub reserved: [u64; 4],
}

impl CugeoGeometryCudfTestCurrentResourceTelemetry {
    pub fn output() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,

            live_bytes: u64::MAX,
            peak_bytes: u64::MAX,
            total_bytes: u64::MAX,
            live_allocations: u64::MAX,
            peak_allocations: u64::MAX,
            total_allocations: u64::MAX,
            sentinel_bytes: u64::MAX,
            reserved: [u64::MAX; 4],
        }
    }
}

pub struct SendArrowExport {
    pub status: i32,
    pub schema: ArrowSchema,
    pub array: ArrowDeviceArray,
    pub diagnostic: CugeoGeometryCudfDiagnostic,
}

// SAFETY: completed Arrow export calls return independent roots whose native
// closures retain all producer storage. This test joins the worker before the
// roots are inspected or released on the main thread.
unsafe impl Send for SendArrowExport {}

pub type CompileReport = unsafe extern "C" fn(
    *const CugeoGeometryCudfProgramDesc,
    *const CugeoGeometryCudfDigest256,
    *mut CugeoGeometryCudfProgramInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ExternalOwnerCreate = unsafe extern "C" fn(
    *const CugeoGeometryCudfExternalOwnerDesc,
    *mut *mut CugeoGeometryCudfExternalOwner,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ExternalOwnerRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfExternalOwner);
pub type GetBuildIdentity = CugeoGeometryCudfGetBuildIdentity;
pub type ContextCreate = unsafe extern "C" fn(
    *const CugeoGeometryCudfContextDesc,
    *mut *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ContextGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfContextInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
#[cfg(feature = "cudf-request")]
pub type ContextGetDeviceMemory = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfDeviceMemoryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
#[repr(C)]
pub struct CugeoGeometryCudaContext {
    pub _private: [u8; 0],
}
pub type ContextBorrowCugeoGeometryCuda = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut *mut CugeoGeometryCudaContext,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type CugeoGeometryCudaGeometryUpload = unsafe extern "C" fn(
    *mut CugeoGeometryCudaContext,
    *const CugeoGeometryCudaGeometryDesc,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaDiagnostic,
) -> i32;
pub type CugeoGeometryCudaGeometryRelease = unsafe extern "C" fn(*mut CugeoGeometryCudaGeometry);
pub type CugeoGeometryCudaContextGetMemoryInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudaContext,
    *mut CugeoGeometryCudaMemoryInfo,
    *mut CugeoGeometryCudaDiagnostic,
) -> i32;
pub type ContextRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfContext);
pub type ProgramCompile = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfProgramDesc,
    *mut *mut CugeoGeometryCudfProgram,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ProgramGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfProgram,
    *mut CugeoGeometryCudfProgramInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ProgramRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfProgram);
pub type TableImport = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfTableDesc,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ProviderSpatialTableImport = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfProviderSpatialTableDesc,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type TableRetain = unsafe extern "C" fn(*mut CugeoGeometryCudfTable);
pub type TableRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfTable);
pub type Execute = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfProgram,
    *const CugeoGeometryCudfExecuteDesc,
    *mut *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
#[cfg_attr(not(feature = "cudf-request"), allow(dead_code))]
pub type ExecuteFailStageSpatialCall = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfProgram,
    *const CugeoGeometryCudfExecuteDesc,
    u64,
    *mut u64,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ExecuteFailResultStateOnce = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfProgram,
    *const CugeoGeometryCudfExecuteDesc,
    u32,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ResultGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfResultInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ResultToHost = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfMutableHostTableDesc,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ResultBorrowCuda = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *const CugeoGeometryCudfCudaConsumer,
    *mut CugeoGeometryCudfTableView,
    *mut *mut CugeoGeometryCudfResultLease,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ResultLeaseRelease = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResultLease,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ResultLeaseReleaseFailOnce = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResultLease,
    u32,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ResultExportArrowDevice = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *const CugeoGeometryCudfCudaConsumer,
    *const CugeoGeometryCudfArrowExportOptions,
    *mut ArrowSchema,
    *mut ArrowDeviceArray,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ResultExportArrowSchema = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *const CugeoGeometryCudfArrowExportOptions,
    *mut ArrowSchema,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ResultExportArrowDeviceFailRetirementOnce = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *const CugeoGeometryCudfCudaConsumer,
    u32,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type CudfConsumeArrowDevice = unsafe extern "C" fn(
    *const ArrowSchema,
    *const ArrowDeviceArray,
    u64,
    *mut CugeoGeometryCudfMutableHostTableDesc,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ContextMemoryTelemetry = unsafe extern "C" fn(
    *const CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfTestContextMemoryTelemetry,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
#[cfg(feature = "cudf-request")]
pub type ResultMemoryTelemetry = unsafe extern "C" fn(
    *const CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfTestResultMemoryTelemetry,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type PinnedResourceObserver = unsafe extern "C" fn(*mut CugeoGeometryCudfDiagnostic) -> i32;
pub type CurrentResourceObserverCreate =
    unsafe extern "C" fn(u64, *mut *mut c_void, *mut CugeoGeometryCudfDiagnostic) -> i32;
pub type CurrentResourceObserverTelemetry = unsafe extern "C" fn(
    *const c_void,
    *mut CugeoGeometryCudfTestCurrentResourceTelemetry,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type CurrentResourceObserverRelease = unsafe extern "C" fn(
    *mut c_void,
    *mut CugeoGeometryCudfTestCurrentResourceTelemetry,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
#[cfg(feature = "cudf-request")]
pub type ResultRetain = unsafe extern "C" fn(*mut CugeoGeometryCudfResult);
pub type ResultRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfResult);
pub type TableValidate = unsafe extern "C" fn(
    *const CugeoGeometryCudfTableDesc,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub type ProviderSpatialTableValidate = unsafe extern "C" fn(
    *const CugeoGeometryCudfProviderSpatialTableDesc,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
