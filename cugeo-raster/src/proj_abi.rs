// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one Rust mirror of cugeo-proj's C ABI (`cugeo/proj/proj.h`,
//! `cugeo/proj/frame.h` and `cugeo/proj/resolution.h`).
//!
//! Records match the C layouts field for field; every caller sets `abi_size`
//! to the record's `size_of`. Entry points return a `cugeo_proj_error_code`,
//! which [`check`] classifies. Host resolution, execution and rectangle queries
//! serve ordinary metadata utilities. CUDA entry points require `cuda`. Every native
//! consumer verifies the shared ABI before creating an owner.

use crate::Result;
#[cfg(feature = "cuda")]
use std::ffi::c_int;
use std::ffi::{c_char, c_void};

/// The cugeo-proj ABI version these records mirror.
pub(crate) const ABI_VERSION: u32 = 12;

pub(crate) const FAMILY_WGS84_GEOGRAPHIC: u32 = 1;
pub(crate) const FAMILY_WGS84_UTM: u32 = 2;
pub(crate) const FAMILY_WEB_MERCATOR: u32 = 3;

/// `cugeo_proj_error`.
#[repr(C)]
pub(crate) struct ProjError {
    pub(crate) abi_size: u32,
    pub(crate) code: u32,
    pub(crate) message: [c_char; 512],
}

/// `cugeo_proj_preparation_info`.
#[repr(C)]
pub(crate) struct ProjPreparationInfo {
    pub(crate) abi_size: u32,
    pub(crate) admitted: u32,
    pub(crate) retained_bytes: usize,
    pub(crate) peak_bytes: usize,
    pub(crate) metadata_axis_count: usize,
    pub(crate) borrowed_input_bytes: usize,
    pub(crate) external_retained_bytes: usize,
}

/// `cugeo_proj_crs_plan_options`.
#[repr(C)]
pub(crate) struct CrsPlanOptions {
    pub(crate) abi_size: u32,
    pub(crate) source_crs: *const c_char,
    pub(crate) target_crs: *const c_char,
    pub(crate) dimensions: u32,
    pub(crate) always_xy: u32,
    pub(crate) allow_ballpark: u32,
    pub(crate) allow_network: u32,
    pub(crate) allow_identity: u32,
}

/// `cugeo_proj_buffer`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ProjBuffer {
    pub(crate) abi_size: u32,
    pub(crate) reserved: u32,
    pub(crate) data: *mut c_void,
    pub(crate) extent_bytes: usize,
    pub(crate) offset_bytes: usize,
    pub(crate) stride_bytes: usize,
    pub(crate) count: usize,
}

/// `cugeo_proj_status_buffer`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct StatusBuffer {
    pub(crate) abi_size: u32,
    pub(crate) reserved: u32,
    pub(crate) data: *mut u8,
    pub(crate) extent_bytes: usize,
    pub(crate) offset_bytes: usize,
    pub(crate) stride_bytes: usize,
    pub(crate) count: usize,
}

/// `cugeo_proj_convergence_io` from `cugeo/proj/convergence.h`.
#[cfg(feature = "cuda")]
#[repr(C)]
pub(crate) struct ConvergenceIo {
    pub(crate) abi_size: u32,
    pub(crate) reserved: u32,
    pub(crate) longitude: ProjBuffer,
    pub(crate) latitude: ProjBuffer,
    pub(crate) convergence: ProjBuffer,
    pub(crate) status: StatusBuffer,
}

/// `cugeo_proj_transform_io`; the validity pointers are `cugeo_proj_bitmap`.
#[repr(C)]
pub(crate) struct TransformIo {
    pub(crate) abi_size: u32,
    pub(crate) reserved: u32,
    pub(crate) x: ProjBuffer,
    pub(crate) y: ProjBuffer,
    pub(crate) out_x: ProjBuffer,
    pub(crate) out_y: ProjBuffer,
    pub(crate) input_validity: *const c_void,
    pub(crate) output_validity: *mut c_void,
    pub(crate) status: StatusBuffer,
    pub(crate) failure_causes: *mut StatusBuffer,
}

/// `cugeo_proj_transform_io_3d`; the validity pointers are `cugeo_proj_bitmap`.
#[repr(C)]
pub(crate) struct TransformIo3d {
    pub(crate) abi_size: u32,
    pub(crate) reserved: u32,
    pub(crate) x: ProjBuffer,
    pub(crate) y: ProjBuffer,
    pub(crate) z: ProjBuffer,
    pub(crate) out_x: ProjBuffer,
    pub(crate) out_y: ProjBuffer,
    pub(crate) out_z: ProjBuffer,
    pub(crate) input_validity: *const c_void,
    pub(crate) output_validity: *mut c_void,
    pub(crate) status: StatusBuffer,
    pub(crate) failure_causes: *mut StatusBuffer,
}

impl TransformIo3d {
    pub(crate) fn from_xy(io: &TransformIo) -> Self {
        let empty = || ProjBuffer {
            abi_size: 0,
            reserved: 0,
            data: std::ptr::null_mut(),
            extent_bytes: 0,
            offset_bytes: 0,
            stride_bytes: 0,
            count: 0,
        };
        Self {
            abi_size: std::mem::size_of::<Self>() as u32,
            reserved: 0,
            x: io.x,
            y: io.y,
            z: empty(),
            out_x: io.out_x,
            out_y: io.out_y,
            out_z: empty(),
            input_validity: io.input_validity,
            output_validity: io.output_validity,
            status: io.status,
            failure_causes: io.failure_causes,
        }
    }
}

extern "C" {
    pub(crate) fn cugeo_proj_resolution_executor(
        resolution: *const c_void,
        axis_order: u32,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        executor: *mut u32,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_plan_create_resolution(
        resolution: *const c_void,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    #[cfg(feature = "cuda")]
    pub(crate) fn cugeo_proj_workspace_requested_bytes(
        workspace: *const c_void,
        bytes: *mut usize,
        error: *mut ProjError,
    ) -> u32;
    #[cfg(feature = "cuda")]
    pub(crate) fn cugeo_proj_prepared_explain(
        prepared: *const c_void,
        buffer: *mut c_char,
        capacity: usize,
        required: *mut usize,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_crs_create(
        request: *const c_char,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_crs_release(crs: *mut c_void);
    pub(crate) fn cugeo_proj_crs_equals(
        left: *const c_void,
        right: *const c_void,
        criterion: u32,
        equal: *mut u32,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_crs_component(
        crs: *const c_void,
        role: u32,
        index: usize,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_crs_info(
        crs: *const c_void,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        buffer: *mut c_char,
        capacity: usize,
        required: *mut usize,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_crs_export(
        crs: *const c_void,
        format: u32,
        buffer: *mut c_char,
        capacity: usize,
        required: *mut usize,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_crs_equivalent_epsg(
        crs: *const c_void,
        criterion: u32,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        code: *mut u32,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_crs_family(
        crs: *const c_void,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        profile: *mut u32,
        error: *mut ProjError,
    ) -> u32;
    #[cfg(feature = "cuda")]
    pub(crate) fn cugeo_proj_utm_convergence_enqueue(
        prepared: *const c_void,
        io: *const ConvergenceIo,
        stream: usize,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_abi_version() -> u32;
    pub(crate) fn cugeo_proj_plan_create_crs(
        options: *const CrsPlanOptions,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_plan_release(plan: *mut c_void);
    pub(crate) fn cugeo_proj_transform_host(
        plan: *const c_void,
        io: *const TransformIo,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        error: *mut ProjError,
    ) -> u32;
}

#[cfg(feature = "cuda")]
extern "C" {
    pub(crate) fn cugeo_proj_device_resource_create(
        options: *const DeviceResourceOptions,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_device_resource_release(resource: *mut c_void);
    pub(crate) fn cugeo_proj_prepare_cuda(
        plan: *const c_void,
        context: usize,
        resource: *mut c_void,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_prepared_release(prepared: *mut c_void);
    pub(crate) fn cugeo_proj_workspace_create_for_count(
        prepared: *const c_void,
        maximum_rows: usize,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_workspace_release(workspace: *mut c_void);
    pub(crate) fn cugeo_proj_enqueue(
        prepared: *const c_void,
        workspace: *mut c_void,
        io: *const TransformIo,
        stream: usize,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_execution_query(
        execution: *mut c_void,
        complete: *mut c_int,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_execution_wait(execution: *mut c_void, error: *mut ProjError) -> u32;
    pub(crate) fn cugeo_proj_execution_release(execution: *mut c_void);
    pub(crate) fn cugeo_proj_route_execution_query(
        execution: *mut c_void,
        complete: *mut c_int,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_route_execution_wait(
        execution: *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_route_execution_release(execution: *mut c_void);
}

#[cfg(feature = "cuda")]
#[repr(C)]
pub(crate) struct DeviceResourceOptions {
    pub(crate) abi_size: u32,
    pub(crate) reserved: u32,
    pub(crate) owner: *mut c_void,
    pub(crate) allocate:
        unsafe extern "C" fn(*mut c_void, usize, usize, usize, *mut *mut c_void) -> u32,
    pub(crate) deallocate: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, usize, usize),
    pub(crate) release: unsafe extern "C" fn(*mut c_void),
    pub(crate) cuda_context: usize,
    pub(crate) stream: usize,
}

extern "C" {
    pub(crate) fn cugeo_proj_resolution_create(
        request: *const c_char,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_resolution_dimensions(
        resolution: *const c_void,
        dimensions: *mut u32,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_resolution_explain(
        resolution: *const c_void,
        buffer: *mut c_char,
        capacity: usize,
        required: *mut usize,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_resolution_release(resolution: *mut c_void);
    pub(crate) fn cugeo_proj_host_transform_create(
        resolution: *const c_void,
        axis_order: u32,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_host_transform_3d(
        transform: *const c_void,
        io: *const TransformIo3d,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_host_transform_certify_rectangle(
        transform: *const c_void,
        min_first: f64,
        min_second: f64,
        max_first: f64,
        max_second: f64,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_host_transform_create_inverse(
        source: *const c_void,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_host_transform_release(transform: *mut c_void);
}

#[cfg(feature = "cuda")]
extern "C" {
    pub(crate) fn cugeo_proj_route_prepare_cuda(
        resolution: *const c_void,
        axis_order: u32,
        context: usize,
        resource: *mut c_void,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_route_explain(
        prepared: *const c_void,
        buffer: *mut c_char,
        capacity: usize,
        required: *mut usize,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_route_prepared_release(prepared: *mut c_void);
    pub(crate) fn cugeo_proj_route_workspace_create(
        prepared: *const c_void,
        maximum_rows: usize,
        memory_budget_bytes: usize,
        retained_input_bytes: usize,
        memory_info: *mut ProjPreparationInfo,
        output: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_route_workspace_release(workspace: *mut c_void);
    pub(crate) fn cugeo_proj_route_enqueue(
        prepared: *const c_void,
        workspace: *mut c_void,
        io: *const TransformIo3d,
        stream: usize,
        execution: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
}

/// An empty error record, ready to pass to an entry point.
pub(crate) fn error_record() -> ProjError {
    ProjError {
        abi_size: std::mem::size_of::<ProjError>() as u32,
        code: 0,
        message: [0; 512],
    }
}

/// Classify an entry point's status through
/// [`crate::error::cugeo_proj_result`], carrying `error`'s message.
pub(crate) fn check(code: u32, error: &ProjError, operation: &str) -> Result<()> {
    crate::error::cugeo_proj_result(code, &error.message, operation)
}

/// Refuse a shared payload before invoking any version-dependent interface.
pub(crate) fn check_abi() -> Result<()> {
    let observed = unsafe { cugeo_proj_abi_version() };
    if observed != ABI_VERSION {
        return Err(crate::Error::Unsupported(format!(
            "missing capability: cugeo-proj ABI {observed} is incompatible with ABI {ABI_VERSION}"
        )));
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct EnuFrame {
    pub(crate) abi_size: u32,
    pub(crate) reserved: u32,
    pub(crate) anchor: [f64; 3],
    pub(crate) origin: [f64; 3],
    pub(crate) basis: [f64; 9],
}

#[repr(C)]
pub(crate) struct GeocentricOptions {
    pub(crate) abi_size: u32,
    pub(crate) profile: u32,
    pub(crate) direction: u32,
    pub(crate) dimensions: u32,
    pub(crate) always_xy: u32,
    pub(crate) allow_ballpark: u32,
    pub(crate) allow_network: u32,
    pub(crate) reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GeocentricPlan {
    pub(crate) integers: [u32; 8],
    pub(crate) scalars: [f64; 8],
}

#[repr(C)]
pub(crate) struct GeocentricIo {
    pub(crate) abi_size: u32,
    pub(crate) reserved: u32,
    pub(crate) x: ProjBuffer,
    pub(crate) y: ProjBuffer,
    pub(crate) z: ProjBuffer,
    pub(crate) out_x: ProjBuffer,
    pub(crate) out_y: ProjBuffer,
    pub(crate) out_z: ProjBuffer,
    pub(crate) input_validity: *const c_void,
    pub(crate) output_validity: *mut c_void,
    pub(crate) status: StatusBuffer,
}

extern "C" {
    pub(crate) fn cugeo_proj_wgs84_enu_frame_prepare(
        anchor: *const [f64; 3],
        out: *mut EnuFrame,
        status: *mut u8,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_geocentric_plan_create_v1(
        options: *const GeocentricOptions,
        out: *mut GeocentricPlan,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_geocentric_transform_host_v1(
        plan: *const GeocentricPlan,
        io: *const GeocentricIo,
        error: *mut ProjError,
    ) -> u32;
}

#[cfg(feature = "cuda")]
extern "C" {
    pub(crate) fn cugeo_proj_geocentric_prepare_cuda(
        plan: *const GeocentricPlan,
        context: usize,
        resource: *mut c_void,
        out: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_geocentric_prepared_release_v1(prepared: *mut c_void);
    pub(crate) fn cugeo_proj_geocentric_workspace_create_for_count_v1(
        prepared: *const c_void,
        count: usize,
        out: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_geocentric_workspace_release_v1(workspace: *mut c_void);
    pub(crate) fn cugeo_proj_geocentric_enqueue_v1(
        prepared: *const c_void,
        workspace: *mut c_void,
        io: *const GeocentricIo,
        stream: usize,
        execution: *mut *mut c_void,
        error: *mut ProjError,
    ) -> u32;
    pub(crate) fn cugeo_proj_geocentric_execution_release_v1(execution: *mut c_void);
}
