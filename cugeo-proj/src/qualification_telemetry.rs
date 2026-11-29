// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private entrypoints for the opt-in CUDA qualification build.
//!
//! These symbols are intentionally absent from ordinary CPU and CUDA builds
//! and are not part of the public C header or ABI stability contract.

use std::ffi::c_void;

type CudaError = i32;

unsafe extern "C" {
    fn cugeo_proj_qualification_configure_cylindrical(
        records: *mut c_void,
        record_count: u32,
        forced_iteration_cap: u32,
        stream: *mut c_void,
    ) -> CudaError;
    fn cugeo_proj_qualification_configure_equal_area(
        records: *mut c_void,
        record_count: u32,
        forced_iteration_cap: u32,
        stream: *mut c_void,
    ) -> CudaError;
    fn cugeo_proj_qualification_configure_sinu_robin(
        records: *mut c_void,
        record_count: u32,
        forced_iteration_cap: u32,
        stream: *mut c_void,
    ) -> CudaError;
    fn cugeo_proj_qualification_configure_world(
        records: *mut c_void,
        record_count: u32,
        forced_iteration_cap: u32,
        stream: *mut c_void,
    ) -> CudaError;
    fn cugeo_proj_qualification_configure_specialized(
        records: *mut c_void,
        record_count: u32,
        forced_iteration_cap: u32,
        stream: *mut c_void,
    ) -> CudaError;
    fn cugeo_proj_qualification_configure_repair(
        records: *mut c_void,
        record_count: u32,
        forced_iteration_cap: u32,
        stream: *mut c_void,
    ) -> CudaError;
}

/// Bind a caller-owned device record array to every instrumented translation
/// unit. The asynchronous symbol copies are ordered on `stream` before any
/// public enqueue submitted to that same stream.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cugeo_proj_qualification_configure_solver_telemetry(
    records: *mut c_void,
    record_count: u32,
    forced_iteration_cap: u32,
    stream: *mut c_void,
) -> CudaError {
    let configure = [
        cugeo_proj_qualification_configure_cylindrical,
        cugeo_proj_qualification_configure_equal_area,
        cugeo_proj_qualification_configure_sinu_robin,
        cugeo_proj_qualification_configure_world,
        cugeo_proj_qualification_configure_specialized,
        cugeo_proj_qualification_configure_repair,
    ];
    for function in configure {
        let status = function(records, record_count, forced_iteration_cap, stream);
        if status != 0 {
            return status;
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn cugeo_proj_qualification_solver_telemetry_abi_version() -> u32 {
    1
}
