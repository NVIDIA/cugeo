// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::{call, cuda_passthrough, selection_error_code, write_string, CError};
use crate::proj::{explain_exact_helmert_selection, validate_exact_helmert_selection};
use crate::Error;
use std::ffi::{c_char, c_void};

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cugeo_proj_helmert_plan_from_profile_v1_impl(
        options: *const c_void,
        out: *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_plan_from_crs_v1_impl(
        options: *const c_void,
        out: *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_enqueue_v1_impl(
        plan: *const c_void,
        io: *const c_void,
        context: usize,
        stream: usize,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_enqueue_fixed_q62_v1_impl(
        plan: *const c_void,
        io: *const c_void,
        context: usize,
        stream: usize,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_enqueue_with_event_v1_impl(
        plan: *const c_void,
        io: *const c_void,
        context: usize,
        stream: usize,
        completion_event: usize,
        fixed_q62: u32,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_completion_query_v1_impl(
        completion_event: usize,
        complete: *mut i32,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_completion_wait_v1_impl(
        completion_event: usize,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_prepare_cuda_v1_impl(
        plan: *const c_void,
        context: usize,
        prepared: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_prepared_release_v1_impl(prepared: *mut c_void);
    fn cugeo_proj_helmert_workspace_create_v1_impl(
        prepared: *const c_void,
        workspace: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_workspace_release_v1_impl(
        workspace: *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_enqueue_prepared_v1_impl(
        prepared: *const c_void,
        workspace: *mut c_void,
        io: *const c_void,
        stream: usize,
        fixed_q62: u32,
        execution: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_execution_query_v1_impl(
        execution: *mut c_void,
        complete: *mut i32,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_helmert_execution_wait_v1_impl(execution: *mut c_void, error: *mut CError)
        -> u32;
    fn cugeo_proj_helmert_execution_release_v1_impl(
        execution: *mut c_void,
        error: *mut CError,
    ) -> u32;
}

#[repr(C)]
pub struct HelmertCrsOptionsV1 {
    abi_size: u32,
    source_epsg: u32,
    target_epsg: u32,
    direction: u32,
    epoch_mode: u32,
    coordinate_epoch_year: f64,
    always_xy: u32,
    allow_ballpark: u32,
    allow_network: u32,
    reserved: u32,
}

impl HelmertCrsOptionsV1 {
    fn is_exact_request(&self) -> bool {
        self.abi_size as usize == std::mem::size_of::<Self>()
            && self.direction <= 1
            && self.always_xy == 1
            && self.allow_ballpark == 0
            && self.allow_network == 0
            && self.reserved == 0
            && matches!(
                (self.source_epsg, self.target_epsg),
                (4614, 4979) | (4283, 7843) | (7911, 7912) | (7912, 6319)
            )
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_helmert_plan_from_profile_v1(
    options: *const c_void,
    out: *mut c_void,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "cuda")]
    return cugeo_proj_helmert_plan_from_profile_v1_impl(options, out, error);
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (options, out);
        super::common::cuda_only(error)
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_helmert_plan_from_crs_v1(
    options: *const c_void,
    out: *mut c_void,
    error: *mut CError,
) -> u32 {
    if let Some(options) = (options as *const HelmertCrsOptionsV1).as_ref() {
        if options.is_exact_request() {
            if let Err(selection_error) =
                validate_exact_helmert_selection(options.source_epsg, options.target_epsg)
            {
                return selection_error_code(error, &selection_error);
            }
        }
    }
    #[cfg(feature = "cuda")]
    return cugeo_proj_helmert_plan_from_crs_v1_impl(options, out, error);
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (options, out);
        super::common::cuda_only(error)
    }
}

cuda_passthrough!(cugeo_proj_helmert_enqueue_v1, cugeo_proj_helmert_enqueue_v1_impl, error,
    (plan: *const c_void, io: *const c_void, context: usize, stream: usize, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_enqueue_fixed_q62_v1, cugeo_proj_helmert_enqueue_fixed_q62_v1_impl, error,
    (plan: *const c_void, io: *const c_void, context: usize, stream: usize, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_enqueue_with_event_v1, cugeo_proj_helmert_enqueue_with_event_v1_impl, error,
    (plan: *const c_void, io: *const c_void, context: usize, stream: usize, completion_event: usize, fixed_q62: u32, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_completion_query_v1, cugeo_proj_helmert_completion_query_v1_impl, error,
    (completion_event: usize, complete: *mut i32, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_completion_wait_v1, cugeo_proj_helmert_completion_wait_v1_impl, error,
    (completion_event: usize, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_prepare_cuda_v1, cugeo_proj_helmert_prepare_cuda_v1_impl, error,
    (plan: *const c_void, context: usize, prepared: *mut *mut c_void, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_workspace_create_v1, cugeo_proj_helmert_workspace_create_v1_impl, error,
    (prepared: *const c_void, workspace: *mut *mut c_void, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_enqueue_prepared_v1, cugeo_proj_helmert_enqueue_prepared_v1_impl, error,
    (prepared: *const c_void, workspace: *mut c_void, io: *const c_void, stream: usize, fixed_q62: u32, execution: *mut *mut c_void, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_execution_query_v1, cugeo_proj_helmert_execution_query_v1_impl, error,
    (execution: *mut c_void, complete: *mut i32, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_execution_wait_v1, cugeo_proj_helmert_execution_wait_v1_impl, error,
    (execution: *mut c_void, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_execution_release_v1, cugeo_proj_helmert_execution_release_v1_impl, error,
    (execution: *mut c_void, error: *mut CError));
cuda_passthrough!(cugeo_proj_helmert_workspace_release_v1, cugeo_proj_helmert_workspace_release_v1_impl, error,
    (workspace: *mut c_void, error: *mut CError));

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_helmert_prepared_release_v1(prepared: *mut c_void) {
    #[cfg(feature = "cuda")]
    cugeo_proj_helmert_prepared_release_v1_impl(prepared);
    #[cfg(not(feature = "cuda"))]
    let _ = prepared;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_helmert_selection_explain_v1(
    options: *const HelmertCrsOptionsV1,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("Helmert options are null".into()))?;
        super::common::abi(
            options.abi_size,
            std::mem::size_of::<HelmertCrsOptionsV1>(),
            "Helmert options",
        )?;
        if !options.is_exact_request() {
            return Err(Error::InvalidArgument(
                "Helmert selection explain requires exact CRS options".into(),
            ));
        }
        let value = explain_exact_helmert_selection(options.source_epsg, options.target_epsg)?;
        write_string(
            &serde_json::to_string_pretty(&value).expect("serialize selection explain"),
            buffer,
            capacity,
            required,
        )
    })
}
