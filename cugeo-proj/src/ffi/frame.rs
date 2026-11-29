// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::{call, cuda_passthrough, selection_error_code, write_string, CError};
use crate::proj::{explain_exact_qatar_frame_selection, validate_exact_qatar_frame_selection};
use crate::Error;
use std::ffi::{c_char, c_void};

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cugeo_proj_frame_plan_create_impl(
        options: *const c_void,
        arithmetic_profile: u32,
        out: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_frame_plan_release_impl(plan: *mut c_void);
    fn cugeo_proj_frame_plan_explain_impl(
        plan: *const c_void,
        buffer: *mut c_char,
        capacity: usize,
        required: *mut usize,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_frame_prepare_cuda_impl(
        plan: *const c_void,
        context: usize,
        resource: *mut c_void,
        out: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_frame_prepared_release_impl(prepared: *mut c_void);
    fn cugeo_proj_frame_workspace_create_for_count_impl(
        prepared: *const c_void,
        maximum_rows: usize,
        out: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_frame_workspace_release_impl(workspace: *mut c_void);
    fn cugeo_proj_frame_enqueue_3d_impl(
        prepared: *const c_void,
        workspace: *mut c_void,
        io: *const c_void,
        stream: usize,
        execution: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_frame_execution_query_impl(
        execution: *mut c_void,
        complete: *mut i32,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_frame_execution_wait_impl(execution: *mut c_void, error: *mut CError) -> u32;
    fn cugeo_proj_frame_execution_release_impl(execution: *mut c_void);
}

#[repr(C)]
pub struct FramePlanOptions {
    abi_size: u32,
    profile: u32,
    direction: u32,
    dimensions: u32,
    always_xy: u32,
    allow_ballpark: u32,
    allow_network: u32,
    reserved: u32,
}

impl FramePlanOptions {
    fn is_exact_request(&self) -> bool {
        self.abi_size as usize == std::mem::size_of::<Self>()
            && self.profile == 1
            && self.direction <= 1
            && self.dimensions == 3
            && self.always_xy == 1
            && self.allow_ballpark == 0
            && self.allow_network == 0
            && self.reserved == 0
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_frame_plan_create(
    options: *const c_void,
    out: *mut *mut c_void,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "cuda")]
    {
        let validation = call(error, || {
            if out.is_null() {
                return Err(Error::InvalidArgument("out plan is null".into()));
            }
            *out = std::ptr::null_mut();
            let options = (options as *const FramePlanOptions)
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("frame options are null".into()))?;
            if !options.is_exact_request() {
                return Err(Error::Unsupported("frame plan requires exact Qatar Grid to UTM39N, dimensions=3, always_xy=1, ballpark=0, network=0".into()));
            }
            Ok(())
        });
        if validation != 0 {
            return validation;
        }
    }
    if let Some(options) = (options as *const FramePlanOptions).as_ref() {
        if options.is_exact_request() {
            if let Err(selection_error) =
                validate_exact_qatar_frame_selection(options.direction == 1)
            {
                return selection_error_code(error, &selection_error);
            }
        }
    }
    #[cfg(feature = "cuda")]
    {
        let arithmetic = match crate::cuda_arguments::UtmProfile::current() {
            Ok(arithmetic) => arithmetic,
            Err(selection_error) => {
                if !out.is_null() {
                    *out = std::ptr::null_mut();
                }
                return selection_error_code(error, &selection_error);
            }
        };
        cugeo_proj_frame_plan_create_impl(options, arithmetic as u32, out, error)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (options, out);
        super::common::cuda_only(error)
    }
}

cuda_passthrough!(cugeo_proj_frame_plan_explain, cugeo_proj_frame_plan_explain_impl, error,
    (plan: *const c_void, buffer: *mut c_char, capacity: usize, required: *mut usize, error: *mut CError));
cuda_passthrough!(cugeo_proj_frame_prepare_cuda, cugeo_proj_frame_prepare_cuda_impl, error,
    (plan: *const c_void, context: usize, resource: *mut c_void, out: *mut *mut c_void, error: *mut CError));
cuda_passthrough!(cugeo_proj_frame_workspace_create_for_count, cugeo_proj_frame_workspace_create_for_count_impl, error,
    (prepared: *const c_void, maximum_rows: usize, out: *mut *mut c_void, error: *mut CError));
cuda_passthrough!(cugeo_proj_frame_enqueue_3d, cugeo_proj_frame_enqueue_3d_impl, error,
    (prepared: *const c_void, workspace: *mut c_void, io: *const c_void, stream: usize, execution: *mut *mut c_void, error: *mut CError));
cuda_passthrough!(cugeo_proj_frame_execution_query, cugeo_proj_frame_execution_query_impl, error,
    (execution: *mut c_void, complete: *mut i32, error: *mut CError));
cuda_passthrough!(cugeo_proj_frame_execution_wait, cugeo_proj_frame_execution_wait_impl, error,
    (execution: *mut c_void, error: *mut CError));

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_frame_execution_release(execution: *mut c_void) {
    #[cfg(feature = "cuda")]
    cugeo_proj_frame_execution_release_impl(execution);
    #[cfg(not(feature = "cuda"))]
    let _ = execution;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_frame_plan_release(plan: *mut c_void) {
    #[cfg(feature = "cuda")]
    cugeo_proj_frame_plan_release_impl(plan);
    #[cfg(not(feature = "cuda"))]
    let _ = plan;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_frame_prepared_release(prepared: *mut c_void) {
    #[cfg(feature = "cuda")]
    cugeo_proj_frame_prepared_release_impl(prepared);
    #[cfg(not(feature = "cuda"))]
    let _ = prepared;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_frame_workspace_release(workspace: *mut c_void) {
    #[cfg(feature = "cuda")]
    cugeo_proj_frame_workspace_release_impl(workspace);
    #[cfg(not(feature = "cuda"))]
    let _ = workspace;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_frame_selection_explain(
    options: *const FramePlanOptions,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("frame options are null".into()))?;
        super::common::abi(
            options.abi_size,
            std::mem::size_of::<FramePlanOptions>(),
            "frame options",
        )?;
        if !options.is_exact_request() {
            return Err(Error::InvalidArgument(
                "frame selection explain requires exact plan options".into(),
            ));
        }
        let value = explain_exact_qatar_frame_selection(options.direction == 1)?;
        write_string(
            &serde_json::to_string_pretty(&value).expect("serialize selection explain"),
            buffer,
            capacity,
            required,
        )
    })
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn invalid_frame_options_precede_arithmetic_resolution() {
        let mut out = std::ptr::dangling_mut::<c_void>();
        let status = unsafe {
            cugeo_proj_frame_plan_create(std::ptr::null(), &mut out, std::ptr::null_mut())
        };
        assert_eq!(status, super::super::common::Code::Invalid as u32);
        assert!(out.is_null());
        let options = FramePlanOptions {
            abi_size: std::mem::size_of::<FramePlanOptions>() as u32,
            profile: 1,
            direction: 0,
            dimensions: 2,
            always_xy: 1,
            allow_ballpark: 0,
            allow_network: 0,
            reserved: 0,
        };
        let status = unsafe {
            cugeo_proj_frame_plan_create(
                (&options as *const FramePlanOptions).cast(),
                &mut out,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(status, super::super::common::Code::Unsupported as u32);
        assert!(out.is_null());
    }
}
