// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(not(feature = "cuda"))]
use super::common::write_error;
#[cfg(feature = "cuda")]
use super::common::{error_descriptor_is_valid, Code};
use super::{CError, Prepared, Workspace};
#[cfg(not(feature = "cuda"))]
use crate::Error;
use std::ffi::c_void;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cugeo_proj_arrow_binding_create_impl(
        input_schema: *mut c_void,
        input: *mut c_void,
        output_schema: *mut c_void,
        output: *mut c_void,
        status_schema: *mut c_void,
        status: *mut c_void,
        out: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_arrow_enqueue_impl(
        binding: *mut c_void,
        prepared: *const c_void,
        workspace: *mut c_void,
        stream: usize,
        out: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_arrow_binding_release_impl(binding: *mut c_void);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_arrow_binding_create(
    input_schema: *mut c_void,
    input: *mut c_void,
    output_schema: *mut c_void,
    output: *mut c_void,
    status_schema: *mut c_void,
    status: *mut c_void,
    out: *mut *mut c_void,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "cuda")]
    {
        if !error_descriptor_is_valid(error) {
            return Code::Invalid as u32;
        }
        cugeo_proj_arrow_binding_create_impl(
            input_schema,
            input,
            output_schema,
            output,
            status_schema,
            status,
            out,
            error,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            input_schema,
            input,
            output_schema,
            output,
            status_schema,
            status,
            out,
        );
        write_error(
            error,
            &Error::CudaUnavailable("library was built without the cuda feature".into()),
        )
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_arrow_enqueue(
    binding: *mut c_void,
    prepared: *const Prepared,
    workspace: *mut Workspace,
    stream: usize,
    out: *mut *mut Workspace,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "cuda")]
    {
        if !error_descriptor_is_valid(error) {
            return Code::Invalid as u32;
        }
        cugeo_proj_arrow_enqueue_impl(
            binding,
            prepared.cast(),
            workspace.cast(),
            stream,
            out.cast(),
            error,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (binding, prepared, workspace, stream, out);
        write_error(
            error,
            &Error::CudaUnavailable("library was built without the cuda feature".into()),
        )
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_arrow_binding_release(binding: *mut c_void) {
    #[cfg(feature = "cuda")]
    cugeo_proj_arrow_binding_release_impl(binding);
    #[cfg(not(feature = "cuda"))]
    let _ = binding;
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Debug, Eq, PartialEq)]
    struct ShortError {
        abi_size: u32,
        code: u32,
        guard: [u8; 16],
    }

    fn short_error() -> ShortError {
        ShortError {
            abi_size: std::mem::size_of::<ShortError>() as u32,
            code: 0xdead_beef,
            guard: [0xa5; 16],
        }
    }

    #[test]
    fn binding_create_rejects_short_error_before_output_mutation() {
        let mut output_sentinel = 0_u8;
        let mut out = (&mut output_sentinel as *mut u8).cast::<c_void>();
        let out_before = out;
        let mut error = short_error();
        let error_before = error.clone();

        let result = unsafe {
            cugeo_proj_arrow_binding_create(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut out,
                (&mut error as *mut ShortError).cast(),
            )
        };

        assert_eq!(result, Code::Invalid as u32);
        assert_eq!(out, out_before);
        assert_eq!(error, error_before);
    }

    #[test]
    fn enqueue_rejects_short_error_before_output_mutation() {
        let mut output_sentinel = 0_u8;
        let mut out = (&mut output_sentinel as *mut u8).cast::<Workspace>();
        let out_before = out;
        let mut error = short_error();
        let error_before = error.clone();

        let result = unsafe {
            cugeo_proj_arrow_enqueue(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                &mut out,
                (&mut error as *mut ShortError).cast(),
            )
        };

        assert_eq!(result, Code::Invalid as u32);
        assert_eq!(out, out_before);
        assert_eq!(error, error_before);
    }
}
