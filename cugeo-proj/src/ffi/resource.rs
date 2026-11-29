// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! C ABI for caller-supplied device memory resources.

use super::common::{call, prepared, CError, CPreparationInfo};
#[cfg(feature = "cuda")]
use crate::cuda as gpu;
#[cfg(not(feature = "cuda"))]
use crate::Error;
use std::ffi::c_void;

/// Validate and copy `options`; `*out` receives one reference. On failure
/// `*out` is NULL and no callback runs.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_device_resource_create(
    options: *const c_void,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut c_void,
    error: *mut CError,
) -> u32 {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    call(error, || {
        prepared::<()>(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let _ = budget;
                (|| {
                    if out.is_null() {
                        return Err(crate::Error::InvalidArgument(
                            "device resource output is null".into(),
                        ));
                    }
                    *out = std::ptr::null_mut();
                    #[cfg(feature = "cuda")]
                    {
                        *out = gpu::create_resource(options, budget)?;
                        Ok(())
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = options;
                        Err(Error::CudaUnavailable(
                            "library was built without the cuda feature".into(),
                        ))
                    }
                })()
                .map(|value| (value, 0))
            },
        )
        .map(|_| ())
    })
}

/// Drop the caller's reference. NULL is ignored.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_device_resource_release(resource: *mut c_void) {
    #[cfg(feature = "cuda")]
    gpu::release_resource(resource);
    #[cfg(not(feature = "cuda"))]
    let _ = resource;
}
