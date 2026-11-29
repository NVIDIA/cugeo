// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::runtime::invoke;
use crate::Result;
use std::ffi::{c_char, c_int};

unsafe extern "C" {
    fn cugeo_proj_cuda_validate_context(
        context: usize,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
}

pub(crate) fn validate_context(context: usize) -> Result<()> {
    invoke(|message, capacity| unsafe {
        cugeo_proj_cuda_validate_context(context, message, capacity)
    })
}
