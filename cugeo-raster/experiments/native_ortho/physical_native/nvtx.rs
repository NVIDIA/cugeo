// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ffi::c_char;
extern "C" {
    fn cugeo_physical_range_push(name: *const c_char);
    fn cugeo_physical_range_pop();
}
pub struct Range;
impl Range {
    pub fn new(name: &'static std::ffi::CStr) -> Self {
        unsafe {
            cugeo_physical_range_push(name.as_ptr());
        }
        Self
    }
}
impl Drop for Range {
    fn drop(&mut self) {
        unsafe {
            cugeo_physical_range_pop();
        }
    }
}
