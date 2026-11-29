// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CUDA destination-grid generation used by the cugeo-proj adapter.

use super::check;

use crate::Result;

use std::ffi::c_int;

#[repr(C)]

pub(super) struct GridParams {
    pub(super) x: *mut f64,
    pub(super) y: *mut f64,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) destination_x: usize,
    pub(super) destination_y: usize,
    pub(super) transform: [f64; 6],
}

extern "C" {
    pub(super) fn cugeo_raster_cuda_generate_grid_coordinates(
        params: *const GridParams,
        stream: usize,
    ) -> c_int;
}

pub(crate) fn generate_grid_coordinates(
    x: *mut f64,
    y: *mut f64,
    width: usize,
    height: usize,
    destination_origin: (usize, usize),
    transform: [f64; 6],
    stream: usize,
) -> Result<()> {
    let params = GridParams {
        x,
        y,
        width,
        height,
        destination_x: destination_origin.0,
        destination_y: destination_origin.1,
        transform,
    };
    check(
        unsafe { cugeo_raster_cuda_generate_grid_coordinates(&params, stream) },
        "generate destination grid coordinates",
    )
}
