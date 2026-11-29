// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stable ABI identity and feature-capability diagnostics.

use super::{call, write_string, CError};
use crate::ABI_VERSION;
use std::ffi::c_char;

#[no_mangle]
pub extern "C" fn cugeo_raster_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn cugeo_raster_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_capabilities(
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        write_string(
            concat!(
                "{\"schema_version\":1,\"host_core\":\"rust\",\"pixel_contract\":1,",
                "\"extensions\":{\"sentinel2\":",
                cfg!(feature = "extension-sentinel2"),
                "},\"sentinel2_physical\":{\"explicit_optional_preparation\":true,\"core_cuda\":",
                cfg!(feature="cuda"),
                ",\"qualified\":false},\"native_tiff\":true,\"native_tiff_uncompressed_read\":true,",
                "\"cuda\":",
                cfg!(feature = "cuda"),
                ",\"cuda_layout_copy\":",
                cfg!(feature = "cuda"),
                ",\"cuda_bip_allocation\":",
                cfg!(feature = "cuda"),
                ",\"sample_minimum_cuda\":",
                cfg!(feature = "cuda"),
                ",\"npp\":",
                cfg!(feature = "npp"),
                ",\"nvimagecodec\":",
                cfg!(feature = "nvimagecodec"),
                ",\"nvjpeg2k\":",
                cfg!(feature = "nvjpeg2k"),
                ",\"nvcomp\":",
                cfg!(feature = "nvcomp"),
                ",\"nvtiff\":",
                cfg!(feature = "nvtiff"),
                ",\"gds\":",
                cfg!(feature = "gds"),
                ",\"rmm\":",
                cfg!(feature = "rmm"),
                ",\"device_read\":",
                cfg!(feature = "nvtiff"),
                ",\"cugeo_proj\":",
                true,
                ",\"cuda_reproject\":",
                cfg!(feature = "cuda"),
                ",\"native_geolocation_cuda\":",
                cfg!(feature = "cuda"),
                ",\"rpc00b\":true",
                ",\"orthorect_host\":",
                cfg!(feature = "orthorect"),
                ",\"orthorect_cuda\":",
                cfg!(all(feature = "orthorect", feature = "cuda")),
                ",\"orthorect_file_host\":",
                cfg!(feature = "orthorect"),
                ",\"temporal_composite_host\":true,",
                "\"temporal_composite_cuda\":",
                cfg!(feature = "cuda"),
                ",\"dtypes\":[\"uint8\",\"uint16\",\"float32\"],",
                "\"interpolation\":[\"nearest\",\"bilinear\"]}"
            ),
            buffer,
            capacity,
            required,
        )
    })
}
