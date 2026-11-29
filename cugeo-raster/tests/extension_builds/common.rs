// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ffi::{c_char, c_void, CString};

#[link(name = "cugeo_raster")]
extern "C" {
    fn cugeo_raster_abi_version() -> u32;
    fn cugeo_raster_sentinel2_product_open_v1(
        path: *const c_char,
        output: *mut *mut c_void,
        error: *mut c_void,
    ) -> u32;
    fn cugeo_raster_surface_correction_workspace_bytes(
        width: usize,
        height: usize,
        bytes: *mut usize,
        error: *mut c_void,
    ) -> u32;
    fn cugeo_raster_sentinel2_product_close_v1(
        product: *mut *mut c_void,
        error: *mut c_void,
    ) -> u32;
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let selected = args[1] == "true";
    let path = CString::new(args[2].as_bytes()).unwrap();
    let mut product = std::ptr::null_mut();
    unsafe {
        assert_eq!(cugeo_raster_abi_version(), 8);
        assert_eq!(
            cugeo_raster_sentinel2_product_open_v1(
                path.as_ptr(),
                &mut product,
                std::ptr::null_mut()
            ),
            0
        );
        assert!(!product.is_null());
        assert_eq!(
            cugeo_raster_sentinel2_product_close_v1(&mut product, std::ptr::null_mut()),
            0
        );
        assert!(product.is_null());
        let mut bytes = usize::MAX;
        assert_eq!(
            cugeo_raster_surface_correction_workspace_bytes(2, 3, &mut bytes, std::ptr::null_mut()),
            if selected { 0 } else { 2 }
        );
        assert_eq!(bytes, if selected { 192 } else { 0 });
    }
    println!("installed common C ABI Rust consumer passed");
}
