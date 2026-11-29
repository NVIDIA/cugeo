// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(dead_code)]
mod abi {
    include!(env!("CUGEO_RASTER_EXAMPLE_ABI"));
}
use abi::{Error, Raster};
use std::ffi::{c_char, c_void, CString};
use std::mem::size_of;
use std::ptr;

#[link(name = "cugeo_raster_example")]
extern "C" {
    fn cugeo_raster_example_copy_shift_host(
        source: *const Raster,
        scratch: *const Raster,
        destination: *const Raster,
        status: *mut u8,
        capacity: usize,
        error: *mut Error,
    ) -> u32;
}
#[link(name = "cugeo_raster")]
extern "C" {
    fn cugeo_raster_abi_version() -> u32;
    fn cugeo_raster_sentinel2_product_open_v1(
        path: *const c_char,
        output: *mut *mut c_void,
        error: *mut Error,
    ) -> u32;
    fn cugeo_raster_surface_correction_workspace_bytes(
        width: usize,
        height: usize,
        bytes: *mut usize,
        error: *mut Error,
    ) -> u32;
    fn cugeo_raster_sentinel2_product_close_v1(output: *mut *mut c_void, error: *mut Error) -> u32;
}

fn raster(data: *mut u16, extent: usize, bip: bool) -> Raster {
    Raster {
        abi_size: size_of::<Raster>() as u32,
        dtype: 2,
        data: data.cast(),
        extent_bytes: extent,
        width: 3,
        height: 2,
        bands: 2,
        row_stride_bytes: if bip { 12 } else { 8 },
        pixel_stride_bytes: if bip { 4 } else { 2 },
        band_stride_bytes: if bip { 2 } else { 20 },
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 4);
    let selected = match args[2].as_str() {
        "standard" => true,
        "core-only" => false,
        _ => panic!("selection"),
    };
    let literal: [u16; 12] = [1, 101, 2, 102, 3, 103, 4, 104, 5, 105, 6, 106];
    let mut source = [0xdead_u16; 14];
    source[1..13].copy_from_slice(&literal);
    let saved_source = source;
    let mut scratch = [0xdead_u16; 22];
    let mut destination = scratch;
    let mut status = [0xa5_u8; 8];
    let src = raster(
        unsafe { source.as_mut_ptr().add(1) },
        literal.len() * 2,
        true,
    );
    let tmp = raster(
        unsafe { scratch.as_mut_ptr().add(1) },
        scratch.len() * 2 - 2,
        false,
    );
    let dst = raster(
        unsafe { destination.as_mut_ptr().add(1) },
        destination.len() * 2 - 2,
        false,
    );
    let mut error = Error {
        abi_size: size_of::<Error>() as u32,
        code: 0,
        message: [0; 512],
    };
    unsafe {
        assert_eq!(cugeo_raster_abi_version(), 8);
        assert_eq!(
            cugeo_raster_example_copy_shift_host(
                &src,
                &tmp,
                &dst,
                status.as_mut_ptr().add(1),
                6,
                &mut error
            ),
            0
        );
    }
    let mut expected_scratch = [0xdead_u16; 22];
    let mut expected_destination = expected_scratch;
    let mut expected_status = [0xa5_u8; 8];
    for row in 0..2 {
        for column in 0..3 {
            expected_status[1 + row * 3 + column] = if column + 1 < 3 { 0 } else { 1 };
            for band in 0..2 {
                let physical = 1 + band * 10 + row * 4 + column;
                expected_scratch[physical] = literal[(row * 3 + column) * 2 + band];
                expected_destination[physical] = if column + 1 < 3 {
                    literal[(row * 3 + column + 1) * 2 + band]
                } else {
                    0
                };
            }
        }
    }
    assert_eq!(source, saved_source);
    assert_eq!(scratch, expected_scratch);
    assert_eq!(destination, expected_destination);
    assert_eq!(status, expected_status);
    let path = CString::new(args[3].as_bytes()).unwrap();
    let mut product = ptr::null_mut();
    unsafe {
        assert_eq!(
            cugeo_raster_sentinel2_product_open_v1(path.as_ptr(), &mut product, &mut error),
            0
        );
        assert!(!product.is_null());
        assert_eq!(
            cugeo_raster_sentinel2_product_close_v1(&mut product, &mut error),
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
    let compared = source.len() + scratch.len() + destination.len() + status.len();
    std::fs::write(
        &args[1],
        format!("{{\"language\":\"rust\",\"comparisons\":{compared}}}\n"),
    )
    .unwrap();
}
