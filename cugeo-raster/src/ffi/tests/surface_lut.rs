// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier public C ABI checks for invalid normalized LUT metadata.
use super::super::surface_lut::{
    cugeo_raster_atmospheric_lut_create, cugeo_raster_atmospheric_lut_prepare_device_cuda,
};
use super::*;

fn assert_empty_nodes_rejected(prepare_device: bool) {
    let provenance = CString::new("explicit normalized coefficients").unwrap();
    let name = CString::new("elevation_km").unwrap();
    let names = [name.as_ptr()];
    let lengths = [0];
    let nodes = [0.0_f64];
    let mut coefficients = [0.0_f64; 6];
    let values = CNativeRasterV1 {
        abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
        flags: 0,
        sample_type: C_SAMPLE_FLOAT64,
        residency: C_RESIDENCY_HOST,
        data: coefficients.as_mut_ptr().cast(),
        extent_bytes: std::mem::size_of_val(&coefficients),
        width: 3,
        height: 2,
        bands: 1,
        row_stride_bytes: 24,
        pixel_stride_bytes: 8,
        band_stride_bytes: 8,
        reserved: [0; 4],
    };
    for nodes in [ptr::null(), nodes.as_ptr()] {
        for report_error in [false, true] {
            let mut error = c_error();
            let error_pointer = if report_error {
                &mut error
            } else {
                ptr::null_mut()
            };
            let (code, cleared) = unsafe {
                if prepare_device {
                    let mut output = std::ptr::NonNull::dangling().as_ptr();
                    let code = cugeo_raster_atmospheric_lut_prepare_device_cuda(
                        3,
                        provenance.as_ptr(),
                        names.len(),
                        names.as_ptr(),
                        lengths.as_ptr(),
                        nodes,
                        0,
                        &values,
                        0,
                        1234,
                        &mut output,
                        error_pointer,
                    );
                    (code, output.is_null())
                } else {
                    let mut output = std::ptr::NonNull::dangling().as_ptr();
                    let code = cugeo_raster_atmospheric_lut_create(
                        3,
                        provenance.as_ptr(),
                        names.len(),
                        names.as_ptr(),
                        lengths.as_ptr(),
                        nodes,
                        0,
                        &values,
                        &mut output,
                        error_pointer,
                    );
                    (code, output.is_null())
                }
            };
            assert_eq!(code, Code::InvalidArgument as u32);
            assert!(cleared);
            if report_error {
                assert_eq!(error.code, Code::InvalidArgument as u32);
            }
        }
    }
}

#[test]
fn atmospheric_lut_create_rejects_empty_nodes_and_clears_output() {
    assert_empty_nodes_rejected(false);
}

#[test]
fn atmospheric_lut_prepare_device_rejects_empty_nodes_and_clears_output() {
    assert_empty_nodes_rejected(true);
}
