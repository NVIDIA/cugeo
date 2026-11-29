// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{completion, search};
use crate::cuda::test_runtime::{
    check_runtime, cudaMemcpyAsync, DeviceBuffer, Stream, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::cugeo_proj::coordinates::CoordinateStage;
use crate::geolocation::{
    CoordinateView, Coordinates, GeolocationGrid, Registration, RegistrationConvention,
};
use completion::{AxisSample, State};
use std::{fs, path::Path};

fn read_f64(path: &Path, count: usize) -> Vec<f64> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
    let end = 10 + u16::from_le_bytes(bytes[8..10].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&bytes[10..end]).unwrap();
    assert!(header.contains("'<f8'") && header.contains("False"));
    assert_eq!(bytes.len() - end, count * 8);
    bytes[end..]
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn npy(path: &Path, dtype: &str, shape: &[usize], bytes: &[u8]) {
    let shape = format!(
        "({}{})",
        shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", "),
        if shape.len() == 1 { "," } else { "" }
    );
    let mut header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut output = b"\x93NUMPY\x01\x00".to_vec();
    output.extend_from_slice(&(header.len() as u16).to_le_bytes());
    output.extend_from_slice(header.as_bytes());
    output.extend_from_slice(bytes);
    fs::write(path, output).unwrap();
}
fn npy_f64(path: &Path, shape: &[usize], values: &[f64]) {
    let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    npy(path, "<f8", shape, &bytes);
}
fn upload<T>(device: &DeviceBuffer, values: &[T], stream: &Stream) {
    assert_eq!(device.bytes, std::mem::size_of_val(values));
    check_runtime(
        unsafe {
            cudaMemcpyAsync(
                device.pointer,
                values.as_ptr().cast(),
                device.bytes,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream.as_ptr(),
            )
        },
        "upload local ortho plane",
    );
}

mod full {
    include!("full_driver.rs");
}
