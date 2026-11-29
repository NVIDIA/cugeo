// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    check_nvtiff_status, cugeo_raster_nvtiff_decode_close_impl,
    cugeo_raster_nvtiff_decode_wait_impl, cugeo_raster_nvtiff_prepared_decode_impl,
    scalar_record_bytes, NvTiffPrepared, NVTIFF_SCALAR_RECORD_BUDGET_EXCEEDED,
};
use crate::codec_test_support::{DeviceAllocation, TestStream};
use crate::io::Dataset;
use crate::{DataType, Error};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::Arc;

extern "C" {
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaMemsetAsync(
        pointer: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

fn observer(name: &CStr) -> *mut c_void {
    let symbol = unsafe { dlsym(std::ptr::null_mut(), name.as_ptr()) };
    assert!(!symbol.is_null(), "mask observer must expose {name:?}");
    symbol
}

#[test]
#[ignore = "requires an isolated process with an uninitialized CUDA driver"]
fn disposable_scalar_record_query_never_initializes_cuda() {
    let uninitialized = || {
        let mut context = std::ptr::null_mut();
        assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 3);
        assert!(context.is_null());
    };
    uninitialized();
    let begin: extern "C" fn() =
        unsafe { std::mem::transmute(observer(c"cugeo_test_mask_wait_begin")) };
    let allocations: extern "C" fn() -> u64 =
        unsafe { std::mem::transmute(observer(c"cugeo_test_mask_cpp_allocation_count")) };
    begin();
    let cost = scalar_record_bytes().unwrap();
    assert_eq!(allocations(), 0);
    assert!(cost > 0);
    uninitialized();
}

#[test]
#[ignore = "requires CUDA/nvTIFF and mask observer; native descriptor budget before submission"]
fn scalar_record_underquote_preserves_output_and_exact_quote_matches_gdal() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiff_cuda_masks");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("oracles.json")).unwrap()).unwrap();
    assert_eq!(oracle["producer"], "GDAL 3.8.4");
    let row = &oracle["cases"]["all_valid"];
    let shape: Vec<_> = row["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let (bands, height, width) = (shape[0], shape[1], shape[2]);
    let planes: Vec<Vec<u8>> = row["pixels_hex"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| {
            v.as_str()
                .unwrap()
                .as_bytes()
                .chunks_exact(2)
                .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
                .collect()
        })
        .collect();
    let pitch = width * bands * 2 + 4;
    let output = DeviceAllocation::new(pitch * height);
    assert_eq!(
        unsafe { cudaMemsetAsync(output.pointer, 93, output.bytes, stream.0) },
        0
    );
    assert_eq!(unsafe { crate::cuda::synchronize(stream.0) }, 0);
    let dataset = Arc::new(Dataset::open(root.join("all_valid.tif")).unwrap());
    let mut prepared =
        unsafe { NvTiffPrepared::from_dataset(dataset, 0, None, stream.raw(), None) }.unwrap();
    let quote = prepared.scalar_record_bytes;
    assert_eq!(
        prepared.record_cost().unwrap().execution_bytes,
        std::mem::size_of::<super::NvTiffDecode>() + quote
    );
    let lease = unsafe {
        prepared
            .pool
            .as_ref()
            .unwrap()
            .acquire(&prepared, None, output.bytes, stream.raw(), &mut 0)
    }
    .unwrap();
    let slot = lease.slot.as_ref().unwrap();
    let begin: extern "C" fn() =
        unsafe { std::mem::transmute(observer(c"cugeo_test_mask_wait_begin")) };
    let events: extern "C" fn() -> u64 =
        unsafe { std::mem::transmute(observer(c"cugeo_test_mask_event_record_count")) };
    let waits: extern "C" fn() -> u64 =
        unsafe { std::mem::transmute(observer(c"cugeo_test_mask_all_wait_count")) };
    let allocations: extern "C" fn() -> u64 =
        unsafe { std::mem::transmute(observer(c"cugeo_test_mask_cpp_allocation_count")) };
    let mut handle = std::ptr::null_mut();
    let mut error = [0 as c_char; 512];
    let submit = |budget, handle: &mut *mut c_void, error: &mut [c_char; 512]| unsafe {
        cugeo_raster_nvtiff_prepared_decode_impl(
            slot.handle,
            0,
            0,
            0,
            0,
            output.pointer,
            output.bytes,
            width,
            height,
            bands,
            pitch,
            bands * 2,
            2,
            DataType::U16 as u32,
            budget,
            handle,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    begin();
    let code = submit(quote - 1, &mut handle, &mut error);
    let refused_without_owner = handle.is_null();
    if !handle.is_null() {
        assert_eq!(unsafe { cugeo_raster_nvtiff_decode_wait_impl(handle) }, 0);
        assert_eq!(unsafe { cugeo_raster_nvtiff_decode_close_impl(handle) }, 0);
        handle = std::ptr::null_mut();
    }
    assert_eq!(code, NVTIFF_SCALAR_RECORD_BUDGET_EXCEEDED);
    assert!(refused_without_owner);
    assert!(matches!(
        check_nvtiff_status(code, &error, "native descriptor budget"),
        Err(Error::ResourceLimit(_))
    ));
    // The native scalar budget contract refuses before event submission or waits.
    assert_eq!(allocations(), 0);
    assert_eq!(events(), 0);
    assert_eq!(waits(), 0);
    let mut actual = vec![0; output.bytes];
    output.copy_to(&mut actual);
    assert!(actual.iter().all(|v| *v == 93));
    assert_eq!(submit(quote, &mut handle, &mut error), 0);
    assert!(allocations() > 0);
    assert!(events() > 0);
    assert_eq!(unsafe { cugeo_raster_nvtiff_decode_wait_impl(handle) }, 0);
    output.copy_to(&mut actual);
    let mut expected = vec![93; output.bytes];
    for y in 0..height {
        for x in 0..width {
            for (band, plane) in planes.iter().enumerate() {
                let offset = y * pitch + (x * bands + band) * 2;
                let source = (y * width + x) * 2;
                expected[offset..offset + 2].copy_from_slice(&plane[source..source + 2]);
            }
        }
    }
    assert_eq!(actual, expected);
    assert_eq!(unsafe { cugeo_raster_nvtiff_decode_close_impl(handle) }, 0);
    drop(lease);
    prepared.close().unwrap();
}

#[test]
#[ignore = "requires CUDA/nvTIFF; variable-count batch descriptor and pointer lifetime regression"]
fn variable_batch_descriptors_preserve_gdal_samples_and_padding() {
    use crate::memory::{RasterViewMut, Residency};
    use crate::nvtiff::NvTiffBatchRequest;
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiff_cuda_masks");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("oracles.json")).unwrap()).unwrap();
    assert_eq!(oracle["producer"], "GDAL 3.8.4");
    let row = &oracle["cases"]["all_valid"];
    let width = row["shape"][2].as_u64().unwrap() as usize;
    let height = row["shape"][1].as_u64().unwrap() as usize;
    let bands = row["shape"][0].as_u64().unwrap() as usize;
    let planes: Vec<Vec<u8>> = row["pixels_hex"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| {
            v.as_str()
                .unwrap()
                .as_bytes()
                .chunks_exact(2)
                .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
                .collect()
        })
        .collect();
    let path = root.join("all_valid.tif");
    let mut prepared = unsafe {
        NvTiffPrepared::new_bounded(path.to_str().unwrap(), stream.raw(), 64 << 20, 4 << 20, 128)
    }
    .unwrap();
    for count in [1, 3, 7] {
        let windows: Vec<_> = (0..count)
            .map(|index| {
                let spec = match index % 3 {
                    0 => [0, 0, width, height],
                    1 => [1, 1, 2, 2],
                    _ => [width - 1, height - 2, 1, 2],
                };
                crate::io::Window::new(spec[0], spec[1], spec[2], spec[3]).unwrap()
            })
            .collect();
        let pitches: Vec<_> = windows
            .iter()
            .map(|window| window.width() * bands * 2 + 4)
            .collect();
        let buffers: Vec<_> = windows
            .iter()
            .zip(&pitches)
            .map(|(window, pitch)| {
                let buffer = DeviceAllocation::new(window.height() * pitch);
                assert_eq!(
                    unsafe { cudaMemsetAsync(buffer.pointer, 93, buffer.bytes, stream.0) },
                    0
                );
                buffer
            })
            .collect();
        let requests: Vec<_> = windows
            .iter()
            .zip(&pitches)
            .zip(&buffers)
            .enumerate()
            .map(|(index, ((window, pitch), buffer))| {
                let view = unsafe {
                    RasterViewMut::from_raw(
                        buffer.pointer.cast(),
                        buffer.bytes,
                        window.width(),
                        window.height(),
                        bands,
                        *pitch,
                        bands * 2,
                        2,
                        DataType::U16,
                        Residency::CudaDevice,
                    )
                }
                .unwrap();
                NvTiffBatchRequest::new(index as u64, 0, *window, view)
            })
            .collect();
        let mut execution = unsafe { prepared.enqueue_batch(requests) }.unwrap();
        execution.wait().unwrap();
        for ((window, pitch), buffer) in windows.iter().zip(&pitches).zip(&buffers) {
            let mut actual = vec![0; buffer.bytes];
            buffer.copy_to(&mut actual);
            let mut expected = vec![93; buffer.bytes];
            for y in 0..window.height() {
                for x in 0..window.width() {
                    for (band, plane) in planes.iter().enumerate() {
                        let source = ((window.y() + y) * width + window.x() + x) * 2;
                        let destination = y * pitch + (x * bands + band) * 2;
                        expected[destination..destination + 2]
                            .copy_from_slice(&plane[source..source + 2]);
                    }
                }
            }
            assert_eq!(actual, expected);
        }
        execution.close().unwrap();
    }
    prepared.close().unwrap();
}

#[test]
fn record_cost_total_overflow_is_a_resource_refusal() {
    let cost = crate::NvTiffRecordCost {
        prepared_identity: 0,
        sampling_plan_identity: 0,
        prepared_bytes: usize::MAX,
        sampling_plan_bytes: 1,
        execution_bytes: 0,
    };
    assert!(matches!(cost.total_bytes(), Err(Error::ResourceLimit(_))));
}
