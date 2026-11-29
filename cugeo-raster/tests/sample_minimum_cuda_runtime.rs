// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cuda")]

mod bilinear_edges;
mod common;

use common::cuda_runtime::{
    check_driver, check_runtime, cuCtxGetCurrent, cudaFree, cudaMalloc, cudaMemcpy,
    cudaMemcpyAsync, cudaMemset, cudaSetDevice, cudaStreamCreateWithFlags, cudaStreamDestroy,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_STREAM_NON_BLOCKING,
};
use cugeo_raster::memory::Residency;
use cugeo_raster::{DataType, Interpolation, RasterView, RasterViewMut, SampleMinimumSpec};
use std::ptr;

#[test]
#[ignore = "requires an approved CUDA GPU runtime"]
fn bilinear_sample_minimum_edges_match_gdal() {
    bilinear_edges::check_host((3, 2));
    unsafe {
        check_runtime(cudaSetDevice(0), "cudaSetDevice");
        let mut context = ptr::null_mut();
        check_driver(cuCtxGetCurrent(&mut context), "cuCtxGetCurrent");
        let mut stream = ptr::null_mut();
        check_runtime(
            cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING),
            "cudaStreamCreateWithFlags",
        );
        for case in bilinear_edges::CASES {
            let [sh, sw] = case.source_shape;
            let [dh, dw] = case.destination_shape;
            let source: Vec<u16> = case
                .source
                .iter()
                .flat_map(|value| [*value as u16; 3])
                .collect();
            let mut source_pointer = ptr::null_mut();
            let mut destination_pointer = ptr::null_mut();
            let mut status_pointer = ptr::null_mut();
            check_runtime(
                cudaMalloc(&mut source_pointer, source.len() * 2 * 4),
                "cudaMalloc",
            );
            check_runtime(
                cudaMalloc(&mut destination_pointer, dw * dh * 6),
                "cudaMalloc",
            );
            check_runtime(cudaMalloc(&mut status_pointer, dw * dh), "cudaMalloc");
            let sources = std::array::from_fn(|scene| {
                let pointer = source_pointer.cast::<u8>().add(scene * source.len() * 2);
                check_runtime(
                    cudaMemcpyAsync(
                        pointer.cast(),
                        source.as_ptr().cast(),
                        source.len() * 2,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "cudaMemcpyAsync",
                );
                RasterView::from_raw(
                    pointer.cast(),
                    source.len() * 2,
                    sw,
                    sh,
                    3,
                    sw * 6,
                    6,
                    2,
                    DataType::U16,
                    Residency::CudaDevice,
                )
                .unwrap()
            });
            let destination = RasterViewMut::from_raw(
                destination_pointer.cast(),
                dw * dh * 6,
                dw,
                dh,
                3,
                dw * 6,
                6,
                2,
                DataType::U16,
                Residency::CudaDevice,
            )
            .unwrap();
            let prepared =
                SampleMinimumSpec::new(dw, dh, [case.transform; 4], Interpolation::Bilinear)
                    .unwrap()
                    .prepare_cuda(context as usize)
                    .unwrap();
            let mut execution = prepared
                .enqueue(
                    sources,
                    destination,
                    status_pointer.cast(),
                    dw * dh,
                    stream as usize,
                )
                .unwrap();
            execution.wait().unwrap();
            execution.close().unwrap();
            let mut output = vec![0u16; dw * dh * 3];
            let mut status = vec![0xffu8; dw * dh];
            check_runtime(
                cudaMemcpy(
                    output.as_mut_ptr().cast(),
                    destination_pointer,
                    output.len() * 2,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                ),
                "cudaMemcpy",
            );
            check_runtime(
                cudaMemcpy(
                    status.as_mut_ptr().cast(),
                    status_pointer,
                    status.len(),
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                ),
                "cudaMemcpy",
            );
            assert_eq!(status, case.status, "{}", case.name);
            for (index, value) in case.values.iter().copied().enumerate() {
                let expected = if case.status[index] == 0 {
                    value.round_ties_even() as u16
                } else {
                    0
                };
                assert_eq!(
                    &output[index * 3..index * 3 + 3],
                    &[expected; 3],
                    "{} pixel {index}",
                    case.name
                );
            }
            check_runtime(cudaFree(status_pointer), "cudaFree");
            check_runtime(cudaFree(destination_pointer), "cudaFree");
            check_runtime(cudaFree(source_pointer), "cudaFree");
        }
        check_runtime(cudaStreamDestroy(stream), "cudaStreamDestroy");
    }
}

#[test]
#[ignore = "requires an approved CUDA GPU runtime"]
fn four_scene_u16_c3_sample_minimum_is_exact_and_preserves_pitch() {
    unsafe {
        check_runtime(cudaSetDevice(0), "cudaSetDevice");
        let mut context = ptr::null_mut();
        check_driver(cuCtxGetCurrent(&mut context), "cuCtxGetCurrent");
        assert!(!context.is_null());
        let mut stream = ptr::null_mut();
        check_runtime(
            cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING),
            "cudaStreamCreateWithFlags",
        );

        const WIDTH: usize = 2;
        const HEIGHT: usize = 2;
        const ROW_BYTES: usize = 16;
        const RASTER_BYTES: usize = ROW_BYTES * HEIGHT;
        let logical_scenes: [[u16; 12]; 4] = [
            [90, 50, 70, 40, 80, 60, 30, 20, 10, 100, 110, 120],
            [80, 60, 65, 50, 70, 55, 20, 30, 15, 90, 130, 100],
            [70, 40, 90, 30, 90, 50, 40, 10, 20, 80, 100, 110],
            [60, 70, 60, 20, 60, 80, 10, 40, 5, 70, 90, 130],
        ];
        let mut source_pointers = [ptr::null_mut(); 4];
        let mut source_views = Vec::new();
        for (scene_index, logical) in logical_scenes.iter().enumerate() {
            check_runtime(
                cudaMalloc(&mut source_pointers[scene_index], RASTER_BYTES),
                "cudaMalloc",
            );
            let mut pitched = [0xa5u8; RASTER_BYTES];
            for row in 0..HEIGHT {
                let source = logical.as_ptr().add(row * WIDTH * 3).cast::<u8>();
                ptr::copy_nonoverlapping(source, pitched.as_mut_ptr().add(row * ROW_BYTES), 12);
            }
            check_runtime(
                cudaMemcpy(
                    source_pointers[scene_index],
                    pitched.as_ptr().cast(),
                    RASTER_BYTES,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                ),
                "cudaMemcpy",
            );
            source_views.push(
                RasterView::from_raw(
                    source_pointers[scene_index].cast(),
                    RASTER_BYTES,
                    WIDTH,
                    HEIGHT,
                    3,
                    ROW_BYTES,
                    6,
                    2,
                    DataType::U16,
                    Residency::CudaDevice,
                )
                .unwrap(),
            );
        }
        let sources: [RasterView<'_>; 4] = source_views.try_into().unwrap();

        let mut destination_pointer = ptr::null_mut();
        let mut status_pointer = ptr::null_mut();
        check_runtime(
            cudaMalloc(&mut destination_pointer, RASTER_BYTES),
            "cudaMalloc",
        );
        check_runtime(
            cudaMalloc(&mut status_pointer, WIDTH * HEIGHT),
            "cudaMalloc",
        );
        check_runtime(
            cudaMemset(destination_pointer, 0xa5, RASTER_BYTES),
            "cudaMemset",
        );
        check_runtime(
            cudaMemset(status_pointer, 0xff, WIDTH * HEIGHT),
            "cudaMemset",
        );
        let destination = RasterViewMut::from_raw(
            destination_pointer.cast(),
            RASTER_BYTES,
            WIDTH,
            HEIGHT,
            3,
            ROW_BYTES,
            6,
            2,
            DataType::U16,
            Residency::CudaDevice,
        )
        .unwrap();
        let identity = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let prepared = SampleMinimumSpec::new(WIDTH, HEIGHT, [identity; 4], Interpolation::Nearest)
            .unwrap()
            .prepare_cuda(context as usize)
            .unwrap();
        let mut execution = prepared
            .enqueue(
                sources,
                destination,
                status_pointer.cast(),
                WIDTH * HEIGHT,
                stream as usize,
            )
            .unwrap();
        execution.wait().unwrap();
        let receipt = execution.receipt();
        assert_eq!(receipt.scene_count(), 4);
        assert_eq!(receipt.kernel_launches(), 4);
        assert_eq!(receipt.intermediate_bytes(), 0);
        assert_eq!(receipt.scratch_bytes(), 0);
        assert_eq!(receipt.foreign_device_bytes(), 0);
        assert_eq!(receipt.foreign_pinned_bytes(), 0);
        assert_eq!(receipt.operation_allocation_count(), 0);
        assert!(!receipt.fallback());
        assert!(receipt.device_complete());
        execution.close().unwrap();
        drop(execution);

        let mut output = [0u8; RASTER_BYTES];
        let mut status = [0xffu8; WIDTH * HEIGHT];
        check_runtime(
            cudaMemcpy(
                output.as_mut_ptr().cast(),
                destination_pointer,
                RASTER_BYTES,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            ),
            "cudaMemcpy",
        );
        check_runtime(
            cudaMemcpy(
                status.as_mut_ptr().cast(),
                status_pointer,
                status.len(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
            ),
            "cudaMemcpy",
        );
        let expected = [60u16, 40, 60, 20, 60, 50, 10, 10, 5, 70, 90, 100];
        for row in 0..HEIGHT {
            let values = std::slice::from_raw_parts(
                output.as_ptr().add(row * ROW_BYTES).cast::<u16>(),
                WIDTH * 3,
            );
            assert_eq!(values, &expected[row * WIDTH * 3..(row + 1) * WIDTH * 3]);
            assert_eq!(
                &output[row * ROW_BYTES + 12..(row + 1) * ROW_BYTES],
                &[0xa5; 4]
            );
        }
        assert_eq!(status, [0; WIDTH * HEIGHT]);

        check_runtime(cudaFree(status_pointer), "cudaFree");
        check_runtime(cudaFree(destination_pointer), "cudaFree");
        for source in source_pointers {
            check_runtime(cudaFree(source), "cudaFree");
        }
        check_runtime(cudaStreamDestroy(stream), "cudaStreamDestroy");
    }
}
