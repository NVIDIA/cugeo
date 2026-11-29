// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::cuda::test_runtime::{self as runtime, DeviceBuffer, PrimaryContext, Stream};

const HOST_BYTES: usize = mask_cuda_primitive_host_bytes();

fn options(device: usize, budget: usize) -> CMaskCudaOptions {
    CMaskCudaOptions {
        abi_size: std::mem::size_of::<CMaskCudaOptions>() as u32,
        flags: 0,
        context: 1,
        stream: 0,
        memory_budget_bytes: budget,
        retained_device_bytes: device,
    }
}

#[test]
fn primitive_host_charge_matches_box_layout_before_cuda() {
    let output = unsafe {
        crate::tiff::NativeDeviceRaster::from_raw(
            std::ptr::NonNull::<u8>::dangling().as_ptr(),
            2,
            2,
            1,
            1,
            2,
            1,
            1,
            crate::tiff::NativeSampleType::U8,
        )
        .unwrap()
    };
    for operation in [0, 1] {
        let exact = options(2, 2 + HOST_BYTES);
        let owner =
            allocate_execution(&exact, 2, receipt(&exact, &output, operation).unwrap()).unwrap();
        assert_eq!(
            owner.receipt.retained_host_bytes as usize,
            std::mem::size_of_val(&*owner)
        );
        assert_eq!(owner.receipt.retained_host_bytes as usize, HOST_BYTES);
        let short = options(2, 1 + HOST_BYTES);
        assert!(matches!(
            allocate_execution(&short, 2, receipt(&short, &output, operation).unwrap()),
            Err(Error::ResourceLimit(_))
        ));
    }
}

fn raster(
    buffer: &DeviceBuffer,
    bands: usize,
    offset: usize,
    extent: usize,
    pixel: usize,
) -> CNativeRasterV1 {
    CNativeRasterV1 {
        abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
        flags: 0,
        sample_type: 1,
        residency: 3,
        data: unsafe { buffer.pointer.byte_add(offset) },
        extent_bytes: extent,
        width: 2,
        height: 1,
        bands,
        row_stride_bytes: 4,
        pixel_stride_bytes: pixel,
        band_stride_bytes: 2,
        reserved: [0; 4],
    }
}

#[test]
#[ignore = "requires CUDA; public primitive exact/one-below budget and receipt qualification"]
fn primitive_public_receipts_pay_exact_host_charge() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let source = DeviceBuffer::new(4);
    let output = DeviceBuffer::new(8);
    let values = [0u8, 128, 255, 0];
    runtime::check_runtime(
        unsafe {
            runtime::cudaMemcpyAsync(
                source.pointer,
                values.as_ptr().cast(),
                4,
                runtime::CUDA_MEMCPY_HOST_TO_DEVICE,
                stream.raw() as *mut c_void,
            )
        },
        "upload primitive mask inputs",
    );
    let input = raster(&source, 2, 0, 4, 1);
    let destination = raster(&output, 1, 1, 5, 2);
    let mut spec: CMaskSampleSpec = unsafe { std::mem::zeroed() };
    spec.abi_size = std::mem::size_of::<CMaskSampleSpec>() as u32;
    spec.source.abi_size = std::mem::size_of::<CMaskSource>() as u32;
    spec.source.mask_flags = 1;
    spec.grid.abi_size = std::mem::size_of::<CMaskGrid>() as u32;
    spec.grid.width = 2;
    spec.grid.height = 1;
    spec.grid.scale = [1.0, 1.0];
    spec.grid.has_source = 1;
    spec.grid.source_window = CWindow {
        abi_size: std::mem::size_of::<CWindow>() as u32,
        reserved: 0,
        x: 0,
        y: 0,
        width: 2,
        height: 1,
    };
    spec.sampling.abi_size = std::mem::size_of::<CMaskSamplingGrid>() as u32;
    spec.sampling.image_width = 2;
    spec.sampling.image_height = 1;
    spec.sampling.output_width = 2;
    spec.sampling.output_height = 1;
    spec.sampling.has_source = 1;
    spec.sampling.destination_to_source = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    spec.sampling.physical_bounds = [0.0, 0.0, 2.0, 1.0];
    for operation in [0, 1] {
        let retained = output.bytes + if operation == 1 { source.bytes } else { 0 };
        for short in [true, false] {
            runtime::check_runtime(
                unsafe {
                    runtime::cudaMemsetAsync(
                        output.pointer,
                        93,
                        output.bytes,
                        stream.raw() as *mut c_void,
                    )
                },
                "initialize primitive output/canaries",
            );
            let mut opts = options(retained, retained + HOST_BYTES - usize::from(short));
            opts.context = context.raw();
            opts.stream = stream.raw();
            let mut handle = ptr::null_mut();
            let mut error: CError = unsafe { std::mem::zeroed() };
            error.abi_size = std::mem::size_of::<CError>() as u32;
            let code = unsafe {
                if operation == 0 {
                    cugeo_raster_mask_cuda_sample(
                        &spec,
                        ptr::null(),
                        &destination,
                        &opts,
                        &mut handle,
                        &mut error,
                    )
                } else {
                    cugeo_raster_mask_cuda_any_valid(
                        &input,
                        &destination,
                        &opts,
                        &mut handle,
                        &mut error,
                    )
                }
            };
            let mut expected = [93u8; 8];
            if short {
                if !handle.is_null() {
                    assert_eq!(
                        unsafe { cugeo_raster_mask_cuda_wait(handle, &mut error) },
                        0
                    );
                    assert_eq!(
                        unsafe { cugeo_raster_mask_cuda_close(&mut handle, &mut error) },
                        0
                    );
                }
                assert_eq!(code, Code::ResourceLimit as u32);
                assert!(handle.is_null());
                stream.synchronize();
            } else {
                assert_eq!(code, Code::Success as u32);
                let mut facts: CMaskCudaReceipt = unsafe { std::mem::zeroed() };
                facts.abi_size = std::mem::size_of::<CMaskCudaReceipt>() as u32;
                assert_eq!(
                    unsafe { cugeo_raster_mask_cuda_get_receipt(handle, &mut facts, &mut error) },
                    0
                );
                assert_eq!(facts.retained_host_bytes as usize, HOST_BYTES);
                assert_eq!(facts.retained_device_bytes as usize, retained);
                assert_eq!(
                    unsafe { cugeo_raster_mask_cuda_wait(handle, &mut error) },
                    0
                );
                assert_eq!(
                    unsafe { cugeo_raster_mask_cuda_close(&mut handle, &mut error) },
                    0
                );
                expected[1] = 255;
                expected[3] = 255;
            }
            let mut actual = [0u8; 8];
            output.copy_to(&mut actual);
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn disjoint_spans_cannot_underdeclare_backing_before_cuda() {
    let source = [37u8; 64];
    let mut output = [93u8; 64];
    let descriptor = |pointer: *mut u8| CNativeRasterV1 {
        abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
        flags: 0,
        sample_type: 1,
        residency: 3,
        data: pointer.cast(),
        extent_bytes: 64,
        width: 64,
        height: 1,
        bands: 1,
        row_stride_bytes: 64,
        pixel_stride_bytes: 1,
        band_stride_bytes: 1,
        reserved: [0; 4],
    };
    let input = descriptor(source.as_ptr().cast_mut());
    let destination = descriptor(output.as_mut_ptr());
    let opts = options(64, 1 << 20);
    let mut error: CError = unsafe { std::mem::zeroed() };
    error.abi_size = std::mem::size_of::<CError>() as u32;
    let mut spec: CMaskSampleSpec = unsafe { std::mem::zeroed() };
    spec.abi_size = std::mem::size_of::<CMaskSampleSpec>() as u32;
    spec.source.abi_size = std::mem::size_of::<CMaskSource>() as u32;
    spec.source.kind = 4;
    spec.source.mask_flags = 2;
    spec.grid.abi_size = std::mem::size_of::<CMaskGrid>() as u32;
    spec.grid.width = 64;
    spec.grid.height = 1;
    spec.grid.scale = [1.0, 1.0];
    spec.grid.has_source = 1;
    spec.grid.source_window = CWindow {
        abi_size: std::mem::size_of::<CWindow>() as u32,
        reserved: 0,
        x: 0,
        y: 0,
        width: 64,
        height: 1,
    };
    spec.sampling.abi_size = std::mem::size_of::<CMaskSamplingGrid>() as u32;
    spec.sampling.image_width = 64;
    spec.sampling.image_height = 1;
    spec.sampling.output_width = 64;
    spec.sampling.output_height = 1;
    spec.sampling.has_source = 1;
    spec.sampling.destination_to_source = [0., 1., 0., 0., 0., 1.];
    spec.sampling.physical_bounds = [0., 0., 64., 1.];
    let finish = CMaskPixelFinishSpec {
        abi_size: std::mem::size_of::<CMaskPixelFinishSpec>() as u32,
        flags: 0,
        mode: 0,
        reserved0: 0,
        indexes: ptr::null(),
        index_count: 0,
        fills: ptr::null(),
        fill_count: 0,
    };
    let mut quote = usize::MAX;
    assert_eq!(
        unsafe {
            cugeo_raster_mask_cuda_finish_host_bytes(
                &finish,
                &input,
                ptr::null(),
                ptr::null(),
                &destination,
                &opts,
                &mut quote,
                &mut error,
            )
        },
        Code::Buffer as u32
    );
    assert_eq!(quote, 0);
    for operation in 0..5 {
        let mut handle = ptr::NonNull::<CMaskCudaExecution>::dangling().as_ptr();
        let code = unsafe {
            match operation {
                0 => cugeo_raster_mask_cuda_sample(
                    &spec,
                    &input,
                    &destination,
                    &opts,
                    &mut handle,
                    &mut error,
                ),
                1 => cugeo_raster_mask_cuda_any_valid(
                    &input,
                    &destination,
                    &opts,
                    &mut handle,
                    &mut error,
                ),
                2 => {
                    let mut packed = destination;
                    packed.width = 8;
                    cugeo_raster_mask_cuda_pack(&input, &packed, &opts, &mut handle, &mut error)
                }
                3 => {
                    let mut packed = input;
                    packed.width = 8;
                    cugeo_raster_mask_cuda_unpack(
                        &packed,
                        0,
                        1,
                        &destination,
                        &opts,
                        &mut handle,
                        &mut error,
                    )
                }
                _ => cugeo_raster_mask_cuda_finish_pixels(
                    &finish,
                    &input,
                    ptr::null(),
                    ptr::null(),
                    &destination,
                    &opts,
                    &mut handle,
                    &mut error,
                ),
            }
        };
        assert_eq!(code, Code::Buffer as u32, "operation {operation}");
        assert!(handle.is_null());
        assert_eq!(output, [93; 64]);
        assert_eq!(source, [37; 64]);
    }
}
