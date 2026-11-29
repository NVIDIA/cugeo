// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn host_queries_require_byte_outputs() {
    let mut error: CError = unsafe { std::mem::zeroed() };
    error.abi_size = std::mem::size_of::<CError>() as u32;
    assert_eq!(
        unsafe { cugeo_raster_mask_cuda_primitive_host_bytes(ptr::null_mut(), &mut error) },
        Code::InvalidArgument as u32
    );
    assert_eq!(
        unsafe {
            cugeo_raster_mask_cuda_finish_host_bytes(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                &mut error,
            )
        },
        Code::InvalidArgument as u32
    );
}

#[cfg(not(feature = "cuda"))]
#[test]
fn host_queries_missing_cuda_are_unsupported() {
    let mut spec: CMaskPixelFinishSpec = unsafe { std::mem::zeroed() };
    spec.abi_size = std::mem::size_of_val(&spec) as u32;
    let mut options: CMaskCudaOptions = unsafe { std::mem::zeroed() };
    options.abi_size = std::mem::size_of_val(&options) as u32;
    let mut error: CError = unsafe { std::mem::zeroed() };
    error.abi_size = std::mem::size_of_val(&error) as u32;
    let mut bytes = usize::MAX;
    assert_eq!(
        unsafe { cugeo_raster_mask_cuda_primitive_host_bytes(&mut bytes, &mut error) },
        Code::Unsupported as u32
    );
    assert_eq!(bytes, 0);
    bytes = usize::MAX;
    assert_eq!(
        unsafe {
            cugeo_raster_mask_cuda_finish_host_bytes(
                &spec,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &options,
                &mut bytes,
                &mut error,
            )
        },
        Code::Unsupported as u32
    );
    assert_eq!(bytes, 0);
}

// The C contract treats these live host descriptors' device addresses as
// opaque during preflight; no backing exists at these synthetic addresses.
#[cfg(feature = "cuda")]
fn view(sample_type: u32, bands: usize) -> CNativeRasterV1 {
    CNativeRasterV1 {
        abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
        flags: 0,
        sample_type,
        residency: 3,
        data: 0x1000usize as *mut c_void,
        extent_bytes: 256,
        width: 2,
        height: 2,
        bands,
        row_stride_bytes: 16,
        pixel_stride_bytes: 8,
        band_stride_bytes: 32,
        reserved: [0; 4],
    }
}

#[cfg(feature = "cuda")]
fn parameters() -> (CMaskPixelFinishSpec, CMaskCudaOptions) {
    let mut spec: CMaskPixelFinishSpec = unsafe { std::mem::zeroed() };
    spec.abi_size = std::mem::size_of_val(&spec) as u32;
    let mut options: CMaskCudaOptions = unsafe { std::mem::zeroed() };
    options.abi_size = std::mem::size_of_val(&options) as u32;
    options.retained_device_bytes = 1024;
    options.memory_budget_bytes = usize::MAX;
    (spec, options)
}

#[cfg(feature = "cuda")]
fn query(
    spec: &CMaskPixelFinishSpec,
    source: &CNativeRasterV1,
    mask: &CNativeRasterV1,
    coverage: &CNativeRasterV1,
    destination: &CNativeRasterV1,
    options: &CMaskCudaOptions,
) -> (u32, usize) {
    let mut bytes = usize::MAX;
    let mut error: CError = unsafe { std::mem::zeroed() };
    error.abi_size = std::mem::size_of_val(&error) as u32;
    let code = unsafe {
        cugeo_raster_mask_cuda_finish_host_bytes(
            spec,
            source,
            mask,
            coverage,
            destination,
            options,
            &mut bytes,
            &mut error,
        )
    };
    if code != 0 {
        assert_eq!(bytes, 0);
    }
    (code, bytes)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an isolated process with an uninitialized CUDA driver"]
fn disposable_preflight_never_initializes_cuda() {
    use std::ffi::{c_int, c_void};
    extern "C" {
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    }
    let check_uninitialized = || {
        let mut context = ptr::null_mut();
        assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 3);
        assert!(context.is_null());
    };
    check_uninitialized();
    let (mut spec, options) = parameters();
    let mut error: CError = unsafe { std::mem::zeroed() };
    error.abi_size = std::mem::size_of_val(&error) as u32;
    let mut fixed = 0;
    assert_eq!(
        unsafe { cugeo_raster_mask_cuda_primitive_host_bytes(&mut fixed, &mut error) },
        0
    );
    assert!(fixed > 0);
    for sample_type in [1, 2, 5] {
        let source = view(sample_type, 3);
        for indexes in [
            None,
            Some(&[1, 2, 3][..]),
            Some(&[3, 1, 3][..]),
            Some(&[2][..]),
        ] {
            spec.indexes = indexes.map_or(ptr::null(), |v| v.as_ptr());
            spec.index_count = indexes.map_or(0, |v| v.len() as u64);
            let bands = indexes.map_or(3, |v| v.len());
            let mask = view(1, bands);
            let coverage = view(1, 1);
            let destination = view(sample_type, bands);
            for (mode, fills) in [
                (0, &[][..]),
                (1, &[7.0][..]),
                (1, &[7.0, 19.0, 23.0][..]),
                (2, &[7.0][..]),
                (2, &[7.0, 19.0, 23.0][..]),
            ] {
                spec.mode = mode;
                spec.fills = fills.as_ptr();
                spec.fill_count = fills.len() as u64;
                let (code, charge) =
                    query(&spec, &source, &mask, &coverage, &destination, &options);
                assert_eq!(code, 0);
                assert!(charge > fixed);
                let mut exact = options;
                exact.memory_budget_bytes = exact.retained_device_bytes + charge;
                assert_eq!(
                    query(&spec, &source, &mask, &coverage, &destination, &exact),
                    (0, charge)
                );
                exact.memory_budget_bytes -= 1;
                assert_eq!(
                    query(&spec, &source, &mask, &coverage, &destination, &exact).0,
                    Code::ResourceLimit as u32
                );
                let mut larger_source = source;
                larger_source.height = 3;
                let mut larger_mask = mask;
                larger_mask.height = 3;
                let mut larger_cover = coverage;
                larger_cover.height = 3;
                let mut larger_destination = destination;
                larger_destination.height = 3;
                assert_eq!(
                    query(
                        &spec,
                        &larger_source,
                        &larger_mask,
                        &larger_cover,
                        &larger_destination,
                        &options
                    ),
                    (0, charge)
                );
                larger_destination.extent_bytes = 1;
                assert_eq!(
                    query(
                        &spec,
                        &source,
                        &mask,
                        &coverage,
                        &larger_destination,
                        &options
                    )
                    .0,
                    Code::Buffer as u32
                );
            }
        }
    }
    check_uninitialized();
}

#[cfg(feature = "cuda")]
#[test]
fn query_semantic_descriptors_and_overflows() {
    let (mut spec, mut options) = parameters();
    let source = view(2, 3);
    let mask = view(1, 3);
    let cover = view(1, 1);
    let destination = view(2, 3);
    let mut invalid = source;
    invalid.width = 0;
    assert_eq!(
        query(&spec, &invalid, &mask, &cover, &destination, &options).0,
        Code::InvalidArgument as u32
    );
    invalid = source;
    invalid.height = usize::MAX;
    assert_eq!(
        query(&spec, &invalid, &mask, &cover, &destination, &options).0,
        Code::Buffer as u32
    );
    let bad_index = [4];
    spec.indexes = bad_index.as_ptr();
    spec.index_count = 1;
    assert_eq!(
        query(&spec, &source, &mask, &cover, &destination, &options).0,
        Code::InvalidArgument as u32
    );
    spec.indexes = ptr::null();
    spec.index_count = u64::MAX;
    assert_eq!(
        query(&spec, &source, &mask, &cover, &destination, &options).0,
        Code::Buffer as u32
    );
    spec.index_count = 0;
    spec.mode = 0;
    spec.fill_count = 0;
    options.retained_device_bytes = usize::MAX;
    assert_eq!(
        query(&spec, &source, &mask, &cover, &destination, &options).0,
        Code::ResourceLimit as u32
    );
}

#[cfg(feature = "cuda")]
#[test]
fn query_native_conversion_and_lossy_fills_are_admitted() {
    let (mut spec, options) = parameters();
    let source = view(2, 3);
    let mask = view(1, 3);
    let cover = view(1, 1);
    let destination = view(2, 3);
    for source_type in 1..=6 {
        for destination_type in 1..=6 {
            assert_eq!(
                query(
                    &spec,
                    &view(source_type, 3),
                    &mask,
                    &cover,
                    &view(destination_type, 3),
                    &options
                )
                .0,
                0
            );
        }
    }
    spec.mode = 1;
    let fill = [1.1];
    spec.fills = fill.as_ptr();
    spec.fill_count = 1;
    assert_eq!(
        query(&spec, &source, &mask, &cover, &destination, &options).0,
        0
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an isolated process with an uninitialized CUDA driver"]
fn disposable_invalid_origin_never_initializes_cuda_or_writes() {
    extern "C" {
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> std::ffi::c_int;
    }
    let untouched = || {
        let mut context = ptr::null_mut();
        assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 3);
        assert!(context.is_null());
    };
    untouched();
    let mut bytes = [93u8; 64];
    let destination = CNativeRasterV1 {
        abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
        flags: 0,
        sample_type: 1,
        residency: 3,
        data: bytes.as_mut_ptr().cast(),
        extent_bytes: bytes.len(),
        width: 1,
        height: 1,
        bands: 1,
        row_stride_bytes: 1,
        pixel_stride_bytes: 1,
        band_stride_bytes: 1,
        reserved: [0; 4],
    };
    let mut spec: CMaskSampleSpec = unsafe { std::mem::zeroed() };
    spec.abi_size = std::mem::size_of_val(&spec) as u32;
    spec.source.abi_size = std::mem::size_of::<CMaskSource>() as u32;
    spec.source.mask_flags = 1;
    spec.grid.abi_size = std::mem::size_of::<CMaskGrid>() as u32;
    spec.grid.width = 1;
    spec.grid.height = 1;
    spec.grid.scale = [1.; 2];
    spec.grid.source_window.abi_size = std::mem::size_of::<CWindow>() as u32;
    spec.sampling.abi_size = std::mem::size_of::<CMaskSamplingGrid>() as u32;
    spec.sampling.image_width = 1;
    spec.sampling.image_height = 1;
    spec.sampling.output_width = 1;
    spec.sampling.output_height = 1;
    spec.sampling.destination_to_source = [0., 1., 0., 0., 0., 1.];
    spec.sampling.physical_bounds = [0., 0., 1., 1.];
    let opts = CMaskCudaOptions {
        abi_size: std::mem::size_of::<CMaskCudaOptions>() as u32,
        flags: 0,
        context: 1,
        stream: 0,
        memory_budget_bytes: 1 << 20,
        retained_device_bytes: bytes.len(),
    };
    let mut error: CError = unsafe { std::mem::zeroed() };
    error.abi_size = std::mem::size_of::<CError>() as u32;
    for origin in [
        [crate::cuda::MAXIMUM_EXACT_HALF_INTEGER, 0],
        [0, usize::MAX],
    ] {
        spec.sampling.destination_origin = origin;
        let mut handle = ptr::NonNull::<CMaskCudaExecution>::dangling().as_ptr();
        assert_eq!(
            unsafe {
                cugeo_raster_mask_cuda_sample(
                    &spec,
                    ptr::null(),
                    &destination,
                    &opts,
                    &mut handle,
                    &mut error,
                )
            },
            Code::InvalidArgument as u32
        );
        assert!(handle.is_null());
        assert_eq!(bytes, [93; 64]);
        untouched();
    }
}
