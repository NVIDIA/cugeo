// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cuda")]

//! Opt-in correctness matrix for explicit CUDA BIP/BSQ layout conversion.
//!
//! Run on a CUDA host with:
//! `cargo test --locked --features cuda --test layout_cuda_runtime -- --ignored --test-threads=1 --nocapture`

mod common;

use common::cuda_runtime::{
    check_runtime, cuCtxGetCurrent, cuCtxSetCurrent, cudaMemsetAsync, cudaSetDevice,
    current_context, DeviceBuffer, Stream,
};
use cugeo_raster::memory::{RasterView, RasterViewMut, Residency};
use cugeo_raster::{
    CudaBipAllocationPlan, CudaLayoutCopyPath, CudaLayoutCopyPrepared, DataType, Error,
};
use std::ffi::{c_int, c_uint, c_void};
use std::ptr;

#[test]
fn gpu_test_script_uses_comma_separated_arch_defaults_without_environment_override() {
    let script = include_str!("../tools/test-gpu.sh");
    assert!(!script.contains("75;89"));
    assert_eq!(
        script.matches("${CUGEO_RASTER_CUDA_ARCHS:-75,89}").count(),
        1
    );
}

extern "C" {
    fn cugeo_raster_layout_cuda_test_inject_failures(
        start_destroy: c_uint,
        end_destroy: c_uint,
        free_count: c_uint,
    );
    fn cugeo_raster_layout_cuda_test_inject_allocation_status(status: c_int);
    fn cugeo_raster_layout_cuda_test_call_counts(
        start_destroy: *mut u64,
        end_destroy: *mut u64,
        free_count: *mut u64,
    );
    fn cugeo_raster_layout_cuda_test_success_counts(
        start_destroy: *mut u64,
        end_destroy: *mut u64,
        free_count: *mut u64,
    );
    fn cugeo_raster_layout_cuda_test_grid_blocks(samples: usize) -> usize;
}

#[derive(Clone, Copy)]
struct Physical {
    row: usize,
    pixel: usize,
    band: usize,
    bytes: usize,
}

fn bip(width: usize, height: usize, bands: usize, item: usize, pitched: bool) -> Physical {
    let pixel = bands * item;
    let logical_row = width * pixel;
    let row = if pitched {
        (logical_row + 31) & !31
    } else {
        logical_row
    };
    Physical {
        row,
        pixel,
        band: item,
        bytes: row * height,
    }
}

fn bsq(width: usize, height: usize, bands: usize, item: usize, pitched: bool) -> Physical {
    let logical_row = width * item;
    let row = if pitched {
        (logical_row + 31) & !31
    } else {
        logical_row
    };
    let logical_plane = row * height;
    let band = if pitched {
        (logical_plane + 63) & !63
    } else {
        logical_plane
    };
    Physical {
        row,
        pixel: item,
        band,
        bytes: band * bands,
    }
}

fn offset(layout: Physical, row: usize, column: usize, band: usize) -> usize {
    row * layout.row + column * layout.pixel + band * layout.band
}

fn logical_sample(row: usize, column: usize, band: usize, item: usize) -> Vec<u8> {
    let seed = row * 911 + column * 131 + band * 37;
    (0..item)
        .map(|byte| seed.wrapping_add(byte * 73) as u8)
        .collect()
}

fn host_storage(
    layout: Physical,
    width: usize,
    height: usize,
    bands: usize,
    item: usize,
    sentinel: u8,
) -> Vec<u8> {
    let mut output = vec![sentinel; layout.bytes];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let start = offset(layout, row, column, band);
                output[start..start + item]
                    .copy_from_slice(&logical_sample(row, column, band, item));
            }
        }
    }
    output
}

#[test]
#[ignore = "requires a CUDA device; run the GPU validation lane"]
fn owned_bip_allocation_preserves_raw_cuda_error_classes() {
    check_runtime(unsafe { cudaSetDevice(0) }, "set device");
    let context = current_context();
    let plan = CudaBipAllocationPlan::new(context, 8, 8, 1, DataType::U8, 256, 2048).unwrap();
    unsafe { cugeo_raster_layout_cuda_test_inject_allocation_status(2) };
    std::thread::spawn(move || {
        check_runtime(unsafe { cudaSetDevice(0) }, "set peer device");
        let mut peer = plan.allocate().unwrap();
        peer.close().unwrap();
    })
    .join()
    .unwrap();
    assert!(matches!(plan.allocate(), Err(Error::ResourceLimit(_))));
    unsafe { cugeo_raster_layout_cuda_test_inject_allocation_status(999) };
    assert!(matches!(plan.allocate(), Err(Error::Cuda(_))));
    assert!(matches!(
        CudaBipAllocationPlan::new(context, 8, 8, 1, DataType::U8, 256, 2047),
        Err(Error::ResourceLimit(_))
    ));
    assert!(matches!(
        CudaBipAllocationPlan::new(context, 0, 8, 1, DataType::U8, 256, 2048),
        Err(Error::InvalidArgument(_))
    ));
    let mut allocation = plan.allocate().unwrap();
    assert!(!allocation.as_ptr().is_null());
    allocation.close().unwrap();
}

fn run_case(
    dtype: DataType,
    bands: usize,
    source_layout: Physical,
    destination_layout: Physical,
    context: usize,
    stream: &Stream,
) -> CudaLayoutCopyPath {
    let (width, height) = (13, 7);
    let item = dtype.size();
    let source_host = host_storage(source_layout, width, height, bands, item, 0x7a);
    let source = DeviceBuffer::new(source_layout.bytes);
    source.copy_from(&source_host);
    let destination = DeviceBuffer::new(destination_layout.bytes);
    check_runtime(
        unsafe {
            cudaMemsetAsync(
                destination.pointer.cast(),
                0xcd,
                destination.bytes,
                stream.as_ptr(),
            )
        },
        "initialize destination sentinel",
    );
    let prepared = CudaLayoutCopyPrepared::new(context, width, height, bands, dtype, None).unwrap();
    let source_view = unsafe {
        RasterView::from_raw(
            source.pointer.cast(),
            source.bytes,
            width,
            height,
            bands,
            source_layout.row,
            source_layout.pixel,
            source_layout.band,
            dtype,
            Residency::CudaDevice,
        )
    }
    .unwrap();
    let destination_view = unsafe {
        RasterViewMut::from_raw(
            destination.pointer.cast(),
            destination.bytes,
            width,
            height,
            bands,
            destination_layout.row,
            destination_layout.pixel,
            destination_layout.band,
            dtype,
            Residency::CudaDevice,
        )
    }
    .unwrap();
    let mut execution = prepared
        .enqueue(source_view, destination_view, stream.raw())
        .unwrap();
    let initial = execution.receipt();
    assert!(!initial.device_complete());
    assert_eq!(initial.logical_bytes(), width * height * bands * item);
    assert_eq!(
        initial.device_to_device_copy_bytes(),
        initial.logical_bytes()
    );
    assert_eq!(initial.allocation_count(), 0);
    execution.wait().unwrap();
    execution.wait().unwrap();
    assert!(execution.query().unwrap());
    let receipt = execution.receipt();
    assert!(receipt.device_complete());
    assert!(receipt.device_execution_time_ns().is_some());
    let path = receipt.path();
    execution.release().unwrap();
    execution.release().unwrap();

    let actual = destination.to_bytes();
    let mut logical_byte = vec![false; destination_layout.bytes];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let start = offset(destination_layout, row, column, band);
                assert_eq!(
                    &actual[start..start + item],
                    logical_sample(row, column, band, item)
                );
                logical_byte[start..start + item].fill(true);
            }
        }
    }
    for (index, value) in actual.into_iter().enumerate() {
        if !logical_byte[index] {
            assert_eq!(value, 0xcd, "padding byte {index} changed");
        }
    }
    path
}

#[test]
#[ignore = "requires a CUDA device"]
fn dtype_band_direction_pitch_and_direct_matrix() {
    check_runtime(unsafe { cudaSetDevice(0) }, "select CUDA device");
    let context = current_context();
    let stream = Stream::non_blocking();
    for dtype in [DataType::U8, DataType::U16, DataType::F32] {
        for bands in [1, 2, 3, 4, 5, 8] {
            let item = dtype.size();
            let bipt = bip(13, 7, bands, item, false);
            let bipp = bip(13, 7, bands, item, true);
            let bsqt = bsq(13, 7, bands, item, false);
            let bsqp = bsq(13, 7, bands, item, true);
            let forward = run_case(dtype, bands, bipp, bsqp, context, &stream);
            let reverse = run_case(dtype, bands, bsqp, bipp, context, &stream);
            if bands == 1 {
                assert_eq!(forward, CudaLayoutCopyPath::DirectSingleBand);
                assert_eq!(reverse, CudaLayoutCopyPath::DirectSingleBand);
            } else {
                assert!(forward.is_conversion_path());
                assert!(reverse.is_conversion_path());
            }
            assert_eq!(
                run_case(dtype, bands, bipt, bipp, context, &stream),
                if bands == 1 {
                    CudaLayoutCopyPath::DirectSingleBand
                } else {
                    CudaLayoutCopyPath::DirectBip
                }
            );
            assert_eq!(
                run_case(dtype, bands, bsqt, bsqp, context, &stream),
                if bands == 1 {
                    CudaLayoutCopyPath::DirectSingleBand
                } else {
                    CudaLayoutCopyPath::DirectBsq
                }
            );
        }
    }
}

trait ConversionPathTest {
    fn is_conversion_path(&self) -> bool;
}

impl ConversionPathTest for CudaLayoutCopyPath {
    fn is_conversion_path(&self) -> bool {
        !matches!(
            self,
            Self::DirectBip | Self::DirectBsq | Self::DirectSingleBand
        )
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn exact_allocation_capacity_context_preservation_reuse_and_early_drop() {
    check_runtime(unsafe { cudaSetDevice(0) }, "select CUDA device");
    let context = current_context();
    assert!(CudaBipAllocationPlan::new(context, 7, 3, 3, DataType::U16, 128, 383).is_err());
    let plan = CudaBipAllocationPlan::new(context, 7, 3, 3, DataType::U16, 128, 384).unwrap();
    assert_eq!(plan.row_pitch_bytes(), 128);
    assert_eq!(plan.minimum_extent_bytes(), 298);
    assert_eq!(plan.requested_bytes(), 384);
    assert_eq!(plan.allocation_high_water_bytes(), 384);
    let allocation = plan.allocate().unwrap();
    assert_eq!(allocation.as_view().row_stride_bytes(), 128);

    let prepared = CudaLayoutCopyPrepared::new(context, 13, 7, 3, DataType::U8, None).unwrap();
    assert_eq!(current_context(), context);
    assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
    let another = CudaLayoutCopyPrepared::new(context, 13, 7, 3, DataType::U8, None).unwrap();
    let mut after = 1usize as *mut c_void;
    assert_eq!(unsafe { cuCtxGetCurrent(&mut after) }, 0);
    assert!(
        after.is_null(),
        "preparation did not restore the caller context"
    );
    assert_eq!(unsafe { cuCtxSetCurrent(context as *mut c_void) }, 0);

    let stream = Stream::non_blocking();
    let source_layout = bip(13, 7, 3, 1, true);
    let destination_layout = bsq(13, 7, 3, 1, true);
    let source_host = host_storage(source_layout, 13, 7, 3, 1, 0x7a);
    let source = DeviceBuffer::new(source_layout.bytes);
    source.copy_from(&source_host);
    let destination = DeviceBuffer::new(destination_layout.bytes);
    let source_view = unsafe {
        RasterView::from_raw(
            source.pointer.cast(),
            source.bytes,
            13,
            7,
            3,
            source_layout.row,
            source_layout.pixel,
            source_layout.band,
            DataType::U8,
            Residency::CudaDevice,
        )
    }
    .unwrap();
    let destination_view = unsafe {
        RasterViewMut::from_raw(
            destination.pointer.cast(),
            destination.bytes,
            13,
            7,
            3,
            destination_layout.row,
            destination_layout.pixel,
            destination_layout.band,
            DataType::U8,
            Residency::CudaDevice,
        )
    }
    .unwrap();
    assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
    let mut execution = another
        .enqueue(source_view, destination_view, stream.raw())
        .unwrap();
    let mut after_enqueue = 1usize as *mut c_void;
    assert_eq!(unsafe { cuCtxGetCurrent(&mut after_enqueue) }, 0);
    assert!(after_enqueue.is_null());
    let _ = execution.query().unwrap();
    let mut after_query = 1usize as *mut c_void;
    assert_eq!(unsafe { cuCtxGetCurrent(&mut after_query) }, 0);
    assert!(after_query.is_null());
    execution.wait().unwrap();
    let mut after_wait = 1usize as *mut c_void;
    assert_eq!(unsafe { cuCtxGetCurrent(&mut after_wait) }, 0);
    assert!(after_wait.is_null());
    execution.release().unwrap();
    let mut after_release = 1usize as *mut c_void;
    assert_eq!(unsafe { cuCtxGetCurrent(&mut after_release) }, 0);
    assert!(after_release.is_null());
    assert_eq!(unsafe { cuCtxSetCurrent(context as *mut c_void) }, 0);

    for _ in 0..3 {
        let _ = run_case(
            DataType::U8,
            3,
            source_layout,
            destination_layout,
            context,
            &stream,
        );
    }
    let source_view = unsafe {
        RasterView::from_raw(
            source.pointer.cast(),
            source.bytes,
            13,
            7,
            3,
            source_layout.row,
            source_layout.pixel,
            source_layout.band,
            DataType::U8,
            Residency::CudaDevice,
        )
    }
    .unwrap();
    let destination_view = unsafe {
        RasterViewMut::from_raw(
            destination.pointer.cast(),
            destination.bytes,
            13,
            7,
            3,
            destination_layout.row,
            destination_layout.pixel,
            destination_layout.band,
            DataType::U8,
            Residency::CudaDevice,
        )
    }
    .unwrap();
    let execution = another
        .enqueue(source_view, destination_view, stream.raw())
        .unwrap();
    drop(execution); // Drop waits for this event before ending the borrows.
    let completed = destination.to_bytes();
    assert_eq!(
        completed[offset(destination_layout, 6, 12, 2)],
        logical_sample(6, 12, 2, 1)[0]
    );
    drop(another);
    drop(prepared);
    assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
    drop(allocation);
    let mut after_allocation_drop = 1usize as *mut c_void;
    assert_eq!(unsafe { cuCtxGetCurrent(&mut after_allocation_drop) }, 0);
    assert!(after_allocation_drop.is_null());
    assert_eq!(unsafe { cuCtxSetCurrent(context as *mut c_void) }, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn retryable_cleanup_stream_sentinels_single_flight_and_grid_boundary() {
    check_runtime(unsafe { cudaSetDevice(0) }, "select CUDA device");
    let context = current_context();
    let stream = Stream::non_blocking();
    let source_layout = bip(13, 7, 3, 1, true);
    let destination_layout = bsq(13, 7, 3, 1, true);
    let source = DeviceBuffer::new(source_layout.bytes);
    source.copy_from(&host_storage(source_layout, 13, 7, 3, 1, 0x7a));
    let destination = DeviceBuffer::new(destination_layout.bytes);
    let other_destination = DeviceBuffer::new(destination_layout.bytes);
    let prepared = CudaLayoutCopyPrepared::new(context, 13, 7, 3, DataType::U8, None).unwrap();

    let source_view = || unsafe {
        RasterView::from_raw(
            source.pointer.cast(),
            source.bytes,
            13,
            7,
            3,
            source_layout.row,
            source_layout.pixel,
            source_layout.band,
            DataType::U8,
            Residency::CudaDevice,
        )
        .unwrap()
    };
    let destination_view = |buffer: &DeviceBuffer| unsafe {
        RasterViewMut::from_raw(
            buffer.pointer.cast(),
            buffer.bytes,
            13,
            7,
            3,
            destination_layout.row,
            destination_layout.pixel,
            destination_layout.band,
            DataType::U8,
            Residency::CudaDevice,
        )
        .unwrap()
    };

    for selected in [0usize, 1, 2] {
        check_runtime(
            unsafe {
                cudaMemsetAsync(
                    destination.pointer,
                    0xcd,
                    destination.bytes,
                    selected as *mut c_void,
                )
            },
            "initialize default-stream destination",
        );
        let mut execution = prepared
            .enqueue(source_view(), destination_view(&destination), selected)
            .unwrap();
        execution.wait().unwrap();
        unsafe { cugeo_raster_layout_cuda_test_inject_failures(1, 0, 0) };
        assert!(execution.release().is_err());
        execution.release().unwrap();
        unsafe { cugeo_raster_layout_cuda_test_inject_failures(0, 0, 0) };
        let mut actual = vec![0; destination.bytes];
        destination.copy_to(&mut actual);
        assert_eq!(actual, host_storage(destination_layout, 13, 7, 3, 1, 0xcd));
    }

    let mut first = prepared
        .enqueue(source_view(), destination_view(&destination), stream.raw())
        .unwrap();
    let busy = prepared
        .enqueue(
            source_view(),
            destination_view(&other_destination),
            stream.raw(),
        )
        .err()
        .expect("a concurrent prepared enqueue must fail");
    assert!(busy.to_string().contains("in-flight"));
    first.wait().unwrap();

    unsafe { cugeo_raster_layout_cuda_test_inject_failures(1, 0, 0) };
    assert!(first.release().is_err());
    let (mut start, mut end, mut free) = (0, 0, 0);
    unsafe { cugeo_raster_layout_cuda_test_call_counts(&mut start, &mut end, &mut free) };
    assert_eq!((start, end, free), (1, 1, 0));
    first.release().unwrap();
    unsafe { cugeo_raster_layout_cuda_test_call_counts(&mut start, &mut end, &mut free) };
    assert_eq!((start, end, free), (2, 1, 0));
    unsafe { cugeo_raster_layout_cuda_test_success_counts(&mut start, &mut end, &mut free) };
    assert_eq!((start, end, free), (1, 1, 0));

    let mut second = prepared
        .enqueue(
            source_view(),
            destination_view(&other_destination),
            stream.raw(),
        )
        .unwrap();
    second.wait().unwrap();
    unsafe { cugeo_raster_layout_cuda_test_inject_failures(0, 1, 0) };
    assert!(second.release().is_err());
    unsafe { cugeo_raster_layout_cuda_test_call_counts(&mut start, &mut end, &mut free) };
    assert_eq!((start, end, free), (1, 1, 0));
    second.release().unwrap();
    unsafe { cugeo_raster_layout_cuda_test_call_counts(&mut start, &mut end, &mut free) };
    assert_eq!((start, end, free), (1, 2, 0));
    unsafe { cugeo_raster_layout_cuda_test_success_counts(&mut start, &mut end, &mut free) };
    assert_eq!((start, end, free), (1, 1, 0));

    let plan = CudaBipAllocationPlan::new(context, 7, 3, 3, DataType::U16, 128, 384).unwrap();
    let mut allocation = plan.allocate().unwrap();
    let original_pointer = allocation.as_ptr();
    unsafe { cugeo_raster_layout_cuda_test_inject_failures(0, 0, 1) };
    assert!(allocation.close().is_err());
    assert_eq!(allocation.as_ptr(), original_pointer);
    unsafe { cugeo_raster_layout_cuda_test_call_counts(&mut start, &mut end, &mut free) };
    assert_eq!(free, 1);
    allocation.close().unwrap();
    assert!(allocation.as_ptr().is_null());
    unsafe { cugeo_raster_layout_cuda_test_call_counts(&mut start, &mut end, &mut free) };
    assert_eq!(free, 2);
    unsafe { cugeo_raster_layout_cuda_test_success_counts(&mut start, &mut end, &mut free) };
    assert_eq!(free, 1);

    assert_eq!(unsafe { cugeo_raster_layout_cuda_test_grid_blocks(1) }, 1);
    assert_eq!(
        unsafe { cugeo_raster_layout_cuda_test_grid_blocks(65_535 * 256) },
        65_535
    );
    assert_eq!(
        unsafe { cugeo_raster_layout_cuda_test_grid_blocks(65_535 * 256 + 1) },
        65_535
    );
    assert_eq!(
        unsafe { cugeo_raster_layout_cuda_test_grid_blocks(usize::MAX) },
        0
    );
    unsafe { cugeo_raster_layout_cuda_test_inject_failures(0, 0, 0) };
}
