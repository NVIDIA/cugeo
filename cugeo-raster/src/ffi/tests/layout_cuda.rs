// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[cfg(feature = "cuda")]
use std::ffi::c_uint;
#[cfg(feature = "cuda")]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "cuda")]
extern "C" {
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaMemcpy(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        kind: c_int,
    ) -> c_int;
    fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: c_uint) -> c_int;
    fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
    fn cugeo_raster_layout_cuda_test_inject_failures(
        start_destroy: c_uint,
        end_destroy: c_uint,
        free_count: c_uint,
    );
    fn cugeo_raster_layout_cuda_test_inject_allocation_status(status: c_int);
    fn cugeo_raster_layout_cuda_test_success_counts(
        start_destroy: *mut u64,
        end_destroy: *mut u64,
        free_count: *mut u64,
    );
}

#[cfg(feature = "cuda")]
struct CallbackState {
    context: usize,
    retains: AtomicUsize,
    releases: AtomicUsize,
    mismatches: AtomicUsize,
}

#[cfg(feature = "cuda")]
unsafe fn record_callback(owner: *mut c_void, retain: bool) {
    let state = unsafe { &*owner.cast::<CallbackState>() };
    let mut current = ptr::null_mut();
    if unsafe { cuCtxGetCurrent(&mut current) } != 0 || current as usize != state.context {
        state.mismatches.fetch_add(1, Ordering::Relaxed);
    }
    if retain {
        state.retains.fetch_add(1, Ordering::Relaxed);
    } else {
        state.releases.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn tracked_retain(owner: *mut c_void) {
    unsafe { record_callback(owner, true) };
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn tracked_release(owner: *mut c_void) {
    unsafe { record_callback(owner, false) };
}

#[cfg(not(feature = "cuda"))]
#[test]
fn cuda_layout_feature_off_stubs_are_stable_and_null_safe() {
    let options = CLayoutCudaOptionsV1 {
        abi_size: std::mem::size_of::<CLayoutCudaOptionsV1>() as u32,
        flags: 0,
        cuda_context: 1,
        width: 2,
        height: 2,
        source_bands: 3,
        dtype: 1,
        reserved0: 0,
        band_indexes: ptr::null(),
        band_index_count: 0,
        reserved: [0; 4],
    };
    let mut prepared = 1usize as *mut CudaLayoutCopyPrepared;
    let mut allocation = 1usize as *mut CudaBipAllocation;
    let allocation_options = CCudaBipAllocationOptionsV1 {
        abi_size: std::mem::size_of::<CCudaBipAllocationOptionsV1>() as u32,
        flags: 0,
        cuda_context: 1,
        width: 2,
        height: 2,
        bands: 3,
        dtype: 1,
        reserved0: 0,
        row_pitch_alignment_bytes: 16,
        capacity_bytes: 32,
        reserved: [0; 4],
    };
    let mut info: CCudaBipAllocationInfoV1 = unsafe { std::mem::zeroed() };
    info.abi_size = std::mem::size_of::<CCudaBipAllocationInfoV1>() as u32;
    let mut complete = 7;
    let mut error = c_error();
    unsafe {
        assert_eq!(
            cugeo_raster_layout_cuda_prepare_v1(&options, &mut prepared, &mut error),
            Code::CudaUnavailable as u32
        );
        assert!(prepared.is_null());
        assert_eq!(
            cugeo_raster_cuda_bip_allocation_create_v1(
                &allocation_options,
                &mut allocation,
                &mut info,
                &mut error,
            ),
            Code::CudaUnavailable as u32
        );
        assert!(allocation.is_null());
        assert_eq!(
            cugeo_raster_layout_cuda_execution_query_v1(ptr::null_mut(), &mut complete, &mut error,),
            Code::CudaUnavailable as u32
        );
        assert_eq!(complete, 0);
        assert_eq!(
            cugeo_raster_layout_cuda_execution_wait_v1(ptr::null_mut(), &mut error),
            Code::CudaUnavailable as u32
        );
        assert_eq!(
            cugeo_raster_layout_cuda_prepared_destroy_v1(&mut prepared, &mut error),
            Code::Success as u32
        );
        let mut execution = ptr::null_mut();
        assert_eq!(
            cugeo_raster_layout_cuda_execution_destroy_v1(&mut execution, &mut error),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_cuda_bip_allocation_destroy_v1(&mut allocation, &mut error),
            Code::Success as u32
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_layout_c_outputs_initialize_early_and_aliases_are_rejected() {
    let mut error = c_error();
    let bad_options = CLayoutCudaOptionsV1 {
        abi_size: 0,
        flags: 0,
        cuda_context: 0,
        width: 1,
        height: 1,
        source_bands: 1,
        dtype: 1,
        reserved0: 0,
        band_indexes: ptr::null(),
        band_index_count: 0,
        reserved: [0; 4],
    };
    let mut prepared = 1usize as *mut CudaLayoutCopyPrepared;
    unsafe {
        assert_ne!(
            cugeo_raster_layout_cuda_prepare_v1(&bad_options, &mut prepared, &mut error),
            Code::Success as u32
        );
    }
    assert!(prepared.is_null());

    let allocation_options = CCudaBipAllocationOptionsV1 {
        abi_size: std::mem::size_of::<CCudaBipAllocationOptionsV1>() as u32,
        flags: 0,
        cuda_context: 0,
        width: 1,
        height: 1,
        bands: 1,
        dtype: 1,
        reserved0: 0,
        row_pitch_alignment_bytes: 1,
        capacity_bytes: 1,
        reserved: [0; 4],
    };
    let mut info = empty_cuda_bip_info();
    info.flags = 1;
    info.device_pointer = usize::MAX;
    info.reserved0 = 9;
    let mut allocation = 1usize as *mut CudaBipAllocation;
    unsafe {
        assert_ne!(
            cugeo_raster_cuda_bip_allocation_create_v1(
                &allocation_options,
                &mut allocation,
                &mut info,
                &mut error,
            ),
            Code::Success as u32
        );
    }
    assert!(allocation.is_null());
    assert_eq!(info.flags, 0);
    assert_eq!(info.reserved0, 0);
    assert_eq!(info.device_pointer, 0);
    assert_eq!(info.device_ordinal, -1);

    info = empty_cuda_bip_info();
    info.reserved0 = 1;
    unsafe {
        assert_eq!(
            cugeo_raster_cuda_bip_allocation_get_info_v1(ptr::null(), &mut info, &mut error,),
            Code::InvalidArgument as u32
        );
    }
    assert_eq!(info.reserved0, 0);

    let mut receipt = empty_layout_cuda_receipt();
    receipt.flags = 1;
    receipt.path = u32::MAX;
    unsafe {
        assert_ne!(
            cugeo_raster_layout_cuda_execution_receipt_v1(ptr::null(), &mut receipt, &mut error,),
            Code::Success as u32
        );
    }
    assert_eq!(receipt.flags, 0);
    assert_eq!(receipt.path, 0);

    let mut aliased = CLayoutCudaOptionsV1 {
        abi_size: std::mem::size_of::<CLayoutCudaOptionsV1>() as u32,
        ..bad_options
    };
    let before = unsafe {
        slice::from_raw_parts(
            (&raw const aliased).cast::<u8>(),
            std::mem::size_of::<CLayoutCudaOptionsV1>(),
        )
        .to_vec()
    };
    let code = unsafe {
        cugeo_raster_layout_cuda_prepare_v1(
            &aliased,
            (&raw mut aliased).cast::<*mut CudaLayoutCopyPrepared>(),
            &mut error,
        )
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    let after = unsafe {
        slice::from_raw_parts(
            (&raw const aliased).cast::<u8>(),
            std::mem::size_of::<CLayoutCudaOptionsV1>(),
        )
    };
    assert_eq!(after, before);

    let before_error = error.message;
    let code = unsafe {
        cugeo_raster_layout_cuda_prepare_v1(
            &bad_options,
            (&raw mut error).cast::<*mut CudaLayoutCopyPrepared>(),
            &mut error,
        )
    };
    assert_eq!(code, Code::InvalidArgument as u32);
    assert_eq!(error.message, before_error);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_bip_allocation_c_reports_backing_exhaustion_without_output() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    let options = CCudaBipAllocationOptionsV1 {
        abi_size: std::mem::size_of::<CCudaBipAllocationOptionsV1>() as u32,
        flags: 0,
        cuda_context: context as usize,
        width: 8,
        height: 8,
        bands: 1,
        dtype: 1,
        reserved0: 0,
        row_pitch_alignment_bytes: 256,
        capacity_bytes: 2048,
        reserved: [0; 4],
    };
    for (status, expected) in [(2, Code::ResourceLimit), (999, Code::Cuda)] {
        let mut output = 1usize as *mut CudaBipAllocation;
        let mut info = empty_cuda_bip_info();
        info.device_pointer = usize::MAX;
        let mut error = c_error();
        unsafe { cugeo_raster_layout_cuda_test_inject_allocation_status(status) };
        let code = unsafe {
            cugeo_raster_cuda_bip_allocation_create_v1(&options, &mut output, &mut info, &mut error)
        };
        assert_eq!(code, expected as u32);
        assert_eq!(error.code, code);
        assert!(output.is_null());
        assert_eq!(info.device_pointer, 0);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_layout_live_c_callbacks_sentinels_and_retryable_cleanup() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    assert!(!context.is_null());
    let state = CallbackState {
        context: context as usize,
        retains: AtomicUsize::new(0),
        releases: AtomicUsize::new(0),
        mismatches: AtomicUsize::new(0),
    };
    let mut source = ptr::null_mut();
    let mut destination = ptr::null_mut();
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { cudaMalloc(&mut source, 12) }, 0);
    assert_eq!(unsafe { cudaMalloc(&mut destination, 12) }, 0);
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0);
    let pixels = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    assert_eq!(
        unsafe { cudaMemcpy(source, pixels.as_ptr().cast(), pixels.len(), 1) },
        0
    );

    let options = CLayoutCudaOptionsV1 {
        abi_size: std::mem::size_of::<CLayoutCudaOptionsV1>() as u32,
        flags: 0,
        cuda_context: context as usize,
        width: 2,
        height: 2,
        source_bands: 3,
        dtype: 1,
        reserved0: 0,
        band_indexes: ptr::null(),
        band_index_count: 0,
        reserved: [0; 4],
    };
    let owner = CCudaOwnerV1 {
        abi_size: std::mem::size_of::<CCudaOwnerV1>() as u32,
        flags: 0,
        owner: (&raw const state).cast_mut().cast(),
        retain: Some(tracked_retain),
        release: Some(tracked_release),
        reserved: [0; 4],
    };
    let io = CLayoutCudaIoV1 {
        abi_size: std::mem::size_of::<CLayoutCudaIoV1>() as u32,
        flags: 0,
        source: layout_raster(source, 12, 2, 2, 3, [6, 3, 1], 1),
        destination: layout_raster(destination, 12, 2, 2, 3, [2, 1, 4], 1),
        source_owner: owner,
        destination_owner: owner,
        reserved: [0; 4],
    };
    let mut error = c_error();
    assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
    let mut prepared = ptr::null_mut();
    assert_eq!(
        unsafe { cugeo_raster_layout_cuda_prepare_v1(&options, &mut prepared, &mut error) },
        Code::Success as u32
    );
    for (index, selected) in [0usize, 1, 2].into_iter().enumerate() {
        let mut execution = 1usize as *mut CLayoutCudaExecution;
        assert_eq!(
            unsafe {
                cugeo_raster_layout_cuda_enqueue_v1(
                    prepared,
                    &io,
                    selected,
                    &mut execution,
                    &mut error,
                )
            },
            Code::Success as u32
        );
        assert!(!execution.is_null());
        assert_eq!(
            unsafe { cugeo_raster_layout_cuda_execution_wait_v1(execution, &mut error) },
            Code::Success as u32
        );
        assert_eq!(
            unsafe { cugeo_raster_layout_cuda_execution_destroy_v1(&mut execution, &mut error) },
            Code::Success as u32
        );
        assert!(execution.is_null());
        assert_eq!(state.retains.load(Ordering::Relaxed), (index + 1) * 2);
        assert_eq!(state.releases.load(Ordering::Relaxed), (index + 1) * 2);
        let mut restored = 1usize as *mut c_void;
        assert_eq!(unsafe { cuCtxGetCurrent(&mut restored) }, 0);
        assert!(restored.is_null());
        assert_eq!(unsafe { cuCtxSetCurrent(context) }, 0);
        let mut actual = [0u8; 12];
        assert_eq!(
            unsafe { cudaMemcpy(actual.as_mut_ptr().cast(), destination, actual.len(), 2) },
            0
        );
        assert_eq!(actual, [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]);
        assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
    }
    assert_eq!(state.mismatches.load(Ordering::Relaxed), 0);
    state.retains.store(0, Ordering::Relaxed);
    state.releases.store(0, Ordering::Relaxed);

    let mut execution = ptr::null_mut();
    assert_eq!(
        unsafe {
            cugeo_raster_layout_cuda_enqueue_v1(
                prepared,
                &io,
                stream as usize,
                &mut execution,
                &mut error,
            )
        },
        Code::Success as u32
    );
    assert_eq!(state.retains.load(Ordering::Relaxed), 2);
    assert_eq!(state.mismatches.load(Ordering::Relaxed), 0);
    assert_eq!(
        unsafe { cugeo_raster_layout_cuda_execution_wait_v1(execution, &mut error) },
        Code::Success as u32
    );
    unsafe { cugeo_raster_layout_cuda_test_inject_failures(1, 0, 0) };
    assert_eq!(
        unsafe { cugeo_raster_layout_cuda_execution_destroy_v1(&mut execution, &mut error) },
        Code::Cuda as u32
    );
    assert!(!execution.is_null());
    assert_eq!(state.releases.load(Ordering::Relaxed), 0);
    assert_eq!(
        unsafe { cugeo_raster_layout_cuda_execution_destroy_v1(&mut execution, &mut error) },
        Code::Success as u32
    );
    assert!(execution.is_null());
    assert_eq!(state.releases.load(Ordering::Relaxed), 2);
    assert_eq!(state.mismatches.load(Ordering::Relaxed), 0);
    let (mut start, mut end, mut free) = (0, 0, 0);
    unsafe { cugeo_raster_layout_cuda_test_success_counts(&mut start, &mut end, &mut free) };
    assert_eq!((start, end), (1, 1));

    let allocation_options = CCudaBipAllocationOptionsV1 {
        abi_size: std::mem::size_of::<CCudaBipAllocationOptionsV1>() as u32,
        flags: 0,
        cuda_context: context as usize,
        width: 1,
        height: 1,
        bands: 1,
        dtype: 1,
        reserved0: 0,
        row_pitch_alignment_bytes: 1,
        capacity_bytes: 1,
        reserved: [0; 4],
    };
    let mut info = empty_cuda_bip_info();
    let mut allocation = ptr::null_mut();
    assert_eq!(
        unsafe {
            cugeo_raster_cuda_bip_allocation_create_v1(
                &allocation_options,
                &mut allocation,
                &mut info,
                &mut error,
            )
        },
        Code::Success as u32
    );
    unsafe { cugeo_raster_layout_cuda_test_inject_failures(0, 0, 1) };
    assert_eq!(
        unsafe { cugeo_raster_cuda_bip_allocation_destroy_v1(&mut allocation, &mut error) },
        Code::Cuda as u32
    );
    assert!(!allocation.is_null());
    assert_eq!(
        unsafe { cugeo_raster_cuda_bip_allocation_destroy_v1(&mut allocation, &mut error) },
        Code::Success as u32
    );
    assert!(allocation.is_null());
    unsafe { cugeo_raster_layout_cuda_test_success_counts(&mut start, &mut end, &mut free) };
    assert_eq!(free, 1);

    assert_eq!(
        unsafe { cugeo_raster_layout_cuda_prepared_destroy_v1(&mut prepared, &mut error) },
        Code::Success as u32
    );
    assert_eq!(unsafe { cuCtxSetCurrent(context) }, 0);
    assert_eq!(unsafe { cudaStreamDestroy(stream) }, 0);
    assert_eq!(unsafe { cudaFree(source) }, 0);
    assert_eq!(unsafe { cudaFree(destination) }, 0);
    unsafe { cugeo_raster_layout_cuda_test_inject_failures(0, 0, 0) };
}
