// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "nvjpeg2k")]
#[test]
#[ignore = "requires CUDA/nvJPEG2000; tools/test-jpeg2000-direct.sh"]
fn codec_pools_share_admission_across_live_record_growth_and_refusal() {
    extern "C" {
        fn cudaMemcpyAsync(
            destination: *mut c_void,
            source: *const c_void,
            bytes: usize,
            kind: c_int,
            stream: *mut c_void,
        ) -> c_int;
    }
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let mut context = ptr::null_mut();
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0);
    let cap = 128 << 10;
    let account = crate::jpeg2000_batch_accounting::Account::new(cap);
    let outside = account.charge(96 << 10).unwrap();
    let create = |residency| {
        MemoryResource::cuda_async_pool_admitted(
            unsafe {
                MemoryResourceOptions::new(
                    MemoryResourceKind::CudaAsyncPool,
                    residency,
                    context as usize,
                    0,
                    256,
                    cap,
                    1,
                )
            }
            .unwrap(),
            &account.native_budget(),
        )
        .unwrap()
    };
    let resources = [create(Residency::CudaDevice), create(Residency::PinnedHost)];
    let mut allocations = Vec::new();
    for (index, resource) in resources.iter().enumerate() {
        for bytes in [512, 768, 1024] {
            let pointer = resource.allocate(bytes, 256, stream as usize).unwrap();
            if index == 0 {
                assert_eq!(unsafe { cudaMemsetAsync(pointer, 71, bytes, stream) }, 0);
            } else {
                unsafe { ptr::write_bytes(pointer.cast::<u8>(), 71, bytes) };
            }
            allocations.push((index, pointer, bytes));
        }
        assert_pool_live(resource, 3);
    }
    let before = account.current_bytes();
    assert!(matches!(
        resources[0].allocate(48 << 10, 256, stream as usize),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(account.current_bytes(), before);
    let restored = resources[0].allocate(512, 256, stream as usize).unwrap();
    allocations.push((0, restored, 512));
    assert_eq!(unsafe { cudaMemsetAsync(restored, 71, 512, stream) }, 0);
    assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
    for (index, pointer, bytes) in allocations {
        let mut values = vec![0u8; bytes];
        assert_eq!(
            unsafe {
                cudaMemcpyAsync(
                    values.as_mut_ptr().cast(),
                    pointer,
                    bytes,
                    if index == 0 { 2 } else { 0 },
                    stream,
                )
            },
            0
        );
        assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
        assert_eq!(values, vec![71; bytes]);
        unsafe { resources[index].free(pointer, bytes, 256, stream as usize) }.unwrap();
    }
    assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
    for resource in &resources {
        let info = resource.info().unwrap();
        assert_eq!((info.current_bytes, info.pending_free_count), (0, 0));
    }
    assert!(account.peak_bytes() <= cap);
    drop(resources);
    drop(outside);
    assert_eq!(account.current_bytes(), 0);
    assert_eq!(unsafe { cudaStreamDestroy(stream) }, 0);

    fn assert_pool_live(resource: &MemoryResource, count: u64) {
        let info = resource.info().unwrap();
        assert_eq!(info.live_allocation_count, count);
        assert!(info.record_capacity >= count);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run the GPU validation lane"]
fn cuda_pool_enforces_four_unit_cap_and_context_safe_close() {
    let set_device = unsafe { cudaSetDevice(0) };
    if set_device == 100 {
        eprintln!("CUDA runtime reports no visible device; runtime case skipped");
        return;
    }
    assert_eq!(set_device, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    assert!(!context.is_null());
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0);
    assert!(!stream.is_null());

    let options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::CudaAsyncPool,
            Residency::CudaDevice,
            context as usize,
            0,
            256,
            4 * 1024,
            4,
        )
    }
    .unwrap();
    let mut resource = MemoryResource::cuda_async_pool(options).unwrap();
    let mut pointers = Vec::new();
    for _ in 0..4 {
        pointers.push(resource.allocate(1024, 64, stream as usize).unwrap());
    }
    assert!(matches!(
        resource.allocate(1024, 256, stream as usize),
        Err(Error::ResourceLimit(_))
    ));
    let full = resource.info().unwrap();
    assert_eq!(full.requested_bytes, 5 * 1024);
    assert_eq!(full.current_bytes, 4 * 1024);
    assert_eq!(full.peak_bytes, 4 * 1024);
    assert_eq!(full.allocation_requests, 5);
    assert_eq!(full.successful_allocations, 4);
    assert_eq!(full.allocation_failures, 1);
    assert_eq!(full.capacity_failures, 1);

    for pointer in pointers {
        unsafe { resource.free(pointer, 1024, 64, stream as usize).unwrap() };
    }
    assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
    let drained = resource.info().unwrap();
    assert_eq!(drained.current_bytes, 0);
    assert_eq!(drained.pending_free_count, 0);
    assert_eq!(drained.freed_bytes, 4 * 1024);

    assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
    assert!(matches!(resource.info(), Err(Error::CudaUnavailable(_))));
    assert!(matches!(resource.close(), Err(Error::CudaUnavailable(_))));
    assert_eq!(unsafe { cuCtxSetCurrent(context) }, 0);
    resource.close().unwrap();

    let below_options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::CudaAsyncPool,
            Residency::CudaDevice,
            context as usize,
            0,
            256,
            4095,
            1,
        )
    }
    .unwrap();
    let mut below = MemoryResource::cuda_async_pool(below_options).unwrap();
    assert!(matches!(
        below.allocate(4096, 256, stream as usize),
        Err(Error::ResourceLimit(_))
    ));
    let rejected = below.info().unwrap();
    assert_eq!(rejected.requested_bytes, 4096);
    assert_eq!(rejected.current_bytes, 0);
    assert_eq!(rejected.capacity_failures, 1);
    below.close().unwrap();
    assert_eq!(unsafe { cudaStreamDestroy(stream) }, 0);
}

#[cfg(feature = "rmm")]
#[test]
#[ignore = "requires a CUDA device and the explicitly pinned RMM bundle"]
fn rmm_pool_is_correct_provenanced_and_never_admits_a_fifth_unit() {
    let set_device = unsafe { cudaSetDevice(0) };
    if set_device == 100 {
        eprintln!("CUDA runtime reports no visible device; runtime case skipped");
        return;
    }
    assert_eq!(set_device, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    assert!(!context.is_null());
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0);

    let options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::Callback,
            Residency::CudaDevice,
            context as usize,
            0,
            256,
            4 * 1024,
            4,
        )
    }
    .unwrap();
    let mut resource = MemoryResource::rmm(
        options,
        RmmResourceOptions {
            initial_pool_size_bytes: 1024,
        },
    )
    .unwrap();
    let mut pointers = Vec::new();
    for value in 1..=4 {
        let pointer = resource.allocate(1024, 256, stream as usize).unwrap();
        assert_eq!(unsafe { cudaMemsetAsync(pointer, value, 1024, stream) }, 0);
        pointers.push(pointer);
    }
    assert!(matches!(
        resource.allocate(1024, 256, stream as usize),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);

    let generic = resource.info().unwrap();
    assert_eq!(generic.requested_bytes, 5 * 1024);
    assert_eq!(generic.current_bytes, 4 * 1024);
    assert_eq!(generic.peak_bytes, 4 * 1024);
    assert_eq!(generic.successful_allocations, 4);
    assert_eq!(generic.capacity_failures, 1);
    let rmm = resource.rmm_info().unwrap();
    assert_eq!(
        (rmm.version_major, rmm.version_minor, rmm.version_patch),
        (26, 8, 0)
    );
    assert_eq!(rmm.cccl_version, 3_004_003);
    assert_eq!(rmm.git_commit, "42d059f127b4a2aef21367930a0491de3a01bfc7");
    assert_eq!(rmm.license, "Apache-2.0");
    assert_eq!(rmm.cuda_context, context as usize);
    assert_eq!(rmm.allocation_calls, 4);
    assert_eq!(rmm.allocation_failures, 0);
    assert_eq!(rmm.maximum_pool_size_bytes, 8 * 1024);
    assert!(
        rmm.current_pool_size_bytes > generic.current_bytes,
        "the pinned RMM pool should expose retained physical-pool slack"
    );
    assert!(rmm.current_pool_size_bytes <= rmm.maximum_pool_size_bytes);

    for pointer in pointers {
        unsafe { resource.free(pointer, 1024, 256, stream as usize).unwrap() };
    }
    assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
    assert_eq!(resource.info().unwrap().current_bytes, 0);

    let churn_patterns = [
        [256, 768, 1280, 1792],
        [1792, 1280, 768, 256],
        [512, 1536, 512, 1536],
    ];
    for (cycle, sizes) in churn_patterns.into_iter().enumerate() {
        let mut churn_pointers = Vec::new();
        for (index, bytes) in sizes.into_iter().enumerate() {
            let pointer = resource.allocate(bytes, 256, stream as usize).unwrap();
            assert_eq!(
                unsafe { cudaMemsetAsync(pointer, (cycle + index + 1) as c_int, bytes, stream) },
                0
            );
            churn_pointers.push((pointer, bytes));
        }
        let calls_before_rejection = resource.rmm_info().unwrap().allocation_calls;
        assert!(matches!(
            resource.allocate(256, 256, stream as usize),
            Err(Error::ResourceLimit(_))
        ));
        assert_eq!(
            resource.rmm_info().unwrap().allocation_calls,
            calls_before_rejection,
            "the exact logical cap must reject before the RMM callback"
        );
        let churn_info = resource.info().unwrap();
        assert_eq!(churn_info.current_bytes, 4 * 1024);
        assert_eq!(churn_info.capacity_failures, cycle as u64 + 2);
        for (pointer, bytes) in churn_pointers {
            unsafe { resource.free(pointer, bytes, 256, stream as usize).unwrap() };
        }
        assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
        assert_eq!(resource.info().unwrap().current_bytes, 0);
    }
    let final_rmm = resource.rmm_info().unwrap();
    assert_eq!(final_rmm.allocation_calls, 16);
    assert_eq!(final_rmm.deallocation_calls, 16);
    assert_eq!(final_rmm.allocation_failures, 0);
    assert!(final_rmm.current_pool_size_bytes <= final_rmm.maximum_pool_size_bytes);
    resource.close().unwrap();
    assert_eq!(unsafe { cudaStreamDestroy(stream) }, 0);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run the GPU validation lane"]
fn event_record_failure_quarantines_free_and_rejected_cleanup() {
    let _reset = EventFailureReset;
    let set_device = unsafe { cudaSetDevice(0) };
    if set_device == 100 {
        eprintln!("CUDA runtime reports no visible device; runtime case skipped");
        return;
    }
    assert_eq!(set_device, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0);

    let pool_options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::CudaAsyncPool,
            Residency::CudaDevice,
            context as usize,
            0,
            256,
            1024,
            1,
        )
    }
    .unwrap();
    let mut pool = MemoryResource::cuda_async_pool(pool_options).unwrap();
    let pointer = pool.allocate(1024, 256, stream as usize).unwrap();
    unsafe { cugeo_raster_memory_resource_test_inject_event_record_failures(1) };
    assert!(matches!(
        unsafe { pool.free(pointer, 1024, 256, stream as usize) },
        Err(Error::Cuda(_))
    ));
    assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
    let quarantined = pool.info().unwrap();
    assert_eq!(quarantined.current_bytes, 1024);
    assert_eq!(quarantined.freed_bytes, 0);
    assert_eq!(quarantined.pending_free_count, 1);
    assert_eq!(quarantined.live_allocation_count, 1);
    assert_eq!(quarantined.successful_frees, 1);
    assert_eq!(quarantined.free_failures, 1);
    assert_eq!(quarantined.tracker_failures, 1);
    assert!(matches!(
        pool.allocate(1024, 256, stream as usize),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(pool.info().unwrap().current_bytes, 1024);
    assert!(matches!(pool.close(), Err(Error::Buffer(_))));
    assert_eq!(unsafe { cudaStreamDestroy(stream) }, 0);
    drop(pool);
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0);

    let mut owner = CallbackOwner {
        retains: AtomicUsize::new(0),
        releases: AtomicUsize::new(0),
        allocations: AtomicUsize::new(0),
        frees: AtomicUsize::new(0),
    };
    let callback_options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::Callback,
            Residency::CudaDevice,
            context as usize,
            0,
            256,
            1024,
            1,
        )
    }
    .unwrap();
    let callback_owner = (&mut owner as *mut CallbackOwner).cast::<c_void>();
    let callback_resource = unsafe {
        MemoryResource::callbacks(
            callback_options,
            MemoryCallbacks {
                owner: callback_owner,
                retain: callback_retain,
                release: callback_release,
                allocate: callback_allocate_then_reject,
                free: callback_free,
            },
        )
        .unwrap()
    };
    unsafe { cugeo_raster_memory_resource_test_inject_event_record_failures(1) };
    assert!(matches!(
        callback_resource.allocate(1024, 256, stream as usize),
        Err(Error::Internal(_))
    ));
    assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
    let rejected = callback_resource.info().unwrap();
    assert_eq!(rejected.current_bytes, 1024);
    assert_eq!(rejected.freed_bytes, 0);
    assert_eq!(rejected.pending_free_count, 1);
    assert_eq!(rejected.live_allocation_count, 1);
    assert_eq!(rejected.tracker_failures, 1);
    assert!(matches!(
        callback_resource.allocate(1024, 256, stream as usize),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(owner.allocations.load(AtomicOrdering::Relaxed), 1);
    assert_eq!(owner.frees.load(AtomicOrdering::Relaxed), 1);
    drop(callback_resource);
    assert_eq!(owner.retains.load(AtomicOrdering::Relaxed), 1);
    assert_eq!(owner.releases.load(AtomicOrdering::Relaxed), 1);
    assert_eq!(owner.frees.load(AtomicOrdering::Relaxed), 1);
    let mut allocation_failure = MemoryResource::cuda_async_pool(pool_options).unwrap();
    unsafe { cugeo_raster_memory_resource_test_inject_event_record_failures(1) };
    assert!(matches!(
        allocation_failure.allocate(1024, 256, stream as usize),
        Err(Error::Cuda(_))
    ));
    assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
    let rolled_back = allocation_failure.info().unwrap();
    assert_eq!(
        (rolled_back.current_bytes, rolled_back.live_allocation_count),
        (0, 0)
    );
    assert_eq!(
        (
            rolled_back.allocation_failures,
            rolled_back.successful_allocations
        ),
        (1, 0)
    );
    allocation_failure.close().unwrap();
    assert_eq!(unsafe { cudaStreamDestroy(stream) }, 0);
    teardown_batches_active_frees_with_prior_pending_and_quarantine();
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run the GPU validation lane"]
fn pinned_host_memory_is_mapped_for_the_device_or_refused() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0);
    let options = |kind| {
        unsafe {
            MemoryResourceOptions::new(
                kind,
                Residency::PinnedHost,
                context as usize,
                0,
                64,
                1 << 20,
                4,
            )
        }
        .unwrap()
    };

    let mut host_pools_supported = 0;
    assert_eq!(
        unsafe {
            cudaDeviceGetAttribute(
                &mut host_pools_supported,
                CUDA_DEV_ATTR_HOST_MEMORY_POOLS_SUPPORTED,
                0,
            )
        },
        0
    );
    let pool = MemoryResource::cuda_async_pool(options(MemoryResourceKind::CudaAsyncPool));
    if host_pools_supported == 0 {
        assert!(
            matches!(pool, Err(Error::Unsupported(_))),
            "a device without host memory pools must refuse a pinned-host pool"
        );
    } else {
        let pool = pool.unwrap();
        let pointer = pool.allocate(4096, 64, stream as usize).unwrap();
        let mut attributes = PointerAttributes {
            memory_type: 0,
            device: -1,
            device_pointer: ptr::null_mut(),
            host_pointer: ptr::null_mut(),
        };
        assert_eq!(
            unsafe { cudaPointerGetAttributes(&mut attributes, pointer) },
            0
        );
        assert_eq!(
            attributes.memory_type, 1,
            "pool memory is not pinned host memory"
        );
        assert_eq!(
            attributes.device_pointer, pointer,
            "pool memory is not mapped for the device"
        );
        unsafe { pool.free(pointer, 4096, 64, stream as usize) }.unwrap();
        drop(pool);
    }

    let mut owner = CallbackOwner {
        retains: AtomicUsize::new(0),
        releases: AtomicUsize::new(0),
        allocations: AtomicUsize::new(0),
        frees: AtomicUsize::new(0),
    };
    let pageable = unsafe {
        MemoryResource::callbacks(
            options(MemoryResourceKind::Callback),
            MemoryCallbacks {
                owner: (&mut owner as *mut CallbackOwner).cast(),
                retain: callback_retain,
                release: callback_release,
                allocate: pageable_allocate,
                free: pageable_free,
            },
        )
    }
    .unwrap();
    assert!(matches!(
        pageable.allocate(4096, 64, stream as usize),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
    let info = pageable.info().unwrap();
    assert_eq!(
        (info.allocation_failures, info.successful_allocations),
        (1, 0)
    );
    assert_eq!((info.current_bytes, info.live_allocation_count), (0, 0));
    drop(pageable);
    assert_eq!(owner.allocations.load(AtomicOrdering::Relaxed), 1);
    assert_eq!(owner.frees.load(AtomicOrdering::Relaxed), 1);
    assert_eq!(unsafe { cudaStreamDestroy(stream) }, 0);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run the GPU validation lane"]
fn construction_rejects_context_drift_with_a_known_live_stream() {
    let set_device = unsafe { cudaSetDevice(0) };
    if set_device == 100 {
        eprintln!("CUDA runtime reports no visible device; runtime case skipped");
        return;
    }
    assert_eq!(set_device, 0);
    let mut primary_context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut primary_context) }, 0);
    assert!(!primary_context.is_null());

    let mut foreign_context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxCreate(&mut foreign_context, 0, 0) }, 0);
    assert!(!foreign_context.is_null());
    let mut foreign_stream = ptr::null_mut();
    assert_eq!(unsafe { cuStreamCreate(&mut foreign_stream, 1) }, 0);
    let foreign_options = unsafe {
        // SAFETY: the driver stream remains live in `foreign_context`
        // through this test, and that exact context/device are current
        // while the raw options are constructed.
        MemoryResourceOptions::new(
            MemoryResourceKind::CudaAsyncPool,
            Residency::CudaDevice,
            foreign_context as usize,
            0,
            256,
            1024,
            1,
        )
    }
    .unwrap();
    assert_eq!(unsafe { cuCtxSetCurrent(primary_context) }, 0);
    // Resource construction must reject current-context drift before any
    // operation consumes the still-live foreign stream.
    assert!(matches!(
        MemoryResource::cuda_async_pool(foreign_options),
        Err(Error::CudaUnavailable(_))
    ));
    assert_eq!(unsafe { cuCtxSetCurrent(foreign_context) }, 0);
    assert_eq!(unsafe { cuStreamDestroy(foreign_stream) }, 0);
    assert_eq!(unsafe { cuCtxDestroy(foreign_context) }, 0);
    assert_eq!(unsafe { cuCtxSetCurrent(primary_context) }, 0);
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn device_allocate(
    _owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    bytes: usize,
    _alignment: usize,
    stream: usize,
    output: *mut *mut c_void,
) -> u32 {
    unsafe { cudaMallocAsync(output, bytes, stream as *mut c_void) as u32 }
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn wait_for_gate(data: *mut c_void) {
    let gate = unsafe { &*data.cast::<std::sync::atomic::AtomicBool>() };
    while !gate.load(AtomicOrdering::Acquire) {
        std::thread::yield_now();
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run the GPU validation lane"]
fn operation_streams_preserve_allocation_list_charges_and_completed_event_ownership() {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    let mut kinds = vec![
        MemoryResourceKind::CudaAsyncPool,
        MemoryResourceKind::Preallocated,
        MemoryResourceKind::Callback,
    ];
    #[cfg(feature = "rmm")]
    kinds.push(MemoryResourceKind::Callback);
    for (index, kind) in kinds.drain(..).enumerate() {
        let mut a = ptr::null_mut();
        let mut b = ptr::null_mut();
        assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut a, 1) }, 0);
        assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut b, 1) }, 0);
        let options = unsafe {
            MemoryResourceOptions::new(
                kind,
                Residency::CudaDevice,
                context as usize,
                0,
                256,
                1024,
                2,
            )
        }
        .unwrap();
        let mut owner = CallbackOwner {
            retains: AtomicUsize::new(0),
            releases: AtomicUsize::new(0),
            allocations: AtomicUsize::new(0),
            frees: AtomicUsize::new(0),
        };
        let owner_ptr = (&mut owner as *mut CallbackOwner).cast();
        let mut backing = ptr::null_mut();
        let mut resource = match kind {
            MemoryResourceKind::CudaAsyncPool => MemoryResource::cuda_async_pool(options).unwrap(),
            MemoryResourceKind::Preallocated => {
                assert_eq!(unsafe { cudaMalloc(&mut backing, 1024) }, 0);
                unsafe {
                    MemoryResource::preallocated(
                        options,
                        PreallocatedMemory {
                            data: backing,
                            extent_bytes: 1024,
                            allocation_alignment: 256,
                            owner: owner_ptr,
                            retain: callback_retain,
                            release: callback_release,
                        },
                    )
                }
                .unwrap()
            }
            MemoryResourceKind::Callback => {
                #[cfg(feature = "rmm")]
                if index == 3 {
                    MemoryResource::rmm(
                        options,
                        RmmResourceOptions {
                            initial_pool_size_bytes: 256,
                        },
                    )
                    .unwrap()
                } else {
                    unsafe {
                        MemoryResource::callbacks(
                            options,
                            MemoryCallbacks {
                                owner: owner_ptr,
                                retain: callback_retain,
                                release: callback_release,
                                allocate: device_allocate,
                                free: callback_free,
                            },
                        )
                    }
                    .unwrap()
                }
                #[cfg(not(feature = "rmm"))]
                unsafe {
                    MemoryResource::callbacks(
                        options,
                        MemoryCallbacks {
                            owner: owner_ptr,
                            retain: callback_retain,
                            release: callback_release,
                            allocate: device_allocate,
                            free: callback_free,
                        },
                    )
                }
                .unwrap()
            }
        };
        let _ = index;
        // docs/memory-resources.md defines exact requested bytes, independent
        // of allocator rounding. Compute the oracle from the allocation list.
        let sizes = [512, 512];
        let mut allocations = Vec::new();
        for (bytes, stream) in sizes.into_iter().zip([a, b]) {
            allocations.push((
                resource.allocate(bytes, 256, stream as usize).unwrap(),
                bytes,
            ));
        }
        let expected: usize = allocations.iter().map(|(_, bytes)| bytes).sum();
        assert_eq!(resource.info().unwrap().current_bytes, expected as u64);
        assert!(matches!(
            resource.allocate(1, 1, 0),
            Err(Error::ResourceLimit(_))
        ));
        let gate = Arc::new(AtomicBool::new(false));
        let watchdog_gate = gate.clone();
        let (stop, stopped) = std::sync::mpsc::channel();
        let watchdog = std::thread::spawn(move || {
            if stopped
                .recv_timeout(std::time::Duration::from_secs(30))
                .is_err()
            {
                watchdog_gate.store(true, AtomicOrdering::Release);
                false
            } else {
                true
            }
        });
        assert_eq!(
            unsafe { cudaLaunchHostFunc(a, wait_for_gate, Arc::as_ptr(&gate).cast_mut().cast()) },
            0
        );
        assert_eq!(
            unsafe { cudaMemsetAsync(allocations[0].0, 0x4b, allocations[0].1, a) },
            0
        );
        let mut last_use = ptr::null_mut();
        assert_eq!(unsafe { cudaEventCreateWithFlags(&mut last_use, 2) }, 0);
        assert_eq!(unsafe { cudaEventRecord(last_use, a) }, 0);
        assert_eq!(unsafe { cudaStreamWaitEvent(b, last_use, 0) }, 0);
        let frees: Vec<_> = allocations
            .iter()
            .map(|(p, n)| unsafe { resource.free(*p, *n, 256, b as usize) })
            .collect();
        let pending = resource.info();
        let rejected = resource.allocate(1, 1, 0);
        gate.store(true, AtomicOrdering::Release);
        stop.send(()).unwrap();
        assert!(
            watchdog.join().unwrap(),
            "free or accounting blocked on unfinished work"
        );
        for result in frees {
            result.unwrap();
        }
        let pending = pending.unwrap();
        assert_eq!(pending.current_bytes, expected as u64);
        assert_eq!(pending.pending_free_count, allocations.len() as u64);
        assert!(matches!(rejected, Err(Error::ResourceLimit(_))));
        assert_eq!(unsafe { cudaStreamSynchronize(b) }, 0);
        assert_eq!(unsafe { cudaEventDestroy(last_use) }, 0);
        let mut expected_freed = expected;
        if kind == MemoryResourceKind::Preallocated {
            gate.store(false, AtomicOrdering::Release);
            assert_eq!(
                unsafe {
                    cudaLaunchHostFunc(a, wait_for_gate, Arc::as_ptr(&gate).cast_mut().cast())
                },
                0
            );
            let pointer = resource.allocate(1024, 256, a as usize).unwrap();
            let freed = unsafe { resource.free(pointer, 1024, 256, b as usize) };
            let pending = resource.info();
            gate.store(true, AtomicOrdering::Release);
            freed.unwrap();
            let pending = pending.unwrap();
            assert_eq!(
                pending.current_bytes, 1024,
                "free must depend on the allocation's readiness event"
            );
            assert_eq!(unsafe { cudaStreamSynchronize(b) }, 0);
            expected_freed += 1024;
        }
        assert_eq!(unsafe { cudaStreamDestroy(a) }, 0);
        assert_eq!(unsafe { cudaStreamDestroy(b) }, 0);
        let drained = resource.info().unwrap();
        assert_eq!(drained.current_bytes, 0);
        assert_eq!(drained.freed_bytes, expected_freed as u64);
        assert_eq!(drained.creator_pid, u64::from(std::process::id()));
        // A finite non-moving RMM pool need not satisfy a larger contiguous
        // request after fragmentation, even when its logical charge is zero.
        let default_bytes = if index == 3 { 512 } else { 1024 };
        let p = resource.allocate(default_bytes, 256, 0).unwrap();
        unsafe { resource.free(p, default_bytes, 256, 0) }.unwrap();
        assert_eq!(unsafe { cudaStreamSynchronize(ptr::null_mut()) }, 0);
        let records: Vec<_> = (0..2)
            .map(|_| resource.allocate(1, 1, 0).unwrap())
            .collect();
        assert!(matches!(
            resource.allocate(1, 1, 0),
            Err(Error::ResourceLimit(_))
        ));
        assert_eq!(resource.info().unwrap().current_bytes, records.len() as u64);
        for pointer in records {
            unsafe { resource.free(pointer, 1, 1, 0) }.unwrap();
        }
        assert_eq!(unsafe { cudaStreamSynchronize(ptr::null_mut()) }, 0);
        resource.close().unwrap();
        if !backing.is_null() {
            assert_eq!(unsafe { cudaFree(backing) }, 0);
        }
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn initialize_pinned(data: *mut c_void) {
    unsafe { std::ptr::write_bytes(data, 0x57, 1024) };
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn pinned_allocate(
    _owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    bytes: usize,
    _alignment: usize,
    stream: usize,
    output: *mut *mut c_void,
) -> u32 {
    let status = unsafe { cudaHostAlloc(output, bytes, 2) };
    if status != 0 {
        return if status == 2 { 8 } else { 6 };
    }
    unsafe { cudaLaunchHostFunc(stream as *mut c_void, initialize_pinned, *output) as u32 }
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn pinned_free(
    _owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    pointer: *mut c_void,
    _bytes: usize,
    _alignment: usize,
    stream: usize,
) -> u32 {
    let status = unsafe { cudaStreamSynchronize(stream as *mut c_void) };
    if status != 0 {
        return 6;
    }
    unsafe { cudaFreeHost(pointer) as u32 }
}

#[cfg(feature = "cuda")]
struct PidProbeOwner {
    native: *mut c_void,
    observed: bool,
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn probe_owner(_owner: *mut c_void) {}

#[cfg(feature = "cuda")]
unsafe extern "C" fn pid_probe_allocate(
    owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    _bytes: usize,
    _alignment: usize,
    _stream: usize,
    output: *mut *mut c_void,
) -> u32 {
    let probe = unsafe { &mut *owner.cast::<PidProbeOwner>() };
    unsafe { *output = ptr::null_mut() };
    let mut current = ptr::null_mut();
    let mut info = super::native_resource::NativeMemoryResourceStats::default();
    if unsafe { cuCtxGetCurrent(&mut current) } != 0
        || unsafe { cuCtxSetCurrent(ptr::null_mut()) } != 0
    {
        return 6;
    }
    unsafe { alarm(3) };
    let context_status = unsafe {
        super::native_resource::cugeo_raster_memory_resource_get_info_impl(probe.native, &mut info)
    };
    unsafe { alarm(0) };
    if unsafe { cuCtxSetCurrent(current) } != 0 {
        return 6;
    }
    // The native resource lock is held across this callback. A fork inherits
    // that locked mutex; PID rejection must occur before trying to acquire it.
    let pid = unsafe { fork() };
    if pid == 0 {
        unsafe { alarm(3) };
        let mut info = super::native_resource::NativeMemoryResourceStats::default();
        let status = unsafe {
            super::native_resource::cugeo_raster_memory_resource_get_info_impl(
                probe.native,
                &mut info,
            )
        };
        unsafe { _exit(if status == 1 { 0 } else { 1 }) };
    }
    let mut status = -1;
    probe.observed = context_status == 3
        && pid > 0
        && unsafe { waitpid(pid, &mut status, 0) } == pid
        && status == 0;
    8
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run the GPU validation lane"]
fn pinned_callback_is_host_ready_and_native_pid_cannot_be_adopted() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    let options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::Callback,
            Residency::PinnedHost,
            context as usize,
            0,
            64,
            1024,
            1,
        )
    }
    .unwrap();
    let mut owner = CallbackOwner {
        retains: AtomicUsize::new(0),
        releases: AtomicUsize::new(0),
        allocations: AtomicUsize::new(0),
        frees: AtomicUsize::new(0),
    };
    let mut resource = unsafe {
        MemoryResource::callbacks(
            options,
            MemoryCallbacks {
                owner: (&mut owner as *mut CallbackOwner).cast(),
                retain: callback_retain,
                release: callback_release,
                allocate: pinned_allocate,
                free: pinned_free,
            },
        )
    }
    .unwrap();
    let pointer = resource.allocate(1024, 64, 0).unwrap();
    // The allocator enqueues initialization. A GPU dependency alone cannot
    // protect CPU reads or writes after allocation returns.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), 1024) },
        &[0x57; 1024]
    );
    unsafe { std::ptr::write_bytes(pointer, 0xa3, 1024) };
    assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
    assert!(matches!(
        resource.allocate(1, 1, usize::MAX),
        Err(Error::CudaUnavailable(_))
    ));
    assert!(matches!(
        unsafe { resource.free(pointer, 1024, 64, usize::MAX) },
        Err(Error::CudaUnavailable(_))
    ));
    assert_eq!(unsafe { cuCtxSetCurrent(context) }, 0);
    let pid = unsafe { fork() };
    assert!(pid >= 0);
    if pid == 0 {
        let rejected = matches!(resource.info(), Err(Error::InvalidArgument(_)))
            && matches!(
                resource.allocate(1, 1, usize::MAX),
                Err(Error::InvalidArgument(_))
            )
            && matches!(
                unsafe { resource.free(pointer, 1024, 64, usize::MAX) },
                Err(Error::InvalidArgument(_))
            )
            && matches!(resource.close(), Err(Error::InvalidArgument(_)));
        unsafe { _exit(if rejected { 0 } else { 1 }) };
    }
    let mut status = -1;
    assert_eq!(unsafe { waitpid(pid, &mut status, 0) }, pid);
    assert_eq!(status, 0);
    unsafe { resource.free(pointer, 1024, 64, 0) }.unwrap();
    assert_eq!(unsafe { cudaStreamSynchronize(ptr::null_mut()) }, 0);
    resource.close().unwrap();
    assert_eq!(owner.releases.load(AtomicOrdering::Relaxed), 1);

    let device_options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::Callback,
            Residency::CudaDevice,
            context as usize,
            0,
            256,
            1024,
            1,
        )
    }
    .unwrap();
    let mut probe = PidProbeOwner {
        native: ptr::null_mut(),
        observed: false,
    };
    let mut resource = unsafe {
        MemoryResource::callbacks(
            device_options,
            MemoryCallbacks {
                owner: (&mut probe as *mut PidProbeOwner).cast(),
                retain: probe_owner,
                release: probe_owner,
                allocate: pid_probe_allocate,
                free: callback_free,
            },
        )
    }
    .unwrap();
    probe.native = resource.native_handle();
    assert!(matches!(
        resource.allocate(1, 1, 0),
        Err(Error::ResourceLimit(_))
    ));
    assert!(
        probe.observed,
        "native creator PID must be checked before its inherited locked mutex or CUDA"
    );
    resource.close().unwrap();
}

#[cfg(feature = "cuda")]
struct ReadinessProvider {
    backing: usize,
    stream: usize,
    mode: u8,
    next: AtomicUsize,
    entered: std::sync::mpsc::Sender<()>,
    reject_free: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn readiness_allocate(
    owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    bytes: usize,
    _alignment: usize,
    stream: usize,
    output: *mut *mut c_void,
) -> u32 {
    let provider = unsafe { &*owner.cast::<ReadinessProvider>() };
    let slot = provider.next.fetch_add(1, AtomicOrdering::Relaxed);
    if bytes != 1024 || slot >= 2 {
        return 8;
    }
    let pointer = (provider.backing + slot * bytes) as *mut c_void;
    unsafe { *output = pointer };
    if stream == provider.stream && provider.mode != 2 {
        if provider.mode == 0 {
            let status =
                unsafe { cudaLaunchHostFunc(stream as *mut c_void, initialize_pinned, pointer) };
            if status != 0 {
                return 6;
            }
        }
        let _ = provider.entered.send(());
        if provider.mode >= 3 {
            return 6;
        }
    }
    0
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn readiness_free(
    owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    _pointer: *mut c_void,
    _bytes: usize,
    _alignment: usize,
    stream: usize,
) -> u32 {
    let provider = unsafe { &*owner.cast::<ReadinessProvider>() };
    if stream == provider.stream && provider.mode == 2 {
        let _ = provider.entered.send(());
    }
    if stream == provider.stream && provider.reject_free.swap(false, AtomicOrdering::Relaxed) {
        return 6;
    }
    0
}

#[cfg(feature = "cuda")]
struct ReadinessGate {
    gate: std::sync::Arc<std::sync::atomic::AtomicBool>,
    stop: std::sync::mpsc::Sender<()>,
    watchdog: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "cuda")]
impl ReadinessGate {
    fn new(stream: *mut c_void) -> Self {
        use std::sync::{atomic::AtomicBool, mpsc, Arc};
        let gate = Arc::new(AtomicBool::new(false));
        let release = gate.clone();
        let (stop, stopped) = mpsc::channel();
        let watchdog = std::thread::spawn(move || {
            let _ = stopped.recv_timeout(std::time::Duration::from_secs(30));
            release.store(true, AtomicOrdering::Release);
        });
        let guard = Self {
            gate,
            stop,
            watchdog: Some(watchdog),
        };
        assert_eq!(
            unsafe {
                cudaLaunchHostFunc(
                    stream,
                    wait_for_gate,
                    std::sync::Arc::as_ptr(&guard.gate).cast_mut().cast(),
                )
            },
            0
        );
        guard
    }

    fn release(&self) {
        self.gate.store(true, AtomicOrdering::Release);
        let _ = self.stop.send(());
    }
}

#[cfg(feature = "cuda")]
impl Drop for ReadinessGate {
    fn drop(&mut self) {
        self.release();
        if let Some(watchdog) = self.watchdog.take() {
            let _ = watchdog.join();
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run the GPU validation lane"]
fn pinned_readiness_and_failure_drains_allow_independent_resource_progress() {
    let _reset = EventFailureReset;
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    // The callback boundary supplies storage before the gated interval, so
    // inherently blocking CUDA backing allocation cannot confound progress.
    for mode in 0..5 {
        let mut a = ptr::null_mut();
        let mut b = ptr::null_mut();
        let mut backing = ptr::null_mut();
        assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut a, 1) }, 0);
        assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut b, 1) }, 0);
        assert_eq!(unsafe { cudaHostAlloc(&mut backing, 2048, 2) }, 0);
        unsafe { ptr::write_bytes(backing, 0xa3, 2048) };
        let (entered, observed) = std::sync::mpsc::channel();
        let mut provider = ReadinessProvider {
            backing: backing as usize,
            stream: a as usize,
            mode,
            next: AtomicUsize::new(0),
            entered,
            reject_free: std::sync::atomic::AtomicBool::new(mode == 4),
        };
        let options = unsafe {
            MemoryResourceOptions::new(
                MemoryResourceKind::Callback,
                Residency::PinnedHost,
                context as usize,
                0,
                64,
                2048,
                2,
            )
        }
        .unwrap();
        let resource = unsafe {
            MemoryResource::callbacks(
                options,
                MemoryCallbacks {
                    owner: (&mut provider as *mut ReadinessProvider).cast(),
                    retain: probe_owner,
                    release: probe_owner,
                    allocate: readiness_allocate,
                    free: readiness_free,
                },
            )
        }
        .unwrap();
        let active = if mode == 2 {
            resource.allocate(1024, 64, a as usize).unwrap() as usize
        } else {
            0
        };
        let gate = ReadinessGate::new(a);
        if (1..=3).contains(&mode) {
            unsafe { cugeo_raster_memory_resource_test_inject_event_record_failures(1) };
        }
        let context_value = context as usize;
        let a_value = a as usize;
        let result = std::thread::scope(|scope| {
            let resource = &resource;
            let finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let finished_ref = finished.clone();
            let worker = scope.spawn(move || {
                assert_eq!(unsafe { cuCtxSetCurrent(context_value as *mut c_void) }, 0);
                let result = if mode == 2 {
                    unsafe { resource.free(active as *mut c_void, 1024, 64, a_value) }.map(|()| 0)
                } else {
                    resource.allocate(1024, 64, a_value).map(|p| p as usize)
                };
                finished_ref.store(true, AtomicOrdering::Release);
                result
            });
            observed
                .recv_timeout(std::time::Duration::from_secs(30))
                .unwrap();
            // The documented exact ledger includes the in-flight A request.
            // Neither info nor a B allocation/free needs A's readiness.
            let info = resource.info();
            let close = unsafe {
                super::native_resource::cugeo_raster_memory_resource_close_impl(
                    resource.native_handle(),
                )
            };
            let independent = resource.allocate(1024, 64, b as usize).and_then(|p| {
                unsafe { ptr::write_bytes(p, 0xc4, 1024) };
                let bytes_ok =
                    unsafe { std::slice::from_raw_parts(p.cast::<u8>(), 1024) } == [0xc4; 1024];
                unsafe { resource.free(p, 1024, 64, b as usize) }?;
                Ok(bytes_ok)
            });
            let after_b = resource.info();
            let before_release =
                !gate.gate.load(AtomicOrdering::Acquire) && !finished.load(AtomicOrdering::Acquire);
            gate.release();
            (
                info,
                close,
                independent,
                after_b,
                before_release,
                worker.join().unwrap(),
            )
        });
        assert_eq!(unsafe { cudaStreamSynchronize(a) }, 0);
        assert_eq!(unsafe { cudaStreamSynchronize(b) }, 0);
        let (info, close, independent, after_b, before_release, allocation) = result;
        assert!(
            before_release,
            "mode {mode}: resource progress required releasing A"
        );
        let info = info.unwrap();
        assert_eq!(info.current_bytes, 1024, "mode {mode}");
        let completed_before_a = u64::from(mode == 2);
        // docs/memory-resources.md defines exact allocation accounting.
        // An allocation waiting for readiness reserves bytes without a success.
        assert_eq!(
            (
                info.allocation_requests,
                info.successful_allocations,
                info.allocation_failures
            ),
            (1, completed_before_a, 0),
            "mode {mode}: before B"
        );
        let after_b = after_b.unwrap();
        assert_eq!(
            (
                after_b.allocation_requests,
                after_b.successful_allocations,
                after_b.allocation_failures
            ),
            (2, completed_before_a + 1, 0),
            "mode {mode}: B completed while A waits"
        );
        let after_a = resource.info().unwrap();
        let a_succeeded = u64::from(mode == 0 || mode == 2);
        assert_eq!(
            (
                after_a.allocation_requests,
                after_a.successful_allocations,
                after_a.allocation_failures
            ),
            (2, a_succeeded + 1, 1 - a_succeeded),
            "mode {mode}: after A"
        );
        assert_eq!(close, 2, "in-flight storage must prevent close");
        assert!(independent.unwrap());
        if mode == 0 {
            let pointer = allocation.unwrap() as *mut c_void;
            assert_eq!(
                unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), 1024) },
                &[0x57; 1024]
            );
            unsafe { resource.free(pointer, 1024, 64, b as usize) }.unwrap();
        } else if mode <= 2 {
            assert!(matches!(allocation, Err(Error::Cuda(_))));
        } else {
            assert!(matches!(allocation, Err(Error::Internal(_))));
        }
        assert_eq!(unsafe { cudaStreamSynchronize(b) }, 0);
        let expected_retained = if mode >= 2 { 1024 } else { 0 };
        assert_eq!(resource.info().unwrap().current_bytes, expected_retained);
        drop(resource);
        assert_eq!(unsafe { cudaStreamDestroy(a) }, 0);
        assert_eq!(unsafe { cudaStreamDestroy(b) }, 0);
        assert_eq!(unsafe { cudaFreeHost(backing) }, 0);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run the GPU validation lane"]
fn pinned_preallocated_reuse_is_host_ready_without_draining_operation_stream() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    let mut a = ptr::null_mut();
    let mut b = ptr::null_mut();
    let mut backing = ptr::null_mut();
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut a, 1) }, 0);
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut b, 1) }, 0);
    assert_eq!(unsafe { cudaHostAlloc(&mut backing, 1024, 2) }, 0);
    unsafe { ptr::write_bytes(backing, 0x57, 1024) };
    let options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::Preallocated,
            Residency::PinnedHost,
            context as usize,
            0,
            64,
            1024,
            1,
        )
    }
    .unwrap();
    let mut resource = unsafe {
        MemoryResource::preallocated(
            options,
            PreallocatedMemory {
                data: backing,
                extent_bytes: 1024,
                allocation_alignment: 64,
                owner: backing,
                retain: probe_owner,
                release: probe_owner,
            },
        )
    }
    .unwrap();
    let pointer = resource.allocate(1024, 64, b as usize).unwrap();
    unsafe { resource.free(pointer, 1024, 64, b as usize) }.unwrap();
    assert_eq!(unsafe { cudaStreamSynchronize(b) }, 0);
    let gate = ReadinessGate::new(a);
    let allocation = resource.allocate(1024, 64, a as usize);
    let before_release = !gate.gate.load(AtomicOrdering::Acquire);
    let result = allocation.and_then(|p| {
        let bytes_ok = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), 1024) } == [0x57; 1024];
        unsafe { resource.free(p, 1024, 64, b as usize) }?;
        Ok(bytes_ok)
    });
    let pending = resource.info();
    gate.release();
    assert_eq!(unsafe { cudaStreamSynchronize(b) }, 0);
    assert!(
        before_release,
        "ready preallocated storage drained unrelated work"
    );
    assert!(result.unwrap());
    assert_eq!(pending.unwrap().current_bytes, 1024);
    assert_eq!(resource.info().unwrap().current_bytes, 0);
    resource.close().unwrap();
    assert_eq!(unsafe { cudaStreamDestroy(a) }, 0);
    assert_eq!(unsafe { cudaStreamDestroy(b) }, 0);
    assert_eq!(unsafe { cudaFreeHost(backing) }, 0);
}

#[cfg(feature = "cuda")]
struct TeardownBlock {
    pointer: usize,
    submitted: std::sync::atomic::AtomicBool,
    completed: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "cuda")]
struct TeardownProvider {
    blocks: [TeardownBlock; 6],
    next: AtomicUsize,
    retains: AtomicUsize,
    releases: AtomicUsize,
    released_complete: std::sync::atomic::AtomicBool,
    teardown_frees: AtomicUsize,
    batched: std::sync::atomic::AtomicBool,
    gate: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    queued: std::sync::mpsc::Sender<()>,
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn teardown_retain(owner: *mut c_void) {
    unsafe { &*owner.cast::<TeardownProvider>() }
        .retains
        .fetch_add(1, AtomicOrdering::Relaxed);
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn teardown_release(owner: *mut c_void) {
    let owner = unsafe { &*owner.cast::<TeardownProvider>() };
    owner.released_complete.store(
        owner
            .blocks
            .iter()
            .all(|b| b.completed.load(AtomicOrdering::Acquire)),
        AtomicOrdering::Release,
    );
    owner.releases.fetch_add(1, AtomicOrdering::Relaxed);
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn teardown_complete(data: *mut c_void) {
    let block = unsafe { &*data.cast::<TeardownBlock>() };
    unsafe { ptr::write_bytes(block.pointer as *mut u8, 0x6d, 1024) };
    block.completed.store(true, AtomicOrdering::Release);
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn teardown_allocate(
    owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    bytes: usize,
    _alignment: usize,
    _stream: usize,
    output: *mut *mut c_void,
) -> u32 {
    let owner = unsafe { &*owner.cast::<TeardownProvider>() };
    let index = owner.next.fetch_add(1, AtomicOrdering::Relaxed);
    if bytes != 1024 || index >= owner.blocks.len() {
        return 8;
    }
    unsafe { *output = owner.blocks[index].pointer as *mut c_void };
    0
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn teardown_free(
    owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    pointer: *mut c_void,
    bytes: usize,
    _alignment: usize,
    stream: usize,
) -> u32 {
    let owner = unsafe { &*owner.cast::<TeardownProvider>() };
    let Some(block) = owner.blocks.iter().find(|b| b.pointer == pointer as usize) else {
        return 1;
    };
    if bytes != 1024 || block.submitted.swap(true, AtomicOrdering::AcqRel) {
        return 1;
    }
    let status = unsafe {
        cudaLaunchHostFunc(
            stream as *mut c_void,
            teardown_complete,
            (block as *const TeardownBlock).cast_mut().cast(),
        )
    };
    if status != 0 {
        return 6;
    }
    if stream == 0 && owner.teardown_frees.fetch_add(1, AtomicOrdering::Relaxed) + 1 == 4 {
        owner.batched.store(
            owner
                .gate
                .as_ref()
                .is_some_and(|g| !g.load(AtomicOrdering::Acquire)),
            AtomicOrdering::Release,
        );
        let _ = owner.queued.send(());
    }
    0
}

#[cfg(feature = "cuda")]
fn teardown_batches_active_frees_with_prior_pending_and_quarantine() {
    use std::sync::atomic::AtomicBool;
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    let mut a = ptr::null_mut();
    let mut b = ptr::null_mut();
    let mut backing = ptr::null_mut();
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut a, 1) }, 0);
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut b, 1) }, 0);
    assert_eq!(unsafe { cudaHostAlloc(&mut backing, 6 * 1024, 2) }, 0);
    unsafe { ptr::write_bytes(backing, 0x11, 6 * 1024) };
    let (queued, received) = std::sync::mpsc::channel();
    let mut owner = TeardownProvider {
        blocks: std::array::from_fn(|i| TeardownBlock {
            pointer: backing as usize + i * 1024,
            submitted: AtomicBool::new(false),
            completed: AtomicBool::new(false),
        }),
        next: AtomicUsize::new(0),
        retains: AtomicUsize::new(0),
        releases: AtomicUsize::new(0),
        released_complete: AtomicBool::new(false),
        teardown_frees: AtomicUsize::new(0),
        batched: AtomicBool::new(false),
        gate: None,
        queued,
    };
    let options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::Callback,
            Residency::PinnedHost,
            context as usize,
            0,
            64,
            6 * 1024,
            6,
        )
    }
    .unwrap();
    let resource = unsafe {
        MemoryResource::callbacks(
            options,
            MemoryCallbacks {
                owner: (&mut owner as *mut TeardownProvider).cast(),
                retain: teardown_retain,
                release: teardown_release,
                allocate: teardown_allocate,
                free: teardown_free,
            },
        )
    }
    .unwrap();
    let allocations: Vec<_> = (0..6)
        .map(|i| {
            resource
                .allocate(1024, 64, if i % 2 == 0 { a } else { b } as usize)
                .unwrap()
        })
        .collect();
    assert_eq!(
        resource.info().unwrap().current_bytes,
        allocations.len() as u64 * 1024
    );
    unsafe { cugeo_raster_memory_resource_test_inject_event_record_failures(1) };
    assert!(matches!(
        unsafe { resource.free(allocations[0], 1024, 64, b as usize) },
        Err(Error::Cuda(_))
    ));
    unsafe { resource.free(allocations[1], 1024, 64, a as usize) }.unwrap();
    assert_eq!(unsafe { cudaStreamSynchronize(a) }, 0);
    assert_eq!(unsafe { cudaStreamDestroy(a) }, 0);
    assert_eq!(unsafe { cudaStreamDestroy(b) }, 0);
    let gate = ReadinessGate::new(ptr::null_mut());
    owner.gate = Some(gate.gate.clone());
    let release_gate = gate.gate.clone();
    let releaser = std::thread::spawn(move || {
        let _ = received.recv_timeout(std::time::Duration::from_secs(30));
        release_gate.store(true, AtomicOrdering::Release);
    });
    drop(resource);
    gate.release();
    releaser.join().unwrap();
    assert_eq!(unsafe { cudaStreamSynchronize(ptr::null_mut()) }, 0);
    // The retained-owner contract requires completion before its final release.
    // Four active allocations must be handed back before the teardown wait.
    assert!(owner.batched.load(AtomicOrdering::Acquire));
    assert_eq!(owner.teardown_frees.load(AtomicOrdering::Relaxed), 4);
    assert_eq!(owner.retains.load(AtomicOrdering::Relaxed), 1);
    assert_eq!(owner.releases.load(AtomicOrdering::Relaxed), 1);
    assert!(owner.released_complete.load(AtomicOrdering::Acquire));
    assert_eq!(
        unsafe { std::slice::from_raw_parts(backing.cast::<u8>(), 6 * 1024) },
        &[0x6d; 6 * 1024]
    );
    assert_eq!(unsafe { cudaFreeHost(backing) }, 0);
}
