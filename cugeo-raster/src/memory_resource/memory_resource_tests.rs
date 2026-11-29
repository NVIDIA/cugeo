// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cuda")]
extern "C" {
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: c_uint) -> c_int;
    fn cudaMallocAsync(pointer: *mut *mut c_void, bytes: usize, stream: *mut c_void) -> c_int;
    fn cudaFreeAsync(pointer: *mut c_void, stream: *mut c_void) -> c_int;
    fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
    fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
    fn cudaDeviceGetAttribute(value: *mut c_int, attribute: c_int, device: c_int) -> c_int;
    fn cudaMemsetAsync(
        pointer: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
    #[link_name = "cuCtxCreate_v2"]
    fn cuCtxCreate(context: *mut *mut c_void, flags: c_uint, device: c_int) -> c_int;
    fn cuCtxDestroy(context: *mut c_void) -> c_int;
    fn cuStreamCreate(stream: *mut *mut c_void, flags: c_uint) -> c_int;
    fn cuStreamDestroy(stream: *mut c_void) -> c_int;
    fn cugeo_raster_memory_resource_test_inject_event_record_failures(count: c_uint);
    fn cugeo_raster_memory_resource_test_inject_allocation_status(status: c_int);
    fn cudaPointerGetAttributes(
        attributes: *mut PointerAttributes,
        pointer: *const c_void,
    ) -> c_int;
    fn malloc(bytes: usize) -> *mut c_void;
    fn free(pointer: *mut c_void);
    fn cudaMalloc(output: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaHostAlloc(output: *mut *mut c_void, bytes: usize, flags: c_uint) -> c_int;
    fn cudaFreeHost(pointer: *mut c_void) -> c_int;
    fn cudaLaunchHostFunc(
        stream: *mut c_void,
        callback: unsafe extern "C" fn(*mut c_void),
        data: *mut c_void,
    ) -> c_int;
    fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: c_uint) -> c_int;
    fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: c_uint) -> c_int;
    fn cudaEventDestroy(event: *mut c_void) -> c_int;
    fn fork() -> c_int;
    fn waitpid(pid: c_int, status: *mut c_int, flags: c_int) -> c_int;
    fn _exit(status: c_int) -> !;
    fn alarm(seconds: c_uint) -> c_uint;
}

#[cfg(feature = "cuda")]
const CUDA_DEV_ATTR_HOST_MEMORY_POOLS_SUPPORTED: c_int = 144;

#[cfg(feature = "cuda")]
#[repr(C)]
struct PointerAttributes {
    memory_type: c_int,
    device: c_int,
    device_pointer: *mut c_void,
    host_pointer: *mut c_void,
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn pageable_allocate(
    owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    bytes: usize,
    _alignment: usize,
    _stream: usize,
    output: *mut *mut c_void,
) -> u32 {
    unsafe { &*owner.cast::<CallbackOwner>() }
        .allocations
        .fetch_add(1, AtomicOrdering::Relaxed);
    unsafe { *output = malloc(bytes) };
    0
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn pageable_free(
    owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    pointer: *mut c_void,
    _bytes: usize,
    _alignment: usize,
    _stream: usize,
) -> u32 {
    unsafe { &*owner.cast::<CallbackOwner>() }
        .frees
        .fetch_add(1, AtomicOrdering::Relaxed);
    unsafe { free(pointer) };
    0
}

#[cfg(feature = "cuda")]
struct CallbackOwner {
    retains: AtomicUsize,
    releases: AtomicUsize,
    allocations: AtomicUsize,
    frees: AtomicUsize,
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn callback_retain(owner: *mut c_void) {
    unsafe { &*owner.cast::<CallbackOwner>() }
        .retains
        .fetch_add(1, AtomicOrdering::Relaxed);
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn callback_release(owner: *mut c_void) {
    unsafe { &*owner.cast::<CallbackOwner>() }
        .releases
        .fetch_add(1, AtomicOrdering::Relaxed);
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn callback_allocate_then_reject(
    owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    bytes: usize,
    _alignment: usize,
    stream: usize,
    output: *mut *mut c_void,
) -> u32 {
    unsafe { &*owner.cast::<CallbackOwner>() }
        .allocations
        .fetch_add(1, AtomicOrdering::Relaxed);
    let status = unsafe { cudaMallocAsync(output, bytes, stream as *mut c_void) };
    if status == 0 {
        // Deliberately violate the callback contract by returning a live
        // pointer with failure.  The resource must clean it up safely.
        1
    } else {
        unsafe { *output = ptr::null_mut() };
        status as u32
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn callback_backing_capacity(
    owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    _bytes: usize,
    _alignment: usize,
    _stream: usize,
    output: *mut *mut c_void,
) -> u32 {
    unsafe { &*owner.cast::<CallbackOwner>() }
        .allocations
        .fetch_add(1, AtomicOrdering::Relaxed);
    unsafe { *output = ptr::null_mut() };
    8
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn callback_free(
    owner: *mut c_void,
    _context: usize,
    _device: i32,
    _residency: u32,
    pointer: *mut c_void,
    _bytes: usize,
    _alignment: usize,
    stream: usize,
) -> u32 {
    unsafe { &*owner.cast::<CallbackOwner>() }
        .frees
        .fetch_add(1, AtomicOrdering::Relaxed);
    unsafe { cudaFreeAsync(pointer, stream as *mut c_void) as u32 }
}

#[cfg(feature = "cuda")]
struct EventFailureReset;

#[cfg(feature = "cuda")]
impl Drop for EventFailureReset {
    fn drop(&mut self) {
        unsafe { cugeo_raster_memory_resource_test_inject_event_record_failures(0) };
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run the GPU validation lane"]
fn backing_allocation_status_preserves_resource_class_and_accounting() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let mut context = ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    let mut stream = ptr::null_mut();
    assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0);
    for residency in [Residency::CudaDevice, Residency::PinnedHost] {
        let options = unsafe {
            MemoryResourceOptions::new(
                MemoryResourceKind::CudaAsyncPool,
                residency,
                context as usize,
                0,
                256,
                1024,
                1,
            )
        }
        .unwrap();
        let mut resource = MemoryResource::cuda_async_pool(options).unwrap();
        unsafe { cugeo_raster_memory_resource_test_inject_allocation_status(2) };
        if residency == Residency::CudaDevice {
            let peer = resource.clone();
            let peer_stream = stream as usize;
            std::thread::spawn(move || {
                assert_eq!(unsafe { cudaSetDevice(0) }, 0);
                let pointer = peer.allocate(256, 256, peer_stream).unwrap();
                unsafe { peer.free(pointer, 256, 256, peer_stream) }.unwrap();
                assert_eq!(
                    unsafe { cudaStreamSynchronize(peer_stream as *mut c_void) },
                    0
                );
            })
            .join()
            .unwrap();
        }
        assert!(matches!(
            resource.allocate(512, 256, stream as usize),
            Err(Error::ResourceLimit(_))
        ));
        let exhausted = resource.info().unwrap();
        assert_eq!(exhausted.allocation_failures, 1);
        assert_eq!(exhausted.capacity_failures, 0);
        assert_eq!(exhausted.current_bytes, 0);
        assert_eq!(exhausted.live_allocation_count, 0);
        unsafe { cugeo_raster_memory_resource_test_inject_allocation_status(999) };
        assert!(matches!(
            resource.allocate(512, 256, stream as usize),
            Err(Error::Cuda(_))
        ));
        assert_eq!(resource.info().unwrap().capacity_failures, 0);
        let pointer = resource.allocate(512, 256, stream as usize).unwrap();
        unsafe { resource.free(pointer, 512, 256, stream as usize) }.unwrap();
        assert_eq!(unsafe { cudaStreamSynchronize(stream) }, 0);
        let drained = resource.info().unwrap();
        assert_eq!(drained.current_bytes, 0);
        assert_eq!(drained.live_allocation_count, 0);
        assert_eq!(drained.allocation_failures, 2);
        assert!(matches!(
            resource.allocate(1025, 256, stream as usize),
            Err(Error::ResourceLimit(_))
        ));
        let capped = resource.info().unwrap();
        assert_eq!(capped.capacity_failures, 1);
        assert_eq!(capped.allocation_failures, 3);
        assert_eq!(capped.current_bytes, 0);
        resource.close().unwrap();
    }

    let owner = CallbackOwner {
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
    let mut callback = unsafe {
        MemoryResource::callbacks(
            callback_options,
            MemoryCallbacks {
                owner: (&owner as *const CallbackOwner).cast_mut().cast(),
                retain: callback_retain,
                release: callback_release,
                allocate: callback_backing_capacity,
                free: callback_free,
            },
        )
    }
    .unwrap();
    assert!(matches!(
        callback.allocate(512, 256, stream as usize),
        Err(Error::ResourceLimit(_))
    ));
    let callback_info = callback.info().unwrap();
    assert_eq!(callback_info.allocation_failures, 1);
    assert_eq!(callback_info.capacity_failures, 0);
    assert_eq!(callback_info.current_bytes, 0);
    callback.close().unwrap();
    assert_eq!(owner.retains.load(AtomicOrdering::Relaxed), 1);
    assert_eq!(owner.releases.load(AtomicOrdering::Relaxed), 1);
    assert_eq!(owner.allocations.load(AtomicOrdering::Relaxed), 1);
    assert_eq!(unsafe { cudaStreamDestroy(stream) }, 0);
}

fn schedule() -> ByteBoundedSchedule {
    ByteBoundedScheduler::new(
        TileShape::new(4, 4).unwrap(),
        TileShape::new(4, 4).unwrap(),
        TileShape::new(1, 1).unwrap(),
        256,
    )
    .unwrap()
    .plan(|tile| {
        Ok(vec![LiveAllocation::for_pixels(
            "pixels",
            tile.pixels()?,
            8,
            64,
        )?])
    })
    .unwrap()
}

#[test]
fn scheduler_admission_accepts_exact_minimum_and_rejects_one_below() {
    let schedule = schedule();
    assert_eq!(schedule.peak_live_bytes, 128);
    let exact = MemoryAdmission::try_new(128, 1).unwrap();
    let mut lease = match exact.try_admit_schedule(&schedule).unwrap() {
        MemoryAdmissionResult::Acquired(lease) => lease,
        MemoryAdmissionResult::WouldBlock => panic!("exact capacity must admit"),
    };
    assert_eq!(lease.bytes(), 128);
    assert_eq!(lease.alignment(), 64);
    assert!(matches!(
        exact.try_admit_schedule(&schedule).unwrap(),
        MemoryAdmissionResult::WouldBlock
    ));
    lease.close().unwrap();
    assert_eq!(exact.info().unwrap().current_bytes, 0);

    let below = MemoryAdmission::try_new(127, 1).unwrap();
    assert!(matches!(
        below.try_admit_schedule(&schedule).unwrap(),
        MemoryAdmissionResult::WouldBlock
    ));
    let info = below.info().unwrap();
    assert_eq!(info.current_bytes, 0);
    assert_eq!(info.requested_bytes, 128);
    assert_eq!(info.would_block, 1);
}

#[test]
fn admission_is_nonblocking_and_record_bounded() {
    let admission = MemoryAdmission::try_new(1024, 1).unwrap();
    let lease = match admission.try_admit(1, 1).unwrap() {
        MemoryAdmissionResult::Acquired(lease) => lease,
        MemoryAdmissionResult::WouldBlock => unreachable!(),
    };
    assert!(matches!(
        admission.try_admit(1, 1).unwrap(),
        MemoryAdmissionResult::WouldBlock
    ));
    assert_eq!(admission.info().unwrap().tracker_failures, 1);
    drop(lease);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn admission_tracks_four_units_and_never_admits_a_fifth() {
    let admission = MemoryAdmission::try_new(4 * 1024, 4).unwrap();
    let mut leases = Vec::new();
    for _ in 0..4 {
        match admission.try_admit(1024, 256).unwrap() {
            MemoryAdmissionResult::Acquired(lease) => leases.push(lease),
            MemoryAdmissionResult::WouldBlock => panic!("four-unit capacity rejected early"),
        }
    }
    assert!(matches!(
        admission.try_admit(1024, 256).unwrap(),
        MemoryAdmissionResult::WouldBlock
    ));
    let info = admission.info().unwrap();
    assert_eq!(info.current_bytes, 4 * 1024);
    assert_eq!(info.peak_bytes, 4 * 1024);
    assert_eq!(info.requested_bytes, 5 * 1024);
    assert_eq!(info.acquired, 4);
    assert_eq!(info.would_block, 1);
    drop(leases);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn contended_admission_returns_would_block_without_waiting() {
    let admission = MemoryAdmission::try_new(1024, 1).unwrap();
    let guard = admission.inner.state.lock().unwrap();
    assert!(matches!(
        admission.try_admit(1, 1).unwrap(),
        MemoryAdmissionResult::WouldBlock
    ));
    drop(guard);
    let info = admission.info().unwrap();
    assert_eq!(info.requests, 1);
    assert_eq!(info.requested_bytes, 1);
    assert_eq!(info.would_block, 1);
}

#[test]
fn resource_options_reject_ambiguous_context_and_alignment() {
    let options = |residency, cuda_context, guaranteed_alignment| MemoryResourceOptions {
        kind: MemoryResourceKind::CudaAsyncPool,
        residency,
        cuda_context,
        device_ordinal: 0,
        guaranteed_alignment,
        hard_capacity_bytes: 1,
        record_capacity: 1,
    };
    assert!(options(Residency::Host, 1, 256).validate().is_err());
    assert!(options(Residency::CudaDevice, 0, 256).validate().is_err());
    assert!(options(Residency::CudaDevice, 1, 96).validate().is_err());
}

#[cfg(feature = "rmm")]
#[test]
fn rmm_rejects_physical_pool_maximum_overflow_before_native_creation() {
    let largest_aligned_capacity = usize::MAX - 255;
    let options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::Callback,
            Residency::CudaDevice,
            1,
            0,
            256,
            largest_aligned_capacity,
            1,
        )
    }
    .unwrap();
    let error = MemoryResource::rmm(
        options,
        RmmResourceOptions {
            initial_pool_size_bytes: 256,
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        Error::InvalidArgument(message) if message.contains("overflows size_t")
    ));
}
