// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::memory::Residency;
use crate::memory_resource::{
    MemoryAdmission, MemoryAdmissionResult, MemoryCallbacks, MemoryResource, MemoryResourceKind,
    MemoryResourceOptions,
};
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::{Arc, Barrier};

extern "C" {
    fn fork() -> c_int;
    fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
    fn alarm(seconds: u32) -> u32;
    fn _exit(status: c_int) -> !;
    fn cuInit(flags: u32) -> c_int;
    fn cuCtxCreate_v2(context: *mut *mut c_void, flags: u32, device: c_int) -> c_int;
    fn cuCtxDestroy_v2(context: *mut c_void) -> c_int;
    fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaFreeAsync(pointer: *mut c_void, stream: *mut c_void) -> c_int;
    fn cudaHostAlloc(pointer: *mut *mut c_void, bytes: usize, flags: u32) -> c_int;
    fn cudaFreeHost(pointer: *mut c_void) -> c_int;
    fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
    fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int) -> c_int;
}

// On-demand host coverage in the CUDA-linked library harness; calls no CUDA.
#[test]
fn process_guard_is_shared_by_concurrent_callers() {
    let registry = Registry::new();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| registry.require_process().unwrap());
        }
    });
    assert_eq!(registry.pid.load(Ordering::Acquire), std::process::id());
}

#[test]
fn inherited_registry_rejects_before_driver_or_locked_registry() {
    let registry = Registry::new();
    registry.require_process().unwrap();
    let _locked = registry.entries.lock().unwrap();
    let pid = unsafe { fork() };
    assert!(pid >= 0);
    if pid == 0 {
        unsafe { alarm(3) };
        let rejected = matches!(registry.lookup(), Err(Error::InvalidArgument(_)))
            && matches!(registry.shutdown(), Err(Error::InvalidArgument(_)));
        unsafe { _exit(if rejected { 0 } else { 1 }) };
    }
    let mut status = -1;
    assert_eq!(unsafe { waitpid(pid, &mut status, 0) }, pid);
    assert_eq!(
        status, 0,
        "child reached driver access or an inherited lock"
    );
}

struct Context {
    raw: usize,
    previous: usize,
}

impl Context {
    fn new() -> Self {
        unsafe {
            assert_eq!(cuInit(0), 0);
            let mut previous = ptr::null_mut();
            assert_eq!(cuCtxGetCurrent(&mut previous), 0);
            let mut context = ptr::null_mut();
            assert_eq!(cuCtxCreate_v2(&mut context, 0, 0), 0);
            assert!(!context.is_null());
            Self {
                raw: context as usize,
                previous: previous as usize,
            }
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            assert_eq!(cuCtxSetCurrent(self.raw as *mut c_void), 0);
            assert_eq!(cuCtxDestroy_v2(self.raw as *mut c_void), 0);
            assert_eq!(cuCtxSetCurrent(self.previous as *mut c_void), 0);
        }
    }
}

unsafe extern "C" fn retain(owner: *mut c_void) {
    Arc::increment_strong_count(owner.cast::<()>());
}

unsafe extern "C" fn release(owner: *mut c_void) {
    Arc::decrement_strong_count(owner.cast::<()>());
}

unsafe extern "C" fn allocate(
    _: *mut c_void,
    _: usize,
    _: i32,
    residency: u32,
    bytes: usize,
    _: usize,
    _: usize,
    output: *mut *mut c_void,
) -> u32 {
    *output = ptr::null_mut();
    let code = if residency == 3 {
        cudaMalloc(output, bytes)
    } else {
        cudaHostAlloc(output, bytes, 2)
    };
    if code == 0 {
        0
    } else {
        3
    }
}

unsafe extern "C" fn free(
    _: *mut c_void,
    _: usize,
    _: i32,
    residency: u32,
    pointer: *mut c_void,
    _: usize,
    _: usize,
    stream: usize,
) -> u32 {
    let code = if residency == 3 {
        cudaFreeAsync(pointer, stream as *mut c_void)
    } else {
        cudaFreeHost(pointer)
    };
    if code == 0 {
        0
    } else {
        6
    }
}

pub(super) fn config(context: usize, admission: Option<MemoryAdmission>) -> PoolConfig {
    let owner = Arc::new(());
    let resource = |residency, bytes| unsafe {
        // Finite test inputs, independent of the unconfigured default policy.
        let options = MemoryResourceOptions::new(
            MemoryResourceKind::Callback,
            residency,
            context,
            0,
            256,
            bytes,
            32,
        )
        .unwrap();
        MemoryResource::callbacks(
            options,
            MemoryCallbacks {
                owner: Arc::as_ptr(&owner) as *mut c_void,
                retain,
                release,
                allocate,
                free,
            },
        )
        .unwrap()
    };
    PoolConfig::new(
        context,
        &(
            resource(Residency::CudaDevice, 64 << 20),
            resource(Residency::PinnedHost, 8 << 20),
        ),
        2,
        0,
        admission.as_ref(),
    )
    .unwrap()
}

fn acquired(result: Result<PoolAcquisition>) -> Pool {
    match result.unwrap() {
        PoolAcquisition::Acquired(pool) => pool,
        PoolAcquisition::WouldBlock => panic!("unexpected admission miss"),
    }
}

fn assert_lazy(config: &PoolConfig) {
    for resource in [&config.resources().0, &config.resources().1] {
        let info = resource.info().unwrap();
        assert_eq!(
            info.allocation_requests, 0,
            "configuration allocated backing"
        );
        assert_eq!(info.current_bytes, 0);
    }
}

// On-demand GPU coverage: only run under exclusive GPU admission.
#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn configured_publication_is_lazy_retryable_and_immutable() {
    let context = Context::new();
    let admission = MemoryAdmission::try_new(64 << 20, 2).unwrap();
    let config = config(context.raw, Some(admission.clone()));
    let held = match admission.try_admit(64 << 20, 4).unwrap() {
        MemoryAdmissionResult::Acquired(lease) => lease,
        _ => panic!("fixture admission failed"),
    };
    configure(&config).unwrap();
    assert_lazy(&config);
    for _ in 0..2 {
        assert!(matches!(lookup(), Ok(PoolAcquisition::WouldBlock)));
    }
    assert_lazy(&config);
    assert_eq!(admission.info().unwrap().acquired, 1);
    drop(held);
    // An unsuccessful factory must leave configuration replaceable.
    configure(&config).unwrap();
    let first = acquired(lookup());
    assert_lazy(&config);
    assert_eq!(first.info().unwrap().warmed_lanes, 0);
    for _ in 0..8 {
        drop(acquired(lookup()));
    }
    // The core contract reserves N once through all retained users' final cleanup.
    assert_eq!(admission.info().unwrap().current_bytes, 64 << 20);
    assert_eq!(admission.info().unwrap().live_leases, 1);
    assert_eq!(admission.info().unwrap().acquired, 2);
    assert!(matches!(configure(&config), Err(Error::InvalidArgument(_))));
    drop(first);
    let reader = acquired(lookup());
    assert!(!reader.info().unwrap().shutdown);
    shutdown().unwrap();
    assert!(reader.info().unwrap().shutdown);
    assert!(matches!(lookup(), Err(Error::InvalidArgument(_))));
    assert!(matches!(configure(&config), Err(Error::InvalidArgument(_))));
    assert_eq!(admission.info().unwrap().current_bytes, 64 << 20);
    drop(reader);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    shutdown().unwrap();
    assert!(matches!(lookup(), Err(Error::InvalidArgument(_))));
    assert!(matches!(configure(&config), Err(Error::InvalidArgument(_))));
}

#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn factory_error_publishes_nothing_and_configuration_can_retry() {
    let context = Context::new();
    let exhausted_counter = MemoryAdmission::try_new(64 << 20, 1).unwrap();
    assert!(matches!(
        exhausted_counter.try_admit(usize::MAX, 1),
        Ok(MemoryAdmissionResult::WouldBlock)
    ));
    let config = config(context.raw, Some(exhausted_counter.clone()));
    configure(&config).unwrap();
    for _ in 0..2 {
        assert!(matches!(lookup(), Err(Error::ResourceLimit(_))));
    }
    assert_eq!(exhausted_counter.info().unwrap().current_bytes, 0);
    assert_lazy(&config);
    let replacement = self::config(context.raw, None);
    configure(&replacement).unwrap();
    let pool = acquired(lookup());
    assert!(!pool.info().unwrap().shutdown);
    shutdown().unwrap();
}

#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn concurrent_first_lookup_uses_one_reservation_and_shutdown_owner() {
    let context = Context::new();
    let admission = MemoryAdmission::try_new(8 * (64 << 20), 8).unwrap();
    configure(&config(context.raw, Some(admission.clone()))).unwrap();
    let barrier = Barrier::new(8);
    let readers = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let barrier = &barrier;
                let raw = context.raw;
                scope.spawn(move || {
                    assert_eq!(unsafe { cuCtxSetCurrent(raw as *mut c_void) }, 0);
                    barrier.wait();
                    let pool = acquired(lookup());
                    assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
                    pool
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert!(!readers.is_empty());
    assert_eq!(admission.info().unwrap().current_bytes, 64 << 20);
    assert_eq!(admission.info().unwrap().acquired, 1);
    assert_lazy(readers[0].config().unwrap());
    shutdown().unwrap();
    for reader in &readers {
        assert!(
            reader.info().unwrap().shutdown,
            "lookup published another owner"
        );
    }
    drop(readers);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn configure_racing_first_lookup_never_replaces_a_published_owner() {
    let context = Context::new();
    let before = MemoryAdmission::try_new(64 << 20, 1).unwrap();
    let after = MemoryAdmission::try_new(64 << 20, 1).unwrap();
    configure(&config(context.raw, Some(before.clone()))).unwrap();
    let replacement = config(context.raw, Some(after.clone()));
    let barrier = Barrier::new(2);
    let (configured, reader) = std::thread::scope(|scope| {
        let barrier = &barrier;
        let raw = context.raw;
        let replace = scope.spawn(move || {
            assert_eq!(unsafe { cuCtxSetCurrent(raw as *mut c_void) }, 0);
            barrier.wait();
            let result = configure(&replacement);
            assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
            result
        });
        barrier.wait();
        let reader = acquired(lookup());
        (replace.join().unwrap(), reader)
    });
    match configured {
        Ok(()) => {
            assert_eq!(before.info().unwrap().current_bytes, 0);
            assert_eq!(after.info().unwrap().current_bytes, 64 << 20);
        }
        Err(Error::InvalidArgument(_)) => {
            assert_eq!(before.info().unwrap().current_bytes, 64 << 20);
            assert_eq!(after.info().unwrap().current_bytes, 0);
        }
        Err(other) => panic!("unexpected configuration race result: {other}"),
    }
    assert_eq!(
        before.info().unwrap().acquired + after.info().unwrap().acquired,
        1
    );
    shutdown().unwrap();
    assert!(reader.info().unwrap().shutdown);
    drop(reader);
    assert_eq!(before.info().unwrap().current_bytes, 0);
    assert_eq!(after.info().unwrap().current_bytes, 0);
}

#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn independent_lifetimes_and_shutdown_before_first_use_remain_distinct() {
    let first = Context::new();
    let first_key = ContextIdentity::capture().unwrap().key();
    shutdown().unwrap();
    assert!(matches!(
        configure(&config(first.raw, None)),
        Err(Error::InvalidArgument(_))
    ));
    let second = Context::new();
    let second_key = ContextIdentity::capture().unwrap().key();
    assert_ne!(first_key, second_key);
    configure(&config(second.raw, None)).unwrap();
    let reader = acquired(lookup());
    assert_eq!(unsafe { cuCtxSetCurrent(first.raw as *mut c_void) }, 0);
    assert!(matches!(
        reader.require_current(),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(lookup(), Err(Error::InvalidArgument(_))));
    assert_eq!(unsafe { cuCtxSetCurrent(second.raw as *mut c_void) }, 0);
    assert!(!acquired(lookup()).info().unwrap().shutdown);
    shutdown().unwrap();
}

#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn shutdown_failure_is_terminal_and_retains_owner_for_retry() {
    let context = Context::new();
    let admission = MemoryAdmission::try_new(64 << 20, 1).unwrap();
    let config = config(context.raw, Some(admission.clone()));
    configure(&config).unwrap();
    let reader = acquired(lookup());
    let shared = reader.shared().unwrap();
    assert!(std::panic::catch_unwind(|| {
        let _guard = shared.lock().unwrap();
        panic!("inject pool lock poisoning");
    })
    .is_err());
    assert!(matches!(shutdown(), Err(Error::Internal(_))));
    assert!(matches!(lookup(), Err(Error::InvalidArgument(_))));
    assert!(matches!(configure(&config), Err(Error::InvalidArgument(_))));
    drop(reader);
    assert_eq!(admission.info().unwrap().current_bytes, 64 << 20);
    shared.clear_poison();
    shutdown().unwrap();
    drop(shared);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    assert!(matches!(lookup(), Err(Error::InvalidArgument(_))));
}

#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn retained_pending_and_availability_survive_terminal_registry_shutdown() {
    use crate::jpeg2000_batch::{
        BatchSubmission, Jpeg2000BatchLayout, Jpeg2000BatchOptions, Jpeg2000BatchOutputSpec,
    };
    use crate::jpeg2000_prepared::Jpeg2000ScratchLimit;
    use crate::{Jpeg2000Source, Window};

    let context = Context::new();
    let admission = MemoryAdmission::try_new(64 << 20, 1).unwrap();
    let config = config(context.raw, Some(admission.clone()));
    let resources = config.resources().clone();
    configure(&config).unwrap();
    let first = acquired(lookup());
    let second = acquired(lookup());
    let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
    let source_width = source.info().width;
    let window = Window::new(1, 2, 4, 4).unwrap();
    let mut streams = [ptr::null_mut(); 2];
    let mut outputs = [ptr::null_mut(); 3];
    for stream in &mut streams {
        assert_eq!(unsafe { cudaStreamCreateWithFlags(stream, 1) }, 0);
    }
    for output in &mut outputs {
        assert_eq!(unsafe { cudaMalloc(output, 64) }, 0);
    }
    let output = |index| {
        Jpeg2000BatchOutputSpec::new(
            outputs[index] as *mut u8,
            1,
            4,
            4,
            4,
            crate::tiff::NativeSampleType::U8,
            64,
            16,
            4,
            1,
            64,
            Jpeg2000BatchLayout::Bip,
        )
        .unwrap()
    };
    let options = |index: usize| Jpeg2000BatchOptions {
        context: context.raw,
        stream: streams[index % 2] as usize,
        max_compressed_bytes: 1 << 20,
        device_scratch: Jpeg2000ScratchLimit::Unknown,
        pinned_scratch: Jpeg2000ScratchLimit::Unknown,
        decoder_lanes: 0,
        arena_capacity_bytes: 0,
        native_capacity_bytes: 0,
    };
    let mut pending = Vec::new();
    for (index, reader) in [&first, &second].into_iter().enumerate() {
        match unsafe { reader.submit(&source, &[window], output(index), options(index), None) }
            .unwrap()
        {
            BatchSubmission::Submitted(work) => pending.push(work),
            BatchSubmission::Busy(_) => panic!("two banks did not fit"),
        }
    }
    let availability =
        match unsafe { second.submit(&source, &[window], output(2), options(0), None) }.unwrap() {
            BatchSubmission::Busy(token) => token,
            BatchSubmission::Submitted(_) => panic!("lookup created a competing pool"),
        };
    drop(first);
    drop(source);
    shutdown().unwrap();
    availability.wait().unwrap();
    let rejected_source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
    assert!(matches!(
        unsafe { second.submit(&rejected_source, &[window], output(2), options(1), None) },
        Err(Error::InvalidArgument(_))
    ));
    drop(rejected_source);
    drop(second);
    assert!(matches!(lookup(), Err(Error::InvalidArgument(_))));
    assert_eq!(admission.info().unwrap().acquired, 1);
    assert_eq!(pending.len(), streams.len());
    for mut work in pending {
        work.complete().unwrap();
    }
    assert_eq!(admission.info().unwrap().current_bytes, 64 << 20);
    drop(availability);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    assert_eq!(resources.0.info().unwrap().current_bytes, 0);
    assert_eq!(resources.1.info().unwrap().current_bytes, 0);
    // Exact pixels come from the pinned GDAL 3.8.4 fixture, not another pool.
    let oracle = std::fs::read("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip").unwrap();
    let expected: Vec<_> = (2..6)
        .flat_map(|y| {
            oracle[(y * source_width + 1) * 4..(y * source_width + 5) * 4]
                .iter()
                .copied()
        })
        .collect();
    assert!(!expected.is_empty());
    for output in &outputs[..2] {
        let mut actual = vec![0; expected.len()];
        assert_eq!(
            unsafe { cudaMemcpy(actual.as_mut_ptr().cast(), *output, actual.len(), 2) },
            0
        );
        assert_eq!(actual, expected);
    }
    drop(resources);
    for output in outputs {
        assert_eq!(unsafe { cudaFree(output) }, 0);
    }
    for stream in streams {
        assert_eq!(unsafe { cudaStreamDestroy(stream) }, 0);
    }
    assert!(matches!(lookup(), Err(Error::InvalidArgument(_))));
}

#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn automatic_publication_is_lazy_shared_and_terminal() {
    let context = Context::new();
    let barrier = Barrier::new(8);
    let readers = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let barrier = &barrier;
                let raw = context.raw;
                scope.spawn(move || {
                    assert_eq!(unsafe { cuCtxSetCurrent(raw as *mut c_void) }, 0);
                    barrier.wait();
                    let pool = acquired(crate::jpeg2000_pool::lookup_default());
                    assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
                    pool
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|x| x.join().unwrap())
            .collect::<Vec<_>>()
    });
    let mut first = readers[0].clone();
    let resources = first.config().unwrap().resources().clone();
    // The default-pool contract fixes aggregate capacities and leaves byte backing lazy.
    let info = first.info().unwrap();
    assert_eq!(info.device.hard_capacity_bytes, usize::MAX as u64);
    assert_eq!(info.device.record_capacity, 256);
    assert_eq!(info.pinned.hard_capacity_bytes, 64 << 20);
    assert_eq!(info.pinned.record_capacity, 128);
    assert_eq!(info.lane_ceiling, 8);
    assert_eq!(info.warmed_lanes, 0);
    assert_lazy(first.config().unwrap());
    first.close().unwrap();
    assert!(!acquired(lookup()).info().unwrap().shutdown);
    assert!(matches!(
        configure(&config(context.raw, None)),
        Err(Error::InvalidArgument(_))
    ));
    let mut explicit = acquired(Pool::create(&config(context.raw, None)));
    shutdown().unwrap();
    for reader in &readers {
        assert!(
            reader.info().unwrap().shutdown,
            "lookup created a second default owner"
        );
    }
    assert!(!explicit.info().unwrap().shutdown);
    explicit.close().unwrap();
    drop(readers);
    for resource in [&resources.0, &resources.1] {
        assert_eq!(resource.info().unwrap().current_bytes, 0);
    }
    assert!(matches!(lookup(), Err(Error::InvalidArgument(_))));
    assert!(matches!(
        configure(&config(context.raw, None)),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn configure_racing_automatic_lookup_selects_one_immutable_owner() {
    let context = Context::new();
    let admission = MemoryAdmission::try_new(64 << 20, 1).unwrap();
    let replacement = config(context.raw, Some(admission.clone()));
    let barrier = Barrier::new(2);
    let (configured, mut reader) = std::thread::scope(|scope| {
        let barrier = &barrier;
        let raw = context.raw;
        let configure = scope.spawn(move || {
            assert_eq!(unsafe { cuCtxSetCurrent(raw as *mut c_void) }, 0);
            barrier.wait();
            let result = crate::jpeg2000_pool::configure_default(&replacement);
            assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
            result
        });
        barrier.wait();
        let reader = acquired(crate::jpeg2000_pool::lookup_default());
        (configure.join().unwrap(), reader)
    });
    match configured {
        Ok(()) => {
            assert_eq!(reader.info().unwrap().device.hard_capacity_bytes, 64 << 20);
            assert_eq!(admission.info().unwrap().current_bytes, 64 << 20);
            assert_eq!(admission.info().unwrap().acquired, 1);
        }
        Err(Error::InvalidArgument(_)) => {
            assert_eq!(
                reader.info().unwrap().device.hard_capacity_bytes,
                usize::MAX as u64
            );
            assert_eq!(admission.info().unwrap().acquired, 0);
        }
        Err(other) => panic!("unexpected configuration race result: {other}"),
    }
    let mut second = acquired(lookup());
    reader.close().unwrap();
    assert!(!second.info().unwrap().shutdown);
    shutdown().unwrap();
    assert!(second.info().unwrap().shutdown);
    second.close().unwrap();
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    assert!(matches!(lookup(), Err(Error::InvalidArgument(_))));
}

#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn shutdown_racing_automatic_lookup_is_terminal() {
    let context = Context::new();
    let barrier = Barrier::new(2);
    let reader = std::thread::scope(|scope| {
        let barrier = &barrier;
        let raw = context.raw;
        let shutdown = scope.spawn(move || {
            assert_eq!(unsafe { cuCtxSetCurrent(raw as *mut c_void) }, 0);
            barrier.wait();
            crate::jpeg2000_pool::shutdown_default().unwrap();
            assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
        });
        barrier.wait();
        let reader = crate::jpeg2000_pool::lookup_default();
        shutdown.join().unwrap();
        reader
    });
    match reader {
        Ok(PoolAcquisition::Acquired(reader)) => assert!(reader.info().unwrap().shutdown),
        Err(Error::InvalidArgument(_)) => (),
        _ => panic!("shutdown race did not produce a terminal owner"),
    }
    assert!(matches!(lookup(), Err(Error::InvalidArgument(_))));
    shutdown().unwrap();
    assert!(matches!(
        configure(&config(context.raw, None)),
        Err(Error::InvalidArgument(_))
    ));
}

// On-demand GPU lifecycle coverage; inherited fallible calls must preserve owners.
#[test]
#[ignore = "requires CUDA and exclusive GPU admission"]
fn rust_pool_validation_errors_preserve_last_owner_for_retry() {
    let context = Context::new();
    let configuration = config(context.raw, None);
    let mut pool = acquired(Pool::create(&configuration));
    let other = Context::new();
    assert!(matches!(pool.close(), Err(Error::InvalidArgument(_))));
    assert!(matches!(
        Pool::create(&configuration),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        PoolConfig::new(context.raw, configuration.resources(), 2, 0, None),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        crate::jpeg2000_pool::configure_default(&configuration),
        Err(Error::InvalidArgument(_))
    ));
    drop(other);
    assert!(!pool.info().unwrap().shutdown);
    drop(configuration);
    let pid = unsafe { fork() };
    assert!(pid >= 0);
    if pid == 0 {
        unsafe { alarm(5) };
        let rejected = matches!(pool.close(), Err(Error::InvalidArgument(_)))
            && matches!(
                crate::jpeg2000_pool::configure_default(pool.config().unwrap()),
                Err(Error::InvalidArgument(_))
            )
            && matches!(
                Pool::create(pool.config().unwrap()),
                Err(Error::InvalidArgument(_))
            )
            && matches!(
                PoolConfig::new(context.raw, pool.config().unwrap().resources(), 2, 0, None),
                Err(Error::InvalidArgument(_))
            );
        unsafe { _exit(if rejected { 0 } else { 1 }) };
    }
    let mut status = -1;
    assert_eq!(unsafe { waitpid(pid, &mut status, 0) }, pid);
    assert_eq!(
        status, 0,
        "explicit validation consumed the inherited last owner"
    );
    pool.close().unwrap();
    pool.close().unwrap();
    assert!(matches!(pool.info(), Err(Error::InvalidArgument(_))));
}

// On-demand GPU coverage: require actual handle recycling, not a modeled key.
#[test]
#[ignore = "requires CUDA context recycling and exclusive GPU admission"]
fn recycled_context_handle_has_fresh_default_after_terminal_shutdown() {
    for attempt in 1..=64 {
        let first = Context::new();
        let raw = first.raw;
        let identity = ContextIdentity::capture().unwrap();
        drop(acquired(lookup()));
        shutdown().unwrap();
        drop(first);
        let next = Context::new();
        if next.raw == raw {
            let next_identity = ContextIdentity::capture().unwrap();
            eprintln!("recycled context raw={raw:x} first={identity:?} next={next_identity:?} attempt={attempt}");
            let mut fresh = acquired(lookup());
            assert!(!fresh.info().unwrap().shutdown);
            shutdown().unwrap();
            fresh.close().unwrap();
            return;
        }
    }
    eprintln!("SKIP driver did not recycle a context handle in 64 adjacent lifetime pairs");
    std::process::exit(77);
}
