// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::memory::Residency;
use crate::memory_resource::{MemoryCallbacks, MemoryResourceKind, MemoryResourceOptions};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

extern "C" {
    fn cugeo_raster_memory_resource_test_inject_event_record_failures(count: u32);
    fn cudaMemsetAsync(
        pointer: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn cudaMallocAsync(pointer: *mut *mut c_void, bytes: usize, stream: *mut c_void) -> c_int;
    fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaFreeAsync(pointer: *mut c_void, stream: *mut c_void) -> c_int;
    fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
    fn cudaLaunchHostFunc(
        stream: *mut c_void,
        function: unsafe extern "C" fn(*mut c_void),
        user: *mut c_void,
    ) -> c_int;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int) -> c_int;
}

#[derive(Default)]
struct Observation {
    live: BTreeMap<usize, usize>,
    requests: Vec<(usize, usize, usize)>,
    freed: Vec<(usize, usize, usize)>,
    held_backing: Option<usize>,
    device_async: bool,
    pinned_slab: Option<(usize, usize, usize)>,
    readiness_gate: Option<Arc<Gate>>,
}
unsafe extern "C" fn retain(owner: *mut c_void) {
    Arc::increment_strong_count(owner.cast::<Mutex<Observation>>());
}
unsafe extern "C" fn release(owner: *mut c_void) {
    Arc::decrement_strong_count(owner.cast::<Mutex<Observation>>());
}
unsafe extern "C" fn allocate(
    owner: *mut c_void,
    _: usize,
    _: i32,
    residency: u32,
    bytes: usize,
    _: usize,
    stream: usize,
    output: *mut *mut c_void,
) -> u32 {
    *output = ptr::null_mut();
    let observed = &*owner.cast::<Mutex<Observation>>();
    let mut observation = observed.lock().unwrap();
    let gate = observation.readiness_gate.take();
    if let Some(gate) = &gate {
        assert_eq!(
            cudaLaunchHostFunc(
                stream as *mut c_void,
                self::gate,
                Arc::as_ptr(gate) as *mut c_void
            ),
            0
        );
    }
    let status = if residency == 3 && observation.device_async {
        cudaMallocAsync(output, bytes, stream as *mut c_void)
    } else if residency == 3 {
        cudaMalloc(output, bytes)
    } else if let Some((base, capacity, cursor)) = observation.pinned_slab.as_mut() {
        let offset = (*cursor + 255) & !255;
        if offset > *capacity || bytes > *capacity - offset {
            return 3;
        }
        *output = (*base + offset) as *mut c_void;
        *cursor = offset + bytes;
        0
    } else {
        cudaHostAlloc(output, bytes, 2)
    };
    if status == 0 && gate.is_some() {
        assert_eq!(cudaMemsetAsync(*output, 0, bytes, stream as *mut c_void), 0);
    }
    if status != 0 {
        return 3;
    }
    observation.live.insert(*output as usize, bytes);
    observation.requests.push((*output as usize, bytes, stream));
    0
}
unsafe extern "C" fn free(
    owner: *mut c_void,
    _: usize,
    _: i32,
    residency: u32,
    pointer: *mut c_void,
    bytes: usize,
    _: usize,
    stream: usize,
) -> u32 {
    let held = {
        let observation = (*owner.cast::<Mutex<Observation>>()).lock().unwrap();
        observation.held_backing == Some(pointer as usize) || observation.pinned_slab.is_some()
    };
    let status = if held {
        0
    } else if residency == 3 {
        cudaFreeAsync(pointer, stream as *mut c_void)
    } else {
        cudaFreeHost(pointer)
    };
    if status != 0 {
        return 6;
    }
    let mut observation = (*owner.cast::<Mutex<Observation>>()).lock().unwrap();
    observation.live.remove(&(pointer as usize));
    observation.freed.push((pointer as usize, bytes, stream));
    0
}
fn resource(
    context: usize,
    residency: Residency,
    capacity: usize,
) -> (MemoryResource, Arc<Mutex<Observation>>) {
    let observed = Arc::new(Mutex::new(Observation::default()));
    let options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::Callback,
            residency,
            context,
            0,
            256,
            capacity,
            128,
        )
        .unwrap()
    };
    let callbacks = MemoryCallbacks {
        owner: Arc::as_ptr(&observed) as *mut c_void,
        retain,
        release,
        allocate,
        free,
    };
    (
        unsafe { MemoryResource::callbacks(options, callbacks).unwrap() },
        observed,
    )
}
fn pair(
    context: usize,
    device: usize,
    pinned: usize,
) -> (
    (MemoryResource, MemoryResource),
    [Arc<Mutex<Observation>>; 2],
) {
    let (device, a) = resource(context, Residency::CudaDevice, device);
    let (pinned, b) = resource(context, Residency::PinnedHost, pinned);
    ((device, pinned), [a, b])
}
fn observed_bytes(observed: &Arc<Mutex<Observation>>) -> u64 {
    observed
        .lock()
        .unwrap()
        .live
        .values()
        .map(|n| *n as u64)
        .sum()
}
fn assert_membership(pool: &Jpeg2000LanePool, observed: &[Arc<Mutex<Observation>>; 2]) {
    let device = observed[0].lock().unwrap().live.clone();
    let pinned = observed[1].lock().unwrap().live.clone();
    let arena = pool.arena.as_ref().unwrap();
    assert_eq!(
        device.get(&arena.pointer),
        Some(&arena.bytes),
        "arena bypassed its configured provider"
    );
    for bank in &pool.banks {
        let mapping = bank.mapping.as_ref().unwrap();
        let bytes = 16 * mapping.capacity;
        assert_eq!(
            device.get(&mapping.device.pointer),
            Some(&bytes),
            "device map bypassed provider"
        );
        assert_eq!(
            pinned.get(&mapping.host),
            Some(&bytes),
            "pinned map bypassed provider"
        );
    }
}

// Merge GPU coverage runs inside the registered transaction test. Allocation
// lists derive from input geometry and actual supplied-provider requests;
// the raster pixel oracle is the pinned GDAL 3.8.4 fixture.
fn owned_pool(context: usize, resources: &(MemoryResource, MemoryResource), lanes: usize) -> Pool {
    let config = PoolConfig::new(context, resources, lanes, 0, None).unwrap();
    match Pool::create(&config).unwrap() {
        PoolAcquisition::Acquired(pool) => pool,
        PoolAcquisition::WouldBlock => panic!("unassociated pool admission blocked"),
    }
}

pub(super) unsafe fn exercise(context: usize, stream: usize) {
    let source = Arc::new(Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap());
    let windows = [
        Window::new(0, 0, 4, 4).unwrap(),
        Window::new(64, 48, 4, 4).unwrap(),
    ];
    let options = Jpeg2000BatchOptions {
        context,
        stream,
        max_compressed_bytes: 1 << 20,
        device_scratch: Jpeg2000ScratchLimit::Unknown,
        pinned_scratch: Jpeg2000ScratchLimit::Unknown,
        decoder_lanes: 2,
        arena_capacity_bytes: 0,
        native_capacity_bytes: 0,
    };
    let (resources, observed) = pair(context, 64 << 20, 8 << 20);
    let pool_owner = owned_pool(context, &resources, 2);
    let mut pointers = [ptr::null_mut(); 3];
    for pointer in &mut pointers {
        assert_eq!(cudaMalloc(pointer, 128), 0);
    }
    let output = |index: usize| {
        Jpeg2000BatchOutputSpec::new(
            pointers[index].cast(),
            2,
            4,
            4,
            4,
            crate::tiff::NativeSampleType::U8,
            64,
            16,
            4,
            1,
            128,
            Jpeg2000BatchLayout::Bip,
        )
        .unwrap()
    };
    let mut first = pool_owner
        .submit(&source, &windows, output(0), options, None)
        .unwrap()
        .pending()
        .unwrap();
    let mut second = pool_owner
        .submit(
            &source,
            &windows,
            output(1),
            Jpeg2000BatchOptions {
                decoder_lanes: 0,
                ..options
            },
            None,
        )
        .unwrap()
        .pending()
        .unwrap();
    let retained = pool_owner.shared().unwrap();
    assert_membership(&retained.lock().unwrap(), &observed);
    assert_eq!(
        cudaMemsetAsync(pointers[2], 0xa5, 128, stream as *mut c_void),
        0
    );
    let before_busy = resources.0.info().unwrap().allocation_requests;
    assert!(
        pool_owner
            .submit(&source, &windows, output(2), options, None)
            .unwrap()
            .pending()
            .is_none(),
        "busy is successful no-submit"
    );
    assert_eq!(
        resources.0.info().unwrap().allocation_requests,
        before_busy,
        "busy attempted allocation"
    );
    assert_eq!(cudaStreamSynchronize(stream as *mut c_void), 0);
    let mut untouched = [0u8; 128];
    assert_eq!(
        cudaMemcpy(untouched.as_mut_ptr().cast(), pointers[2], 128, 2),
        0
    );
    assert_eq!(untouched, [0xa5; 128], "busy submission changed output");
    let (foreign_pair, _) = pair(context, 64 << 20, 8 << 20);
    assert!(matches!(
        pool_owner.require_resources(Some(&foreign_pair)),
        Err(Error::InvalidArgument(_))
    ));
    let third_pointer = pointers[2] as usize;
    let source_ref = &source;
    let windows_ref = &windows;
    let pool_ref = &pool_owner;
    let receipt = std::thread::scope(|scope| {
        let reader = scope.spawn(move || {
            crate::cuda::with_context(context, || {
                let output = Jpeg2000BatchOutputSpec::new(
                    third_pointer as *mut u8,
                    2,
                    4,
                    4,
                    4,
                    crate::tiff::NativeSampleType::U8,
                    64,
                    16,
                    4,
                    1,
                    128,
                    Jpeg2000BatchLayout::Bip,
                )?;
                pool_ref.read_many(source_ref, windows_ref, output, options, None)
            })
        });
        second.complete().unwrap();
        let receipt = first.complete().unwrap();
        reader.join().unwrap().unwrap();
        receipt
    });
    for (resource, ledger) in [(&resources.0, &observed[0]), (&resources.1, &observed[1])] {
        let info = resource.info().unwrap();
        assert_eq!(
            info.current_bytes,
            observed_bytes(ledger),
            "provider requested-byte list differs"
        );
        assert_eq!(
            info.successful_allocations as usize,
            ledger.lock().unwrap().requests.len()
        );
        assert_eq!(
            info.requested_bytes,
            ledger
                .lock()
                .unwrap()
                .requests
                .iter()
                .map(|(_, bytes, _)| *bytes as u64)
                .sum::<u64>(),
            "requested-byte attempts differ from supplied-provider observations"
        );
    }
    let managed_buffers = 2 * 64 * 48 * 4 * 2 + 2 * 16 * windows.len();
    assert!(
        observed_bytes(&observed[0]) > managed_buffers as u64,
        "no actual SDK device callback allocation observed"
    );
    assert_eq!(receipt.native_retained_bytes, observed_bytes(&observed[0]));
    drop(pool_owner);
    drop(source);
    drop(retained);
    assert_eq!(resources.0.info().unwrap().current_bytes, 0);
    assert_eq!(resources.1.info().unwrap().current_bytes, 0);
    let oracle = std::fs::read("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip").unwrap();
    let expected: Vec<u8> = windows
        .iter()
        .flat_map(|w| {
            (w.y()..w.y() + 4).flat_map(|y| {
                oracle[(y * 130 + w.x()) * 4..(y * 130 + w.x() + 4) * 4]
                    .iter()
                    .copied()
            })
        })
        .collect();
    for pointer in &pointers {
        let mut actual = vec![0u8; 128];
        assert_eq!(cudaMemcpy(actual.as_mut_ptr().cast(), *pointer, 128, 2), 0);
        assert_eq!(actual, expected);
    }
    for pointer in pointers {
        assert_eq!(cudaFree(pointer), 0);
    }
    asynchronous_readiness(context, stream);
    asynchronous_growth(context, stream);
    static_boundaries(context, stream);
    retirement(context, stream);
}

unsafe fn static_boundaries(context: usize, stream: usize) {
    let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
    let windows = [Window::new(0, 0, 4, 4).unwrap()];
    let plan = plan(&source, &windows).unwrap();
    let slot = 64 * 48 * 4;
    let static_bytes = 2 * slot + 2 * 16;
    let options = Jpeg2000BatchOptions {
        context,
        stream,
        max_compressed_bytes: 1 << 20,
        device_scratch: Jpeg2000ScratchLimit::Unknown,
        pinned_scratch: Jpeg2000ScratchLimit::Unknown,
        decoder_lanes: 1,
        arena_capacity_bytes: 0,
        native_capacity_bytes: static_bytes,
    };
    for (device, pinned, fits) in [
        (static_bytes, 32, true),
        (static_bytes - 1, 32, false),
        (static_bytes, 31, false),
    ] {
        let (resources, observed) = pair(context, device, pinned);
        let mut pool = Jpeg2000LanePool::empty(options, Some(resources.clone()));
        let result = pool.initialize(
            &source,
            (plan.slot_width, plan.slot_height),
            1,
            slot,
            1,
            options.max_compressed_bytes,
        );
        assert_eq!(
            result.is_ok(),
            fits,
            "static exact-fit/N-1 device or pinned boundary"
        );
        if fits {
            assert_membership(&pool, &observed);
            assert_eq!(
                resources.0.info().unwrap().current_bytes,
                static_bytes as u64
            );
            assert_eq!(resources.1.info().unwrap().current_bytes, 32);
            assert_eq!(resources.0.info().unwrap().peak_bytes, static_bytes as u64);
            assert_eq!(resources.1.info().unwrap().peak_bytes, 32);
        } else {
            assert!(matches!(result, Err(Error::ResourceLimit(_))));
        }
        drop(pool);
        assert_eq!(resources.0.info().unwrap().current_bytes, 0);
        assert_eq!(resources.1.info().unwrap().current_bytes, 0);
    }
    let capacity = static_bytes + 4096;
    let (resources, observed) = pair(context, capacity, 32);
    let external = resources.0.allocate(4096, 4, stream).unwrap();
    let mut pool = Jpeg2000LanePool::empty(
        Jpeg2000BatchOptions {
            native_capacity_bytes: capacity,
            ..options
        },
        Some(resources.clone()),
    );
    pool.initialize(
        &source,
        (plan.slot_width, plan.slot_height),
        1,
        slot,
        1,
        options.max_compressed_bytes,
    )
    .unwrap();
    let roi = roi_plan(&[Window::new(20, 45, 100, 3).unwrap()]);
    pool.grow(
        Jpeg2000BatchOptions {
            native_capacity_bytes: capacity,
            ..options
        },
        (roi.slot_width, roi.slot_height),
        1,
        4,
    )
    .unwrap();
    assert_eq!(
        resources.0.info().unwrap().current_bytes,
        (4096 + 2 * 100 * 3 * 4 + 32) as u64,
        "replacement lost same-owner retained charges"
    );
    assert!(
        observed[0]
            .lock()
            .unwrap()
            .live
            .contains_key(&(external as usize)),
        "foreign charge was trimmed"
    );
    assert_eq!(
        resources.0.native_handle(),
        pool.resources.as_ref().unwrap().0.native_handle(),
        "replacement escaped its resource owner"
    );
    drop(pool);
    assert_eq!(resources.0.info().unwrap().current_bytes, 4096);
    resources.0.retire(external, 4096, 4, stream).unwrap();
    let (resources, observed) = pair(context, static_bytes + 256, 64);
    let foreign = resources.0.allocate(256, 4, stream).unwrap();
    // Keep this backing cached so the upstream cannot return the quarantined address.
    observed[0].lock().unwrap().held_backing = Some(foreign as usize);
    cugeo_raster_memory_resource_test_inject_event_record_failures(1);
    assert!(resources.0.free(foreign, 256, 4, stream).is_err());
    assert_eq!(resources.0.info().unwrap().current_bytes, 256);
    let mut pool = Jpeg2000LanePool::empty(options, Some(resources.clone()));
    pool.initialize(
        &source,
        (plan.slot_width, plan.slot_height),
        1,
        slot,
        1,
        options.max_compressed_bytes,
    )
    .unwrap();
    pool.retire_idle().unwrap();
    assert_eq!(
        resources.0.info().unwrap().current_bytes,
        256,
        "idle trim cleared a foreign quarantine"
    );
    assert!(matches!(
        pool.initialize(
            &source,
            (plan.slot_width, plan.slot_height),
            1,
            slot,
            2,
            options.max_compressed_bytes
        ),
        Err(Error::ResourceLimit(_))
    ));
    drop(pool);
    assert_eq!(resources.0.info().unwrap().pending_free_count, 1);
    assert_eq!(
        observed[0]
            .lock()
            .unwrap()
            .freed
            .iter()
            .filter(|(p, _, _)| *p == foreign as usize)
            .count(),
        1
    );
    drop(resources);
    assert_eq!(cudaFree(foreign), 0);
}

struct Gate {
    entered: AtomicBool,
    released: AtomicBool,
}
unsafe extern "C" fn gate(user: *mut c_void) {
    let gate = &*user.cast::<Gate>();
    gate.entered.store(true, Ordering::Release);
    while !gate.released.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
}
struct ReleaseGate {
    gate: Arc<Gate>,
    context: usize,
    stream: usize,
}
impl Drop for ReleaseGate {
    fn drop(&mut self) {
        self.gate.released.store(true, Ordering::Release);
        // The GPU host callback borrows the gate through stream completion.
        if crate::cuda::with_context(self.context, || {
            crate::cuda::check(
                unsafe { cudaStreamSynchronize(self.stream as *mut c_void) },
                "drain controlled retirement stream",
            )
        })
        .is_err()
        {
            std::process::abort();
        }
    }
}
unsafe fn retirement(context: usize, stream: usize) {
    let (resource, _) = resource(context, Residency::CudaDevice, 256);
    let pointer = resource.allocate(256, 4, stream).unwrap() as usize;
    let gate_owner = Arc::new(Gate {
        entered: AtomicBool::new(false),
        released: AtomicBool::new(false),
    });
    let _release = ReleaseGate {
        gate: Arc::clone(&gate_owner),
        context,
        stream,
    };
    let (cancel_controller, controller_cancelled) = std::sync::mpsc::channel::<()>();
    let controller_gate = Arc::clone(&gate_owner);
    let controller = std::thread::spawn(move || {
        let _ = controller_cancelled.recv_timeout(std::time::Duration::from_secs(60));
        controller_gate.released.store(true, Ordering::Release);
    });
    assert_eq!(
        cudaLaunchHostFunc(
            stream as *mut c_void,
            gate,
            Arc::as_ptr(&gate_owner) as *mut c_void
        ),
        0
    );
    while !gate_owner.entered.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    let retiring = resource.clone();
    let finished = AtomicBool::new(false);
    let result = std::thread::scope(|scope| {
        let _release = ReleaseGate {
            gate: Arc::clone(&gate_owner),
            context,
            stream,
        };
        let finished_ref = &finished;
        let thread = scope.spawn(move || {
            let result = crate::cuda::with_context(context, || {
                retiring.retire(pointer as *mut c_void, 256, 4, stream)
            });
            finished_ref.store(true, Ordering::Release);
            result
        });
        while resource.info().unwrap().pending_free_count == 0 && !finished.load(Ordering::Acquire)
        {
            std::thread::yield_now();
        }
        let check = std::panic::catch_unwind(|| {
            let info = resource.info().unwrap();
            assert_eq!(
                info.current_bytes, 256,
                "pending free released its charge early"
            );
            assert!(matches!(
                resource.allocate(1, 4, stream),
                Err(Error::ResourceLimit(_))
            ));
        });
        gate_owner.released.store(true, Ordering::Release);
        thread.join().unwrap().unwrap();
        check
    });
    drop(cancel_controller);
    controller.join().unwrap();
    result.unwrap();
    assert_eq!(cudaStreamSynchronize(stream as *mut c_void), 0);
    let replacement = resource.allocate(256, 4, stream).unwrap();
    resource.retire(replacement, 256, 4, stream).unwrap();
    assert_eq!(resource.info().unwrap().current_bytes, 0);
}

unsafe fn asynchronous_readiness(context: usize, stream: usize) {
    let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
    let (resources, observed) = pair(context, 64 << 20, 8 << 20);
    let pool_owner = owned_pool(context, &resources, 2);
    let gate = Arc::new(Gate {
        entered: AtomicBool::new(false),
        released: AtomicBool::new(false),
    });
    let mut backing = ptr::null_mut();
    assert_eq!(cudaHostAlloc(&mut backing, 8 << 20, 2), 0);
    observed[0].lock().unwrap().device_async = true;
    observed[1].lock().unwrap().pinned_slab = Some((backing as usize, 8 << 20, 0));
    observed[1].lock().unwrap().readiness_gate = Some(Arc::clone(&gate));
    let mut output = ptr::null_mut();
    assert_eq!(cudaMalloc(&mut output, 128), 0);
    let output_pointer = output as usize;
    let (cancel, cancelled) = std::sync::mpsc::channel::<()>();
    let safety_gate = Arc::clone(&gate);
    let controller = std::thread::spawn(move || {
        let _ = cancelled.recv_timeout(std::time::Duration::from_secs(60));
        safety_gate.released.store(true, Ordering::Release);
    });
    let check = std::thread::scope(|scope| {
        let source_ref = &source;
        let pool_ref = &pool_owner;
        let worker = scope.spawn(move || {
            crate::cuda::with_context(context, || {
                let windows = [Window::new(0, 0, 4, 4)?, Window::new(64, 48, 4, 4)?];
                let output = Jpeg2000BatchOutputSpec::new(
                    output_pointer as *mut u8,
                    2,
                    4,
                    4,
                    4,
                    crate::tiff::NativeSampleType::U8,
                    64,
                    16,
                    4,
                    1,
                    128,
                    Jpeg2000BatchLayout::Bip,
                )?;
                pool_ref.read_many(
                    source_ref,
                    &windows,
                    output,
                    Jpeg2000BatchOptions {
                        context,
                        stream,
                        max_compressed_bytes: 1 << 20,
                        device_scratch: Jpeg2000ScratchLimit::Unknown,
                        pinned_scratch: Jpeg2000ScratchLimit::Unknown,
                        decoder_lanes: 2,
                        arena_capacity_bytes: 0,
                        native_capacity_bytes: 0,
                    },
                    None,
                )
            })
        });
        while !gate.entered.load(Ordering::Acquire) && !worker.is_finished() {
            std::thread::yield_now();
        }
        let check = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // A successful pinned allocation is host-ready by the resource
            // contract. The allocation mutex is released during readiness waits.
            assert!(
                gate.entered.load(Ordering::Acquire),
                "asynchronous provider never reached readiness"
            );
            assert!(
                !gate.released.load(Ordering::Acquire),
                "readiness safety controller released before observation"
            );
            let info = resources.1.info().unwrap();
            assert!(
                !worker.is_finished(),
                "decode/gather returned before pinned mapping readiness"
            );
            assert_eq!(
                info.successful_allocations, 0,
                "pinned map became successful before asynchronous readiness"
            );
        }));
        gate.released.store(true, Ordering::Release);
        let receipt = worker.join().unwrap().unwrap();
        assert_eq!(receipt.request_count, 2);
        check
    });
    drop(cancel);
    controller.join().unwrap();
    assert_eq!(cudaStreamSynchronize(stream as *mut c_void), 0);
    let mut actual = [0u8; 128];
    assert_eq!(cudaMemcpy(actual.as_mut_ptr().cast(), output, 128, 2), 0);
    let pixels = std::fs::read("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip").unwrap();
    let expected: Vec<_> = [(0, 0), (64, 48)]
        .into_iter()
        .flat_map(|(x, y)| {
            let pixels = &pixels;
            (y..y + 4).flat_map(move |row| {
                pixels[(row * 130 + x) * 4..(row * 130 + x + 4) * 4]
                    .iter()
                    .copied()
            })
        })
        .collect();
    assert_eq!(
        actual.as_slice(),
        expected,
        "asynchronous provider decode/gather differs from GDAL"
    );
    drop(pool_owner);
    drop(source);
    assert_eq!(resources.0.info().unwrap().current_bytes, 0);
    assert_eq!(resources.1.info().unwrap().current_bytes, 0);
    drop(resources);
    assert_eq!(cudaFree(output), 0);
    assert_eq!(cudaFreeHost(backing), 0);
    check.unwrap();
}

unsafe fn asynchronous_growth(context: usize, stream: usize) {
    let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
    let (resources, observed) = pair(context, 64 << 20, 8 << 20);
    let configuration = PoolConfig::new(context, &resources, 2, 0, None).unwrap();
    crate::jpeg2000_pool::configure_default(&configuration).unwrap();
    let PoolAcquisition::Acquired(pool_owner) = crate::jpeg2000_pool::lookup_default().unwrap()
    else {
        panic!("unassociated default admission blocked")
    };
    observed[0].lock().unwrap().device_async = true;
    let mut output = ptr::null_mut();
    assert_eq!(cudaMalloc(&mut output, 2 * 110 * 3 * 4), 0);
    let spec = |width, height| {
        Jpeg2000BatchOutputSpec::new(
            output.cast(),
            2,
            width,
            height,
            4,
            crate::tiff::NativeSampleType::U8,
            width * height * 4,
            width * 4,
            4,
            1,
            2 * 110 * 3 * 4,
            Jpeg2000BatchLayout::Bip,
        )
        .unwrap()
    };
    let options = Jpeg2000BatchOptions {
        context,
        stream,
        max_compressed_bytes: 1 << 20,
        device_scratch: Jpeg2000ScratchLimit::Unknown,
        pinned_scratch: Jpeg2000ScratchLimit::Unknown,
        decoder_lanes: 2,
        arena_capacity_bytes: 0,
        native_capacity_bytes: 0,
    };
    let warm_roi = [
        Window::new(0, 0, 110, 3).unwrap(),
        Window::new(1, 45, 110, 3).unwrap(),
    ];
    let warm_tiles = [
        Window::new(0, 0, 4, 4).unwrap(),
        Window::new(64, 48, 4, 4).unwrap(),
    ];
    let bounded = Jpeg2000BatchOptions {
        arena_capacity_bytes: 5280,
        ..options
    };
    assert_eq!(
        cudaMemsetAsync(output, 0xa5, 2640, stream as *mut c_void),
        0
    );
    assert_eq!(cudaStreamSynchronize(stream as *mut c_void), 0);
    let before = resources.0.info().unwrap();
    assert!(matches!(
        pool_owner.submit(&source, &warm_roi, spec(110, 3), bounded, None),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        read_many_device(&source, &warm_roi, spec(110, 3), bounded, None, None),
        Err(Error::InvalidArgument(_))
    ));
    let (mismatched, _) = pair(context, 64 << 20, 8 << 20);
    assert!(matches!(
        read_many_device(
            &source,
            &warm_roi,
            spec(110, 3),
            bounded,
            Some(mismatched),
            None
        ),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(
        resources.0.info().unwrap().allocation_requests,
        before.allocation_requests
    );
    let mut unchanged = vec![0u8; 2640];
    assert_eq!(
        cudaMemcpy(unchanged.as_mut_ptr().cast(), output, 2640, 2),
        0
    );
    assert!(unchanged.iter().all(|byte| *byte == 0xa5));
    read_many_device(&source, &warm_roi, spec(110, 3), options, None, None).unwrap();

    for windows in [
        &warm_roi,
        &warm_roi,
        &warm_tiles,
        &warm_tiles,
        &warm_roi,
        &warm_roi,
    ] {
        pool_owner
            .read_many(
                &source,
                windows,
                spec(windows[0].width(), windows[0].height()),
                options,
                None,
            )
            .unwrap();
    }
    let free_streams: Vec<_> = observed[0]
        .lock()
        .unwrap()
        .freed
        .iter()
        .map(|(_, _, stream)| *stream)
        .collect();
    for recorded in free_streams {
        assert_eq!(cudaStreamSynchronize(recorded as *mut c_void), 0);
    }
    let foreign_bytes = (resources.0.info().unwrap().hard_capacity_bytes
        - resources.0.info().unwrap().current_bytes) as usize;
    let lane = {
        let shared = pool_owner.shared().unwrap();
        let pool = shared.lock().unwrap();
        Arc::clone(&pool.banks[0].lanes[0])
    };
    let reordered = [3, 0, 3, 1];
    let map_bytes = std::mem::size_of_val(&reordered);
    for spare in [map_bytes - 1, map_bytes] {
        let reserved = foreign_bytes - spare;
        let original = resources.0.allocate(reserved, 4, stream).unwrap();
        let result = BandMap::upload(&reordered, options, Arc::clone(&lane), Some(&resources));
        if spare == map_bytes {
            assert_eq!(result.unwrap().allocation.device.bytes, map_bytes);
        } else {
            assert!(matches!(result, Err(Error::ResourceLimit(_))));
        }
        resources.0.retire(original, reserved, 4, stream).unwrap();
        assert_eq!(
            cudaStreamSynchronize(lane.stream().unwrap() as *mut c_void),
            0
        );
        assert_eq!(cudaStreamSynchronize(stream as *mut c_void), 0);
    }
    drop(lane);

    let foreign = resources.0.allocate(foreign_bytes, 4, stream).unwrap();
    assert_eq!(cudaStreamSynchronize(stream as *mut c_void), 0);
    let gate = Arc::new(Gate {
        entered: AtomicBool::new(false),
        released: AtomicBool::new(false),
    });
    observed[0].lock().unwrap().readiness_gate = Some(Arc::clone(&gate));
    let (cancel, cancelled) = std::sync::mpsc::channel::<()>();
    let safety_gate = Arc::clone(&gate);
    let controller = std::thread::spawn(move || {
        let _ = cancelled.recv_timeout(std::time::Duration::from_secs(60));
        safety_gate.released.store(true, Ordering::Release);
    });
    let target = [
        Window::new(0, 0, 110, 3).unwrap(),
        Window::new(1, 45, 110, 3).unwrap(),
    ];
    // Prime the real idle replacement with an exactly full shared ledger.
    // The foreign caller retires its own allocation before codec submission.
    let failures_before = resources.0.info().unwrap().capacity_failures;
    {
        let shared = pool_owner.shared().unwrap();
        let mut pool = shared.lock().unwrap();
        let effective = Jpeg2000BatchOptions {
            arena_capacity_bytes: 5280,
            ..pool.options
        };
        pool.grow(effective, (target[0].width(), target[0].height()), 2, 4)
            .unwrap();
    }
    assert!(
        resources.0.info().unwrap().capacity_failures > failures_before,
        "growth must retire old storage before the gated allocation"
    );
    observed[0].lock().unwrap().held_backing = Some(foreign as usize);
    resources
        .0
        .retire(foreign, foreign_bytes, 4, stream)
        .unwrap();
    assert!(
        !gate.released.load(Ordering::Acquire),
        "foreign retirement waited for new arena readiness"
    );
    let output_pointer = output as usize;
    let finished = AtomicBool::new(false);
    let (started, observed_start) = std::sync::mpsc::channel();
    let check = std::thread::scope(|scope| {
        let source_ref = &source;
        let supplied = resources.clone();
        let finished_ref = &finished;
        let worker = scope.spawn(move || {
            crate::cuda::with_context(context, || {
                let output = Jpeg2000BatchOutputSpec::new(
                    output_pointer as *mut u8,
                    2,
                    110,
                    3,
                    4,
                    crate::tiff::NativeSampleType::U8,
                    1320,
                    440,
                    4,
                    1,
                    2640,
                    Jpeg2000BatchLayout::Bip,
                )?;
                started.send(()).unwrap();
                let result =
                    read_many_device(source_ref, &target, output, bounded, Some(supplied), None);
                finished_ref.store(true, Ordering::Release);
                result
            })
        });
        let check = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            observed_start.recv().unwrap();
            while !gate.entered.load(Ordering::Acquire)
                && !finished.load(Ordering::Acquire)
                && !gate.released.load(Ordering::Acquire)
            {
                std::thread::yield_now();
            }
            assert!(
                gate.entered.load(Ordering::Acquire),
                "growth producer did not reach readiness"
            );
            assert!(
                !gate.released.load(Ordering::Acquire),
                "growth producer was released before its readiness observation"
            );
            assert!(
                !finished.load(Ordering::Acquire),
                "decode/gather completed before asynchronous arena readiness"
            );
            // The independent reference controller needs neither the resource
            // ledger nor the pool lock while the asynchronous producer is held.
            let reference = std::process::Command::new("uv")
                .args([
                    "run",
                    "--project",
                    env!("CARGO_MANIFEST_DIR"),
                    "--no-sync",
                    "python",
                    "-c",
                    r#"
from osgeo import gdal
import numpy as np
from pathlib import Path
assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
gdal.UseExceptions()
p = Path('tests/data/jpeg2000/raw_u8_c4_tiled.j2k')
dataset = gdal.OpenEx(str(p), gdal.OF_RASTER, allowed_drivers=['JP2OpenJPEG'])
assert dataset is not None
actual = dataset.ReadAsArray().transpose(1, 2, 0)
expected = np.fromfile(p.with_suffix('.oracle.bip'), dtype=np.uint8).reshape(98, 130, 4)
np.testing.assert_array_equal(actual, expected)
"#,
                ])
                .output()
                .unwrap();
            assert!(
                reference.status.success(),
                "independent GDAL verification failed: {}",
                String::from_utf8_lossy(&reference.stderr)
            );
        }));
        gate.released.store(true, Ordering::Release);
        let receipt = worker.join().unwrap().unwrap();
        assert_eq!(receipt.request_count, 2);
        check
    });
    drop(cancel);
    controller.join().unwrap();
    assert_eq!(cudaStreamSynchronize(stream as *mut c_void), 0);
    let mut actual = vec![0u8; 2640];
    assert_eq!(cudaMemcpy(actual.as_mut_ptr().cast(), output, 2640, 2), 0);
    let pixels = std::fs::read("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip").unwrap();
    let expected: Vec<_> = [(0, 0), (1, 45)]
        .into_iter()
        .flat_map(|(x, y)| {
            let pixels = &pixels;
            (y..y + 3).flat_map(move |row| {
                pixels[(row * 130 + x) * 4..(row * 130 + x + 110) * 4]
                    .iter()
                    .copied()
            })
        })
        .collect();
    assert_eq!(
        actual, expected,
        "asynchronous growth decode/gather differs from GDAL"
    );
    crate::jpeg2000_pool::shutdown_default().unwrap();
    drop(pool_owner);
    drop(source);
    assert_eq!(resources.0.info().unwrap().current_bytes, 0);
    assert_eq!(resources.1.info().unwrap().current_bytes, 0);
    drop(resources);
    assert_eq!(cudaFree(output), 0);
    assert_eq!(cudaFree(foreign), 0);
    check.unwrap();
}

// On-demand GPU coverage: exact pixels use the GDAL 3.8.4 fixture oracles.
#[test]
#[ignore = "requires CUDA/nvJPEG2000 and exclusive GPU admission"]
fn shared_pool_admission_rebinding_and_shutdown() {
    extern "C" {
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
        fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
        fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
    }
    unsafe {
        assert_eq!(cudaSetDevice(0), 0);
        let mut context = ptr::null_mut();
        assert_eq!(cuCtxGetCurrent(&mut context), 0);
        let context = context as usize;
        let mut streams = [ptr::null_mut(); 2];
        for stream in &mut streams {
            assert_eq!(cudaStreamCreateWithFlags(stream, 1), 0);
        }
        let (resources, observed) = pair(context, 64 << 20, 8 << 20);
        let admission = crate::memory_resource::MemoryAdmission::try_new(64 << 20, 1).unwrap();
        let config = PoolConfig::new(context, &resources, 2, 0, Some(&admission)).unwrap();
        let pool = match Pool::create(&config).unwrap() {
            PoolAcquisition::Acquired(pool) => pool,
            PoolAcquisition::WouldBlock => panic!("initial pool admission blocked"),
        };
        assert!(matches!(
            Pool::create(&config),
            Ok(PoolAcquisition::WouldBlock)
        ));
        assert_eq!(
            observed_bytes(&observed[0]),
            0,
            "construction allocated device backing"
        );
        assert_eq!(
            observed_bytes(&observed[1]),
            0,
            "construction allocated pinned backing"
        );
        let info = pool.info().unwrap();
        assert_eq!(info.warmed_lanes, 0);
        assert_eq!(info.decoder_lanes, 2);
        assert_eq!(info.lane_ceiling, 2);
        assert_eq!(pool.config().unwrap().context(), context);
        assert_eq!(info.device.hard_capacity_bytes, 64 << 20);
        assert_eq!(info.pinned.hard_capacity_bytes, 8 << 20);
        assert_eq!(
            pool.config().unwrap().device_ordinal(),
            info.device.device_ordinal
        );
        assert_eq!(
            pool.config().unwrap().device_records(),
            info.device.record_capacity
        );
        assert_eq!(
            pool.config().unwrap().pinned_records(),
            info.pinned.record_capacity
        );
        pool.trim().unwrap();
        assert_eq!(cuCtxSetCurrent(ptr::null_mut()), 0);
        let drift = pool.require_current();
        assert_eq!(cuCtxSetCurrent(context as *mut c_void), 0);
        assert!(matches!(drift, Err(Error::InvalidArgument(_))));
        let reader = pool.clone();
        drop(pool);
        // The fixed N lease covers all references and submissions until final cleanup.
        assert_eq!(admission.info().unwrap().current_bytes, 64 << 20);
        assert_eq!(admission.info().unwrap().live_leases, 1);
        let source_a = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
        let source_b = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c1.j2k").unwrap();
        let window = Window::new(1, 2, 4, 4).unwrap();
        let mut outputs = [ptr::null_mut(); 3];
        for output in &mut outputs {
            assert_eq!(cudaMalloc(output, 64), 0);
        }
        let output = |index: usize, bands: usize| {
            Jpeg2000BatchOutputSpec::new(
                outputs[index].cast(),
                1,
                4,
                4,
                bands,
                crate::tiff::NativeSampleType::U8,
                16 * bands,
                4 * bands,
                bands,
                1,
                16 * bands,
                Jpeg2000BatchLayout::Bip,
            )
            .unwrap()
        };
        let options = |index: usize| Jpeg2000BatchOptions {
            context,
            stream: streams[index % 2] as usize,
            max_compressed_bytes: 1 << 20,
            device_scratch: Jpeg2000ScratchLimit::Unknown,
            pinned_scratch: Jpeg2000ScratchLimit::Unknown,
            decoder_lanes: 0,
            arena_capacity_bytes: 0,
            native_capacity_bytes: 0,
        };
        assert!(matches!(
            reader.submit(
                &source_a,
                &[window],
                output(0, 4),
                Jpeg2000BatchOptions {
                    decoder_lanes: 1,
                    ..options(0)
                },
                None
            ),
            Err(Error::InvalidArgument(_))
        ));
        for incompatible in [
            Jpeg2000BatchOptions {
                native_capacity_bytes: 1,
                ..options(0)
            },
            Jpeg2000BatchOptions {
                arena_capacity_bytes: 1,
                ..options(0)
            },
            Jpeg2000BatchOptions {
                device_scratch: Jpeg2000ScratchLimit::explicit(4).unwrap(),
                ..options(0)
            },
            Jpeg2000BatchOptions {
                pinned_scratch: Jpeg2000ScratchLimit::explicit(4).unwrap(),
                ..options(0)
            },
            Jpeg2000BatchOptions {
                max_compressed_bytes: 0,
                ..options(0)
            },
            Jpeg2000BatchOptions {
                context: 0,
                ..options(0)
            },
        ] {
            assert!(matches!(
                reader.submit(&source_a, &[window], output(0, 4), incompatible, None),
                Err(Error::InvalidArgument(_))
            ));
        }
        let mut a = reader
            .submit(&source_a, &[window], output(0, 4), options(0), None)
            .unwrap()
            .pending()
            .unwrap();
        assert_eq!(cuCtxSetCurrent(ptr::null_mut()), 0);
        let drift = a.query();
        assert_eq!(cuCtxSetCurrent(context as *mut c_void), 0);
        assert!(matches!(drift, Err(Error::InvalidArgument(_))));
        let mut b = reader
            .submit(&source_b, &[window], output(1, 1), options(1), None)
            .unwrap()
            .pending()
            .unwrap();
        let wake = match reader
            .submit(&source_a, &[window], output(2, 4), options(0), None)
            .unwrap()
        {
            BatchSubmission::Busy(wake) => wake,
            BatchSubmission::Submitted(_) => panic!("third bank acquired"),
        };
        assert_eq!(reader.info().unwrap().pending_banks, 2);
        b.complete().unwrap();
        wake.wait().unwrap();
        let mut again = reader
            .submit(&source_a, &[window], output(2, 4), options(1), None)
            .unwrap()
            .pending()
            .unwrap();
        let a_width = source_a.info().width;
        let b_width = source_b.info().width;
        drop(source_a);
        drop(source_b);
        reader.begin_shutdown().unwrap();
        assert!(reader.info().unwrap().shutdown);
        let closed_source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c1.j2k").unwrap();
        assert!(matches!(
            reader.submit(&closed_source, &[window], output(1, 1), options(1), None),
            Err(Error::InvalidArgument(_))
        ));
        drop(closed_source);
        drop(reader);
        assert_eq!(admission.info().unwrap().current_bytes, 64 << 20);
        a.complete().unwrap();
        again.complete().unwrap();
        assert_eq!(
            admission.info().unwrap().current_bytes,
            64 << 20,
            "availability must retain the pool reservation"
        );
        drop(wake);
        assert_eq!(
            admission.info().unwrap().current_bytes,
            0,
            "final native cleanup retained admission"
        );
        assert_eq!(resources.0.info().unwrap().current_bytes, 0);
        assert_eq!(resources.1.info().unwrap().current_bytes, 0);
        for (index, stem, width, bands) in [
            (0, "raw_u8_c4_tiled", a_width, 4),
            (1, "raw_u8_c1", b_width, 1),
            (2, "raw_u8_c4_tiled", a_width, 4),
        ] {
            let oracle = std::fs::read(format!("tests/data/jpeg2000/{stem}.oracle.bip")).unwrap();
            let expected: Vec<_> = (2..6)
                .flat_map(|y| {
                    oracle[(y * width + 1) * bands..(y * width + 5) * bands]
                        .iter()
                        .copied()
                })
                .collect();
            let mut actual = vec![0; expected.len()];
            assert_eq!(
                cudaMemcpy(actual.as_mut_ptr().cast(), outputs[index], actual.len(), 2),
                0
            );
            assert_eq!(actual, expected, "shared binding {stem} differs from GDAL");
        }
        for output in outputs {
            assert_eq!(cudaFree(output), 0);
        }
        let growing = match Pool::create(&config).unwrap() {
            PoolAcquisition::Acquired(pool) => pool,
            PoolAcquisition::WouldBlock => panic!("completed owner retained admission"),
        };
        let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
        let mut growing_output = ptr::null_mut();
        assert_eq!(cudaMalloc(&mut growing_output, 128), 0);
        let spec = |count| {
            Jpeg2000BatchOutputSpec::new(
                growing_output.cast(),
                count,
                4,
                4,
                4,
                crate::tiff::NativeSampleType::U8,
                64,
                16,
                4,
                1,
                128,
                Jpeg2000BatchLayout::Bip,
            )
            .unwrap()
        };
        let windows = [
            Window::new(0, 0, 4, 4).unwrap(),
            Window::new(64, 48, 4, 4).unwrap(),
        ];
        growing
            .read_many(&source, &windows[..1], spec(1), options(0), None)
            .unwrap();
        assert_eq!(growing.info().unwrap().warmed_lanes, 1);
        growing
            .read_many(&source, &windows, spec(2), options(1), None)
            .unwrap();
        assert_eq!(
            growing.info().unwrap().warmed_lanes,
            2,
            "useful growth lost the immutable ceiling"
        );
        let mut other_output = ptr::null_mut();
        assert_eq!(cudaMalloc(&mut other_output, 128), 0);
        let addresses = [growing_output as usize, other_output as usize];
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for (index, address) in addresses.into_iter().enumerate() {
                let pool = growing.clone();
                let source = &source;
                let windows = &windows;
                let operation = options(index);
                workers.push(scope.spawn(move || {
                    crate::cuda::with_context(context, || {
                        let output = Jpeg2000BatchOutputSpec::new(
                            address as *mut u8,
                            2,
                            4,
                            4,
                            4,
                            crate::tiff::NativeSampleType::U8,
                            64,
                            16,
                            4,
                            1,
                            128,
                            Jpeg2000BatchLayout::Bip,
                        )?;
                        pool.read_many(source, windows, output, operation, None)
                    })
                }));
            }
            for worker in workers {
                worker.join().unwrap().unwrap();
            }
        });
        let oracle = std::fs::read("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip").unwrap();
        let expected: Vec<_> = windows
            .iter()
            .flat_map(|w| {
                (w.y()..w.y() + 4).flat_map(|y| {
                    oracle[(y * source.info().width + w.x()) * 4
                        ..(y * source.info().width + w.x() + 4) * 4]
                        .iter()
                        .copied()
                })
            })
            .collect();
        for address in addresses {
            let mut actual = [0u8; 128];
            assert_eq!(
                cudaMemcpy(actual.as_mut_ptr().cast(), address as *mut c_void, 128, 2),
                0
            );
            assert_eq!(
                actual.as_slice(),
                expected,
                "concurrent shared pool differs from GDAL"
            );
        }
        assert_eq!(cudaFree(other_output), 0);
        growing.trim().unwrap();
        assert_eq!(growing.info().unwrap().warmed_lanes, 0);
        assert_eq!(resources.0.info().unwrap().current_bytes, 0);
        assert_eq!(
            admission.info().unwrap().current_bytes,
            64 << 20,
            "trim released the owner reservation"
        );
        drop(growing);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        drop(source);
        assert_eq!(cudaFree(growing_output), 0);
        drop(resources);
        for stream in streams {
            assert_eq!(cudaStreamDestroy(stream), 0);
        }
    }
}
