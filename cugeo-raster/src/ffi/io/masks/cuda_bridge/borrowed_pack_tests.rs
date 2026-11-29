// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::cuda::test_runtime::{self as runtime, DeviceBuffer, PrimaryContext, Stream};
use crate::io::masks::cuda_compute::mask_cuda_tests::packed_resource;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

extern "C" {
    fn dlsym(handle: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
    fn cugeo_raster_memory_resource_test_inject_event_record_failures(count: u32);
}

unsafe fn symbol(name: &std::ffi::CStr) -> *mut c_void {
    let value = dlsym(ptr::null_mut(), name.as_ptr());
    assert!(
        !value.is_null(),
        "qualification requires observer symbol {name:?}"
    );
    value
}
fn begin() {
    unsafe {
        std::mem::transmute::<*mut c_void, extern "C" fn()>(symbol(c"cugeo_test_mask_wait_begin"))()
    }
}
fn observed_waits() -> u64 {
    unsafe {
        std::mem::transmute::<*mut c_void, extern "C" fn() -> u64>(symbol(
            c"cugeo_test_mask_all_wait_count",
        ))()
    }
}
fn error() -> CError {
    let mut value: CError = unsafe { std::mem::zeroed() };
    value.abi_size = std::mem::size_of::<CError>() as u32;
    value
}
fn raster(buffer: &DeviceBuffer, width: usize, height: usize, pitch: usize) -> CNativeRasterV1 {
    CNativeRasterV1 {
        abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
        flags: 0,
        sample_type: 1,
        residency: 3,
        data: buffer.pointer,
        extent_bytes: buffer.bytes,
        width,
        height,
        bands: 1,
        row_stride_bytes: pitch,
        pixel_stride_bytes: 1,
        band_stride_bytes: 1,
        reserved: [0; 4],
    }
}
fn pack(
    source: &DeviceBuffer,
    output: &DeviceBuffer,
    context: usize,
    stream: usize,
    pitch: usize,
) -> *mut CMaskCudaExecution {
    let input = raster(source, 9, 2, 9);
    let destination = raster(output, 2, 2, pitch);
    let options = CMaskCudaOptions {
        abi_size: std::mem::size_of::<CMaskCudaOptions>() as u32,
        flags: 0,
        context,
        stream,
        memory_budget_bytes: 1 << 20,
        retained_device_bytes: source.bytes + output.bytes,
    };
    let mut execution = ptr::null_mut();
    assert_eq!(
        unsafe {
            cugeo_raster_mask_cuda_pack(
                &input,
                &destination,
                &options,
                &mut execution,
                &mut error(),
            )
        },
        0
    );
    assert!(!execution.is_null());
    execution
}
fn receipt(execution: *mut CMaskCudaExecution) -> CMaskCudaReceipt {
    let mut facts: CMaskCudaReceipt = unsafe { std::mem::zeroed() };
    facts.abi_size = std::mem::size_of::<CMaskCudaReceipt>() as u32;
    assert_eq!(
        unsafe { cugeo_raster_mask_cuda_get_receipt(execution, &mut facts, &mut error()) },
        0
    );
    facts
}

#[test]
#[ignore = "requires CUDA and mask wait observer; public borrowed staging qualification"]
fn borrowed_pack_public_span_budget_bytes_receipts_and_early_release() {
    let context = PrimaryContext::retain(0);
    let producer = Stream::non_blocking();
    let stream = Stream::non_blocking();
    let source = DeviceBuffer::new(18);
    let output = DeviceBuffer::new(4);
    let values = [
        0u8, 1, 128, 255, 0, 128, 1, 255, 128, 255, 0, 0, 1, 0, 128, 0, 0, 0,
    ];
    runtime::check_runtime(
        unsafe {
            runtime::cudaMemcpyAsync(
                source.pointer,
                values.as_ptr().cast(),
                values.len(),
                1,
                stream.raw() as *mut c_void,
            )
        },
        "upload pack samples",
    );
    let mut execution = pack(&source, &output, context.raw(), stream.raw(), 2);
    let drops = Arc::new(AtomicUsize::new(0));
    let (resource, backing) = packed_resource(context.raw(), false, &drops, 8192, 4096);
    let pointer = resource
        .allocate(8, 1, producer.raw())
        .unwrap()
        .cast::<u8>();
    unsafe {
        std::ptr::write_bytes(backing.pinned, 93, backing.bytes);
    }
    let foreign_drops = Arc::new(AtomicUsize::new(0));
    let (foreign, foreign_backing) =
        packed_resource(context.raw(), false, &foreign_drops, 8192, 4096);
    let handle = CMemoryResource {
        resource: resource.clone(),
    };
    let wrong = CMemoryResource {
        resource: foreign.clone(),
    };
    let before = receipt(execution);
    let exact =
        before.retained_device_bytes as usize + before.retained_host_bytes as usize + backing.bytes;
    // The public receipt charges the complete retained backing, independent of
    // its resource's smaller quota and the borrowed logical allocation span.
    for (owner, destination, extent, retained, budget, code) in [
        (&handle, pointer, 8, backing.bytes, exact - 1, 8),
        (&handle, pointer, 8, 4096, exact, 3),
        (&handle, pointer, 8, backing.bytes - 1, exact, 3),
        (&wrong, pointer, 8, backing.bytes, exact, 1),
        (
            &handle,
            unsafe { pointer.add(1) },
            7,
            backing.bytes,
            exact,
            1,
        ),
        (&handle, pointer, 3, backing.bytes, exact, 3),
        (&handle, pointer, 9, backing.bytes, exact, 8),
    ] {
        begin();
        assert_eq!(
            unsafe {
                cugeo_raster_mask_cuda_download_packed(
                    execution,
                    owner,
                    destination,
                    extent,
                    retained,
                    budget,
                    &mut error(),
                )
            },
            code
        );
        assert_eq!(observed_waits(), 0);
        assert!(
            unsafe { std::slice::from_raw_parts(backing.pinned.cast::<u8>(), backing.bytes) }
                .iter()
                .all(|v| *v == 93)
        );
        assert_eq!(receipt(execution).device_to_host_bytes, 0);
    }
    let padded = DeviceBuffer::new(6);
    let mut pitched = pack(&source, &padded, context.raw(), stream.raw(), 3);
    begin();
    assert_eq!(
        unsafe {
            cugeo_raster_mask_cuda_download_packed(
                pitched,
                &handle,
                pointer,
                8,
                backing.bytes,
                1 << 20,
                &mut error(),
            )
        },
        2
    );
    assert_eq!(observed_waits(), 0);
    assert_eq!(receipt(pitched).device_to_host_bytes, 0);
    assert_eq!(
        unsafe { cugeo_raster_mask_cuda_close(&mut pitched, &mut error()) },
        0
    );
    begin();
    assert_eq!(
        unsafe {
            cugeo_raster_mask_cuda_download_packed(
                execution,
                &handle,
                pointer,
                8,
                backing.bytes,
                exact,
                &mut error(),
            )
        },
        0
    );
    assert_eq!(observed_waits(), 0);
    let facts = receipt(execution);
    assert_eq!(
        facts.pinned_resource_host_waits_total,
        resource.host_waits().unwrap()
    );
    assert_eq!(facts.retained_pinned_host_bytes, 8192);
    assert_eq!(facts.pinned_host_bytes, 4);
    assert_eq!(facts.device_to_host_bytes, 4);
    assert_eq!(resource.info().unwrap().allocation_requests, 1);
    drop(handle);
    drop(resource);
    drop(backing);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(
        unsafe { cugeo_raster_mask_cuda_wait(execution, &mut error()) },
        0
    );
    let after = receipt(execution);
    assert_eq!(after.host_waits - before.host_waits, observed_waits());
    let mut bytes = ptr::null();
    let mut size = 0;
    assert_eq!(
        unsafe {
            cugeo_raster_mask_cuda_packed_bytes(execution, &mut bytes, &mut size, &mut error())
        },
        0
    );
    let expected: Vec<u8> = values
        .chunks(9)
        .flat_map(|row| {
            row.chunks(8).map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0)
                    .map(|(i, _)| 1u8 << (7 - i))
                    .sum::<u8>()
            })
        })
        .collect();
    assert_eq!(unsafe { std::slice::from_raw_parts(bytes, size) }, expected);
    assert!(
        unsafe { std::slice::from_raw_parts(bytes.add(size), 8192 - size) }
            .iter()
            .all(|v| *v == 93)
    );
    assert_eq!(
        unsafe { cugeo_raster_mask_cuda_wait(execution, &mut error()) },
        0
    );
    assert_eq!(receipt(execution).host_waits, after.host_waits);
    assert_eq!(
        unsafe { cugeo_raster_mask_cuda_close(&mut execution, &mut error()) },
        0
    );
    assert!(execution.is_null());
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    drop(wrong);
    drop(foreign);
    drop(foreign_backing);
    assert_eq!(foreign_drops.load(Ordering::SeqCst), 1);
}

#[test]
#[ignore = "requires CUDA and mask wait observer; resource span and actual failure-wait qualification"]
fn borrowed_pack_resource_span_states_context_and_actual_waits() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let drops = Arc::new(AtomicUsize::new(0));
    let (mut resource, backing) = packed_resource(context.raw(), false, &drops, 8192, 4096);
    begin();
    unsafe {
        cugeo_raster_memory_resource_test_inject_event_record_failures(1);
    }
    assert!(matches!(
        resource.allocate(8, 1, stream.raw()),
        Err(Error::Cuda(_))
    ));
    let actual = observed_waits();
    assert!(actual > 0);
    assert_eq!(resource.host_waits().unwrap(), actual);
    let pointer = resource.allocate(8, 1, stream.raw()).unwrap();
    assert!(resource.validate_active_span(pointer, 8, 1).is_ok());
    assert!(matches!(
        resource.validate_active_span(pointer, 9, 1),
        Err(Error::ResourceLimit(_))
    ));
    assert!(matches!(
        resource.validate_active_span(pointer, 8, 2),
        Err(Error::InvalidArgument(_))
    ));
    runtime::check_driver(
        unsafe { runtime::cuCtxSetCurrent(ptr::null_mut()) },
        "clear current context",
    );
    let rejected = resource.validate_active_span(pointer, 8, 1);
    runtime::check_driver(
        unsafe { runtime::cuCtxSetCurrent(context.raw() as *mut c_void) },
        "restore context",
    );
    assert!(matches!(rejected, Err(Error::CudaUnavailable(_))));
    begin();
    let previous = resource.host_waits().unwrap();
    resource.order_allocation(pointer, stream.raw()).unwrap();
    assert_eq!(resource.host_waits().unwrap(), previous);
    assert_eq!(observed_waits(), 0);
    unsafe {
        resource.free(pointer, 8, 1, stream.raw()).unwrap();
    }
    assert!(matches!(
        resource.validate_active_span(pointer, 8, 1),
        Err(Error::InvalidArgument(_))
    ));
    runtime::check_runtime(
        unsafe { runtime::cudaStreamSynchronize(stream.raw() as *mut c_void) },
        "complete caller free",
    );
    assert_eq!(resource.info().unwrap().current_bytes, 0);
    let pointer = resource.allocate(8, 1, stream.raw()).unwrap();
    begin();
    let previous = resource.host_waits().unwrap();
    unsafe {
        cugeo_raster_memory_resource_test_inject_event_record_failures(1);
    }
    assert!(matches!(
        unsafe { resource.free(pointer, 8, 1, stream.raw()) },
        Err(Error::Cuda(_))
    ));
    assert_eq!(resource.host_waits().unwrap() - previous, observed_waits());
    assert!(observed_waits() > 0);
    assert!(matches!(
        resource.validate_active_span(pointer, 8, 1),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(resource.close(), Err(Error::Buffer(_))));
    drop(resource);
    drop(backing);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    let (mut closed, backing) = packed_resource(context.raw(), false, &drops, 8192, 4096);
    closed.close().unwrap();
    assert!(matches!(
        closed.validate_active_span(backing.pinned, 8, 1),
        Err(Error::InvalidArgument(_))
    ));
    drop(closed);
    drop(backing);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
#[ignore = "requires CUDA, copy observer and existing record-failure boundary"]
fn borrowed_pack_copy_and_record_failures_drain_without_freeing_lease() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let source = DeviceBuffer::new(18);
    let output = DeviceBuffer::new(4);
    runtime::check_runtime(
        unsafe { runtime::cudaMemsetAsync(source.pointer, 128, 18, stream.raw() as *mut c_void) },
        "initialize nonzero mask",
    );
    let copy_control: extern "C" fn(u32) =
        unsafe { std::mem::transmute(symbol(c"cugeo_test_mask_copy_begin")) };
    let record_control: extern "C" fn(usize, u32) =
        unsafe { std::mem::transmute(symbol(c"cugeo_test_affine_record_failure")) };
    let copied: extern "C" fn() -> u64 =
        unsafe { std::mem::transmute(symbol(c"cugeo_test_mask_copy_bytes")) };
    for record_failure in [false, true] {
        let mut execution = pack(&source, &output, context.raw(), stream.raw(), 2);
        let drops = Arc::new(AtomicUsize::new(0));
        let (resource, backing) = packed_resource(context.raw(), false, &drops, 8192, 4096);
        let pointer = resource.allocate(8, 1, stream.raw()).unwrap().cast::<u8>();
        unsafe {
            std::ptr::write_bytes(backing.pinned, 93, backing.bytes);
        }
        let handle = CMemoryResource {
            resource: resource.clone(),
        };
        begin();
        copy_control(u32::from(!record_failure));
        record_control(stream.raw(), u32::from(record_failure));
        let release = record_failure.then(|| {
            let release_gate: unsafe extern "C" fn() =
                unsafe { std::mem::transmute(symbol(c"cugeo_test_release_gather_gate")) };
            std::thread::spawn(move || unsafe { release_gate() })
        });
        let status = unsafe {
            cugeo_raster_mask_cuda_download_packed(
                execution,
                &handle,
                pointer,
                8,
                backing.bytes,
                1 << 20,
                &mut error(),
            )
        };
        if let Some(release) = release {
            release.join().unwrap();
        }
        record_control(0, 0);
        let observed_copy = copied();
        copy_control(0);
        assert_eq!(status, 6);
        let facts = receipt(execution);
        assert_eq!(facts.host_waits, observed_waits());
        assert!(facts.host_waits > 0);
        assert_eq!(
            facts.device_to_host_bytes,
            if record_failure { 4 } else { 0 }
        );
        assert_eq!(facts.device_to_host_bytes, observed_copy);
        // A failed record follows a real copy; a rejected copy changes no bytes.
        let expected: &[u8] = if record_failure {
            &[255, 128, 255, 128]
        } else {
            &[93; 4]
        };
        assert_eq!(unsafe { std::slice::from_raw_parts(pointer, 4) }, expected);
        assert!(
            unsafe { std::slice::from_raw_parts(pointer.add(4), 8192 - 4) }
                .iter()
                .all(|v| *v == 93)
        );
        assert_eq!(resource.info().unwrap().current_bytes, 8);
        assert_eq!(resource.info().unwrap().allocation_requests, 1);
        let mut bytes = ptr::null();
        let mut size = 0;
        assert_eq!(
            unsafe {
                cugeo_raster_mask_cuda_packed_bytes(execution, &mut bytes, &mut size, &mut error())
            },
            1
        );
        assert!(bytes.is_null());
        assert_eq!(size, 0);
        assert_eq!(
            unsafe { cugeo_raster_mask_cuda_close(&mut execution, &mut error()) },
            0
        );
        assert_eq!(resource.info().unwrap().current_bytes, 8);
        unsafe {
            resource.free(pointer.cast(), 8, 1, stream.raw()).unwrap();
        }
        runtime::check_runtime(
            unsafe { runtime::cudaStreamSynchronize(stream.raw() as *mut c_void) },
            "complete staging owner free",
        );
        assert_eq!(resource.info().unwrap().current_bytes, 0);
        drop(handle);
        drop(resource);
        drop(backing);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
    copy_control(0);
}

#[test]
#[ignore = "requires CUDA and mask wait observer; pending borrowed D2H and resource lifetime"]
fn borrowed_pack_pending_copy_exposes_no_host_bytes_or_early_release() {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    #[derive(PartialEq)]
    enum Phase {
        InCall,
        CheckingPending,
        Released,
    }
    struct Gate {
        released: AtomicBool,
        phase: Mutex<Phase>,
        changed: Condvar,
    }
    extern "C" {
        fn cudaLaunchHostFunc(
            stream: *mut c_void,
            callback: unsafe extern "C" fn(*mut c_void),
            owner: *mut c_void,
        ) -> i32;
    }
    unsafe extern "C" fn hold(owner: *mut c_void) {
        let gate = Arc::from_raw(owner.cast::<Gate>());
        while !gate.released.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    }
    struct Release {
        gate: Arc<Gate>,
        worker: Option<std::thread::JoinHandle<()>>,
        execution: *mut CMaskCudaExecution,
    }
    impl Release {
        fn new(execution: *mut CMaskCudaExecution) -> Self {
            let gate = Arc::new(Gate {
                released: AtomicBool::new(false),
                phase: Mutex::new(Phase::InCall),
                changed: Condvar::new(),
            });
            let escape = Arc::clone(&gate);
            let worker = std::thread::spawn(move || {
                let phase = escape.phase.lock().unwrap_or_else(|e| e.into_inner());
                let (mut phase, _) = escape
                    .changed
                    .wait_timeout_while(phase, Duration::from_secs(1), |phase| {
                        *phase == Phase::InCall
                    })
                    .unwrap_or_else(|e| e.into_inner());
                if *phase == Phase::InCall {
                    *phase = Phase::Released;
                    escape.released.store(true, Ordering::Release);
                }
            });
            Self {
                gate,
                worker: Some(worker),
                execution,
            }
        }
        fn claim_pending(&self) -> bool {
            let mut phase = self.gate.phase.lock().unwrap_or_else(|e| e.into_inner());
            if *phase != Phase::InCall {
                return false;
            }
            *phase = Phase::CheckingPending;
            self.gate.changed.notify_all();
            true
        }
        fn release(&mut self) {
            *self.gate.phase.lock().unwrap_or_else(|e| e.into_inner()) = Phase::Released;
            self.gate.released.store(true, Ordering::Release);
            self.gate.changed.notify_all();
            if let Some(worker) = self.worker.take() {
                worker.join().expect("CPU release worker panicked");
            }
        }
    }
    impl Drop for Release {
        fn drop(&mut self) {
            self.release();
            if !self.execution.is_null() {
                unsafe { cugeo_raster_mask_cuda_release(self.execution) };
            }
        }
    }
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let source = DeviceBuffer::new(18);
    let output = DeviceBuffer::new(4);
    runtime::check_runtime(
        unsafe { runtime::cudaMemsetAsync(source.pointer, 128, 18, stream.raw() as *mut c_void) },
        "initialize source",
    );
    let execution = pack(&source, &output, context.raw(), stream.raw(), 2);
    let drops = Arc::new(AtomicUsize::new(0));
    let (resource, backing) = packed_resource(context.raw(), false, &drops, 8192, 4096);
    let pointer = resource.allocate(8, 1, stream.raw()).unwrap().cast::<u8>();
    let handle = CMemoryResource {
        resource: resource.clone(),
    };
    let mut release = Release::new(execution);
    unsafe { std::ptr::write_bytes(backing.pinned, 93, backing.bytes) };
    let callback_owner = Arc::into_raw(Arc::clone(&release.gate)).cast_mut().cast();
    let launched = unsafe { cudaLaunchHostFunc(stream.raw() as *mut c_void, hold, callback_owner) };
    if launched != 0 {
        unsafe { drop(Arc::from_raw(callback_owner.cast::<Gate>())) };
    }
    runtime::check_runtime(launched, "gate pending encoded copy");
    begin();
    assert_eq!(
        unsafe {
            cugeo_raster_mask_cuda_download_packed(
                release.execution,
                &handle,
                pointer,
                8,
                backing.bytes,
                1 << 20,
                &mut error(),
            )
        },
        0
    );
    drop(handle);
    drop(resource);
    drop(backing);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    let mut bytes = ptr::null();
    let mut size = 0;
    let held = release.claim_pending();
    let code = unsafe {
        cugeo_raster_mask_cuda_packed_bytes(release.execution, &mut bytes, &mut size, &mut error())
    };
    eprintln!(
        "{{\"borrowed_pack_copy_mode\":\"{}\"}}",
        if held {
            "held-pending"
        } else {
            "independent-release"
        }
    );
    if held {
        assert_eq!(code, 3);
        assert!(bytes.is_null());
        assert_eq!(size, 0);
        assert!(!release.gate.released.load(Ordering::Acquire));
    } else {
        assert!(code == 0 || code == 3);
        if code == 0 {
            assert_eq!(
                unsafe { std::slice::from_raw_parts(bytes, size) },
                [255, 128, 255, 128]
            );
        } else {
            assert!(bytes.is_null());
            assert_eq!(size, 0);
        }
    }
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(receipt(release.execution).host_waits, 0);
    assert_eq!(observed_waits(), 0);
    release.release();
    assert_eq!(
        unsafe { cugeo_raster_mask_cuda_wait(release.execution, &mut error()) },
        0
    );
    assert_eq!(
        unsafe {
            cugeo_raster_mask_cuda_packed_bytes(
                release.execution,
                &mut bytes,
                &mut size,
                &mut error(),
            )
        },
        0
    );
    assert_eq!(
        unsafe { std::slice::from_raw_parts(bytes, size) },
        [255, 128, 255, 128]
    );
    assert!(
        unsafe { std::slice::from_raw_parts(bytes.add(size), 8192 - size) }
            .iter()
            .all(|value| *value == 93)
    );
    assert_eq!(receipt(release.execution).host_waits, observed_waits());
    assert_eq!(
        unsafe { cugeo_raster_mask_cuda_close(&mut release.execution, &mut error()) },
        0
    );
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}
