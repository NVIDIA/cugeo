// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand ordering with equal per-thread-default tags on distinct host threads.
use super::{cudaHostAlloc, options, read, upload, PinnedField};
use crate::codec_test_support::{cuda_ok, DeviceAllocation, TestStream};
use crate::cuda;
use crate::geolocation::{
    CoordinateView, Coordinates, CudaIo, CudaPlan, GeolocationGrid, Registration,
    RegistrationConvention,
};
use crate::memory::{RasterView, RasterViewMut, Residency};
use crate::{DataType, GeoGrid, Interpolation};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
extern "C" {
    fn cudaLaunchHostFunc(
        stream: *mut c_void,
        function: unsafe extern "C" fn(*mut c_void),
        data: *mut c_void,
    ) -> i32;
}
struct Gate {
    entered: AtomicBool,
    release: AtomicBool,
    forced: AtomicBool,
}
unsafe extern "C" fn hold(data: *mut c_void) {
    let gate = unsafe { &*data.cast::<Gate>() };
    gate.entered.store(true, Ordering::Release);
    while !gate.release.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
}
struct Release {
    gate: Arc<Gate>,
    timer: Arc<(Mutex<bool>, Condvar)>,
}
impl Drop for Release {
    fn drop(&mut self) {
        self.gate.release.store(true, Ordering::Release);
        *self.timer.0.lock().unwrap() = true;
        self.timer.1.notify_one();
    }
}
#[test]
#[ignore = "requires admitted CUDA; producer event and explicit per-thread-default streams"]
fn independent_producer_event_with_equal_default_tags() {
    let stream = TestStream::non_blocking();
    let context = cuda::current_context().unwrap();
    let crs = crate::Crs::from_epsg(4326).unwrap();
    let axis = [0., 2.];
    let geometry = GeolocationGrid::new(
        Coordinates::SeparableAxes {
            x: CoordinateView::from_slice(&axis, 2, 1, 16, 8).unwrap(),
            y: CoordinateView::from_slice(&axis, 2, 1, 16, 8).unwrap(),
        },
        4,
        4,
        &crs,
        Registration::new([0.; 2], [2.; 2], RegistrationConvention::PixelCorner).unwrap(),
        None,
    )
    .unwrap();
    let source = upload(&[-13_f32; 16], stream.raw());
    let destination = DeviceAllocation::new(4);
    let status = DeviceAllocation::new(1);
    let mut pinned = std::ptr::null_mut();
    cuda_ok(
        unsafe { cudaHostAlloc(&mut pinned, 64, 0) },
        "allocate independent producer staging",
    );
    let pinned = PinnedField(pinned);
    unsafe { std::ptr::copy_nonoverlapping([17_f32; 16].as_ptr(), pinned.0.cast::<f32>(), 16) };
    let plan = CudaPlan::new(
        geometry,
        GeoGrid::new(1, 1, [0.75, 0.5, 0., 0.75, 0., 0.5]).unwrap(),
        "EPSG:4326",
        1,
        DataType::F32,
        options(Interpolation::Bilinear),
        None,
    )
    .unwrap();
    let prepared = plan.prepare(context, 1, 4 << 20, 2).unwrap();
    cuda_ok(
        unsafe { cuda::synchronize(stream.0) },
        "complete initial source sentinel",
    );
    let gate = Arc::new(Gate {
        entered: AtomicBool::new(false),
        release: AtomicBool::new(false),
        forced: AtomicBool::new(false),
    });
    let timer = Arc::new((Mutex::new(false), Condvar::new()));
    let timeout = {
        let gate = Arc::clone(&gate);
        let timer = Arc::clone(&timer);
        std::thread::spawn(move || {
            let (_guard, wait) = timer
                .1
                .wait_timeout_while(timer.0.lock().unwrap(), Duration::from_secs(30), |done| {
                    !*done
                })
                .unwrap();
            if wait.timed_out() {
                gate.forced.store(true, Ordering::Release);
                gate.release.store(true, Ordering::Release);
            }
        })
    };
    let release = Release {
        gate: Arc::clone(&gate),
        timer,
    };
    let (send, receive) = mpsc::channel();
    let (finish, finished) = mpsc::channel();
    let producer = {
        let gate = Arc::clone(&gate);
        let input = pinned.0 as usize;
        let output = source.pointer as usize;
        std::thread::spawn(move || {
            cuda::with_context(context, || {
                let mut event =
                    cuda::CudaEvent::create(context, "create independent PTDS producer event")?;
                cuda::check(
                    unsafe {
                        cudaLaunchHostFunc(
                            2usize as *mut c_void,
                            hold,
                            Arc::as_ptr(&gate) as *mut c_void,
                        )
                    },
                    "hold producer before writes",
                )?;
                cuda::cuda_copy_async(
                    output as *mut c_void,
                    input as *const c_void,
                    64,
                    1,
                    2,
                    "write on independent PTDS",
                )?;
                event.record(2, "record independent PTDS producer")?;
                send.send(event.raw() as usize).unwrap();
                finished.recv().unwrap();
                event.wait("finish independent producer")
            })
            .unwrap()
        })
    };
    let event = receive.recv().unwrap();
    while !gate.entered.load(Ordering::Acquire) && !gate.forced.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    let submitted = unsafe {
        prepared.enqueue(
            CudaIo {
                source: RasterView::from_raw(
                    source.pointer.cast(),
                    64,
                    4,
                    4,
                    1,
                    16,
                    4,
                    4,
                    DataType::F32,
                    Residency::CudaDevice,
                )
                .unwrap(),
                destination: RasterViewMut::from_raw(
                    destination.pointer.cast(),
                    4,
                    1,
                    1,
                    1,
                    4,
                    4,
                    4,
                    DataType::F32,
                    Residency::CudaDevice,
                )
                .unwrap(),
                source_validity: std::ptr::null(),
                source_validity_extent: 0,
                destination_validity: std::ptr::null_mut(),
                destination_validity_extent: 0,
                status: status.pointer.cast(),
                status_extent: 1,
                destination_origin: (0, 0),
            },
            2,
            &[event],
        )
    };
    let mut execution = submitted.unwrap();
    let returned_while_blocked = !gate.release.load(Ordering::Acquire);
    let mut overtook = false;
    let deadline = Instant::now() + Duration::from_millis(100);
    while Instant::now() < deadline && !gate.release.load(Ordering::Acquire) {
        if execution.query().unwrap() {
            overtook = true;
            break;
        }
        std::thread::yield_now();
    }
    drop(release);
    execution.wait().unwrap();
    execution.close().unwrap();
    finish.send(()).unwrap();
    producer.join().unwrap();
    timeout.join().unwrap();
    assert!(
        returned_while_blocked,
        "enqueue must not wait for the blocked producer"
    );
    assert!(
        !gate.forced.load(Ordering::Acquire),
        "producer guard reached its cleanup timeout"
    );
    assert!(
        !overtook,
        "consumer completed while its declared producer was blocked"
    );
    assert_eq!(read(destination.pointer.cast::<f32>(), 1, 2), [17.]);
    assert_eq!(read(status.pointer.cast::<u8>(), 1, 2), [0]);
}
