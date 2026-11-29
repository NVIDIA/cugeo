// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand native context, one-live-workspace and partial-submission qualification.
use super::{options, read, upload};
use crate::codec_test_support::{cuda_ok, DeviceAllocation, TestStream};
use crate::cuda;
use crate::geolocation::{
    CoordinateView, Coordinates, CudaIo, CudaPlan, GeolocationGrid, Registration,
    RegistrationConvention,
};
use crate::memory::{RasterView, RasterViewMut, Residency};
use crate::{DataType, Error, GeoGrid, Interpolation};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

fn io<'a>(
    source: &'a DeviceAllocation,
    destination: &'a DeviceAllocation,
    status: &'a DeviceAllocation,
) -> CudaIo<'a> {
    unsafe {
        CudaIo {
            source: RasterView::from_raw(
                source.pointer.cast(),
                source.bytes,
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
                destination.bytes,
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
        }
    }
}
extern "C" {
    fn cudaStreamQuery(stream: *mut c_void) -> i32;
    fn cudaLaunchHostFunc(
        stream: *mut c_void,
        function: unsafe extern "C" fn(*mut c_void),
        data: *mut c_void,
    ) -> i32;
    fn cuCtxGetDevice(device: *mut i32) -> i32;
    fn cuCtxCreate_v2(context: *mut *mut c_void, flags: u32, device: i32) -> i32;
    fn cuCtxSetCurrent(context: *mut c_void) -> i32;
    fn cuCtxDestroy_v2(context: *mut c_void) -> i32;
}
struct RetirementGate {
    entered: AtomicBool,
    release: AtomicBool,
}
unsafe extern "C" fn hold_retirement(data: *mut c_void) {
    let gate = unsafe { &*data.cast::<RetirementGate>() };
    gate.entered.store(true, Ordering::Release);
    while !gate.release.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
}
struct Secondary {
    context: *mut c_void,
    previous: usize,
}
impl Drop for Secondary {
    fn drop(&mut self) {
        assert_eq!(unsafe { cuCtxSetCurrent(self.previous as *mut c_void) }, 0);
        assert_eq!(unsafe { cuCtxDestroy_v2(self.context) }, 0);
    }
}
#[test]
#[ignore = "requires admitted CUDA; native geolocation retirement/context/resource"]
fn context_reuse_failure_retirement_and_minimum_workspace() {
    let stream = TestStream::non_blocking();
    let context = cuda::current_context().unwrap();
    let crs = crate::Crs::from_epsg(3857).unwrap();
    let axis = [0., 200000.];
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
    let layout_plan = CudaPlan::new(
        geometry,
        GeoGrid::new(43, 1, [0., 1., 0., 0., 0., 1.]).unwrap(),
        "EPSG:3857",
        1,
        DataType::F32,
        options(Interpolation::Nearest),
        None,
    )
    .unwrap();
    for pixels in [1, 2, 3, 41, 42, 43] {
        for workers in 1..=pixels.min(4) {
            let layout =
                super::super::super::cuda_plan::WorkspaceLayout::new(pixels, workers).unwrap();
            let p = layout_plan
                .prepare(context, pixels, layout.bytes, stream.raw())
                .unwrap();
            assert_eq!(p.memory().workers, workers);
            assert_eq!(p.memory().workspace_bytes, layout.bytes);
            assert_eq!((p.workspace.as_ptr() as usize + p.arena_offset) % 16, 0);
            drop(p);
            if workers > 1 {
                let p = layout_plan
                    .prepare(context, pixels, layout.bytes - 1, stream.raw())
                    .unwrap();
                assert_eq!(
                    p.memory().workers,
                    workers - 1,
                    "padding must not lose a fitting worker"
                );
            }
        }
    }
    let minimum = plan.minimum_workspace_bytes(1).unwrap();
    assert!(matches!(
        plan.prepare(context, 1, minimum - 1, stream.raw()),
        Err(Error::ResourceLimit(_))
    ));
    assert!(matches!(
        plan.minimum_workspace_bytes(0),
        Err(Error::InvalidArgument(_))
    ));
    let prepared = plan.prepare(context, 1, minimum, stream.raw()).unwrap();
    assert_eq!(prepared.memory().workspace_bytes, minimum);
    assert_eq!(prepared.memory().borrowed_coordinate_span_bytes, 32);
    eprintln!("CUDA inverse memory: {:?}", prepared.memory());
    let source = upload(&[7_f32; 16], stream.raw());
    let destination = upload(&[-999_f32], stream.raw());
    let status = upload(&[0xa5u8], stream.raw());
    let other_destination = DeviceAllocation::new(4);
    let other_status = DeviceAllocation::new(1);
    let mut execution =
        unsafe { prepared.enqueue(io(&source, &destination, &status), stream.raw(), &[]) }.unwrap();
    let rejected = unsafe {
        prepared.enqueue(
            io(&source, &other_destination, &other_status),
            stream.raw(),
            &[],
        )
    };
    assert!(
        matches!(rejected, Err(Error::InvalidArgument(_))),
        "one live execution owns the workspace"
    );
    execution.wait().unwrap();
    assert_eq!(
        read(destination.pointer.cast::<f32>(), 1, stream.raw()),
        [7.]
    );
    execution.close().unwrap();
    execution.close().unwrap();
    assert_eq!(
        execution.receipt().unwrap().destination_pixels,
        1,
        "receipts survive close"
    );
    drop(execution);
    let pending = unsafe {
        prepared.enqueue(
            io(&source, &other_destination, &other_status),
            stream.raw(),
            &[],
        )
    }
    .unwrap();
    {
        let mut pending = pending;
        let mut device = 0;
        assert_eq!(unsafe { cuCtxGetDevice(&mut device) }, 0);
        let mut secondary = std::ptr::null_mut();
        assert_eq!(unsafe { cuCtxCreate_v2(&mut secondary, 0, device) }, 0);
        let _secondary = Secondary {
            context: secondary,
            previous: context,
        };
        let drift =
            unsafe { prepared.enqueue(io(&source, &destination, &status), stream.raw(), &[]) };
        assert!(
            matches!(drift, Err(Error::InvalidArgument(_))),
            "foreign current context must reject before submission"
        );
        assert!(matches!(pending.query(), Err(Error::InvalidArgument(_))));
        drop(pending);
        assert_eq!(
            cuda::current_context().unwrap(),
            secondary as usize,
            "drop restores caller's foreign context"
        );
    }
    assert_eq!(cuda::current_context().unwrap(), context);
    for stage in 1..=4 {
        cuda::cuda_copy_async(
            destination.pointer,
            [-999_f32].as_ptr().cast(),
            4,
            1,
            stream.raw(),
            "initialize failure destination",
        )
        .unwrap();
        cuda::cuda_copy_async(
            status.pointer,
            [0xa5u8].as_ptr().cast(),
            1,
            1,
            stream.raw(),
            "initialize failure status",
        )
        .unwrap();
        cuda_ok(
            unsafe { cuda::synchronize(stream.0) },
            "finish failure sentinels before gate",
        );
        let gate = Arc::new(RetirementGate {
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });
        cuda_ok(
            unsafe {
                cudaLaunchHostFunc(stream.0, hold_retirement, Arc::as_ptr(&gate) as *mut c_void)
            },
            "hold partial-submission stream",
        );
        while !gate.entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let release = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(100));
                gate.release.store(true, Ordering::Release);
            })
        };
        super::super::FAIL_AFTER_STAGE.store(stage, Ordering::Release);
        let failed =
            unsafe { prepared.enqueue(io(&source, &destination, &status), stream.raw(), &[]) };
        // Query supplies no completion: retirement must precede the error return.
        let retired_before_test_wait = unsafe { cudaStreamQuery(stream.0) };
        release.join().unwrap();
        assert_eq!(
            retired_before_test_wait, 0,
            "boundary {stage} returned with queued borrowers"
        );
        assert!(
            matches!(failed, Err(Error::Internal(_))),
            "injected boundary{stage}"
        );
        // Returning an error must first retire queued consumers of these borrows.
        assert_eq!(
            read(destination.pointer.cast::<f32>(), 1, stream.raw()),
            [if stage == 4 { 7. } else { -999. }]
        );
        assert_eq!(
            read(status.pointer.cast::<u8>(), 1, stream.raw()),
            [if stage == 4 { 0 } else { 0xa5 }]
        );
        let mut next =
            unsafe { prepared.enqueue(io(&source, &destination, &status), stream.raw(), &[]) }
                .unwrap();
        if stage % 2 == 0 {
            next.wait().unwrap();
            next.close().unwrap();
        } else {
            drop(next);
        }
        assert_eq!(
            read(destination.pointer.cast::<f32>(), 1, stream.raw()),
            [7.]
        );
        assert_eq!(read(status.pointer.cast::<u8>(), 1, stream.raw()), [0]);
    }
    let parallel_stream = TestStream::non_blocking();
    let independent = plan
        .prepare(context, 1, minimum, parallel_stream.raw())
        .unwrap();
    let mut first =
        unsafe { prepared.enqueue(io(&source, &destination, &status), stream.raw(), &[]) }.unwrap();
    let mut second = unsafe {
        independent.enqueue(
            io(&source, &other_destination, &other_status),
            parallel_stream.raw(),
            &[],
        )
    }
    .unwrap();
    first.wait().unwrap();
    second.wait().unwrap();
    first.close().unwrap();
    second.close().unwrap();
    assert_eq!(
        read(destination.pointer.cast::<f32>(), 1, stream.raw()),
        [7.]
    );
    assert_eq!(read(status.pointer.cast::<u8>(), 1, stream.raw()), [0]);
    assert_eq!(
        read(
            other_destination.pointer.cast::<f32>(),
            1,
            parallel_stream.raw()
        ),
        [7.]
    );
    assert_eq!(
        read(other_status.pointer.cast::<u8>(), 1, parallel_stream.raw()),
        [0]
    );
    cuda_ok(
        unsafe { cuda::synchronize(stream.0) },
        "finish repeated native executions",
    );
}
