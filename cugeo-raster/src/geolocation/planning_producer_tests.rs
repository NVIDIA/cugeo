// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand causal dependency over the real, allocation-complete metadata stage.
use super::*;
use std::ffi::{c_char, CString};
extern "C" {
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}
struct Trace {
    producer: usize,
    release: unsafe extern "C" fn(),
    disable: unsafe extern "C" fn(),
    entered: unsafe extern "C" fn() -> u32,
    forced: unsafe extern "C" fn() -> u32,
    observed: unsafe extern "C" fn() -> u32,
}
impl Trace {
    fn symbol(name: &str) -> *mut c_void {
        let name = CString::new(format!("cugeo_geolocation_trace_{name}")).unwrap();
        let value = unsafe { dlsym(std::ptr::null_mut(), name.as_ptr()) };
        assert!(
            !value.is_null(),
            "required ordering observer is not preloaded"
        );
        value
    }
    fn start(producer: usize, consumer: usize, event: usize) -> Self {
        unsafe {
            let configure: unsafe extern "C" fn(usize, usize) =
                std::mem::transmute(Self::symbol("configure"));
            let block: unsafe extern "C" fn() -> i32 = std::mem::transmute(Self::symbol("block"));
            let value = Self {
                producer,
                release: std::mem::transmute::<*mut c_void, unsafe extern "C" fn()>(Self::symbol(
                    "release",
                )),
                disable: std::mem::transmute::<*mut c_void, unsafe extern "C" fn()>(Self::symbol(
                    "disable",
                )),
                entered: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(
                    Self::symbol("entered"),
                ),
                forced: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(
                    Self::symbol("forced"),
                ),
                observed: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(
                    Self::symbol("observed"),
                ),
            };
            configure(producer, consumer);
            let expect: unsafe extern "C" fn(usize) =
                std::mem::transmute(Self::symbol("expect_event"));
            expect(event);
            assert_eq!(block(), 0);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while (value.entered)() == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "producer gate did not start"
                );
                std::thread::yield_now();
            }
            value
        }
    }
}
impl Drop for Trace {
    fn drop(&mut self) {
        unsafe { (self.release)() };
        if unsafe { cuda::synchronize(self.producer as *mut c_void) } != 0 {
            std::process::abort();
        }
        unsafe { (self.disable)() };
    }
}
fn geometry<'a>(x: CoordinateView<'a>, y: CoordinateView<'a>, crs: &'a Crs) -> GeolocationGrid<'a> {
    GeolocationGrid::new(
        Coordinates::Dense { x, y },
        13,
        7,
        crs,
        Registration::new([0.; 2], [1.; 2], RegistrationConvention::PixelCorner).unwrap(),
        None,
    )
    .unwrap()
}
#[test]
#[ignore = "requires admitted CUDA and preloaded real-runtime ordering observer"]
fn metadata_waits_on_independent_producer() {
    let context = PrimaryContext::retain(0);
    let stream = TestStream::non_blocking();
    let producer = TestStream::non_blocking();
    let crs = Crs::from_epsg(32631).unwrap();
    let cases: Value = serde_json::from_str(include_str!(
        "../../tests/data/geolocation_planning/cases.json"
    ))
    .unwrap();
    let case = cases
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "dense-13x7")
        .unwrap();
    {
        let x = Field::new(case, 0, true, stream.raw());
        let y = Field::new(case, 1, true, stream.raw());
        let _warm = Planning::new(
            geometry(x.view(), y.view(), &crs),
            context.raw(),
            16 << 20,
            stream.raw(),
            &[],
        )
        .unwrap();
    }
    let x = Field::new(case, 0, true, stream.raw());
    let y = Field::new(case, 1, true, stream.raw());
    let mut incorrect = x.storage.clone();
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(incorrect.as_mut_ptr().cast::<u8>(), incorrect.len() * 8)
    };
    for row in 0..x.height {
        for col in 0..x.width {
            let at = row * x.row + col * x.column;
            match x.dtype {
                CoordinateType::F32 => {
                    let value = f32::from_ne_bytes(bytes[at..at + 4].try_into().unwrap()) + 1000.;
                    bytes[at..at + 4].copy_from_slice(&value.to_ne_bytes());
                }
                CoordinateType::F64 => {
                    let value = f64::from_ne_bytes(bytes[at..at + 8].try_into().unwrap()) + 1000.;
                    bytes[at..at + 8].copy_from_slice(&value.to_ne_bytes());
                }
            }
        }
    }
    cuda::cuda_copy_async(
        x.device.as_ref().unwrap().pointer,
        bytes.as_ptr().cast(),
        bytes.len(),
        1,
        stream.raw(),
        "initialize unproduced planning field",
    )
    .unwrap();
    cuda::check(
        unsafe { cuda::synchronize(stream.0) },
        "complete initial field storage",
    )
    .unwrap();
    let geometry = geometry(x.view(), y.view(), &crs);
    let upload = upload_geometry(&geometry, context.raw(), stream.raw(), None).unwrap();
    let mut blocks = 0;
    let mut size = 0;
    cuda::check_raw(
        unsafe { cugeo_raster_geolocation_planning_layout(&upload.grid, &mut blocks, &mut size) },
        "size producer metadata stage",
    )
    .unwrap();
    let stage = MetadataStage {
        info: allocate(context.raw(), size_of::<Info>(), None).unwrap(),
        scratch: allocate(context.raw(), size, None).unwrap(),
        blocks,
    };
    let gate = OneInFlight::new();
    let identity = ContextIdentity::capture().unwrap();
    let mut event =
        cuda::CudaEvent::create(context.raw(), "create planning producer event").unwrap();
    let mut unrelated = cuda::CudaEvent::create(context.raw(), "create unrelated event").unwrap();
    unrelated
        .record(stream.raw(), "record unrelated event")
        .unwrap();
    let correct = Field::new(case, 0, true, stream.raw());
    cuda::check(
        unsafe { cuda::synchronize(stream.0) },
        "complete correct producer input",
    )
    .unwrap();
    let produce: unsafe extern "C" fn(*mut c_void, *const c_void, usize, usize) -> i32 =
        unsafe { std::mem::transmute(Trace::symbol("produce")) };
    let destination = x.device.as_ref().unwrap().pointer;
    let source = correct.device.as_ref().unwrap().pointer;
    assert_eq!(
        unsafe { produce(destination, source, x.storage.len() * 8, producer.raw()) },
        0
    );
    cuda::check(
        unsafe { cuda::synchronize(producer.0) },
        "warm coordinate producer",
    )
    .unwrap();
    cuda::cuda_copy_async(
        destination,
        bytes.as_ptr().cast(),
        bytes.len(),
        1,
        stream.raw(),
        "reset unproduced coordinates",
    )
    .unwrap();
    cuda::check(
        unsafe { cuda::synchronize(stream.0) },
        "complete unproduced reset",
    )
    .unwrap();
    let trace = Trace::start(producer.raw(), stream.raw(), event.raw() as usize);
    let wait: unsafe extern "C" fn(usize) -> i32 =
        unsafe { std::mem::transmute(Trace::symbol("wait")) };
    assert_eq!(unsafe { wait(unrelated.raw() as usize) }, 0);
    assert_eq!(unsafe { (trace.observed)() }, 0);
    assert_eq!(
        unsafe { produce(destination, source, x.storage.len() * 8, producer.raw()) },
        0
    );
    event
        .record(producer.raw(), "record planning producer")
        .unwrap();
    let info = stage
        .read(
            &upload.grid,
            identity,
            &gate,
            stream.raw(),
            false,
            &[event.raw() as usize],
        )
        .unwrap();
    assert_eq!(info.reason, 0);
    assert_eq!(info.extrema[0][0], 500000.);
    assert_eq!(info.extrema[1][0], 500260.);
    assert_ne!(unsafe { (trace.observed)() }, 0);
    assert_eq!(unsafe { (trace.forced)() }, 0);
    drop(trace);
    println!(
        "Planning metadata producer: actual event dependency, exact plane extrema 500000/500260"
    );
}

struct ResourceTrace {
    fail: unsafe extern "C" fn(u32),
    bytes: unsafe extern "C" fn() -> usize,
    failures: unsafe extern "C" fn() -> u32,
    unsafe_free: unsafe extern "C" fn() -> u32,
    pending: unsafe extern "C" fn() -> u32,
    forced: unsafe extern "C" fn() -> u32,
    end: unsafe extern "C" fn(),
}
impl ResourceTrace {
    fn start() -> Self {
        unsafe {
            let begin: unsafe extern "C" fn(u32) =
                std::mem::transmute(Trace::symbol("resource_begin"));
            let trace = Self {
                fail: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u32)>(Trace::symbol(
                    "resource_fail",
                )),
                bytes: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> usize>(
                    Trace::symbol("resource_bytes"),
                ),
                failures: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(
                    Trace::symbol("resource_failures"),
                ),
                pending: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(
                    Trace::symbol("resource_pending"),
                ),
                unsafe_free: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(
                    Trace::symbol("resource_unsafe_free"),
                ),
                forced: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(
                    Trace::symbol("resource_forced"),
                ),
                end: std::mem::transmute::<*mut c_void, unsafe extern "C" fn()>(Trace::symbol(
                    "resource_end",
                )),
            };
            begin(0);
            trace
        }
    }
}
impl Drop for ResourceTrace {
    fn drop(&mut self) {
        unsafe { (self.end)() };
    }
}

#[test]
#[ignore = "normal-only admitted CUDA; injects runtime resource errors"]
fn optional_seed_resource_failure_reconstructs_and_retires() {
    let context = PrimaryContext::retain(0);
    let stream = TestStream::non_blocking();
    let crs = Crs::from_epsg(32631).unwrap();
    let cases: Value = serde_json::from_str(include_str!(
        "../../tests/data/geolocation_planning/cases.json"
    ))
    .unwrap();
    let case = cases
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "dense-13x7")
        .unwrap();
    let x = Field::new(case, 0, true, stream.raw());
    let y = Field::new(case, 1, true, stream.raw());
    let grid = geometry(x.view(), y.view(), &crs);
    let expected = &case["expected"]["suggestion"];
    let check = |plan: &Planning<'_>| {
        let result = plan
            .suggested_output("EPSG:32631", crate::raster_grid::GridOverride::None)
            .unwrap();
        assert_eq!(
            [result.width, result.height],
            [
                expected["width"].as_u64().unwrap() as usize,
                expected["height"].as_u64().unwrap() as usize
            ]
        );
        for k in 0..6 {
            assert!((result.transform[k] - number(&expected["transform"][k])).abs() < 1e-9);
        }
    };
    {
        let mut warm = Planning::new(grid, context.raw(), 16 << 20, stream.raw(), &[]).unwrap();
        warm.prepare_inverse().unwrap();
        check(&warm);
        warm.seeds = None;
        warm.seed_capacity_bytes = 0;
        check(&warm);
    }
    {
        let trace = ResourceTrace::start();
        unsafe { (trace.fail)(1) };
        {
            let mut plan = Planning::new(grid, context.raw(), 16 << 20, stream.raw(), &[]).unwrap();
            assert!(unsafe { (trace.failures)() } > 0);
            plan.prepare_inverse().unwrap();
            check(&plan);
        }
        assert_eq!(unsafe { (trace.bytes)() }, 0);
        assert_eq!(unsafe { (trace.unsafe_free)() }, 0);
        assert_eq!(unsafe { (trace.forced)() }, 0);
    }
    for boundary in [1, 2, 3] {
        let trace = ResourceTrace::start();
        {
            let mut plan = Planning::new(grid, context.raw(), 16 << 20, stream.raw(), &[]).unwrap();
            assert!(unsafe { (trace.bytes)() } > 0);
            unsafe { (trace.fail)(boundary) };
            plan.prepare_inverse().unwrap();
            assert!(unsafe { (trace.failures)() } > 0);
            if boundary == 3 {
                assert!(
                    unsafe { (trace.pending)() } > 0,
                    "control did not hold submitted work at failure"
                );
            }
            assert!(
                plan.memory().unwrap()["seed_resource_failures"]
                    .as_u64()
                    .unwrap()
                    > 0
            );
            assert!(plan.seeds.is_none());
            check(&plan);
        }
        assert_eq!(
            unsafe { (trace.bytes)() },
            0,
            "owned allocation payload remains after close"
        );
        assert_eq!(
            unsafe { (trace.unsafe_free)() },
            0,
            "storage reclaimed before queued work retired"
        );
        assert_eq!(
            unsafe { (trace.forced)() },
            0,
            "resource gate used its backstop"
        );
    }
    println!("Planning resource recovery: kernel warm-up retry and three seed failure boundaries, independent GDAL grid and completed retirement");
}
