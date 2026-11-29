// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cuda_bridge::{cugeo_raster_mask_plan_storage_requirements, CMaskStorageRequirements};
use super::cuda_plan::*;
use super::*;

fn error() -> CError {
    let mut error: CError = unsafe { std::mem::zeroed() };
    error.abi_size = std::mem::size_of_val(&error) as u32;
    error
}

unsafe fn prepare(name: &str) -> *mut CMaskPlan {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/dataset_masks")
        .join(format!("{name}.tif"));
    let source = std::sync::Arc::new(crate::io::Dataset::open(path).unwrap());
    let mut geometry: CReadGeometryRequest = std::mem::zeroed();
    geometry.abi_size = std::mem::size_of_val(&geometry) as u32;
    geometry.image_width = 4;
    geometry.image_height = 4;
    geometry.window = [0., 0., 4., 4.];
    let mut plan = ptr::null_mut();
    assert_eq!(
        cugeo_raster_dataset_prepare_mask_plan(
            &source,
            0,
            &geometry,
            crate::Interpolation::Nearest as u32,
            ptr::null(),
            0,
            0,
            ptr::null(),
            1 << 20,
            &mut plan,
            &mut error()
        ),
        0
    );
    assert!(!plan.is_null());
    plan
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires isolated uninitialized CUDA driver; actual retained source and storage queries"]
fn disposable_retained_plan_storage_quotes_never_initialize_cuda() {
    extern "C" {
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> std::ffi::c_int;
    }
    let uninitialized = || {
        let mut context = ptr::null_mut();
        assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 3);
        assert!(context.is_null());
    };
    uninitialized();
    for capacity in [1, 3, 1024] {
        let mut bytes = usize::MAX;
        assert_eq!(
            unsafe {
                super::cuda_bridge::cugeo_raster_mask_storage_resource_host_bytes(
                    capacity,
                    &mut bytes,
                    &mut error(),
                )
            },
            0
        );
        assert_eq!(
            bytes,
            crate::memory_resource::MemoryResource::control_bytes(capacity).unwrap()
                + std::mem::size_of::<CMemoryResource>()
        );
    }
    for (capacity, expected) in [
        (0, Code::InvalidArgument),
        (usize::MAX, Code::ResourceLimit),
    ] {
        let mut bytes = usize::MAX;
        assert_eq!(
            unsafe {
                super::cuda_bridge::cugeo_raster_mask_storage_resource_host_bytes(
                    capacity,
                    &mut bytes,
                    &mut error(),
                )
            },
            expected as u32
        );
        assert_eq!(bytes, 0);
    }
    uninitialized();
    for (name, strategy) in [("internal_uncompressed", 2), ("per_band_sidecar", 3)] {
        let mut plan = unsafe { prepare(name) };
        let mut selected = 99;
        assert_eq!(
            unsafe {
                cugeo_raster_mask_plan_admit_source(
                    plan,
                    0,
                    ptr::null(),
                    &mut selected,
                    &mut error(),
                )
            },
            0
        );
        assert_eq!(selected, strategy);
        let mut descriptor: CNativeRasterV1 = unsafe { std::mem::zeroed() };
        descriptor.abi_size = std::mem::size_of_val(&descriptor) as u32;
        descriptor.sample_type = 1;
        descriptor.residency = 3;
        descriptor.data = 0x1000usize as *mut c_void;
        descriptor.width = 4;
        descriptor.height = 4;
        descriptor.bands = 1;
        descriptor.extent_bytes = 32;
        descriptor.row_stride_bytes = 8;
        descriptor.pixel_stride_bytes = 2;
        descriptor.band_stride_bytes = 1;
        let quote = |budget| {
            let mut output: CMaskStorageRequirements = unsafe { std::mem::zeroed() };
            output.abi_size = std::mem::size_of_val(&output) as u32;
            let code = unsafe {
                cugeo_raster_mask_plan_storage_requirements(
                    plan,
                    0,
                    &descriptor,
                    32,
                    budget,
                    &mut output,
                    &mut error(),
                )
            };
            (code, output)
        };
        let (code, facts) = quote(1 << 20);
        assert_eq!(code, 0);
        assert!(facts.device_bytes > 0 && facts.pinned_bytes > 0);
        let exact = 32 + facts.retained_host_bytes;
        let (code, same) = quote(exact);
        assert_eq!(code, 0);
        assert_eq!(same.retained_host_bytes, facts.retained_host_bytes);
        assert_eq!(same.device_bytes, facts.device_bytes);
        assert_eq!(same.pinned_bytes, facts.pinned_bytes);
        let (code, cleared) = quote(exact - 1);
        assert_eq!(code, Code::ResourceLimit as u32);
        assert_eq!(
            [
                cleared.device_bytes,
                cleared.pinned_bytes,
                cleared.retained_host_bytes
            ],
            [0; 3]
        );
        uninitialized();
        assert_eq!(
            unsafe { cugeo_raster_mask_plan_close(&mut plan, &mut error()) },
            0
        );
        assert!(plan.is_null());
    }
    for name in [
        "internal",
        "internal_lzw",
        "internal_lzw_lsb",
        "internal_deflate_lsb",
    ] {
        let mut plan = unsafe { prepare(name) };
        let mut strategy = 99;
        assert_eq!(
            unsafe {
                cugeo_raster_mask_plan_admit_source(
                    plan,
                    0,
                    ptr::null(),
                    &mut strategy,
                    &mut error(),
                )
            },
            Code::Unsupported as u32
        );
        assert_eq!(strategy, 0);
        assert_eq!(
            unsafe { cugeo_raster_mask_plan_close(&mut plan, &mut error()) },
            0
        );
    }
    uninitialized();
}

#[test]
#[ignore = "requires CUDA; retained public storage, independent GDAL bytes and full backing admission"]
fn retained_storage_exact_budget_original_source_and_full_canaries() {
    use super::cuda_bridge::*;
    use crate::cuda::test_runtime::{self as runtime, DeviceBuffer, PrimaryContext, Stream};
    use crate::io::masks::cuda_compute::mask_cuda_tests::packed_resource;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/data/dataset_masks/oracles.json"
    ))
    .unwrap();
    let context = PrimaryContext::retain(0);
    let explicit = Stream::non_blocking();
    for stream in [0, 1, 2, explicit.raw()] {
        for name in [
            "internal_uncompressed",
            "internal_lsb",
            "shared_sidecar",
            "per_band_sidecar",
        ] {
            let bands = oracle[name]["shape"][0].as_u64().unwrap() as usize;
            for position in 0..bands {
                let mut plan = unsafe { prepare(name) };
                let retained = unsafe { Arc::downgrade(super::cuda_plan::plan_ref(plan).unwrap()) };
                let output = DeviceBuffer::new(64);
                runtime::check_runtime(
                    unsafe {
                        runtime::cudaMemsetAsync(
                            output.pointer,
                            93,
                            output.bytes,
                            stream as *mut c_void,
                        )
                    },
                    "initialize storage canaries",
                );
                runtime::check_runtime(
                    unsafe { runtime::cudaStreamSynchronize(stream as *mut c_void) },
                    "initialize independent output observation",
                );
                let destination = CNativeRasterV1 {
                    abi_size: std::mem::size_of::<CNativeRasterV1>() as u32,
                    flags: 0,
                    sample_type: 1,
                    residency: 3,
                    data: output.pointer,
                    extent_bytes: output.bytes,
                    width: 4,
                    height: 4,
                    bands: 1,
                    row_stride_bytes: 12,
                    pixel_stride_bytes: 2,
                    band_stride_bytes: 1,
                    reserved: [0; 4],
                };
                let mut need: CMaskStorageRequirements = unsafe { std::mem::zeroed() };
                need.abi_size = std::mem::size_of_val(&need) as u32;
                assert_eq!(
                    unsafe {
                        cugeo_raster_mask_plan_storage_requirements(
                            plan,
                            position,
                            &destination,
                            output.bytes,
                            1 << 20,
                            &mut need,
                            &mut error(),
                        )
                    },
                    0
                );
                let device_drops = Arc::new(AtomicUsize::new(0));
                let pinned_drops = Arc::new(AtomicUsize::new(0));
                let (device, device_backing) = packed_resource(
                    context.raw(),
                    true,
                    &device_drops,
                    need.device_bytes + 17,
                    need.device_bytes,
                );
                let (pinned, pinned_backing) = packed_resource(
                    context.raw(),
                    false,
                    &pinned_drops,
                    need.pinned_bytes + 19,
                    need.pinned_bytes,
                );
                let device_extent = device_backing.bytes;
                let pinned_extent = pinned_backing.bytes;
                let exact = output.bytes + device_extent + pinned_extent + need.retained_host_bytes;
                let device = CMemoryResource { resource: device };
                let pinned = CMemoryResource { resource: pinned };
                let mut options = CMaskCudaOptions {
                    abi_size: std::mem::size_of::<CMaskCudaOptions>() as u32,
                    flags: 0,
                    context: context.raw(),
                    stream,
                    retained_device_bytes: output.bytes,
                    memory_budget_bytes: exact - 1,
                };
                let mut execution = ptr::NonNull::<CMaskCudaExecution>::dangling().as_ptr();
                assert_eq!(
                    unsafe {
                        cugeo_raster_mask_plan_enqueue_storage(
                            plan,
                            position,
                            &destination,
                            &device,
                            &pinned,
                            &options,
                            &mut execution,
                            &mut error(),
                        )
                    },
                    Code::ResourceLimit as u32
                );
                assert!(execution.is_null());
                assert_eq!(device.resource.info().unwrap().allocation_requests, 0);
                assert_eq!(pinned.resource.info().unwrap().allocation_requests, 0);
                let mut bytes = [0u8; 64];
                output.copy_to(&mut bytes);
                assert_eq!(bytes, [93; 64]);
                options.memory_budget_bytes = exact;
                assert_eq!(
                    unsafe {
                        cugeo_raster_mask_plan_enqueue_storage(
                            plan,
                            position,
                            &destination,
                            &device,
                            &pinned,
                            &options,
                            &mut execution,
                            &mut error(),
                        )
                    },
                    0
                );
                assert!(!execution.is_null());
                assert_eq!(
                    unsafe { cugeo_raster_mask_plan_close(&mut plan, &mut error()) },
                    0
                );
                assert!(plan.is_null() && retained.upgrade().is_some());
                drop(device);
                drop(pinned);
                drop(device_backing);
                drop(pinned_backing);
                assert_eq!(device_drops.load(Ordering::SeqCst), 0);
                assert_eq!(pinned_drops.load(Ordering::SeqCst), 0);
                assert_eq!(
                    unsafe { cugeo_raster_mask_cuda_wait(execution, &mut error()) },
                    0
                );
                output.copy_to(&mut bytes);
                let mut expected = [93; 64];
                for row in 0..4 {
                    for col in 0..4 {
                        expected[row * 12 + col * 2] = oracle[name]["band_masks"][position][row]
                            [col]
                            .as_u64()
                            .unwrap() as u8;
                    }
                }
                assert_eq!(bytes, expected, "{name} band {position} stream {stream}");
                let mut facts: CMaskCudaReceipt = unsafe { std::mem::zeroed() };
                facts.abi_size = std::mem::size_of_val(&facts) as u32;
                assert_eq!(
                    unsafe {
                        cugeo_raster_mask_cuda_get_receipt(execution, &mut facts, &mut error())
                    },
                    0
                );
                assert_eq!(facts.retained_host_bytes, need.retained_host_bytes as u64);
                assert_eq!(
                    facts.retained_device_bytes,
                    (output.bytes + device_extent) as u64
                );
                assert_eq!(facts.retained_pinned_host_bytes, pinned_extent as u64);
                assert_eq!(facts.device_scratch_bytes, need.device_bytes as u64);
                assert_eq!(facts.pinned_host_bytes, need.pinned_bytes as u64);
                assert!(facts.storage_read_calls > 0 && facts.storage_read_bytes > 0);
                assert_eq!(facts.allocation_count, 2);
                assert_eq!(facts.has_storage_image, 1);
                assert_eq!(facts.device_to_host_bytes, 0);
                assert_eq!(
                    unsafe { cugeo_raster_mask_cuda_close(&mut execution, &mut error()) },
                    0
                );
                assert!(execution.is_null() && retained.upgrade().is_none());
                assert_eq!(device_drops.load(Ordering::SeqCst), 1);
                assert_eq!(pinned_drops.load(Ordering::SeqCst), 1);
            }
        }
    }
}
