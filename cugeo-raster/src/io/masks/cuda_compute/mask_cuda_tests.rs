// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-demand CUDA mask qualification against independent source fixtures.
//! Generic compute uses host-decoded test inputs; internal-bit storage uses
//! native packed I/O and GPU unpack. Ordinary-reader composition is separate.

use super::{
    enqueue_any_valid, enqueue_unpack, BandMaskInfo, CudaMaskInput, CudaMaskSampling, Error,
    Interpolation, MaskGrid, MaskSourceKind, NativeDeviceRaster, NativeDeviceRasterMut,
    NativeSampleType, ReadSampling,
};
use crate::cuda::test_runtime::{self as runtime, DeviceBuffer, PrimaryContext, Stream};
use crate::io::Window;
use crate::{RasterExtent, ReadGeometryRequest};
use std::ffi::c_void;

include!("../../../../tests/data/dataset_masks/native.rs");

fn tiff_mask_oracle_bytes(value: &serde_json::Value) -> Vec<u8> {
    value
        .as_str()
        .unwrap()
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn upload<T>(buffer: &DeviceBuffer, values: &[T], stream: &Stream) {
    upload_on(buffer, values, stream.raw());
}

fn upload_on<T>(buffer: &DeviceBuffer, values: &[T], stream: usize) {
    runtime::check_runtime(
        unsafe {
            runtime::cudaMemcpyAsync(
                buffer.pointer,
                values.as_ptr().cast(),
                std::mem::size_of_val(values),
                runtime::CUDA_MEMCPY_HOST_TO_DEVICE,
                stream as *mut c_void,
            )
        },
        "upload mask compute fixture",
    );
}

fn output(
    buffer: &DeviceBuffer,
    width: usize,
    height: usize,
    stream: usize,
) -> NativeDeviceRasterMut<'_> {
    runtime::check_runtime(
        unsafe {
            runtime::cudaMemsetAsync(buffer.pointer, 93, buffer.bytes, stream as *mut c_void)
        },
        "initialize mask output padding",
    );
    unsafe {
        NativeDeviceRasterMut::from_raw(
            buffer.pointer.cast(),
            buffer.bytes,
            width,
            height,
            1,
            width * 2 + 3,
            2,
            1,
            NativeSampleType::U8,
        )
        .unwrap()
    }
}

fn check_padding(bytes: &[u8], width: usize, height: usize) {
    let row = width * 2 + 3;
    for r in 0..height {
        for i in 0..row {
            if i % 2 != 0 || i / 2 >= width {
                assert_eq!(bytes[r * row + i], 93, "mask output padding changed");
            }
        }
    }
}

fn source(kind: MaskSourceKind) -> BandMaskInfo {
    BandMaskInfo {
        kind,
        flags: 0,
        storage_image: 0,
        storage_band: 0,
        nodata: None,
    }
}

#[test]
fn mask_input_refuses_missing_storage_and_invalid_alpha_before_cuda() {
    let grid = MaskGrid {
        width: 2,
        height: 1,
        scale: [1.0, 1.0],
        source: Some(Window::new(0, 0, 2, 1).unwrap()),
    };
    assert!(matches!(
        CudaMaskInput::new(source(MaskSourceKind::External), grid, None),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        CudaMaskInput::new(source(MaskSourceKind::Nodata), grid, None),
        Err(Error::InvalidArgument(_))
    ));
    let view = unsafe {
        NativeDeviceRaster::from_raw(
            8usize as *const u8,
            16,
            2,
            1,
            1,
            16,
            8,
            8,
            NativeSampleType::F64,
        )
        .unwrap()
    };
    assert!(matches!(
        CudaMaskInput::new(source(MaskSourceKind::Alpha), grid, Some(view)),
        Err(Error::Unsupported(_))
    ));
}

#[test]
#[ignore = "requires a CUDA device; compute-only GDAL byte-mask corpus"]
fn cuda_masks_gdal_generation_sampling_and_or() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let mut compared = 0;
    for case in MASK_CASES {
        let owner = crate::io::RasterSource::open(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(case.path),
        )
        .unwrap();
        if owner
            .mask_sources(0)
            .unwrap()
            .iter()
            .any(|v| v.kind == MaskSourceKind::Internal)
        {
            continue;
        }
        let request = ReadGeometryRequest {
            window: [0.0, 0.0, case.width as f64, case.height as f64],
            image: RasterExtent::new(case.width, case.height).unwrap(),
            output_shape: None,
            boundless: false,
            fill_value: None,
        };
        let plan = owner
            .plan_masks(0, request, Interpolation::Nearest, None, false, 1 << 26)
            .unwrap();
        let mut all_sampled = Vec::new();
        for band in 0..case.bands {
            let facts = plan.sources()[band];
            let grid = plan.grids()[band];
            let storage = plan.storage(band).unwrap();
            let mut words = Vec::<u64>::new();
            let decoded = if facts.kind == MaskSourceKind::AllValid {
                None
            } else {
                let roi = grid.source.unwrap();
                let info = &storage.info().images[facts.storage_image];
                let dtype = info.sample_type.unwrap();
                let bytes = roi.width() * roi.height() * info.bands * dtype.size();
                words.resize(bytes.div_ceil(8), 0);
                let mut host = unsafe {
                    crate::tiff::NativeRasterMut::from_raw(
                        words.as_mut_ptr().cast(),
                        words.len() * 8,
                        roi.width(),
                        roi.height(),
                        info.bands,
                        roi.width() * info.bands * dtype.size(),
                        info.bands * dtype.size(),
                        dtype.size(),
                        dtype,
                    )
                    .unwrap()
                };
                storage
                    .read_native_host(facts.storage_image, roi.as_array(), &mut host)
                    .unwrap();
                let device = DeviceBuffer::new(words.len() * 8);
                upload(&device, &words, &stream);
                Some((device, dtype, info.bands, roi))
            };
            let input = decoded.as_ref().map(|(d, dtype, bands, roi)| unsafe {
                NativeDeviceRaster::from_raw(
                    d.pointer.cast(),
                    d.bytes,
                    roi.width(),
                    roi.height(),
                    *bands,
                    roi.width() * bands * dtype.size(),
                    bands * dtype.size(),
                    dtype.size(),
                    *dtype,
                )
                .unwrap()
            });
            let result = DeviceBuffer::new(case.height * (case.width * 2 + 3));
            let mut execution = unsafe {
                CudaMaskInput::new(facts, grid, input)
                    .unwrap()
                    .enqueue(
                        CudaMaskSampling::from_read_sampling(plan.sampling()).unwrap(),
                        output(&result, case.width, case.height, stream.raw()),
                        context.raw(),
                        stream.raw(),
                    )
                    .unwrap()
            };
            execution.wait().unwrap();
            assert!(execution.query().unwrap());
            execution.close().unwrap();
            drop(execution);
            let mut bytes = vec![0u8; result.bytes];
            result.copy_to(&mut bytes);
            check_padding(&bytes, case.width, case.height);
            let actual: Vec<_> = (0..case.height)
                .flat_map(|r| {
                    let bytes = &bytes;
                    (0..case.width).map(move |c| bytes[r * (case.width * 2 + 3) + c * 2])
                })
                .collect();
            assert_eq!(
                actual,
                &case.masks[band * case.width * case.height..(band + 1) * case.width * case.height],
                "{} band {band}",
                case.path
            );
            all_sampled.extend(actual);
        }
        if case.flags[0] & 2 == 0 && case.bands != 4 {
            let device = DeviceBuffer::new(all_sampled.len());
            upload(&device, &all_sampled, &stream);
            let input = unsafe {
                NativeDeviceRaster::from_raw(
                    device.pointer.cast(),
                    device.bytes,
                    case.width,
                    case.height,
                    case.bands,
                    case.width,
                    1,
                    case.width * case.height,
                    NativeSampleType::U8,
                )
                .unwrap()
            };
            let result = DeviceBuffer::new(case.height * (case.width * 2 + 3));
            let mut execution = unsafe {
                enqueue_any_valid(
                    input,
                    output(&result, case.width, case.height, stream.raw()),
                    context.raw(),
                    stream.raw(),
                )
                .unwrap()
            };
            execution.wait().unwrap();
            assert!(execution.query().unwrap());
            execution.close().unwrap();
            drop(execution);
            let mut bytes = vec![0u8; result.bytes];
            result.copy_to(&mut bytes);
            check_padding(&bytes, case.width, case.height);
            for r in 0..case.height {
                for c in 0..case.width {
                    assert_eq!(
                        bytes[r * (case.width * 2 + 3) + c * 2],
                        case.dataset[r * case.width + c],
                        "{} dataset",
                        case.path
                    );
                }
            }
        }
        compared += 1;
    }
    assert_ne!(compared, 0);
    eprintln!("GDAL non-bit source compute cases: {compared}");
}

#[test]
#[ignore = "requires a CUDA device; packed-bit compute and native nearest geometry"]
fn cuda_masks_bit_orders_fractional_boundless_sampling() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let packed = [0x5bu8, 0xabu8, 0xff, 0, 0x19, 0x60, 0x2c, 0xff];
    let source = DeviceBuffer::new(packed.len());
    for selected_stream in [stream.raw(), 0, 1, 2] {
        upload_on(&source, &packed, selected_stream);
        for offset in 0..8 {
            for order in [1, 2] {
                let result = DeviceBuffer::new(2 * (11 * 2 + 3));
                let mut execution = unsafe {
                    enqueue_unpack(
                        source.pointer.cast(),
                        source.bytes,
                        4,
                        offset,
                        order,
                        output(&result, 11, 2, selected_stream),
                        context.raw(),
                        selected_stream,
                    )
                    .unwrap()
                };
                execution.wait().unwrap();
                assert!(execution.query().unwrap());
                execution.close().unwrap();
                drop(execution);
                let mut bytes = vec![0u8; result.bytes];
                result.copy_to(&mut bytes);
                check_padding(&bytes, 11, 2);
                for r in 0..2 {
                    for c in 0..11 {
                        let bit = offset + c;
                        let shift = if order == 1 { 7 - bit % 8 } else { bit % 8 };
                        let expected = if packed[r * 4 + bit / 8] & (1 << shift) != 0 {
                            255
                        } else {
                            0
                        };
                        assert_eq!(
                            bytes[r * 25 + c * 2],
                            expected,
                            "order={order} offset={offset} row={r} col={c}"
                        );
                    }
                }
            }
        }
    }
    let values = [0u8, 1, 128, 255, 12, 0, 7, 9, 255, 1, 0, 128];
    let device = DeviceBuffer::new(values.len());
    upload(&device, &values, &stream);
    for (window, boundless, width, height) in [
        ([0.75, 0.25, 2.5, 2.5], false, 3, 2),
        ([-2.0, -1.0, 7.0, 5.0], true, 7, 5),
        ([0.0, 0.0, 4.0, 3.0], false, 2, 2),
    ] {
        let sampling = ReadSampling::new(
            ReadGeometryRequest {
                window,
                image: RasterExtent::new(4, 3).unwrap(),
                output_shape: Some([height, width]),
                boundless,
                fill_value: None,
            },
            Interpolation::Nearest,
        )
        .unwrap();
        let grid = MaskGrid {
            width: 4,
            height: 3,
            scale: [1.0, 1.0],
            source: Some(Window::new(0, 0, 4, 3).unwrap()),
        };
        let input = unsafe {
            NativeDeviceRaster::from_raw(
                device.pointer.cast(),
                device.bytes,
                4,
                3,
                1,
                4,
                1,
                1,
                NativeSampleType::U8,
            )
            .unwrap()
        };
        let facts = super::super::BandMaskInfo {
            kind: MaskSourceKind::External,
            flags: 2,
            storage_image: 0,
            storage_band: 0,
            nodata: None,
        };
        let result = DeviceBuffer::new(height * (width * 2 + 3));
        let mut execution = unsafe {
            CudaMaskInput::new(facts, grid, Some(input))
                .unwrap()
                .enqueue(
                    CudaMaskSampling::from_read_sampling(sampling).unwrap(),
                    output(&result, width, height, stream.raw()),
                    context.raw(),
                    stream.raw(),
                )
                .unwrap()
        };
        execution.wait().unwrap();
        execution.close().unwrap();
        drop(execution);
        let mut bytes = vec![0u8; result.bytes];
        result.copy_to(&mut bytes);
        check_padding(&bytes, width, height);
        for r in 0..height {
            for c in 0..width {
                let x = window[0] + (c as f64 + 0.5) * window[2] / width as f64;
                let y = window[1] + (r as f64 + 0.5) * window[3] / height as f64;
                let expected = if x < 0.0 || y < 0.0 || x >= 4.0 || y >= 3.0 {
                    0
                } else {
                    values[y.floor() as usize * 4 + x.floor() as usize]
                };
                assert_eq!(bytes[r * (width * 2 + 3) + c * 2], expected);
            }
        }
    }
}

pub(crate) struct PackedBacking {
    context: usize,
    device: Option<DeviceBuffer>,
    pub(crate) pinned: *mut c_void,
    pub(crate) bytes: usize,
    drops: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

extern "C" {
    fn cudaHostAlloc(pointer: *mut *mut c_void, bytes: usize, flags: u32) -> i32;
    fn cudaFreeHost(pointer: *mut c_void) -> i32;
}

// SAFETY: backing pointers are opaque and immutable. The final owner activates
// its retained live context before freeing either allocation; Arc serializes
// final destruction and the counter is atomic.
unsafe impl Send for PackedBacking {}
unsafe impl Sync for PackedBacking {}

impl Drop for PackedBacking {
    fn drop(&mut self) {
        let Ok(guard) = crate::cuda::activate_context(self.context) else {
            std::process::abort();
        };
        if !self.pinned.is_null() && unsafe { cudaFreeHost(self.pinned) } != 0 {
            std::process::abort();
        }
        drop(self.device.take());
        self.drops.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if guard.restore().is_err() {
            std::process::abort();
        }
    }
}

unsafe extern "C" fn retain_packed_backing(owner: *mut c_void) {
    std::sync::Arc::increment_strong_count(owner.cast::<PackedBacking>());
}
unsafe extern "C" fn release_packed_backing(owner: *mut c_void) {
    std::sync::Arc::decrement_strong_count(owner.cast::<PackedBacking>());
}

pub(crate) fn packed_resource(
    context: usize,
    device: bool,
    drops: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
    backing_bytes: usize,
    hard_capacity: usize,
) -> (
    crate::memory_resource::MemoryResource,
    std::sync::Arc<PackedBacking>,
) {
    use crate::memory::Residency;
    use crate::memory_resource::{
        MemoryResource, MemoryResourceKind, MemoryResourceOptions, PreallocatedMemory,
    };
    let mut backing = PackedBacking {
        context,
        device: None,
        pinned: std::ptr::null_mut(),
        bytes: backing_bytes,
        drops: drops.clone(),
    };
    let pointer = if device {
        backing.device = Some(DeviceBuffer::new(backing.bytes));
        backing.device.as_ref().unwrap().pointer
    } else {
        runtime::check_runtime(
            unsafe { cudaHostAlloc(&mut backing.pinned, backing.bytes, 0) },
            "allocate ready packed-mask test backing",
        );
        backing.pinned
    };
    let residency = if device {
        Residency::CudaDevice
    } else {
        Residency::PinnedHost
    };
    let backing = std::sync::Arc::new(backing);
    let options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::Preallocated,
            residency,
            context,
            0,
            1,
            hard_capacity,
            1,
        )
    }
    .unwrap();
    let resource = unsafe {
        MemoryResource::preallocated(
            options,
            PreallocatedMemory {
                data: pointer,
                extent_bytes: backing.bytes,
                allocation_alignment: 1,
                owner: std::sync::Arc::as_ptr(&backing).cast_mut().cast(),
                retain: retain_packed_backing,
                release: release_packed_backing,
            },
        )
    }
    .unwrap();
    (resource, backing)
}

#[test]
#[ignore = "requires CUDA; native retained packed I/O and GPU unpack against GDAL"]
fn cuda_masks_native_internal_storage_blocks_crops_and_retention() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let (mut compared, mut lsb, mut multiple) = (0, 0, 0);
    for case in MASK_CASES {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(case.path);
        let owner = crate::io::RasterSource::open(&path).unwrap();
        let facts = owner.mask_sources(0).unwrap()[0];
        if facts.kind != MaskSourceKind::Internal {
            continue;
        }
        let image = owner.dataset_info().image(facts.storage_image).unwrap();
        if image.raw_compression() != 1 {
            continue;
        }
        let rects = [
            [0, 0, case.width, case.height],
            [1, 1, case.width - 2, case.height - 2],
        ];
        for rect in rects {
            let selected_stream = if rect[0] == 0 { stream.raw() } else { 0 };
            let owner = crate::io::RasterSource::open(&path).unwrap();
            let geometry = ReadGeometryRequest {
                window: rect.map(|v| v as f64),
                image: RasterExtent::new(case.width, case.height).unwrap(),
                output_shape: None,
                boundless: false,
                fill_value: None,
            };
            let plan = owner
                .plan_masks(0, geometry, Interpolation::Nearest, None, false, 1 << 24)
                .unwrap();
            let result = DeviceBuffer::new(rect[3] * (rect[2] * 2 + 3));
            let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut execution = unsafe {
                plan.enqueue_internal_storage_cuda(
                    0,
                    output(&result, rect[2], rect[3], selected_stream),
                    context.raw(),
                    selected_stream,
                    result.bytes,
                    packed_resource(context.raw(), true, &drops, 8192, 4096).0,
                    packed_resource(context.raw(), false, &drops, 8192, 4096).0,
                    1 << 24,
                )
            }
            .unwrap();
            let receipt = execution.receipt();
            eprintln!("packed source {} {rect:?}: {receipt:?}", case.path);
            assert_eq!(receipt.storage_image, Some(facts.storage_image));
            assert!(receipt.storage_read_bytes > 0 && receipt.storage_read_calls > 0);
            assert!(receipt.host_to_device_bytes > 0);
            assert_eq!(receipt.device_to_host_bytes, 0);
            assert_eq!(receipt.decoded_bytes, rect[2] * rect[3]);
            assert_eq!(receipt.allocation_count, 2);
            multiple += usize::from(receipt.kernel_launches > 1);
            lsb += usize::from(owner.batch_image(facts.storage_image).unwrap().fill_order == 2);
            drop(plan);
            drop(owner);
            if rect[0] == 0 {
                execution.wait().unwrap();
                assert!(execution.query().unwrap());
                execution.close().unwrap();
            }
            drop(execution);
            assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 2);
            let mut observed = vec![0u8; result.bytes];
            result.copy_to(&mut observed);
            check_padding(&observed, rect[2], rect[3]);
            let actual: Vec<_> = (0..rect[3])
                .flat_map(|row| (0..rect[2]).map(move |col| (row, col)))
                .map(|(row, col)| observed[row * (rect[2] * 2 + 3) + col * 2])
                .collect();
            let expected: Vec<_> = (rect[1]..rect[1] + rect[3])
                .flat_map(|row| {
                    (rect[0]..rect[0] + rect[2]).map(move |col| case.masks[row * case.width + col])
                })
                .collect();
            assert_eq!(actual, expected, "{} {rect:?}", case.path);
            assert_eq!(receipt.retained_device_bytes, result.bytes + 8192);
            assert_eq!(receipt.retained_pinned_host_bytes, 8192);
            let required = result.bytes + 8192 + 8192 + receipt.retained_host_bytes;
            let owner = crate::io::RasterSource::open(&path).unwrap();
            let plan = owner
                .plan_masks(0, geometry, Interpolation::Nearest, None, false, 1 << 24)
                .unwrap();
            let exact = unsafe {
                plan.enqueue_internal_storage_cuda(
                    0,
                    output(&result, rect[2], rect[3], selected_stream),
                    context.raw(),
                    selected_stream,
                    result.bytes,
                    packed_resource(context.raw(), true, &drops, 8192, 4096).0,
                    packed_resource(context.raw(), false, &drops, 8192, 4096).0,
                    required,
                )
            }
            .unwrap();
            drop(exact);
            let mut exact_observed = vec![0u8; result.bytes];
            result.copy_to(&mut exact_observed);
            let exact_pixels: Vec<_> = (0..rect[3])
                .flat_map(|row| (0..rect[2]).map(move |col| (row, col)))
                .map(|(row, col)| exact_observed[row * (rect[2] * 2 + 3) + col * 2])
                .collect();
            assert_eq!(exact_pixels, expected);
            check_padding(&exact_observed, rect[2], rect[3]);
            let (device_resource, device_backing) =
                packed_resource(context.raw(), true, &drops, 8192, 4096);
            let (pinned_resource, pinned_backing) =
                packed_resource(context.raw(), false, &drops, 8192, 4096);
            let error = unsafe {
                plan.enqueue_internal_storage_cuda(
                    0,
                    output(&result, rect[2], rect[3], selected_stream),
                    context.raw(),
                    selected_stream,
                    result.bytes,
                    device_resource.clone(),
                    pinned_resource.clone(),
                    required - 1,
                )
            }
            .err()
            .unwrap();
            assert!(matches!(error, Error::ResourceLimit(_)));
            assert_eq!(device_resource.info().unwrap().allocation_requests, 0);
            assert_eq!(pinned_resource.info().unwrap().allocation_requests, 0);
            drop((
                device_resource,
                device_backing,
                pinned_resource,
                pinned_backing,
            ));
            runtime::check_runtime(
                unsafe { runtime::cudaStreamSynchronize(selected_stream as *mut c_void) },
                "observe unchanged mask output",
            );
            result.copy_to(&mut observed);
            assert!(observed.iter().all(|&v| v == 93));
            compared += 1;
        }
    }
    assert!(compared > 0 && lsb > 0 && multiple > 0);
    eprintln!("native packed source ROI comparisons: {compared}, LSB {lsb}, multiblock {multiple}");
}

#[test]
#[ignore = "requires CUDA; internal compressed-mask refusal preserves output"]
fn cuda_masks_compressed_internal_refuses_before_submission() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let mut compared = 0;
    for case in MASK_CASES {
        let owner = crate::io::RasterSource::open(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(case.path),
        )
        .unwrap();
        let facts = owner.mask_sources(0).unwrap()[0];
        if facts.kind != MaskSourceKind::Internal
            || owner
                .dataset_info()
                .image(facts.storage_image)
                .unwrap()
                .raw_compression()
                == 1
        {
            continue;
        }
        let geometry = ReadGeometryRequest {
            window: [0.0, 0.0, case.width as f64, case.height as f64],
            image: RasterExtent::new(case.width, case.height).unwrap(),
            output_shape: None,
            boundless: false,
            fill_value: None,
        };
        let plan = owner
            .plan_masks(0, geometry, Interpolation::Nearest, None, false, 1 << 24)
            .unwrap();
        let result = DeviceBuffer::new(case.height * (case.width * 2 + 3));
        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let error = unsafe {
            plan.enqueue_internal_storage_cuda(
                0,
                output(&result, case.width, case.height, stream.raw()),
                context.raw(),
                stream.raw(),
                result.bytes,
                packed_resource(context.raw(), true, &drops, 4096, 4096).0,
                packed_resource(context.raw(), false, &drops, 4096, 4096).0,
                1 << 24,
            )
        }
        .err()
        .unwrap();
        assert!(matches!(error, Error::Unsupported(_)));
        stream.synchronize();
        let mut observed = vec![0u8; result.bytes];
        result.copy_to(&mut observed);
        assert!(observed.iter().all(|&v| v == 93));
        compared += 1;
    }
    assert!(compared > 0);
    eprintln!("compressed internal source refusals: {compared}");
}

#[test]
#[ignore = "requires CUDA; retained native file and I/O failure atomicity"]
fn cuda_masks_internal_storage_retained_file_and_io_failure() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let case = MASK_CASES
        .iter()
        .find(|case| case.path.ends_with("/internal_uncompressed.tif"))
        .unwrap();
    let directory = std::env::temp_dir().join(format!(
        "cugeo-packed-source-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("source.tif");
    let renamed = directory.join("retained.tif");
    let geometry = ReadGeometryRequest {
        window: [0.0, 0.0, case.width as f64, case.height as f64],
        image: RasterExtent::new(case.width, case.height).unwrap(),
        output_shape: None,
        boundless: false,
        fill_value: None,
    };
    let result = DeviceBuffer::new(case.height * (case.width * 2 + 3));
    let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for corrupt in [false, true] {
        std::fs::copy(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(case.path),
            &path,
        )
        .unwrap();
        let owner = crate::io::RasterSource::open(&path).unwrap();
        let plan = owner
            .plan_masks(0, geometry, Interpolation::Nearest, None, false, 1 << 24)
            .unwrap();
        if corrupt {
            std::fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(0)
                .unwrap();
        } else {
            std::fs::rename(&path, &renamed).unwrap();
        }
        let (device_resource, device_backing) =
            packed_resource(context.raw(), true, &drops, 8192, 4096);
        let (pinned_resource, pinned_backing) =
            packed_resource(context.raw(), false, &drops, 8192, 4096);
        drop((device_backing, pinned_backing));
        if corrupt {
            let refused = unsafe {
                plan.enqueue_internal_storage_cuda(
                    0,
                    output(&result, case.width, case.height, stream.raw()),
                    context.raw(),
                    stream.raw(),
                    result.bytes,
                    device_resource.clone(),
                    pinned_resource.clone(),
                    12000,
                )
            };
            assert!(matches!(refused, Err(Error::ResourceLimit(_))));
            assert_eq!(device_resource.info().unwrap().allocation_requests, 0);
            assert_eq!(pinned_resource.info().unwrap().allocation_requests, 0);
            stream.synchronize();
            let mut untouched = vec![0u8; result.bytes];
            result.copy_to(&mut untouched);
            assert!(untouched.iter().all(|&v| v == 93));
        }
        let execution = unsafe {
            plan.enqueue_internal_storage_cuda(
                0,
                output(&result, case.width, case.height, stream.raw()),
                context.raw(),
                stream.raw(),
                result.bytes,
                device_resource,
                pinned_resource,
                1 << 24,
            )
        };
        drop(plan);
        drop(owner);
        if corrupt {
            assert!(matches!(execution, Err(Error::Io(_))));
        } else {
            drop(execution.unwrap());
        }
        stream.synchronize();
        let mut observed = vec![0u8; result.bytes];
        result.copy_to(&mut observed);
        if corrupt {
            assert!(observed.iter().all(|&v| v == 93));
        } else {
            check_padding(&observed, case.width, case.height);
            let actual: Vec<_> = (0..case.height)
                .flat_map(|row| (0..case.width).map(move |col| (row, col)))
                .map(|(row, col)| observed[row * (case.width * 2 + 3) + col * 2])
                .collect();
            assert_eq!(actual, case.masks[..case.width * case.height]);
        }
    }
    assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 4);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(renamed).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
#[ignore = "requires CUDA; encoded-only mask download and retained pinned resource"]
fn cuda_masks_packed_download_budget_and_retained_resource() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let values = [
        0u8, 1, 128, 255, 0, 1, 0, 255, 128, 255, 0, 0, 1, 128, 0, 1, 0, 0,
    ];
    let source = DeviceBuffer::new(values.len());
    let destination = DeviceBuffer::new(16);
    upload(&source, &values, &stream);
    runtime::check_runtime(
        unsafe {
            runtime::cudaMemsetAsync(
                destination.pointer,
                93,
                destination.bytes,
                stream.raw() as *mut c_void,
            )
        },
        "initialize packed output",
    );
    let raw = unsafe {
        NativeDeviceRaster::from_raw(
            source.pointer.cast(),
            source.bytes,
            9,
            2,
            1,
            9,
            1,
            1,
            NativeSampleType::U8,
        )
        .unwrap()
    };
    let output = unsafe {
        NativeDeviceRasterMut::from_raw(
            destination.pointer.cast::<u8>().add(1),
            4,
            2,
            2,
            1,
            2,
            1,
            1,
            NativeSampleType::U8,
        )
        .unwrap()
    };
    let retained = source.bytes + destination.bytes;
    let mut execution = unsafe {
        crate::io::enqueue_pack(raw, output, context.raw(), stream.raw(), retained, 1 << 20)
            .unwrap()
    };
    let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (pinned, backing) = packed_resource(context.raw(), false, &drops, 8192, 4096);
    let pointer = pinned.allocate(4, 1, stream.raw()).unwrap().cast::<u8>();
    drop(backing);
    let required = retained + std::mem::size_of::<super::CudaMaskExecution>() + 8192;
    for (declared, budget) in [(4096, 1 << 20), (8191, 1 << 20), (8192, required - 1)] {
        let rejected = unsafe {
            execution.download_packed(
                pinned.clone(),
                pointer,
                4,
                declared,
                context.raw(),
                stream.raw(),
                retained,
                budget,
            )
        }
        .unwrap_err();
        assert!(if declared < 8192 {
            matches!(rejected, Error::Buffer(_))
        } else {
            matches!(rejected, Error::ResourceLimit(_))
        });
        assert_eq!(execution.packed_download_facts(), (0, 0, 0));
        assert_eq!(pinned.info().unwrap().allocation_requests, 1);
    }
    unsafe {
        execution
            .download_packed(
                pinned.clone(),
                pointer,
                4,
                8192,
                context.raw(),
                stream.raw(),
                retained,
                required,
            )
            .unwrap();
    }
    assert_eq!(pinned.info().unwrap().current_bytes, 4);
    drop(pinned);
    assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 0);
    execution.wait().unwrap();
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
    assert_eq!(execution.packed_bytes().unwrap(), expected);
    assert_eq!(execution.packed_download_facts(), (8192, 4, 4));
    assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 0);
    execution.close().unwrap();
    assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[cfg(feature = "nvtiff")]
#[test]
#[ignore = "requires CUDA/nvTIFF; combined source sampling admission contracts"]
fn mask_sampling_preserves_bounded_fill_and_integer_reduction_policies() {
    let image = RasterExtent::new(16, 16).unwrap();
    let request = ReadGeometryRequest {
        window: [0.0, 0.0, 8.0, 8.0],
        image,
        output_shape: Some([4, 4]),
        boundless: false,
        fill_value: None,
    };
    let sampling = ReadSampling::new(request, Interpolation::Bilinear).unwrap();
    assert_eq!(
        sampling.geometry.destination_to_source,
        Some([0.0, 2.0, 0.0, 0.0, 0.0, 2.0])
    );
    let filled = ReadGeometryRequest {
        fill_value: Some(17.0),
        ..request
    };
    assert!(ReadSampling::new(filled, Interpolation::Nearest).is_ok());
    assert!(matches!(
        ReadSampling::new(filled, Interpolation::Bilinear),
        Err(Error::Unsupported(_))
    ));
    #[cfg(feature = "nvjpeg2k")]
    {
        let jp2 = crate::Jpeg2000ImageSpec::new(
            crate::Jpeg2000ReferenceGrid::new(0, 0, 16, 16).unwrap(),
            1,
            16,
            5,
        )
        .unwrap();
        assert!(crate::Jpeg2000AffinePlan::for_read(
            jp2,
            request,
            Interpolation::Bilinear,
            0,
            None,
            None,
        )
        .is_ok());
        for method in [Interpolation::Nearest, Interpolation::Bilinear] {
            assert!(matches!(
                crate::Jpeg2000AffinePlan::for_read(jp2, filled, method, 0, None, None,),
                Err(Error::Unsupported(_))
            ));
        }
    }
    let _context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/tiff_cuda_masks/all_valid.tif");
    let source = crate::io::RasterSource::open(&path).unwrap();
    let base = source.dataset_info().image(0).unwrap();
    let request = ReadGeometryRequest {
        window: [0.0, 0.0, 4.0, 4.0],
        image: RasterExtent::new(base.width(), base.height()).unwrap(),
        output_shape: Some([2, 2]),
        boundless: false,
        fill_value: None,
    };
    let dataset = std::sync::Arc::new(crate::io::Dataset::open(path).unwrap());
    assert!(matches!(
        unsafe {
            crate::NvTiffWindowPrepared::new(
                std::sync::Arc::clone(&dataset),
                0,
                request,
                Interpolation::Bilinear,
                stream.raw(),
                false,
                None,
            )
        },
        Err(Error::Unsupported(_))
    ));
    let filled = ReadGeometryRequest {
        fill_value: Some(17.0),
        ..request
    };
    assert!(matches!(
        unsafe {
            crate::NvTiffWindowPrepared::new(
                std::sync::Arc::clone(&dataset),
                0,
                filled,
                Interpolation::Nearest,
                stream.raw(),
                false,
                None,
            )
        },
        Err(Error::Unsupported(_))
    ));
    let mut positive = unsafe {
        crate::NvTiffWindowPrepared::new(
            std::sync::Arc::clone(&dataset),
            0,
            request,
            Interpolation::Nearest,
            stream.raw(),
            false,
            None,
        )
    }
    .unwrap();
    positive.close().unwrap();
}

#[test]
#[ignore = "requires CUDA; immutable preallocated extent and resource admission guards"]
fn cuda_masks_registered_backing_extent_guards() {
    use crate::memory::Residency;
    use crate::memory_resource::{MemoryResource, MemoryResourceKind, MemoryResourceOptions};
    extern "C" {
        fn cugeo_raster_memory_resource_preallocated_extent_impl(
            resource: *mut c_void,
            output: *mut usize,
        ) -> i32;
    }
    let mut cleared = usize::MAX;
    assert_eq!(
        unsafe {
            cugeo_raster_memory_resource_preallocated_extent_impl(
                std::ptr::null_mut(),
                &mut cleared,
            )
        },
        1
    );
    assert_eq!(cleared, 0);
    let context = PrimaryContext::retain(0);
    let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for device in [false, true] {
        let (mut resource, backing) = packed_resource(context.raw(), device, &drops, 8192, 4096);
        assert_eq!(resource.preallocated_extent().unwrap(), backing.bytes);
        assert_eq!(
            unsafe {
                cugeo_raster_memory_resource_preallocated_extent_impl(
                    resource.native_handle(),
                    std::ptr::null_mut(),
                )
            },
            1
        );
        assert_eq!(resource.info().unwrap().hard_capacity_bytes, 4096);
        runtime::check_driver(
            unsafe { runtime::cuCtxSetCurrent(std::ptr::null_mut()) },
            "clear current context for extent refusal",
        );
        let refused = resource.preallocated_extent();
        context.make_current();
        assert!(matches!(refused, Err(Error::CudaUnavailable(_))));
        resource.close().unwrap();
        assert!(matches!(
            resource.preallocated_extent(),
            Err(Error::InvalidArgument(_))
        ));
    }
    let options = unsafe {
        MemoryResourceOptions::new(
            MemoryResourceKind::CudaAsyncPool,
            Residency::CudaDevice,
            context.raw(),
            0,
            256,
            4096,
            1,
        )
    }
    .unwrap();
    let mut resource = MemoryResource::cuda_async_pool(options).unwrap();
    assert!(matches!(
        resource.preallocated_extent(),
        Err(Error::InvalidArgument(_))
    ));
    resource.close().unwrap();
    assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[cfg(feature = "nvtiff")]
include!("retained_tiff_tests.rs");

include!("external_tiff_tests.rs");

include!("internal_budget_tests.rs");

#[cfg(feature = "nvtiff")]
include!("source_view_tests.rs");

#[test]
fn addressed_span_union_matches_independent_byte_sets() {
    use std::collections::BTreeSet;
    for spans in [
        [(1, 64), (129, 64), (257, 64)],
        [(9, 64), (9, 64), (9, 64)],
        [(32, 64), (1, 64), (96, 16)],
        [(1, 128), (17, 32), (49, 1)],
        [(1, 3), (8, 2), (15, 3)],
        [(0, 0), (17, 0), (2, 0)],
    ] {
        let expected: BTreeSet<_> = spans
            .iter()
            .flat_map(|&(start, bytes)| start..start + bytes)
            .collect();
        assert_eq!(super::span_union_bytes(spans).unwrap(), expected.len());
    }
    for left in 0..8 {
        for right in 0..8 {
            for length in 0..8 {
                let spans = [(left, length), (right, 8 - length), (3, 2)];
                let expected: BTreeSet<_> = spans
                    .iter()
                    .flat_map(|&(start, bytes)| start..start + bytes)
                    .collect();
                assert_eq!(super::span_union_bytes(spans).unwrap(), expected.len());
            }
        }
    }
    assert_eq!(
        super::span_union_bytes([(0, usize::MAX)]).unwrap(),
        usize::MAX
    );
    assert!(matches!(
        super::span_union_bytes([(usize::MAX - 3, 4)]),
        Err(Error::Buffer(_))
    ));
}

#[test]
fn destination_origin_checks_exact_centers_without_cuda() {
    let destination = unsafe {
        NativeDeviceRaster::from_raw(
            std::ptr::NonNull::<u8>::dangling().as_ptr(),
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            NativeSampleType::U8,
        )
        .unwrap()
    };
    let mut sampling = CudaMaskSampling {
        image: RasterExtent::new(32, 3).unwrap(),
        output_shape: [1, 1],
        destination_origin: [0; 2],
        destination_to_source: [0., 32. / 31., 0., 0., 0., 1.],
        physical_bounds: [0., 0., 32., 3.],
        has_source: true,
    };
    let bound = crate::cuda::MAXIMUM_EXACT_HALF_INTEGER;
    for origin in [[0, 0], [9, 1], [bound - 1, bound - 1]] {
        sampling.destination_origin = origin;
        sampling.validate(&destination).unwrap();
    }
    for origin in [[bound, 0], [0, bound], [usize::MAX, 0], [0, usize::MAX]] {
        sampling.destination_origin = origin;
        assert!(matches!(
            sampling.validate(&destination),
            Err(Error::InvalidArgument(_))
        ));
    }
}
