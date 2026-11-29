// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand through tests/writer_masks/run_gpu.sh and library GPU admission.

use crate::cuda::test_runtime::{self as gpu_runtime, DeviceBuffer, PrimaryContext, Stream};
use crate::io::masks::cuda_compute::mask_cuda_tests::packed_resource;
use crate::io::masks::cuda_pack::enqueue_pack;
use std::ffi::c_void;
use std::sync::{atomic::AtomicUsize, Arc};

extern "C" {
    fn dlsym(handle: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
}
fn observe_symbol(name: &std::ffi::CStr) -> *mut c_void {
    let pointer = unsafe { dlsym(std::ptr::null_mut(), name.as_ptr()) };
    assert!(!pointer.is_null(), "required real CUDA observer {name:?}");
    pointer
}
fn observe_begin(copy_failure: u32) {
    unsafe {
        std::mem::transmute::<*mut c_void, extern "C" fn()>(observe_symbol(
            c"cugeo_test_mask_wait_begin",
        ))();
        std::mem::transmute::<*mut c_void, extern "C" fn(u32)>(observe_symbol(
            c"cugeo_test_mask_copy_begin",
        ))(copy_failure);
    }
}
fn observe_workspace_begin() {
    unsafe {
        std::mem::transmute::<*mut c_void, extern "C" fn()>(observe_symbol(
            c"cugeo_test_writer_mask_workspace_begin",
        ))();
    }
}
fn observed(name: &std::ffi::CStr) -> u64 {
    unsafe { std::mem::transmute::<*mut c_void, extern "C" fn() -> u64>(observe_symbol(name))() }
}

struct ForeignContext {
    pointer: *mut c_void,
    previous: *mut c_void,
}
impl ForeignContext {
    fn new() -> Self {
        extern "C" {
            fn cuCtxCreate_v2(context: *mut *mut c_void, flags: u32, device: i32) -> i32;
        }
        let previous = gpu_runtime::current_context() as *mut c_void;
        let mut device = 0;
        gpu_runtime::check_driver(
            unsafe { gpu_runtime::cuDeviceGet(&mut device, 0) },
            "resolve test device",
        );
        let mut pointer = std::ptr::null_mut();
        gpu_runtime::check_driver(
            unsafe { cuCtxCreate_v2(&mut pointer, 0, device) },
            "create foreign caller context",
        );
        Self { pointer, previous }
    }
}
impl Drop for ForeignContext {
    fn drop(&mut self) {
        extern "C" {
            fn cuCtxDestroy_v2(context: *mut c_void) -> i32;
        }
        if unsafe { gpu_runtime::cuCtxSetCurrent(self.previous) } != 0
            || unsafe { cuCtxDestroy_v2(self.pointer) } != 0
        {
            std::process::abort();
        }
    }
}

fn apply_gpu_mask(
    mask: &mut MaskStaging,
    window: Window,
    values: &[u8],
    context: usize,
    stream: &Stream,
    fail_copy: bool,
) -> Result<()> {
    let (width, height) = (window.width(), window.height());
    let bytes = width.div_ceil(8) * height;
    let source = DeviceBuffer::new(values.len() + 64);
    let output = DeviceBuffer::new(bytes + 31);
    gpu_runtime::check_runtime(
        unsafe {
            gpu_runtime::cudaMemcpyAsync(
                source.pointer,
                values.as_ptr().cast(),
                values.len(),
                1,
                stream.as_ptr(),
            )
        },
        "produce writer mask input",
    );
    let input = unsafe {
        NativeDeviceRaster::from_raw(
            source.pointer.cast(),
            source.bytes,
            width,
            height,
            1,
            width,
            1,
            1,
            NativeSampleType::U8,
        )
    }
    .unwrap();
    let destination = unsafe {
        NativeDeviceRasterMut::from_raw(
            output.pointer.cast(),
            output.bytes,
            width.div_ceil(8),
            height,
            1,
            width.div_ceil(8),
            1,
            1,
            NativeSampleType::U8,
        )
    }
    .unwrap();
    let mut execution = unsafe {
        enqueue_pack(
            input,
            destination,
            context,
            stream.raw(),
            source.bytes + output.bytes,
            1 << 20,
        )
    }
    .unwrap();
    let drops = Arc::new(AtomicUsize::new(0));
    let (resource, backing) = packed_resource(context, false, &drops, 8192, 4096);
    eprintln!(
        "caller-created one-record resource known controls={} bytes outside PACK budget",
        crate::memory_resource::MemoryResource::control_bytes(1).unwrap()
    );
    let weak = Arc::downgrade(&backing);
    let allocation_stream = Stream::non_blocking();
    let pointer = resource
        .allocate(bytes + 3, 1, allocation_stream.raw())
        .unwrap()
        .cast::<u8>();
    unsafe {
        std::ptr::write_bytes(backing.pinned, 93, backing.bytes);
    }
    observe_begin(u32::from(fail_copy));
    for declared_backing in [4096, backing.bytes - 1] {
        assert!(matches!(
            unsafe {
                execution.download_packed(
                    resource.clone(),
                    pointer,
                    bytes + 3,
                    declared_backing,
                    context,
                    stream.raw(),
                    source.bytes + output.bytes,
                    1 << 20,
                )
            },
            Err(Error::Buffer(_))
        ));
        assert_eq!(observed(c"cugeo_test_mask_copy_bytes"), 0);
        let unchanged =
            unsafe { std::slice::from_raw_parts(backing.pinned.cast::<u8>(), backing.bytes) };
        assert!(unchanged.iter().all(|value| *value == 93));
    }
    assert!(matches!(
        unsafe {
            execution.download_packed(
                resource.clone(),
                pointer,
                bytes + 3,
                backing.bytes,
                context,
                stream.raw(),
                source.bytes + output.bytes,
                1,
            )
        },
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(observed(c"cugeo_test_mask_copy_bytes"), 0);
    let result = unsafe {
        execution.download_packed(
            resource.clone(),
            pointer,
            bytes + 3,
            backing.bytes,
            context,
            stream.raw(),
            source.bytes + output.bytes,
            1 << 20,
        )
    };
    if fail_copy {
        assert!(matches!(result, Err(Error::Cuda(_))));
        assert_eq!(observed(c"cugeo_test_mask_copy_bytes"), 0);
        execution.close().unwrap();
        drop(resource);
        drop(backing);
        assert!(weak.upgrade().is_none());
        return Ok(());
    }
    result.unwrap();
    drop(resource);
    drop(backing);
    assert!(weak.upgrade().is_some());
    execution.wait().unwrap();
    let payload = execution.packed_bytes().unwrap();
    assert_eq!(payload, model_pack(values, width));
    let stored = mask.write_packed(window, payload, &mut [0; 3]);
    let held = weak.upgrade().unwrap();
    let tail = unsafe {
        std::slice::from_raw_parts(held.pinned.cast::<u8>().add(bytes), held.bytes - bytes)
    };
    assert!(tail.iter().all(|value| *value == 93));
    drop(held);
    let encoded = execution.packed_download_facts();
    let resource_waits = execution.packed_resource_host_waits().unwrap().unwrap();
    assert_eq!(encoded.0, 8192);
    assert_eq!(encoded.1, bytes);
    assert_eq!(encoded.2, bytes);
    assert_eq!(observed(c"cugeo_test_mask_copy_bytes"), bytes as u64);
    assert!(bytes < values.len() || width == 1);
    eprintln!("private writer PACK window={:?} source_backing={} packed_backing={} pinned_backing={} encoded_D2H={} primitive_waits={} resource_waits_total={} observed_wait_calls={}",
        window.as_array(), source.bytes, output.bytes, encoded.0, encoded.2,
        execution.host_waits(), resource_waits, observed(c"cugeo_test_mask_all_wait_count"));
    execution.close().unwrap();
    assert!(weak.upgrade().is_none());
    drop(execution);
    source.zero();
    drop(source);
    drop(output);
    stored
}

fn emit_encoded_fixture(
    path: &Path,
    tiled: bool,
    variant: TiffWriteVariant,
    mask: Option<&mut MaskStaging>,
) {
    let (width, height) = (37, 19);
    let profile = RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        width,
        height,
        NativeSampleType::U8,
        vec![
            WriteBandMetadata::new(ColorInterpretation::Gray)
                .with_scale(0.25)
                .unwrap()
                .with_offset(-3.)
                .unwrap(),
            WriteBandMetadata::new(ColorInterpretation::Alpha).with_extra_sample(2),
        ],
    )
    .unwrap()
    .with_georeference(
        [100., 2., 0., 200., 0., -2.],
        Crs::from_epsg(4326).unwrap(),
        PixelInterpretation::Area,
    )
    .unwrap()
    .with_nodata(0.)
    .unwrap()
    .with_block_layout(if tiled {
        TiffWriteBlockLayout::Tiles {
            width: 16,
            height: 16,
        }
    } else {
        TiffWriteBlockLayout::Strips { rows_per_strip: 4 }
    })
    .with_tiff_variant(variant);
    let pixels: Vec<u8> = (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| [(x * 3 + y * 7) as u8, [0, 1, 128, 255][(x + y) % 4]])
        })
        .collect();
    let source = unsafe {
        NativeRaster::from_raw(
            pixels.as_ptr(),
            pixels.len(),
            width,
            height,
            2,
            width * 2,
            2,
            1,
            NativeSampleType::U8,
        )
    }
    .unwrap();
    let plan = RasterWritePlan::new(profile.clone(), &source).unwrap();
    plan.write(path, &source, pixels.capacity()).unwrap();
    let explicit = mask.is_some();
    if let Some(mask) = mask {
        let original = RasterSource::open(path).unwrap();
        let pixel_offsets = original.info.images[0].chunk_offsets.clone();
        let pixel_counts = original.info.images[0].chunk_byte_counts.clone();
        drop(original);
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        file.seek(std::io::SeekFrom::End(0)).unwrap();
        let blocks = block_grid(&profile).unwrap();
        let (mut offsets, mut counts) = (Vec::new(), Vec::new());
        for by in 0..blocks.down {
            for bx in 0..blocks.across {
                let x = bx * blocks.width;
                let y = by * blocks.height;
                let w = blocks.width.min(width - x);
                let h = blocks.height.min(height - y);
                let stored_height = if tiled { blocks.height } else { h };
                let mut packed = vec![93; blocks.width.div_ceil(8) * stored_height];
                mask.copy_block(
                    Window::new(x, y, w, h).unwrap(),
                    [stored_height, blocks.width],
                    &mut [0; 3],
                    &mut packed,
                )
                .unwrap();
                offsets.push(file.stream_position().unwrap());
                counts.push(packed.len() as u64);
                file.write_all(&packed).unwrap();
            }
        }
        align_file(&mut file, 8).unwrap();
        let base_offset = file.stream_position().unwrap();
        let base = serialize_ifd(
            variant,
            base_offset,
            plan.tags(variant, &pixel_offsets, &pixel_counts).unwrap(),
            0,
        )
        .unwrap();
        let mask_offset =
            align_up(base_offset as usize + base.len(), 8, "test IFD extent").unwrap() as u64;
        let base = serialize_ifd(
            variant,
            base_offset,
            plan.tags(variant, &pixel_offsets, &pixel_counts).unwrap(),
            mask_offset,
        )
        .unwrap();
        file.write_all(&base).unwrap();
        align_file(&mut file, 8).unwrap();
        file.write_all(&mask_ifd(&profile, variant, mask_offset, &offsets, &counts).unwrap())
            .unwrap();
        patch_first_ifd(&mut file, variant, base_offset).unwrap();
    }
    check_native_association(path, explicit, &profile);
}

#[test]
#[ignore = "requires real CUDA PACK, borrowed pinned resources and wait/copy observer"]
fn encoded_cuda_mixed_masks_reopen_independently_through_native_storage() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let dir = Directory::new();
    let (width, height) = (37, 19);
    for tiled in [false, true] {
        for variant in [TiffWriteVariant::Classic, TiffWriteVariant::Big] {
            for case in 0..=3 {
                let admission = MemoryAdmission::try_new(1 << 20, 32).unwrap();
                let mut state = None;
                let mut model = vec![0; width * height];
                if case != 0 {
                    let mut mask = MaskStaging::new(
                        dir.private_file(),
                        width,
                        &profile(width.div_ceil(8), height),
                        8,
                        &admission,
                    )
                    .unwrap();
                    for (index, [x, y, w, h]) in
                        [[3, 2, 31, 13], [8, 7, 15, 12]].into_iter().enumerate()
                    {
                        let window = Window::new(x, y, w, h).unwrap();
                        let values: Vec<_> = (0..w * h).map(|i| [0, 1, 128, 255][i % 4]).collect();
                        if index == 0 {
                            apply_gpu_mask(
                                &mut mask,
                                window,
                                &values,
                                context.raw(),
                                &stream,
                                false,
                            )
                            .unwrap();
                        } else {
                            mask.write_host(window, &view(&values, w, h, w, 1), &mut [0; 31])
                                .unwrap();
                        }
                        model_replace(&mut model, width, window, &values);
                        assert_eq!(
                            encoded_snapshot(&mut mask, width, height),
                            model_pack(&model, width)
                        );
                    }
                    if case >= 2 {
                        let values: Vec<_> = (0..width * height)
                            .map(|i| {
                                let valid = (i * 3 + i / width) % 4;
                                if case == 3 {
                                    u8::from(valid != 0)
                                } else {
                                    [0, 1, 128, 255][valid]
                                }
                            })
                            .collect();
                        apply_gpu_mask(
                            &mut mask,
                            Window::new(0, 0, width, height).unwrap(),
                            &values,
                            context.raw(),
                            &stream,
                            false,
                        )
                        .unwrap();
                        if case == 3 {
                            mask.write_host(
                                Window::new(0, 0, width, height).unwrap(),
                                &view(&values, width, height, width, 1),
                                &mut [0; 31],
                            )
                            .unwrap();
                        }
                        model_replace(
                            &mut model,
                            width,
                            Window::new(0, 0, width, height).unwrap(),
                            &values,
                        );
                    }
                    assert_eq!(
                        encoded_snapshot(&mut mask, width, height),
                        model_pack(&model, width)
                    );
                    state = Some(mask);
                }
                let name = format!(
                    "{}-{}-{}.tif",
                    u8::from(tiled),
                    if variant == TiffWriteVariant::Big {
                        "big"
                    } else {
                        "classic"
                    },
                    case
                );
                emit_encoded_fixture(&dir.0.join(name), tiled, variant, state.as_mut());
                drop(state);
                assert_eq!(admission.info().unwrap().current_bytes, 0);
            }
        }
    }
    for (engine, variable) in [
        ("gdal", "PYTHON"),
        ("rasterio", "CUGEO_RASTER_RASTERIO_PYTHON"),
        ("native", "CUGEO_RASTER_NATIVE_PYTHON"),
    ] {
        let python = std::env::var_os(variable).unwrap_or_else(|| "python3".into());
        let run = std::process::Command::new("uv")
            .args(["run", "--no-project", "--python"])
            .arg(python)
            .arg("python")
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/writer_masks/reopen.py"))
            .arg(engine)
            .arg(&dir.0)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{engine}: {} {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        eprint!("{}", String::from_utf8_lossy(&run.stdout));
    }
}

#[test]
#[ignore = "requires CUDA PACK and real encoded-copy failure observer"]
fn encoded_cuda_copy_failure_drains_before_input_release_and_does_not_write_storage() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let dir = Directory::new();
    let admission = MemoryAdmission::try_new(1 << 20, 32).unwrap();
    let file = dir.private_file();
    let fault = file.try_clone().unwrap();
    let mut state = MaskStaging::new(file, 37, &profile(5, 19), 8, &admission).unwrap();
    let before = encoded_snapshot(&mut state, 37, 19);
    apply_gpu_mask(
        &mut state,
        Window::new(3, 2, 31, 13).unwrap(),
        &[128; 31 * 13],
        context.raw(),
        &stream,
        true,
    )
    .unwrap();
    assert_eq!(encoded_snapshot(&mut state, 37, 19), before);
    fault.set_len(0).unwrap();
    assert!(matches!(
        apply_gpu_mask(
            &mut state,
            Window::new(3, 2, 31, 13).unwrap(),
            &[255; 31 * 13],
            context.raw(),
            &stream,
            false
        ),
        Err(Error::Io(_))
    ));
    assert!(matches!(
        state.write_packed(Window::new(0, 0, 37, 19).unwrap(), &before, &mut [0; 3]),
        Err(Error::Io(_))
    ));
    drop(state);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

fn public_device(values: &[u8], stream: &Stream) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(values.len() + 64);
    gpu_runtime::check_runtime(
        unsafe {
            gpu_runtime::cudaMemcpyAsync(
                buffer.pointer,
                values.as_ptr().cast(),
                values.len(),
                1,
                stream.as_ptr(),
            )
        },
        "produce public writer input",
    );
    buffer
}

fn public_device_view(
    buffer: &DeviceBuffer,
    width: usize,
    height: usize,
) -> NativeDeviceRaster<'_> {
    unsafe {
        NativeDeviceRaster::from_raw(
            buffer.pointer.cast(),
            width * height,
            width,
            height,
            1,
            width,
            1,
            1,
            NativeSampleType::U8,
        )
        .unwrap()
    }
}

#[test]
#[ignore = "requires real public Session CUDA masks and independent reopen"]
fn encoded_cuda_public_session_host_and_prepared_device_pixels_keep_late_masks() {
    let _context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let dir = Directory::new();
    let pixels: Vec<u8> = (0..19)
        .flat_map(|y| (0..37).map(move |x| (x * 3 + y * 7) as u8))
        .collect();
    for device_pixels in [false, true] {
        for before_pixels in [false, true] {
            for first_gpu in [false, true] {
                let path = dir.0.join(format!(
                    "public-{}-{}-{}.tif",
                    u8::from(device_pixels),
                    u8::from(before_pixels),
                    u8::from(first_gpu)
                ));
                let admission = MemoryAdmission::try_new(1 << 24, 512).unwrap();
                let profile = profile(37, 19)
                    .with_nodata(0.)
                    .unwrap()
                    .with_tiff_variant(if first_gpu {
                        TiffWriteVariant::Big
                    } else {
                        TiffWriteVariant::Classic
                    })
                    .with_block_layout(if before_pixels {
                        TiffWriteBlockLayout::Tiles {
                            width: 16,
                            height: 16,
                        }
                    } else {
                        TiffWriteBlockLayout::Strips { rows_per_strip: 4 }
                    });
                let mut session =
                    crate::RasterWriteSession::create(profile, path.clone(), admission.clone(), 32)
                        .unwrap();
                let mut expected = vec![0; 37 * 19];
                let mut mask_transferred = 0;
                for stage in 0..2 {
                    if (stage == 0) == before_pixels {
                        for (step, window) in [
                            Window::new(0, 0, 37, 19).unwrap(),
                            Window::new(3, 2, 31, 13).unwrap(),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let values: Vec<u8> = (0..window.width() * window.height())
                                .map(|i| {
                                    if step == 0 {
                                        [0, 1, 128, 255][i % 4]
                                    } else {
                                        u8::from(i % 3 != 0)
                                    }
                                })
                                .collect();
                            if (step == 0) == first_gpu {
                                let input = public_device(&values, &stream);
                                let source =
                                    public_device_view(&input, window.width(), window.height());
                                let backing = crate::RasterWriteSession::device_backing_bytes(
                                    input.pointer as usize,
                                )
                                .unwrap();
                                observe_begin(0);
                                session
                                    .write_device_mask(
                                        &source,
                                        backing,
                                        Some(window.as_array().map(|v| v as f64)),
                                        stream.raw(),
                                    )
                                    .unwrap();
                                let encoded = model_pack(&values, window.width()).len() as u64;
                                assert_eq!(observed(c"cugeo_test_mask_copy_bytes"), encoded);
                                mask_transferred += encoded;
                                input.zero();
                            } else {
                                session
                                    .write_mask(
                                        &view(
                                            &values,
                                            window.width(),
                                            window.height(),
                                            window.width(),
                                            1,
                                        ),
                                        values.capacity(),
                                        Some(window.as_array().map(|v| v as f64)),
                                    )
                                    .unwrap();
                            }
                            model_replace(&mut expected, 37, window, &values);
                        }
                    } else if device_pixels {
                        let input = public_device(&pixels, &stream);
                        let source = public_device_view(&input, 37, 19);
                        let backing =
                            crate::RasterWriteSession::device_backing_bytes(input.pointer as usize)
                                .unwrap();
                        session
                            .write_device_full(&source, backing, stream.raw())
                            .unwrap();
                        input.zero();
                    } else {
                        session
                            .write_full(&view(&pixels, 37, 19, 37, 1), pixels.capacity())
                            .unwrap();
                    }
                }
                let receipt = session.close().unwrap();
                assert_eq!(receipt.mask_device_to_host_bytes(), mask_transferred);
                assert!(receipt.mask_completion_host_waits() > 0);
                assert!(receipt.mask_payload_bytes() > 0);
                session.close().unwrap();
                drop(session);
                assert_eq!(admission.info().unwrap().current_bytes, 0);
                let expected: Vec<u8> = expected.into_iter().map(|v| v * 255).collect();
                let model = path.with_extension("expected-mask");
                std::fs::write(&model, expected).unwrap();
                let program = "import sys,numpy as np,unittest; from pathlib import Path; from python_tests.test_writer_masks import reopen; reopen(unittest.TestCase(),Path(sys.argv[1]),np.fromfile(sys.argv[2],dtype=np.uint8).reshape(19,37))";
                let run = std::process::Command::new("uv")
                    .args(["run", "--no-project", "--python"])
                    .arg(
                        std::env::var_os("CUGEO_RASTER_NATIVE_PYTHON")
                            .expect("native NumPy interpreter"),
                    )
                    .args(["python", "-c", program])
                    .arg(&path)
                    .arg(&model)
                    .output()
                    .unwrap();
                assert!(
                    run.status.success(),
                    "public reopen: {} {}",
                    String::from_utf8_lossy(&run.stdout),
                    String::from_utf8_lossy(&run.stderr)
                );
            }
        }
    }
}

#[test]
#[ignore = "requires real public Session PACK transfer failure and resource budget"]
fn encoded_cuda_public_session_refusal_recovery_and_failed_transfer_never_publish() {
    let _context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let dir = Directory::new();
    let path = dir.0.join("old.tif");
    std::fs::write(&path, b"old destination").unwrap();
    let admission = MemoryAdmission::try_new(1 << 20, 128).unwrap();
    let mut session =
        crate::RasterWriteSession::create(profile(37, 19), path.clone(), admission.clone(), 8)
            .unwrap();
    let input = public_device(&[128; 37 * 19], &stream);
    let source = public_device_view(&input, 37, 19);
    let backing = crate::RasterWriteSession::device_backing_bytes(input.pointer as usize).unwrap();
    assert!(matches!(
        session.write_device_mask(&source, backing, None, 0),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(session.budget().unwrap().mask_disk_bytes, 0);
    let original_context = gpu_runtime::current_context();
    {
        let foreign = ForeignContext::new();
        let foreign_stream = Stream::non_blocking();
        observe_begin(0);
        observe_workspace_begin();
        assert!(matches!(
            session.write_device_mask(&source, backing, None, stream.raw()),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            session.write_device_mask(&source, backing, None, foreign_stream.raw()),
            Err(Error::InvalidArgument(_))
        ));
        assert_eq!(gpu_runtime::current_context(), foreign.pointer as usize);
        assert_eq!(observed(c"cugeo_test_writer_mask_workspace_allocations"), 0);
        assert_eq!(observed(c"cugeo_test_mask_copy_bytes"), 0);
        assert_eq!(session.budget().unwrap().mask_disk_bytes, 0);
        assert!(session.is_open());
    }
    assert_eq!(gpu_runtime::current_context(), original_context);
    let baseline = admission.info().unwrap().current_bytes;
    let held = match admission.try_admit((1 << 20) - baseline - 1, 1).unwrap() {
        crate::MemoryAdmissionResult::Acquired(lease) => lease,
        crate::MemoryAdmissionResult::WouldBlock => panic!("baseline reservation must fit"),
    };
    observe_begin(0);
    observe_workspace_begin();
    assert!(matches!(
        session.write_device_mask(&source, backing, None, stream.raw()),
        Err(Error::ResourceLimit(_))
    ));
    // dataset-writer-contract.md: known owned backing is admitted before creation.
    assert_eq!(observed(c"cugeo_test_writer_mask_workspace_allocations"), 0);
    assert_eq!(observed(c"cugeo_test_mask_copy_bytes"), 0);
    assert_eq!(session.budget().unwrap().mask_disk_bytes, 0);
    assert!(session.is_open());
    drop(held);
    observe_begin(1);
    assert!(matches!(
        session.write_device_mask(&source, backing, None, stream.raw()),
        Err(Error::Cuda(_))
    ));
    assert!(observed(c"cugeo_test_writer_mask_workspace_allocations") > 0);
    assert_eq!(
        session.budget().unwrap().borrowed_device_backing_peak_bytes,
        backing
    );
    assert!(!session.is_open());
    assert!(matches!(session.close(), Err(Error::Cuda(_))));
    assert!(matches!(session.close(), Err(Error::Cuda(_))));
    input.zero();
    assert_eq!(std::fs::read(&path).unwrap(), b"old destination");
    drop(session);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}
