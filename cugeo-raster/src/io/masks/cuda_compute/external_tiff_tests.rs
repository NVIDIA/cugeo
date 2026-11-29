// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

extern "C" {
    fn dlsym(handle: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
}

fn storage_observer_symbol(name: &std::ffi::CStr) -> *mut c_void {
    let pointer = unsafe { dlsym(std::ptr::null_mut(), name.as_ptr()) };
    assert!(!pointer.is_null(), "qualification requires {name:?}");
    pointer
}

fn storage_observer_begin(failure: u32) {
    unsafe {
        std::mem::transmute::<*mut c_void, extern "C" fn(u32)>(storage_observer_symbol(
            c"cugeo_test_mask_storage_begin",
        ))(failure);
        std::mem::transmute::<*mut c_void, extern "C" fn()>(storage_observer_symbol(
            c"cugeo_test_mask_wait_begin",
        ))();
        std::mem::transmute::<*mut c_void, extern "C" fn(u32)>(storage_observer_symbol(
            c"cugeo_test_mask_copy_begin",
        ))(0);
    }
}

fn storage_observed(name: &std::ffi::CStr) -> u64 {
    unsafe {
        std::mem::transmute::<*mut c_void, extern "C" fn() -> u64>(storage_observer_symbol(name))()
    }
}

fn external_corpus() -> (std::path::PathBuf, serde_json::Value) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiff_cuda_masks");
    let oracle =
        serde_json::from_slice(&std::fs::read(root.join("oracles.json")).unwrap()).unwrap();
    (root, oracle)
}

#[test]
#[ignore = "requires CUDA and mask storage observer; independent external NONE storage/sampling"]
fn cuda_masks_external_none_values_strides_selection_and_sampling() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let (root, oracle) = external_corpus();
    assert_eq!(oracle["producer"], "GDAL 3.8.4");
    let mut cases = 0;
    for (name, record) in oracle["cases"].as_object().unwrap() {
        if record["source_family"] != "external" || record["storage_codec"] != "NONE" {
            continue;
        }
        cases += 1;
        let dataset = crate::io::Dataset::open(root.join(format!("{name}.tif"))).unwrap();
        let width = record["shape"][2].as_u64().unwrap() as usize;
        let height = record["shape"][1].as_u64().unwrap() as usize;
        let mut probes = vec![(
            [0.0, 0.0, width as f64, height as f64],
            [height, width],
            &record["band_masks_hex"],
        )];
        for probe in record["nearest_probes"].as_array().unwrap() {
            probes.push((
                std::array::from_fn(|i| probe["window"][i].as_f64().unwrap()),
                std::array::from_fn(|i| probe["shape"][i].as_u64().unwrap() as usize),
                &probe["band_masks_hex"],
            ));
        }
        for stream_value in [0, 1, 2, stream.raw()] {
            for &(window, [h, w], masks) in &probes {
                for indexes in [&[3, 1, 3][..], &[3][..]] {
                    let plan = dataset
                        .plan_masks(
                            0,
                            ReadGeometryRequest {
                                window,
                                image: RasterExtent::new(width, height).unwrap(),
                                output_shape: Some([h, w]),
                                boundless: false,
                                fill_value: None,
                            },
                            Interpolation::Nearest,
                            Some(indexes),
                            false,
                            1 << 24,
                        )
                        .unwrap();
                    let pitch = w * 2 + 3;
                    let plane = pitch * h + 7;
                    let result = DeviceBuffer::new(plane * indexes.len());
                    runtime::check_runtime(
                        unsafe {
                            runtime::cudaMemsetAsync(
                                result.pointer,
                                93,
                                result.bytes,
                                stream_value as *mut c_void,
                            )
                        },
                        "initialize external mask output",
                    );
                    let mut expected = vec![93u8; result.bytes];
                    for (output_band, source_band) in indexes.iter().enumerate() {
                        let band = *source_band as usize - 1;
                        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                        let (device, device_backing) =
                            packed_resource(context.raw(), true, &drops, 16384, 8192);
                        let (pinned, pinned_backing) =
                            packed_resource(context.raw(), false, &drops, 16384, 8192);
                        let offset = output_band * plane;
                        let view = unsafe {
                            NativeDeviceRasterMut::from_raw(
                                result.pointer.cast::<u8>().add(offset),
                                result.bytes - offset,
                                w,
                                h,
                                1,
                                pitch,
                                2,
                                1,
                                NativeSampleType::U8,
                            )
                            .unwrap()
                        };
                        storage_observer_begin(0);
                        let mut execution = unsafe {
                            plan.enqueue_external_cuda(
                                band,
                                view,
                                context.raw(),
                                stream_value,
                                result.bytes,
                                device.clone(),
                                pinned.clone(),
                                1 << 24,
                            )
                        }
                        .unwrap();
                        let facts = execution.receipt();
                        assert_eq!(facts.device_to_host_bytes, 0);
                        assert_eq!(storage_observed(c"cugeo_test_mask_copy_bytes"), 0);
                        assert_eq!(facts.host_waits, 0);
                        assert_eq!(storage_observed(c"cugeo_test_mask_all_wait_count"), 0);
                        assert_eq!(facts.retained_device_bytes, result.bytes + 16384);
                        assert_eq!(facts.retained_pinned_host_bytes, 16384);
                        assert_eq!(
                            facts.host_to_device_bytes as u64,
                            storage_observed(c"cugeo_test_mask_storage_uploaded")
                        );
                        assert_eq!(
                            facts.device_to_device_bytes as u64,
                            storage_observed(c"cugeo_test_mask_storage_assembled")
                        );
                        assert!(facts.storage_read_calls > 0 && facts.storage_read_bytes > 0);
                        assert_eq!(facts.device_to_device_bytes, facts.decoded_bytes);
                        assert_eq!(facts.allocation_count, 2);
                        drop((device_backing, pinned_backing));
                        execution.close().unwrap();
                        assert_eq!(storage_observed(c"cugeo_test_mask_copy_bytes"), 0);
                        assert_eq!(
                            storage_observed(c"cugeo_test_mask_all_wait_count"),
                            execution.receipt().host_waits as u64
                                + device.host_waits().unwrap()
                                + pinned.host_waits().unwrap(),
                        );
                        drop(execution);
                        drop((device, pinned));
                        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 2);
                        let mask = tiff_mask_oracle_bytes(&masks[band]);
                        assert_eq!(mask.len(), w * h);
                        for row in 0..h {
                            for col in 0..w {
                                expected[offset + row * pitch + col * 2] = mask[row * w + col];
                            }
                        }
                    }
                    let mut observed = vec![0u8; result.bytes];
                    result.copy_to(&mut observed);
                    assert_eq!(
                        observed, expected,
                        "{name} {window:?} {indexes:?} stream {stream_value}"
                    );
                }
            }
        }
    }
    assert!(cases > 0);
    eprintln!("independent external NONE storage families: {cases}");
}

#[test]
#[ignore = "requires CUDA; compressed external source capability refusals precede submission"]
fn cuda_masks_external_compressed_refuses_without_output_mutation() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let (root, oracle) = external_corpus();
    let mut cases = 0;
    for (name, record) in oracle["cases"].as_object().unwrap() {
        if record["source_family"] != "external" || record["storage_codec"] == "NONE" {
            continue;
        }
        cases += 1;
        let width = record["shape"][2].as_u64().unwrap() as usize;
        let height = record["shape"][1].as_u64().unwrap() as usize;
        let dataset = crate::io::Dataset::open(root.join(format!("{name}.tif"))).unwrap();
        let plan = dataset
            .plan_masks(
                0,
                ReadGeometryRequest {
                    window: [0.0, 0.0, width as f64, height as f64],
                    image: RasterExtent::new(width, height).unwrap(),
                    output_shape: None,
                    boundless: false,
                    fill_value: None,
                },
                Interpolation::Nearest,
                Some(&[1]),
                false,
                1 << 24,
            )
            .unwrap();
        let result = DeviceBuffer::new(height * (width * 2 + 3));
        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (device, _) = packed_resource(context.raw(), true, &drops, 16384, 8192);
        let (pinned, _) = packed_resource(context.raw(), false, &drops, 16384, 8192);
        let refused = unsafe {
            plan.enqueue_external_cuda(
                0,
                output(&result, width, height, stream.raw()),
                context.raw(),
                stream.raw(),
                result.bytes,
                device.clone(),
                pinned.clone(),
                1 << 24,
            )
        };
        assert!(matches!(refused, Err(Error::Unsupported(_))));
        assert_eq!(device.info().unwrap().allocation_requests, 0);
        assert_eq!(pinned.info().unwrap().allocation_requests, 0);
        stream.synchronize();
        let mut untouched = vec![0u8; result.bytes];
        result.copy_to(&mut untouched);
        assert!(untouched.iter().all(|byte| *byte == 93));
    }
    assert!(cases > 0);
    eprintln!("external compressed source refusals: {cases}");
}

#[test]
#[ignore = "requires CUDA and storage observer; exact budgets, semantic preflight and partial-copy failure"]
fn cuda_masks_external_budget_invalid_io_and_partial_submission() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let (root, oracle) = external_corpus();
    let record = &oracle["cases"]["external_per_band_tile_none"];
    let width = record["shape"][2].as_u64().unwrap() as usize;
    let height = record["shape"][1].as_u64().unwrap() as usize;
    let path = std::env::temp_dir().join(format!(
        "cugeo-mask-budget-{}-{}.tif",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let sidecar = path.with_extension("tif.msk");
    std::fs::copy(root.join("external_per_band_tile_none.tif"), &path).unwrap();
    std::fs::copy(root.join("external_per_band_tile_none.tif.msk"), &sidecar).unwrap();
    let dataset = crate::io::Dataset::open(&path).unwrap();
    let plan = dataset
        .plan_masks(
            0,
            ReadGeometryRequest {
                window: [0.0, 0.0, width as f64, height as f64],
                image: RasterExtent::new(width, height).unwrap(),
                output_shape: None,
                boundless: false,
                fill_value: None,
            },
            Interpolation::Nearest,
            Some(&[3]),
            false,
            1 << 24,
        )
        .unwrap();
    let result = DeviceBuffer::new(height * (width * 2 + 3));
    let resources = || {
        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (device, _) = packed_resource(context.raw(), true, &drops, 16384, 8192);
        let (pinned, _) = packed_resource(context.raw(), false, &drops, 16384, 8192);
        (device, pinned, drops)
    };
    let (device, pinned, _) = resources();
    let mut baseline = unsafe {
        plan.enqueue_external_cuda(
            2,
            output(&result, width, height, stream.raw()),
            context.raw(),
            stream.raw(),
            result.bytes,
            device,
            pinned,
            1 << 24,
        )
    }
    .unwrap();
    let facts = baseline.receipt();
    // cuda-masks.md charges complete registered backings and native records.
    let exact =
        facts.retained_device_bytes + facts.retained_pinned_host_bytes + facts.retained_host_bytes;
    baseline.close().unwrap();
    drop(baseline);
    for budget in [exact, exact - 1] {
        let (device, pinned, drops) = resources();
        let execution = unsafe {
            plan.enqueue_external_cuda(
                2,
                output(&result, width, height, stream.raw()),
                context.raw(),
                stream.raw(),
                result.bytes,
                device.clone(),
                pinned.clone(),
                budget,
            )
        };
        if budget == exact {
            let mut execution = execution.unwrap();
            execution.close().unwrap();
        } else {
            assert!(matches!(execution, Err(Error::ResourceLimit(_))));
            assert_eq!(device.info().unwrap().allocation_requests, 0);
            assert_eq!(pinned.info().unwrap().allocation_requests, 0);
            stream.synchronize();
            let mut bytes = vec![0u8; result.bytes];
            result.copy_to(&mut bytes);
            assert!(bytes.iter().all(|value| *value == 93));
        }
        drop((device, pinned));
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 2);
    }
    let (device, pinned, _) = resources();
    let quota_budget = result.bytes + 2 * 8192 + facts.retained_host_bytes;
    let refused = unsafe {
        plan.enqueue_external_cuda(
            2,
            output(&result, width, height, stream.raw()),
            context.raw(),
            stream.raw(),
            result.bytes,
            device.clone(),
            pinned.clone(),
            quota_budget,
        )
    };
    assert!(matches!(refused, Err(Error::ResourceLimit(_))));
    assert_eq!(device.info().unwrap().allocation_requests, 0);
    assert_eq!(pinned.info().unwrap().allocation_requests, 0);
    drop((device, pinned));
    for invalid_band in [false, true] {
        let (device, pinned, _) = resources();
        let wrong_width = if invalid_band { width } else { width - 1 };
        let refused = unsafe {
            plan.enqueue_external_cuda(
                if invalid_band { 3 } else { 2 },
                output(&result, wrong_width, height, stream.raw()),
                context.raw(),
                stream.raw(),
                result.bytes,
                device.clone(),
                pinned.clone(),
                1 << 24,
            )
        };
        assert!(matches!(refused, Err(Error::InvalidArgument(_))));
        assert_eq!(device.info().unwrap().allocation_requests, 0);
        assert_eq!(pinned.info().unwrap().allocation_requests, 0);
        stream.synchronize();
        let mut bytes = vec![0u8; result.bytes];
        result.copy_to(&mut bytes);
        assert!(bytes.iter().all(|value| *value == 93));
    }
    let (device, pinned, drops) = resources();
    storage_observer_begin(2);
    let failed = unsafe {
        plan.enqueue_external_cuda(
            2,
            output(&result, width, height, stream.raw()),
            context.raw(),
            stream.raw(),
            result.bytes,
            device.clone(),
            pinned.clone(),
            1 << 24,
        )
    };
    assert!(matches!(failed, Err(Error::Cuda(_))));
    assert!(storage_observed(c"cugeo_test_mask_storage_uploaded") > 0);
    assert!(storage_observed(c"cugeo_test_mask_storage_assembled") > 0);
    stream.synchronize();
    let mut untouched = vec![0u8; result.bytes];
    result.copy_to(&mut untouched);
    assert!(untouched.iter().all(|value| *value == 93));
    assert_eq!(device.info().unwrap().current_bytes, 0);
    assert_eq!(pinned.info().unwrap().current_bytes, 0);
    drop((device, pinned));
    assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 2);
    storage_observer_begin(0);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&sidecar)
        .unwrap()
        .set_len(0)
        .unwrap();
    for budget in [exact - 1, 1 << 24] {
        let (device, pinned, _) = resources();
        let failed = unsafe {
            plan.enqueue_external_cuda(
                2,
                output(&result, width, height, stream.raw()),
                context.raw(),
                stream.raw(),
                result.bytes,
                device,
                pinned,
                budget,
            )
        };
        if budget == exact - 1 {
            assert!(matches!(failed, Err(Error::ResourceLimit(_))));
        } else {
            assert!(matches!(failed, Err(Error::Io(_))));
        }
        assert_eq!(storage_observed(c"cugeo_test_mask_storage_uploaded"), 0);
        stream.synchronize();
        result.copy_to(&mut untouched);
        assert!(untouched.iter().all(|value| *value == 93));
    }
    std::fs::remove_file(sidecar).unwrap();
    std::fs::remove_file(path).unwrap();
}

#[cfg(feature = "nvtiff")]
#[test]
#[ignore = "requires CUDA/nvTIFF; paired original pixels and external masks after source replacement"]
fn retained_nvtiff_external_none_pixels_masks_and_early_close() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let (root, oracle) = external_corpus();
    let record = &oracle["cases"]["external_shared_strip_none"];
    let replacement = &oracle["cases"]["external_replacement_shared_strip_none"];
    for field in [
        "shape",
        "dtype",
        "block",
        "compression",
        "color_interpretations",
        "storage",
    ] {
        assert_eq!(record[field], replacement[field], "{field}");
    }
    assert_ne!(record["pixels_hex"], replacement["pixels_hex"]);
    assert_ne!(record["band_masks_hex"], replacement["band_masks_hex"]);
    let width = record["shape"][2].as_u64().unwrap() as usize;
    let height = record["shape"][1].as_u64().unwrap() as usize;
    let path = std::env::temp_dir().join(format!(
        "cugeo-mask-retained-pair-{}-{}.tif",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let sidecar = path.with_extension("tif.msk");
    std::fs::copy(root.join("external_shared_strip_none.tif"), &path).unwrap();
    std::fs::copy(root.join("external_shared_strip_none.tif.msk"), &sidecar).unwrap();
    let mut prepared = unsafe {
        crate::NvTiffPrepared::new_bounded(
            path.to_str().unwrap(),
            stream.raw(),
            64 << 20,
            64 << 20,
            128,
        )
    }
    .unwrap();
    let plan = prepared
        .plan_masks(
            ReadGeometryRequest {
                window: [0.0, 0.0, width as f64, height as f64],
                image: RasterExtent::new(width, height).unwrap(),
                output_shape: None,
                boundless: false,
                fill_value: None,
            },
            Interpolation::Nearest,
            Some(&[3]),
            false,
            1 << 24,
        )
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_file(&sidecar).unwrap();
    std::fs::copy(
        root.join("external_replacement_shared_strip_none.tif"),
        &path,
    )
    .unwrap();
    std::fs::copy(
        root.join("external_replacement_shared_strip_none.tif.msk"),
        &sidecar,
    )
    .unwrap();
    let result = DeviceBuffer::new(height * (width * 2 + 3));
    let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut validity = unsafe {
        plan.enqueue_external_cuda(
            2,
            output(&result, width, height, stream.raw()),
            context.raw(),
            stream.raw(),
            result.bytes,
            packed_resource(context.raw(), true, &drops, 16384, 8192).0,
            packed_resource(context.raw(), false, &drops, 16384, 8192).0,
            1 << 24,
        )
    }
    .unwrap();
    drop(plan);
    let pitch = width * 6 + 8;
    let pixels = DeviceBuffer::new(pitch * height);
    runtime::check_runtime(
        unsafe {
            runtime::cudaMemsetAsync(
                pixels.pointer,
                93,
                pixels.bytes,
                stream.raw() as *mut c_void,
            )
        },
        "initialize paired source pixels",
    );
    let mut decoded = unsafe {
        prepared.enqueue(
            None,
            pixels.pointer,
            pixels.bytes,
            width,
            height,
            3,
            pitch,
            6,
            2,
            crate::DataType::U16 as u32,
            stream.raw(),
        )
    }
    .unwrap();
    prepared.close().unwrap();
    drop(prepared);
    validity.close().unwrap();
    decoded.close().unwrap();
    drop((validity, decoded));
    assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 2);
    let mut mask_bytes = vec![0u8; result.bytes];
    result.copy_to(&mut mask_bytes);
    check_padding(&mask_bytes, width, height);
    let expected = tiff_mask_oracle_bytes(&record["band_masks_hex"][2]);
    for row in 0..height {
        for col in 0..width {
            assert_eq!(
                mask_bytes[row * (width * 2 + 3) + col * 2],
                expected[row * width + col]
            );
        }
    }
    let mut pixel_bytes = vec![0u8; pixels.bytes];
    pixels.copy_to(&mut pixel_bytes);
    for band in 0..3 {
        let expected = tiff_mask_oracle_bytes(&record["pixels_hex"][band]);
        for row in 0..height {
            for col in 0..width {
                let source = (row * width + col) * 2;
                let destination = row * pitch + col * 6 + band * 2;
                assert_eq!(
                    pixel_bytes[destination..destination + 2],
                    expected[source..source + 2]
                );
            }
            assert!(pixel_bytes[row * pitch + width * 6..(row + 1) * pitch]
                .iter()
                .all(|v| *v == 93));
        }
    }
    std::fs::remove_file(sidecar).unwrap();
    std::fs::remove_file(path).unwrap();
}

#[test]
#[ignore = "requires CUDA; integer boundless mask coverage and empty source I/O"]
fn cuda_masks_external_boundless_padding_and_uncovered_io() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let (root, oracle) = external_corpus();
    let record = &oracle["cases"]["external_per_band_planar_tile_none"];
    let width = record["shape"][2].as_u64().unwrap() as usize;
    let height = record["shape"][1].as_u64().unwrap() as usize;
    let expected = tiff_mask_oracle_bytes(&record["band_masks_hex"][2]);
    for [left, top, w, h] in [[-2, -1, 8, 6], [50, 50, 5, 3]] {
        let w = w as usize;
        let h = h as usize;
        let dataset =
            crate::io::Dataset::open(root.join("external_per_band_planar_tile_none.tif")).unwrap();
        let plan = dataset
            .plan_masks(
                0,
                ReadGeometryRequest {
                    window: [left as f64, top as f64, w as f64, h as f64],
                    image: RasterExtent::new(width, height).unwrap(),
                    output_shape: None,
                    boundless: true,
                    fill_value: None,
                },
                Interpolation::Nearest,
                Some(&[3]),
                false,
                1 << 24,
            )
            .unwrap();
        let result = DeviceBuffer::new(h * (w * 2 + 3));
        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut execution = unsafe {
            plan.enqueue_external_cuda(
                2,
                output(&result, w, h, stream.raw()),
                context.raw(),
                stream.raw(),
                result.bytes,
                packed_resource(context.raw(), true, &drops, 16384, 8192).0,
                packed_resource(context.raw(), false, &drops, 16384, 8192).0,
                1 << 24,
            )
        }
        .unwrap();
        let facts = execution.receipt();
        if left == 50 {
            assert_eq!(facts.allocation_count, 0);
            assert_eq!(facts.storage_read_calls, 0);
            assert_eq!(facts.storage_read_bytes, 0);
            assert_eq!(facts.host_to_device_bytes, 0);
            assert_eq!(facts.device_to_device_bytes, 0);
        }
        drop(plan);
        drop(dataset);
        execution.close().unwrap();
        drop(execution);
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 2);
        let mut observed = vec![0u8; result.bytes];
        result.copy_to(&mut observed);
        check_padding(&observed, w, h);
        for row in 0..h {
            for col in 0..w {
                let x = left + col as i32;
                let y = top + row as i32;
                let value = if x >= 0 && y >= 0 && x < width as i32 && y < height as i32 {
                    expected[y as usize * width + x as usize]
                } else {
                    0
                };
                assert_eq!(observed[row * (w * 2 + 3) + col * 2], value);
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA; native dataset selection and common OR after external mask sampling"]
fn cuda_masks_external_dataset_combines_only_sampled_bands() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let (root, oracle) = external_corpus();
    for (name, record) in oracle["cases"].as_object().unwrap() {
        if record["source_family"] != "external" || record["storage_codec"] != "NONE" {
            continue;
        }
        let dataset = crate::io::Dataset::open(root.join(format!("{name}.tif"))).unwrap();
        let source_width = record["shape"][2].as_u64().unwrap() as usize;
        let source_height = record["shape"][1].as_u64().unwrap() as usize;
        for probe in record["nearest_probes"].as_array().unwrap() {
            let [h, w] = std::array::from_fn(|i| probe["shape"][i].as_u64().unwrap() as usize);
            let plan = dataset
                .plan_masks(
                    0,
                    ReadGeometryRequest {
                        window: std::array::from_fn(|i| probe["window"][i].as_f64().unwrap()),
                        image: RasterExtent::new(source_width, source_height).unwrap(),
                        output_shape: Some([h, w]),
                        boundless: false,
                        fill_value: None,
                    },
                    Interpolation::Nearest,
                    None,
                    true,
                    1 << 24,
                )
                .unwrap();
            let pitch = w * 2 + 3;
            let plane = pitch * h;
            let sampled = DeviceBuffer::new(plane * plan.selection().len());
            runtime::check_runtime(
                unsafe {
                    runtime::cudaMemsetAsync(
                        sampled.pointer,
                        93,
                        sampled.bytes,
                        stream.raw() as *mut c_void,
                    )
                },
                "initialize sampled dataset bands",
            );
            for (output_band, &band) in plan.selection().iter().enumerate() {
                let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let offset = output_band * plane;
                let mut execution = unsafe {
                    plan.enqueue_external_cuda(
                        band,
                        NativeDeviceRasterMut::from_raw(
                            sampled.pointer.cast::<u8>().add(offset),
                            sampled.bytes - offset,
                            w,
                            h,
                            1,
                            pitch,
                            2,
                            1,
                            NativeSampleType::U8,
                        )
                        .unwrap(),
                        context.raw(),
                        stream.raw(),
                        sampled.bytes,
                        packed_resource(context.raw(), true, &drops, 16384, 8192).0,
                        packed_resource(context.raw(), false, &drops, 16384, 8192).0,
                        1 << 24,
                    )
                }
                .unwrap();
                execution.close().unwrap();
            }
            let mut observed = vec![0u8; plane];
            if plan.selection().len() > 1 {
                let combined = DeviceBuffer::new(plane);
                let input = unsafe {
                    NativeDeviceRaster::from_raw(
                        sampled.pointer.cast(),
                        sampled.bytes,
                        w,
                        h,
                        plan.selection().len(),
                        pitch,
                        2,
                        plane,
                        NativeSampleType::U8,
                    )
                }
                .unwrap();
                let mut execution = unsafe {
                    enqueue_any_valid(
                        input,
                        output(&combined, w, h, stream.raw()),
                        context.raw(),
                        stream.raw(),
                    )
                }
                .unwrap();
                execution.close().unwrap();
                combined.copy_to(&mut observed);
            } else {
                sampled.copy_to(&mut observed);
            }
            check_padding(&observed, w, h);
            let expected = tiff_mask_oracle_bytes(&probe["dataset_mask_hex"]);
            for row in 0..h {
                for col in 0..w {
                    assert_eq!(
                        observed[row * pitch + col * 2],
                        expected[row * w + col],
                        "{name}"
                    );
                }
            }
        }
    }
}
