// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[test]
#[ignore = "requires CUDA/nvTIFF; retained native source mask planning and GPU execution"]
fn retained_nvtiff_mask_planning_identity_and_lifetimes() {
    use crate::io::Dataset;
    use crate::NvTiffPrepared;
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let fixtures =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiff_cuda_masks");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("oracles.json")).unwrap()).unwrap();
    assert_eq!(oracle["producer"], "GDAL 3.8.4");
    let directory = std::env::temp_dir().join(format!(
        "cugeo-retained-mask-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    for (name, expected_kind) in [
        ("all_valid", MaskSourceKind::AllValid),
        ("internal_uncompressed_c3", MaskSourceKind::Internal),
        ("internal_deflate_c3", MaskSourceKind::Internal),
        ("external_shared_strip_none", MaskSourceKind::External),
    ] {
        let path = directory.join(format!("{name}.tif"));
        let original = directory.join(format!("{name}-original.tif"));
        std::fs::copy(fixtures.join(format!("{name}.tif")), &path).unwrap();
        let side_path = path.with_extension("tif.msk");
        let original_side = original.with_extension("tif.msk");
        if expected_kind == MaskSourceKind::External {
            std::fs::copy(fixtures.join(format!("{name}.tif.msk")), &side_path).unwrap();
        }
        let outer = Dataset::open(&path).unwrap();
        let mut prepared =
            unsafe { NvTiffPrepared::new(path.to_str().unwrap(), stream.raw()) }.unwrap();
        let base_ifd = prepared
            .retained_dataset()
            .info()
            .image(0)
            .unwrap()
            .ifd_offset();
        assert_eq!(base_ifd, outer.info().image(0).unwrap().ifd_offset());
        drop(outer);
        let record = &oracle["cases"][name];
        let height = record["shape"][1].as_u64().unwrap() as usize;
        let width = record["shape"][2].as_u64().unwrap() as usize;
        let expected = tiff_mask_oracle_bytes(&record["band_masks_hex"][0]);
        let compressed =
            expected_kind == MaskSourceKind::Internal && record["storage"]["compression"] != "NONE";
        assert_eq!(expected.len(), width * height);
        let geometry = ReadGeometryRequest {
            window: [0.0, 0.0, width as f64, height as f64],
            image: RasterExtent::new(width, height).unwrap(),
            output_shape: None,
            boundless: false,
            fill_value: None,
        };
        runtime::check_driver(
            unsafe { runtime::cuCtxSetCurrent(std::ptr::null_mut()) },
            "clear context for retained pure mask planning",
        );
        let planned = prepared.plan_masks(
            geometry,
            Interpolation::Nearest,
            Some(&[3, 1, 3]),
            false,
            1 << 24,
        );
        context.make_current();
        let planned = planned.unwrap();
        assert_eq!(planned.selection(), [2, 0, 2]);
        assert!(planned.sources().iter().all(|v| v.kind == expected_kind));
        let source = planned.sources()[0];
        let storage_ifd = planned
            .storage(0)
            .unwrap()
            .batch_image(source.storage_image)
            .unwrap()
            .ifd_offset;
        if expected_kind == MaskSourceKind::Internal {
            assert_ne!(storage_ifd, base_ifd);
            assert_eq!(record["storage"]["sample_bits"], 1);
            assert_eq!(record["storage"]["compression"], record["storage_codec"]);
        }
        drop(planned);
        prepared.close().unwrap();
        std::fs::rename(&path, &original).unwrap();
        std::fs::copy(fixtures.join("external_shared_strip_none.tif"), &path).unwrap();
        if expected_kind == MaskSourceKind::External {
            std::fs::rename(&side_path, &original_side).unwrap();
            std::fs::copy(
                fixtures.join("external_per_band_strip_none.tif.msk"),
                &side_path,
            )
            .unwrap();
        }
        let plan = prepared
            .plan_masks(geometry, Interpolation::Nearest, Some(&[3]), false, 1 << 24)
            .unwrap();
        assert_eq!(plan.selection(), [2]);
        assert!(plan.sources().iter().all(|v| v.kind == expected_kind));
        assert_eq!(
            plan.storage(0)
                .unwrap()
                .batch_image(plan.sources()[0].storage_image)
                .unwrap()
                .ifd_offset,
            storage_ifd
        );
        let result = DeviceBuffer::new(height * (width * 2 + 3));
        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        if expected_kind == MaskSourceKind::External {
            let storage = plan.storage(0).unwrap();
            let image = storage
                .batch_image(plan.sources()[0].storage_image)
                .unwrap();
            assert_eq!(image.bands, 1);
            let bytes = usize::try_from(image.chunk_byte_counts[0]).unwrap();
            let offset = image.chunk_offsets[0];
            let mut encoded = vec![0; bytes];
            let mut calls = 0;
            storage
                .batch_file_reader()
                .unwrap()
                .read_exact_at(offset, &mut encoded, &mut calls)
                .unwrap();
            let original_bytes = std::fs::read(&original_side).unwrap();
            assert!(calls > 0);
            assert_eq!(
                encoded,
                original_bytes[offset as usize..offset as usize + bytes]
            );
            let refused = unsafe {
                plan.enqueue_all_valid_cuda(
                    output(&result, width, height, stream.raw()),
                    context.raw(),
                    stream.raw(),
                    result.bytes,
                    1 << 24,
                )
            };
            assert!(matches!(refused, Err(Error::Unsupported(_))));
            stream.synchronize();
            let mut observed = vec![0u8; result.bytes];
            result.copy_to(&mut observed);
            assert!(observed.iter().all(|v| *v == 93));
        } else if compressed {
            let (device, device_backing) = packed_resource(context.raw(), true, &drops, 8192, 4096);
            let (pinned, pinned_backing) =
                packed_resource(context.raw(), false, &drops, 8192, 4096);
            let refused = unsafe {
                plan.enqueue_internal_storage_cuda(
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
            let mut observed = vec![0u8; result.bytes];
            result.copy_to(&mut observed);
            assert!(observed.iter().all(|v| *v == 93));
            drop((device, device_backing, pinned, pinned_backing));
        } else {
            let mut execution = unsafe {
                let destination = output(&result, width, height, stream.raw());
                if expected_kind == MaskSourceKind::Internal {
                    plan.enqueue_internal_storage_cuda(
                        0,
                        destination,
                        context.raw(),
                        stream.raw(),
                        result.bytes,
                        packed_resource(context.raw(), true, &drops, 8192, 4096).0,
                        packed_resource(context.raw(), false, &drops, 8192, 4096).0,
                        1 << 24,
                    )
                } else {
                    plan.enqueue_all_valid_cuda(
                        destination,
                        context.raw(),
                        stream.raw(),
                        result.bytes,
                        1 << 24,
                    )
                }
            }
            .unwrap();
            let facts = execution.receipt();
            if expected_kind == MaskSourceKind::AllValid {
                assert_eq!(facts.storage_read_bytes, 0);
                assert_eq!(facts.host_to_device_bytes, 0);
            } else {
                assert_eq!(facts.storage_image, Some(source.storage_image));
                assert!(facts.storage_read_bytes > 0 && facts.storage_read_calls > 0);
                let packed_bytes = width.div_ceil(8) * height;
                assert_eq!(facts.storage_read_bytes, packed_bytes);
                assert_eq!(facts.host_to_device_bytes, packed_bytes);
                assert_eq!(facts.device_scratch_bytes, packed_bytes);
                assert_eq!(facts.pinned_host_bytes, packed_bytes);
                assert_eq!(facts.retained_device_bytes, result.bytes + 8192);
                assert_eq!(facts.retained_pinned_host_bytes, 8192);
            }
            assert_eq!(facts.device_to_host_bytes, 0);
            drop(plan);
            drop(prepared);
            execution.wait().unwrap();
            execution.close().unwrap();
            drop(execution);
            let mut observed = vec![0u8; result.bytes];
            result.copy_to(&mut observed);
            check_padding(&observed, width, height);
            let actual: Vec<_> = (0..height)
                .flat_map(|row| (0..width).map(move |col| (row, col)))
                .map(|(row, col)| observed[row * (width * 2 + 3) + col * 2])
                .collect();
            assert_eq!(actual, expected);
            if expected_kind == MaskSourceKind::Internal {
                assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 2);
            }
        }
    }
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
#[ignore = "requires CUDA/nvTIFF binding; invalid retained mask planning arguments"]
fn retained_nvtiff_mask_planning_invalid_arguments() {
    let _context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/tiff_cuda_masks/all_valid.tif");
    let prepared =
        unsafe { crate::NvTiffPrepared::new(path.to_str().unwrap(), stream.raw()) }.unwrap();
    let geometry = ReadGeometryRequest {
        window: [0.0, 0.0, 4.0, 4.0],
        image: RasterExtent::new(4, 4).unwrap(),
        output_shape: None,
        boundless: false,
        fill_value: None,
    };
    for indexes in [&[0][..], &[4][..], &[][..]] {
        assert!(matches!(
            prepared.plan_masks(
                geometry,
                Interpolation::Nearest,
                Some(indexes),
                false,
                1 << 24
            ),
            Err(Error::InvalidArgument(_))
        ));
    }
    assert!(matches!(
        prepared.plan_masks(geometry, Interpolation::Nearest, Some(&[1]), true, 1 << 24),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        prepared.plan_masks(
            ReadGeometryRequest {
                image: RasterExtent::new(5, 4).unwrap(),
                ..geometry
            },
            Interpolation::Nearest,
            None,
            false,
            1 << 24
        ),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
#[ignore = "requires CUDA/nvTIFF binding; retained mask planning resource/capability refusals"]
fn retained_nvtiff_mask_planning_capability_and_budget_refusals() {
    let _context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiff_cuda_masks");
    let prepared = unsafe {
        crate::NvTiffPrepared::new(root.join("all_valid.tif").to_str().unwrap(), stream.raw())
    }
    .unwrap();
    let geometry = ReadGeometryRequest {
        window: [0.0, 0.0, 4.0, 4.0],
        image: RasterExtent::new(4, 4).unwrap(),
        output_shape: None,
        boundless: false,
        fill_value: None,
    };
    assert!(matches!(
        prepared.plan_masks(geometry, Interpolation::Bilinear, None, false, 1 << 24),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        prepared.plan_masks(geometry, Interpolation::Nearest, None, false, 0),
        Err(Error::ResourceLimit(_))
    ));
    assert!(matches!(
        unsafe {
            crate::NvTiffPrepared::new(
                root.join("grayalpha_uint8_none.tif").to_str().unwrap(),
                stream.raw(),
            )
        },
        Err(Error::Unsupported(_))
    ));
}

#[test]
#[ignore = "requires CUDA/nvTIFF; retained descriptor binding across lazy create and pool rebind"]
fn retained_nvtiff_sdk_file_binding_pixels_masks_and_rebind_failure() {
    use std::io::{Seek, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let fixtures =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiff_cuda_masks");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("oracles.json")).unwrap()).unwrap();
    assert_eq!(oracle["producer"], "GDAL 3.8.4");
    let record = &oracle["cases"]["internal_uncompressed_c3"];
    let replacement = &oracle["cases"]["replacement_c3"];
    for field in [
        "shape",
        "dtype",
        "block",
        "compression",
        "color_interpretations",
    ] {
        assert_eq!(record[field], replacement[field], "{field}");
    }
    let width = record["shape"][2].as_u64().unwrap() as usize;
    let height = record["shape"][1].as_u64().unwrap() as usize;
    let pixels: Vec<_> = record["pixels_hex"]
        .as_array()
        .unwrap()
        .iter()
        .map(tiff_mask_oracle_bytes)
        .collect();
    assert_ne!(record["pixels_hex"], replacement["pixels_hex"]);
    let expected_mask = tiff_mask_oracle_bytes(&record["band_masks_hex"][0]);
    let encoded = std::fs::read(fixtures.join("internal_uncompressed_c3.tif")).unwrap();
    let directory = std::env::temp_dir().join(format!(
        "cugeo-sdk-mask-binding-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    for replace in [true, false] {
        let path = directory.join(format!("{replace}.tif"));
        std::fs::write(&path, &encoded).unwrap();
        let mut fault_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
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
        let alias = prepared
            .retained_dataset()
            .as_raster_source()
            .nvtiff_file_path()
            .unwrap();
        let alias = std::ffi::CStr::from_bytes_until_nul(&alias)
            .unwrap()
            .to_str()
            .unwrap();
        let source_fd: i32 = alias.rsplit('/').next().unwrap().parse().unwrap();
        let original_identity = std::fs::metadata(alias).unwrap();
        assert_eq!(prepared.retained_dataset().path(), path);
        std::fs::remove_file(&path).unwrap();
        if replace {
            std::fs::copy(fixtures.join("replacement_c3.tif"), &path).unwrap();
            assert_ne!(
                std::fs::metadata(&path).unwrap().ino(),
                original_identity.ino()
            );
        }
        let geometry = ReadGeometryRequest {
            window: [0.0, 0.0, width as f64, height as f64],
            image: RasterExtent::new(width, height).unwrap(),
            output_shape: None,
            boundless: false,
            fill_value: None,
        };
        let mask = DeviceBuffer::new(height * (width * 2 + 3));
        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let plan = prepared
            .plan_masks(geometry, Interpolation::Nearest, Some(&[3]), false, 1 << 24)
            .unwrap();
        assert_eq!(plan.sources()[0].kind, MaskSourceKind::Internal);
        let mut validity = unsafe {
            plan.enqueue_internal_storage_cuda(
                0,
                output(&mask, width, height, stream.raw()),
                context.raw(),
                stream.raw(),
                mask.bytes,
                packed_resource(context.raw(), true, &drops, 8192, 4096).0,
                packed_resource(context.raw(), false, &drops, 8192, 4096).0,
                1 << 24,
            )
        }
        .unwrap();
        drop(plan);
        validity.close().unwrap();
        drop(validity);
        let mut mask_bytes = vec![0u8; mask.bytes];
        mask.copy_to(&mut mask_bytes);
        check_padding(&mask_bytes, width, height);
        for row in 0..height {
            for column in 0..width {
                assert_eq!(
                    mask_bytes[row * (width * 2 + 3) + column * 2],
                    expected_mask[row * width + column]
                );
            }
        }
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 2);
        let pitch = width * 6 + 14;
        let output = DeviceBuffer::new(pitch * height);
        let enqueue = |prepared: &crate::NvTiffPrepared| unsafe {
            prepared.enqueue(
                None,
                output.pointer,
                output.bytes,
                width,
                height,
                3,
                pitch,
                6,
                2,
                crate::DataType::U16 as u32,
                stream.raw(),
            )
        };
        let verify_pixels = || {
            let mut bytes = vec![0u8; output.bytes];
            output.copy_to(&mut bytes);
            for row in 0..height {
                for column in 0..width {
                    for (band, expected) in pixels.iter().enumerate() {
                        let offset = row * pitch + column * 6 + band * 2;
                        let index = (row * width + column) * 2;
                        assert_eq!(bytes[offset..offset + 2], expected[index..index + 2]);
                    }
                }
                assert!(bytes[row * pitch + width * 6..(row + 1) * pitch]
                    .iter()
                    .all(|byte| *byte == 93));
            }
        };
        runtime::check_runtime(
            unsafe {
                runtime::cudaMemsetAsync(
                    output.pointer,
                    93,
                    output.bytes,
                    stream.raw() as *mut c_void,
                )
            },
            "initialize retained SDK output",
        );
        let mut first = enqueue(&prepared).unwrap();
        first.close().unwrap();
        drop(first);
        verify_pixels();
        fault_file.set_len(0).unwrap();
        runtime::check_runtime(
            unsafe {
                runtime::cudaMemsetAsync(
                    output.pointer,
                    93,
                    output.bytes,
                    stream.raw() as *mut c_void,
                )
            },
            "initialize failed rebind canary",
        );
        let refused = enqueue(&prepared);
        assert!(matches!(refused, Err(Error::Io(_))));
        stream.synchronize();
        let mut untouched = vec![0u8; output.bytes];
        output.copy_to(&mut untouched);
        assert!(untouched.iter().all(|value| *value == 93));
        fault_file.rewind().unwrap();
        fault_file.write_all(&encoded).unwrap();
        fault_file.flush().unwrap();
        drop(fault_file);
        let mut rebound = enqueue(&prepared).unwrap();
        prepared.close().unwrap();
        drop(prepared);
        assert_eq!(
            std::fs::metadata(alias).unwrap().ino(),
            original_identity.ino()
        );
        rebound.close().unwrap();
        verify_pixels();
        drop(rebound);
        assert!(!std::path::Path::new(alias).exists());
        let mut descriptors = Vec::new();
        loop {
            let next = std::fs::File::open(fixtures.join("replacement_c3.tif")).unwrap();
            let fd = next.as_raw_fd();
            descriptors.push(next);
            if fd == source_fd {
                assert_ne!(
                    std::fs::metadata(alias).unwrap().ino(),
                    original_identity.ino()
                );
                break;
            }
            assert!(descriptors.len() <= source_fd as usize + 1);
        }
        drop(descriptors);
    }
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
#[ignore = "requires CUDA/nvTIFF; retained tiled C1 Deflate binding and positive strides"]
fn retained_nvtiff_sdk_tiled_c1_file_binding() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let fixtures =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiff_cuda_masks");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("oracles.json")).unwrap()).unwrap();
    assert_eq!(oracle["producer"], "GDAL 3.8.4");
    let record = &oracle["cases"]["binding_c1_deflate"];
    let replacement = &oracle["cases"]["replacement_c1_deflate"];
    assert_eq!(record["shape"], replacement["shape"]);
    assert_ne!(record["pixels_hex"], replacement["pixels_hex"]);
    let expected = tiff_mask_oracle_bytes(&record["pixels_hex"][0]);
    let width = record["shape"][2].as_u64().unwrap() as usize;
    let height = record["shape"][1].as_u64().unwrap() as usize;
    let directory = std::env::temp_dir().join(format!(
        "cugeo-sdk-c1-binding-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("source.tif");
    std::fs::copy(fixtures.join("binding_c1_deflate.tif"), &path).unwrap();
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
    std::fs::remove_file(&path).unwrap();
    std::fs::copy(fixtures.join("replacement_c1_deflate.tif"), &path).unwrap();
    for [x, y, w, h] in [[0, 0, width, height], [3, 2, width - 5, height - 3]] {
        let pitch = w * 2 + 10;
        let destination = DeviceBuffer::new(h * pitch);
        let mask = DeviceBuffer::new(h * (w * 2 + 3));
        let plan = prepared
            .plan_masks(
                ReadGeometryRequest {
                    window: [x as f64, y as f64, w as f64, h as f64],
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
        assert_eq!(plan.sources()[0].kind, MaskSourceKind::AllValid);
        let mut validity = unsafe {
            plan.enqueue_all_valid_cuda(
                output(&mask, w, h, stream.raw()),
                context.raw(),
                stream.raw(),
                mask.bytes,
                1 << 24,
            )
        }
        .unwrap();
        validity.close().unwrap();
        drop(validity);
        drop(plan);
        let mut mask_bytes = vec![0u8; mask.bytes];
        mask.copy_to(&mut mask_bytes);
        check_padding(&mask_bytes, w, h);
        for row in 0..h {
            for column in 0..w {
                assert_eq!(mask_bytes[row * (w * 2 + 3) + column * 2], 255);
            }
        }
        runtime::check_runtime(
            unsafe {
                runtime::cudaMemsetAsync(
                    destination.pointer,
                    93,
                    destination.bytes,
                    stream.raw() as *mut c_void,
                )
            },
            "initialize retained C1 SDK output",
        );
        let mut decode = unsafe {
            prepared.enqueue(
                Some([x, y, w, h]),
                destination.pointer,
                destination.bytes,
                w,
                h,
                1,
                pitch,
                2,
                2,
                crate::DataType::U16 as u32,
                stream.raw(),
            )
        }
        .unwrap();
        decode.close().unwrap();
        let mut bytes = vec![0u8; destination.bytes];
        destination.copy_to(&mut bytes);
        for row in 0..h {
            let expected_start = ((y + row) * width + x) * 2;
            assert_eq!(
                bytes[row * pitch..row * pitch + w * 2],
                expected[expected_start..expected_start + w * 2]
            );
            assert!(bytes[row * pitch + w * 2..(row + 1) * pitch]
                .iter()
                .all(|value| *value == 93));
        }
        std::fs::remove_file(&path)
            .or_else(|error| {
                if error.kind() == std::io::ErrorKind::NotFound {
                    Ok(())
                } else {
                    Err(error)
                }
            })
            .unwrap();
    }
    prepared.close().unwrap();
    std::fs::remove_dir(&directory).unwrap();
}
