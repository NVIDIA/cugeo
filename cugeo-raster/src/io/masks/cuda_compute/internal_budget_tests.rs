// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[test]
#[ignore = "requires CUDA; tight registered arenas for a large internal LSB strip"]
fn cuda_masks_internal_lsb_exact_budget_uses_actual_device_workspace() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let fixtures =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiff_cuda_masks");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("oracles.json")).unwrap()).unwrap();
    assert_eq!(oracle["producer"], "GDAL 3.8.4");
    let row = &oracle["cases"]["internal_uncompressed_lsb_single_strip"];
    let width = row["shape"][2].as_u64().unwrap() as usize;
    let height = row["shape"][1].as_u64().unwrap() as usize;
    let expected = tiff_mask_oracle_bytes(&row["band_masks_hex"][2]);
    let source =
        crate::io::RasterSource::open(fixtures.join("internal_uncompressed_lsb_single_strip.tif"))
            .unwrap();
    let facts = source.mask_sources(0).unwrap()[2];
    assert_eq!(facts.kind, MaskSourceKind::Internal);
    let storage = source.batch_image(facts.storage_image).unwrap();
    assert_eq!(storage.fill_order, 2);
    assert_eq!(storage.chunk_byte_counts.len(), 1);
    let stored_bytes = storage.chunk_byte_counts[0] as usize;
    let plan = source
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
    let result = DeviceBuffer::new(width * height);
    let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let enqueue = |budget, device, pinned| unsafe {
        plan.enqueue_internal_storage_cuda(
            0,
            NativeDeviceRasterMut::from_raw(
                result.pointer.cast(),
                result.bytes,
                width,
                height,
                1,
                width,
                1,
                1,
                NativeSampleType::U8,
            )
            .unwrap(),
            context.raw(),
            stream.raw(),
            result.bytes,
            device,
            pinned,
            budget,
        )
    };
    let mut baseline = enqueue(
        1 << 24,
        packed_resource(context.raw(), true, &drops, stored_bytes, stored_bytes).0,
        packed_resource(context.raw(), false, &drops, stored_bytes, stored_bytes).0,
    )
    .unwrap();
    let receipt = baseline.receipt();
    baseline.close().unwrap();
    drop(baseline);
    let mut actual = vec![0u8; result.bytes];
    result.copy_to(&mut actual);
    assert_eq!(actual, expected);
    // The mask budget contract charges these complete registered backings and
    // retained records. GPU unpack allocates no host bit-reversal workspace.
    assert_eq!(receipt.retained_device_bytes, result.bytes + stored_bytes);
    assert_eq!(receipt.retained_pinned_host_bytes, stored_bytes);
    assert_eq!(receipt.device_scratch_bytes, stored_bytes);
    assert_eq!(receipt.pinned_host_bytes, stored_bytes);
    assert!(stored_bytes > receipt.retained_host_bytes);
    let exact = receipt.retained_device_bytes
        + receipt.retained_pinned_host_bytes
        + receipt.retained_host_bytes;
    eprintln!(
        "LSB output={} stored={} host={} exact={exact}",
        result.bytes, stored_bytes, receipt.retained_host_bytes
    );
    for budget in [exact - 1, exact] {
        runtime::check_runtime(
            unsafe {
                runtime::cudaMemsetAsync(
                    result.pointer,
                    93,
                    result.bytes,
                    stream.raw() as *mut c_void,
                )
            },
            "initialize tight internal mask output",
        );
        let (device, device_owner) =
            packed_resource(context.raw(), true, &drops, stored_bytes, stored_bytes);
        let (pinned, pinned_owner) =
            packed_resource(context.raw(), false, &drops, stored_bytes, stored_bytes);
        let attempt = enqueue(budget, device.clone(), pinned.clone());
        if budget == exact {
            let mut execution = attempt.unwrap();
            execution.close().unwrap();
            drop(execution);
            result.copy_to(&mut actual);
            assert_eq!(actual, expected);
        } else {
            assert!(matches!(attempt, Err(Error::ResourceLimit(_))));
            assert_eq!(device.info().unwrap().allocation_requests, 0);
            assert_eq!(pinned.info().unwrap().allocation_requests, 0);
            stream.synchronize();
            result.copy_to(&mut actual);
            assert!(actual.iter().all(|v| *v == 93));
        }
        drop((device, pinned, device_owner, pinned_owner));
    }
    #[cfg(feature = "nvtiff")]
    {
        let pixels: Vec<_> = row["pixels_hex"]
            .as_array()
            .unwrap()
            .iter()
            .map(tiff_mask_oracle_bytes)
            .collect();
        let pitch = width * 6 + 14;
        let decoded = DeviceBuffer::new(pitch * height);
        runtime::check_runtime(
            unsafe {
                runtime::cudaMemsetAsync(
                    decoded.pointer,
                    93,
                    decoded.bytes,
                    stream.raw() as *mut c_void,
                )
            },
            "initialize independent LSB fixture image output",
        );
        let mut prepared = unsafe {
            crate::NvTiffPrepared::new(
                fixtures
                    .join("internal_uncompressed_lsb_single_strip.tif")
                    .to_str()
                    .unwrap(),
                stream.raw(),
            )
        }
        .unwrap();
        let mut execution = unsafe {
            prepared.enqueue(
                None,
                decoded.pointer,
                decoded.bytes,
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
        execution.close().unwrap();
        let mut actual = vec![0u8; decoded.bytes];
        decoded.copy_to(&mut actual);
        for row in 0..height {
            for column in 0..width {
                for (band, expected) in pixels.iter().enumerate() {
                    let offset = row * pitch + column * 6 + band * 2;
                    let sample = (row * width + column) * 2;
                    assert_eq!(actual[offset..offset + 2], expected[sample..sample + 2]);
                }
            }
            assert!(actual[row * pitch + width * 6..(row + 1) * pitch]
                .iter()
                .all(|v| *v == 93));
        }
    }
}
