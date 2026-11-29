// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

unsafe fn check_tiff_sdk_view(
    view: crate::nvtiff::NvTiffSourceView,
    planes: &[Vec<u8>],
    stream: &Stream,
) {
    let info = view.info().unwrap();
    let (width, height, bands) = (info.width(), info.height(), info.bands());
    let dtype = info.legacy_dtype().unwrap();
    assert_eq!(planes.len(), bands);
    assert!(planes
        .iter()
        .all(|v| v.len() == width * height * dtype.size()));
    let mut prepared = crate::NvTiffPrepared::new_source(view, stream.raw(), None, None).unwrap();
    let mut regions = vec![None];
    if width > 2 && height > 2 {
        regions.push(Some([1, 1, width - 2, height - 2]));
    }
    for region in regions {
        let [x, y, w, h] = region.unwrap_or([0, 0, width, height]);
        let pitch = w * bands * dtype.size() + 16;
        let output = DeviceBuffer::new(pitch * h);
        runtime::check_runtime(
            runtime::cudaMemsetAsync(
                output.pointer,
                93,
                output.bytes,
                stream.raw() as *mut c_void,
            ),
            "initialize selected TIFF source output",
        );
        let mut execution = prepared
            .enqueue(
                region,
                output.pointer,
                output.bytes,
                w,
                h,
                bands,
                pitch,
                bands * dtype.size(),
                dtype.size(),
                dtype as u32,
                stream.raw(),
            )
            .unwrap();
        execution.wait().unwrap();
        let mut actual = vec![0; output.bytes];
        output.copy_to(&mut actual);
        for row in 0..h {
            for column in 0..w {
                for (band, expected) in planes.iter().enumerate() {
                    let out = row * pitch + (column * bands + band) * dtype.size();
                    let input = ((y + row) * width + x + column) * dtype.size();
                    assert_eq!(
                        &actual[out..out + dtype.size()],
                        &expected[input..input + dtype.size()]
                    );
                }
            }
            assert!(
                actual[row * pitch + w * bands * dtype.size()..(row + 1) * pitch]
                    .iter()
                    .all(|v| *v == 93)
            );
        }
    }
    prepared.close().unwrap();
}

#[test]
#[ignore = "requires real CUDA/nvTIFF; selected native image and external mask codec profiles"]
fn retained_tiff_selected_source_sdk_profiles_and_physical_ifds() {
    let _context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiff_cuda_masks");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("oracles.json")).unwrap()).unwrap();
    assert_eq!(oracle["producer"], "GDAL 3.8.4");
    let mut checked = 0;
    let mut external_codecs = std::collections::HashSet::new();
    for (name, row) in oracle["cases"].as_object().unwrap() {
        eprintln!("selected TIFF image {name}");
        let dataset = std::sync::Arc::new(
            crate::io::Dataset::open(root.join(format!("{name}.tif"))).unwrap(),
        );
        let view = crate::nvtiff::NvTiffSourceView::image(dataset.clone(), 0).unwrap();
        let planes: Vec<_> = row["pixels_hex"]
            .as_array()
            .unwrap()
            .iter()
            .map(tiff_mask_oracle_bytes)
            .collect();
        unsafe { check_tiff_sdk_view(view, &planes, &stream) };
        checked += 1;
        let sources = dataset.as_raster_source().mask_sources(0).unwrap();
        if sources[0].kind == MaskSourceKind::External {
            let view = crate::nvtiff::NvTiffSourceView::mask(dataset, sources[0]).unwrap();
            if view.info().unwrap().planar_configuration()
                == crate::io::PlanarConfiguration::Separate
            {
                assert!(matches!(
                    unsafe { crate::NvTiffPrepared::new_source(view, stream.raw(), None, None) },
                    Err(Error::Unsupported(_))
                ));
                eprintln!("SDK separate-plane byte storage refused; existing NONE GPU assembly qualifies this layout independently");
                continue;
            }
            let bands = view.info().unwrap().bands();
            let planes: Vec<_> = row["band_masks_hex"]
                .as_array()
                .unwrap()
                .iter()
                .take(bands)
                .map(tiff_mask_oracle_bytes)
                .collect();
            eprintln!("selected TIFF external {name}");
            unsafe { check_tiff_sdk_view(view, &planes, &stream) };
            external_codecs.insert(row["storage_codec"].as_str().unwrap().to_owned());
        }
    }
    assert!(checked > 0);
    for codec in ["NONE", "LZW", "DEFLATE"] {
        assert!(external_codecs.contains(codec));
    }

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/dataset_masks");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("oracles.json")).unwrap()).unwrap();
    for name in ["nodata", "nan_nodata", "undeclared_nan", "alpha_nodata"] {
        let row = &oracle[name];
        let dataset = std::sync::Arc::new(
            crate::io::Dataset::open(root.join(format!("{name}.tif"))).unwrap(),
        );
        let view = crate::nvtiff::NvTiffSourceView::image(dataset, 0).unwrap();
        let planes: Vec<_> = row["pixels_hex"]
            .as_array()
            .unwrap()
            .iter()
            .map(tiff_mask_oracle_bytes)
            .collect();
        eprintln!("selected TIFF source-domain nodata {name}");
        unsafe { check_tiff_sdk_view(view, &planes, &stream) };
    }
    let row = &oracle["internal_overview"];
    assert!(!row["overviews"].as_array().unwrap().is_empty());
    let dataset =
        std::sync::Arc::new(crate::io::Dataset::open(root.join("internal_overview.tif")).unwrap());
    assert_eq!(
        dataset
            .image_info(0)
            .unwrap()
            .overview_image_indices()
            .len(),
        row["overviews"].as_array().unwrap().len()
    );
    for (&index, expected) in dataset
        .image_info(0)
        .unwrap()
        .overview_image_indices()
        .iter()
        .zip(row["overviews"].as_array().unwrap())
    {
        let view = crate::nvtiff::NvTiffSourceView::image(dataset.clone(), index).unwrap();
        assert_ne!(
            view.info().unwrap().ifd_offset(),
            dataset.image_info(0).unwrap().ifd_offset()
        );
        let planes: Vec<_> = expected["pixels_hex"]
            .as_array()
            .unwrap()
            .iter()
            .map(tiff_mask_oracle_bytes)
            .collect();
        unsafe { check_tiff_sdk_view(view, &planes, &stream) };
    }
}

#[test]
#[ignore = "requires CUDA/nvTIFF; original mask source, shared resources and completion ownership"]
fn retained_tiff_selected_source_resources_and_decode_owner_after_pool_rebind() {
    use crate::memory::Residency;
    use crate::memory_resource::{MemoryResource, MemoryResourceKind, MemoryResourceOptions};
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let make_resource = |residency, alignment| {
        let options = unsafe {
            MemoryResourceOptions::new(
                MemoryResourceKind::CudaAsyncPool,
                residency,
                context.raw(),
                0,
                alignment,
                1 << 24,
                128,
            )
        }
        .unwrap();
        MemoryResource::cuda_async_pool(options).unwrap()
    };
    let mut device = make_resource(Residency::CudaDevice, 256);
    let mut pinned = make_resource(Residency::PinnedHost, 64);
    let pool = crate::NvTiffPool::new(device.clone(), pinned.clone(), 1).unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiff_cuda_masks");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("oracles.json")).unwrap()).unwrap();
    let row = &oracle["cases"]["external_shared_strip_none"];
    let (height, width) = (
        row["shape"][1].as_u64().unwrap() as usize,
        row["shape"][2].as_u64().unwrap() as usize,
    );
    let expected = tiff_mask_oracle_bytes(&row["band_masks_hex"][0]);
    let dataset = std::sync::Arc::new(
        crate::io::Dataset::open(root.join("external_shared_strip_none.tif")).unwrap(),
    );
    let retained = std::sync::Arc::downgrade(&dataset);
    let mut prepared = unsafe {
        crate::NvTiffPrepared::from_dataset(
            dataset,
            0,
            Some(0),
            stream.raw(),
            Some((device.clone(), pinned.clone())),
        )
    }
    .unwrap();
    let output = DeviceBuffer::new(width * height);
    let mut first = unsafe {
        prepared.enqueue(
            None,
            output.pointer,
            output.bytes,
            width,
            height,
            1,
            width,
            1,
            1,
            crate::DataType::U8 as u32,
            stream.raw(),
        )
    }
    .unwrap();
    prepared.close().unwrap();
    drop(prepared);
    first.wait().unwrap();
    let original_facts: serde_json::Value = serde_json::from_str(&first.explain_json()).unwrap();
    assert_eq!(original_facts["native_mask_storage"], true);
    let mut actual = vec![0; output.bytes];
    output.copy_to(&mut actual);
    assert_eq!(actual, expected);
    let replacement =
        std::sync::Arc::new(crate::io::Dataset::open(root.join("all_valid.tif")).unwrap());
    let image = replacement.image_info(0).unwrap();
    let (w, h, bands) = (image.width(), image.height(), image.bands());
    let mut next = unsafe {
        crate::NvTiffPrepared::from_dataset(
            replacement,
            0,
            None,
            stream.raw(),
            Some((device.clone(), pinned.clone())),
        )
    }
    .unwrap();
    let destination = DeviceBuffer::new(w * h * bands * 2);
    let mut second = unsafe {
        next.enqueue(
            None,
            destination.pointer,
            destination.bytes,
            w,
            h,
            bands,
            w * bands * 2,
            bands * 2,
            2,
            crate::DataType::U16 as u32,
            stream.raw(),
        )
    }
    .unwrap();
    second.wait().unwrap();
    second.close().unwrap();
    drop(second);
    next.close().unwrap();
    drop(next);
    assert!(
        retained.upgrade().is_some(),
        "completed decode must retain its matching original root after the slot rebinds"
    );
    let final_facts: serde_json::Value = serde_json::from_str(&first.explain_json()).unwrap();
    assert_eq!(final_facts, original_facts);
    first.close().unwrap();
    drop(first);
    assert!(
        retained.upgrade().is_none(),
        "source must release after the final decode owner closes and drops"
    );
    assert!(device.info().unwrap().allocation_requests > 0);
    assert!(pinned.info().unwrap().allocation_requests > 0);
    pool.shutdown().unwrap();
    drop(pool);
    device.close().unwrap();
    pinned.close().unwrap();
}
