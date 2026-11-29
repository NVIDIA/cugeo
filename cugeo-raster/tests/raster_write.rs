// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::{
    ColorInterpretation, Crs, Dataset, NativeRaster, NativeRasterMut, NativeSampleType,
    OverviewResampling, PixelInterpretation, RasterWriteBackend, RasterWriteCompression,
    RasterWriteDriver, RasterWritePlan, RasterWriteProfile, TiffWriteBlockLayout, TiffWriteVariant,
    Window, WriteBandMetadata,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TEST_FILE: AtomicU64 = AtomicU64::new(1);

#[test]
fn complete_crs_writer_matches_generated_gdal_keys() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("data/crs_writer.json")).unwrap();
    let cases = oracle["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    let values: Vec<u16> = (0..12).collect();
    let source = bip_u16_view(&values, 4, 3, 1);
    for case in cases {
        let path = test_path("canonical-crs");
        let profile = RasterWriteProfile::new(
            RasterWriteDriver::GeoTiff,
            4,
            3,
            NativeSampleType::U16,
            vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
        )
        .unwrap()
        .with_georeference(
            [0.0, 1.0, 0.0, 3.0, 0.0, -1.0],
            Crs::from_definition(case["definition"].as_str().unwrap()).unwrap(),
            PixelInterpretation::Area,
        )
        .unwrap();
        RasterWritePlan::new(profile, &source)
            .unwrap()
            .write(&path, &source, values.capacity() * 2)
            .unwrap();
        let dataset = Dataset::open(&path).unwrap();
        let directory = dataset.info().geo_key_directory();
        for (key, expected) in case["keys"].as_object().unwrap() {
            let key: u16 = key.parse().unwrap();
            let actual = directory[4..]
                .chunks_exact(4)
                .find(|entry| entry[0] == key)
                .unwrap();
            assert_eq!(
                u64::from(actual[3]),
                expected.as_u64().unwrap(),
                "{} key {key}",
                case["definition"]
            );
        }
        assert_eq!(read_bip_u16(&path, 4, 3, 1), values);
        std::fs::remove_file(path).unwrap();
    }
}

fn test_path(label: &str) -> PathBuf {
    let id = NEXT_TEST_FILE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "cugeo-raster-raster-write-{label}-{}-{id}.tif",
        std::process::id()
    ))
}

fn bip_u16_view(values: &[u16], width: usize, height: usize, bands: usize) -> NativeRaster<'_> {
    unsafe {
        NativeRaster::from_raw(
            values.as_ptr().cast(),
            std::mem::size_of_val(values),
            width,
            height,
            bands,
            width * bands * 2,
            bands * 2,
            2,
            NativeSampleType::U16,
        )
        .unwrap()
    }
}

#[cfg(feature = "nvjpeg2k")]
#[test]
fn jp2_write_plan_enforces_minimum_extent() {
    for (width, height) in [(1, 1), (1, 9), (9, 1), (2, 2), (2, 9), (9, 2)] {
        let values = vec![0_u16; width * height];
        let source = bip_u16_view(&values, width, height, 1);
        let profile = RasterWriteProfile::new(
            RasterWriteDriver::Jp2,
            width,
            height,
            NativeSampleType::U16,
            vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
        )
        .unwrap()
        .with_georeference(
            [400_000.0, 2.0, 0.0, 4_900_000.0, 0.0, -2.0],
            Crs::from_epsg(32618).unwrap(),
            PixelInterpretation::Area,
        )
        .unwrap();
        let result = RasterWritePlan::new(profile, &source);
        if width == 1 || height == 1 {
            assert!(matches!(result, Err(cugeo_raster::Error::Unsupported(_))));
        } else {
            result.unwrap();
        }
    }
}

fn read_bip_u16(path: &PathBuf, width: usize, height: usize, bands: usize) -> Vec<u16> {
    read_bip_u16_image(path, 0, width, height, bands)
}

fn read_bip_u16_image(
    path: &PathBuf,
    image: usize,
    width: usize,
    height: usize,
    bands: usize,
) -> Vec<u16> {
    let dataset = Dataset::open(path).unwrap();
    let mut values = vec![0_u16; width * height * bands];
    let mut destination = unsafe {
        NativeRasterMut::from_raw(
            values.as_mut_ptr().cast(),
            width * height * bands * 2,
            width,
            height,
            bands,
            width * bands * 2,
            bands * 2,
            2,
            NativeSampleType::U16,
        )
        .unwrap()
    };
    dataset
        .read_native_host(
            image,
            Window::new(0, 0, width, height).unwrap(),
            &mut destination,
        )
        .unwrap();
    values
}

#[test]
fn writes_cog_with_early_ifds_and_smallest_overview_pixels_first() {
    let width = 513;
    let height = 257;
    let bands = 1;
    let values: Vec<u16> = (0..width * height)
        .map(|index| ((index / width) * 1000 + index % width) as u16)
        .collect();
    let source = bip_u16_view(&values, width, height, bands);
    let profile = RasterWriteProfile::new(
        RasterWriteDriver::Cog,
        width,
        height,
        NativeSampleType::U16,
        vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
    )
    .unwrap()
    .with_georeference(
        [400_000.0, 2.0, 0.0, 4_900_000.0, 0.0, -2.0],
        Crs::from_epsg(32618).unwrap(),
        PixelInterpretation::Area,
    )
    .unwrap()
    .with_nodata(0.0)
    .unwrap()
    .with_compression(RasterWriteCompression::Lzw)
    .with_block_layout(TiffWriteBlockLayout::Tiles {
        width: 128,
        height: 128,
    })
    .with_overviews(vec![2, 4, 8], OverviewResampling::Nearest)
    .unwrap();
    let plan = RasterWritePlan::new(profile, &source).unwrap();
    assert_eq!(plan.selected_variant(), TiffWriteVariant::Auto);
    let path = test_path("cog-pyramid");
    let receipt = plan.write(&path, &source, values.capacity() * 2).unwrap();
    assert_eq!(receipt.driver(), RasterWriteDriver::Cog);
    assert_eq!(receipt.backend(), RasterWriteBackend::PortableHost);
    assert_eq!(receipt.variant(), TiffWriteVariant::Classic);
    assert_eq!(receipt.overview_count(), 3);
    assert_eq!(
        receipt.overview_resampling(),
        Some(OverviewResampling::Nearest)
    );
    assert_eq!(receipt.chunk_count(), 24);

    let dataset = Dataset::open(&path).unwrap();
    let info = dataset.info();
    assert_eq!(info.overview_image_indices(), &[1, 2, 3]);
    let minimum_data_offset = info
        .images()
        .iter()
        .flat_map(|image| image.chunk_offsets())
        .copied()
        .min()
        .unwrap();
    assert!(info
        .images()
        .iter()
        .all(|image| image.ifd_offset() < minimum_data_offset));
    assert!(info.image(3).unwrap().chunk_offsets()[0] < info.image(2).unwrap().chunk_offsets()[0]);
    assert!(info.image(2).unwrap().chunk_offsets()[0] < info.image(1).unwrap().chunk_offsets()[0]);
    assert!(info.image(1).unwrap().chunk_offsets()[0] < info.image(0).unwrap().chunk_offsets()[0]);

    for (image, factor) in [(1, 2), (2, 4), (3, 8)] {
        let overview_width = width.div_ceil(factor);
        let overview_height = height.div_ceil(factor);
        let actual = read_bip_u16_image(&path, image, overview_width, overview_height, 1);
        let expected: Vec<u16> = (0..overview_height)
            .flat_map(|row| {
                let values = &values;
                (0..overview_width)
                    .map(move |column| values[(row * factor) * width + column * factor])
            })
            .collect();
        assert_eq!(actual, expected);
    }
    std::fs::remove_file(path).unwrap();
}

fn rgb_bands() -> Vec<WriteBandMetadata> {
    vec![
        WriteBandMetadata::new(ColorInterpretation::Red)
            .with_scale(0.25)
            .unwrap()
            .with_offset(-10.0)
            .unwrap(),
        WriteBandMetadata::new(ColorInterpretation::Green)
            .with_scale(0.5)
            .unwrap()
            .with_offset(2.0)
            .unwrap(),
        WriteBandMetadata::new(ColorInterpretation::Blue),
    ]
}

#[test]
fn writes_metadata_complete_striped_geotiff_for_each_portable_codec() {
    let width = 7;
    let height = 5;
    let bands = 3;
    let values: Vec<u16> = (0..width * height * bands)
        .map(|index| (index * 17) as u16)
        .collect();
    let source = bip_u16_view(&values, width, height, bands);
    for compression in [
        RasterWriteCompression::None,
        RasterWriteCompression::Lzw,
        RasterWriteCompression::Deflate,
    ] {
        let path = test_path(compression.name());
        let profile = RasterWriteProfile::new(
            RasterWriteDriver::GeoTiff,
            width,
            height,
            NativeSampleType::U16,
            rgb_bands(),
        )
        .unwrap()
        .with_georeference(
            [500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0],
            Crs::from_epsg(32631).unwrap(),
            PixelInterpretation::Area,
        )
        .unwrap()
        .with_nodata(0.0)
        .unwrap()
        .with_compression(compression)
        .with_block_layout(TiffWriteBlockLayout::Strips { rows_per_strip: 2 });
        let plan = RasterWritePlan::new(profile, &source).unwrap();
        let receipt = plan.write(&path, &source, values.capacity() * 2).unwrap();
        assert!(receipt.reopened());
        assert!(receipt.atomically_published());
        assert_eq!(receipt.chunk_count(), 3);
        assert_eq!(receipt.logical_bytes(), values.len() * 2);
        assert_eq!(read_bip_u16(&path, width, height, bands), values);

        let dataset = Dataset::open(&path).unwrap();
        assert_eq!(
            dataset.georeference().transform(),
            Some([500_000.0, 10.0, 0.0, 4_200_000.0, 0.0, -10.0])
        );
        assert_eq!(dataset.georeference().crs().unwrap().epsg(), Some(32631));
        assert_eq!(dataset.georeference().nodata(), Some(0.0));
        let image = dataset.image_info(0).unwrap();
        assert_eq!(image.band_info(0).unwrap().scale(), Some(0.25));
        assert_eq!(image.band_info(0).unwrap().offset(), Some(-10.0));
        assert_eq!(image.band_info(1).unwrap().scale(), Some(0.5));
        assert_eq!(image.band_info(1).unwrap().offset(), Some(2.0));
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn writes_tiled_bigtiff_from_padded_bip_with_point_rotated_grid_and_alpha() {
    let width = 17;
    let height = 19;
    let bands = 4;
    let row_samples = 23 * bands;
    let mut padded = vec![u16::MAX; row_samples * height];
    let mut expected = Vec::with_capacity(width * height * bands);
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let value = (row * 1000 + column * 10 + band) as u16;
                padded[row * row_samples + column * bands + band] = value;
                expected.push(value);
            }
        }
    }
    let source = unsafe {
        NativeRaster::from_raw(
            padded.as_ptr().cast(),
            std::mem::size_of_val(padded.as_slice()),
            width,
            height,
            bands,
            row_samples * 2,
            bands * 2,
            2,
            NativeSampleType::U16,
        )
        .unwrap()
    };
    let profile = RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        width,
        height,
        NativeSampleType::U16,
        vec![
            WriteBandMetadata::new(ColorInterpretation::Red),
            WriteBandMetadata::new(ColorInterpretation::Green),
            WriteBandMetadata::new(ColorInterpretation::Blue),
            WriteBandMetadata::new(ColorInterpretation::Alpha).with_extra_sample(2),
        ],
    )
    .unwrap()
    .with_georeference(
        [12.5, 2.0, 0.25, 40.5, -0.5, -3.0],
        Crs::from_epsg(4326).unwrap(),
        PixelInterpretation::Point,
    )
    .unwrap()
    .with_nodata(7.5)
    .unwrap()
    .with_compression(RasterWriteCompression::Deflate)
    .with_block_layout(TiffWriteBlockLayout::Tiles {
        width: 16,
        height: 16,
    })
    .with_tiff_variant(TiffWriteVariant::Big);
    let plan = RasterWritePlan::new(profile, &source).unwrap();
    let path = test_path("bigtiff-tiled");
    let receipt = plan.write(&path, &source, padded.capacity() * 2).unwrap();
    assert_eq!(receipt.variant(), TiffWriteVariant::Big);
    assert_eq!(receipt.chunk_count(), 4);
    assert_eq!(receipt.layout_conversion_bytes(), expected.len() * 2);
    assert_eq!(read_bip_u16(&path, width, height, bands), expected);
    let dataset = Dataset::open(&path).unwrap();
    assert_eq!(
        dataset.georeference().pixel_interpretation(),
        PixelInterpretation::Point
    );
    assert_eq!(
        dataset.georeference().transform(),
        Some([12.5, 2.0, 0.25, 40.5, -0.5, -3.0])
    );
    assert_eq!(dataset.georeference().nodata(), Some(7.5));
    assert_eq!(
        dataset
            .image_info(0)
            .unwrap()
            .band_info(3)
            .unwrap()
            .extra_sample(),
        Some(2)
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn rejected_profile_does_not_replace_existing_target() {
    let path = test_path("atomic-reject");
    std::fs::write(&path, b"keep-me").unwrap();
    let value = [3_u16];
    let source = bip_u16_view(&value, 1, 1, 1);
    let profile = RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        1,
        1,
        NativeSampleType::U16,
        vec![WriteBandMetadata::new(ColorInterpretation::Unknown)],
    )
    .unwrap();
    assert!(RasterWritePlan::new(profile, &source).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"keep-me");
    std::fs::remove_file(path).unwrap();
}

#[cfg(not(feature = "nvtiff"))]
#[test]
fn device_geotiff_is_rejected_during_planning_without_nvtiff() {
    let source = unsafe {
        cugeo_raster::NativeDeviceRaster::from_raw(
            0x1000_usize as *const u8,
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
    let profile = RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        2,
        2,
        NativeSampleType::U8,
        vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
    )
    .unwrap();
    let error = RasterWritePlan::new_device(profile, &source).unwrap_err();
    assert!(error.to_string().contains("nvtiff feature"));
}
