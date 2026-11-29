// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::temp_file::temporary_path;
use crate::common::tiff_builder::{
    classic_native_strip, classic_u8_planar_separate, classic_u8_strip, classic_u8_tiled,
    native_scalar, TestEndian,
};
use crate::fixtures::{
    bigtiff_single_pixel, classic_be_u16_strip, classic_f32_strip, classic_i16_tiled,
    classic_i32_planar_separate, classic_rgb_strip_with_gdal_metadata,
};
use cugeo_raster::io::{
    ByteOrder, Conversion, IoStrategy, PixelInterpretation, PlanStatus, SampleType, SupportStatus,
};
use cugeo_raster::memory::{Layout, LayoutClass};
use cugeo_raster::{
    DataType, Dataset, NativeRasterMut, NativeSampleType, RasterMut, RasterSource, RasterViewMut,
    Window,
};

#[test]
fn reads_a_minimal_classic_tiff_without_external_libraries() {
    let path = temporary_path("classic");
    std::fs::write(&path, classic_u8_strip(&[1, 2, 3, 4, 5, 6], 3, 2)).unwrap();
    let source = RasterSource::open(&path).unwrap();
    assert_eq!(
        source.dataset_info().georeference().pixel_interpretation(),
        PixelInterpretation::Absent
    );
    assert!(source.dataset_info().georeference().crs().is_none());
    let plan = source.plan_read_json(0, [1, 0, 2, 2]).unwrap();
    assert!(plan.contains("\"backend\":\"native-tiff-uncompressed\""));
    assert!(plan.contains("\"selected_chunks\":1"));
    assert!(plan.contains("\"selected_bytes\":6"));
    assert!(plan.contains("\"decoded_bytes\":4"));
    let mut pixels = [0u8; 4];
    let mut destination = unsafe {
        RasterMut::from_raw(
            pixels.as_mut_ptr(),
            pixels.len(),
            2,
            2,
            1,
            2,
            1,
            1,
            DataType::U8,
        )
        .unwrap()
    };
    source.read_host(0, [1, 0, 2, 2], &mut destination).unwrap();
    assert_eq!(pixels, [2, 3, 5, 6]);
    drop(source);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn parses_and_reads_a_minimal_bigtiff() {
    let path = temporary_path("big");
    std::fs::write(&path, bigtiff_single_pixel(42)).unwrap();
    let source = RasterSource::open(&path).unwrap();
    assert!(source.info().bigtiff);
    let mut pixel = [0u8; 1];
    let mut destination = unsafe {
        RasterMut::from_raw(
            pixel.as_mut_ptr(),
            pixel.len(),
            1,
            1,
            1,
            1,
            1,
            1,
            DataType::U8,
        )
        .unwrap()
    };
    source.read_host(0, [0, 0, 1, 1], &mut destination).unwrap();
    assert_eq!(pixel, [42]);
    drop(source);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn padded_direct_rows_are_read_in_fixed_iovec_batches() {
    let height = 2053usize;
    let pixels = (0..height).map(|row| (row % 251) as u8).collect::<Vec<_>>();
    let path = temporary_path("fixed-iovec-batches");
    std::fs::write(&path, classic_u8_strip(&pixels, 1, height as u32)).unwrap();
    let source = RasterSource::open(&path).unwrap();
    let mut padded = vec![0xa5u8; (height - 1) * 2 + 1];
    let mut destination = unsafe {
        RasterMut::from_raw(
            padded.as_mut_ptr(),
            padded.len(),
            1,
            height,
            1,
            2,
            1,
            1,
            DataType::U8,
        )
        .unwrap()
    };
    source
        .read_host(0, [0, 0, 1, height], &mut destination)
        .unwrap();
    for (row, expected) in pixels.into_iter().enumerate() {
        assert_eq!(padded[row * 2], expected);
        if row + 1 != height {
            assert_eq!(padded[row * 2 + 1], 0xa5);
        }
    }
    drop(source);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn reads_windows_across_tiles_and_planar_separate_strips() {
    let tiled = temporary_path("tiled");
    std::fs::write(&tiled, classic_u8_tiled()).unwrap();
    let source = RasterSource::open(&tiled).unwrap();
    let plan = source.plan_read_json(0, [1, 1, 3, 2]).unwrap();
    assert!(plan.contains("\"storage_layout\":\"tiles\""));
    assert!(plan.contains("\"selected_chunks\":4"));
    assert!(plan.contains("\"selected_bytes\":16"));
    let mut tiled_pixels = [0u8; 6];
    let mut destination = unsafe {
        RasterMut::from_raw(
            tiled_pixels.as_mut_ptr(),
            tiled_pixels.len(),
            3,
            2,
            1,
            3,
            1,
            1,
            DataType::U8,
        )
        .unwrap()
    };
    source.read_host(0, [1, 1, 3, 2], &mut destination).unwrap();
    assert_eq!(tiled_pixels, [6, 7, 8, 10, 11, 12]);
    let full_plan = source.plan_read_json(0, [0, 0, 4, 3]).unwrap();
    #[cfg(target_os = "linux")]
    {
        assert!(full_plan.contains("\"io_strategy\":\"direct-preadv-scatter\""));
        assert!(full_plan.contains("\"temporary_bytes\":0"));
    }
    let mut full_pixels = [0u8; 12];
    let mut full_destination = unsafe {
        RasterMut::from_raw(
            full_pixels.as_mut_ptr(),
            full_pixels.len(),
            4,
            3,
            1,
            4,
            1,
            1,
            DataType::U8,
        )
        .unwrap()
    };
    source
        .read_host(0, [0, 0, 4, 3], &mut full_destination)
        .unwrap();
    assert_eq!(full_pixels, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    drop(source);
    std::fs::remove_file(tiled).unwrap();

    let planar = temporary_path("planar");
    std::fs::write(&planar, classic_u8_planar_separate()).unwrap();
    let source = RasterSource::open(&planar).unwrap();
    assert_eq!(source.info().images[0].planar_configuration, 2);
    let mut planar_pixels = [0u8; 8];
    let mut destination = unsafe {
        RasterMut::from_raw(
            planar_pixels.as_mut_ptr(),
            planar_pixels.len(),
            2,
            2,
            2,
            4,
            2,
            1,
            DataType::U8,
        )
        .unwrap()
    };
    source.read_host(0, [0, 0, 2, 2], &mut destination).unwrap();
    assert_eq!(planar_pixels, [1, 10, 2, 20, 3, 30, 4, 40]);
    drop(source);
    std::fs::remove_file(planar).unwrap();
}

#[test]
fn bounded_chunk_cache_reuses_roi_tiles_and_reports_memory() {
    let tiled = temporary_path("cached-tiled");
    std::fs::write(&tiled, classic_u8_tiled()).unwrap();
    let source = RasterSource::open_with_cache_capacity(&tiled, 16).unwrap();
    assert!(source
        .explain_json()
        .contains("\"chunk_cache\":{\"capacity_bytes\":16,\"resident_bytes\":0"));

    for _ in 0..2 {
        let mut pixels = [0u8; 2];
        let mut destination = unsafe {
            RasterMut::from_raw(
                pixels.as_mut_ptr(),
                pixels.len(),
                2,
                1,
                1,
                2,
                1,
                1,
                DataType::U8,
            )
            .unwrap()
        };
        source.read_host(0, [1, 1, 2, 1], &mut destination).unwrap();
        assert_eq!(pixels, [6, 7]);
    }

    let explanation = source.explain_json();
    assert!(explanation.contains("\"resident_bytes\":8"));
    assert!(explanation.contains("\"entries\":2"));
    assert!(explanation.contains("\"hits\":2"));
    assert!(explanation.contains("\"misses\":2"));
    let plan = source.plan_read_json(0, [1, 1, 2, 1]).unwrap();
    assert!(plan.contains("\"io_strategy\":\"bounded-chunk-cache\""));
    assert!(plan.contains("\"cached_selected_chunks\":2"));
    assert!(plan.contains("\"temporary_bytes\":0"));
    drop(source);
    std::fs::remove_file(tiled).unwrap();
}

#[test]
fn mixed_cache_and_row_staging_accounts_simultaneous_bytes_and_cache_peak() {
    for (label, counts, temporary_bytes, working_bytes) in [
        ("cache-then-row", [8, 16, 8, 8], 8, 12),
        ("row-then-cache", [16, 8, 8, 8], 10, 10),
    ] {
        let path = temporary_path(label);
        std::fs::write(&path, classic_i16_tiled(counts)).unwrap();
        let source = RasterSource::open_with_cache_capacity(&path, 8).unwrap();
        // A one-band positive-strided destination prevents the second, full
        // tile from bypassing materialization through the direct BIP route.
        let mut pixels = [i16::MIN; 16];
        let mut destination = unsafe {
            NativeRasterMut::from_raw(
                pixels.as_mut_ptr().cast(),
                std::mem::size_of_val(&pixels),
                3,
                2,
                1,
                16,
                4,
                2,
                NativeSampleType::I16,
            )
            .unwrap()
        };
        let plan = source
            .plan_read_native_into(0, Window::new(1, 0, 3, 2).unwrap(), &destination)
            .unwrap();
        assert_eq!(plan.io_strategy(), IoStrategy::BoundedCacheAndRowStaging);
        assert_eq!(plan.temporary_bytes(), temporary_bytes);
        assert_eq!(plan.chunk_cache_resident_bytes(), 0);
        assert_eq!(plan.chunk_cache_high_water_bytes(), 8);
        assert_eq!(plan.working_memory_high_water_bytes(), working_bytes);
        let json = source
            .plan_read_json_native_into(0, Window::new(1, 0, 3, 2).unwrap(), &destination)
            .unwrap();
        assert!(json.contains(&format!("\"temporary_bytes\":{temporary_bytes}")));
        assert!(json.contains("\"chunk_cache_high_water_bytes\":8"));
        assert!(json.contains(&format!(
            "\"working_memory_high_water_bytes\":{working_bytes}"
        )));
        source
            .read_native_host(0, [1, 0, 3, 2], &mut destination)
            .unwrap();
        assert_eq!(
            [pixels[0], pixels[2], pixels[4], pixels[8], pixels[10], pixels[12]],
            [2, 3, 4, 6, 7, 8]
        );
        assert!(source.explain_json().contains("\"resident_bytes\":8"));
        std::fs::remove_file(path).unwrap();
    }

    let path = temporary_path("ordered-cache-eviction-peak");
    std::fs::write(&path, classic_u8_tiled()).unwrap();
    let source = RasterSource::open_with_cache_capacity(&path, 8).unwrap();
    let mut pixels = [u8::MAX; 24];
    let mut destination = unsafe {
        NativeRasterMut::from_raw(
            pixels.as_mut_ptr().cast(),
            pixels.len(),
            4,
            3,
            1,
            8,
            2,
            1,
            NativeSampleType::U8,
        )
        .unwrap()
    };
    let plan = source
        .plan_read_native_into(0, Window::new(0, 0, 4, 3).unwrap(), &destination)
        .unwrap();
    // The third four-byte miss coexists with eight retained bytes until the
    // LRU insertion evicts one entry. The transient and retained peaks remain
    // separate even though their exact concurrent sum reaches twelve.
    assert_eq!(plan.io_strategy(), IoStrategy::BoundedChunkCache);
    assert_eq!(plan.temporary_bytes(), 4);
    assert_eq!(plan.chunk_cache_high_water_bytes(), 8);
    assert_eq!(plan.working_memory_high_water_bytes(), 12);
    source
        .read_native_host(0, [0, 0, 4, 3], &mut destination)
        .unwrap();
    assert_eq!(
        [
            pixels[0], pixels[2], pixels[4], pixels[6], pixels[8], pixels[10], pixels[12],
            pixels[14], pixels[16], pixels[18], pixels[20], pixels[22]
        ],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    );
    let explanation = source.explain_json();
    assert!(explanation.contains("\"resident_bytes\":8"));
    assert!(explanation.contains("\"evictions\":2"));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn reads_float32_into_a_positive_strided_destination() {
    let path = temporary_path("float32");
    std::fs::write(&path, classic_f32_strip(&[1.25, -2.5, 3.75, 4.5], 2, 2)).unwrap();
    let source = RasterSource::open(&path).unwrap();
    assert_eq!(source.info().images[0].dtype, Some(DataType::F32));
    let mut pixels = [99.0f32; 12];
    let mut destination = unsafe {
        RasterMut::from_raw(
            pixels.as_mut_ptr().cast(),
            pixels.len() * 4,
            2,
            2,
            1,
            24,
            8,
            4,
            DataType::F32,
        )
        .unwrap()
    };
    source.read_host(0, [0, 0, 2, 2], &mut destination).unwrap();
    assert_eq!(pixels[0], 1.25);
    assert_eq!(pixels[2], -2.5);
    assert_eq!(pixels[6], 3.75);
    assert_eq!(pixels[8], 4.5);
    assert_eq!(pixels[1], 99.0);
    drop(source);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn reads_every_native_sample_type_in_both_byte_orders_without_widening() {
    struct Case {
        label: &'static str,
        sample_type: NativeSampleType,
        bits: u16,
        format: u16,
        values: [u64; 4],
        legacy_dtype: Option<DataType>,
    }
    let cases = [
        Case {
            label: "u8",
            sample_type: NativeSampleType::U8,
            bits: 8,
            format: 1,
            values: [0, 1, 127, 255],
            legacy_dtype: Some(DataType::U8),
        },
        Case {
            label: "u16",
            sample_type: NativeSampleType::U16,
            bits: 16,
            format: 1,
            values: [0, 1, 0x1234, 0xffff],
            legacy_dtype: Some(DataType::U16),
        },
        Case {
            label: "i16",
            sample_type: NativeSampleType::I16,
            bits: 16,
            format: 2,
            values: [0, 1, (-1234i16 as u16) as u64, i16::MIN as u16 as u64],
            legacy_dtype: None,
        },
        Case {
            label: "i32",
            sample_type: NativeSampleType::I32,
            bits: 32,
            format: 2,
            values: [
                0,
                1,
                (-123_456_789i32 as u32) as u64,
                i32::MIN as u32 as u64,
            ],
            legacy_dtype: None,
        },
        Case {
            label: "f32",
            sample_type: NativeSampleType::F32,
            bits: 32,
            format: 3,
            values: [
                0.0f32.to_bits() as u64,
                (-0.0f32).to_bits() as u64,
                1.25f32.to_bits() as u64,
                f32::from_bits(0x7fc0_1234).to_bits() as u64,
            ],
            legacy_dtype: Some(DataType::F32),
        },
        Case {
            label: "f64",
            sample_type: NativeSampleType::F64,
            bits: 64,
            format: 3,
            values: [
                0.0f64.to_bits(),
                (-0.0f64).to_bits(),
                1.25f64.to_bits(),
                f64::from_bits(0x7ff8_0000_0000_1234).to_bits(),
            ],
            legacy_dtype: None,
        },
    ];

    for case in cases {
        for (endian_label, endian) in [("little", TestEndian::Little), ("big", TestEndian::Big)] {
            let path = temporary_path(&format!("native-{}-{endian_label}", case.label));
            std::fs::write(
                &path,
                classic_native_strip(endian, case.bits, case.format, 2, 2, &case.values),
            )
            .unwrap();
            let source = RasterSource::open(&path).unwrap();
            let image = &source.info().images[0];
            assert_eq!(image.sample_type, Some(case.sample_type));
            assert_eq!(image.dtype, case.legacy_dtype);
            let plan = source.plan_read_json(0, [0, 0, 2, 2]).unwrap();
            assert!(plan.contains(&format!("\"sample_type\":\"{}\"", case.sample_type.name())));
            assert!(plan.contains(&format!(
                "\"decoded_bytes\":{}",
                4 * case.sample_type.size()
            )));
            let source_is_native_endian = matches!(
                (endian, cfg!(target_endian = "little")),
                (TestEndian::Little, true) | (TestEndian::Big, false)
            ) || case.sample_type == NativeSampleType::U8;
            if !source_is_native_endian {
                assert!(plan.contains("\"io_strategy\":\"bounded-row-staging\""));
                assert!(plan.contains("\"destination_layout_assumption\":\"packed-interleaved\""));
                assert!(plan.contains("\"conversions\":[\"endian\"]"));
                assert!(plan.contains(&format!(
                    "\"temporary_bytes\":{}",
                    2 * case.sample_type.size()
                )));
            }

            let mut storage = [0xa5a5_a5a5_a5a5_a5a5u64; 12];
            let extent = std::mem::size_of_val(&storage);
            let element = case.sample_type.size();
            let mut destination = unsafe {
                NativeRasterMut::from_raw(
                    storage.as_mut_ptr().cast(),
                    extent,
                    2,
                    2,
                    1,
                    6 * element,
                    2 * element,
                    element,
                    case.sample_type,
                )
                .unwrap()
            };
            source
                .read_native_host(0, [0, 0, 2, 2], &mut destination)
                .unwrap();
            let storage_bytes =
                unsafe { std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), extent) };
            for (index, output_offset) in [0, 2 * element, 6 * element, 8 * element]
                .into_iter()
                .enumerate()
            {
                assert_eq!(
                    &storage_bytes[output_offset..output_offset + element],
                    native_scalar(case.values[index], element),
                    "{} {endian_label} sample {index}",
                    case.label
                );
            }
            assert_eq!(storage_bytes[element], 0xa5);
            drop(source);
            std::fs::remove_file(path).unwrap();
        }
    }
}

#[test]
fn reads_signed_tiled_and_planar_separate_native_rasters() {
    let tiled = temporary_path("native-i16-tiled");
    std::fs::write(&tiled, classic_i16_tiled([8; 4])).unwrap();
    let source = RasterSource::open(&tiled).unwrap();
    assert_eq!(
        source.info().images[0].sample_type,
        Some(NativeSampleType::I16)
    );
    assert!(source
        .plan_read_json(0, [1, 1, 3, 2])
        .unwrap()
        .contains("\"temporary_bytes\":2"));
    let mut tiled_pixels = [0i16; 6];
    let mut destination = unsafe {
        NativeRasterMut::from_raw(
            tiled_pixels.as_mut_ptr().cast(),
            std::mem::size_of_val(&tiled_pixels),
            3,
            2,
            1,
            6,
            2,
            2,
            NativeSampleType::I16,
        )
        .unwrap()
    };
    source
        .read_native_host(0, [1, 1, 3, 2], &mut destination)
        .unwrap();
    assert_eq!(tiled_pixels, [6, 7, 8, 10, 11, 12]);
    drop(source);
    std::fs::remove_file(tiled).unwrap();

    let planar = temporary_path("native-i32-planar");
    std::fs::write(&planar, classic_i32_planar_separate()).unwrap();
    let source = RasterSource::open(&planar).unwrap();
    assert_eq!(source.info().images[0].planar_configuration, 2);
    let mut planar_pixels = [99i32; 8];
    let mut destination = unsafe {
        NativeRasterMut::from_raw(
            planar_pixels.as_mut_ptr().cast(),
            std::mem::size_of_val(&planar_pixels),
            2,
            2,
            2,
            16,
            8,
            4,
            NativeSampleType::I32,
        )
        .unwrap()
    };
    source
        .read_native_host(0, [0, 0, 2, 2], &mut destination)
        .unwrap();
    assert_eq!(planar_pixels, [-1, 10, 2, -20, -3, 30, 4, -40]);
    drop(source);
    std::fs::remove_file(planar).unwrap();
}

#[test]
fn reads_big_endian_samples_and_inspects_unsupported_bit_depths() {
    let big_endian = temporary_path("big-endian");
    std::fs::write(&big_endian, classic_be_u16_strip(&[0x1234, 0xabcd])).unwrap();
    let source = RasterSource::open(&big_endian).unwrap();
    assert_eq!(source.info().byte_order, "big");
    assert_eq!(source.dataset_info().byte_order(), ByteOrder::Big);
    let mut pixels = [0u16; 2];
    let mut destination = RasterViewMut::bip(&mut pixels, 2, 1, 1).unwrap();
    let typed_plan = source
        .plan_read(0, Window::new(0, 0, 2, 1).unwrap(), &destination)
        .unwrap();
    assert_eq!(typed_plan.conversions(), &[Conversion::Endian]);
    source
        .read_into(0, Window::new(0, 0, 2, 1).unwrap(), &mut destination)
        .unwrap();
    assert_eq!(pixels, [0x1234, 0xabcd]);
    drop(source);
    std::fs::remove_file(big_endian).unwrap();

    let one_bit = temporary_path("one-bit");
    let mut bytes = classic_u8_strip(&[0b1010_0101], 8, 1);
    let bits_per_sample_value = 8 + 2 + 2 * 12 + 8;
    bytes[bits_per_sample_value..bits_per_sample_value + 2].copy_from_slice(&1u16.to_le_bytes());
    std::fs::write(&one_bit, bytes).unwrap();
    let source = RasterSource::open(&one_bit).unwrap();
    assert_eq!(source.info().images[0].dtype, None);
    let typed_image = source.dataset_info().image(0).unwrap();
    assert_eq!(typed_image.sample_type(), SampleType::Unsupported);
    assert_eq!(typed_image.bits_per_sample(), &[1]);
    assert_eq!(typed_image.host_read_status(), SupportStatus::Unsupported);
    let typed_plan = source
        .plan_read_default(0, Window::new(0, 0, 8, 1).unwrap())
        .unwrap();
    assert_eq!(typed_plan.status(), PlanStatus::Unsupported);
    assert!(typed_plan.unsupported_reason().is_some());
    assert!(source.explain_json().contains("\"dtype\":\"uint1\""));
    let mut unsupported_pixels = [0u16; 8];
    let mut destination = unsafe {
        RasterMut::from_raw(
            unsupported_pixels.as_mut_ptr().cast(),
            unsupported_pixels.len() * 2,
            8,
            1,
            1,
            16,
            2,
            2,
            DataType::U16,
        )
        .unwrap()
    };
    assert!(source.read_host(0, [0, 0, 8, 1], &mut destination).is_err());
    drop(source);
    std::fs::remove_file(one_bit).unwrap();
}

#[test]
fn destination_views_drive_layout_conversion_and_native_route_plans() {
    let path = temporary_path("destination-aware-plans");
    std::fs::write(&path, classic_rgb_strip_with_gdal_metadata(None)).unwrap();
    let dataset = Dataset::open(&path).unwrap();
    let window = Window::new(0, 0, 2, 2).unwrap();

    let mut bip_storage = [0xa5u8; 16];
    let mut bip = unsafe { RasterViewMut::pitched_bip(&mut bip_storage, 2, 2, 3, 8) }.unwrap();
    let plan = dataset.plan_read(0, window, &bip).unwrap();
    assert_eq!(plan.destination_layout(), LayoutClass::Bip);
    assert_eq!(plan.destination_layout_detail(), Layout::PitchedBip);
    assert!(plan.conversions().is_empty());
    assert_eq!(
        plan.io_strategy(),
        if cfg!(target_os = "linux") {
            IoStrategy::DirectPreadvScatter
        } else {
            IoStrategy::BoundedRowStaging
        }
    );
    dataset.read_into(0, window, &mut bip).unwrap();
    assert_eq!(&bip_storage[..6], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(&bip_storage[8..14], &[7, 8, 9, 10, 11, 12]);
    assert_eq!(bip_storage[6], 0xa5);

    let mut bil_storage = [0u8; 20];
    let bil = unsafe { RasterViewMut::pitched_bil(&mut bil_storage, 2, 2, 3, 3, 10) }.unwrap();
    let plan = dataset.plan_read(0, window, &bil).unwrap();
    assert_eq!(plan.destination_layout(), LayoutClass::Bil);
    assert_eq!(plan.destination_layout_detail(), Layout::PitchedBil);
    assert_eq!(plan.conversions(), &[Conversion::Layout]);
    assert_eq!(plan.io_strategy(), IoStrategy::BoundedRowStaging);

    let mut bsq_storage = [0u8; 20];
    let bsq = unsafe { RasterViewMut::pitched_bsq(&mut bsq_storage, 2, 2, 3, 3, 7) }.unwrap();
    let plan = dataset.plan_read(0, window, &bsq).unwrap();
    assert_eq!(plan.destination_layout(), LayoutClass::Bsq);
    assert_eq!(plan.destination_layout_detail(), Layout::PitchedBsq);
    assert_eq!(plan.conversions(), &[Conversion::Layout]);

    let mut strided_storage = [0u8; 28];
    let strided = unsafe { RasterViewMut::new(&mut strided_storage, 2, 2, 3, 20, 4, 1) }.unwrap();
    let plan = dataset.plan_read(0, window, &strided).unwrap();
    assert_eq!(plan.destination_layout(), LayoutClass::GeneralStrided);
    assert_eq!(plan.destination_layout_detail(), Layout::GeneralStrided);
    assert_eq!(plan.conversions(), &[Conversion::Layout]);
    let json = dataset.plan_read_json(0, window, &strided).unwrap();
    assert!(json.contains("\"destination_layout_assumption\":\"strided\""));
    assert!(json.contains("\"conversions\":[\"layout\"]"));
    assert!(json.contains(&format!(
        "\"chunk_cache_high_water_bytes\":{}",
        plan.chunk_cache_high_water_bytes()
    )));

    drop(dataset);
    std::fs::remove_file(path).unwrap();
}
