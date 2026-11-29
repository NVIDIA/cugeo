// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::temp_file::temporary_path;
use crate::common::tiff_builder::classic_u8_strip;
use crate::fixtures::{
    bigtiff_u8_rpc_strip, classic_base_nodata_and_overview_without_nodata, classic_be_u8_rpc_strip,
    classic_rgb_strip_with_gdal_metadata, classic_u8_rpc_strip, classic_u8_strip_with_gdal_nodata,
    classic_u8_strip_with_wrong_type_gdal_nodata_tag,
};
use cugeo_raster::io::{
    Backend, BlockLayout, ByteOrder, ColorInterpretation, Compression, ContainerFormat, CrsKind,
    ImageRole, IoStrategy, MetadataValue, PixelInterpretation, PlanStatus, PlanarConfiguration,
    SampleFormat, SampleType, SupportStatus,
};
use cugeo_raster::{
    DataType, Dataset, NativeSampleType, RasterMut, RasterSource, RasterViewMut, Window,
};

#[test]
fn inspects_geotiff_metadata_and_reads_a_native_window() {
    let source = RasterSource::open("tests/data/sentinel2_bgr_10m_1001x1001.tif").unwrap();
    let info = source.info();
    assert_eq!(info.images.len(), 1);
    assert_eq!(
        (
            info.images[0].width,
            info.images[0].height,
            info.images[0].bands,
            info.images[0].dtype,
        ),
        (1001, 1001, 3, Some(DataType::U16))
    );
    assert_eq!(
        info.transform,
        Some([590520.0, 10.0, 0.0, 5790630.0, 0.0, -10.0])
    );
    assert_eq!(info.area_or_point, Some("Area"));
    assert_eq!(info.epsg, Some(32631));

    let mut pixels = [0u16; 18];
    let mut destination = unsafe {
        RasterMut::from_raw(
            pixels.as_mut_ptr().cast(),
            pixels.len() * 2,
            3,
            2,
            3,
            18,
            6,
            2,
            DataType::U16,
        )
        .unwrap()
    };
    source
        .read_host(0, [10, 20, 3, 2], &mut destination)
        .unwrap();
    assert_eq!(
        pixels,
        [
            809, 555, 335, 816, 554, 329, 815, 556, 341, 803, 555, 330, 801, 550, 331, 791, 543,
            333,
        ]
    );
}

#[test]
fn typed_dataset_metadata_and_plan_are_the_diagnostic_authority() {
    let dataset = Dataset::open("tests/data/sentinel2_bgr_10m_1001x1001.tif").unwrap();
    let info = dataset.info();
    assert_eq!(info.container(), ContainerFormat::ClassicTiff);
    assert_eq!(info.byte_order(), ByteOrder::Little);
    assert_eq!(info.images().len(), 1);
    assert!(info.overview_image_indices().is_empty());
    assert!(info.mask_image_indices().is_empty());
    assert!(!info.geo_key_directory().is_empty());
    assert_eq!(
        info.geo_double_params(),
        dataset
            .as_raster_source()
            .info()
            .geo_double_params
            .as_slice()
    );

    let image = dataset.image_info(0).unwrap();
    assert_eq!(image.role(), ImageRole::Base);
    assert_eq!(
        (image.width(), image.height(), image.bands()),
        (1001, 1001, 3)
    );
    assert_eq!(image.sample_type(), SampleType::U16);
    assert_eq!(image.native_sample_type(), Some(NativeSampleType::U16));
    assert_eq!(image.legacy_dtype(), Some(DataType::U16));
    assert_eq!(image.bits_per_sample(), &[16, 16, 16]);
    assert_eq!(
        image.sample_formats(),
        &[
            SampleFormat::UnsignedInteger,
            SampleFormat::UnsignedInteger,
            SampleFormat::UnsignedInteger,
        ]
    );
    assert_eq!(image.raw_sample_formats(), &[1, 1, 1]);
    assert_eq!(image.compression(), Compression::None);
    assert_eq!(image.raw_compression(), 1);
    assert_eq!(
        image.planar_configuration(),
        PlanarConfiguration::Contiguous
    );
    assert_eq!(image.block_layout(), BlockLayout::Strips);
    assert_eq!(image.host_read_status(), SupportStatus::Supported);
    assert_eq!(image.chunks().count(), image.chunk_offsets().len());
    let bands = image.band_infos().collect::<Vec<_>>();
    assert_eq!(bands.len(), 3);
    assert_eq!(bands[0].index(), 0);
    assert_eq!(bands[0].bits_per_sample(), 16);
    assert_eq!(bands[0].sample_format(), SampleFormat::UnsignedInteger);
    assert_eq!(bands[0].color_interpretation(), ColorInterpretation::Gray);
    assert_eq!(
        bands[1].color_interpretation(),
        ColorInterpretation::Undefined
    );
    assert_eq!(bands[1].extra_sample(), Some(0));
    assert_eq!(bands[0].nodata(), None);
    assert_eq!(bands[0].scale(), None);
    assert_eq!(bands[0].scale_metadata(), MetadataValue::Absent);
    assert_eq!(bands[0].offset(), None);
    assert_eq!(bands[0].offset_metadata(), MetadataValue::Absent);

    let georeference = dataset.georeference();
    assert_eq!(
        georeference.transform(),
        Some([590520.0, 10.0, 0.0, 5790630.0, 0.0, -10.0])
    );
    assert_eq!(
        georeference.pixel_interpretation(),
        PixelInterpretation::Area
    );
    let crs = georeference.crs().unwrap();
    assert_eq!(crs.kind(), CrsKind::ProjectedEpsg);
    assert_eq!(crs.epsg(), Some(32631));
    assert!(!georeference.has_rpc());

    let window = Window::new(10, 20, 3, 2).unwrap();
    let mut plan_storage = [0u16; 18];
    let plan_destination = RasterViewMut::bip(&mut plan_storage, 3, 2, 3).unwrap();
    let plan = dataset.plan_read(0, window, &plan_destination).unwrap();
    assert_eq!(plan.backend(), Backend::NativeTiff);
    assert_eq!(plan.status(), PlanStatus::Executable);
    assert_eq!(plan.window(), window);
    assert_eq!(plan.sample_type(), SampleType::U16);
    assert_eq!(plan.storage_layout(), BlockLayout::Strips);
    assert_eq!(plan.compression(), Compression::None);
    assert_eq!(plan.io_strategy(), IoStrategy::BoundedRowStaging);
    assert!(plan.conversions().is_empty());
    assert!(plan.unsupported_reason().is_none());

    let json = dataset
        .plan_read_json(0, window, &plan_destination)
        .unwrap();
    assert!(json.contains(&format!("\"selected_bytes\":{}", plan.selected_bytes())));
    assert!(json.contains(&format!(
        "\"decoded_bytes\":{}",
        plan.decoded_bytes().unwrap()
    )));
    assert!(json.contains(&format!("\"temporary_bytes\":{}", plan.temporary_bytes())));
    assert!(json.contains("\"destination_layout\":\"bip\""));
    assert!(json.contains("\"conversions\":[]"));

    let owned_info = info.clone();
    drop(dataset);
    assert_eq!(owned_info.images()[0].bits_per_sample(), &[16, 16, 16]);
    assert_eq!(owned_info.georeference().crs().unwrap().epsg(), Some(32631));
}

#[test]
fn parses_geotiff_rpc00b_metadata_and_rejects_the_wrong_tag_count() {
    let path = temporary_path("rpc");
    std::fs::write(&path, classic_u8_rpc_strip(7)).unwrap();
    let source = RasterSource::open(&path).unwrap();
    assert!(source.dataset_info().georeference().has_rpc());
    assert_eq!(
        source
            .dataset_info()
            .georeference()
            .rpc_coefficients()
            .unwrap()
            .len(),
        92
    );
    let rpc = source.info().rpc.as_ref().unwrap();
    let (sample, line) = rpc
        .model()
        .unwrap()
        .ground_to_pixel(10.05, 20.1, 350.0)
        .unwrap();
    assert!((sample - 100.5).abs() < 1e-10);
    assert!((line - 140.5).abs() < 1e-10);
    let explanation = source.explain_json();
    assert!(explanation.contains("\"convention\":\"RPC00B\""));
    assert!(explanation.contains("\"pixel_reference\":\"center\""));
    drop(source);
    std::fs::remove_file(&path).unwrap();

    let invalid = temporary_path("rpc-wrong-count");
    let mut bytes = classic_u8_rpc_strip(7);
    let rpc_count_offset = 8 + 2 + 10 * 12 + 4;
    bytes[rpc_count_offset..rpc_count_offset + 4].copy_from_slice(&91u32.to_le_bytes());
    std::fs::write(&invalid, bytes).unwrap();
    assert!(RasterSource::open(&invalid).is_err());
    std::fs::remove_file(invalid).unwrap();

    let invalid = temporary_path("rpc-wrong-type");
    let mut bytes = classic_u8_rpc_strip(7);
    let rpc_type_offset = 8 + 2 + 10 * 12 + 2;
    bytes[rpc_type_offset..rpc_type_offset + 2].copy_from_slice(&11u16.to_le_bytes());
    std::fs::write(&invalid, bytes).unwrap();
    assert!(RasterSource::open(&invalid).is_err());
    std::fs::remove_file(invalid).unwrap();
}

#[test]
fn parses_rpc00b_from_big_endian_classic_tiff_and_little_endian_bigtiff() {
    for (label, bytes, expected_order, expected_bigtiff) in [
        ("rpc-big-endian", classic_be_u8_rpc_strip(9), "big", false),
        ("rpc-bigtiff", bigtiff_u8_rpc_strip(11), "little", true),
    ] {
        let path = temporary_path(label);
        std::fs::write(&path, bytes).unwrap();
        let source = RasterSource::open(&path).unwrap();
        assert_eq!(source.info().byte_order, expected_order);
        assert_eq!(source.info().bigtiff, expected_bigtiff);
        let (sample, line) = source
            .info()
            .rpc
            .as_ref()
            .unwrap()
            .model()
            .unwrap()
            .ground_to_pixel(10.05, 20.1, 350.0)
            .unwrap();
        assert!((sample - 100.5).abs() < 1e-10);
        assert!((line - 140.5).abs() < 1e-10);
        drop(source);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn gdal_nodata_preserves_canonical_numbers_and_rejects_malformed_text() {
    let valid = temporary_path("gdal-nodata-valid");
    std::fs::write(&valid, classic_u8_strip_with_gdal_nodata(b"-99.5\0")).unwrap();
    let source = RasterSource::open(&valid).unwrap();
    assert_eq!(source.info().nodata, Some(-99.5));
    assert_eq!(
        source
            .dataset_info()
            .image(0)
            .unwrap()
            .band_info(0)
            .unwrap()
            .nodata(),
        Some(-99.5)
    );
    drop(source);
    std::fs::remove_file(valid).unwrap();

    for (label, text) in [
        ("nan-upper", b"NaN \0".as_slice()),
        ("nan-lower", b"nan \0"),
    ] {
        let path = temporary_path(&format!("gdal-nodata-{label}"));
        std::fs::write(&path, classic_u8_strip_with_gdal_nodata(text)).unwrap();
        let source = RasterSource::open(&path).unwrap();
        assert!(source.info().nodata.unwrap().is_nan());
        assert!(source
            .dataset_info()
            .image(0)
            .unwrap()
            .band_info(0)
            .unwrap()
            .nodata()
            .unwrap()
            .is_nan());
        drop(source);
        std::fs::remove_file(path).unwrap();
    }

    for (text, expected) in [
        (b"inf \0".as_slice(), f64::INFINITY),
        (b"+inf\0".as_slice(), f64::INFINITY),
        (b"-inf\0".as_slice(), f64::NEG_INFINITY),
    ] {
        let path = temporary_path("gdal-nodata-infinity");
        std::fs::write(&path, classic_u8_strip_with_gdal_nodata(text)).unwrap();
        let source = RasterSource::open(&path).unwrap();
        assert_eq!(source.info().nodata, Some(expected));
        assert_eq!(
            source
                .dataset_info()
                .image(0)
                .unwrap()
                .band_info(0)
                .unwrap()
                .nodata(),
            Some(expected)
        );
        drop(source);
        std::fs::remove_file(path).unwrap();
    }

    for (label, text) in [
        ("empty", b"\0\0\0\0\0".as_slice()),
        ("malformed", b"bogus\0".as_slice()),
        ("multiple", b"1\0 2\0".as_slice()),
        ("overflow", b"1e400\0".as_slice()),
        ("utf8", b"\xffbad\0".as_slice()),
    ] {
        let path = temporary_path(&format!("gdal-nodata-{label}"));
        std::fs::write(&path, classic_u8_strip_with_gdal_nodata(text)).unwrap();
        let error = match RasterSource::open(&path) {
            Ok(_) => panic!("{label}: malformed GDAL_NODATA was accepted"),
            Err(error) => error,
        };
        assert!(
            matches!(error, cugeo_raster::Error::Io(_)),
            "{label}: {error}"
        );
        std::fs::remove_file(path).unwrap();
    }

    let wrong_type = temporary_path("gdal-nodata-wrong-type");
    std::fs::write(
        &wrong_type,
        classic_u8_strip_with_wrong_type_gdal_nodata_tag(),
    )
    .unwrap();
    let error = match RasterSource::open(&wrong_type) {
        Ok(_) => panic!("non-ASCII GDAL_NODATA tag type was accepted"),
        Err(error) => error,
    };
    assert!(matches!(error, cugeo_raster::Error::Io(_)));
    std::fs::remove_file(wrong_type).unwrap();
}

#[test]
fn gdal_scale_offset_metadata_distinguishes_present_absent_and_unsupported() {
    let present = b"<GDALMetadata><Item name=\"SCALE\" sample=\"0\" role=\"scale\">0.5</Item><Item name=\"OFFSET\" sample=\"1\" role=\"offset\">-2</Item></GDALMetadata>\0";
    let path = temporary_path("gdal-scale-offset-present");
    std::fs::write(&path, classic_rgb_strip_with_gdal_metadata(Some(present))).unwrap();
    let source = RasterSource::open(&path).unwrap();
    let image = source.dataset_info().image(0).unwrap();
    assert_eq!(
        image.band_info(0).unwrap().scale_metadata(),
        MetadataValue::Present(0.5)
    );
    assert_eq!(
        image.band_info(0).unwrap().offset_metadata(),
        MetadataValue::Absent
    );
    assert_eq!(image.band_info(1).unwrap().offset(), Some(-2.0));
    assert_eq!(
        image.band_info(2).unwrap().scale_metadata(),
        MetadataValue::Absent
    );
    drop(source);
    std::fs::remove_file(path).unwrap();

    let unsupported =
        b"<GDALMetadata><Item name=\"SCALE\" role=\"scale\">2</Item></GDALMetadata>\0";
    let path = temporary_path("gdal-scale-offset-unsupported");
    std::fs::write(
        &path,
        classic_rgb_strip_with_gdal_metadata(Some(unsupported)),
    )
    .unwrap();
    let source = RasterSource::open(&path).unwrap();
    for band in source.dataset_info().image(0).unwrap().band_infos() {
        assert_eq!(band.scale(), None);
        assert_eq!(band.scale_metadata(), MetadataValue::Unsupported);
        assert_eq!(band.offset_metadata(), MetadataValue::Absent);
    }
    drop(source);
    std::fs::remove_file(path).unwrap();

    let malformed = b"<GDALMetadata><Item name=\"SCALE\" sample=\"0\" role=\"scale\">bogus</Item></GDALMetadata>\0";
    let path = temporary_path("gdal-scale-offset-malformed");
    std::fs::write(&path, classic_rgb_strip_with_gdal_metadata(Some(malformed))).unwrap();
    let error = match RasterSource::open(&path) {
        Ok(_) => panic!("malformed GDAL scale metadata was accepted"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("GDAL_METADATA"));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn nodata_is_associated_only_with_the_declaring_image_directory() {
    let path = temporary_path("per-ifd-nodata");
    std::fs::write(&path, classic_base_nodata_and_overview_without_nodata()).unwrap();
    let source = RasterSource::open(&path).unwrap();
    let info = source.dataset_info();
    assert_eq!(info.images().len(), 2);
    assert_eq!(info.images()[0].role(), ImageRole::Base);
    assert_eq!(info.images()[1].role(), ImageRole::Overview);
    assert_eq!(info.images()[0].band_info(0).unwrap().nodata(), Some(7.0));
    assert_eq!(info.images()[1].band_info(0).unwrap().nodata(), None);
    assert_eq!(info.georeference().nodata(), Some(7.0));
    drop(source);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn transparency_mask_photometric_is_not_reported_as_gray() {
    let path = temporary_path("mask-photometric");
    let mut bytes = classic_u8_strip(&[1], 1, 1);
    let photometric_value = 8 + 2 + 4 * 12 + 8;
    bytes[photometric_value..photometric_value + 2].copy_from_slice(&4u16.to_le_bytes());
    std::fs::write(&path, bytes).unwrap();
    let source = RasterSource::open(&path).unwrap();
    assert_eq!(
        source
            .dataset_info()
            .image(0)
            .unwrap()
            .band_info(0)
            .unwrap()
            .color_interpretation(),
        ColorInterpretation::Unknown
    );
    drop(source);
    std::fs::remove_file(path).unwrap();
}
