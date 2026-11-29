// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "nvimagecodec")]

use cugeo_raster::{
    DataType, Jpeg2000ContainerKind, Jpeg2000MetadataAuthority, Jpeg2000Source, NvImageCodecInfo,
};

#[test]
fn opens_geojp2_and_raw_j2k_without_a_cuda_device() {
    let codec =
        NvImageCodecInfo::inspect_with_installed_extensions("tests/data/jpeg2000/geojp2_u8_c1.jp2")
            .unwrap();
    assert_eq!(codec.library_version, 900);
    assert_eq!(codec.codec, "jpeg2k");
    assert_eq!(codec.sample_type, 0x0802);
    assert_eq!(codec.sample_format, 3);
    assert_eq!(codec.precision, 8);
    let codec_u16 = NvImageCodecInfo::inspect_with_installed_extensions(
        "tests/data/jpeg2000/geojp2_u16_c3.jp2",
    )
    .unwrap();
    assert_eq!(codec_u16.codec, "jpeg2k");
    assert_eq!(codec_u16.sample_type, 0x1004);
    assert_eq!(codec_u16.sample_format, 7);
    assert_eq!(codec_u16.precision, 16);
    let u8_source = Jpeg2000Source::open("tests/data/jpeg2000/geojp2_u8_c1.jp2").unwrap();
    assert_eq!(u8_source.info().container, Jpeg2000ContainerKind::Jp2);
    assert_eq!(u8_source.info().dtype, DataType::U8);
    assert_eq!(u8_source.info().precision, 8);
    assert_eq!(u8_source.info().components, 1);
    assert_eq!(
        u8_source.metadata_authority(),
        Jpeg2000MetadataAuthority::GeoJp2
    );
    let georeference = u8_source.georeference().unwrap();
    assert_eq!(
        georeference.transform(),
        Some([590590.0, 10.0, 0.0, 5790520.0, 0.0, -10.0])
    );
    assert_eq!(georeference.crs().and_then(|crs| crs.epsg()), Some(32631));
    assert_eq!(georeference.pixel_interpretation().name(), Some("Area"));

    let u16_source = Jpeg2000Source::open("tests/data/jpeg2000/geojp2_u16_c3.jp2").unwrap();
    assert_eq!(u16_source.info().dtype, DataType::U16);
    assert_eq!(u16_source.info().precision, 16);
    assert_eq!(u16_source.info().components, 3);

    let raw = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c1.j2k").unwrap();
    assert_eq!(raw.info().container, Jpeg2000ContainerKind::J2k);
    assert_eq!(raw.metadata_authority(), Jpeg2000MetadataAuthority::None);
    assert!(raw.georeference().is_none());
}

#[test]
fn non_jpeg2000_input_fails_before_codec_submission() {
    let error = Jpeg2000Source::open("Cargo.toml")
        .err()
        .expect("non-JPEG2000 input must fail");
    assert!(error.to_string().contains("neither a JP2 signature"));
}
