// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

include!("inspection_tests.rs");

#[cfg(feature = "nvjpeg2k")]
fn identity_test_directory(label: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "cugeo-raster-jpeg2000-identity-{label}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

fn inspect(bytes: &[u8]) -> Result<NativeInfo> {
    inspect_native(&SliceReader(bytes))
}

fn jp2_fixture() -> Vec<u8> {
    include_bytes!("../../tests/data/jpeg2000/geojp2_u8_c1.jp2").to_vec()
}

fn owned_metadata_fixture() -> Vec<u8> {
    let mut bytes = CUGEO_RASTER_JP2_METADATA_MAGIC.to_vec();
    let push_u32 = |bytes: &mut Vec<u8>, value: u32| {
        bytes.extend_from_slice(&value.to_le_bytes());
    };
    let push_f64 = |bytes: &mut Vec<u8>, value: f64| {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    };
    push_u32(&mut bytes, 1);
    push_u32(&mut bytes, 2);
    push_u32(&mut bytes, 3);
    push_u32(&mut bytes, 1);
    push_f64(&mut bytes, f64::NAN);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 0);
    for (color, scale, offset) in [(2, 0.1, 1.0), (3, 0.2, 2.0), (4, 0.3, 3.0)] {
        push_u32(&mut bytes, color);
        push_u32(&mut bytes, 0);
        push_u32(&mut bytes, 0);
        push_u32(&mut bytes, 1);
        push_f64(&mut bytes, scale);
        push_u32(&mut bytes, 1);
        push_f64(&mut bytes, offset);
    }
    bytes
}

#[test]
fn owned_jp2_metadata_round_trips_all_baseline_band_fields() {
    let mut bytes = owned_metadata_fixture();
    let metadata = parse_cugeo_raster_jp2_metadata(&bytes).unwrap();
    assert_eq!(metadata.sample_type, NativeSampleType::U16);
    assert!(metadata.nodata.unwrap().is_nan());
    assert!(metadata.rpc.is_none());
    assert_eq!(metadata.bands.len(), 3);
    assert_eq!(
        metadata.bands[0].color_interpretation,
        ColorInterpretation::Red
    );
    assert_eq!(metadata.bands[1].scale, Some(0.2));
    assert_eq!(metadata.bands[2].offset, Some(3.0));

    bytes.push(0);
    assert!(matches!(
        parse_cugeo_raster_jp2_metadata(&bytes),
        Err(Error::Io(_))
    ));
}

#[test]
fn scoped_owned_band_metadata_refuses_then_retains_actual_storage() {
    use crate::tiff::writer_session::AdmissionScope;
    let bytes = owned_metadata_fixture();
    let small = crate::MemoryAdmission::try_new(1, 64).unwrap();
    {
        let _scope = AdmissionScope::enter(&small);
        assert!(matches!(
            parse_cugeo_raster_jp2_metadata(&bytes),
            Err(Error::ResourceLimit(_))
        ));
    }
    assert_eq!(small.info().unwrap().current_bytes, 0);
    let admission = crate::MemoryAdmission::try_new(1_000_000, 64).unwrap();
    let _scope = AdmissionScope::enter(&admission);
    let metadata = parse_cugeo_raster_jp2_metadata(&bytes).unwrap();
    drop(bytes);
    assert_eq!(metadata.bands[1].scale, Some(0.2));
    assert_eq!(metadata.bands[2].offset, Some(3.0));
    assert!(admission.info().unwrap().current_bytes >= 3 * 2 * 8);
    drop(metadata);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn scoped_georeference_copy_holds_actual_citation_until_release() {
    use crate::tiff::writer_session::AdmissionScope;
    let source = Jpeg2000Source::open(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/jpeg2000/geojp2_u8_c1.jp2"),
    )
    .unwrap();
    let original = source.georeference().unwrap();
    let citation = original.crs().unwrap().text().unwrap();
    assert!(!citation.is_empty());
    let small = crate::MemoryAdmission::try_new(citation.len() - 1, 64).unwrap();
    {
        let _scope = AdmissionScope::enter(&small);
        assert!(matches!(
            original.scoped_clone(),
            Err(Error::ResourceLimit(_))
        ));
    }
    assert_eq!(small.info().unwrap().current_bytes, 0);
    let admission = crate::MemoryAdmission::try_new(1_000_000, 64).unwrap();
    let _scope = AdmissionScope::enter(&admission);
    let copy = original.scoped_clone().unwrap();
    assert_eq!(copy.crs().unwrap().text(), Some(citation));
    assert!(admission.info().unwrap().current_bytes >= citation.len());
    drop(copy);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

fn insert_main_header_coc(mut codestream: Vec<u8>, component: u8, decompositions: u8) -> Vec<u8> {
    let sot = codestream
        .windows(2)
        .position(|bytes| bytes == [0xff, 0x90])
        .expect("fixture must contain SOT");
    // Lcoc=9: one-byte component index, Scoc=0, and the five-byte
    // SPcoc without explicit precinct sizes.
    let coc = [
        0xff,
        0x53,
        0x00,
        0x09,
        component,
        0x00,
        decompositions,
        0x04,
        0x04,
        0x00,
        0x01,
    ];
    codestream.splice(sot..sot, coc);
    codestream
}

#[test]
fn fixtures_cover_geojp2_and_raw_j2k() {
    let u8_jp2 = inspect(include_bytes!("../../tests/data/jpeg2000/geojp2_u8_c1.jp2")).unwrap();
    assert_eq!(u8_jp2.container, Jpeg2000ContainerKind::Jp2);
    assert_eq!(u8_jp2.metadata_authority, Jpeg2000MetadataAuthority::GeoJp2);
    assert_eq!(u8_jp2.codestream.width, 32);
    assert_eq!(u8_jp2.codestream.height, 24);
    assert_eq!(u8_jp2.codestream.components, 1);
    assert_eq!(u8_jp2.codestream.precision, 8);
    let georeference = u8_jp2.georeference.unwrap();
    assert_eq!(
        georeference.transform(),
        Some([590590.0, 10.0, 0.0, 5790520.0, 0.0, -10.0])
    );
    assert_eq!(georeference.crs().and_then(|crs| crs.epsg()), Some(32631));
    assert_eq!(georeference.pixel_interpretation().name(), Some("Area"));

    let u16_jp2 = inspect(include_bytes!(
        "../../tests/data/jpeg2000/geojp2_u16_c3.jp2"
    ))
    .unwrap();
    assert_eq!(u16_jp2.codestream.width, 40);
    assert_eq!(u16_jp2.codestream.height, 28);
    assert_eq!(u16_jp2.codestream.components, 3);
    assert_eq!(u16_jp2.codestream.precision, 16);

    let j2k = inspect(include_bytes!("../../tests/data/jpeg2000/raw_u8_c1.j2k")).unwrap();
    assert_eq!(j2k.container, Jpeg2000ContainerKind::J2k);
    assert_eq!(j2k.codestream, u8_jp2.codestream);
    assert!(j2k.georeference.is_none());
    assert_eq!(j2k.metadata_authority, Jpeg2000MetadataAuthority::None);

    let c4 = inspect(include_bytes!(
        "../../tests/data/jpeg2000/raw_u8_c4_tiled.j2k"
    ))
    .unwrap();
    assert_eq!(c4.container, Jpeg2000ContainerKind::J2k);
    assert_eq!(c4.codestream.width, 130);
    assert_eq!(c4.codestream.height, 98);
    assert_eq!(c4.codestream.components, 4);
    assert_eq!(c4.codestream.precision, 8);
}

// Merge tier via tools/test-native.sh; GDAL-generated payloads carry distinct bands.
#[test]
fn multicomponent_headers_metadata_and_specs_preserve_source_count() {
    for precision in [1, 8] {
        let directory = Path::new("tests/data/jpeg2000_components");
        let mut jp2 = std::fs::read(directory.join(format!("u{precision}-c9.jp2"))).unwrap();
        let raw = std::fs::read(directory.join(format!("u{precision}-c9-raw.j2k"))).unwrap();
        for bytes in [&jp2, &raw] {
            let info = inspect(bytes).unwrap().codestream;
            assert_eq!(
                (info.width, info.height, info.components, info.precision),
                (37, 23, 9, precision)
            );
            let image = crate::Jpeg2000ImageSpec::new(
                crate::Jpeg2000ReferenceGrid::new(0, 0, 37, 23).unwrap(),
                9,
                precision,
                2,
            )
            .unwrap();
            assert_eq!((image.components(), image.dtype()), (9, DataType::U8));
        }
        let ihdr = jp2.windows(4).position(|value| value == b"ihdr").unwrap();
        let jp2h = jp2.windows(4).position(|value| value == b"jp2h").unwrap() - 4;
        let length = u32::from_be_bytes(jp2[jp2h..jp2h + 4].try_into().unwrap()) as usize;
        jp2[ihdr + 14] = 0xff;
        jp2[jp2h..jp2h + 4].copy_from_slice(&((length + 17) as u32).to_be_bytes());
        let mut bpcc = 17u32.to_be_bytes().to_vec();
        bpcc.extend_from_slice(b"bpcc");
        bpcc.extend_from_slice(&[precision - 1; 9]);
        jp2.splice(jp2h + length..jp2h + length, bpcc);
        assert_eq!(inspect(&jp2).unwrap().codestream.components, 9);
        let mut metadata = CUGEO_RASTER_JP2_METADATA_MAGIC.to_vec();
        for value in [1u32, 1, 9, 0, 0, 0, 0, 0] {
            metadata.extend_from_slice(&value.to_le_bytes());
        }
        for band in 0..9 {
            for value in [7u32, 0, 0, 1] {
                metadata.extend_from_slice(&value.to_le_bytes());
            }
            metadata.extend_from_slice(&(band as f64 + 0.25).to_le_bytes());
            metadata.extend_from_slice(&1u32.to_le_bytes());
            metadata.extend_from_slice(&(-(band as f64)).to_le_bytes());
        }
        let mut uuid = ((24 + metadata.len()) as u32).to_be_bytes().to_vec();
        uuid.extend_from_slice(b"uuid");
        uuid.extend_from_slice(&CUGEO_RASTER_JP2_METADATA_UUID);
        uuid.extend_from_slice(&metadata);
        jp2.extend_from_slice(&uuid);
        let parsed = inspect(&jp2).unwrap().write_metadata.unwrap();
        assert_eq!(parsed.bands.len(), 9);
        for (band, value) in parsed.bands.iter().enumerate() {
            assert_eq!(value.color_interpretation, ColorInterpretation::Undefined);
            assert_eq!(value.scale, Some(band as f64 + 0.25));
            assert_eq!(value.offset, Some(-(band as f64)));
        }
        for count in [8u32, 10, u32::MAX] {
            let mut forged = metadata.clone();
            forged[16..20].copy_from_slice(&count.to_le_bytes());
            assert!(matches!(
                parse_cugeo_raster_jp2_metadata(&forged),
                Err(Error::Io(_))
            ));
        }
        let mut wrong_bpcc = jp2.clone();
        wrong_bpcc[ihdr + 12..ihdr + 14].copy_from_slice(&10u16.to_be_bytes());
        assert!(matches!(inspect(&wrong_bpcc), Err(Error::Io(_))));
        jp2[ihdr + 14] = 7;
        assert!(matches!(inspect(&jp2), Err(Error::Io(_))));
    }
}

// Merge tier; GDAL 3.8.4 JP2OpenJPEG metadata opens accept 16384, reject larger counts.
#[test]
fn format_component_count_boundary_and_tables_match_gdal() {
    let fixture = include_bytes!("../../tests/data/jpeg2000_components/u8-c1-raw.j2k");
    let jp2 = include_bytes!("../../tests/data/jpeg2000_components/u8-c1.jp2");
    for count in [16384usize, 16385, 21000] {
        validate_component_contract(count, 8).unwrap();
        let mut raw = fixture[..42].to_vec();
        for _ in 0..count {
            raw.extend_from_slice(&fixture[42..45]);
        }
        raw.extend_from_slice(&fixture[45..]);
        raw[4..6].copy_from_slice(&((38 + 3 * count) as u16).to_be_bytes());
        raw[40..42].copy_from_slice(&(count as u16).to_be_bytes());
        let mut header = jp2.to_vec();
        let ihdr = header
            .windows(4)
            .position(|value| value == b"ihdr")
            .unwrap();
        let jp2h = header
            .windows(4)
            .position(|value| value == b"jp2h")
            .unwrap()
            - 4;
        header[ihdr + 12..ihdr + 14].copy_from_slice(&(count as u16).to_be_bytes());
        let reader = SliceReader(&header);
        let parent =
            read_box_header(&reader, jp2h as u64, header.len() as u64, "JP2 header").unwrap();
        for parsed in [
            inspect(&raw).map(|value| value.codestream),
            parse_jp2_header(&reader, parent).map(|(info, _, _)| info),
        ] {
            if count == 16384 {
                assert_eq!(parsed.unwrap().components, count);
            } else {
                assert!(
                    matches!(parsed, Err(Error::Io(_))),
                    "count {count}: {parsed:?}"
                );
            }
        }
        let mut inconsistent = raw.clone();
        inconsistent[40..42].copy_from_slice(&((count - 1) as u16).to_be_bytes());
        assert!(matches!(inspect(&inconsistent), Err(Error::Io(_))));
        assert!(matches!(
            inspect(&raw[..42 + count * 3 - 1]),
            Err(Error::Io(_))
        ));
    }
}

#[test]
fn sentinel_gmljp2_rectified_grid_maps_pixel_center_to_area_corner() {
    let xml = concat!(
        "<?xml version=\"1.0\"?>",
        "<gml:FeatureCollection xmlns:gml=\"http://www.opengis.net/gml\">",
        "<gml:RectifiedGrid dimension=\"2\">",
        "<gml:limits><gml:GridEnvelope><gml:low>1 1</gml:low>",
        "<gml:high>10980 10980</gml:high></gml:GridEnvelope></gml:limits>",
        "<gml:origin><gml:Point srsName=\"urn:ogc:def:crs:EPSG::32631\">",
        "<gml:pos>399965 5500015</gml:pos></gml:Point></gml:origin>",
        "<gml:offsetVector srsName=\"urn:ogc:def:crs:EPSG::32631\">",
        "10 0</gml:offsetVector>",
        "<gml:offsetVector srsName=\"urn:ogc:def:crs:EPSG::32631\">",
        "0 -10</gml:offsetVector>",
        "<gml:sequenceRule order=\"+x-y\">Linear</gml:sequenceRule>",
        "</gml:RectifiedGrid></gml:FeatureCollection>",
    );
    let parsed = parse_gmljp2_rectified_grid(xml).unwrap();
    assert_eq!(
        parsed.georeference.transform(),
        Some([399960.0, 10.0, 0.0, 5500020.0, 0.0, -10.0])
    );
    assert_eq!(
        parsed.georeference.crs().and_then(|crs| crs.epsg()),
        Some(32631)
    );
    assert_eq!(
        parsed.georeference.pixel_interpretation().name(),
        Some("Area")
    );
    assert_eq!((parsed.width, parsed.height), (10980, 10980));
}

#[test]
fn bounded_boxes_reject_truncation_and_invalid_lengths() {
    assert!(inspect(&JP2_SIGNATURE[..7]).is_err());
    let mut short_box = JP2_SIGNATURE.to_vec();
    short_box.extend_from_slice(&[0, 0, 0, 7, b'f', b'r', b'e', b'e']);
    assert!(inspect(&short_box).is_err());
    let mut extended = JP2_SIGNATURE.to_vec();
    extended.extend_from_slice(&[0, 0, 0, 1, b'f', b'r', b'e', b'e']);
    extended.extend_from_slice(&u64::MAX.to_be_bytes());
    assert!(inspect(&extended).is_err());
    let mut beyond = JP2_SIGNATURE.to_vec();
    beyond.extend_from_slice(&[0, 0, 0, 32, b'f', b'r', b'e', b'e']);
    assert!(inspect(&beyond).is_err());
}

#[test]
fn bounded_boxes_accept_extended_and_to_end_lengths() {
    let fixture = jp2_fixture();
    let mut extended = fixture[..12].to_vec();
    extended.extend_from_slice(&[0, 0, 0, 1, b'f', b'r', b'e', b'e']);
    extended.extend_from_slice(&20u64.to_be_bytes());
    extended.extend_from_slice(&[1, 2, 3, 4]);
    extended.extend_from_slice(&fixture[12..]);
    assert!(inspect(&extended).is_ok());

    let mut to_end = fixture;
    to_end.extend_from_slice(&[0, 0, 0, 0, b'f', b'r', b'e', b'e']);
    to_end.extend_from_slice(&[1, 2, 3, 4]);
    assert!(inspect(&to_end).is_ok());
}

#[test]
fn contradictory_and_malformed_metadata_fail_closed() {
    let fixture = jp2_fixture();

    let mut duplicate_header = fixture.clone();
    duplicate_header.splice(77..77, fixture[32..77].iter().copied());
    assert!(inspect(&duplicate_header).is_err());

    let mut duplicate_file_type = fixture.clone();
    duplicate_file_type.splice(32..32, fixture[12..32].iter().copied());
    assert!(inspect(&duplicate_file_type).is_err());

    let mut contradictory_header = fixture.clone();
    contradictory_header[52..56].copy_from_slice(&33u32.to_be_bytes());
    assert!(inspect(&contradictory_header).is_err());

    let mut malformed_geotiff = fixture.clone();
    malformed_geotiff[101] = b'X';
    assert!(inspect(&malformed_geotiff).is_err());

    let mut gml = fixture[..451].to_vec();
    gml.extend_from_slice(&[
        0, 0, 0, 13, b'x', b'm', b'l', b' ', b'<', b'g', b'm', b'l', b':',
    ]);
    gml.extend_from_slice(&fixture[451..]);
    let error = inspect(&gml).err().unwrap();
    assert!(matches!(error, Error::Io(_)));

    let mut no_geojp2 = fixture.clone();
    no_geojp2.drain(77..451);
    assert!(inspect(&no_geojp2).unwrap().georeference.is_none());
}

#[test]
fn signed_subsampled_and_truncated_component_tables_are_rejected() {
    let fixture = include_bytes!("../../tests/data/jpeg2000/raw_u8_c1.j2k");
    let mut signed = fixture.to_vec();
    signed[42] |= 0x80;
    assert!(inspect(&signed)
        .err()
        .unwrap()
        .to_string()
        .contains("signed"));

    let mut subsampled = fixture.to_vec();
    subsampled[43] = 2;
    assert!(inspect(&subsampled)
        .err()
        .unwrap()
        .to_string()
        .contains("subsampled"));

    let mut too_many = fixture.to_vec();
    too_many[40..42].copy_from_slice(&5u16.to_be_bytes());
    assert!(matches!(inspect(&too_many), Err(Error::Io(_))));
}

#[test]
fn matching_component_coding_style_keeps_uniform_resolution_ladder() {
    let fixture = include_bytes!("../../tests/data/jpeg2000/raw_u8_c4_tiled.j2k").to_vec();
    let with_coc = insert_main_header_coc(fixture, 2, 4);
    let cod = with_coc
        .windows(2)
        .position(|bytes| bytes == [0xff, 0x52])
        .unwrap();
    let coc = with_coc
        .windows(2)
        .position(|bytes| bytes == [0xff, 0x53])
        .unwrap();
    let sot = with_coc
        .windows(2)
        .position(|bytes| bytes == [0xff, 0x90])
        .unwrap();
    assert!(
        cod < coc && coc < sot,
        "COC must follow COD in the main header"
    );
    let parsed = inspect(&with_coc).unwrap();
    assert_eq!(parsed.codestream.resolution_levels, 5);
}

#[test]
fn component_specific_nonuniform_resolution_ladder_is_rejected() {
    let fixture = include_bytes!("../../tests/data/jpeg2000/raw_u8_c4_tiled.j2k").to_vec();
    let with_coc = insert_main_header_coc(fixture, 2, 3);
    let error = inspect(&with_coc).unwrap_err();
    assert!(error.to_string().contains("different resolution ladders"));
}

#[test]
fn checked_in_jp0_negative_corpus_fails_at_the_declared_native_boundary() {
    let cases: &[(&[u8], &str)] = &[
        (
            include_bytes!("../../tests/data/jpeg2000/unsupported_signed_i16_c1.j2k"),
            "signed JPEG2000 components are unsupported",
        ),
        (
            include_bytes!("../../tests/data/jpeg2000/unsupported_subsampled_ycbcr420_c3.j2k"),
            "subsampled JPEG2000 components are unsupported",
        ),
        (
            include_bytes!("../../tests/data/jpeg2000/unsupported_mixed_precision_c4.j2k"),
            "different type/precision",
        ),
        (
            include_bytes!("../../tests/data/jpeg2000/unsupported_mixed_dimensions_c4.j2k"),
            "subsampled JPEG2000 components are unsupported",
        ),
        (
            include_bytes!("../../tests/data/jpeg2000/corrupt_siz_length.j2k"),
            "SIZ marker exceeds codestream",
        ),
    ];
    for (bytes, expected) in cases {
        let error = inspect(bytes).expect_err("fixture must be rejected");
        assert!(
            error.to_string().contains(expected),
            "expected {expected:?}, got {error}"
        );
    }

    // Product preparation also needs the native COD resolution ladder;
    // this truncated seed now fails before backend allocation.
    assert!(inspect(include_bytes!(
        "../../tests/data/jpeg2000/truncated_codestream.j2k"
    ))
    .is_err());
}

#[cfg(feature = "nvimagecodec")]
#[test]
fn codec_disagreement_is_rejected() {
    let native = CodestreamInfo {
        reversibility: None,
        width: 32,
        height: 24,
        components: 1,
        precision: 8,
        x_origin: 0,
        y_origin: 0,
        x_limit: 32,
        y_limit: 24,
        resolution_levels: 1,
        tile_width: 32,
        tile_height: 24,
        tile_x_origin: 0,
        tile_y_origin: 0,
        tiles_x: 1,
        tiles_y: 1,
    };
    let mut codec = NvImageCodecInfo {
        library_version: 900,
        cudart_version: 13000,
        width: 31,
        height: 24,
        planes: 1,
        channels: 1,
        sample_type: NVIMGCODEC_UINT8,
        sample_format: 2,
        precision: 8,
        codec: "jpeg2k".into(),
    };
    assert!(validate_codec_info(&native, &codec).is_err());
    codec.width = 32;
    codec.codec = "tiff".into();
    assert!(validate_codec_info(&native, &codec).is_err());
}

#[test]
fn precision_mapping_is_closed() {
    for precision in 1..=8 {
        assert_eq!(dtype_for_precision(precision).unwrap(), DataType::U8);
    }
    for precision in 9..=16 {
        assert_eq!(dtype_for_precision(precision).unwrap(), DataType::U16);
    }
    assert!(dtype_for_precision(0).is_err());
    assert!(dtype_for_precision(17).is_err());
}

#[cfg(feature = "nvjpeg2k")]
#[test]
fn retained_snapshot_is_bound_to_open_descriptor_across_path_replacement() {
    let directory = identity_test_directory("replace");
    let path = directory.join("source.j2k");
    let replacement = directory.join("replacement.j2k");
    let original = include_bytes!("../../tests/data/jpeg2000/raw_u8_c1.j2k");
    // Same parsed profile with a different compressed pixel payload.
    let mut other = original.to_vec();
    let payload_byte = other.len() - 3;
    other[payload_byte] ^= 0x01;
    assert_eq!(
        inspect_native(&SliceReader(original)).unwrap().codestream,
        inspect_native(&SliceReader(&other)).unwrap().codestream
    );
    std::fs::write(&path, original).unwrap();
    std::fs::write(&replacement, &other).unwrap();
    let source = Jpeg2000Source::open(&path).unwrap();
    std::fs::rename(&replacement, &path).unwrap();
    assert_eq!(source.retained_snapshot(original.len()).unwrap(), original);
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(feature = "nvjpeg2k")]
#[test]
fn source_reuses_one_retained_snapshot_across_prepared_lifetimes() {
    let directory = identity_test_directory("shared-snapshot");
    let path = directory.join("source.j2k");
    let original = include_bytes!("../../tests/data/jpeg2000/raw_u8_c1.j2k");
    std::fs::write(&path, original).unwrap();
    let source = Jpeg2000Source::open(&path).unwrap();
    let (first, first_allocated) = source.shared_retained_snapshot(original.len()).unwrap();
    let (second, second_allocated) = source.shared_retained_snapshot(original.len()).unwrap();
    assert!(first_allocated);
    assert!(!second_allocated);
    assert!(Arc::ptr_eq(&first, &second));
    drop(first);
    drop(second);
    let (_, allocated_after_release) = source.shared_retained_snapshot(original.len()).unwrap();
    assert!(!allocated_after_release);
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(feature = "nvjpeg2k")]
#[test]
fn retained_snapshot_rejects_parseable_same_inode_native_fact_mutations() {
    let directory = identity_test_directory("in-place-native-facts");
    let raw = include_bytes!("../../tests/data/jpeg2000/raw_u8_c1.j2k").to_vec();
    let jp2 = include_bytes!("../../tests/data/jpeg2000/geojp2_u8_c1.jp2").to_vec();

    let mut origin = raw.clone();
    origin[16..20].copy_from_slice(&1u32.to_be_bytes()); // XOsiz
    let mut levels = raw.clone();
    let cod = levels
        .windows(2)
        .position(|bytes| bytes == [0xff, 0x52])
        .unwrap();
    levels[cod + 9] -= 1; // COD SPcod decomposition count
    let mut container = raw.clone();
    container.resize(jp2.len(), 0); // raw J2K remains parseable with trailing bytes
    let mut authority = jp2.clone();
    let uuid = authority
        .windows(GEOJP2_UUID.len())
        .position(|bytes| bytes == GEOJP2_UUID)
        .unwrap();
    authority[uuid] ^= 0x01;
    let mut georeference = jp2.clone();
    let easting = georeference
        .windows(8)
        .position(|bytes| bytes == 590590.0f64.to_le_bytes())
        .unwrap();
    georeference[easting..easting + 8].copy_from_slice(&590600.0f64.to_le_bytes());

    let cases = [
        ("siz-origin", raw.clone(), origin),
        ("cod-levels", raw.clone(), levels),
        ("container", jp2.clone(), container),
        ("metadata-authority", jp2.clone(), authority),
        ("georeference", jp2, georeference),
    ];
    for (label, original, mutated) in cases {
        assert_eq!(mutated.len(), original.len(), "{label}");
        let before = inspect(&original).unwrap();
        let after = inspect(&mutated).unwrap();
        assert!(!same_native_identity(&before, &after), "{label}");

        let path = directory.join(format!("{label}.jp2"));
        std::fs::write(&path, &original).unwrap();
        let source = Jpeg2000Source::open(&path).unwrap();
        let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        FileExt::write_all_at(&writer, &mutated, 0).unwrap();
        writer.sync_all().unwrap();
        assert_eq!(writer.metadata().unwrap().len(), original.len() as u64);

        let error = source.retained_snapshot(original.len()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("source changed before the preparation snapshot"),
            "{label}: {error}"
        );
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(all(feature = "nvjpeg2k", unix))]
#[test]
fn retained_snapshot_ignores_symlink_retarget_after_open() {
    use std::os::unix::fs::symlink;

    let directory = identity_test_directory("symlink");
    let first = directory.join("first.j2k");
    let second = directory.join("second.j2k");
    let link = directory.join("source.j2k");
    let original = include_bytes!("../../tests/data/jpeg2000/raw_u8_c1.j2k");
    // Same pixel shape/precision but a different container and metadata.
    let other = include_bytes!("../../tests/data/jpeg2000/geojp2_u8_c1.jp2");
    std::fs::write(&first, original).unwrap();
    std::fs::write(&second, other).unwrap();
    symlink(&first, &link).unwrap();
    let source = Jpeg2000Source::open(&link).unwrap();
    std::fs::remove_file(&link).unwrap();
    symlink(&second, &link).unwrap();
    assert_eq!(source.retained_snapshot(original.len()).unwrap(), original);
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(feature = "nvjpeg2k")]
#[test]
fn relative_source_snapshot_survives_cwd_change() {
    let directory = identity_test_directory("relative");
    let path = directory.join("source.j2k");
    let original = include_bytes!("../../tests/data/jpeg2000/raw_u8_c1.j2k");
    std::fs::write(&path, original).unwrap();
    let prior = std::env::current_dir().unwrap();
    std::env::set_current_dir(&directory).unwrap();
    let source = Jpeg2000Source::open("source.j2k").unwrap();
    std::env::set_current_dir(&prior).unwrap();
    assert_eq!(source.retained_snapshot(original.len()).unwrap(), original);
    std::fs::remove_dir_all(directory).unwrap();
}
