// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::io::masks::discovery::{appended_path, MaskDiscoveryFailure};

struct InspectionDirectory(PathBuf);

impl InspectionDirectory {
    fn new() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cugeo-jp2-inspection-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn source(&self) -> PathBuf {
        self.0.join("source.jp2")
    }
}

impl Drop for InspectionDirectory {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

fn inspection_corpus() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jpeg2000_masks")
}

#[test]
fn inspection_gml_rules_refuse_validity_without_changing_admitted_geometry() {
    let root = inspection_corpus();
    let base = std::fs::read(root.join("allvalid_u8.jp2")).unwrap();
    let grid = std::fs::read(root.join("gml_grid.jp2")).unwrap();
    assert!(grid.starts_with(&base));
    assert_eq!(&grid[base.len() + 4..base.len() + 8], b"xml ");
    let xml = std::str::from_utf8(&grid[base.len() + 8..]).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("oracles.json")).unwrap()).unwrap();
    let expected = &oracle["gml_asoc_grid"]["native_grid"];
    let boxed = |kind: &[u8; 4], value: &[u8]| {
        [
            ((8 + value.len()) as u32).to_be_bytes().as_slice(),
            kind.as_slice(),
            value,
        ]
        .concat()
    };
    let start = xml.find("<gml:limits>").unwrap();
    let end = xml.find("</gml:limits>").unwrap() + "</gml:limits>".len();
    let limits = &xml[start..end];
    let reordered = xml
        .replacen(limits, "", 1)
        .replace("<gml:sequenceRule", &format!("{limits}<gml:sequenceRule"));
    for (name, value) in [
        (
            "nil_reason",
            xml.replace("dimension=\"2\"", "dimension=\"2\" nilReason=\"missing\""),
        ),
        (
            "wrong_namespace",
            xml.replace("http://www.opengis.net/gml", "urn:not-gml"),
        ),
        (
            "mixed_text",
            xml.replace("<gml:limits>", "nodata 0<gml:limits>"),
        ),
        (
            "gml_id",
            xml.replace("dimension=\"2\"", "dimension=\"2\" gml:id=\"g\""),
        ),
        (
            "namespaced_dimension",
            xml.replace("dimension=\"2\"", "dimension=\"2\" gml:dimension=\"2\""),
        ),
        ("child_order", reordered),
    ] {
        let directory = InspectionDirectory::new();
        let mut association = boxed(b"xml ", value.as_bytes());
        for label in [b"gml.root-instance".as_slice(), b"gml.data".as_slice()] {
            let mut contents = boxed(b"lbl ", label);
            contents.extend(association);
            association = boxed(b"asoc", &contents);
        }
        let mut bytes = base.clone();
        bytes.extend(association);
        std::fs::write(directory.source(), bytes).unwrap();
        let source = Jpeg2000Source::open(directory.source()).unwrap();
        let georeference = source.georeference().unwrap();
        let transform = expected["transform"].as_array().unwrap();
        assert_eq!(transform.len(), 6);
        for (actual, expected) in georeference.transform().unwrap().iter().zip(transform) {
            assert!(
                (actual - expected.as_f64().unwrap()).abs() <= 1e-12,
                "{name}"
            );
        }
        assert_eq!(
            georeference.crs().and_then(|crs| crs.epsg()).map(u64::from),
            expected["epsg"].as_u64(),
            "{name}"
        );
        assert!(
            !source.native_identity.mask_validity.metadata_inspected,
            "{name}"
        );
        assert!(
            matches!(
                &source.mask_discovery,
                Err(MaskDiscoveryFailure::Unsupported(_))
            ),
            "{name}"
        );
    }
}

#[test]
fn inspection_box_discovery_keeps_mask_confidence_separate() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let oracle: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("tests/data/dataset_properties/reference.json"))
            .unwrap(),
    )
    .unwrap();
    let mut compared = false;
    for declaration in oracle["inputs"].as_array().unwrap() {
        if declaration.get("box").is_none() {
            continue;
        }
        let name = declaration["name"].as_str().unwrap();
        let source =
            Jpeg2000Source::open(root.join(format!("tests/data/dataset_properties/{name}.jp2")))
                .unwrap();
        assert!(
            !source.native_identity.mask_validity.metadata_inspected,
            "{name}"
        );
        assert_eq!(
            source.metadata().discovery == crate::io::MetadataAvailability::Present,
            !declaration["discovery_unavailable"].as_bool().unwrap(),
            "{name}"
        );
        compared = true;
    }
    assert!(compared);
}

#[test]
fn inspection_facts_match_independent_gdal_and_safe_declarations() {
    let root = inspection_corpus();
    let oracle: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("oracles.json")).unwrap()).unwrap();
    let cases = oracle.as_object().unwrap();
    assert!(!cases.is_empty());
    let mut compared = 0;
    for (name, case) in cases {
        let path = root.join(case["path"].as_str().unwrap());
        if name == "alpha" {
            assert!(matches!(
                Jpeg2000Source::open(path),
                Err(Error::Unsupported(_))
            ));
            continue;
        }
        let view = case["product"].as_str().map(|product| {
            crate::Sentinel2Product::open(root.join(product))
                .unwrap()
                .open_band("B02", None)
                .unwrap()
        });
        let physical = Jpeg2000Source::open(&path).unwrap();
        let source = view.as_ref().map_or(&physical, |view| view.source());
        assert_eq!(
            source.info.components as u64,
            case["shape"][0].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            source.info.height as u64,
            case["shape"][1].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            source.info.width as u64,
            case["shape"][2].as_u64().unwrap(),
            "{name}"
        );
        if case.get("gml_validity_profile").is_some() {
            assert_eq!(
                source.metadata_authority(),
                Jpeg2000MetadataAuthority::GmlJp2
            );
            let georeference = source.georeference().unwrap();
            let expected = case["native_grid"]["transform"].as_array().unwrap();
            for (actual, expected) in georeference.transform().unwrap().iter().zip(expected) {
                assert!(
                    (actual - expected.as_f64().unwrap()).abs() <= 1e-12,
                    "{name}"
                );
            }
            assert_eq!(
                georeference.crs().and_then(|crs| crs.epsg()),
                case["native_grid"]["epsg"]
                    .as_u64()
                    .map(|value| value as u32)
            );
            assert_eq!(
                source.native_identity.mask_validity.metadata_inspected,
                !case["mask_refusal"].as_bool().unwrap(),
                "{name}"
            );
        }
        if case["mask_refusal"].as_bool().unwrap_or(false) {
            assert!(
                matches!(
                    source.mask_discovery,
                    Err(MaskDiscoveryFailure::Unsupported(_))
                ),
                "{name}"
            );
        } else {
            assert_eq!(
                source.mask_discovery.as_ref().unwrap(),
                &case["nodata"][0].as_f64(),
                "{name}"
            );
        }
        if let Some(view) = view {
            assert_eq!(
                view.metadata().saturated,
                case["saturated"].as_f64(),
                "{name}"
            );
            assert_eq!(physical.mask_discovery.as_ref().unwrap(), &None, "{name}");
            assert!(same_native_identity(
                &physical.native_identity,
                &view.source().native_identity
            ));
            assert_ne!(physical.metadata(), view.source().metadata());
        }
        compared += 1;
    }
    assert!(compared > 0);
    println!("independent JPEG2000 inspection rows: {compared}");
}

fn channel_fixture() -> (Vec<u8>, usize) {
    let bytes = std::fs::read(inspection_corpus().join("alpha.jp2")).unwrap();
    let table = bytes.windows(4).position(|value| value == b"cdef").unwrap() + 4;
    (bytes, table)
}

#[test]
fn inspection_channel_validity_refuses_alpha_unknown_palette_and_mapping() {
    let (bytes, table) = channel_fixture();
    let count = u16::from_be_bytes(bytes[table..table + 2].try_into().unwrap()) as usize;
    let alpha = (0..count)
        .map(|index| table + 2 + index * 6 + 2)
        .find(|&offset| bytes[offset..offset + 2] == [0, 1])
        .unwrap();
    for kind in [1u16, 2, 65535] {
        let mut changed = bytes.clone();
        changed[alpha..alpha + 2].copy_from_slice(&kind.to_be_bytes());
        assert!(matches!(inspect(&changed), Err(Error::Unsupported(_))));
    }
    let mut color = bytes.clone();
    color[alpha..alpha + 2].copy_from_slice(&0u16.to_be_bytes());
    assert_eq!(
        inspect(&color).unwrap().mask_validity.channels,
        ChannelValidity::Color
    );
    for kind in [b"pclr", b"cmap"] {
        let mut changed = color.clone();
        changed[table - 4..table].copy_from_slice(kind);
        assert!(matches!(inspect(&changed), Err(Error::Unsupported(_))));
    }
    color[table - 4..table].copy_from_slice(b"opct");
    assert_eq!(
        inspect(&color).unwrap().mask_validity.channels,
        ChannelValidity::Unspecified
    );
}

#[test]
fn inspection_malformed_channel_tables_preserve_io_errors() {
    let (bytes, table) = channel_fixture();
    for count in [0u16, 1, 65535] {
        let mut changed = bytes.clone();
        changed[table..table + 2].copy_from_slice(&count.to_be_bytes());
        assert!(matches!(inspect(&changed), Err(Error::Io(_))));
    }
    for (offset, value) in [(table + 2, 4u16), (table + 6, 5u16)] {
        let mut changed = bytes.clone();
        changed[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
        assert!(matches!(inspect(&changed), Err(Error::Io(_))));
    }
    let header = table - 8;
    let length = u32::from_be_bytes(bytes[header..header + 4].try_into().unwrap()) as usize;
    let parent = bytes.windows(4).position(|value| value == b"jp2h").unwrap() - 4;
    let parent_length = u32::from_be_bytes(bytes[parent..parent + 4].try_into().unwrap());
    let mut duplicate = bytes.clone();
    duplicate.splice(
        header..header,
        bytes[header..header + length].iter().copied(),
    );
    duplicate[parent..parent + 4].copy_from_slice(&(parent_length + length as u32).to_be_bytes());
    assert!(matches!(inspect(&duplicate), Err(Error::Io(_))));
    let mut truncated = bytes;
    truncated.drain(table + 1..header + length);
    truncated[header..header + 4].copy_from_slice(&9u32.to_be_bytes());
    truncated[parent..parent + 4]
        .copy_from_slice(&(parent_length - length as u32 + 9).to_be_bytes());
    assert!(matches!(inspect(&truncated), Err(Error::Io(_))));
}

#[test]
fn inspection_discovery_freezes_sidecars_and_typed_failures() {
    let directory = InspectionDirectory::new();
    let path = directory.source();
    std::fs::copy(inspection_corpus().join("raw_u8.j2k"), &path).unwrap();
    let original = Jpeg2000Source::open(&path).unwrap();
    assert_eq!(original.mask_discovery.as_ref().unwrap(), &None);
    for suffix in [".MSK", ".msk"] {
        let sidecar = appended_path(&path, suffix).unwrap().path;
        std::fs::write(&sidecar, b"uninspected").unwrap();
        let discovered = Jpeg2000Source::open(&path).unwrap();
        assert!(matches!(
            discovered.mask_discovery,
            Err(MaskDiscoveryFailure::Unsupported(_))
        ));
        assert_eq!(original.mask_discovery.as_ref().unwrap(), &None);
        std::fs::remove_file(sidecar).unwrap();
        assert!(matches!(
            discovered.mask_discovery,
            Err(MaskDiscoveryFailure::Unsupported(_))
        ));
    }
    let pam = appended_path(&path, ".aux.xml").unwrap().path;
    for xml in [
        "<PAMDataset><PAMRasterBand><NoDataValue>0</NoDataValue></PAMRasterBand></PAMDataset>",
        "<PAMDataset><MaskBand/></PAMDataset>",
        "<PAMDataset><ColorInterp>Alpha</ColorInterp></PAMDataset>",
        "<PAMDataset><Metadata><MDI key=\"nodata_values\">0</MDI></Metadata></PAMDataset>",
    ] {
        std::fs::write(&pam, xml).unwrap();
        assert!(matches!(
            Jpeg2000Source::open(&path).unwrap().mask_discovery,
            Err(MaskDiscoveryFailure::Unsupported(_))
        ));
    }
    std::fs::write(
        &pam,
        "<PAMDataset><Metadata><MDI key=\"QA\">0</MDI></Metadata></PAMDataset>",
    )
    .unwrap();
    assert_eq!(
        Jpeg2000Source::open(&path)
            .unwrap()
            .mask_discovery
            .as_ref()
            .unwrap(),
        &None
    );
    for bytes in [b"<PAMDataset>".as_slice(), &[0xff]] {
        std::fs::write(&pam, bytes).unwrap();
        let source = Jpeg2000Source::open(&path).unwrap();
        let failure = source.mask_discovery.as_ref().unwrap_err();
        assert!(matches!(failure, MaskDiscoveryFailure::Io(_)));
        assert!(!failure.to_string().is_empty());
    }
    File::create(&pam)
        .unwrap()
        .set_len(crate::tiff::MAX_METADATA_VALUE_BYTES as u64 + 1)
        .unwrap();
    assert!(matches!(
        Jpeg2000Source::open(&path).unwrap().mask_discovery,
        Err(MaskDiscoveryFailure::Resource(_))
    ));
}

#[test]
fn inspection_sidecar_spelling_precedence_preserves_broken_links() {
    use crate::io::masks::discovery::mask_sidecar_path;
    let directory = InspectionDirectory::new();
    let path = directory.source();
    assert!(mask_sidecar_path(&path).is_none());
    let upper = appended_path(&path, ".MSK").unwrap().path;
    std::fs::write(&upper, b"uninspected").unwrap();
    assert_eq!(mask_sidecar_path(&path).unwrap().unwrap().path, upper);
    let lower = appended_path(&path, ".msk").unwrap().path;
    std::os::unix::fs::symlink("missing", &lower).unwrap();
    assert_eq!(mask_sidecar_path(&path).unwrap().unwrap().path, lower);
    assert!(File::open(&lower).is_err());
}

#[test]
fn inspection_identity_tracks_physical_color_and_validity_facts() {
    let bytes = std::fs::read(inspection_corpus().join("color_cdef.jp2")).unwrap();
    let original = inspect(&bytes).unwrap();
    let table = bytes.windows(4).position(|value| value == b"cdef").unwrap() + 4;
    let mut unknown = bytes.clone();
    unknown[table - 4..table].copy_from_slice(b"opct");
    assert!(!same_native_identity(
        &original,
        &inspect(&unknown).unwrap()
    ));
    let mut color = bytes;
    let colr = color.windows(4).position(|value| value == b"colr").unwrap();
    color[colr + 7..colr + 11].copy_from_slice(&17u32.to_be_bytes());
    assert!(!same_native_identity(&original, &inspect(&color).unwrap()));
    assert!(same_native_identity(&original, &original));
}
