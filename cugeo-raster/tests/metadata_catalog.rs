// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier owned catalog inspection against generated GDAL 3.8.4 snapshots.

use cugeo_raster::io::{Dataset, MetadataCatalog, MetadataValue};
use cugeo_raster::Jpeg2000Source;
use cugeo_raster::{Sentinel2Product, Sentinel2Subdataset, Sentinel2SubdatasetSelector};
use std::fmt::Write;
use std::fs;

fn hex(value: &str) -> String {
    if value.is_empty() {
        return "~".into();
    }
    let mut result = String::with_capacity(value.len() * 2);
    for byte in value.as_bytes() {
        write!(&mut result, "{byte:02x}").unwrap();
    }
    result
}

fn text(catalog: &MetadataCatalog, image: usize, output: &mut String) {
    writeln!(output, "discovery {}", catalog.discovery as u32).unwrap();
    for domain in &catalog.domains {
        assert_eq!(
            catalog
                .domain(domain.band_index, &domain.name.to_ascii_lowercase())
                .unwrap(),
            Some(domain)
        );
        assert_eq!(
            catalog
                .domain(domain.band_index, &domain.name.to_ascii_uppercase())
                .unwrap(),
            Some(domain)
        );
    }
    for scope in 0..=catalog.bands.len() {
        let band = scope.checked_sub(1);
        let mut domains = catalog
            .domains
            .iter()
            .filter(|domain| domain.band_index == band)
            .collect::<Vec<_>>();
        writeln!(output, "scope {image} {scope}").unwrap();
        write!(output, "names").unwrap();
        for domain in domains.iter().filter(|domain| domain.listed) {
            let name = if domain.name.is_empty() {
                "-".into()
            } else {
                hex(&domain.name)
            };
            write!(output, " {name}").unwrap();
        }
        writeln!(output).unwrap();
        domains.sort_by_key(|domain| &domain.name);
        for domain in domains {
            writeln!(
                output,
                "domain {} {} {} {}",
                hex(&domain.name),
                domain.kind as u32,
                u8::from(domain.listed),
                domain.availability as u32
            )
            .unwrap();
            for item in &domain.items {
                writeln!(
                    output,
                    "item {} {} {}",
                    item.key.as_deref().map(hex).unwrap_or("-".into()),
                    hex(&item.value),
                    hex(&item.raw())
                )
                .unwrap();
            }
        }
        if let Some(band) = band {
            for (field, value) in [
                ("description", &catalog.bands[band].description),
                ("unit", &catalog.bands[band].unit),
            ] {
                let (status, value) = match value {
                    MetadataValue::Absent => (0, "-".into()),
                    MetadataValue::Present(value) => (1, hex(value)),
                    MetadataValue::Unsupported => (2, "-".into()),
                };
                writeln!(output, "{field} {status} {value}").unwrap();
            }
        }
    }
}

#[test]
fn safe_group_metadata_matches_gdal_after_group_close() {
    let root = std::path::Path::new("tests/data/sentinel2_safe/SUBDATASETS");
    let oracle: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("ORACLE.json")).unwrap()).unwrap();
    for (level, name) in [("1C", "L1C.SAFE"), ("2A", "L2A.SAFE")] {
        let expected = oracle["products"]
            .as_array()
            .unwrap()
            .iter()
            .find(|product| product["level"] == level)
            .unwrap();
        let ids = Sentinel2Product::open(root.join(name))
            .unwrap()
            .subdatasets()
            .unwrap();
        let groups = expected["groups"].as_array().unwrap();
        assert_eq!(ids.len(), 4);
        assert_eq!(groups.len(), ids.len());
        for (id, expected) in ids.iter().zip(groups) {
            let selector: Sentinel2SubdatasetSelector =
                expected["selector"].as_str().unwrap().parse().unwrap();
            assert_eq!(id.selector(), selector);
            let catalog = Sentinel2Subdataset::open(id).unwrap().metadata().unwrap();
            let assert_tags = |band_index, expected: &serde_json::Value| {
                let tags = catalog.domain(band_index, "").unwrap().unwrap();
                let expected = expected.as_object().unwrap();
                assert_eq!(tags.items.len(), expected.len());
                for item in &tags.items {
                    let key = item.key.as_ref().unwrap();
                    assert_eq!(Some(item.value.as_str()), expected[key].as_str());
                }
            };
            assert_tags(None, &expected["tags"]);
            let descriptions = expected["descriptions"].as_array().unwrap();
            let band_tags = expected["band_tags"].as_array().unwrap();
            assert_eq!(catalog.bands.len(), descriptions.len());
            assert_eq!(catalog.bands.len(), band_tags.len());
            for (index, (band, description)) in catalog.bands.iter().zip(descriptions).enumerate() {
                assert_eq!(
                    band.description,
                    MetadataValue::Present(description.as_str().unwrap().into())
                );
                assert_tags(Some(index), &band_tags[index]);
            }
        }
    }
}

#[test]
fn owned_catalogs_match_gdal_after_source_close() {
    let root = "tests/data/dataset_metadata";
    let cases = fs::read_to_string(format!("{root}/catalog_cases.txt")).unwrap();
    assert!(!cases.is_empty());
    for name in cases.lines() {
        let path = format!("{root}/{name}");
        let catalogs = if name.ends_with(".tif") {
            let source = Dataset::open(&path).unwrap();
            source
                .info()
                .images()
                .iter()
                .map(|image| image.metadata().clone())
                .collect::<Vec<_>>()
        } else {
            vec![Jpeg2000Source::open(&path).unwrap().metadata().clone()]
        };
        let mut actual = String::new();
        for (image, catalog) in catalogs.iter().enumerate() {
            text(catalog, image, &mut actual);
        }
        assert_eq!(
            actual,
            fs::read_to_string(format!("{path}.catalog.txt")).unwrap(),
            "{name}"
        );
    }
}
