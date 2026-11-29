// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier RPC metadata admission against independent GDAL tag expectations.
use cugeo_raster::{Error, RpcMetadata};

#[test]
fn metadata_and_executable_admission_are_distinct() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("data/rpc_values.json")).unwrap();
    let cases = oracle["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases
        .iter()
        .chain(oracle["mapping_cases"].as_array().unwrap())
    {
        if case["tag_values"].is_null() {
            continue;
        }
        let expected: Vec<f64> = case["tag_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| f64::from_bits(value.as_u64().unwrap()))
            .collect();
        let domain: Vec<_> = case["domain"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str().unwrap()))
            .collect();
        let value = RpcMetadata::from_gdal(&domain).unwrap();
        assert_eq!(value.geotiff_tag().expect("tag RPC").as_slice(), expected);
        assert_eq!(RpcMetadata::from_geotiff_tag(&expected).unwrap(), value);
        if case["name"] == "metadata_only" || case["name"] == "short_coefficients" {
            assert!(matches!(value.model(), Err(Error::Unsupported(_))));
        } else {
            value.model().unwrap();
        }
    }
}

#[test]
fn metadata_tag_shape_and_nonfinite_are_invalid() {
    for length in [0, 91, 93] {
        assert!(matches!(
            RpcMetadata::from_geotiff_tag(&vec![0.; length]),
            Err(Error::InvalidArgument(_))
        ));
    }
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut values = [0.; 92];
        values[37] = invalid;
        assert!(matches!(
            RpcMetadata::from_geotiff_tag(&values),
            Err(Error::InvalidArgument(_))
        ));
    }
}

#[test]
fn extraction_matches_cpl_atof_m_prefix_grammar() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("data/rpc_values.json")).unwrap();
    let base = oracle["cases"][0]["domain"].as_object().unwrap();
    let cases = oracle["extraction"].as_array().unwrap();
    assert!(cases.len() > 200);
    for case in cases {
        let token = case["token"].as_str().unwrap();
        let mut domain: Vec<_> = base
            .iter()
            .filter(|(key, _)| key.as_str() != "LINE_OFF")
            .map(|(key, value)| (key.as_str(), value.as_str().unwrap()))
            .collect();
        domain.push(("LINE_OFF", token));
        let expected = f64::from_bits(case["bits"].as_u64().unwrap());
        let observed = RpcMetadata::from_gdal(&domain);
        if expected.is_finite() {
            assert_eq!(
                observed.unwrap().geotiff_tag().unwrap()[2].to_bits(),
                expected.to_bits(),
                "{token:?}"
            );
        } else {
            assert!(
                matches!(observed, Err(Error::InvalidArgument(_))),
                "{token:?}"
            );
        }
    }
}

#[test]
fn native_container_domains_and_detached_owner_survive_source_close() {
    use cugeo_raster::{io::MetadataCatalog, Jpeg2000Source, RasterSource};
    use std::collections::BTreeMap;
    fn tags(catalog: &MetadataCatalog) -> BTreeMap<String, String> {
        catalog
            .domain(None, "RPC")
            .unwrap()
            .map_or_else(BTreeMap::new, |domain| {
                domain
                    .items
                    .iter()
                    .map(|item| (item.key.clone().unwrap(), item.value.clone()))
                    .collect()
            })
    }
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("data/rpc_values.json")).unwrap();
    let cases = oracle["containers"].as_array().unwrap();
    assert!(cases.len() >= 13);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let suffix = case["suffix"].as_str().unwrap();
        let path = std::env::temp_dir().join(format!(
            "cugeo-raster-rpc-{}-{name}{suffix}",
            std::process::id()
        ));
        let hex = case["hex"].as_str().unwrap();
        let bytes: Vec<_> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        std::fs::write(&path, bytes).unwrap();
        let (rpc, actual) = if suffix == ".tif" {
            let source = RasterSource::open(&path).unwrap();
            (
                source.info().rpc.clone(),
                tags(&source.info().images[0].metadata),
            )
        } else {
            let source = Jpeg2000Source::open(&path).unwrap();
            (
                source.georeference().and_then(|value| value.rpc()).cloned(),
                tags(source.metadata()),
            )
        };
        std::fs::remove_file(path).unwrap();
        let expected: BTreeMap<_, _> = case["tags"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| (key.clone(), value.as_str().unwrap().to_owned()))
            .collect();
        assert_eq!(actual, expected, "{name}");
        assert_eq!(rpc.is_some(), !expected.is_empty(), "{name}");
        if let Some(rpc) = rpc {
            assert_eq!(
                rpc.geotiff_tag().is_some(),
                matches!(name, "tag_and_xml" | "writer_extras" | "jp2_geo"),
                "{name}"
            );
            if name == "xml_short" {
                assert!(matches!(rpc.model(), Err(Error::Unsupported(_))));
            } else {
                rpc.model().unwrap();
            }
        }
    }
}
