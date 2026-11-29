// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::raster_grid::{aligned_target, transform_bounds};
use cugeo_raster::GeoGrid;

fn fixture() -> serde_json::Value {
    serde_json::from_str(include_str!("data/grid_utilities.json")).unwrap()
}

#[test]
fn native_alignment_matches_rasterio() {
    let fixture = fixture();
    let cases = fixture["alignment"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let transform = std::array::from_fn(|i| case["transform"][i].as_f64().unwrap());
        let resolution = if case["resolution"].is_array() {
            std::array::from_fn(|i| case["resolution"][i].as_f64().unwrap())
        } else {
            [case["resolution"].as_f64().unwrap(); 2]
        };
        let result = aligned_target(
            GeoGrid::new(
                case["width"].as_u64().unwrap() as usize,
                case["height"].as_u64().unwrap() as usize,
                transform,
            )
            .unwrap(),
            resolution,
        )
        .unwrap();
        assert_eq!(
            result.width as u64,
            case["expected_width"].as_u64().unwrap()
        );
        assert_eq!(
            result.height as u64,
            case["expected_height"].as_u64().unwrap()
        );
        assert_eq!(
            result.transform,
            std::array::from_fn(|i| case["expected"][i].as_f64().unwrap())
        );
    }
}

#[test]
fn native_envelopes_match_gdal() {
    let fixture = fixture();
    let cases = fixture["envelopes"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let source = case["source"].as_u64().unwrap().to_string();
        let target = case["target"].as_u64().unwrap().to_string();
        let result = transform_bounds(
            fixture["crs"][&source].as_str().unwrap(),
            fixture["crs"][&target].as_str().unwrap(),
            std::array::from_fn(|i| case["bounds"][i].as_f64().unwrap()),
            case["densify_pts"].as_u64().unwrap() as usize,
        )
        .unwrap();
        for (i, actual) in result.into_iter().enumerate() {
            let expected = case["expected"][i].as_f64().unwrap();
            assert!(
                (actual - expected).abs()
                    <= case["atol"].as_f64().unwrap() + 1e-12 * expected.abs(),
                "{} density {} field {i}: {actual} != {expected}",
                case["name"],
                case["densify_pts"]
            );
        }
    }
}
