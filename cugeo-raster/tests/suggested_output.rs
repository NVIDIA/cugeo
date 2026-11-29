// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::raster_grid::{calculate_default_transform, suggested_output, GridOverride};
use cugeo_raster::GeoGrid;

#[test]
fn finite_family_policy_keeps_complete_crs_equivalence_and_pair_limits() {
    for (source, target) in [
        ("EPSG:4326", "EPSG:3395"),
        ("EPSG:3395", "EPSG:4326"),
        ("EPSG:4326", "EPSG:4087"),
        ("EPSG:4087", "EPSG:4326"),
        ("EPSG:32631", "EPSG:32632"),
        (
            "EPSG:32631",
            "+proj=utm +zone=31 +datum=WGS84 +units=ft +type=crs",
        ),
        ("EPSG:4326", "+proj=utm +zone=31 +datum=NAD83 +type=crs"),
    ] {
        assert!(
            matches!(
                calculate_default_transform(
                    7,
                    9,
                    [0.0, 0.0, 1.0, 1.0],
                    source,
                    target,
                    GridOverride::None
                ),
                Err(cugeo_raster::Error::Unsupported(_))
            ),
            "{source} -> {target}"
        );
    }
}

#[test]
fn complete_native_grids_match_independent_gdal() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("data/suggested_output.json")).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let number = |name: &str| case[name].as_u64().unwrap() as usize;
        let source = fixture["crs"][case["source"].as_str().unwrap()]
            .as_str()
            .unwrap();
        let target = fixture["crs"][case["target"].as_str().unwrap()]
            .as_str()
            .unwrap();
        let encoded = |name: &str, i| f64::from_bits(case[name][i].as_u64().unwrap());
        let request = if case.get("resolution_bits").is_some() {
            GridOverride::Resolution([
                encoded("resolution_bits", 0),
                encoded(
                    "resolution_bits",
                    usize::from(case["resolution_bits"].as_array().unwrap().len() > 1),
                ),
            ])
        } else if let Some(value) = case.get("dimensions") {
            GridOverride::Dimensions {
                width: value[0].as_u64().unwrap() as usize,
                height: value[1].as_u64().unwrap() as usize,
            }
        } else {
            GridOverride::None
        };
        let result = if case.get("planning_transform_bits").is_some() {
            suggested_output(
                GeoGrid::new(
                    number("width"),
                    number("height"),
                    std::array::from_fn(|i| encoded("planning_transform_bits", i)),
                )
                .unwrap(),
                false,
                source,
                target,
                request,
            )
        } else {
            calculate_default_transform(
                number("width"),
                number("height"),
                std::array::from_fn(|i| encoded("bounds_bits", i)),
                source,
                target,
                request,
            )
        }
        .unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
        assert_eq!(
            (result.width, result.height),
            (number("expected_width"), number("expected_height")),
            "{}",
            case["name"]
        );
        let expected: [f64; 6] = std::array::from_fn(|i| case["expected"][i].as_f64().unwrap());
        let atol = case["atol"].as_f64().unwrap();
        for (a, b) in result.transform.iter().zip(expected) {
            assert!(
                (a - b).abs() <= atol + 1e-12 * b.abs(),
                "{}: {a} != {b}",
                case["name"]
            );
        }
        for (offset, rows, cols) in [
            (0.0, result.height + 1, result.width + 1),
            (0.5, result.height, result.width),
        ] {
            for row in 0..rows {
                for col in 0..cols {
                    let (x, y) = (col as f64 + offset, row as f64 + offset);
                    for origin in [0, 3] {
                        let a = result.transform[origin]
                            + result.transform[origin + 1] * x
                            + result.transform[origin + 2] * y;
                        let b =
                            expected[origin] + expected[origin + 1] * x + expected[origin + 2] * y;
                        assert!(
                            (a - b).abs() <= atol + 1e-12 * b.abs(),
                            "{} at {col},{row}, offset {offset}, axis {origin}: {a} != {b}",
                            case["name"]
                        );
                    }
                }
            }
        }
    }
}
