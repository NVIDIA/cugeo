// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::raster_grid::{suggested_rpc_output, GridOverride};
use cugeo_raster::{Error, RpcPreparation, RpcTransformer};

#[test]
fn independent_rpc_suggested_grids_and_admission() {
    let corpus: serde_json::Value =
        serde_json::from_str(include_str!("data/rpc_suggested_output.json")).unwrap();
    let data = &corpus["payload"];
    let directory = std::env::temp_dir().join(format!("rpc-suggestion-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("dem.tif");
    let hex = data["resources"]["DEM"].as_str().unwrap();
    let bytes: Vec<_> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    std::fs::write(&path, bytes).unwrap();
    let cases = data["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let metadata: Vec<_> = case["metadata"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str().unwrap()))
            .collect();
        let options: Vec<_> = case["options"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| {
                let value = v.as_str().unwrap();
                (
                    k.as_str(),
                    if value == "$DEM" {
                        path.to_str().unwrap()
                    } else {
                        value
                    },
                )
            })
            .collect();
        let owner = RpcTransformer::from_gdal(&metadata, &options, RpcPreparation::Bounded);
        if case.get("native_error").is_some() {
            assert!(
                matches!(owner, Err(Error::Unsupported(_))),
                "{}",
                case["name"]
            );
            continue;
        }
        let owner = owner.unwrap();
        let request = if let Some(dimensions) = case["dimensions"].as_array() {
            GridOverride::Dimensions {
                width: dimensions[0].as_u64().unwrap() as usize,
                height: dimensions[1].as_u64().unwrap() as usize,
            }
        } else if let Some(resolution) = case["resolution"].as_f64() {
            GridOverride::Resolution([resolution; 2])
        } else if let Some(resolution) = case["resolution"].as_array() {
            GridOverride::Resolution([
                resolution[0].as_f64().unwrap(),
                resolution[1].as_f64().unwrap(),
            ])
        } else {
            GridOverride::None
        };
        let grid = suggested_rpc_output(
            &owner,
            case["width"].as_u64().unwrap() as usize,
            case["height"].as_u64().unwrap() as usize,
            case["target"].as_str().unwrap(),
            request,
        )
        .unwrap();
        assert_eq!(
            (grid.width, grid.height),
            (
                case["expected_width"].as_u64().unwrap() as usize,
                case["expected_height"].as_u64().unwrap() as usize
            ),
            "{}",
            case["name"]
        );
        for (i, actual) in grid.transform.into_iter().enumerate() {
            let expected = case["expected"][i].as_f64().unwrap();
            assert!(
                (actual - expected).abs()
                    <= case["atol"].as_f64().unwrap() + 1e-12 * expected.abs(),
                "{} coefficient {i}: {actual} != {expected}",
                case["name"]
            );
        }
    }
    std::fs::remove_dir_all(directory).unwrap();
}
