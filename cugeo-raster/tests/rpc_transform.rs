// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::{RpcInversePolicy, RpcPointStatus, RpcPreparation, RpcTransformer};
use serde_json::Value;

#[test]
fn pinned_gdal_point_coordinates_and_failures() {
    let corpus: Value = serde_json::from_str(include_str!("data/rpc_transforms.json")).unwrap();
    let data = &corpus["payload"];
    let root = std::env::temp_dir().join(format!(
        "cugeo-rpc-points-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    let temporary = root.join("dem.tif");
    let vertical_dem = root.join("vertical-dem.tif");
    let nonfinite_dem = root.join("nonfinite-dem.tif");
    let decode = |hex: &str| {
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect::<Vec<_>>()
    };
    std::fs::write(&temporary, decode(data["dem"].as_str().unwrap())).unwrap();
    std::fs::write(
        &vertical_dem,
        decode(data["resources"]["dem_vertical"].as_str().unwrap()),
    )
    .unwrap();
    std::fs::write(
        root.join("us_nga_egm96_15.tif"),
        decode(data["resources"]["geoid"].as_str().unwrap()),
    )
    .unwrap();
    std::fs::write(
        &nonfinite_dem,
        decode(data["resources"]["dem_nonfinite"].as_str().unwrap()),
    )
    .unwrap();
    let projected_dem = root.join("projected-dem.tif");
    let override_dem = root.join("override-dem.tif");
    std::fs::write(
        &projected_dem,
        decode(data["resources"]["dem_projected"].as_str().unwrap()),
    )
    .unwrap();
    std::fs::write(
        &override_dem,
        decode(data["resources"]["dem_override"].as_str().unwrap()),
    )
    .unwrap();
    let mut checked = 0;
    std::fs::create_dir(root.join("global")).unwrap();
    let global_dem = root.join("global/dem.tif");
    let global_directory = root.join("global");
    let boost_dem = root.join("boost.tif");
    for (key, name) in [
        ("dem_global", "global/dem.tif"),
        ("geoid_global", "global/us_nga_egm96_15.tif"),
        ("dem_boost", "boost.tif"),
    ] {
        std::fs::write(
            root.join(name),
            decode(data["resources"][key].as_str().unwrap()),
        )
        .unwrap();
    }
    for case in data["cases"].as_array().unwrap() {
        let metadata = case.get("metadata").unwrap_or(&data["metadata"]);
        let metadata: Vec<_> = metadata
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
                (
                    k.to_string(),
                    match v.as_str().unwrap() {
                        "$GLOBAL_DEM" => global_dem.to_str().unwrap(),
                        "$GLOBAL_GRID_DIRECTORY" => global_directory.to_str().unwrap(),
                        "$BOOST_DEM" => boost_dem.to_str().unwrap(),
                        "$PROJECTED_DEM" => projected_dem.to_str().unwrap(),
                        "$OVERRIDE_DEM" => override_dem.to_str().unwrap(),
                        "$DEM" => temporary.to_str().unwrap(),
                        "$VERTICAL_DEM" => vertical_dem.to_str().unwrap(),
                        "$NONFINITE_DEM" => nonfinite_dem.to_str().unwrap(),
                        "$GRID_DIRECTORY" => root.to_str().unwrap(),
                        other => other,
                    }
                    .to_owned(),
                )
            })
            .collect();
        let options: Vec<_> = options
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let owner =
            RpcTransformer::from_gdal(&metadata, &options, RpcPreparation::PointSnapshot).unwrap();
        let inverse = case["direction"] == "inverse";
        let tolerance = data[if inverse {
            "tolerance_inverse_degrees"
        } else {
            "tolerance_forward_pixels"
        }]
        .as_f64()
        .unwrap();
        for i in 0..case["x"].as_array().unwrap().len() {
            let x = case["x"][i].as_f64().unwrap();
            let y = case["y"][i].as_f64().unwrap();
            let z = case["z"][i].as_f64().unwrap();
            let actual = if inverse {
                owner.inverse(x, y, z, RpcInversePolicy::Reference)
            } else {
                owner.forward(x, y, z)
            }
            .unwrap_or_else(|e| panic!("native call failure: {e}"));
            if let (Some(a), Some(b)) = (case["out_x"][i].as_f64(), case["out_y"][i].as_f64()) {
                let result = actual.unwrap_or_else(|e| panic!("{case:?} point {i}: {e:?}"));
                assert!(
                    (result.0 - a).abs() <= tolerance && (result.1 - b).abs() <= tolerance,
                    "{case:?} point {i}: {result:?} != {a},{b}"
                );
            } else {
                assert!(
                    actual.is_err(),
                    "reference failure succeeded: {case:?} point {i}: {actual:?}"
                );
                if case["options"]["RPC_PIXEL_ERROR_THRESHOLD"] == "0" {
                    assert_eq!(actual.unwrap_err(), RpcPointStatus::Nonconvergence);
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
    std::fs::remove_dir_all(root).unwrap();
}
