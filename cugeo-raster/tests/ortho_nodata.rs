// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "orthorect")]
//! Merge-tier RPC imagery sampling against generated GDAL pixel-map controls.
mod common;
mod ortho_sampling;
mod source_pixel_map;

#[test]
fn rpc_host_imagery_matches_generated_gdal_nodata_controls() {
    let mut compared = 0;
    for case in source_pixel_map::CASES {
        if case.empty {
            continue;
        }
        for (index, status) in case.map_status.iter().copied().enumerate() {
            if status != 0 {
                continue;
            }
            ortho_sampling::check_host(case, index);
            compared += 1;
        }
    }
    assert!(compared > 0);
    eprintln!("host RPC GDAL coordinate controls: {compared}");
}

#[test]
fn orthorectification_refuses_preserve_before_submission() {
    use cugeo_raster::warp::{InvalidOutputPolicy, NodataPolicy};
    use cugeo_raster::{DataType, Error, OrthorectifyGrid, OrthorectifyOptions, WarpOptions};

    let grid = OrthorectifyGrid::new(5, 1, [0., 1., 0., 0., 0., 1.], "EPSG:4326").unwrap();
    for nodata_policy in [NodataPolicy::AnyBand, NodataPolicy::AllBands] {
        let image = WarpOptions {
            nodata_policy,
            invalid_output_policy: InvalidOutputPolicy::Preserve,
            interpolation: cugeo_raster::Interpolation::Nearest,
            source_nodata: Some(0.),
            output_fill: 65535.,
        };
        assert!(matches!(
            OrthorectifyOptions::new(4, 1, 3, DataType::U16, grid.clone(), image),
            Err(Error::Unsupported(_))
        ));
        assert!(OrthorectifyOptions::new(
            4,
            1,
            3,
            DataType::U16,
            grid.clone(),
            WarpOptions {
                invalid_output_policy: InvalidOutputPolicy::Fill,
                ..image
            }
        )
        .is_ok());
    }
}
