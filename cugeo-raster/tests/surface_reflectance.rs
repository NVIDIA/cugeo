#![cfg(feature = "extension-sentinel2")]
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier host checks of the published XDR layout against literal columns.

use cugeo_raster::extensions::sentinel2::surface_reflectance::{Sen2CorLut, LATTICE_FLOATS};
use cugeo_raster::Error;

fn table() -> Vec<u8> {
    let mut bytes = Vec::new();
    for band in 0..4 {
        for visibility in [5., 7., 10., 15., 23., 40., 80., 120.] {
            for sun in (0..80).step_by(10) {
                let mut row = vec![sun as f32, visibility];
                for height in 0..6 {
                    for column in 0..17 {
                        row.push((band * 1000 + height * 100 + column) as f32);
                    }
                }
                for value in row {
                    bytes.extend_from_slice(&value.to_be_bytes());
                }
            }
        }
    }
    bytes
}

#[test]
fn literal_column_oracle_and_height_extension() {
    let parsed = Sen2CorLut::from_bytes(&table(), 3, 10).unwrap();
    assert_eq!(parsed.values().len(), LATTICE_FLOATS);
    let index = |height: usize, view: usize, azimuth: usize| {
        (((2 * 8 + 3) * 8 + height) * 2 + view) * 7 * 6 + azimuth * 6
    };
    let nadir = index(1, 0, 4);
    assert_eq!(
        &parsed.values()[nadir..nadir + 6],
        &[21000., 21010., 21020., 2103., 2104., 2105.]
    );
    let off_nadir = index(1, 1, 4);
    assert_eq!(
        &parsed.values()[off_nadir..off_nadir + 6],
        &[21140., 21060., 21070., 2108., 2109., 2105.]
    );
    let extended = index(7, 1, 4);
    assert_eq!(
        &parsed.values()[extended..extended + 6],
        &[27140., 27060., 27070., 2708., 2709., 2705.]
    );
}

#[test]
fn malformed_tables_and_invalid_selection_fail_closed() {
    let original = table();
    for bytes in [&original[..original.len() - 1], &original[..0]] {
        assert!(matches!(
            Sen2CorLut::from_bytes(bytes, 3, 10),
            Err(Error::InvalidArgument(_))
        ));
    }
    for (offset, value) in [(0, 1.0f32), (4, 23.0f32), (12, f32::NAN)] {
        let mut bytes = original.clone();
        bytes[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
        assert!(matches!(
            Sen2CorLut::from_bytes(&bytes, 3, 10),
            Err(Error::InvalidArgument(_))
        ));
    }
    let mut trailing = original.clone();
    trailing.extend_from_slice(&0.0f32.to_be_bytes());
    assert!(matches!(
        Sen2CorLut::from_bytes(&trailing, 3, 10),
        Err(Error::InvalidArgument(_))
    ));
    for (band, resolution) in [(0, 10), (13, 10), (3, 15), (3, 20)] {
        assert!(matches!(
            Sen2CorLut::from_bytes(&original, band, resolution),
            Err(Error::InvalidArgument(_))
        ));
    }
}

#[test]
fn visibility_workspace_rejects_missing_and_unaddressable_grids() {
    use cugeo_raster::extensions::sentinel2::surface_reflectance::visibility_workspace_bytes;
    assert!(visibility_workspace_bytes(9, 7, 20.).unwrap() > 9 * 7 * 17);
    for (w, h, p) in [(0, 7, 20.), (9, 0, 20.), (9, 7, 0.), (9, 7, f64::NAN)] {
        assert!(matches!(
            visibility_workspace_bytes(w, h, p),
            Err(Error::InvalidArgument(_))
        ));
    }
    assert!(matches!(
        visibility_workspace_bytes(usize::MAX, 2, 20.),
        Err(Error::ResourceLimit(_))
    ));
}

#[test]
fn correction_workspace_and_mode_reject_invalid_resources() {
    use cugeo_raster::extensions::sentinel2::surface_reflectance::{
        correction_workspace_bytes, SurfaceCorrection,
    };
    assert_eq!(correction_workspace_bytes(9, 7).unwrap(), 2016);
    for (w, h) in [(0, 7), (9, 0)] {
        assert!(matches!(
            correction_workspace_bytes(w, h),
            Err(Error::InvalidArgument(_))
        ));
    }
    for (w, h) in [(usize::MAX, 2), (isize::MAX as usize, 1)] {
        assert!(matches!(
            correction_workspace_bytes(w, h),
            Err(Error::ResourceLimit(_))
        ));
    }
    assert_eq!(
        SurfaceCorrection::try_from(2).unwrap(),
        SurfaceCorrection::Sequential
    );
    assert!(matches!(
        SurfaceCorrection::try_from(4),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn illumination_scratch_rejects_empty_and_overflow() {
    use cugeo_raster::extensions::sentinel2::surface_reflectance::SurfaceGeometryPlan;
    // Two Float64 coordinates and one UInt8 projection status per query pixel.
    assert_eq!(
        SurfaceGeometryPlan::illumination_workspace_bytes(3, 2).unwrap(),
        104
    );
    for (width, height) in [(0, 1), (1, 0)] {
        assert!(matches!(
            SurfaceGeometryPlan::illumination_workspace_bytes(width, height),
            Err(cugeo_raster::Error::InvalidArgument(_))
        ));
    }
    assert!(matches!(
        SurfaceGeometryPlan::illumination_workspace_bytes(usize::MAX, 2),
        Err(cugeo_raster::Error::ResourceLimit(_))
    ));
}
