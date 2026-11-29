// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::{
    AffinePlan, DataType, Interpolation, PixelStatus, Raster, RasterMut, WarpOptions,
};

pub struct Case {
    pub name: &'static str,
    pub source_shape: [usize; 2],
    pub destination_shape: [usize; 2],
    pub transform: [f64; 6],
    pub source: &'static [f32],
    pub values: &'static [f32],
    pub status: &'static [u8],
}

include!("cases.rs");

pub fn check_host(tile: (usize, usize)) {
    for case in CASES {
        let [sh, sw] = case.source_shape;
        let [dh, dw] = case.destination_shape;
        let plan = AffinePlan::new(
            sw,
            sh,
            dw,
            dh,
            1,
            DataType::F32,
            case.transform,
            WarpOptions {
                nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Bilinear,
                source_nodata: None,
                output_fill: -999.0,
            },
        )
        .unwrap();
        for row in (0..dh).step_by(tile.1) {
            for column in (0..dw).step_by(tile.0) {
                let width = tile.0.min(dw - column);
                let height = tile.1.min(dh - row);
                for cropped in [false, true] {
                    let mut values = vec![0f32; width * height];
                    let mut status = vec![PixelStatus::SourceNodata; width * height];
                    let mut validity = vec![0xa5; (width * height).div_ceil(8)];
                    let mut source_values = case.source.to_vec();
                    let (mut source_width, mut source_height) = (sw, sh);
                    let local_plan;
                    let active_plan = if cropped {
                        let source_window =
                            plan.source_window((column, row), (width, height)).unwrap();
                        let tile = cugeo_raster::Tile {
                            destination_x: column,
                            destination_y: row,
                            destination_width: width,
                            destination_height: height,
                            source: source_window,
                            estimated_bytes: 0,
                        };
                        if let Some(window) = source_window {
                            source_values = (window.y..window.y + window.height)
                                .flat_map(|y| {
                                    case.source[y * sw + window.x..y * sw + window.x + window.width]
                                        .iter()
                                        .copied()
                                })
                                .collect();
                            source_width = window.width;
                            source_height = window.height;
                        }
                        local_plan = plan.local_plan(&tile).unwrap();
                        local_plan.as_ref().unwrap_or(&plan)
                    } else {
                        &plan
                    };
                    unsafe {
                        let source = Raster::from_raw(
                            source_values.as_ptr().cast(),
                            source_values.len() * 4,
                            source_width,
                            source_height,
                            1,
                            source_width * 4,
                            4,
                            4,
                            DataType::F32,
                        )
                        .unwrap();
                        let destination = RasterMut::from_raw(
                            values.as_mut_ptr().cast(),
                            values.len() * 4,
                            width,
                            height,
                            1,
                            width * 4,
                            4,
                            4,
                            DataType::F32,
                        )
                        .unwrap();
                        active_plan
                            .warp_host(
                                source,
                                destination,
                                None,
                                Some(&mut validity),
                                &mut status,
                                (column, row),
                            )
                            .unwrap();
                    }
                    for index in 0..values.len() {
                        let expected = (row + index / width) * dw + column + index % width;
                        assert_eq!(
                            values[index], case.values[expected],
                            "{} pixel {expected}",
                            case.name
                        );
                        assert_eq!(
                            status[index] as u8, case.status[expected],
                            "{} pixel {expected}",
                            case.name
                        );
                        assert_eq!(
                            (validity[index / 8] >> (index % 8)) & 1,
                            u8::from(case.status[expected] == 0),
                            "{} pixel {expected}",
                            case.name
                        );
                    }
                }
            }
        }
    }
}
