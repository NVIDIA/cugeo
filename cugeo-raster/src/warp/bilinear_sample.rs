// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{bilinear_axis, PixelStatus};

pub(crate) fn sample(
    width: usize,
    height: usize,
    bands: usize,
    coordinate: (f64, f64),
    valid: impl Fn(usize, usize) -> bool,
    value: impl Fn(usize, usize, usize) -> f64,
    mut write: impl FnMut(usize, f64),
) -> PixelStatus {
    let (x, y) = coordinate;
    let Some((x0, x1, wx)) = bilinear_axis(x, width) else {
        return PixelStatus::OutsideSource;
    };
    let Some((y0, y1, wy)) = bilinear_axis(y, height) else {
        return PixelStatus::OutsideSource;
    };
    if !valid(y.floor() as usize, x.floor() as usize) {
        return PixelStatus::SourceNodata;
    }
    let mut neighbors = [
        (y0, x0, (1.0 - wx) * (1.0 - wy)),
        (y0, x1, wx * (1.0 - wy)),
        (y1, x0, (1.0 - wx) * wy),
        (y1, x1, wx * wy),
    ];
    let mut excluded = false;
    for (row, column, weight) in &mut neighbors {
        if *weight != 0.0 && !valid(*row, *column) {
            *weight = 0.0;
            excluded = true;
        }
    }
    let weight_sum: f64 = neighbors.iter().map(|&(_, _, weight)| weight).sum();
    if weight_sum == 0.0 {
        return PixelStatus::SourceNodata;
    }
    for band in 0..bands {
        let result = if excluded {
            neighbors
                .iter()
                .filter(|&&(_, _, weight)| weight != 0.0)
                .map(|&(row, column, weight)| value(row, column, band) * weight)
                .sum::<f64>()
                / weight_sum
        } else {
            let top = if wx == 0.0 {
                value(y0, x0, band)
            } else {
                value(y0, x0, band) * (1.0 - wx) + value(y0, x1, band) * wx
            };
            if wy == 0.0 {
                top
            } else {
                let bottom = if wx == 0.0 {
                    value(y1, x0, band)
                } else {
                    value(y1, x0, band) * (1.0 - wx) + value(y1, x1, band) * wx
                };
                top * (1.0 - wy) + bottom * wy
            }
        };
        write(band, result);
    }
    PixelStatus::Valid
}
