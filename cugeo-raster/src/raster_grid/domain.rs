// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, GeoGrid, Result};

fn adjacent(value: f64, up: bool) -> f64 {
    if value == 0.0 {
        return if up {
            f64::from_bits(1)
        } else {
            -f64::from_bits(1)
        };
    }
    let bits = value.to_bits();
    f64::from_bits(if up == (value > 0.0) {
        bits + 1
    } else {
        bits - 1
    })
}

fn add(a: f64, b: f64, up: bool) -> f64 {
    let value = a + b;
    let tail = value - a;
    let error = (a - (value - tail)) + (b - tail);
    if (up && error > 0.0) || (!up && error < 0.0) {
        adjacent(value, up)
    } else {
        value
    }
}

fn multiply(a: f64, b: f64, up: bool) -> f64 {
    let value = a * b;
    let error = a.mul_add(b, -value);
    // A residual can underflow to zero here, so it cannot prove exactness.
    let uncertain =
        a != 0.0 && b != 0.0 && error == 0.0 && value.abs() < f64::MIN_POSITIVE / f64::EPSILON;
    if uncertain || (up && error > 0.0) || (!up && error < 0.0) {
        adjacent(value, up)
    } else {
        value
    }
}

fn term(scale: f64, extent: usize, up: bool) -> f64 {
    let value = extent as f64;
    let endpoint = if extent > (1_usize << 53) {
        adjacent(value, up == (scale >= 0.0))
    } else {
        value
    };
    let product = multiply(scale, endpoint, up);
    if up {
        product.max(0.0)
    } else {
        product.min(0.0)
    }
}

pub(super) fn source_rectangle(grid: GeoGrid) -> Result<[f64; 4]> {
    let [c, a, b, f, d, e] = grid.transform;
    let axis = |origin, col, row, up| {
        add(
            add(origin, term(col, grid.width, up), up),
            term(row, grid.height, up),
            up,
        )
    };
    let result = [
        axis(c, a, b, false),
        axis(f, d, e, false),
        axis(c, a, b, true),
        axis(f, d, e, true),
    ];
    if result.iter().any(|v| !v.is_finite()) {
        return Err(Error::Buffer(
            "source affine domain is not representable".into(),
        ));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::source_rectangle;
    use crate::GeoGrid;

    #[test]
    fn closed_affine_domains_enclose_independent_exact_images() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/data/suggested_output.json")).unwrap();
        let cases = fixture["source_domains"].as_array().unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let grid = GeoGrid::new(
                case["width"].as_u64().unwrap() as usize,
                case["height"].as_u64().unwrap() as usize,
                std::array::from_fn(|i| {
                    f64::from_bits(case["transform_bits"][i].as_u64().unwrap())
                }),
            )
            .unwrap();
            let result = source_rectangle(grid).unwrap();
            for (i, actual) in result.into_iter().enumerate() {
                let exact = f64::from_bits(case["exact_enclosure_bits"][i].as_u64().unwrap());
                assert!(
                    if i < 2 {
                        actual <= exact
                    } else {
                        actual >= exact
                    },
                    "{grid:?} axis {i}: {actual} excludes {exact}"
                );
            }
        }
    }
}
