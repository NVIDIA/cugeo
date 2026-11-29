// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::warp::{invert_affine_transform, validate_affine_transform};
use crate::{Error, Result};

mod domain;
mod operation;
mod rpc_suggestion;
pub(crate) mod suggestion;
use operation::Operation;
pub use rpc_suggestion::suggested_rpc_output;
pub use suggestion::{calculate_default_transform, suggested_output, GridOverride};

const BATCH: usize = 256;

fn dimension(value: f64) -> Result<usize> {
    if !value.is_finite() || value >= usize::MAX as f64 {
        return Err(Error::ResourceLimit(
            "grid dimension is not representable".into(),
        ));
    }
    if value < 1.0 {
        return Err(Error::Unsupported(
            "unsupported domain: empty suggested grid".into(),
        ));
    }
    Ok(value as usize)
}

fn output_grid(width: usize, height: usize, transform: [f64; 6]) -> Result<GeoGrid> {
    width
        .checked_mul(height)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("grid pixel count overflows".into()))?;
    if transform.iter().any(|v| !v.is_finite()) {
        return Err(Error::Buffer("derived grid coefficients overflow".into()));
    }
    GeoGrid::new(width, height, transform)
}

fn resolution(resolution: [f64; 2]) -> Result<()> {
    if resolution.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(Error::InvalidArgument(
            "resolution must be finite and positive".into(),
        ));
    }
    Ok(())
}

/// Align a north-up corner grid outward in its world units with binary64
/// floor/ceil. Invalid numerics return InvalidArgument; other orientations
/// return Unsupported and unrepresentable dimensions/extents return Buffer.
pub fn aligned_target(grid: GeoGrid, target_resolution: [f64; 2]) -> Result<GeoGrid> {
    validate_geo_grid(&grid, "source grid")?;
    resolution(target_resolution)?;
    let [c, a, b, f, d, e] = grid.transform;
    if a <= 0.0 || e >= 0.0 || b != 0.0 || d != 0.0 {
        return Err(Error::Unsupported(
            "missing capability: alignment requires a north-up grid".into(),
        ));
    }
    let [xres, yres] = target_resolution;
    let left = (c / xres).floor() * xres;
    let right = ((c + a * grid.width as f64) / xres).ceil() * xres;
    let bottom = ((f + e * grid.height as f64) / yres).floor() * yres;
    let top = (f / yres).ceil() * yres;
    if [left, right, bottom, top].iter().any(|v| !v.is_finite()) {
        return Err(Error::Buffer("aligned extent overflows".into()));
    }
    output_grid(
        dimension(((right - left) / xres).ceil().max(1.0))?,
        dimension(((top - bottom) / yres).ceil().max(1.0))?,
        [left, xres, 0.0, top, 0.0, -yres],
    )
}

fn validate_bounds(bounds: [f64; 4], geographic: bool) -> Result<()> {
    if bounds.iter().any(|v| !v.is_finite()) || bounds[1] > bounds[3] {
        return Err(Error::InvalidArgument(
            "bounds must be finite with bottom <= top".into(),
        ));
    }
    if bounds[0] > bounds[2] {
        return Err(if geographic {
            Error::Unsupported("unsupported domain: antimeridian crossing".into())
        } else {
            Error::InvalidArgument("projected bounds require left <= right".into())
        });
    }
    Ok(())
}

/// Transform all endpoints and the requested interior samples of each edge.
/// Bounds are [left,bottom,right,top] in traditional X/Y axis units. Points
/// and lines are valid. The selected coordinate owner certifies the entire
/// closed domain; any failed row refuses the whole envelope as Unsupported.
/// Geographic targets require at least two interior points. Count overflow
/// returns Buffer; bounded batches use constant scratch independent of count.
pub fn transform_bounds(
    source_crs: &str,
    target_crs: &str,
    bounds: [f64; 4],
    densify_pts: usize,
) -> Result<[f64; 4]> {
    let operation = Operation::new(source_crs, target_crs)?;
    validate_bounds(bounds, operation.source_geographic)?;
    if operation.target_geographic && densify_pts < 2 {
        return Err(Error::InvalidArgument(
            "geographic target needs at least two interior points".into(),
        ));
    }
    operation.certify(bounds)?;
    sampled_bounds(&operation, bounds, densify_pts)
}

fn sampled_bounds(operation: &Operation, bounds: [f64; 4], densify_pts: usize) -> Result<[f64; 4]> {
    let edge = densify_pts
        .checked_add(2)
        .ok_or_else(|| Error::ResourceLimit("edge sample count overflows".into()))?;
    let count = edge
        .checked_mul(4)
        .ok_or_else(|| Error::ResourceLimit("bounds sample count overflows".into()))?;
    let mut result = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let [left, bottom, right, top] = bounds;
    let dx = (right - left) / (edge - 1) as f64;
    let dy = (top - bottom) / (edge - 1) as f64;
    if !dx.is_finite() || !dy.is_finite() {
        return Err(Error::Buffer("bounds sample spacing overflows".into()));
    }
    let mut x = [0.0; BATCH];
    let mut y = [0.0; BATCH];
    for start in (0..count).step_by(BATCH) {
        let n = (count - start).min(BATCH);
        for i in 0..n {
            let k = (start + i) % edge;
            let sx = if k == edge - 1 {
                right
            } else {
                left + k as f64 * dx
            };
            let sy = if k == edge - 1 {
                top
            } else {
                bottom + k as f64 * dy
            };
            (x[i], y[i]) = match (start + i) / edge {
                0 => (sx, bottom),
                1 => (sx, top),
                2 => (left, sy),
                _ => (right, sy),
            };
        }
        operation.transform(&mut x[..n], &mut y[..n])?;
        for i in 0..n {
            result[0] = result[0].min(x[i]);
            result[1] = result[1].min(y[i]);
            result[2] = result[2].max(x[i]);
            result[3] = result[3].max(y[i]);
        }
    }
    Ok(result)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeoGrid {
    pub width: usize,
    pub height: usize,
    pub transform: [f64; 6],
}

impl GeoGrid {
    pub fn new(width: usize, height: usize, transform: [f64; 6]) -> Result<Self> {
        let grid = Self {
            width,
            height,
            transform,
        };
        validate_geo_grid(&grid, "grid")?;
        Ok(grid)
    }

    pub(crate) fn coordinate(&self, column: f64, row: f64) -> (f64, f64) {
        apply_transform(self.transform, column, row)
    }
}

pub(crate) fn array_bounds(transform: [f64; 6], h: f64, w: f64) -> Result<[f64; 4]> {
    if !h.is_finite() || !w.is_finite() || h < 0.0 || w < 0.0 {
        return Err(Error::InvalidArgument(
            "array dimensions must be finite and nonnegative".into(),
        ));
    }
    let [c, a, b, f, d, e] = transform;
    let (left, bottom, right, top) = if b == 0.0 && d == 0.0 {
        (c, f + h * e, c + w * a, f)
    } else {
        // Affine's product-first corner arithmetic defines numerical array
        // bounds; the outward certificate enclosure has a different purpose.
        let corners = [(0.0, 0.0), (0.0, h), (w, h), (w, 0.0)]
            .map(|(x, y)| (x * a + y * b + c, x * d + y * e + f));
        if corners
            .iter()
            .any(|&(x, y)| !x.is_finite() || !y.is_finite())
        {
            return Err(Error::Buffer("source array bounds overflow".into()));
        }
        (
            corners.iter().map(|p| p.0).fold(f64::INFINITY, f64::min),
            corners.iter().map(|p| p.1).fold(f64::INFINITY, f64::min),
            corners
                .iter()
                .map(|p| p.0)
                .fold(f64::NEG_INFINITY, f64::max),
            corners
                .iter()
                .map(|p| p.1)
                .fold(f64::NEG_INFINITY, f64::max),
        )
    };
    if [left, bottom, right, top].iter().any(|v| !v.is_finite()) {
        return Err(Error::Buffer("source array bounds overflow".into()));
    }
    Ok([left, bottom, right, top])
}

fn bounds_proxy(source: GeoGrid) -> Result<GeoGrid> {
    let (w, h) = (source.width as f64, source.height as f64);
    let [left, bottom, right, top] = array_bounds(source.transform, h, w)?;
    GeoGrid::new(
        source.width,
        source.height,
        [left, (right - left) / w, 0.0, top, 0.0, (bottom - top) / h],
    )
}

pub(crate) fn validate_geo_grid(grid: &GeoGrid, label: &str) -> Result<()> {
    if grid.width == 0 || grid.height == 0 {
        return Err(Error::InvalidArgument(format!(
            "{label} width and height must be nonzero"
        )));
    }
    validate_affine_transform(grid.transform, &format!("{label} transform"))
}

pub(crate) fn inverse_transform(transform: [f64; 6]) -> Result<[f64; 6]> {
    invert_affine_transform(transform, "source grid transform")
}

pub(crate) fn apply_transform(transform: [f64; 6], x: f64, y: f64) -> (f64, f64) {
    (
        transform[0] + transform[1] * x + transform[2] * y,
        transform[3] + transform[4] * x + transform[5] * y,
    )
}

/// Extent-free affine in native [c,a,b,f,d,e] pixel-corner order.
/// Construction requires finite coefficients and a resolved nonsingular linear
/// part. Evaluation uses binary64 X/Y units and rejects nonfinite inputs/results
/// with InvalidArgument. No CRS, pixels, CUDA context or file is required.
#[derive(Clone, Copy, Debug)]
pub struct AffineCoordinates {
    transform: [f64; 6],
}

impl AffineCoordinates {
    #[cfg(feature = "cuda")]
    pub(crate) const fn coefficients(self) -> [f64; 6] {
        self.transform
    }

    pub fn new(transform: [f64; 6]) -> Result<Self> {
        validate_affine_transform(transform, "coordinate transform")?;
        Ok(Self { transform })
    }

    /// Checked inverse; unrepresentable coefficients return InvalidArgument.
    pub fn inverse(self) -> Result<Self> {
        Ok(Self {
            transform: inverse_transform(self.transform)?,
        })
    }

    /// Apply the map without clipping or imposing an integer range.
    pub fn coordinate(self, x: f64, y: f64) -> Result<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::InvalidArgument("coordinates must be finite".into()));
        }
        let result = apply_transform(self.transform, x, y);
        if !result.0.is_finite() || !result.1.is_finite() {
            return Err(Error::InvalidArgument("affine coordinate overflow".into()));
        }
        Ok(result)
    }
}
