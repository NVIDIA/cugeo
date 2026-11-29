// SPDX-FileCopyrightText: Copyright (c) 2002, i3 - information integration and imaging Fort Collin, CO
// SPDX-FileCopyrightText: Copyright (c) 2008-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2021, CLS
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The suggested grid is adapted from GDAL v3.8.4 alg/gdaltransformer.cpp
// (GDALSuggestedWarpOutput2); see THIRD_PARTY_NOTICES.md.

use super::{
    dimension, inverse_transform, output_grid, resolution, sampled_bounds, validate_bounds,
    validate_geo_grid, Operation, BATCH,
};
use crate::tiff::writer_session::{writer_repeat, writer_vec, WriterVec};
use crate::{Error, GeoGrid, Result};

/// Override the completed suggested grid while retaining its upper-left anchor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GridOverride {
    None,
    Resolution([f64; 2]),
    Dimensions { width: usize, height: usize },
}

pub(crate) fn override_grid(grid: GeoGrid, request: GridOverride) -> Result<GeoGrid> {
    let [c, a, b, f, d, e] = grid.transform;
    match request {
        GridOverride::None => Ok(grid),
        GridOverride::Resolution([xres, yres]) => {
            resolution([xres, yres])?;
            output_grid(
                dimension((grid.width as f64 * (a / xres)).ceil())?,
                dimension((grid.height as f64 * (e / (-yres))).ceil())?,
                [c, xres, b, f, d, -yres],
            )
        }
        GridOverride::Dimensions { width, height } => {
            if width == 0 || height == 0 {
                return Err(Error::InvalidArgument(
                    "destination dimensions must be positive".into(),
                ));
            }
            let a = a * (grid.width as f64 / width as f64);
            let e = e * (grid.height as f64 / height as f64);
            if a == 0.0 || e == 0.0 {
                return Err(Error::Buffer("destination scales underflow".into()));
            }
            output_grid(width, height, [c, a, b, f, d, e])
        }
    }
}

/// Source pixels to target world and back. Coordinate models supply this seam;
/// extent, scale, dimension and override arithmetic stay in the grid owner.
pub(crate) trait Mapping {
    fn forward(&self, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>>;
    fn inverse(&self, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>>;
    fn certify_inverse(&self, rectangle: [f64; 4]) -> Result<()>;
}

fn checked_rows(points: &[[f64; 2]], valid: WriterVec<bool>) -> Result<WriterVec<bool>> {
    if valid.len() != points.len() {
        return Err(Error::Internal(
            "planning coordinate status population differs".into(),
        ));
    }
    if points
        .iter()
        .zip(&valid)
        .any(|(p, &valid)| valid && p.iter().any(|v| !v.is_finite()))
    {
        return Err(Error::Unsupported(
            "unsupported domain: nonfinite planning coordinate".into(),
        ));
    }
    Ok(valid)
}
fn forward(mapping: &impl Mapping, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>> {
    let valid = mapping.forward(points)?;
    checked_rows(points, valid)
}
fn inverse(mapping: &impl Mapping, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>> {
    let valid = mapping.inverse(points)?;
    checked_rows(points, valid)
}

struct AffineMapping {
    source: GeoGrid,
    inverse_source: [f64; 6],
    forward: Operation,
    inverse: Operation,
}

pub(super) fn map_points(
    points: &mut [[f64; 2]],
    operation: &Operation,
    before: Option<[f64; 6]>,
    after: Option<[f64; 6]>,
) -> Result<()> {
    let (mut x, mut y) = ([0.0; BATCH], [0.0; BATCH]);
    for chunk in points.chunks_mut(BATCH) {
        for (i, point) in chunk.iter().enumerate() {
            let p = before.map_or((point[0], point[1]), |t| {
                super::apply_transform(t, point[0], point[1])
            });
            (x[i], y[i]) = p;
        }
        operation.transform(&mut x[..chunk.len()], &mut y[..chunk.len()])?;
        for (i, point) in chunk.iter_mut().enumerate() {
            let p = after.map_or((x[i], y[i]), |t| super::apply_transform(t, x[i], y[i]));
            if !p.0.is_finite() || !p.1.is_finite() {
                return Err(Error::Unsupported(
                    "unsupported domain: affine coordinate recovery failed".into(),
                ));
            }
            *point = [p.0, p.1];
        }
    }
    Ok(())
}

impl Mapping for AffineMapping {
    fn forward(&self, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>> {
        map_points(points, &self.forward, Some(self.source.transform), None)?;
        flags(points.len(), true)
    }
    fn inverse(&self, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>> {
        map_points(points, &self.inverse, None, Some(self.inverse_source))?;
        flags(points.len(), true)
    }
    fn certify_inverse(&self, rectangle: [f64; 4]) -> Result<()> {
        if rectangle.iter().any(|v| !v.is_finite()) {
            return Err(Error::Buffer("inverse-check extent overflows".into()));
        }
        self.inverse.certify(rectangle)
    }
}

fn points(count: usize) -> Result<WriterVec<[f64; 2]>> {
    writer_repeat([0.0; 2], count)
}

fn extend(bounds: &mut [f64; 4], p: [f64; 2]) {
    bounds[0] = bounds[0].min(p[0]);
    bounds[1] = bounds[1].min(p[1]);
    bounds[2] = bounds[2].max(p[0]);
    bounds[3] = bounds[3].max(p[1]);
}

pub(super) fn flags(count: usize, value: bool) -> Result<WriterVec<bool>> {
    writer_repeat(value, count)
}

fn envelope(points: &[[f64; 2]], valid: &[bool]) -> [f64; 4] {
    let mut result = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for (&point, &valid) in points.iter().zip(valid) {
        if valid {
            extend(&mut result, point);
        }
    }
    result
}

fn edge_point(index: usize, n: usize, width: f64, height: f64) -> [f64; 2] {
    let mut ratio = (index % (n + 1)) as f64 * (1.0 / n as f64);
    if ratio > 0.99 {
        ratio = 1.0;
    }
    match index / (n + 1) {
        0 => [ratio * width, 0.0],
        1 => [ratio * width, height],
        2 => [0.0, ratio * height],
        _ => [width, ratio * height],
    }
}

fn border_adjusts(
    mapping: &impl Mapping,
    bounds: [f64; 4],
    width: usize,
    height: usize,
    sx: f64,
    sy: f64,
    right: bool,
) -> Result<bool> {
    let [left, bottom, east, top] = bounds;
    let rectangle = if right {
        [east, bottom, east, top]
    } else {
        [left, bottom, east, bottom]
    };
    mapping.certify_inverse(rectangle)?;
    let mut samples = [[0.0; 2]; 21];
    let mut ratio = 0.0;
    for p in &mut samples {
        if ratio > 0.99 {
            ratio = 1.0;
        }
        *p = if right {
            [east, top - sy * ratio * height as f64]
        } else {
            [left + sx * ratio * width as f64, bottom]
        };
        ratio += 0.05;
    }
    inverse(mapping, &mut samples)?;
    forward(mapping, &mut samples)?;
    let mut all_bad = true;
    let mut ratio = 0.0;
    for p in samples {
        // The reference's comparison loop retains the accumulated fraction,
        // including its last value just beyond one; generation alone snaps it.
        let expected = if right {
            [east, top - sy * ratio * height as f64]
        } else {
            [left + sx * ratio * width as f64, bottom]
        };
        all_bad &= (p[0] - expected[0]).abs() > sx || (p[1] - expected[1]).abs() > sy;
        ratio += 0.05;
    }
    Ok(all_bad)
}

pub(crate) fn suggest(
    mapping: &impl Mapping,
    width: usize,
    height: usize,
    augment: impl Fn() -> Result<Option<[f64; 4]>>,
    geographic_clamp: bool,
) -> Result<GeoGrid> {
    let (w, h) = (width as f64, height as f64);
    let n = ((width.min(height) as f64 / 50.0 + 0.5).floor() as usize).clamp(20, 100);
    let mut samples = points(4 * (n + 1))?;
    for (i, p) in samples.iter_mut().enumerate() {
        *p = edge_point(i, n, w, h);
    }
    let mut valid = forward(mapping, &mut samples)?;
    let mut recovered = points(samples.len())?;
    recovered.copy_from_slice(&samples);
    let mut lattice = valid.contains(&false);
    if !lattice {
        for p in &samples {
            mapping.certify_inverse([p[0], p[1], p[0], p[1]])?;
        }
        let inverse_valid = inverse(mapping, &mut recovered)?;
        lattice = inverse_valid
            .iter()
            .zip(&recovered)
            .enumerate()
            .any(|(i, (&valid, p))| {
                let expected = edge_point(i, n, w, h);
                !valid
                    || (p[0] - expected[0]).abs() > w / n as f64
                    || (p[1] - expected[1]).abs() > h / n as f64
            });
    }
    if lattice {
        samples = points((n + 1) * (n + 1))?;
        for (i, p) in samples.iter_mut().enumerate() {
            let ratio = |k| {
                if k == n {
                    1.0
                } else {
                    k as f64 * (1.0 / n as f64)
                }
            };
            *p = [ratio(i % (n + 1)) * w, ratio(i / (n + 1)) * h];
        }
        valid = forward(mapping, &mut samples)?;
    }
    if valid.iter().filter(|&&v| v).count() < 10 {
        return Err(Error::Unsupported(
            "unsupported domain: fewer than ten usable planning samples".into(),
        ));
    }
    let mut bounds = envelope(&samples, &valid);
    struct Bracket {
        lo: f64,
        hi: f64,
        y: f64,
        before: f64,
        after: f64,
        invalid_before: bool,
        invalid_after: bool,
    }
    let mut brackets = writer_vec(samples.len())?;
    for i in 0..samples.len() {
        let (xi, yi) = if lattice {
            (i % (n + 1), i / (n + 1))
        } else if i < 2 * (n + 1) {
            (i % (n + 1), if i < n + 1 { 0 } else { n })
        } else {
            (0, 0)
        };
        if xi == 0 || (!valid[i - 1] && !valid[i]) {
            continue;
        }
        brackets.push(Bracket {
            lo: (xi - 1) as f64 * w / n as f64,
            hi: xi as f64 * w / n as f64,
            y: yi as f64 * h / n as f64,
            before: samples[i - 1][0],
            after: samples[i][0],
            invalid_before: !valid[i - 1],
            invalid_after: !valid[i],
        })?;
    }
    for _ in 0..16 {
        brackets.retain(|b| b.invalid_before || b.invalid_after || b.before * b.after < 0.0);
        if brackets.is_empty() {
            break;
        }
        let mut queries = points(brackets.len())?;
        for (p, b) in queries.iter_mut().zip(&brackets) {
            *p = [(b.lo + b.hi) / 2.0, b.y];
        }
        let success = forward(mapping, &mut queries)?;
        for ((b, p), ok) in brackets.iter_mut().zip(queries).zip(success) {
            let mid = (b.lo + b.hi) / 2.0;
            if ok {
                extend(&mut bounds, p);
                if b.invalid_before || b.before * p[0] < 0.0 {
                    b.invalid_after = false;
                    b.hi = mid;
                    b.after = p[0];
                } else {
                    b.invalid_before = false;
                    b.lo = mid;
                    b.before = p[0];
                }
            } else if b.invalid_before {
                b.lo = mid;
            } else if b.invalid_after {
                b.hi = mid;
            } else {
                b.before = 0.0;
                b.after = 0.0;
            }
        }
    }
    if let Some(extra) = augment()? {
        extend(&mut bounds, [extra[0], extra[1]]);
        extend(&mut bounds, [extra[2], extra[3]]);
    }
    let endpoints = valid[0] && *valid.last().unwrap();
    let mut dx = if endpoints {
        samples.last().unwrap()[0] - samples[0][0]
    } else {
        0.0
    };
    let mut dy = if endpoints {
        samples.last().unwrap()[1] - samples[0][1]
    } else {
        0.0
    };
    if dx == 0.0 || dy == 0.0 {
        dx = bounds[2] - bounds[0];
        dy = bounds[3] - bounds[1];
    }
    let scale = (dx * dx + dy * dy).sqrt() / (w * w + h * h).sqrt();
    if !scale.is_finite() || (scale == 0.0 && (dx != 0.0 || dy != 0.0)) {
        return Err(Error::Buffer("suggested scale is not representable".into()));
    }
    if scale == 0.0 {
        return Err(Error::Unsupported(
            "unsupported domain: empty suggested footprint".into(),
        ));
    }
    let (columns, rows) = (
        (bounds[2] - bounds[0]) / scale,
        (bounds[3] - bounds[1]) / scale,
    );
    if !columns.is_finite()
        || !rows.is_finite()
        || columns > f64::from(i32::MAX - 1)
        || rows > f64::from(i32::MAX - 1)
    {
        return Err(Error::ResourceLimit(
            "suggested dimensions exceed their representation".into(),
        ));
    }
    let (width, height) = (
        dimension((columns + 0.5).floor())?,
        dimension((rows + 0.5).floor())?,
    );
    let (mut sx, mut sy) = (scale, scale);
    for ratio in [0.0, 0.001, 0.01, 0.1, 1.0] {
        let trial = sx - sx * ratio / width as f64;
        let trial_bounds = [
            bounds[0],
            bounds[3] - height as f64 * sy,
            bounds[0] + width as f64 * trial,
            bounds[3],
        ];
        if !border_adjusts(mapping, trial_bounds, width, height, trial, sy, true)? {
            sx = trial;
            break;
        }
    }
    for ratio in [0.0, 0.001, 0.01, 0.1, 1.0] {
        let trial = sy - sy * ratio / height as f64;
        let trial_bounds = [
            bounds[0],
            bounds[3] - height as f64 * trial,
            bounds[0] + width as f64 * sx,
            bounds[3],
        ];
        if !border_adjusts(mapping, trial_bounds, width, height, sx, trial, false)? {
            sy = trial;
            break;
        }
    }
    if geographic_clamp {
        if (bounds[2] <= 180.0 && bounds[0] + width as f64 * sx > 180.0) || bounds[2] == 180.0 {
            sx = (180.0 - bounds[0]) / width as f64;
        }
        if bounds[1] >= -90.0 && bounds[3] - height as f64 * sy < -90.0 {
            sy = (bounds[3] + 90.0) / height as f64;
        }
    }
    if sx <= 0.0 || sy <= 0.0 {
        return Err(Error::Unsupported(
            "unsupported domain: degenerate suggested scale".into(),
        ));
    }
    output_grid(width, height, [bounds[0], sx, 0.0, bounds[3], 0.0, -sy])
}

fn with_operation(source: GeoGrid, operation: Operation, request: GridOverride) -> Result<GeoGrid> {
    validate_geo_grid(&source, "source planning grid")?;
    let inverse_source = inverse_transform(source.transform)?;
    operation.certify(super::domain::source_rectangle(source)?)?;
    let inverse = operation.inverse()?;
    let augment = !operation.same_crs && source.transform[2] == 0.0 && source.transform[4] == 0.0;
    let geographic_clamp = operation.target_geographic && !operation.source_geographic;
    let mapping = AffineMapping {
        source,
        inverse_source,
        forward: operation,
        inverse,
    };
    let result = suggest(
        &mapping,
        source.width,
        source.height,
        || {
            if !augment {
                return Ok(None);
            }
            let a = source.coordinate(0.0, 0.0);
            let b = source.coordinate(source.width as f64, source.height as f64);
            sampled_bounds(
                &mapping.forward,
                [a.0.min(b.0), a.1.min(b.1), a.0.max(b.0), a.1.max(b.1)],
                2,
            )
            .map(Some)
        },
        geographic_clamp,
    )?;
    override_grid(result, request)
}

/// Suggest a finite host grid from a pixel-corner planning affine and complete
/// CRSs in traditional X/Y units. The retained operation certifies the closed
/// source and inverse-check domains. Any required failed row is Unsupported;
/// invalid source/inversion is InvalidArgument and overflow/allocation is Buffer.
/// Counts use upward-half nearest rounding; overrides retain the rounded extent.
/// use_bounds_proxy derives numerical array bounds from the source affine;
/// both its original rectangle and the proxy are certified by the same owner.
pub fn suggested_output(
    source: GeoGrid,
    use_bounds_proxy: bool,
    source_crs: &str,
    target_crs: &str,
    request: GridOverride,
) -> Result<GeoGrid> {
    let operation = Operation::for_suggestion(source_crs, target_crs)?;
    let source = if use_bounds_proxy {
        validate_geo_grid(&source, "source grid")?;
        inverse_transform(source.transform)?;
        operation.certify(super::domain::source_rectangle(source)?)?;
        super::bounds_proxy(source)?
    } else {
        source
    };
    with_operation(source, operation, request)
}

/// Construct the north-up planning proxy natively from ordered outer bounds,
/// then apply the same suggestion as suggested_output. No source image affine
/// or pixels are modified. A crossing geographic interval is Unsupported;
/// nonfinite/reversed/collapsed bounds or a nonrepresentable inverse are invalid.
pub fn calculate_default_transform(
    width: usize,
    height: usize,
    bounds: [f64; 4],
    source_crs: &str,
    target_crs: &str,
    request: GridOverride,
) -> Result<GeoGrid> {
    let operation = Operation::for_suggestion(source_crs, target_crs)?;
    validate_bounds(bounds, operation.source_geographic)?;
    let [left, bottom, right, top] = bounds;
    let xscale = (right - left) / width as f64;
    let yscale = (bottom - top) / height as f64;
    if width != 0 && height != 0 && (!xscale.is_finite() || !yscale.is_finite()) {
        return Err(Error::Buffer("source planning extent overflows".into()));
    }
    let source = GeoGrid::new(width, height, [left, xscale, 0.0, top, 0.0, yscale])?;
    with_operation(source, operation, request)
}

#[cfg(feature = "cuda")]
struct GeolocationMapping<'p, 'g> {
    geometry: &'p crate::geolocation::planning_cuda::Planning<'g>,
    forward: Operation,
    inverse: Operation,
}

#[cfg(feature = "cuda")]
impl GeolocationMapping<'_, '_> {
    fn project(
        geometry: &crate::geolocation::planning_cuda::Planning<'_>,
        points: &mut [[f64; 2]],
        mut valid: WriterVec<bool>,
        operation: &Operation,
    ) -> Result<WriterVec<bool>> {
        let (mut x, mut y) = ([0.; BATCH], [0.; BATCH]);
        for (chunk, flags) in points.chunks_mut(BATCH).zip(valid.chunks_mut(BATCH)) {
            for (i, p) in chunk.iter().enumerate() {
                x[i] = p[0];
                y[i] = p[1];
            }
            geometry.record_coordinates(chunk.len())?;
            let transformed =
                operation.transform_rows(&mut x[..chunk.len()], &mut y[..chunk.len()])?;
            for i in 0..chunk.len() {
                flags[i] &= transformed[i];
                chunk[i] = if flags[i] {
                    [x[i], y[i]]
                } else {
                    [f64::INFINITY; 2]
                };
            }
        }
        checked_rows(points, valid)
    }
}

#[cfg(feature = "cuda")]
impl Mapping for GeolocationMapping<'_, '_> {
    fn forward(&self, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>> {
        let valid = self.geometry.forward(points)?;
        Self::project(self.geometry, points, valid, &self.forward)
    }
    fn inverse(&self, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>> {
        let mut valid = Self::project(
            self.geometry,
            points,
            flags(points.len(), true)?,
            &self.inverse,
        )?;
        let recovered = self.geometry.inverse(points)?;
        for (a, b) in valid.iter_mut().zip(recovered) {
            *a &= b;
        }
        Ok(valid)
    }
    fn certify_inverse(&self, rectangle: [f64; 4]) -> Result<()> {
        if rectangle.iter().any(|v| !v.is_finite()) {
            return Err(Error::Buffer("inverse-check extent overflows".into()));
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn with_geolocation(
    geometry: &crate::geolocation::planning_cuda::Planning<'_>,
    width: usize,
    height: usize,
    source_crs: &str,
    target_crs: &str,
    request: GridOverride,
) -> Result<GeoGrid> {
    let forward = Operation::for_suggestion(source_crs, target_crs)?;
    let inverse = forward.inverse()?;
    let mapping = GeolocationMapping {
        geometry,
        forward,
        inverse,
    };
    let grid = suggest(
        &mapping,
        width,
        height,
        || {
            let mut extrema = geometry.info.extrema;
            let valid = GeolocationMapping::project(
                geometry,
                &mut extrema,
                flags(4, true)?,
                &mapping.forward,
            )?;
            Ok(valid.contains(&true).then(|| envelope(&extrema, &valid)))
        },
        false,
    )?;
    override_grid(grid, request)
}
