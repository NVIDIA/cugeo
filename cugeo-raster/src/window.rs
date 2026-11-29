// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checked pixel windows derived from source pixel-corner coordinates.
//!
//! Coordinates follow cugeo-raster's pixel contract: integer coordinates are pixel
//! corners and pixel `(row, column)` has its centre at
//! `(column + 0.5, row + 0.5)`.

use crate::{Error, Result};

/// Exclusive upper bound of the consecutive integer index range in `f64`.
const MAX_EXACT_F64_INTEGER: u128 = 1u128 << f64::MANTISSA_DIGITS;

/// Selected-image pixel-corner geometry. `output_shape` is optional `[height, width]`.
/// Integer storage APIs remain independent of this binary64 sampling interface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadGeometryRequest {
    pub window: [f64; 4],
    pub image: RasterExtent,
    pub output_shape: Option<[usize; 2]>,
    pub boundless: bool,
    pub fill_value: Option<f64>,
}

/// Normalized selected-image footprints in `[col_off, row_off, width, height]`
/// order. Empty output has no sampling map and requires no nonempty pixel view.
/// The map uses native/GDAL coefficient order and maps destination corners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadGeometry {
    pub requested: [f64; 4],
    pub effective: [f64; 4],
    pub coverage: [f64; 4],
    pub output_shape: [usize; 2],
    pub destination_to_source: Option<[f64; 6]>,
    pub boundless: bool,
    pub fill_value: Option<f64>,
    pub image: RasterExtent,
}

/// Validates finite endpoints and the exact binary64 coordinate envelope,
/// clips bounded reads, and derives output sizes with `floor(length + 0.5)`.
/// Explicit output dimensions must be nonzero. Empty-to-nonempty sampling is
/// a missing capability. Output area overflow is a buffer/resource error.
pub fn normalize_read_geometry(request: ReadGeometryRequest) -> Result<ReadGeometry> {
    let image = RasterExtent::new(request.image.width, request.image.height)?;
    let [col, row, width, height] = request.window;
    let end_col = col + width;
    let end_row = row + height;
    let limit = MAX_EXACT_F64_INTEGER as f64;
    if [col, row, width, height, end_col, end_row]
        .iter()
        .any(|value| !value.is_finite() || value.abs() > limit)
        || width < 0.0
        || height < 0.0
    {
        return Err(Error::InvalidArgument(
            "window requires finite nonnegative lengths and endpoints in the exact f64 coordinate envelope".into(),
        ));
    }
    let c0 = col.clamp(0.0, image.width as f64);
    let c1 = end_col.clamp(0.0, image.width as f64);
    let r0 = row.clamp(0.0, image.height as f64);
    let r1 = end_row.clamp(0.0, image.height as f64);
    let coverage = [c0, r0, c1 - c0, r1 - r0];
    let effective = if request.boundless {
        request.window
    } else {
        coverage
    };
    let output_shape = match request.output_shape {
        Some([h, w]) => {
            if h == 0 || w == 0 {
                return Err(Error::InvalidArgument(
                    "explicit output dimensions must be nonzero".into(),
                ));
            }
            if effective[2] == 0.0 || effective[3] == 0.0 {
                return Err(Error::Unsupported(
                    "missing capability: empty-to-nonempty read geometry".into(),
                ));
            }
            [h, w]
        }
        None => {
            let dimension = |length: f64| -> Result<usize> {
                let rounded = (length + 0.5).floor();
                if rounded >= usize::MAX as f64 {
                    return Err(Error::ResourceLimit(
                        "output dimension exceeds size_t".into(),
                    ));
                }
                Ok(rounded as usize)
            };
            [dimension(effective[3])?, dimension(effective[2])?]
        }
    };
    output_shape[0]
        .checked_mul(output_shape[1])
        .ok_or_else(|| Error::ResourceLimit("output area overflows size_t".into()))?;
    if output_shape
        .iter()
        .any(|value| *value as u128 > MAX_EXACT_F64_INTEGER)
    {
        return Err(Error::InvalidArgument(
            "output dimensions exceed the exact f64 coordinate range".into(),
        ));
    }
    let destination_to_source = if output_shape.contains(&0) {
        None
    } else {
        let map = [
            effective[0],
            effective[2] / output_shape[1] as f64,
            0.0,
            effective[1],
            0.0,
            effective[3] / output_shape[0] as f64,
        ];
        if map[1] == 0.0 || map[5] == 0.0 {
            return Err(Error::InvalidArgument(
                "read geometry source scale underflows binary64".into(),
            ));
        }
        Some(map)
    };
    Ok(ReadGeometry {
        requested: request.window,
        effective,
        coverage,
        output_shape,
        destination_to_source,
        boundless: request.boundless,
        fill_value: request.fill_value,
        image,
    })
}

impl ReadGeometry {
    /// Validates a nonempty integer destination rectangle within this globally
    /// normalized output. The sampling map and physical coverage stay global.
    pub fn destination_subwindow(self, window: PixelWindow) -> Result<PixelWindow> {
        let window = PixelWindow::new(window.x, window.y, window.width, window.height)?;
        let extent = RasterExtent::new(self.output_shape[1], self.output_shape[0])?;
        if !window.is_within(extent) {
            return Err(Error::InvalidArgument(
                "destination window is outside the normalized output".into(),
            ));
        }
        Ok(window)
    }

    /// Checked decode ROI enclosing contributing centers and the requested
    /// sampling halo, clipped at physical image edges. Empty output has none.
    pub fn source_window(self, footprint: SamplingFootprint) -> Result<Option<PixelWindow>> {
        let Some(map) = self.destination_to_source else {
            return Ok(None);
        };
        let [height, width] = self.output_shape;
        conservative_coordinate_window(
            CoordinateBounds::new(
                map[0] + 0.5 * map[1],
                map[0] + (width as f64 - 0.5) * map[1],
                map[3] + 0.5 * map[5],
                map[3] + (height as f64 - 0.5) * map[5],
            )?,
            self.image,
            footprint,
        )
    }
}

/// A non-empty raster extent used to clip source windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasterExtent {
    pub width: usize,
    pub height: usize,
}

impl RasterExtent {
    pub fn new(width: usize, height: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "raster extent must be non-empty".into(),
            ));
        }
        if width as u128 > MAX_EXACT_F64_INTEGER || height as u128 > MAX_EXACT_F64_INTEGER {
            return Err(Error::InvalidArgument(format!(
                "raster extent exceeds the exact f64 coordinate range ({MAX_EXACT_F64_INTEGER})"
            )));
        }
        Ok(Self { width, height })
    }

    pub fn pixels(self) -> Result<usize> {
        self.width
            .checked_mul(self.height)
            .ok_or_else(|| Error::ResourceLimit("raster pixel count overflows size_t".into()))
    }
}

/// A non-empty, half-open pixel window `[x, x + width) × [y, y + height)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelWindow {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl PixelWindow {
    /// Constructs a window and verifies that both half-open ends are
    /// representable. The window is not clipped to a raster extent.
    pub fn new(x: usize, y: usize, width: usize, height: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "pixel window must be non-empty".into(),
            ));
        }
        x.checked_add(width)
            .ok_or_else(|| Error::Buffer("pixel window x range overflows size_t".into()))?;
        y.checked_add(height)
            .ok_or_else(|| Error::Buffer("pixel window y range overflows size_t".into()))?;
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }

    pub fn checked_end_x(self) -> Option<usize> {
        self.x.checked_add(self.width)
    }

    pub fn checked_end_y(self) -> Option<usize> {
        self.y.checked_add(self.height)
    }

    pub fn pixels(self) -> Result<usize> {
        self.width
            .checked_mul(self.height)
            .ok_or_else(|| Error::ResourceLimit("pixel window area overflows size_t".into()))
    }

    pub fn is_within(self, extent: RasterExtent) -> bool {
        self.checked_end_x().is_some_and(|end| end <= extent.width)
            && self.checked_end_y().is_some_and(|end| end <= extent.height)
    }

    fn union(self, other: Self) -> Result<Self> {
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        let end_x = self
            .checked_end_x()
            .and_then(|left| other.checked_end_x().map(|right| left.max(right)))
            .ok_or_else(|| Error::Buffer("pixel window union x range overflows size_t".into()))?;
        let end_y = self
            .checked_end_y()
            .and_then(|top| other.checked_end_y().map(|bottom| top.max(bottom)))
            .ok_or_else(|| Error::Buffer("pixel window union y range overflows size_t".into()))?;
        Self::new(x, y, end_x - x, end_y - y)
    }
}

/// Source pixels that can contribute to one sampled coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingFootprint {
    /// Select `floor(source_coordinate)`.
    Nearest,
    /// Interpolate around `source_coordinate - 0.5`, excluding neighbors whose
    /// weight is exactly zero.
    Bilinear,
}

/// Finite source-coordinate bounds in pixel-corner coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoordinateBounds {
    pub minimum_x: f64,
    pub maximum_x: f64,
    pub minimum_y: f64,
    pub maximum_y: f64,
}

impl CoordinateBounds {
    pub fn new(minimum_x: f64, maximum_x: f64, minimum_y: f64, maximum_y: f64) -> Result<Self> {
        if [minimum_x, maximum_x, minimum_y, maximum_y]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(Error::InvalidArgument(
                "coordinate bounds must be finite".into(),
            ));
        }
        if minimum_x > maximum_x || minimum_y > maximum_y {
            return Err(Error::InvalidArgument(
                "coordinate bounds minima must not exceed maxima".into(),
            ));
        }
        Ok(Self {
            minimum_x,
            maximum_x,
            minimum_y,
            maximum_y,
        })
    }
}

/// Returns the exact clipped window needed by a single source coordinate.
///
/// Bilinear coordinates on an exact source-pixel centre include only that
/// pixel, matching the zero-weight-neighbor rule in the pixel contract.
pub fn exact_coordinate_window(
    x: f64,
    y: f64,
    extent: RasterExtent,
    footprint: SamplingFootprint,
) -> Result<Option<PixelWindow>> {
    if !x.is_finite() || !y.is_finite() {
        return Err(Error::InvalidArgument(
            "source coordinates must be finite".into(),
        ));
    }
    let (minimum_x, maximum_x) = exact_axis_footprint(x, footprint);
    let (minimum_y, maximum_y) = exact_axis_footprint(y, footprint);
    clipped_inclusive_window(minimum_x, maximum_x, minimum_y, maximum_y, extent)
}

/// Returns a clipped window that conservatively covers every coordinate in
/// the supplied bounds.
///
/// For bilinear interpolation this expands both coordinate extrema by half a
/// pixel before flooring. It may include a zero-weight neighbor and is thus
/// intentionally no smaller than an exact reduction of the coordinates.
pub fn conservative_coordinate_window(
    bounds: CoordinateBounds,
    extent: RasterExtent,
    footprint: SamplingFootprint,
) -> Result<Option<PixelWindow>> {
    let (minimum_x, maximum_x, minimum_y, maximum_y) = match footprint {
        SamplingFootprint::Nearest => (
            bounds.minimum_x.floor(),
            bounds.maximum_x.floor(),
            bounds.minimum_y.floor(),
            bounds.maximum_y.floor(),
        ),
        SamplingFootprint::Bilinear => (
            (bounds.minimum_x - 0.5).floor(),
            (bounds.maximum_x + 0.5).floor(),
            (bounds.minimum_y - 0.5).floor(),
            (bounds.maximum_y + 0.5).floor(),
        ),
    };
    clipped_inclusive_window(minimum_x, maximum_x, minimum_y, maximum_y, extent)
}

/// Result of reducing a status-bearing coordinate map to an exact source ROI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoordinateWindowReduction {
    pub window: Option<PixelWindow>,
    pub observed_count: usize,
    pub included_count: usize,
    pub outside_count: usize,
    pub rejected_status_count: usize,
    pub non_finite_count: usize,
}

/// Incrementally reduces coordinates without materializing an additional map.
///
/// Status `0` means the coordinate is eligible. Nonzero statuses take
/// precedence over coordinate inspection, allowing upstream stages to leave
/// undefined/non-finite coordinate storage without double-counting failures.
#[derive(Clone, Debug)]
pub struct CoordinateWindowAccumulator {
    extent: RasterExtent,
    footprint: SamplingFootprint,
    window: Option<PixelWindow>,
    observed_count: usize,
    included_count: usize,
    outside_count: usize,
    rejected_status_count: usize,
    non_finite_count: usize,
}

impl CoordinateWindowAccumulator {
    pub fn new(extent: RasterExtent, footprint: SamplingFootprint) -> Self {
        Self {
            extent,
            footprint,
            window: None,
            observed_count: 0,
            included_count: 0,
            outside_count: 0,
            rejected_status_count: 0,
            non_finite_count: 0,
        }
    }

    /// Adds one coordinate and its upstream status. Returns `true` when at
    /// least one in-bounds source pixel was incorporated into the ROI.
    pub fn push(&mut self, x: f64, y: f64, status: u8) -> Result<bool> {
        checked_increment(&mut self.observed_count, "coordinate observation count")?;
        if status != 0 {
            checked_increment(
                &mut self.rejected_status_count,
                "rejected coordinate status count",
            )?;
            return Ok(false);
        }
        if !x.is_finite() || !y.is_finite() {
            checked_increment(&mut self.non_finite_count, "non-finite coordinate count")?;
            return Ok(false);
        }
        let Some(window) = exact_coordinate_window(x, y, self.extent, self.footprint)? else {
            checked_increment(&mut self.outside_count, "outside coordinate count")?;
            return Ok(false);
        };
        self.window = Some(match self.window {
            Some(current) => current.union(window)?,
            None => window,
        });
        checked_increment(&mut self.included_count, "included coordinate count")?;
        Ok(true)
    }

    pub fn finish(self) -> CoordinateWindowReduction {
        CoordinateWindowReduction {
            window: self.window,
            observed_count: self.observed_count,
            included_count: self.included_count,
            outside_count: self.outside_count,
            rejected_status_count: self.rejected_status_count,
            non_finite_count: self.non_finite_count,
        }
    }
}

/// Exact floor of a binary64 pixel-corner coordinate, without bias or snapping.
/// The result remains binary64 to impose no consumer integer-width limit.
/// NaN and infinities retain their values; coordinate admission is separate.
pub fn floor_coordinate(coordinate: f64) -> f64 {
    coordinate.floor()
}

fn exact_axis_footprint(coordinate: f64, footprint: SamplingFootprint) -> (f64, f64) {
    match footprint {
        SamplingFootprint::Nearest => {
            let index = floor_coordinate(coordinate);
            (index, index)
        }
        SamplingFootprint::Bilinear => {
            let index = coordinate - 0.5;
            let lower = index.floor();
            let upper = if index == lower { lower } else { lower + 1.0 };
            (lower, upper)
        }
    }
}

fn clipped_inclusive_window(
    minimum_x: f64,
    maximum_x: f64,
    minimum_y: f64,
    maximum_y: f64,
    extent: RasterExtent,
) -> Result<Option<PixelWindow>> {
    if maximum_x < 0.0
        || maximum_y < 0.0
        || minimum_x >= extent.width as f64
        || minimum_y >= extent.height as f64
    {
        return Ok(None);
    }

    // Every value converted below is an integral f64 in the exactly
    // representable, nonnegative raster-index range established by extent.
    let x0 = minimum_x.max(0.0) as usize;
    let y0 = minimum_y.max(0.0) as usize;
    let x1 = maximum_x.min((extent.width - 1) as f64) as usize;
    let y1 = maximum_y.min((extent.height - 1) as f64) as usize;
    let width = x1
        .checked_sub(x0)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| Error::Internal("invalid clipped source x range".into()))?;
    let height = y1
        .checked_sub(y0)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| Error::Internal("invalid clipped source y range".into()))?;
    PixelWindow::new(x0, y0, width, height).map(Some)
}

fn checked_increment(value: &mut usize, name: &str) -> Result<()> {
    *value = value
        .checked_add(1)
        .ok_or_else(|| Error::ResourceLimit(format!("{name} overflows size_t")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extent(width: usize, height: usize) -> RasterExtent {
        RasterExtent::new(width, height).unwrap()
    }

    #[test]
    fn destination_subwindows_preserve_global_geometry_and_check_bounds() {
        let geometry = normalize_read_geometry(ReadGeometryRequest {
            window: [-2.0, -1.0, 32.0, 16.0],
            image: extent(32, 16),
            output_shape: Some([16, 31]),
            boundless: true,
            fill_value: Some(7.0),
        })
        .unwrap();
        let saved = geometry;
        for window in [
            PixelWindow::new(0, 0, 31, 16).unwrap(),
            PixelWindow::new(9, 4, 10, 12).unwrap(),
            PixelWindow::new(30, 15, 1, 1).unwrap(),
        ] {
            assert_eq!(geometry.destination_subwindow(window).unwrap(), window);
        }
        assert_eq!(geometry, saved);
        for window in [
            PixelWindow {
                x: 0,
                y: 0,
                width: 0,
                height: 1,
            },
            PixelWindow {
                x: 31,
                y: 0,
                width: 1,
                height: 1,
            },
            PixelWindow {
                x: 0,
                y: 16,
                width: 1,
                height: 1,
            },
        ] {
            assert!(matches!(
                geometry.destination_subwindow(window),
                Err(Error::InvalidArgument(_))
            ));
        }
        assert!(matches!(
            geometry.destination_subwindow(PixelWindow {
                x: usize::MAX,
                y: 0,
                width: 1,
                height: 1,
            }),
            Err(Error::Buffer(_))
        ));
    }

    #[test]
    fn read_geometry_clipping_fractional_centers_and_boundless_coverage() {
        let request = ReadGeometryRequest {
            window: [-2.0, -1.0, 4.0, 3.0],
            image: extent(5, 4),
            output_shape: None,
            boundless: false,
            fill_value: None,
        };
        let clipped = normalize_read_geometry(request).unwrap();
        assert_eq!(clipped.effective, [0.0, 0.0, 2.0, 2.0]);
        assert_eq!(clipped.output_shape, [2, 2]);
        assert_eq!(
            clipped.destination_to_source,
            Some([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        );
        let boundless = normalize_read_geometry(ReadGeometryRequest {
            boundless: true,
            ..request
        })
        .unwrap();
        assert_eq!(boundless.effective, request.window);
        assert_eq!(boundless.coverage, clipped.effective);
        assert_eq!(boundless.output_shape, [3, 4]);

        let fractional = normalize_read_geometry(ReadGeometryRequest {
            window: [0.75, 0.25, 2.5, 2.5],
            output_shape: Some([2, 3]),
            ..request
        })
        .unwrap();
        let map = fractional.destination_to_source.unwrap();
        for (j, expected) in [7.0 / 6.0, 2.0, 17.0 / 6.0].into_iter().enumerate() {
            assert!((map[0] + (j as f64 + 0.5) * map[1] - expected).abs() < 1e-12);
        }
        for (i, expected) in [7.0 / 8.0, 17.0 / 8.0].into_iter().enumerate() {
            assert!((map[3] + (i as f64 + 0.5) * map[5] - expected).abs() < 1e-12);
        }
        assert_eq!(
            fractional
                .source_window(SamplingFootprint::Nearest)
                .unwrap(),
            Some(PixelWindow::new(1, 0, 2, 3).unwrap())
        );
    }

    #[test]
    fn read_geometry_empty_rounding_and_invalid_are_distinct() {
        let request = ReadGeometryRequest {
            window: [0.0, 0.0, 0.0, 2.5],
            image: extent(5, 4),
            output_shape: None,
            boundless: false,
            fill_value: None,
        };
        let empty = normalize_read_geometry(request).unwrap();
        assert_eq!(empty.output_shape, [3, 0]);
        assert_eq!(empty.destination_to_source, None);
        assert_eq!(
            empty.source_window(SamplingFootprint::Bilinear).unwrap(),
            None
        );
        assert!(matches!(
            normalize_read_geometry(ReadGeometryRequest {
                output_shape: Some([1, 1]),
                ..request
            }),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            normalize_read_geometry(ReadGeometryRequest {
                output_shape: Some([0, 1]),
                ..request
            }),
            Err(Error::InvalidArgument(_))
        ));
        for window in [
            [0.0, 0.0, -1.0, 1.0],
            [f64::NAN, 0.0, 1.0, 1.0],
            [f64::MAX, 0.0, f64::MAX, 1.0],
            [9007199254740992.0, 0.0, 2.0, 1.0],
        ] {
            assert!(matches!(
                normalize_read_geometry(ReadGeometryRequest { window, ..request }),
                Err(Error::InvalidArgument(_))
            ));
        }
        assert!(matches!(
            normalize_read_geometry(ReadGeometryRequest {
                window: [0.0, 0.0, 1.0, 1.0],
                output_shape: Some([usize::MAX, 2]),
                ..request
            }),
            Err(Error::ResourceLimit(_))
        ));
    }

    #[test]
    fn exact_footprints_follow_pixel_centres_and_zero_weights() {
        assert_eq!(
            exact_coordinate_window(0.5, 0.5, extent(8, 8), SamplingFootprint::Bilinear).unwrap(),
            Some(PixelWindow::new(0, 0, 1, 1).unwrap())
        );
        assert_eq!(
            exact_coordinate_window(0.75, 1.25, extent(8, 8), SamplingFootprint::Bilinear).unwrap(),
            Some(PixelWindow::new(0, 0, 2, 2).unwrap())
        );
        assert_eq!(
            exact_coordinate_window(1.99, 2.01, extent(8, 8), SamplingFootprint::Nearest).unwrap(),
            Some(PixelWindow::new(1, 2, 1, 1).unwrap())
        );
    }

    #[test]
    fn conservative_bilinear_bounds_include_the_full_halo_and_clip() {
        let bounds = CoordinateBounds::new(0.5, 3.5, 0.5, 3.5).unwrap();
        assert_eq!(
            conservative_coordinate_window(bounds, extent(4, 4), SamplingFootprint::Bilinear)
                .unwrap(),
            Some(PixelWindow::new(0, 0, 4, 4).unwrap())
        );

        let interior = CoordinateBounds::new(2.5, 3.5, 4.5, 5.5).unwrap();
        assert_eq!(
            conservative_coordinate_window(interior, extent(10, 10), SamplingFootprint::Bilinear)
                .unwrap(),
            Some(PixelWindow::new(2, 4, 3, 3).unwrap())
        );
    }

    #[test]
    fn accumulator_ignores_failed_and_nonfinite_coordinates() {
        let mut accumulator =
            CoordinateWindowAccumulator::new(extent(8, 8), SamplingFootprint::Bilinear);
        assert!(accumulator.push(0.5, 0.5, 0).unwrap());
        assert!(!accumulator.push(f64::NAN, 4.0, 0).unwrap());
        assert!(!accumulator.push(f64::NAN, f64::INFINITY, 4).unwrap());
        assert!(!accumulator.push(-20.0, 2.0, 0).unwrap());
        assert!(accumulator.push(6.75, 6.75, 0).unwrap());

        assert_eq!(
            accumulator.finish(),
            CoordinateWindowReduction {
                window: Some(PixelWindow::new(0, 0, 8, 8).unwrap()),
                observed_count: 5,
                included_count: 2,
                outside_count: 1,
                rejected_status_count: 1,
                non_finite_count: 1,
            }
        );
    }

    #[test]
    fn checked_constructors_reject_empty_overflow_and_inexact_extents() {
        assert!(RasterExtent::new(0, 1).is_err());
        #[cfg(target_pointer_width = "64")]
        assert!(RasterExtent::new(MAX_EXACT_F64_INTEGER as usize + 1, 1).is_err());
        assert!(PixelWindow::new(0, 0, 0, 1).is_err());
        assert!(PixelWindow::new(usize::MAX, 0, 1, 1).is_err());
        assert!(CoordinateBounds::new(1.0, 0.0, 0.0, 1.0).is_err());
        assert!(CoordinateBounds::new(0.0, f64::INFINITY, 0.0, 1.0).is_err());
    }
}
