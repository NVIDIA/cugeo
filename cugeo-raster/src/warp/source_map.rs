// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    set_bit, AffinePlan, CoordinateWindowAccumulator, Error, Interpolation, PixelStatus, Raster,
    RasterExtent, RasterMut, Result, SamplingFootprint,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_host(
    plan: &AffinePlan,
    x: &[f64],
    y: &[f64],
    geometry_status: impl Fn(usize) -> PixelStatus,
    source: Option<&Raster<'_>>,
    source_origin: Option<(usize, usize)>,
    destination: &mut RasterMut<'_>,
    source_validity: Option<&[u8]>,
    mut destination_validity: Option<&mut [u8]>,
    status: &mut [PixelStatus],
) -> Result<()> {
    let count = destination
        .width
        .checked_mul(destination.height)
        .ok_or_else(|| Error::Buffer("source-map pixel count overflows".into()))?;
    if x.len() != count
        || y.len() != count
        || status.len() < count
        || destination.bands != plan.bands
        || destination.dtype != plan.dtype
        || destination_validity
            .as_ref()
            .is_some_and(|bits| bits.len() < count.div_ceil(8))
    {
        return Err(Error::Buffer(
            "source map and output extents disagree".into(),
        ));
    }
    let footprint = match plan.sampling() {
        Interpolation::Nearest => SamplingFootprint::Nearest,
        Interpolation::Bilinear => SamplingFootprint::Bilinear,
    };
    let mut reduction = CoordinateWindowAccumulator::new(
        RasterExtent::new(plan.source_width, plan.source_height)?,
        footprint,
    );
    for index in 0..count {
        if geometry_status(index) == PixelStatus::Valid
            && x[index] >= 0.
            && y[index] >= 0.
            && x[index] < plan.source_width as f64
            && y[index] < plan.source_height as f64
        {
            reduction.push(x[index], y[index], 0)?;
        }
    }
    let required = reduction.finish().window;
    match (source, source_origin) {
        (Some(source), Some((ox, oy))) => {
            let right = ox
                .checked_add(source.width)
                .ok_or_else(|| Error::Buffer("source ROI end overflows".into()))?;
            let bottom = oy
                .checked_add(source.height)
                .ok_or_else(|| Error::Buffer("source ROI end overflows".into()))?;
            if right > plan.source_width
                || bottom > plan.source_height
                || source.bands != plan.bands
                || source.dtype != plan.dtype
            {
                return Err(Error::InvalidArgument(
                    "source ROI does not match the full-source frame".into(),
                ));
            }
            if required.is_some_and(|w| {
                ox > w.x || oy > w.y || right < w.x + w.width || bottom < w.y + w.height
            }) {
                return Err(Error::Buffer(
                    "source ROI omits required sampling contributors".into(),
                ));
            }
            if source_validity
                .is_some_and(|bits| bits.len() < (source.width * source.height).div_ceil(8))
            {
                return Err(Error::Buffer("source ROI validity is too short".into()));
            }
        }
        (None, None) if required.is_none() && source_validity.is_none() => {}
        _ => {
            return Err(Error::Buffer(
                "source-map ROI is missing or inconsistent".into(),
            ))
        }
    }
    for index in 0..count {
        let output = (index / destination.width, index % destination.width);
        let cause = geometry_status(index);
        let outside = !(x[index] >= 0.
            && y[index] >= 0.
            && x[index] < plan.source_width as f64
            && y[index] < plan.source_height as f64);
        let value = if cause != PixelStatus::Valid || outside {
            unsafe {
                plan.fill(destination, output.0, output.1);
            }
            if cause != PixelStatus::Valid {
                cause
            } else {
                PixelStatus::OutsideSource
            }
        } else {
            let source = source.expect("admitted source map has an ROI");
            let origin = source_origin.expect("admitted source map has an ROI origin");
            let coordinate = (x[index] - origin.0 as f64, y[index] - origin.1 as f64);
            unsafe {
                match plan.sampling() {
                    Interpolation::Nearest => plan.sample_nearest(
                        source,
                        destination,
                        source_validity,
                        output,
                        coordinate,
                    ),
                    Interpolation::Bilinear => plan.sample_bilinear(
                        source,
                        destination,
                        source_validity,
                        output,
                        coordinate,
                    ),
                }
            }
        };
        status[index] = value;
        if let Some(bits) = destination_validity.as_deref_mut() {
            set_bit(bits, index, value == PixelStatus::Valid);
        }
    }
    Ok(())
}
