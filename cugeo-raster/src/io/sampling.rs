// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{ReadBatchReceipt, Window};
use crate::{
    normalize_read_geometry, Error, Interpolation, ReadGeometry, ReadGeometryRequest, Result,
    SamplingFootprint,
};

/// Selected-image scalar sampling geometry. Storage ROIs include the halo and
/// retain their origin independently of the requested fractional footprint.
#[derive(Clone, Copy, Debug)]
pub struct ReadSampling {
    pub geometry: ReadGeometry,
    pub interpolation: Interpolation,
    pub source: Option<Window>,
}

impl ReadSampling {
    pub fn new(request: ReadGeometryRequest, interpolation: Interpolation) -> Result<Self> {
        let geometry = normalize_sampling(
            request,
            interpolation,
            [1.0; 2],
            interpolation == Interpolation::Nearest,
            true,
        )?;
        let interpolation = crate::warp::imagery_interpolation(
            interpolation,
            geometry.image.width,
            geometry.image.height,
        );
        let footprint = match interpolation {
            Interpolation::Nearest => SamplingFootprint::Nearest,
            Interpolation::Bilinear => SamplingFootprint::Bilinear,
        };
        let source = geometry
            .source_window(footprint)?
            .map(|w| Window::new(w.x, w.y, w.width, w.height))
            .transpose()?;
        Ok(Self {
            geometry,
            interpolation,
            source,
        })
    }
}

/// Normalize in the explicitly selected image frame; admit reductions only
/// after mapping its source spans into the actual decoder sampling grid.
/// Bounded fill requires the caller's per-band mask composition.
pub(crate) fn normalize_sampling(
    request: ReadGeometryRequest,
    interpolation: Interpolation,
    selected_scale: [f64; 2],
    bounded_mask_fill: bool,
    integer_bilinear_reductions: bool,
) -> Result<ReadGeometry> {
    let geometry = normalize_read_geometry(request)?;
    let integer = request.window.iter().all(|v| v.fract() == 0.0);
    if geometry.boundless && (!integer || interpolation != Interpolation::Nearest) {
        return Err(Error::Unsupported(
            "missing capability: fractional boundless or boundless bilinear read".into(),
        ));
    }
    if !geometry.boundless && geometry.fill_value.is_some() && !bounded_mask_fill {
        return Err(Error::Unsupported(
            "missing capability: bounded explicit fill requires per-band mask composition".into(),
        ));
    }
    if let Some(map) = geometry.destination_to_source {
        let new_geometry = !integer || geometry.requested != geometry.effective;
        if (new_geometry || !integer_bilinear_reductions)
            && interpolation == Interpolation::Bilinear
            && (map[1] * selected_scale[0] > 1.0 || map[5] * selected_scale[1] > 1.0)
        {
            return Err(Error::Unsupported(
                "missing capability: bilinear reduction in the selected read route".into(),
            ));
        }
    }
    Ok(geometry)
}

/// Synchronous host scalar read facts. `staging_bytes` counts the complete
/// retained decoded backing and bounds temporary resolved-mask decode work;
/// `decode` reports the integer storage operation. Output bytes use the
/// destination sample size.
#[derive(Debug)]
pub struct ScalarReadReceipt {
    pub sampling: ReadSampling,
    pub decode: Option<ReadBatchReceipt>,
    pub staging_bytes: usize,
    pub output_bytes: usize,
    pub sampling_executed: bool,
    pub completion: super::ReadBatchCompletion,
    pub selection_bytes: usize,
}
