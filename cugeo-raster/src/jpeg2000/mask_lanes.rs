// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::Jpeg2000Source;
use crate::io::{BandMaskInfo, CudaMaskSampling, MaskGrid, MaskSourceKind};
use crate::{Error, Jpeg2000AffinePrepared, Jpeg2000Prepared, Jpeg2000Selection, Result};

pub(crate) type LaneMaskSpec = (BandMaskInfo, MaskGrid, CudaMaskSampling);

pub(crate) struct RecordCost {
    pub(crate) source_identity: usize,
    pub(crate) source_bytes: usize,
    pub(crate) plan_identity: usize,
    pub(crate) plan_bytes: usize,
    pub(crate) sampling_plan_identity: usize,
    pub(crate) sampling_plan_bytes: usize,
    pub(crate) prepared_bytes: usize,
    pub(crate) execution_bytes: usize,
}

fn facts(source: &Jpeg2000Source, band: usize, coverage: bool) -> Result<BandMaskInfo> {
    source.require_process()?;
    if band >= source.info().components {
        return Err(Error::InvalidArgument(
            "mask band index out of range".into(),
        ));
    }
    if coverage {
        Ok(BandMaskInfo {
            kind: MaskSourceKind::AllValid,
            flags: 0,
            storage_image: 0,
            storage_band: 0,
            nodata: None,
        })
    } else {
        source.mask_source(band)
    }
}

pub(crate) fn direct(
    source: &Jpeg2000Source,
    prepared: &Jpeg2000Prepared,
    selection: Jpeg2000Selection,
    band: usize,
    coverage: bool,
) -> Result<LaneMaskSpec> {
    prepared.require_source(source)?;
    let bounds = prepared
        .image()
        .resolution_bounds(selection.discard_levels())?;
    if selection.resolution_bounds() != bounds {
        return Err(Error::InvalidArgument(
            "JPEG2000 selection belongs to another source grid".into(),
        ));
    }
    prepared.validate_selection(selection)?;
    let window = selection.window();
    let grid = MaskGrid {
        width: bounds.width(),
        height: bounds.height(),
        scale: [1.0; 2],
        source: Some(crate::io::Window::new(
            window.x(),
            window.y(),
            window.width(),
            window.height(),
        )?),
    };
    let sampling = CudaMaskSampling {
        image: crate::RasterExtent::new(bounds.width(), bounds.height())?,
        output_shape: [window.height(), window.width()],
        destination_origin: [0; 2],
        destination_to_source: [window.x() as f64, 1.0, 0.0, window.y() as f64, 0.0, 1.0],
        physical_bounds: [0.0, 0.0, bounds.width() as f64, bounds.height() as f64],
        has_source: true,
    };
    Ok((facts(source, band, coverage)?, grid, sampling))
}

pub(crate) fn affine(
    source: &Jpeg2000Source,
    prepared: &Jpeg2000AffinePrepared,
    band: usize,
    coverage: bool,
) -> Result<LaneMaskSpec> {
    prepared.decoder().require_source(source)?;
    let plan = prepared.plan();
    project_affine(plan, facts(source, band, coverage)?)
}

pub(crate) fn project_affine(
    plan: &crate::Jpeg2000AffinePlan,
    facts: BandMaskInfo,
) -> Result<LaneMaskSpec> {
    if plan.executed_interpolation() != crate::Interpolation::Nearest {
        return Err(Error::Unsupported(
            "missing capability: non-nearest JPEG2000 lane masks".into(),
        ));
    }
    let destination = plan.destination_window();
    let shape = plan.source_shape();
    let roi = plan.selection().map(|selection| selection.window());
    let (height, width, _) = plan.destination_shape();
    let grid = MaskGrid {
        width: shape[1],
        height: shape[0],
        scale: [1.0; 2],
        source: roi
            .map(|window| {
                crate::io::Window::new(window.x(), window.y(), window.width(), window.height())
            })
            .transpose()?,
    };
    let sampling = CudaMaskSampling {
        image: crate::RasterExtent::new(shape[1], shape[0])?,
        output_shape: [height, width],
        destination_origin: [destination.x, destination.y],
        destination_to_source: plan.sampling_destination_to_source(),
        physical_bounds: plan
            .source_region()
            .map_or([0.0, 0.0, shape[1] as f64, shape[0] as f64], |region| {
                region.bounds
            }),
        has_source: roi.is_some(),
    };
    Ok((facts, grid, sampling))
}
