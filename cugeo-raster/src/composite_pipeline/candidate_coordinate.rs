// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn read_candidate_window(
    field: &crate::scene::SceneRasterFieldSource,
    window: SourceWindow,
    kind: CandidateFieldKind,
    auxiliary_source: &mut AlignedBuffer,
    receipt: &mut PipelineReceipt,
) -> Result<(DataType, Option<f64>, usize)> {
    let (source, image_index) = field.as_native_tiff();
    let image = &source.info().images[image_index];
    let dtype = field.dtype();
    let read_plan = tiff_window_plan(image, window)?;
    let bytes = native_bytes(window.width, window.height, 1, dtype)?;
    let read_start = Instant::now();
    {
        let mut destination = auxiliary_source.raster_mut_region(
            window.width,
            window.height,
            1,
            dtype,
            PixelBounds::new(0, 0, window.width, window.height)?,
        )?;
        source.read_host(
            image_index,
            [window.x, window.y, window.width, window.height],
            &mut destination,
        )?;
    }
    receipt.stages.storage_read.record(
        read_start.elapsed(),
        selected_bytes_usize(read_plan)?,
        bytes,
    )?;
    receipt.source_windows.record(Some(window));
    receipt.source_windows.record_tiff(read_plan);
    match kind {
        CandidateFieldKind::Validity => receipt.candidate_fields.validity_reads += 1,
        CandidateFieldKind::Qa => receipt.candidate_fields.qa_reads += 1,
        CandidateFieldKind::Quality => receipt.candidate_fields.quality_reads += 1,
        CandidateFieldKind::Index => receipt.candidate_fields.index_reads += 1,
    }
    Ok((dtype, source.info().nodata, bytes))
}

struct CoordinateCandidateBuffers<'a> {
    auxiliary_source: &'a mut AlignedBuffer,
    mapped: &'a mut AlignedBuffer,
    candidate_status: &'a mut [CandidateStatus],
    candidate_validity: &'a mut [u8],
    candidate_qa: &'a mut [u32],
    candidate_quality: &'a mut [f64],
    candidate_index: &'a mut [f64],
    geometry_status: &'a mut [PixelStatus],
}

#[allow(clippy::too_many_arguments)]
fn prepare_coordinate_candidate_sources(
    scene: &RegisteredScene,
    tile: PixelBounds,
    local: PixelBounds,
    source_x: &[f64],
    source_y: &[f64],
    initial_status: ScalarCoordinateStatus<'_>,
    dynamic_capacity: bool,
    buffers: &mut CoordinateCandidateBuffers<'_>,
    receipt: &mut PipelineReceipt,
) -> Result<()> {
    let candidates = scene.source().candidate_sources();
    if let Some(validity) = candidates.validity.as_ref() {
        prepare_coordinate_candidate_field(
            validity.field(),
            CandidateFieldKind::Validity,
            Some(validity.rule()),
            tile,
            local,
            source_x,
            source_y,
            initial_status,
            dynamic_capacity,
            buffers,
            receipt,
        )?;
    }
    for (field, kind) in [
        (candidates.qa.as_ref(), CandidateFieldKind::Qa),
        (candidates.quality.as_ref(), CandidateFieldKind::Quality),
        (candidates.index.as_ref(), CandidateFieldKind::Index),
    ] {
        if let Some(field) = field {
            prepare_coordinate_candidate_field(
                field,
                kind,
                None,
                tile,
                local,
                source_x,
                source_y,
                initial_status,
                dynamic_capacity,
                buffers,
                receipt,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_coordinate_candidate_field(
    field: &crate::scene::SceneRasterFieldSource,
    kind: CandidateFieldKind,
    validity_rule: Option<crate::scene::SceneValidityRule>,
    tile: PixelBounds,
    local: PixelBounds,
    source_x: &[f64],
    source_y: &[f64],
    initial_status: ScalarCoordinateStatus<'_>,
    dynamic_capacity: bool,
    buffers: &mut CoordinateCandidateBuffers<'_>,
    receipt: &mut PipelineReceipt,
) -> Result<()> {
    let interpolation = field.mapped_interpolation().ok_or_else(|| {
        Error::Internal("mapped scalar field lost its interpolation policy".into())
    })?;
    let source_shape = field.shape();
    let window = coordinate_window(
        source_x,
        source_y,
        &initial_status,
        source_shape,
        interpolation,
    )?;
    #[cfg(feature = "orthorect")]
    if let Some(window) = window {
        if dynamic_capacity {
            let (source, image_index) = field.as_native_tiff();
            let read_plan = tiff_window_plan(&source.info().images[image_index], window)?;
            admit_dynamic_auxiliary_capacity(
                buffers.auxiliary_source,
                &mut receipt.memory,
                native_bytes(window.width, window.height, 1, field.dtype())?,
                read_plan.transient_bound_bytes,
            )?;
        }
    }
    #[cfg(not(feature = "orthorect"))]
    if window.is_some() && dynamic_capacity {
        return Err(Error::Internal(
            "dynamic scalar capacity requires the orthorect feature".into(),
        ));
    }

    let (dtype, nodata, native_input_bytes) = if let Some(window) = window {
        read_candidate_window(field, window, kind, buffers.auxiliary_source, receipt)?
    } else {
        receipt.source_windows.record(None);
        (field.dtype(), field.as_native_tiff().0.info().nodata, 0)
    };
    let source = window
        .map(|window| {
            buffers
                .auxiliary_source
                .raster(window.width, window.height, 1, dtype)
        })
        .transpose()?;
    let destination = buffers
        .mapped
        .raster_mut_region(tile.width, tile.height, 1, dtype, local)?;
    let statuses = &mut buffers.geometry_status[..local.pixel_count()?];
    let mapping_start = Instant::now();
    sample_scalar_coordinates(
        source,
        window,
        destination,
        source_x,
        source_y,
        initial_status,
        source_shape,
        interpolation,
        nodata,
        statuses,
    )?;
    receipt.stages.geometry.record(
        mapping_start.elapsed(),
        native_input_bytes,
        native_bytes(local.width, local.height, 1, dtype)?,
    )?;
    match interpolation {
        Interpolation::Nearest => receipt.candidate_fields.mapped_nearest_reads += 1,
        Interpolation::Bilinear => receipt.candidate_fields.mapped_bilinear_reads += 1,
    }

    let conversion_start = Instant::now();
    for row in 0..local.height {
        for column in 0..local.width {
            let compact = row * local.width + column;
            let full = (local.y + row) * tile.width + local.x + column;
            if statuses[compact] != PixelStatus::Valid {
                buffers.candidate_status[full] = statuses[compact].into();
                continue;
            }
            if buffers.candidate_status[full] != CandidateStatus::Valid {
                continue;
            }
            let value = buffers.mapped.value(full, dtype);
            match kind {
                CandidateFieldKind::Validity => {
                    let integer = match dtype {
                        DataType::U8 => value as u8 as u16,
                        DataType::U16 => value as u16,
                        DataType::F32 => {
                            return Err(Error::Internal(
                                "validated validity source became floating point".into(),
                            ))
                        }
                    };
                    if validity_rule
                        .ok_or_else(|| {
                            Error::Internal("mapped validity source lost its explicit rule".into())
                        })?
                        .accepts(integer)
                    {
                        buffers.candidate_validity[full / 8] |= 1 << (full % 8);
                    }
                }
                CandidateFieldKind::Qa => buffers.candidate_qa[full] = value as u32,
                CandidateFieldKind::Quality => buffers.candidate_quality[full] = value,
                CandidateFieldKind::Index => buffers.candidate_index[full] = value,
            }
        }
    }
    let output_bytes = match kind {
        CandidateFieldKind::Validity => local.pixel_count()?.div_ceil(8),
        CandidateFieldKind::Qa => local
            .pixel_count()?
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| Error::ResourceLimit("candidate QA bytes overflow".into()))?,
        CandidateFieldKind::Quality | CandidateFieldKind::Index => local
            .pixel_count()?
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| Error::ResourceLimit("candidate scalar bytes overflow".into()))?,
    };
    receipt.stages.conversion.record(
        conversion_start.elapsed(),
        native_input_bytes,
        output_bytes,
    )?;
    Ok(())
}

fn coordinate_window(
    source_x: &[f64],
    source_y: &[f64],
    status: &ScalarCoordinateStatus<'_>,
    source_shape: (usize, usize),
    interpolation: Interpolation,
) -> Result<Option<SourceWindow>> {
    if source_x.len() != source_y.len() || source_x.len() != status.len() {
        return Err(Error::Internal(
            "mapped scalar coordinate arrays have inconsistent lengths".into(),
        ));
    }
    let mut bounds: Option<(usize, usize, usize, usize)> = None;
    for index in 0..source_x.len() {
        if status.pixel(index) != PixelStatus::Valid {
            continue;
        }
        let Some(sample) = scalar_sample_bounds(
            source_x[index],
            source_y[index],
            source_shape,
            interpolation,
        ) else {
            continue;
        };
        bounds = Some(bounds.map_or(sample, |current| {
            (
                current.0.min(sample.0),
                current.1.min(sample.1),
                current.2.max(sample.2),
                current.3.max(sample.3),
            )
        }));
    }
    Ok(bounds.map(|(x0, y0, x1, y1)| SourceWindow {
        x: x0,
        y: y0,
        width: x1 - x0 + 1,
        height: y1 - y0 + 1,
    }))
}

fn scalar_sample_bounds(
    x: f64,
    y: f64,
    source_shape: (usize, usize),
    interpolation: Interpolation,
) -> Option<(usize, usize, usize, usize)> {
    if !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || x >= source_shape.0 as f64
        || y >= source_shape.1 as f64
    {
        return None;
    }
    match crate::warp::imagery_interpolation(interpolation, source_shape.0, source_shape.1) {
        Interpolation::Nearest => {
            let x = x.floor() as usize;
            let y = y.floor() as usize;
            Some((x, y, x, y))
        }
        Interpolation::Bilinear => {
            let (x0, x1, _) = crate::warp::bilinear_axis(x, source_shape.0)?;
            let (y0, y1, _) = crate::warp::bilinear_axis(y, source_shape.1)?;
            Some((x0, y0, x1, y1))
        }
    }
}

#[derive(Clone, Copy)]

enum ScalarCoordinateStatus<'a> {
    Reproject(&'a [u8]),
    #[cfg(feature = "orthorect")]
    Orthorectify(&'a [OrthorectifyDetailedStatus]),
}

impl ScalarCoordinateStatus<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Reproject(values) => values.len(),
            #[cfg(feature = "orthorect")]
            Self::Orthorectify(values) => values.len(),
        }
    }

    fn pixel(&self, index: usize) -> PixelStatus {
        match self {
            Self::Reproject(values) => {
                if values[index] == 0 {
                    PixelStatus::Valid
                } else {
                    PixelStatus::CoordinateFailure
                }
            }
            #[cfg(feature = "orthorect")]
            Self::Orthorectify(values) => values[index].public_status(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_scalar_coordinates(
    source: Option<Raster<'_>>,
    source_window: Option<SourceWindow>,
    mut destination: RasterMut<'_>,
    source_x: &[f64],
    source_y: &[f64],
    initial_status: ScalarCoordinateStatus<'_>,
    source_shape: (usize, usize),
    interpolation: Interpolation,
    nodata: Option<f64>,
    status: &mut [PixelStatus],
) -> Result<()> {
    let pixels = destination
        .width
        .checked_mul(destination.height)
        .ok_or_else(|| Error::ResourceLimit("mapped scalar pixels overflow".into()))?;
    if destination.bands != 1
        || source_x.len() != pixels
        || source_y.len() != pixels
        || initial_status.len() != pixels
        || status.len() < pixels
    {
        return Err(Error::InvalidArgument(
            "mapped scalar coordinate/source/destination views disagree".into(),
        ));
    }
    let sampler = crate::AffinePlan::new(
        source_shape.0,
        source_shape.1,
        destination.width,
        destination.height,
        1,
        destination.dtype,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation,
            source_nodata: nodata,
            output_fill: 0.0,
        },
    )?;
    for index in 0..pixels {
        let row = index / destination.width;
        let column = index % destination.width;
        let initial = initial_status.pixel(index);
        if initial != PixelStatus::Valid {
            status[index] = initial;
            unsafe { destination.set(row, column, 0, 0.0) };
            continue;
        }
        if scalar_sample_bounds(
            source_x[index],
            source_y[index],
            source_shape,
            interpolation,
        )
        .is_none()
        {
            status[index] = PixelStatus::OutsideSource;
            unsafe { destination.set(row, column, 0, 0.0) };
            continue;
        }
        let Some(window) = source_window else {
            status[index] = PixelStatus::OutsideSource;
            unsafe { destination.set(row, column, 0, 0.0) };
            continue;
        };
        let source = source.as_ref().ok_or_else(|| {
            Error::Internal("mapped scalar exact window lost its source raster".into())
        })?;
        let local_x = source_x[index] - window.x as f64;
        let local_y = source_y[index] - window.y as f64;
        status[index] = unsafe {
            match sampler.sampling() {
                Interpolation::Nearest => sampler.sample_nearest(
                    source,
                    &mut destination,
                    None,
                    (row, column),
                    (local_x, local_y),
                ),
                Interpolation::Bilinear => sampler.sample_bilinear(
                    source,
                    &mut destination,
                    None,
                    (row, column),
                    (local_x, local_y),
                ),
            }
        };
    }
    Ok(())
}
