// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn prepare_candidate_sources(
    scene: &RegisteredScene,
    scene_plan: &SceneTilePlan,
    tile: PixelBounds,
    buffers: &mut CandidateBuffers,
    receipt: &mut PipelineReceipt,
) -> Result<()> {
    let candidates = scene.source().candidate_sources();
    if candidates.validity.is_none()
        && candidates.qa.is_none()
        && candidates.quality.is_none()
        && candidates.index.is_none()
    {
        return Ok(());
    }
    let local = PixelBounds::new(
        scene_plan.overlap.x - tile.x,
        scene_plan.overlap.y - tile.y,
        scene_plan.overlap.width,
        scene_plan.overlap.height,
    )?;

    if let Some(validity) = candidates.validity.as_ref() {
        let prepared = prepare_candidate_field(
            scene,
            scene_plan,
            tile,
            validity.field(),
            CandidateFieldKind::Validity,
            buffers,
            receipt,
        )?;
        let conversion_start = Instant::now();
        for row in 0..local.height {
            for column in 0..local.width {
                let full = (local.y + row) * tile.width + local.x + column;
                if buffers.candidate_status[full] != CandidateStatus::Valid {
                    continue;
                }
                let value = prepared.value(buffers, row, column, full);
                if prepared
                    .nodata
                    .is_some_and(|nodata| nodata_matches(nodata, value))
                {
                    buffers.candidate_status[full] = CandidateStatus::SourceNodata;
                    continue;
                }
                let integer = match prepared.dtype {
                    DataType::U8 => value as u8 as u16,
                    DataType::U16 => value as u16,
                    DataType::F32 => {
                        return Err(Error::Internal(
                            "validated validity source became floating point".into(),
                        ))
                    }
                };
                if validity.rule().accepts(integer) {
                    buffers.candidate_validity[full / 8] |= 1 << (full % 8);
                }
            }
        }
        receipt.stages.conversion.record(
            conversion_start.elapsed(),
            prepared.native_bytes,
            local.pixel_count()?.div_ceil(8),
        )?;
    }
    if let Some(qa) = candidates.qa.as_ref() {
        let prepared = prepare_candidate_field(
            scene,
            scene_plan,
            tile,
            qa,
            CandidateFieldKind::Qa,
            buffers,
            receipt,
        )?;
        let conversion_start = Instant::now();
        scatter_scalar_field(
            local,
            tile.width,
            buffers,
            prepared,
            |buffers, full, value| {
                buffers.candidate_qa[full] = value as u32;
            },
        );
        receipt.stages.conversion.record(
            conversion_start.elapsed(),
            prepared.native_bytes,
            local
                .pixel_count()?
                .checked_mul(size_of::<u32>())
                .ok_or_else(|| Error::ResourceLimit("candidate QA bytes overflow".into()))?,
        )?;
    }
    if let Some(quality) = candidates.quality.as_ref() {
        let prepared = prepare_candidate_field(
            scene,
            scene_plan,
            tile,
            quality,
            CandidateFieldKind::Quality,
            buffers,
            receipt,
        )?;
        let conversion_start = Instant::now();
        scatter_scalar_field(
            local,
            tile.width,
            buffers,
            prepared,
            |buffers, full, value| {
                buffers.candidate_quality[full] = value;
            },
        );
        receipt.stages.conversion.record(
            conversion_start.elapsed(),
            prepared.native_bytes,
            local
                .pixel_count()?
                .checked_mul(size_of::<f64>())
                .ok_or_else(|| Error::ResourceLimit("candidate quality bytes overflow".into()))?,
        )?;
    }
    if let Some(index) = candidates.index.as_ref() {
        let prepared = prepare_candidate_field(
            scene,
            scene_plan,
            tile,
            index,
            CandidateFieldKind::Index,
            buffers,
            receipt,
        )?;
        let conversion_start = Instant::now();
        scatter_scalar_field(
            local,
            tile.width,
            buffers,
            prepared,
            |buffers, full, value| {
                buffers.candidate_index[full] = value;
            },
        );
        receipt.stages.conversion.record(
            conversion_start.elapsed(),
            prepared.native_bytes,
            local
                .pixel_count()?
                .checked_mul(size_of::<f64>())
                .ok_or_else(|| Error::ResourceLimit("candidate index bytes overflow".into()))?,
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct PreparedCandidateField {
    dtype: DataType,
    nodata: Option<f64>,
    source_width: usize,
    native_bytes: usize,
    mapped: bool,
}

fn candidate_field_affine_plan(
    scene: &RegisteredScene,
    field: &crate::scene::SceneRasterFieldSource,
) -> Result<crate::AffinePlan> {
    let imagery = scene
        .geometry()
        .as_affine()
        .ok_or_else(|| Error::Internal("candidate scalar source lost affine geometry".into()))?;
    let (source, _) = field.as_native_tiff();
    crate::AffinePlan::new(
        imagery.source_width,
        imagery.source_height,
        imagery.destination_width,
        imagery.destination_height,
        1,
        field.dtype(),
        imagery.destination_to_source,
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: field.mapped_interpolation().ok_or_else(|| {
                Error::Internal("mapped scalar field lost its interpolation policy".into())
            })?,
            source_nodata: source.info().nodata,
            output_fill: 0.0,
        },
    )
}

fn candidate_field_window(
    scene: &RegisteredScene,
    scene_plan: &SceneTilePlan,
    field: &crate::scene::SceneRasterFieldSource,
) -> Result<Option<SourceWindow>> {
    match scene.geometry().kind() {
        GeometryKind::AlreadyAligned => Ok(scene_plan.source_window),
        GeometryKind::Affine => candidate_field_affine_plan(scene, field)?.source_window(
            (scene_plan.overlap.x, scene_plan.overlap.y),
            (scene_plan.overlap.width, scene_plan.overlap.height),
        ),

        GeometryKind::Reproject => {
            let reproject = scene
                .geometry()
                .as_reproject()
                .expect("reproject kind retains a reprojection plan");
            let layout = reproject
                .host_scratch_layout((scene_plan.overlap.width, scene_plan.overlap.height))?;
            let mut scratch = AlignedBuffer::new(layout.bytes)?;
            let coordinates = reproject.coordinates_host_into(
                (scene_plan.overlap.x, scene_plan.overlap.y),
                (scene_plan.overlap.width, scene_plan.overlap.height),
                scratch.as_mut_bytes(),
            )?;
            reproject.source_window_for(
                &coordinates,
                field.mapped_interpolation().ok_or_else(|| {
                    Error::Internal("mapped scalar field lost its interpolation policy".into())
                })?,
            )
        }
        #[cfg(feature = "orthorect")]
        GeometryKind::Orthorectify => Ok(None),
    }
}

impl PreparedCandidateField {
    fn value(self, buffers: &CandidateBuffers, row: usize, column: usize, full: usize) -> f64 {
        if self.mapped {
            buffers.mapped.value(full, self.dtype)
        } else {
            buffers
                .auxiliary_source
                .value(row * self.source_width + column, self.dtype)
        }
    }
}

fn prepare_candidate_field(
    scene: &RegisteredScene,
    scene_plan: &SceneTilePlan,
    tile: PixelBounds,
    field: &crate::scene::SceneRasterFieldSource,
    kind: CandidateFieldKind,
    buffers: &mut CandidateBuffers,
    receipt: &mut PipelineReceipt,
) -> Result<PreparedCandidateField> {
    let (source, image_index) = field.as_native_tiff();
    let image = &source.info().images[image_index];
    let dtype = field.dtype();
    let local = PixelBounds::new(
        scene_plan.overlap.x - tile.x,
        scene_plan.overlap.y - tile.y,
        scene_plan.overlap.width,
        scene_plan.overlap.height,
    )?;
    let (window, affine) = match scene.geometry().kind() {
        GeometryKind::AlreadyAligned => (scene_plan.source_window, None),
        GeometryKind::Affine => {
            let scalar = candidate_field_affine_plan(scene, field)?;
            let window = scalar.source_window(
                (scene_plan.overlap.x, scene_plan.overlap.y),
                (scene_plan.overlap.width, scene_plan.overlap.height),
            )?;
            (window, Some(scalar))
        }

        GeometryKind::Reproject => {
            return Err(Error::Internal(
                "reprojected scalar source bypassed its live coordinate-map adapter".into(),
            ));
        }
        #[cfg(feature = "orthorect")]
        GeometryKind::Orthorectify => {
            return Err(Error::Internal(
                "orthorectified scalar source bypassed its live geometry adapter".into(),
            ));
        }
    };
    let Some(window) = window else {
        receipt.source_windows.record(None);
        for row in 0..local.height {
            let start = (local.y + row) * tile.width + local.x;
            buffers.candidate_status[start..start + local.width]
                .fill(CandidateStatus::OutsideSource);
        }
        return Ok(PreparedCandidateField {
            dtype,
            nodata: source.info().nodata,
            source_width: 0,
            native_bytes: 0,
            mapped: affine.is_some(),
        });
    };
    let read_plan = tiff_window_plan(image, window)?;
    let bytes = native_bytes(window.width, window.height, 1, dtype)?;
    let read_start = Instant::now();
    {
        let mut destination = buffers.auxiliary_source.raster_mut_region(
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
    let mapped = if let Some(affine) = affine {
        buffers.mapped.fill(0);
        let local_plan = affine
            .local_plan(&Tile {
                destination_x: scene_plan.overlap.x,
                destination_y: scene_plan.overlap.y,
                destination_width: scene_plan.overlap.width,
                destination_height: scene_plan.overlap.height,
                source: Some(window),
                estimated_bytes: 0,
            })?
            .ok_or_else(|| Error::Internal("scalar affine source window disappeared".into()))?;
        let source_raster =
            buffers
                .auxiliary_source
                .raster(window.width, window.height, 1, dtype)?;
        let destination =
            buffers
                .mapped
                .raster_mut_region(tile.width, tile.height, 1, dtype, local)?;
        let statuses = &mut buffers.geometry_status[..local.pixel_count()?];
        statuses.fill(PixelStatus::OutsideSource);
        let mapping_start = Instant::now();
        local_plan.warp_host(
            source_raster,
            destination,
            None,
            None,
            statuses,
            (scene_plan.overlap.x, scene_plan.overlap.y),
        )?;
        for row in 0..local.height {
            for column in 0..local.width {
                let compact = row * local.width + column;
                let full = (local.y + row) * tile.width + local.x + column;
                if statuses[compact] != PixelStatus::Valid {
                    buffers.candidate_status[full] = statuses[compact].into();
                }
            }
        }
        receipt.stages.geometry.record(
            mapping_start.elapsed(),
            bytes,
            native_bytes(local.width, local.height, 1, dtype)?,
        )?;
        match field.mapped_interpolation() {
            Some(Interpolation::Nearest) => receipt.candidate_fields.mapped_nearest_reads += 1,
            Some(Interpolation::Bilinear) => receipt.candidate_fields.mapped_bilinear_reads += 1,
            None => {
                return Err(Error::Internal(
                    "mapped scalar field lost its interpolation policy".into(),
                ))
            }
        }
        true
    } else {
        false
    };
    Ok(PreparedCandidateField {
        dtype,
        nodata: source.info().nodata,
        source_width: window.width,
        native_bytes: bytes,
        mapped,
    })
}

fn scatter_scalar_field<F>(
    local: PixelBounds,
    tile_width: usize,
    buffers: &mut CandidateBuffers,
    prepared: PreparedCandidateField,
    mut write: F,
) where
    F: FnMut(&mut CandidateBuffers, usize, f64),
{
    for row in 0..local.height {
        for column in 0..local.width {
            let full = (local.y + row) * tile_width + local.x + column;
            if buffers.candidate_status[full] != CandidateStatus::Valid {
                continue;
            }
            let value = prepared.value(buffers, row, column, full);
            if prepared
                .nodata
                .is_some_and(|nodata| nodata_matches(nodata, value))
            {
                buffers.candidate_status[full] = CandidateStatus::SourceNodata;
            } else {
                write(buffers, full, value);
            }
        }
    }
}

fn selected_bytes_usize(plan: TiffWindowPlan) -> Result<usize> {
    usize::try_from(plan.selected_bytes)
        .map_err(|_| Error::ResourceLimit("selected TIFF file bytes exceed size_t".into()))
}

fn mark_aligned_status(
    imagery: ImagerySourceView<'_>,
    local: PixelBounds,
    tile_width: usize,
    buffers: &mut CandidateBuffers,
) {
    for row in 0..local.height {
        for column in 0..local.width {
            let pixel = (local.y + row) * tile_width + local.x + column;
            let valid = imagery_sample_valid(imagery, &buffers.mapped, pixel);
            buffers.candidate_status[pixel] = if valid {
                CandidateStatus::Valid
            } else {
                CandidateStatus::SourceNodata
            };
        }
    }
}

fn scatter_geometry_status(
    status: &[PixelStatus],
    local: PixelBounds,
    tile_width: usize,
    destination: &mut [CandidateStatus],
) {
    for row in 0..local.height {
        for column in 0..local.width {
            let compact = row * local.width + column;
            let full = (local.y + row) * tile_width + local.x + column;
            destination[full] = status[compact].into();
        }
    }
}

fn build_imagery_validity<'a>(
    imagery: ImagerySourceView<'_>,
    buffer: &AlignedBuffer,
    width: usize,
    height: usize,
    validity: &'a mut [u8],
) -> Result<Option<&'a [u8]>> {
    let has_nodata = match imagery {
        ImagerySourceView::Interleaved { source, .. } => source.info().nodata.is_some(),
        ImagerySourceView::OrderedFields(fields) => fields
            .fields()
            .iter()
            .any(|field| field.as_native_tiff().0.info().nodata.is_some()),
    };
    if !has_nodata {
        return Ok(None);
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| Error::ResourceLimit("source validity pixel count overflows".into()))?;
    let required = pixels.div_ceil(8);
    if validity.len() < required {
        return Err(Error::Internal(
            "scheduled source validity buffer is too small".into(),
        ));
    }
    validity[..required].fill(0);
    for pixel in 0..pixels {
        if imagery_sample_valid(imagery, buffer, pixel) {
            validity[pixel / 8] |= 1 << (pixel % 8);
        }
    }
    Ok(Some(&validity[..required]))
}

fn nodata_matches(nodata: f64, value: f64) -> bool {
    (nodata.is_nan() && value.is_nan()) || nodata == value
}
