// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn prepare_scene_candidate(
    scene: &RegisteredScene,
    scene_plan: &SceneTilePlan,
    tile: PixelBounds,
    buffers: &mut CandidateBuffers,
    receipt: &mut PipelineReceipt,
    #[cfg(feature = "orthorect")] orthorect_terrain: &HashMap<SceneId, OrthorectifyTerrainSource>,
    #[cfg(feature = "orthorect")] minimum_tile: TileShape,
) -> Result<()> {
    buffers.reset_candidate(tile.pixel_count()?, imagery_source(scene)?.bands())?;
    let imagery = imagery_source(scene)?;
    let bands = imagery.bands();
    let local_overlap = PixelBounds::new(
        scene_plan.overlap.x - tile.x,
        scene_plan.overlap.y - tile.y,
        scene_plan.overlap.width,
        scene_plan.overlap.height,
    )?;

    let mut mapped_candidate_sources_prepared = false;

    match scene.geometry().kind() {
        GeometryKind::AlreadyAligned => {
            let window = scene_plan
                .source_window
                .expect("already-aligned overlap always has a source window");
            read_imagery_window(
                imagery,
                window,
                &mut buffers.mapped,
                tile.width,
                tile.height,
                local_overlap,
                receipt,
            )?;
            mark_aligned_status(imagery, local_overlap, tile.width, buffers);
        }
        GeometryKind::Affine => {
            if let Some(window) = scene_plan.source_window {
                let source_bytes = read_imagery_window(
                    imagery,
                    window,
                    &mut buffers.source,
                    window.width,
                    window.height,
                    PixelBounds::new(0, 0, window.width, window.height)?,
                    receipt,
                )?;
                let source_validity = build_imagery_validity(
                    imagery,
                    &buffers.source,
                    window.width,
                    window.height,
                    &mut buffers.source_validity,
                )?;
                let mapping_start = Instant::now();
                let affine = scene
                    .geometry()
                    .as_affine()
                    .expect("affine kind retains affine plan");
                let local_plan = affine
                    .local_plan(&Tile {
                        destination_x: scene_plan.overlap.x,
                        destination_y: scene_plan.overlap.y,
                        destination_width: scene_plan.overlap.width,
                        destination_height: scene_plan.overlap.height,
                        source: Some(window),
                        estimated_bytes: 0,
                    })?
                    .ok_or_else(|| Error::Internal("affine source window disappeared".into()))?;
                let source_raster =
                    buffers
                        .source
                        .raster(window.width, window.height, bands, buffers.dtype)?;
                let destination = buffers.mapped.raster_mut_region(
                    tile.width,
                    tile.height,
                    bands,
                    buffers.dtype,
                    local_overlap,
                )?;
                let statuses = &mut buffers.geometry_status[..scene_plan.overlap.pixel_count()?];
                statuses.fill(PixelStatus::OutsideSource);
                local_plan.warp_host(
                    source_raster,
                    destination,
                    source_validity,
                    None,
                    statuses,
                    (scene_plan.overlap.x, scene_plan.overlap.y),
                )?;
                scatter_geometry_status(
                    statuses,
                    local_overlap,
                    tile.width,
                    &mut buffers.candidate_status,
                );
                receipt.stages.geometry.record(
                    mapping_start.elapsed(),
                    source_bytes,
                    native_bytes(
                        scene_plan.overlap.width,
                        scene_plan.overlap.height,
                        bands,
                        buffers.dtype,
                    )?,
                )?;
            } else {
                receipt.source_windows.record(None);
            }
        }

        GeometryKind::Reproject => {
            let mapping_start = Instant::now();
            let reproject = scene
                .geometry()
                .as_reproject()
                .expect("reproject kind retains reproject plan");
            let coordinates = reproject.coordinates_host_into(
                (scene_plan.overlap.x, scene_plan.overlap.y),
                (scene_plan.overlap.width, scene_plan.overlap.height),
                buffers.reproject_geometry.as_mut_bytes(),
            )?;
            let window = coordinates.source_window();
            let source_bytes = if let Some(window) = window {
                read_imagery_window(
                    imagery,
                    window,
                    &mut buffers.source,
                    window.width,
                    window.height,
                    PixelBounds::new(0, 0, window.width, window.height)?,
                    receipt,
                )?
            } else {
                receipt.source_windows.record(None);
                0
            };
            let source_validity = window
                .map(|window| {
                    build_imagery_validity(
                        imagery,
                        &buffers.source,
                        window.width,
                        window.height,
                        &mut buffers.source_validity,
                    )
                })
                .transpose()?
                .flatten();
            let source_raster = window
                .map(|window| {
                    buffers
                        .source
                        .raster(window.width, window.height, bands, buffers.dtype)
                })
                .transpose()?;
            let destination = buffers.mapped.raster_mut_region(
                tile.width,
                tile.height,
                bands,
                buffers.dtype,
                local_overlap,
            )?;
            let statuses = &mut buffers.geometry_status[..scene_plan.overlap.pixel_count()?];
            statuses.fill(PixelStatus::OutsideSource);
            reproject.warp_host_window(
                &coordinates,
                source_raster,
                destination,
                source_validity,
                None,
                statuses,
            )?;
            scatter_geometry_status(
                statuses,
                local_overlap,
                tile.width,
                &mut buffers.candidate_status,
            );
            receipt.stages.geometry.record(
                mapping_start.elapsed(),
                source_bytes,
                native_bytes(
                    scene_plan.overlap.width,
                    scene_plan.overlap.height,
                    bands,
                    buffers.dtype,
                )?,
            )?;
            let samples = tile.pixel_count()?.checked_mul(bands).ok_or_else(|| {
                Error::ResourceLimit("candidate conversion samples overflow".into())
            })?;
            finish_candidate_conversion_parts(
                &buffers.mapped,
                buffers.dtype,
                &mut buffers.values,
                receipt,
                samples,
            )?;
            let (source_x, source_y) = coordinates.source_coordinates();
            let mut scalar_buffers = CoordinateCandidateBuffers {
                auxiliary_source: &mut buffers.auxiliary_source,
                mapped: &mut buffers.mapped,
                candidate_status: &mut buffers.candidate_status,
                candidate_validity: &mut buffers.candidate_validity,
                candidate_qa: &mut buffers.candidate_qa,
                candidate_quality: &mut buffers.candidate_quality,
                candidate_index: &mut buffers.candidate_index,
                geometry_status: &mut buffers.geometry_status,
            };
            prepare_coordinate_candidate_sources(
                scene,
                tile,
                local_overlap,
                source_x,
                source_y,
                ScalarCoordinateStatus::Reproject(coordinates.coordinate_status()),
                false,
                &mut scalar_buffers,
                receipt,
            )?;
            mapped_candidate_sources_prepared = true;
        }
        #[cfg(feature = "orthorect")]
        GeometryKind::Orthorectify => {
            let ortho = scene
                .geometry()
                .as_orthorectify()
                .expect("orthorectify kind retains an orthorectification plan");
            let terrain_registration = orthorect_terrain.get(&scene.id()).ok_or_else(|| {
                Error::Internal(format!(
                    "sealed orthorectified scene {} lost its retained terrain source",
                    scene.id()
                ))
            })?;
            let initial_tile = OrthorectifyTile::new(
                scene_plan.overlap.x,
                scene_plan.overlap.y,
                scene_plan.overlap.width,
                scene_plan.overlap.height,
            )?;
            let mut pending = VecDeque::from([initial_tile]);
            while let Some(ortho_tile) = pending.pop_front() {
                let sub_local = PixelBounds::new(
                    ortho_tile.x - tile.x,
                    ortho_tile.y - tile.y,
                    ortho_tile.width,
                    ortho_tile.height,
                )?;
                let scratch_layout = ortho.geometry_host_scratch_layout(ortho_tile)?;
                let mapping_start = Instant::now();
                let terrain_window = terrain_window_into(
                    ortho,
                    ortho_tile,
                    scratch_layout,
                    buffers.orthorect_geometry.as_mut_bytes(),
                )?;
                receipt
                    .source_windows
                    .record(terrain_window.map(source_window));

                let Some(terrain_window) = terrain_window else {
                    let statuses = &mut buffers.geometry_status[..sub_local.pixel_count()?];
                    statuses.fill(PixelStatus::TerrainFailure);
                    scatter_geometry_status(
                        statuses,
                        sub_local,
                        tile.width,
                        &mut buffers.candidate_status,
                    );
                    receipt.source_windows.record(None);
                    receipt.stages.geometry.record(
                        mapping_start.elapsed(),
                        scratch_layout.bytes,
                        0,
                    )?;
                    continue;
                };

                let terrain_image = terrain_registration
                    .source
                    .info()
                    .images
                    .get(terrain_registration.image_index)
                    .ok_or_else(|| {
                        Error::Internal("sealed DEM image index became unavailable".into())
                    })?;
                let terrain_source_window = source_window(terrain_window);
                let terrain_read_plan = tiff_window_plan(terrain_image, terrain_source_window)?;
                let terrain_sample_type = terrain_image.sample_type.ok_or_else(|| {
                    Error::Internal("validated DEM native sample type became unavailable".into())
                })?;
                let terrain_bytes = native_sample_bytes(
                    terrain_window.width,
                    terrain_window.height,
                    1,
                    terrain_sample_type,
                )?;
                receipt.geometry.orthorect_dynamic_capacity_probes += 1;
                let terrain_peak = dynamic_active_payload_bytes(
                    &receipt.memory,
                    terrain_bytes,
                    0,
                    receipt.memory.reusable_auxiliary_source_bytes,
                    terrain_read_plan.transient_bound_bytes,
                )?;
                if terrain_peak > receipt.memory.budget_bytes {
                    if split_orthorect_tile(ortho_tile, minimum_tile, &mut pending)? {
                        receipt.geometry.orthorect_dynamic_splits += 1;
                        continue;
                    }
                    return Err(dynamic_capacity_error(
                        ortho_tile,
                        terrain_peak,
                        &receipt.memory,
                        terrain_bytes,
                        0,
                        receipt.memory.reusable_auxiliary_source_bytes,
                        terrain_read_plan.transient_bound_bytes,
                    ));
                }
                admit_dynamic_source_capacity(
                    &mut buffers.source,
                    &mut buffers.source_validity,
                    &mut receipt.memory,
                    terrain_bytes,
                    0,
                    terrain_read_plan.transient_bound_bytes,
                )?;
                let terrain_read_start = Instant::now();
                {
                    let mut destination = buffers.source.native_raster_mut(
                        terrain_window.width,
                        terrain_window.height,
                        1,
                        terrain_sample_type,
                    )?;
                    terrain_registration.source.read_native_host(
                        terrain_registration.image_index,
                        [
                            terrain_window.x,
                            terrain_window.y,
                            terrain_window.width,
                            terrain_window.height,
                        ],
                        &mut destination,
                    )?;
                }
                receipt.stages.storage_read.record(
                    terrain_read_start.elapsed(),
                    selected_bytes_usize(terrain_read_plan)?,
                    terrain_bytes,
                )?;
                receipt.source_windows.record_tiff(terrain_read_plan);

                let terrain_view = terrain_view(
                    ortho,
                    terrain_window,
                    &buffers.source.as_bytes()[..terrain_bytes],
                )?;
                let geometry = ortho.geometry_host_into(
                    terrain_view,
                    ortho_tile,
                    buffers.orthorect_geometry.as_mut_bytes(),
                )?;
                let image_window = geometry.source_window();
                let (image_bytes, image_validity_bytes, image_transient) =
                    if let Some(image_window) = image_window {
                        let image_source_window = source_window(image_window);
                        let image_bytes = native_bytes(
                            image_window.width,
                            image_window.height,
                            bands,
                            buffers.dtype,
                        )?;
                        let mut image_transient = 0;
                        imagery.try_for_each_file(|source, image_index| {
                            let image_plan = tiff_window_plan(
                                &source.info().images[image_index],
                                image_source_window,
                            )?;
                            image_transient = image_transient.max(image_plan.transient_bound_bytes);
                            Ok(())
                        })?;
                        let image_validity_bytes = if imagery.has_nodata() {
                            image_window
                                .width
                                .checked_mul(image_window.height)
                                .ok_or_else(|| {
                                    Error::ResourceLimit(
                                        "image validity pixel count overflows".into(),
                                    )
                                })?
                                .div_ceil(8)
                        } else {
                            0
                        };
                        (image_bytes, image_validity_bytes, image_transient)
                    } else {
                        (0, 0, 0)
                    };
                let (source_x, source_y) = geometry.source_coordinates();
                let coordinate_status =
                    ScalarCoordinateStatus::Orthorectify(geometry.detailed_status());
                let (auxiliary_bytes, auxiliary_transient) =
                    coordinate_candidate_capacity_requirements(
                        scene,
                        source_x,
                        source_y,
                        coordinate_status,
                    )?;
                let exact_transient = image_transient.max(auxiliary_transient);
                receipt.geometry.orthorect_dynamic_capacity_probes += 1;
                let exact_peak = dynamic_active_payload_bytes(
                    &receipt.memory,
                    image_bytes,
                    image_validity_bytes,
                    auxiliary_bytes,
                    exact_transient,
                )?;
                if exact_peak > receipt.memory.budget_bytes {
                    drop(geometry);
                    if split_orthorect_tile(ortho_tile, minimum_tile, &mut pending)? {
                        receipt.geometry.orthorect_dynamic_splits += 1;
                        continue;
                    }
                    return Err(dynamic_capacity_error(
                        ortho_tile,
                        exact_peak,
                        &receipt.memory,
                        image_bytes,
                        image_validity_bytes,
                        auxiliary_bytes,
                        exact_transient,
                    ));
                }
                admit_dynamic_source_capacity(
                    &mut buffers.source,
                    &mut buffers.source_validity,
                    &mut receipt.memory,
                    image_bytes,
                    image_validity_bytes,
                    exact_transient,
                )?;
                admit_dynamic_auxiliary_capacity(
                    &mut buffers.auxiliary_source,
                    &mut receipt.memory,
                    auxiliary_bytes,
                    exact_transient,
                )?;

                let source_bytes = if let Some(image_window) = image_window {
                    let image_source_window = source_window(image_window);
                    read_imagery_window(
                        imagery,
                        image_source_window,
                        &mut buffers.source,
                        image_window.width,
                        image_window.height,
                        PixelBounds::new(0, 0, image_window.width, image_window.height)?,
                        receipt,
                    )?
                } else {
                    receipt.source_windows.record(None);
                    0
                };

                let source_validity = if let Some(image_window) = image_window {
                    build_imagery_validity(
                        imagery,
                        &buffers.source,
                        image_window.width,
                        image_window.height,
                        &mut buffers.source_validity,
                    )?
                } else {
                    None
                };
                let source_raster = image_window
                    .map(|image_window| {
                        buffers.source.raster(
                            image_window.width,
                            image_window.height,
                            bands,
                            buffers.dtype,
                        )
                    })
                    .transpose()?;
                let destination = buffers.mapped.raster_mut_region(
                    tile.width,
                    tile.height,
                    bands,
                    buffers.dtype,
                    sub_local,
                )?;
                let statuses = &mut buffers.geometry_status[..sub_local.pixel_count()?];
                statuses.fill(PixelStatus::SensorFailure);
                ortho.sample_host_view(
                    &geometry,
                    source_raster,
                    image_window.map(|window| (window.x, window.y)),
                    destination,
                    source_validity,
                    None,
                    statuses,
                )?;
                scatter_geometry_status(
                    statuses,
                    sub_local,
                    tile.width,
                    &mut buffers.candidate_status,
                );
                receipt.stages.geometry.record(
                    mapping_start.elapsed(),
                    terrain_bytes
                        .checked_add(source_bytes)
                        .and_then(|value| value.checked_add(scratch_layout.bytes))
                        .ok_or_else(|| {
                            Error::ResourceLimit("orthorect geometry input bytes overflow".into())
                        })?,
                    native_bytes(ortho_tile.width, ortho_tile.height, bands, buffers.dtype)?,
                )?;
                finish_candidate_conversion_region(
                    &buffers.mapped,
                    buffers.dtype,
                    &mut buffers.values,
                    receipt,
                    tile,
                    sub_local,
                    bands,
                )?;
                let mut scalar_buffers = CoordinateCandidateBuffers {
                    auxiliary_source: &mut buffers.auxiliary_source,
                    mapped: &mut buffers.mapped,
                    candidate_status: &mut buffers.candidate_status,
                    candidate_validity: &mut buffers.candidate_validity,
                    candidate_qa: &mut buffers.candidate_qa,
                    candidate_quality: &mut buffers.candidate_quality,
                    candidate_index: &mut buffers.candidate_index,
                    geometry_status: &mut buffers.geometry_status,
                };
                prepare_coordinate_candidate_sources(
                    scene,
                    tile,
                    sub_local,
                    source_x,
                    source_y,
                    coordinate_status,
                    true,
                    &mut scalar_buffers,
                    receipt,
                )?;
            }
            mapped_candidate_sources_prepared = true;
        }
    }

    if mapped_candidate_sources_prepared {
        return Ok(());
    }
    finish_candidate_conversion(
        buffers,
        receipt,
        tile.pixel_count()?
            .checked_mul(bands)
            .ok_or_else(|| Error::ResourceLimit("candidate conversion samples overflow".into()))?,
    )?;
    prepare_candidate_sources(scene, scene_plan, tile, buffers, receipt)
}

fn finish_candidate_conversion(
    buffers: &mut CandidateBuffers,
    receipt: &mut PipelineReceipt,
    samples: usize,
) -> Result<()> {
    finish_candidate_conversion_parts(
        &buffers.mapped,
        buffers.dtype,
        &mut buffers.values,
        receipt,
        samples,
    )
}

fn finish_candidate_conversion_parts(
    mapped: &AlignedBuffer,
    dtype: DataType,
    values: &mut [f64],
    receipt: &mut PipelineReceipt,
    samples: usize,
) -> Result<()> {
    let conversion_start = Instant::now();
    for (sample, output) in values[..samples].iter_mut().enumerate() {
        *output = mapped.value(sample, dtype);
    }
    receipt.stages.conversion.record(
        conversion_start.elapsed(),
        samples * dtype.size(),
        samples * size_of::<f64>(),
    )?;
    Ok(())
}

#[derive(Clone, Copy)]
enum CandidateFieldKind {
    Validity,
    Qa,
    Quality,
    Index,
}
