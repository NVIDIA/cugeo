// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn plan_scene(scene: &RegisteredScene, tile: PixelBounds) -> Result<SceneTilePlan> {
    let overlap = scene.footprint().overlap_with(tile).ok_or_else(|| {
        Error::Internal("scene selected for a tile without a footprint overlap".into())
    })?;
    let source_window = match scene.geometry().kind() {
        GeometryKind::AlreadyAligned => Some(SourceWindow {
            x: overlap.x,
            y: overlap.y,
            width: overlap.width,
            height: overlap.height,
        }),
        GeometryKind::Affine => scene
            .geometry()
            .as_affine()
            .expect("affine kind retains affine plan")
            .source_window((overlap.x, overlap.y), (overlap.width, overlap.height))?,

        GeometryKind::Reproject => None,
        #[cfg(feature = "orthorect")]
        GeometryKind::Orthorectify => None,
    };
    Ok(SceneTilePlan {
        overlap,
        source_window,
    })
}

fn pipeline_allocations(
    plan: &CompositePlan,
    registry: &SceneRegistry,
    region: TileRegion,
    source_cache_capacity_bytes: usize,
    allocator_slack_bytes: usize,
    #[cfg(feature = "orthorect")] orthorect_terrain: &HashMap<SceneId, OrthorectifyTerrainSource>,
) -> Result<Vec<LiveAllocation>> {
    let tile = composite_tile(region);
    let bounds = pixel_bounds(region)?;
    let scenes = registry.scenes_overlapping(bounds)?;
    let pixels = tile.pixel_count()?;
    let bands = plan.candidate().bands;
    let dtype = plan.candidate().dtype;
    let mut source_bytes = 0usize;
    let mut source_validity_bytes = 0usize;
    let mut auxiliary_source_bytes = 0usize;
    let mut geometry_status_bytes = 0usize;

    let mut reproject_geometry_bytes = 0usize;
    #[cfg(feature = "orthorect")]
    let mut orthorect_geometry_bytes = 0usize;
    let mut tiff_transient_bytes = 0usize;
    for scene in &scenes {
        let scene_plan = plan_scene(scene, bounds)?;
        let imagery = imagery_source(scene)?;
        if let Some(window) = scene_plan.source_window {
            imagery.try_for_each_file(|source, image_index| {
                let tiff = tiff_window_plan(&source.info().images[image_index], window)?;
                tiff_transient_bytes = tiff_transient_bytes.max(tiff.transient_bound_bytes);
                Ok(())
            })?;
            if scene.geometry().kind() != GeometryKind::AlreadyAligned {
                source_bytes = source_bytes.max(aligned_native_bytes(
                    window.width,
                    window.height,
                    bands,
                    dtype,
                )?);
                if imagery.has_nodata() {
                    source_validity_bytes = source_validity_bytes.max(
                        window
                            .width
                            .checked_mul(window.height)
                            .ok_or_else(|| {
                                Error::ResourceLimit("source validity pixels overflow".into())
                            })?
                            .div_ceil(8),
                    );
                }
            }
            for field in [
                scene
                    .source()
                    .candidate_sources()
                    .validity
                    .as_ref()
                    .map(|source| source.field()),
                scene.source().candidate_sources().qa.as_ref(),
                scene.source().candidate_sources().quality.as_ref(),
                scene.source().candidate_sources().index.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                let (field_source, field_image_index) = field.as_native_tiff();
                let field_image = &field_source.info().images[field_image_index];
                let field_window = candidate_field_window(scene, &scene_plan, field)?;
                let Some(field_window) = field_window else {
                    continue;
                };
                let field_tiff = tiff_window_plan(field_image, field_window)?;
                tiff_transient_bytes = tiff_transient_bytes.max(field_tiff.transient_bound_bytes);
                auxiliary_source_bytes = auxiliary_source_bytes.max(aligned_native_bytes(
                    field_window.width,
                    field_window.height,
                    1,
                    field.dtype(),
                )?);
            }
        }

        if scene.geometry().kind() == GeometryKind::Reproject {
            let reproject = scene
                .geometry()
                .as_reproject()
                .expect("reproject kind retains a reprojection plan");
            let layout = reproject
                .host_scratch_layout((scene_plan.overlap.width, scene_plan.overlap.height))?;
            reproject_geometry_bytes = reproject_geometry_bytes.max(layout.bytes);
            let mut scratch = AlignedBuffer::new(layout.bytes)?;
            let coordinates = reproject.coordinates_host_into(
                (scene_plan.overlap.x, scene_plan.overlap.y),
                (scene_plan.overlap.width, scene_plan.overlap.height),
                scratch.as_mut_bytes(),
            )?;
            if let Some(window) = coordinates.source_window() {
                imagery.try_for_each_file(|source, image_index| {
                    let tiff = tiff_window_plan(&source.info().images[image_index], window)?;
                    tiff_transient_bytes = tiff_transient_bytes.max(tiff.transient_bound_bytes);
                    Ok(())
                })?;
                source_bytes = source_bytes.max(aligned_native_bytes(
                    window.width,
                    window.height,
                    bands,
                    dtype,
                )?);
                if imagery.has_nodata() {
                    source_validity_bytes = source_validity_bytes.max(
                        window
                            .width
                            .checked_mul(window.height)
                            .ok_or_else(|| {
                                Error::ResourceLimit("source validity pixels overflow".into())
                            })?
                            .div_ceil(8),
                    );
                }
            }
            for field in [
                scene
                    .source()
                    .candidate_sources()
                    .validity
                    .as_ref()
                    .map(|source| source.field()),
                scene.source().candidate_sources().qa.as_ref(),
                scene.source().candidate_sources().quality.as_ref(),
                scene.source().candidate_sources().index.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                let interpolation = field.mapped_interpolation().ok_or_else(|| {
                    Error::Internal("mapped scalar field lost its interpolation policy".into())
                })?;
                let Some(field_window) =
                    reproject.source_window_for(&coordinates, interpolation)?
                else {
                    continue;
                };
                let (field_source, field_image_index) = field.as_native_tiff();
                let field_tiff =
                    tiff_window_plan(&field_source.info().images[field_image_index], field_window)?;
                tiff_transient_bytes = tiff_transient_bytes.max(field_tiff.transient_bound_bytes);
                auxiliary_source_bytes = auxiliary_source_bytes.max(aligned_native_bytes(
                    field_window.width,
                    field_window.height,
                    1,
                    field.dtype(),
                )?);
            }
        }
        #[cfg(feature = "orthorect")]
        if scene.geometry().kind() == GeometryKind::Orthorectify {
            let ortho = scene
                .geometry()
                .as_orthorectify()
                .expect("orthorectify kind retains an orthorectification plan");
            let ortho_tile = OrthorectifyTile::new(
                scene_plan.overlap.x,
                scene_plan.overlap.y,
                scene_plan.overlap.width,
                scene_plan.overlap.height,
            )?;
            let geometry_layout = ortho.geometry_host_scratch_layout(ortho_tile)?;
            orthorect_geometry_bytes = orthorect_geometry_bytes.max(geometry_layout.bytes);

            let terrain_registration = orthorect_terrain.get(&scene.id()).ok_or_else(|| {
                Error::Internal(format!(
                    "sealed orthorectified scene {} lost its retained terrain source",
                    scene.id()
                ))
            })?;
            if let Some(terrain_window) = ortho.terrain_window_host(ortho_tile)? {
                let terrain_image = terrain_registration
                    .source
                    .info()
                    .images
                    .get(terrain_registration.image_index)
                    .ok_or_else(|| {
                        Error::Internal("sealed DEM image index became unavailable".into())
                    })?;
                let terrain_tiff = tiff_window_plan(terrain_image, source_window(terrain_window))?;
                tiff_transient_bytes = tiff_transient_bytes.max(terrain_tiff.transient_bound_bytes);
                let sample_type = terrain_image.sample_type.ok_or_else(|| {
                    Error::Internal("validated DEM native sample type became unavailable".into())
                })?;
                source_bytes = source_bytes.max(native_sample_bytes(
                    terrain_window.width,
                    terrain_window.height,
                    1,
                    sample_type,
                )?);
            }
        }
        if scene.geometry().kind() != GeometryKind::AlreadyAligned {
            geometry_status_bytes = geometry_status_bytes.max(
                scene_plan
                    .overlap
                    .pixel_count()?
                    .checked_mul(size_of::<PixelStatus>())
                    .ok_or_else(|| Error::ResourceLimit("geometry status bytes overflow".into()))?,
            );
        }
    }
    let schema = registry.candidate_schema();
    let mut candidate_native = aligned_native_bytes(tile.width, tile.height, bands, dtype)?;
    for scalar_dtype in [schema.qa_dtype, schema.quality_dtype, schema.index_dtype]
        .into_iter()
        .flatten()
        .chain(schema.has_validity.then_some(DataType::U16))
    {
        candidate_native = candidate_native.max(aligned_native_bytes(
            tile.width,
            tile.height,
            1,
            scalar_dtype,
        )?);
    }
    let candidate_values = pixels
        .checked_mul(bands)
        .and_then(|value| value.checked_mul(size_of::<f64>()))
        .ok_or_else(|| Error::ResourceLimit("candidate f64 bytes overflow".into()))?;
    let candidate_status = pixels
        .checked_mul(size_of::<CandidateStatus>())
        .ok_or_else(|| Error::ResourceLimit("candidate status bytes overflow".into()))?;
    let candidate_validity = if schema.has_validity {
        pixels.div_ceil(8)
    } else {
        0
    };
    let candidate_qa = if schema.qa_dtype.is_some() {
        pixels
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| Error::ResourceLimit("candidate QA bytes overflow".into()))?
    } else {
        0
    };
    let candidate_quality = if schema.quality_dtype.is_some() {
        pixels
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| Error::ResourceLimit("candidate quality bytes overflow".into()))?
    } else {
        0
    };
    let candidate_index = if schema.index_dtype.is_some() {
        pixels
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| Error::ResourceLimit("candidate index bytes overflow".into()))?
    } else {
        0
    };
    let state = plan.state_layout(tile)?.bytes;
    let output = output_bytes(plan, tile)?;
    let scene_control = scenes
        .len()
        .checked_mul(plan.reducer().pass_count())
        .and_then(|value| value.checked_mul(SCENE_CONTROL_ALLOWANCE_BYTES))
        .ok_or_else(|| Error::ResourceLimit("scene control allowance overflows".into()))?;

    let mut requests = vec![
        live("reducer-state", state, PIPELINE_ALIGNMENT)?,
        live("source-window", source_bytes, PIPELINE_ALIGNMENT)?,
        live("source-validity", source_validity_bytes, 1)?,
        live(
            "auxiliary-source-window",
            auxiliary_source_bytes,
            PIPELINE_ALIGNMENT,
        )?,
        live(
            "mapped-native-candidate",
            candidate_native,
            PIPELINE_ALIGNMENT,
        )?,
        live("candidate-f64", candidate_values, size_of::<f64>())?,
        live("candidate-status", candidate_status, 1)?,
        live("candidate-validity", candidate_validity, 1)?,
        live("candidate-qa", candidate_qa, size_of::<u32>())?,
        live("candidate-quality", candidate_quality, size_of::<f64>())?,
        live("candidate-index", candidate_index, size_of::<f64>())?,
        live("geometry-status", geometry_status_bytes, 1)?,
    ];

    requests.push(live(
        "reproject-geometry",
        reproject_geometry_bytes,
        PIPELINE_ALIGNMENT,
    )?);
    #[cfg(feature = "orthorect")]
    requests.push(live(
        "orthorect-geometry",
        orthorect_geometry_bytes,
        PIPELINE_ALIGNMENT,
    )?);
    requests.extend([
        live(
            "native-tiff-transient",
            tiff_transient_bytes,
            PIPELINE_ALIGNMENT,
        )?,
        live("caller-output", output, PIPELINE_ALIGNMENT)?,
        live(
            "source-cache-capacity",
            source_cache_capacity_bytes,
            PIPELINE_ALIGNMENT,
        )?,
        live("scene-control-allowance", scene_control, PIPELINE_ALIGNMENT)?,
        live("allocator-slack", allocator_slack_bytes, PIPELINE_ALIGNMENT)?,
    ]);
    Ok(requests)
}

fn live(name: &str, bytes: usize, alignment: usize) -> Result<LiveAllocation> {
    LiveAllocation::new(name, bytes, alignment).map_err(Error::from)
}

fn execution_capacities(breakdown: &ByteBreakdown) -> Result<ExecutionCapacities> {
    let mut value = ExecutionCapacities::default();
    for allocation in &breakdown.allocations {
        let target = match allocation.name.as_str() {
            "reducer-state" => &mut value.reducer_state,
            "source-window" => &mut value.source,
            "source-validity" => &mut value.source_validity,
            "auxiliary-source-window" => &mut value.auxiliary_source,
            "mapped-native-candidate" => &mut value.mapped_native,
            "candidate-f64" => &mut value.candidate_values,
            "candidate-status" => &mut value.candidate_status,
            "candidate-validity" => &mut value.candidate_validity,
            "candidate-qa" => &mut value.candidate_qa,
            "candidate-quality" => &mut value.candidate_quality,
            "candidate-index" => &mut value.candidate_index,
            "geometry-status" => &mut value.geometry_status,

            "reproject-geometry" => &mut value.reproject_geometry,
            #[cfg(feature = "orthorect")]
            "orthorect-geometry" => &mut value.orthorect_geometry,
            "native-tiff-transient" => &mut value.tiff_transient,
            "caller-output" => &mut value.output,
            "source-cache-capacity" => &mut value.source_cache,
            "scene-control-allowance" => &mut value.scene_control,
            "allocator-slack" => &mut value.allocator_slack,
            name => {
                return Err(Error::Internal(format!(
                    "unknown pipeline allocation {name:?}"
                )))
            }
        };
        *target = allocation.bytes_per_copy;
    }
    Ok(value)
}
