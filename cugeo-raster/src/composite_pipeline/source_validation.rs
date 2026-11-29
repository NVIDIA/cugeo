// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug)]
struct TiffWindowPlan {
    selected_chunks: usize,
    selected_bytes: u64,
    decoded_bytes: usize,
    transient_bound_bytes: usize,
}

fn tiff_window_plan(image: &crate::ImageInfo, window: SourceWindow) -> Result<TiffWindowPlan> {
    if window.width == 0
        || window.height == 0
        || window.x > image.width
        || window.y > image.height
        || window.width > image.width - window.x
        || window.height > image.height - window.y
    {
        return Err(Error::InvalidArgument(
            "pipeline TIFF source window is empty or out of bounds".into(),
        ));
    }
    let block_width = image.tile_width.unwrap_or(image.width);
    let block_height = image
        .tile_height
        .or(image.rows_per_strip)
        .unwrap_or(image.height)
        .min(image.height);
    if block_width == 0 || block_height == 0 {
        return Err(Error::Io("TIFF chunk dimensions are zero".into()));
    }
    let blocks_across = image.width.div_ceil(block_width);
    let blocks_down = image.height.div_ceil(block_height);
    let blocks_per_plane = blocks_across
        .checked_mul(blocks_down)
        .ok_or_else(|| Error::Io("TIFF chunk grid overflows".into()))?;
    let planes = if image.planar_configuration == 2 {
        image.bands
    } else {
        1
    };
    let expected = blocks_per_plane
        .checked_mul(planes)
        .ok_or_else(|| Error::Io("TIFF planar chunk count overflows".into()))?;
    if image.chunk_offsets.len() != expected || image.chunk_byte_counts.len() != expected {
        return Err(Error::Io(format!(
            "TIFF chunk arrays have lengths {}/{}; expected {expected}",
            image.chunk_offsets.len(),
            image.chunk_byte_counts.len()
        )));
    }
    let block_x0 = window.x / block_width;
    let block_y0 = window.y / block_height;
    let block_x1 = (window.x + window.width - 1) / block_width;
    let block_y1 = (window.y + window.height - 1) / block_height;
    let selected_chunks = (block_x1 - block_x0 + 1)
        .checked_mul(block_y1 - block_y0 + 1)
        .and_then(|value| value.checked_mul(planes))
        .ok_or_else(|| Error::ResourceLimit("selected TIFF chunk count overflows".into()))?;
    let mut selected_bytes = 0u64;
    let mut maximum_chunk = 0usize;
    for plane in 0..planes {
        for block_y in block_y0..=block_y1 {
            for block_x in block_x0..=block_x1 {
                let index = plane * blocks_per_plane + block_y * blocks_across + block_x;
                selected_bytes = selected_bytes
                    .checked_add(image.chunk_byte_counts[index])
                    .ok_or_else(|| Error::ResourceLimit("selected TIFF bytes overflow".into()))?;
                maximum_chunk =
                    maximum_chunk.max(usize::try_from(image.chunk_byte_counts[index]).map_err(
                        |_| Error::ResourceLimit("TIFF chunk byte count exceeds size_t".into()),
                    )?);
            }
        }
    }
    let sample_type = image.sample_type.ok_or_else(|| {
        Error::Unsupported("TIFF image has no supported native sample type".into())
    })?;
    let decoded_bytes = window
        .width
        .checked_mul(window.height)
        .and_then(|value| value.checked_mul(image.bands))
        .and_then(|value| value.checked_mul(sample_type.size()))
        .ok_or_else(|| Error::ResourceLimit("native TIFF decoded byte size overflows".into()))?;
    let iovec_bound = block_height
        .min(window.height)
        .checked_mul(2 * size_of::<usize>())
        .ok_or_else(|| Error::ResourceLimit("TIFF direct-row vector bytes overflow".into()))?;
    let transient_bound_bytes = maximum_chunk
        .checked_add(iovec_bound)
        .ok_or_else(|| Error::ResourceLimit("TIFF transient read bytes overflow".into()))?;
    Ok(TiffWindowPlan {
        selected_chunks,
        selected_bytes,
        decoded_bytes,
        transient_bound_bytes,
    })
}

fn validate_reducer_inputs(plan: &CompositePlan, schema: CandidateRasterSchema) -> Result<()> {
    match plan.reducer().spec() {
        ReducerSpec::ArgMin { .. }
        | ReducerSpec::ArgMax { .. }
        | ReducerSpec::MaximumIndex { .. }
            if schema.index_dtype.is_none() =>
        {
            Err(Error::InvalidArgument(
                "file selection reducer requires a typed scalar index source".into(),
            ))
        }
        ReducerSpec::BestPixel(_)
            if schema.qa_dtype.is_none()
                || schema.quality_dtype.is_none()
                || schema.index_dtype.is_none() =>
        {
            Err(Error::InvalidArgument(
                "best-pixel reducer requires typed QA, quality, and index sources".into(),
            ))
        }
        ReducerSpec::GapFill(_) if schema.qa_dtype.is_none() => Err(Error::InvalidArgument(
            "gap-fill reducer requires a typed QA source".into(),
        )),
        _ => Ok(()),
    }
}

fn validate_scene_provenance(scene: &SceneRegistration) -> Result<()> {
    let timestamp = scene.acquisition_time.ok_or_else(|| {
        Error::InvalidArgument(format!(
            "scene {} needs an acquisition timestamp for composite provenance",
            scene.id
        ))
    })?;
    if scene.id.get() == NO_SCENE_ID
        || scene.ordinal.get() == NO_SCENE_ORDINAL
        || timestamp.unix_nanoseconds() == NO_TIMESTAMP
    {
        return Err(Error::InvalidArgument(
            "pipeline scene provenance uses a reserved no-selection sentinel".into(),
        ));
    }
    Ok(())
}

fn validate_scene_source(scene: &SceneRegistration) -> Result<()> {
    if let Some((source, image_index)) = scene.source.as_native_tiff() {
        validate_imagery_file(source, image_index, false)?;
    } else if let Some(imagery) = scene.source.as_native_tiff_fields() {
        for field in imagery.fields() {
            let (source, image_index) = field.as_native_tiff();
            validate_imagery_file(source, image_index, true)?;
        }
    } else {
        return Err(Error::Unsupported(
            "composite pipeline only supports retained native TIFF imagery".into(),
        ));
    }
    let candidates = scene.source.candidate_sources();
    for field in [
        candidates.validity.as_ref().map(|source| source.field()),
        candidates.qa.as_ref(),
        candidates.quality.as_ref(),
        candidates.index.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        validate_candidate_field_source(field)?;
    }
    Ok(())
}

fn validate_imagery_file(
    source: &crate::RasterSource,
    image_index: usize,
    require_scalar: bool,
) -> Result<()> {
    let image = source.info().images.get(image_index).ok_or_else(|| {
        Error::InvalidArgument(format!("TIFF image index {image_index} is unavailable"))
    })?;
    if image.dtype.is_none() {
        return Err(Error::Unsupported(format!(
            "TIFF image {image_index} has an unsupported sample layout"
        )));
    }
    if image.compression != 1 {
        return Err(Error::Unsupported(format!(
            "native file pipeline requires uncompressed TIFF; compression code is {}",
            image.compression
        )));
    }
    if image.orientation != 1 || image.predictor != 1 {
        return Err(Error::Unsupported(format!(
            "native file pipeline requires top-left orientation and predictor 1; found orientation {} predictor {}",
            image.orientation, image.predictor
        )));
    }
    if !matches!(image.planar_configuration, 1 | 2) {
        return Err(Error::Unsupported(format!(
            "TIFF planar configuration {} is unsupported",
            image.planar_configuration
        )));
    }
    if image.is_mask() || !image.extra_samples.is_empty() {
        return Err(Error::Unsupported(
            "TIFF mask/extra-sample layouts need an explicit imagery-versus-mask registration"
                .into(),
        ));
    }
    if require_scalar && image.bands != 1 {
        return Err(Error::InvalidArgument(
            "ordered imagery TIFF fields must each contain exactly one band".into(),
        ));
    }
    if let Some(nodata) = source.info().nodata {
        image
            .dtype
            .expect("checked dtype")
            .validate_nodata(nodata)?;
    }
    Ok(())
}

fn validate_candidate_field_source(field: &crate::scene::SceneRasterFieldSource) -> Result<()> {
    let (source, image_index) = field.as_native_tiff();
    let image = &source.info().images[image_index];
    if image.dtype.is_none()
        || image.compression != 1
        || image.orientation != 1
        || image.predictor != 1
        || !matches!(image.planar_configuration, 1 | 2)
    {
        return Err(Error::Unsupported(
            "candidate scalar source needs a native-readable uncompressed top-left TIFF layout with predictor 1"
                .into(),
        ));
    }
    if image.is_mask() || !image.extra_samples.is_empty() {
        return Err(Error::Unsupported(
            "candidate scalar mask/extra-sample TIFF layouts require an explicit scalar IFD".into(),
        ));
    }
    if let Some(nodata) = source.info().nodata {
        field.dtype().validate_nodata(nodata)?;
    }
    Ok(())
}

#[cfg(feature = "orthorect")]
fn validate_orthorect_imagery(scene: &SceneRegistration, ortho: &OrthorectifyPlan) -> Result<()> {
    let options = ortho.options();
    let expected = (
        options.source_width(),
        options.source_height(),
        options.bands(),
        options.dtype(),
    );
    if let Some((source, image_index)) = scene.source.as_native_tiff() {
        let image = source.info().images.get(image_index).ok_or_else(|| {
            Error::InvalidArgument(format!("TIFF image index {image_index} is unavailable"))
        })?;
        if (image.width, image.height, image.bands, image.dtype)
            != (expected.0, expected.1, expected.2, Some(expected.3))
        {
            return Err(Error::InvalidArgument(
                "image TIFF shape, bands, or dtype does not match the orthorectification plan"
                    .into(),
            ));
        }
        validate_declared_nodata(
            "image",
            source.info().nodata,
            options.image_options().source_nodata,
        )?;
        if let Some(file_rpc) = source.info().rpc.as_ref() {
            let file_sensor = crate::SensorModelHandle::rpc(file_rpc.model()?);
            if ortho.sensor().as_ref() != &file_sensor {
                return Err(Error::InvalidArgument(
                    "image GeoTIFF RPC metadata differs from the planned sensor model".into(),
                ));
            }
        }
    } else if let Some(imagery) = scene.source.as_native_tiff_fields() {
        if (
            imagery.shape().0,
            imagery.shape().1,
            imagery.bands(),
            imagery.dtype(),
        ) != expected
        {
            return Err(Error::InvalidArgument(
                "ordered imagery fields do not match the orthorectification plan".into(),
            ));
        }
        for field in imagery.fields() {
            let (source, _) = field.as_native_tiff();
            validate_declared_nodata(
                "ordered image field",
                source.info().nodata,
                options.image_options().source_nodata,
            )?;
            if let Some(file_rpc) = source.info().rpc.as_ref() {
                let file_sensor = crate::SensorModelHandle::rpc(file_rpc.model()?);
                if ortho.sensor().as_ref() != &file_sensor {
                    return Err(Error::InvalidArgument(
                        "ordered image field RPC metadata differs from the planned sensor model"
                            .into(),
                    ));
                }
            }
        }
    } else {
        return Err(Error::Unsupported(
            "orthorectification imagery must retain native TIFF fields".into(),
        ));
    }
    Ok(())
}

#[cfg(feature = "orthorect")]
fn validate_orthorect_terrain(
    ortho: &OrthorectifyPlan,
    source: &crate::RasterSource,
    image_index: usize,
) -> Result<()> {
    let image = source.info().images.get(image_index).ok_or_else(|| {
        Error::InvalidArgument(format!("DEM TIFF image index {image_index} is unavailable"))
    })?;
    if image.sample_type.is_none()
        || image.compression != 1
        || image.orientation != 1
        || image.predictor != 1
        || !matches!(image.planar_configuration, 1 | 2)
    {
        return Err(Error::Unsupported(
            "DEM needs a native-readable uncompressed top-left TIFF layout with predictor 1".into(),
        ));
    }
    if image.is_mask() || !image.extra_samples.is_empty() {
        return Err(Error::Unsupported(
            "DEM mask/extra-sample layouts need an explicit retained validity source".into(),
        ));
    }
    let terrain = ortho.terrain();
    let grid = terrain.grid();
    if image.width != grid.width || image.height != grid.height || image.bands != 1 {
        return Err(Error::InvalidArgument(
            "DEM TIFF shape or band count does not match the terrain plan".into(),
        ));
    }
    let detected = match image.sample_type {
        Some(NativeSampleType::I16) => Some(TerrainDataType::I16),
        Some(NativeSampleType::I32) => Some(TerrainDataType::I32),
        Some(NativeSampleType::F32) => Some(TerrainDataType::F32),
        Some(NativeSampleType::F64) => Some(TerrainDataType::F64),
        _ => None,
    };
    let planned = terrain.options().dtype;
    if detected != Some(planned) {
        return Err(Error::InvalidArgument(format!(
            "DEM TIFF sample type {:?}/{:?} does not match planned {planned:?}",
            image.bits_per_sample, image.sample_format
        )));
    }
    let transform = source.info().transform.ok_or_else(|| {
        Error::Unsupported("DEM TIFF has no native pixel-corner grid transform".into())
    })?;
    if transform != grid.transform {
        return Err(Error::InvalidArgument(
            "DEM TIFF transform differs from the terrain plan".into(),
        ));
    }
    crate::terrain::validate_dem_crs(source, &grid.crs)?;
    validate_declared_nodata("DEM", source.info().nodata, terrain.options().nodata)
}

#[cfg(feature = "orthorect")]
fn validate_declared_nodata(label: &str, file: Option<f64>, planned: Option<f64>) -> Result<()> {
    crate::terrain::validate_declared_nodata(label, file, planned)
}

fn unique_source_cache_capacity(
    registry: &SceneRegistry,
    #[cfg(feature = "orthorect")] orthorect_terrain: &HashMap<SceneId, OrthorectifyTerrainSource>,
) -> Result<usize> {
    let mut seen = HashSet::new();
    let mut total = 0usize;
    for scene in registry.scenes() {
        imagery_source(scene)?.try_for_each_file(|source, _| {
            let identity = Arc::as_ptr(source) as usize;
            if seen.insert(identity) {
                let explanation = source.explain_json();
                let capacity =
                    json_usize_after(&explanation, "\"chunk_cache\":{\"capacity_bytes\":")?;
                total = total.checked_add(capacity).ok_or_else(|| {
                    Error::ResourceLimit("source cache capacities overflow".into())
                })?;
            }
            Ok(())
        })?;
        let candidates = scene.source().candidate_sources();
        for field in [
            candidates.validity.as_ref().map(|source| source.field()),
            candidates.qa.as_ref(),
            candidates.quality.as_ref(),
            candidates.index.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            let (field_source, _) = field.as_native_tiff();
            let identity = Arc::as_ptr(field_source) as usize;
            if seen.insert(identity) {
                let explanation = field_source.explain_json();
                let capacity =
                    json_usize_after(&explanation, "\"chunk_cache\":{\"capacity_bytes\":")?;
                total = total.checked_add(capacity).ok_or_else(|| {
                    Error::ResourceLimit("source cache capacities overflow".into())
                })?;
            }
        }
    }
    #[cfg(feature = "orthorect")]
    for terrain in orthorect_terrain.values() {
        let identity = Arc::as_ptr(&terrain.source) as usize;
        if seen.insert(identity) {
            let explanation = terrain.source.explain_json();
            let capacity = json_usize_after(&explanation, "\"chunk_cache\":{\"capacity_bytes\":")?;
            total = total
                .checked_add(capacity)
                .ok_or_else(|| Error::ResourceLimit("source cache capacities overflow".into()))?;
        }
    }
    Ok(total)
}
