// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn validate_sources(
    ortho: &OrthorectifyPlan,
    image: &RasterSource,
    dem: &RasterSource,
    options: &OrthorectifyFileOptions,
) -> Result<()> {
    if image.info().images.iter().any(ImageInfo::is_mask) {
        return Err(Error::Unsupported(
            "image TIFF mask IFD application is not implemented by the file pipeline".into(),
        ));
    }
    if dem.info().images.iter().any(ImageInfo::is_mask) {
        return Err(Error::Unsupported(
            "DEM TIFF mask IFD application is not implemented by the file pipeline".into(),
        ));
    }
    let image_info = source_image(image, options.image_index, "image")?;
    let plan_options = ortho.options();
    if (
        image_info.width,
        image_info.height,
        image_info.bands,
        image_info.sample_type,
    ) != (
        plan_options.source_width(),
        plan_options.source_height(),
        plan_options.bands(),
        Some(NativeSampleType::from(plan_options.dtype())),
    ) {
        return Err(Error::InvalidArgument(
            "image TIFF shape, bands, or native sample type does not match the orthorectification plan"
                .into(),
        ));
    }
    validate_declared_nodata(
        "image",
        image.info().nodata,
        plan_options.image_options().source_nodata,
    )?;
    if let Some(file_rpc) = image.info().rpc.as_ref() {
        let file_sensor = crate::SensorModelHandle::rpc(file_rpc.model()?);
        if ortho.sensor().as_ref() != &file_sensor {
            return Err(Error::InvalidArgument(
                "image GeoTIFF RPC metadata differs from the planned sensor model".into(),
            ));
        }
    }

    let dem_info = source_image(dem, options.dem_image_index, "DEM")?;
    let terrain = ortho.terrain();
    let grid = terrain.grid();
    if dem_info.width != grid.width || dem_info.height != grid.height || dem_info.bands != 1 {
        return Err(Error::InvalidArgument(
            "DEM TIFF shape or band count does not match the terrain plan".into(),
        ));
    }
    validate_dem_dtype(dem_info, terrain.options().dtype)?;
    validate_dem_scale_offset(dem_info, terrain.options())?;
    let transform = dem.info().transform.ok_or_else(|| {
        Error::Unsupported("DEM TIFF has no native pixel-corner grid transform".into())
    })?;
    if transform != grid.transform {
        return Err(Error::InvalidArgument(
            "DEM TIFF transform differs from the terrain plan".into(),
        ));
    }
    if ortho.vertical_datum().is_none() {
        crate::terrain::validate_dem_crs(dem, &grid.crs)?;
    }
    crate::terrain::validate_dem_nodata(dem_info, terrain.options().nodata)?;

    if options.backends == OrthorectifyBackendPolicy::host_native() {
        validate_native_read(image_info, "image")?;
        validate_native_read(dem_info, "DEM")?;
    }
    Ok(())
}

fn validate_dem_scale_offset(
    dem: &ImageInfo,
    terrain: &crate::terrain::TerrainOptions,
) -> Result<()> {
    let (declared_scale, declared_offset) =
        crate::terrain::dem_scale_offset(dem, terrain.scale, terrain.offset)?;
    if declared_scale.to_bits() != terrain.scale.to_bits()
        || declared_offset.to_bits() != terrain.offset.to_bits()
    {
        return Err(Error::InvalidArgument(
            "DEM TIFF scale or offset differs from the terrain plan".into(),
        ));
    }
    Ok(())
}

fn source_image<'a>(source: &'a RasterSource, index: usize, label: &str) -> Result<&'a ImageInfo> {
    source.info().images.get(index).ok_or_else(|| {
        Error::InvalidArgument(format!("{label} TIFF image index {index} is unavailable"))
    })
}

fn validate_native_read(image: &ImageInfo, label: &str) -> Result<()> {
    if image.sample_type.is_none() {
        return Err(Error::Unsupported(format!(
            "native {label} TIFF reads do not support bits={:?}, sample_format={:?}",
            image.bits_per_sample, image.sample_format
        )));
    }
    if image.compression != 1 {
        return Err(Error::Unsupported(format!(
            "native {label} TIFF reads require uncompressed storage; compression code is {}",
            image.compression
        )));
    }
    if image.orientation != 1 || image.predictor != 1 {
        return Err(Error::Unsupported(format!(
            "native {label} TIFF reads require orientation 1 and predictor 1"
        )));
    }
    if !matches!(image.planar_configuration, 1 | 2) {
        return Err(Error::Unsupported(format!(
            "native {label} TIFF planar configuration {} is unsupported",
            image.planar_configuration
        )));
    }
    Ok(())
}

fn validate_dem_dtype(image: &ImageInfo, planned: TerrainDataType) -> Result<NativeSampleType> {
    let expected = match planned {
        TerrainDataType::I16 => NativeSampleType::I16,
        TerrainDataType::I32 => NativeSampleType::I32,
        TerrainDataType::F32 => NativeSampleType::F32,
        TerrainDataType::F64 => NativeSampleType::F64,
    };
    if image.sample_type != Some(expected) {
        return Err(Error::InvalidArgument(format!(
            "DEM TIFF native sample type {:?} (bits={:?}, sample_format={:?}) does not match planned {planned:?}",
            image.sample_type, image.bits_per_sample, image.sample_format
        )));
    }
    Ok(expected)
}

fn validate_declared_nodata(label: &str, file: Option<f64>, planned: Option<f64>) -> Result<()> {
    crate::terrain::validate_declared_nodata(label, file, planned)
}

fn terrain_view<'a>(
    ortho: &OrthorectifyPlan,
    window: PixelWindow,
    bytes: &'a [u8],
) -> Result<TerrainView<'a>> {
    crate::terrain::packed_window_view(ortho.terrain(), window, bytes)
}

fn validate_output(
    ortho: &OrthorectifyPlan,
    destination: &RasterMut<'_>,
    destination_validity: Option<&[u8]>,
    status: &[PixelStatus],
) -> Result<()> {
    let options = ortho.options();
    let grid = options.destination();
    if (
        destination.width,
        destination.height,
        destination.bands,
        destination.dtype,
    ) != (
        grid.width(),
        grid.height(),
        options.bands(),
        options.dtype(),
    ) {
        return Err(Error::InvalidArgument(
            "file-pipeline destination raster does not match the orthorectification plan".into(),
        ));
    }
    let pixels = grid
        .width()
        .checked_mul(grid.height())
        .ok_or_else(|| Error::ResourceLimit("destination pixel count overflows size_t".into()))?;
    if status.len() < pixels {
        return Err(Error::Buffer(
            "file-pipeline destination status buffer is too small".into(),
        ));
    }
    if destination_validity.is_some_and(|bits| bits.len() < pixels.div_ceil(8)) {
        return Err(Error::Buffer(
            "file-pipeline destination validity bitmap is too small".into(),
        ));
    }
    Ok(())
}
