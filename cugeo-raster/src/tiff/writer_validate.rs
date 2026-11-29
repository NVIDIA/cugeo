// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn validate_write_profile(profile: &RasterWriteProfile) -> Result<()> {
    if profile.driver == RasterWriteDriver::Jp2 {
        #[cfg(feature = "nvjpeg2k")]
        {
            return validate_jp2_write_profile(profile);
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            return Err(Error::Unsupported(
                "JP2 writing requires a build with the nvjpeg2k feature".into(),
            ));
        }
    }
    if profile.compression == RasterWriteCompression::Jpeg2000Lossless {
        return Err(Error::InvalidArgument(
            "GeoTIFF and COG output cannot use the JPEG 2000 codec".into(),
        ));
    }
    match profile.block_layout {
        TiffWriteBlockLayout::Strips { rows_per_strip } => {
            if rows_per_strip == 0 || rows_per_strip > profile.height {
                return Err(Error::InvalidArgument(
                    "rows per strip must be in 1..=height".into(),
                ));
            }
        }
        TiffWriteBlockLayout::Tiles { width, height } => {
            if width == 0 || height == 0 || width % 16 != 0 || height % 16 != 0 {
                return Err(Error::InvalidArgument(
                    "TIFF tile width and height must be positive multiples of 16".into(),
                ));
            }
        }
    }
    match profile.driver {
        RasterWriteDriver::GeoTiff => {
            if !profile.overview_factors.is_empty() || profile.overview_resampling.is_some() {
                return Err(Error::Unsupported(
                    "GeoTIFF overview writing is currently available only through driver='COG'"
                        .into(),
                ));
            }
        }
        RasterWriteDriver::Cog => {
            let TiffWriteBlockLayout::Tiles { width, height } = profile.block_layout else {
                return Err(Error::InvalidArgument(
                    "COG output requires tiled storage".into(),
                ));
            };
            if profile.overview_resampling != Some(OverviewResampling::Nearest) {
                return Err(Error::InvalidArgument(
                    "COG output requires explicit nearest overview resampling".into(),
                ));
            }
            validate_overview_factors(profile.width, profile.height, &profile.overview_factors)?;
            let factor = *profile.overview_factors.last().ok_or_else(|| {
                Error::InvalidArgument("COG output requires at least one overview factor".into())
            })?;
            let smallest_width = profile.width.div_ceil(factor);
            let smallest_height = profile.height.div_ceil(factor);
            if smallest_width > width && smallest_height > height {
                return Err(Error::InvalidArgument(
                    "the last COG overview must fit in one tile along at least one dimension"
                        .into(),
                ));
            }
        }
        RasterWriteDriver::Jp2 => unreachable!(),
    }
    if profile.transform.is_some()
        || profile.crs.is_some()
        || !matches!(profile.pixel_interpretation, PixelInterpretation::Absent)
    {
        let transform = profile.transform.ok_or_else(|| {
            Error::InvalidArgument("georeferenced output requires a transform".into())
        })?;
        validate_output_transform(transform)?;
        let crs = profile
            .crs
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("georeferenced output requires a CRS".into()))?;
        validate_output_crs(crs)?;
        if !matches!(
            profile.pixel_interpretation,
            PixelInterpretation::Area | PixelInterpretation::Point
        ) {
            return Err(Error::InvalidArgument(
                "georeferenced output requires area or point pixel interpretation".into(),
            ));
        }
    }
    for band in &profile.bands {
        if band.scale.is_some_and(|value| !value.is_finite())
            || band.offset.is_some_and(|value| !value.is_finite())
        {
            return Err(Error::InvalidArgument(
                "output band scale and offset must be finite".into(),
            ));
        }
    }
    if profile.nodata.is_some_and(f64::is_infinite) {
        return Err(Error::InvalidArgument(
            "output nodata must be finite or NaN".into(),
        ));
    }
    output_photometric(&profile.bands)?;
    Ok(())
}

fn validate_overview_factors(width: usize, height: usize, factors: &[usize]) -> Result<()> {
    let mut previous = 1_usize;
    for &factor in factors {
        if factor <= previous {
            return Err(Error::InvalidArgument(
                "overview factors must be strictly increasing integers greater than one".into(),
            ));
        }
        if width.div_ceil(factor) == 0 || height.div_ceil(factor) == 0 {
            return Err(Error::InvalidArgument(
                "overview dimensions must be nonzero".into(),
            ));
        }
        previous = factor;
    }
    Ok(())
}

fn validate_source_matches(profile: &RasterWriteProfile, source: &NativeRaster<'_>) -> Result<()> {
    validate_source_schema(
        profile,
        source.width(),
        source.height(),
        source.bands(),
        source.sample_type(),
    )
}

fn validate_device_source_matches(
    profile: &RasterWriteProfile,
    source: &NativeDeviceRaster<'_>,
) -> Result<()> {
    validate_source_schema(
        profile,
        source.width(),
        source.height(),
        source.bands(),
        source.sample_type(),
    )
}

fn validate_source_schema(
    profile: &RasterWriteProfile,
    width: usize,
    height: usize,
    bands: usize,
    sample_type: NativeSampleType,
) -> Result<()> {
    if bands != profile.bands.len() {
        return Err(Error::InvalidArgument(
            "complete writer source band count differs from creation profile".into(),
        ));
    }
    if sample_type != profile.sample_type && profile.driver != RasterWriteDriver::GeoTiff {
        return Err(Error::Unsupported(
            "unsupported meaning: writer dtype conversion".into(),
        ));
    }
    if width != profile.width || height != profile.height {
        return Err(Error::Unsupported(
            "unsupported meaning: pixel write requires spatial resizing".into(),
        ));
    }
    Ok(())
}

fn validate_device_profile(profile: &RasterWriteProfile) -> Result<()> {
    match profile.driver {
        RasterWriteDriver::GeoTiff => {
            if !cfg!(feature = "nvtiff") {
                return Err(Error::Unsupported(
                    "device GeoTIFF writing requires a build with the nvtiff feature".into(),
                ));
            }
            if !matches!(
                profile.sample_type,
                NativeSampleType::U8 | NativeSampleType::U16 | NativeSampleType::F32
            ) {
                return Err(Error::Unsupported(
                    "direct nvTIFF writing supports UInt8, UInt16, and Float32".into(),
                ));
            }
            if !matches!(
                profile.compression,
                RasterWriteCompression::None
                    | RasterWriteCompression::Lzw
                    | RasterWriteCompression::Deflate
            ) {
                return Err(Error::Unsupported(
                    "direct nvTIFF writing supports none, LZW, and Deflate compression".into(),
                ));
            }
            if !(profile.bands.len() == 1 || (3..=5).contains(&profile.bands.len())) {
                return Err(Error::Unsupported(
                    "direct nvTIFF writing supports one or three through five bands".into(),
                ));
            }
        }
        RasterWriteDriver::Jp2 => {
            if !cfg!(feature = "nvjpeg2k") {
                return Err(Error::Unsupported(
                    "device JP2 writing requires a build with the nvjpeg2k feature".into(),
                ));
            }
        }
        RasterWriteDriver::Cog => {
            return Err(Error::Unsupported(
                "device COG encoding is not implemented; use the bounded host COG writer".into(),
            ));
        }
    }
    if profile.width > u32::MAX as usize || profile.height > u32::MAX as usize {
        return Err(Error::Unsupported(
            "device encoder dimensions exceed uint32".into(),
        ));
    }
    if profile.driver == RasterWriteDriver::GeoTiff {
        let fits = match profile.block_layout {
            TiffWriteBlockLayout::Strips { rows_per_strip } => rows_per_strip <= u32::MAX as usize,
            TiffWriteBlockLayout::Tiles { width, height } => {
                width <= u32::MAX as usize && height <= u32::MAX as usize
            }
        };
        if !fits {
            return Err(Error::Unsupported(
                "device encoder block dimensions exceed uint32".into(),
            ));
        }
    }
    Ok(())
}

fn publish_atomic_result(
    target: &Path,
    temporary: PathBuf,
    result: Result<RasterWriteReceipt>,
    directory: Option<&File>,
) -> Result<RasterWriteReceipt> {
    match result {
        Ok(mut receipt) => {
            let publication_started = Instant::now();
            let _receipt_path_lease = if receipt.path != target {
                let (path, lease) = match writer_session::writer_path(target) {
                    Ok(prepared) => prepared,
                    Err(error) => {
                        let _ = std::fs::remove_file(&temporary);
                        return Err(error);
                    }
                };
                receipt.path = path;
                lease
            } else {
                None
            };
            // The receipt promises atomic visibility, not crash-durable rename
            // persistence. Probe and sync the containing directory before the
            // point of no return so an ordinary returned error never follows
            // successful replacement of the target.
            if let Err(error) = sync_parent(target, directory) {
                let _ = std::fs::remove_file(&temporary);
                return Err(error);
            }
            if let Err(error) = writer_session::rename_writer_output(&temporary, directory, target)
            {
                let _ = std::fs::remove_file(&temporary);
                return Err(error);
            }
            receipt.atomically_published = true;
            receipt.timings.publication_ns = elapsed_ns(publication_started);
            Ok(receipt)
        }
        Err(error) => {
            let _ = std::fs::remove_file(&temporary);
            Err(error)
        }
    }
}

fn validate_output_transform(transform: [f64; 6]) -> Result<()> {
    if transform.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidArgument(
            "output transform coefficients must be finite".into(),
        ));
    }
    let [_, a, b, _, d, e] = transform;
    let row_x = a.abs().max(b.abs());
    let row_y = d.abs().max(e.abs());
    if row_x == 0.0 || row_y == 0.0 {
        return Err(Error::InvalidArgument(
            "output transform linear part is singular".into(),
        ));
    }
    let p = (a / row_x) * (e / row_y);
    let q = (b / row_x) * (d / row_y);
    let delta = p - q;
    let permanent = p.abs() + q.abs();
    let unit = 2_f64.powi(-53);
    let gamma_8 = 8.0 * unit / (1.0 - 8.0 * unit);
    if delta.abs() <= gamma_8 * permanent {
        return Err(Error::InvalidArgument(
            "output transform linear part is numerically singular".into(),
        ));
    }
    Ok(())
}

fn validate_output_crs(crs: &Crs) -> Result<()> {
    if !matches!(crs.kind(), CrsKind::GeographicEpsg | CrsKind::ProjectedEpsg) {
        return Err(Error::Unsupported(
            "the first GeoTIFF writer requires an EPSG geographic or projected CRS".into(),
        ));
    }
    let epsg = crs
        .epsg()
        .ok_or_else(|| Error::InvalidArgument("EPSG CRS is missing its code".into()))?;
    if epsg == 0 || epsg > u16::MAX.into() || epsg == u32::from(USER_DEFINED_GEO_KEY) {
        return Err(Error::Unsupported(
            "GeoTIFF EPSG code must fit a nonzero, non-user-defined uint16".into(),
        ));
    }
    Ok(())
}

fn verify_written_profile(
    path: &Path,
    profile: &RasterWriteProfile,
    variant: TiffWriteVariant,
    expected_mask: Option<&mut writer_masks::MaskStaging>,
    buffer_bytes: usize,
) -> Result<()> {
    let dataset = crate::io::Dataset::open(path).map_err(|error| match error {
        Error::Buffer(_) | Error::ResourceLimit(_) => error,
        _ => Error::Io(format!("reopen finalized TIFF {}: {error}", path.display())),
    })?;
    let info = dataset.info();
    let expected_container = match variant {
        TiffWriteVariant::Classic => crate::io::ContainerFormat::ClassicTiff,
        TiffWriteVariant::Big => crate::io::ContainerFormat::BigTiff,
        TiffWriteVariant::Auto => unreachable!(),
    };
    if info.container() != expected_container {
        return Err(Error::Internal(
            "reopened TIFF container differs from the write plan".into(),
        ));
    }
    let image = info
        .image(0)
        .ok_or_else(|| Error::Internal("reopened TIFF has no base image".into()))?;
    if image.width() != profile.width
        || image.height() != profile.height
        || image.bands() != profile.bands.len()
        || image.native_sample_type() != Some(profile.sample_type)
        || image.raw_compression() != profile.compression.tiff_value()
    {
        return Err(Error::Internal(
            "reopened TIFF raster schema differs from the write profile".into(),
        ));
    }
    let georeference = info.georeference();
    if georeference.transform() != profile.transform
        || georeference.pixel_interpretation() != profile.pixel_interpretation
        || !same_optional_float(georeference.nodata(), profile.nodata)
    {
        return Err(Error::Internal(
            "reopened TIFF grid or nodata differs from the write profile".into(),
        ));
    }
    match (georeference.crs(), profile.crs.as_ref()) {
        (None, None) => {}
        (Some(actual), Some(expected))
            if actual.kind() == expected.kind() && actual.epsg() == expected.epsg() => {}
        _ => {
            return Err(Error::Internal(
                "reopened TIFF CRS differs from the write profile".into(),
            ))
        }
    }
    if georeference.rpc() != profile.rpc.as_ref() {
        return Err(Error::Internal(
            "reopened TIFF RPC differs from the write profile".into(),
        ));
    }
    for (index, expected) in profile.bands.iter().enumerate() {
        let actual = image
            .band_info(index)
            .ok_or_else(|| Error::Internal("reopened TIFF is missing band metadata".into()))?;
        if actual.color_interpretation() != expected.color_interpretation
            || actual.extra_sample() != expected.extra_sample
            || !same_optional_float(actual.scale(), expected.scale)
            || !same_optional_float(actual.offset(), expected.offset)
        {
            return Err(Error::Internal(format!(
                "reopened TIFF band {index} metadata differs from the write profile"
            )));
        }
    }
    verify_creation_metadata(profile, image.metadata())?;
    writer_masks::verify(
        dataset.as_raster_source(),
        profile,
        expected_mask,
        buffer_bytes,
    )?;
    Ok(())
}

fn same_optional_float(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) if left.is_nan() && right.is_nan() => true,
        (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
        _ => false,
    }
}
