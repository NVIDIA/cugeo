// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl OrthorectifyPlan {
    fn validate_exact_source_arguments<G: HostGeometry>(
        &self,
        geometry: &G,
        source: Option<&Raster<'_>>,
        source_origin: Option<(usize, usize)>,
        source_validity: Option<&[u8]>,
    ) -> Result<()> {
        if !std::ptr::eq(self, Arc::as_ptr(geometry.plan())) {
            return Err(Error::InvalidArgument(
                "geometry belongs to a different orthorectification plan".into(),
            ));
        }
        match geometry.receipt().source_window {
            Some(window) if source_origin != Some((window.x, window.y)) => {
                return Err(Error::InvalidArgument(
                    "source view must start at the exact geometry ROI origin".into(),
                ));
            }
            None if source.is_some() || source_origin.is_some() || source_validity.is_some() => {
                return Err(Error::InvalidArgument(
                    "empty geometry ROI requires no source view, origin, or validity".into(),
                ));
            }
            _ => {}
        }
        Ok(())
    }

    /// Convenience full-source, full-destination host execution.
    #[allow(clippy::too_many_arguments)]
    pub fn orthorectify_host(
        self: &Arc<Self>,
        source: Raster<'_>,
        terrain: TerrainView<'_>,
        destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [OrthorectifyPixelStatus],
    ) -> Result<OrthorectifyReceipt> {
        self.orthorectify_host_with_compute_receipt(
            source,
            terrain,
            destination,
            source_validity,
            destination_validity,
            status,
        )
        .map(|(receipt, _)| receipt)
    }

    /// Full-source convenience returning sampling route/accounting in addition
    /// to the established orthorectification receipt. Geometry allocations and
    /// timing remain outside the sampling receipt boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn orthorectify_host_with_compute_receipt(
        self: &Arc<Self>,
        source: Raster<'_>,
        terrain: TerrainView<'_>,
        destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [OrthorectifyPixelStatus],
    ) -> Result<(OrthorectifyReceipt, ComputeReceipt)> {
        if (source.width, source.height, source.bands, source.dtype)
            != (
                self.options.source.width,
                self.options.source.height,
                self.options.bands,
                self.options.dtype,
            )
        {
            return Err(Error::InvalidArgument(
                "full-source raster does not match the orthorectification plan".into(),
            ));
        }
        let tile = OrthorectifyTile {
            x: 0,
            y: 0,
            width: self.options.destination.width,
            height: self.options.destination.height,
        };
        let geometry = self.geometry_host(terrain, tile)?;
        let has_source = geometry.source_window().is_some();
        self.sample_host_impl(
            &geometry,
            has_source.then_some(source),
            has_source.then_some((0, 0)),
            destination,
            if has_source { source_validity } else { None },
            destination_validity,
            status,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_host_impl<G: HostGeometry>(
        &self,
        geometry: &G,
        source: Option<Raster<'_>>,
        source_origin: Option<(usize, usize)>,
        mut destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [OrthorectifyPixelStatus],
    ) -> Result<(OrthorectifyReceipt, ComputeReceipt)> {
        let total_started = Instant::now();
        let count = self.validate_sample_io(
            geometry,
            source.as_ref(),
            source_origin,
            &destination,
            source_validity,
            destination_validity.as_deref(),
            status,
        )?;
        let source_layout = source.as_ref().map(exact_layout).transpose()?;
        let destination_layout = exact_mut_layout(&destination)?;
        let route = source_layout.map_or(ComputeRoute::Generic, direct_route);
        let sampler = crate::AffinePlan::new(
            self.options.source.width,
            self.options.source.height,
            destination.width,
            destination.height,
            self.options.bands,
            self.options.dtype,
            [0., 1., 0., 0., 0., 1.],
            self.options.image,
        )?;
        let logical_bytes = source
            .as_ref()
            .map(|source| {
                checked_logical_bytes(source.width, source.height, source.bands, source.dtype)
            })
            .transpose()?
            .unwrap_or(0);
        let output_bytes = checked_logical_bytes(
            destination.width,
            destination.height,
            destination.bands,
            destination.dtype,
        )?;
        let preparation_time_ns = elapsed_ns(total_started);
        let execution_started = Instant::now();
        let mut failures = geometry.receipt().failures;
        let tile = geometry.tile();
        crate::warp::source_map::sample_host(
            &sampler,
            geometry.source_x(),
            geometry.source_y(),
            |i| geometry.detailed_status()[i].public_status(),
            source.as_ref(),
            source_origin,
            &mut destination,
            source_validity,
            destination_validity,
            status,
        )?;
        let mut valid_pixels = 0;
        for value in &status[..count] {
            match value {
                PixelStatus::Valid => valid_pixels += 1,
                PixelStatus::SourceNodata => failures.source_nodata += 1,
                _ => {}
            }
        }
        let execution_time_ns = elapsed_ns(execution_started);
        Ok((
            OrthorectifyReceipt {
                tile,
                source_window: geometry.receipt().source_window,
                source_origin,
                valid_pixels,
                failures,
            },
            compute_receipt(
                source_layout,
                destination_layout,
                route,
                ComputeBackend::HostGeneric,
                logical_bytes,
                output_bytes,
                0,
                0,
                0,
                preparation_time_ns,
                None,
                Some(execution_time_ns),
                elapsed_ns(total_started),
            ),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_sample_io<G: HostGeometry>(
        &self,
        geometry: &G,
        source: Option<&Raster<'_>>,
        source_origin: Option<(usize, usize)>,
        destination: &RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&[u8]>,
        status: &[OrthorectifyPixelStatus],
    ) -> Result<usize> {
        if !std::ptr::eq(self, Arc::as_ptr(geometry.plan())) {
            return Err(Error::InvalidArgument(
                "geometry belongs to a different orthorectification plan".into(),
            ));
        }
        let tile = geometry.tile();
        let count = tile.pixels()?;
        if (
            destination.width,
            destination.height,
            destination.bands,
            destination.dtype,
        ) != (
            tile.width,
            tile.height,
            self.options.bands,
            self.options.dtype,
        ) {
            return Err(Error::InvalidArgument(
                "destination raster does not match the geometry tile or image schema".into(),
            ));
        }
        if status.len() < count {
            return Err(Error::Buffer(
                "orthorectification status buffer is too small".into(),
            ));
        }
        if destination_validity.is_some_and(|bits| bits.len() < count.div_ceil(8)) {
            return Err(Error::Buffer(
                "destination validity bitmap is too small".into(),
            ));
        }

        match (geometry.receipt().source_window, source, source_origin) {
            (None, None, None) => {
                if source_validity.is_some() {
                    return Err(Error::InvalidArgument(
                        "source validity was supplied without a source view".into(),
                    ));
                }
            }
            (Some(window), Some(source), Some((origin_x, origin_y))) => {
                if (source.bands, source.dtype) != (self.options.bands, self.options.dtype) {
                    return Err(Error::InvalidArgument(
                        "source view band count or dtype does not match the plan".into(),
                    ));
                }
                let end_x = origin_x
                    .checked_add(source.width)
                    .ok_or_else(|| Error::Buffer("source view x range overflows size_t".into()))?;
                let end_y = origin_y
                    .checked_add(source.height)
                    .ok_or_else(|| Error::Buffer("source view y range overflows size_t".into()))?;
                if end_x > self.options.source.width || end_y > self.options.source.height {
                    return Err(Error::InvalidArgument(
                        "source view lies outside the planned source image".into(),
                    ));
                }
                if origin_x > window.x
                    || origin_y > window.y
                    || end_x
                        < window.checked_end_x().ok_or_else(|| {
                            Error::Buffer("geometry ROI x range overflows size_t".into())
                        })?
                    || end_y
                        < window.checked_end_y().ok_or_else(|| {
                            Error::Buffer("geometry ROI y range overflows size_t".into())
                        })?
                {
                    return Err(Error::InvalidArgument(
                        "source view does not cover the exact geometry ROI".into(),
                    ));
                }
                let source_pixels = source.width.checked_mul(source.height).ok_or_else(|| {
                    Error::Buffer("source validity length overflows size_t".into())
                })?;
                if source_validity.is_some_and(|bits| bits.len() < source_pixels.div_ceil(8)) {
                    return Err(Error::Buffer("source validity bitmap is too small".into()));
                }
            }
            _ => {
                return Err(Error::InvalidArgument(
                    "source view, source origin, and geometry ROI presence are inconsistent".into(),
                ));
            }
        }
        Ok(count)
    }
}

/// West, south, east, north degrees covering the destination grid in the
/// geographic terrain CRS, from points along the grid's edges.
fn geographic_footprint(
    grid: &OrthorectifyGrid,
    to_terrain: Option<&CoordinatePlan>,
) -> Result<[f64; 4]> {
    const STEPS: usize = 16;
    let (width, height) = (grid.width as f64, grid.height as f64);
    let mut x = Vec::with_capacity(4 * (STEPS + 1));
    let mut y = Vec::with_capacity(4 * (STEPS + 1));
    for step in 0..=STEPS {
        let fraction = step as f64 / STEPS as f64;
        for (column, row) in [
            (fraction * width, 0.0),
            (fraction * width, height),
            (0.0, fraction * height),
            (width, fraction * height),
        ] {
            let (east, north) = grid.coordinate(column, row);
            x.push(east);
            y.push(north);
        }
    }
    let mut status = vec![0u8; x.len()];
    if let Some(plan) = to_terrain {
        plan.transform_in_place(&mut x, &mut y, &mut status)?;
    }
    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for index in 0..x.len() {
        if status[index] != 0 || !x[index].is_finite() || !y[index].is_finite() {
            continue;
        }
        bounds[0] = bounds[0].min(x[index]);
        bounds[1] = bounds[1].min(y[index]);
        bounds[2] = bounds[2].max(x[index]);
        bounds[3] = bounds[3].max(y[index]);
    }
    if !bounds.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidArgument(
            "the destination grid has no terrain footprint for vertical datum resolution".into(),
        ));
    }
    if bounds[0] < -360.0 || bounds[2] > 360.0 || bounds[1] < -90.0 || bounds[3] > 90.0 {
        return Err(Error::Unsupported(
            "a terrain vertical datum currently requires a geographic terrain CRS".into(),
        ));
    }
    Ok(bounds)
}

fn generate_grid_coordinates(
    grid: &OrthorectifyGrid,
    tile: OrthorectifyTile,
    x: &mut [f64],
    y: &mut [f64],
) {
    for row in 0..tile.height {
        for column in 0..tile.width {
            let index = row * tile.width + column;
            let coordinate =
                grid.coordinate((tile.x + column) as f64 + 0.5, (tile.y + row) as f64 + 0.5);
            x[index] = coordinate.0;
            y[index] = coordinate.1;
        }
    }
}

fn sampling_footprint(interpolation: Interpolation) -> SamplingFootprint {
    match interpolation {
        Interpolation::Nearest => SamplingFootprint::Nearest,
        Interpolation::Bilinear => SamplingFootprint::Bilinear,
    }
}

fn try_filled_vec<T: Clone>(value: T, count: usize, name: &str) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|error| {
        Error::ResourceLimit(format!("could not reserve {count} {name}: {error}"))
    })?;
    values.resize(count, value);
    Ok(values)
}

fn footprint_fully_inside(
    x: f64,
    y: f64,
    extent: RasterExtent,
    footprint: SamplingFootprint,
) -> bool {
    if !x.is_finite() || !y.is_finite() {
        return false;
    }
    match footprint {
        SamplingFootprint::Nearest => {
            x >= 0.0
                && y >= 0.0
                && x.floor() < extent.width as f64
                && y.floor() < extent.height as f64
        }
        SamplingFootprint::Bilinear => {
            crate::warp::bilinear_axis(x, extent.width).is_some()
                && crate::warp::bilinear_axis(y, extent.height).is_some()
        }
    }
}
