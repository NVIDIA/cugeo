// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Immutable, shareable host orthorectification plan.
pub struct OrthorectifyPlan {
    sensor: Arc<SensorModelHandle>,
    terrain: Arc<TerrainPlan>,
    options: OrthorectifyOptions,

    destination_to_terrain: Option<CoordinatePlan>,

    destination_to_wgs84: Option<CoordinatePlan>,
    vertical: Option<VerticalRoute>,
    #[cfg(feature = "cuda")]
    terrain_horizontal_crs: String,
}

impl OrthorectifyPlan {
    /// Plan orthorectification over terrain declared as WGS84 ellipsoidal heights.
    pub fn new(
        sensor: Arc<SensorModelHandle>,
        terrain: Arc<TerrainPlan>,
        options: OrthorectifyOptions,
    ) -> Result<Self> {
        if terrain.options().vertical_reference != TerrainVerticalReference::Wgs84Ellipsoid {
            return Err(Error::Unsupported(
                "orthometric terrain requires OrthorectifyPlan::with_vertical_datum".into(),
            ));
        }
        Self::build(sensor, terrain, options, None)
    }

    /// Plan orthorectification over orthometric terrain heights.
    ///
    /// Each sampled terrain point's X/Y/height is transformed together from
    /// the complete declared compound CRS to [`RPC_GROUND_CRS`]
    /// before RPC evaluation. The operation is resolved once, over the
    /// destination grid's WGS84 footprint. Rows the operation cannot transform,
    /// including those outside the vertical model's grid, fail with a
    /// coordinate status; no uncorrected height is used.
    pub fn with_vertical_datum(
        sensor: Arc<SensorModelHandle>,
        terrain: Arc<TerrainPlan>,
        options: OrthorectifyOptions,
        datum: TerrainVerticalDatum,
    ) -> Result<Self> {
        if terrain.options().vertical_reference != TerrainVerticalReference::Orthometric {
            return Err(Error::InvalidArgument(
                "a terrain vertical datum requires terrain declared as orthometric".into(),
            ));
        }
        Self::build(sensor, terrain, options, Some(datum))
    }

    fn build(
        sensor: Arc<SensorModelHandle>,
        terrain: Arc<TerrainPlan>,
        options: OrthorectifyOptions,
        datum: Option<TerrainVerticalDatum>,
    ) -> Result<Self> {
        {
            let terrain_horizontal_crs = match &datum {
                Some(datum) => {
                    let horizontal = datum.horizontal_for(terrain.crs())?;
                    horizontal.wkt()?.to_string()
                }
                None => terrain.crs().to_owned(),
            };
            let destination_to_terrain = CoordinatePlan::between(
                options.destination.crs(),
                &terrain_horizontal_crs,
                "destination-to-terrain",
            )?;
            let (destination_to_wgs84, vertical) = match datum {
                None => (
                    CoordinatePlan::between(
                        options.destination.crs(),
                        WGS84_CRS,
                        "destination-to-WGS84",
                    )?,
                    None,
                ),
                Some(datum) => {
                    let area = geographic_footprint(
                        &options.destination,
                        destination_to_terrain.as_ref(),
                    )?;
                    (None, Some(VerticalRoute::resolve(&datum, area)?))
                }
            };
            Ok(Self {
                sensor,
                terrain,
                options,
                destination_to_terrain,
                destination_to_wgs84,
                vertical,
                #[cfg(feature = "cuda")]
                terrain_horizontal_crs,
            })
        }
    }

    /// Declared vertical datum, when terrain heights are orthometric.
    pub fn vertical_datum(&self) -> Option<&TerrainVerticalDatum> {
        self.vertical.as_ref().map(VerticalRoute::datum)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn terrain_horizontal_crs(&self) -> &str {
        &self.terrain_horizontal_crs
    }

    pub(crate) fn vertical_route(&self) -> Option<&VerticalRoute> {
        self.vertical.as_ref()
    }

    pub const fn options(&self) -> &OrthorectifyOptions {
        &self.options
    }

    pub fn sensor(&self) -> &Arc<SensorModelHandle> {
        &self.sensor
    }

    pub fn terrain(&self) -> &Arc<TerrainPlan> {
        &self.terrain
    }

    pub fn tiles(
        &self,
        preferred_width: usize,
        preferred_height: usize,
    ) -> Result<Vec<OrthorectifyTile>> {
        if preferred_width == 0 || preferred_height == 0 {
            return Err(Error::InvalidArgument(
                "preferred destination tile dimensions must be nonzero".into(),
            ));
        }
        let tile_width = preferred_width.min(self.options.destination.width);
        let tile_height = preferred_height.min(self.options.destination.height);
        let tile_count = self
            .options
            .destination
            .width
            .div_ceil(tile_width)
            .checked_mul(self.options.destination.height.div_ceil(tile_height))
            .ok_or_else(|| {
                Error::ResourceLimit("destination tile count overflows size_t".into())
            })?;
        let mut tiles = Vec::new();
        tiles.try_reserve_exact(tile_count).map_err(|error| {
            Error::ResourceLimit(format!(
                "could not reserve {tile_count} destination tiles: {error}"
            ))
        })?;
        for y in (0..self.options.destination.height).step_by(tile_height) {
            for x in (0..self.options.destination.width).step_by(tile_width) {
                tiles.push(OrthorectifyTile {
                    x,
                    y,
                    width: tile_width.min(self.options.destination.width - x),
                    height: tile_height.min(self.options.destination.height - y),
                });
            }
        }
        Ok(tiles)
    }

    /// Compute the exact terrain pixels needed to execute one destination tile.
    ///
    /// This convenience form allocates tile-sized coordinate workspace. Use
    /// [`Self::terrain_window_host_into`] when the caller owns or pools that
    /// workspace. The returned half-open window is expressed in the full
    /// terrain grid, and can be paired with [`TerrainView::from_raw_window`].
    pub fn terrain_window_host(&self, tile: OrthorectifyTile) -> Result<Option<PixelWindow>> {
        tile.validate(&self.options.destination)?;
        let count = tile.pixels()?;
        let mut x = try_filled_vec(f64::NAN, count, "terrain-window x coordinates")?;
        let mut y = try_filled_vec(f64::NAN, count, "terrain-window y coordinates")?;
        let mut status = try_filled_vec(0u8, count, "terrain-window coordinate status")?;
        self.terrain_window_host_into(tile, &mut x, &mut y, &mut status)
    }

    /// Compute an exact terrain window using caller-owned tile-sized arrays.
    ///
    /// `x`, `y`, and `status` must each contain exactly `tile.width *
    /// tile.height` elements. Coordinate-transform failures are excluded from
    /// the ROI; the later geometry phase records their per-pixel statuses.
    pub fn terrain_window_host_into(
        &self,
        tile: OrthorectifyTile,
        x: &mut [f64],
        y: &mut [f64],
        status: &mut [u8],
    ) -> Result<Option<PixelWindow>> {
        tile.validate(&self.options.destination)?;
        let count = tile.pixels()?;
        if x.len() != count || y.len() != count || status.len() != count {
            return Err(Error::Buffer(format!(
                "terrain-window workspace must contain exactly {count} elements per array"
            )));
        }

        generate_grid_coordinates(&self.options.destination, tile, x, y);
        status.fill(0);

        if let Some(plan) = &self.destination_to_terrain {
            plan.transform_in_place(x, y, status)?;
        }

        let terrain_grid = self.terrain.grid();
        let extent = RasterExtent::new(terrain_grid.width, terrain_grid.height)?;
        let footprint = sampling_footprint(self.terrain.options().interpolation);
        let mut reduction = CoordinateWindowAccumulator::new(extent, footprint);
        for index in 0..count {
            if status[index] == 0 {
                match self.terrain.coordinate_to_pixel(x[index], y[index]) {
                    Ok((pixel_x, pixel_y)) => {
                        x[index] = pixel_x;
                        y[index] = pixel_y;
                    }
                    Err(_) => status[index] = 1,
                }
            }
            reduction.push(x[index], y[index], status[index])?;
        }
        Ok(reduction.finish().window)
    }

    /// Execute the host geometry phase synchronously.
    pub fn geometry_host(
        self: &Arc<Self>,
        terrain: TerrainView<'_>,
        tile: OrthorectifyTile,
    ) -> Result<OrthorectifyGeometry> {
        tile.validate(&self.options.destination)?;
        self.terrain.validate_view(&terrain)?;
        let count = tile.pixels()?;
        let mut source_x = try_filled_vec(f64::NAN, count, "source x coordinates")?;
        let mut source_y = try_filled_vec(f64::NAN, count, "source y coordinates")?;
        let mut heights = try_filled_vec(f64::NAN, count, "terrain heights")?;
        let mut coordinate_status = try_filled_vec(0u8, count, "coordinate status")?;
        let mut detailed_status = try_filled_vec(
            OrthorectifyDetailedStatus::Valid,
            count,
            "detailed geometry status",
        )?;
        let receipt = self.geometry_host_core(
            &terrain,
            tile,
            &mut source_x,
            &mut source_y,
            &mut heights,
            &mut coordinate_status,
            &mut detailed_status,
        )?;
        Ok(OrthorectifyGeometry {
            plan: Arc::clone(self),
            tile,
            source_x,
            source_y,
            detailed_status,
            receipt,
        })
    }

    /// Query the exact packed storage required by [`Self::geometry_host_into`].
    pub fn geometry_host_scratch_layout(
        &self,
        tile: OrthorectifyTile,
    ) -> Result<OrthorectifyHostScratchLayout> {
        tile.validate(&self.options.destination)?;
        let pixels = tile.pixels()?;
        let ordinates_bytes = pixels
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| {
                Error::ResourceLimit("geometry ordinate bytes overflow size_t".into())
            })?;
        let source_x_offset = 0;
        let source_y_offset = ordinates_bytes;
        let heights_offset = ordinates_bytes.checked_mul(2).ok_or_else(|| {
            Error::ResourceLimit("geometry height offset overflows size_t".into())
        })?;
        let coordinate_status_offset = ordinates_bytes.checked_mul(3).ok_or_else(|| {
            Error::ResourceLimit("geometry status offset overflows size_t".into())
        })?;
        let detailed_status_offset =
            coordinate_status_offset
                .checked_add(pixels)
                .ok_or_else(|| {
                    Error::ResourceLimit("geometry detailed-status offset overflows".into())
                })?;
        let bytes = detailed_status_offset
            .checked_add(pixels)
            .ok_or_else(|| Error::ResourceLimit("geometry scratch bytes overflow size_t".into()))?;
        Ok(OrthorectifyHostScratchLayout {
            pixels,
            source_x_offset,
            source_y_offset,
            heights_offset,
            coordinate_status_offset,
            detailed_status_offset,
            bytes,
            alignment: std::mem::align_of::<f64>(),
        })
    }

    /// Execute geometry into aligned caller-owned arrays without allocating
    /// coordinate, height, or status storage inside cugeo-raster.
    ///
    /// The scratch allocation must not overlap the terrain view. The returned
    /// view exclusively retains the complete scratch slice until
    /// it is dropped. Its source coordinates and detailed statuses stay live
    /// for the subsequent sample phase.
    pub fn geometry_host_into<'a>(
        self: &Arc<Self>,
        terrain: TerrainView<'_>,
        tile: OrthorectifyTile,
        scratch: &'a mut [u8],
    ) -> Result<OrthorectifyGeometryView<'a>> {
        self.terrain.validate_view(&terrain)?;
        let layout = self.geometry_host_scratch_layout(tile)?;
        if scratch.len() < layout.bytes {
            return Err(Error::Buffer(format!(
                "host geometry scratch needs {} bytes but extent is {}",
                layout.bytes,
                scratch.len()
            )));
        }
        if (scratch.as_ptr() as usize) % layout.alignment != 0 {
            return Err(Error::Buffer(format!(
                "host geometry scratch must be aligned to {} bytes",
                layout.alignment
            )));
        }

        let receipt = {
            let base = scratch.as_mut_ptr();
            // Initialize the enum region before constructing typed references;
            // zero is the valid OrthorectifyDetailedStatus discriminant.
            unsafe {
                base.add(layout.detailed_status_offset)
                    .write_bytes(OrthorectifyDetailedStatus::Valid as u8, layout.pixels);
            }
            // SAFETY: layout uses checked non-overlapping ranges within the
            // validated extent. The base and all fp64 offsets are 8-aligned.
            let source_x = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(layout.source_x_offset).cast::<f64>(),
                    layout.pixels,
                )
            };
            let source_y = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(layout.source_y_offset).cast::<f64>(),
                    layout.pixels,
                )
            };
            let heights = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(layout.heights_offset).cast::<f64>(),
                    layout.pixels,
                )
            };
            let coordinate_status = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(layout.coordinate_status_offset),
                    layout.pixels,
                )
            };
            let detailed_status = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(layout.detailed_status_offset)
                        .cast::<OrthorectifyDetailedStatus>(),
                    layout.pixels,
                )
            };
            self.geometry_host_core(
                &terrain,
                tile,
                source_x,
                source_y,
                heights,
                coordinate_status,
                detailed_status,
            )?
        };
        Ok(OrthorectifyGeometryView {
            plan: Arc::clone(self),
            tile,
            scratch,
            layout,
            receipt,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn geometry_host_core(
        &self,
        terrain: &TerrainView<'_>,
        tile: OrthorectifyTile,
        source_x: &mut [f64],
        source_y: &mut [f64],
        heights: &mut [f64],
        coordinate_status: &mut [u8],
        detailed_status: &mut [OrthorectifyDetailedStatus],
    ) -> Result<OrthorectifyGeometryReceipt> {
        let count = tile.pixels()?;
        if source_x.len() != count
            || source_y.len() != count
            || heights.len() != count
            || coordinate_status.len() != count
            || detailed_status.len() != count
        {
            return Err(Error::Internal(
                "host geometry work buffers do not match the tile".into(),
            ));
        }
        detailed_status.fill(OrthorectifyDetailedStatus::Valid);
        generate_grid_coordinates(&self.options.destination, tile, source_x, source_y);
        coordinate_status.fill(0);

        if let Some(plan) = &self.destination_to_terrain {
            plan.transform_in_place(source_x, source_y, coordinate_status)?;
        }

        heights.fill(f64::NAN);
        for index in 0..count {
            if coordinate_status[index] != 0 {
                detailed_status[index] = OrthorectifyDetailedStatus::TerrainCoordinateFailure;
                continue;
            }
            match self
                .terrain
                .sample(terrain, source_x[index], source_y[index])
            {
                Ok(height) => heights[index] = height,
                Err(TerrainFailure::Coordinate) => {
                    detailed_status[index] = OrthorectifyDetailedStatus::TerrainCoordinateFailure
                }
                Err(TerrainFailure::OutsideCoverage) => {
                    detailed_status[index] = OrthorectifyDetailedStatus::TerrainOutsideCoverage
                }
                Err(TerrainFailure::Masked) => {
                    detailed_status[index] = OrthorectifyDetailedStatus::TerrainMasked
                }
                Err(TerrainFailure::Nodata) => {
                    detailed_status[index] = OrthorectifyDetailedStatus::TerrainNodata
                }
                Err(TerrainFailure::NonFiniteSample) => {
                    detailed_status[index] = OrthorectifyDetailedStatus::TerrainNonFiniteSample
                }
                Err(TerrainFailure::NonFiniteHeight) => {
                    detailed_status[index] = OrthorectifyDetailedStatus::TerrainNonFiniteHeight
                }
                Err(TerrainFailure::ViewMismatch) => {
                    return Err(Error::Internal(
                        "validated terrain view became incompatible during sampling".into(),
                    ));
                }
            }
        }

        coordinate_status.fill(0);
        if let Some(route) = &self.vertical {
            route.transform_host(source_x, source_y, heights, coordinate_status)?;
        } else {
            generate_grid_coordinates(&self.options.destination, tile, source_x, source_y);

            if let Some(plan) = &self.destination_to_wgs84 {
                plan.transform_in_place(source_x, source_y, coordinate_status)?;
            }
        }

        let footprint = sampling_footprint(self.options.image_sampling());
        let mut reduction = CoordinateWindowAccumulator::new(self.options.source, footprint);
        for index in 0..count {
            if detailed_status[index] != OrthorectifyDetailedStatus::Valid {
                reduction.push(f64::NAN, f64::NAN, detailed_status[index] as u8)?;
                continue;
            }
            if coordinate_status[index] != 0 {
                detailed_status[index] = OrthorectifyDetailedStatus::HorizontalCoordinateFailure;
                reduction.push(f64::NAN, f64::NAN, detailed_status[index] as u8)?;
                continue;
            }
            match self
                .sensor
                .ground_to_pixel(source_x[index], source_y[index], heights[index])
            {
                SensorResult::Pixel { sample, line } => {
                    source_x[index] = sample;
                    source_y[index] = line;
                    if !footprint_fully_inside(sample, line, self.options.source, footprint) {
                        detailed_status[index] = OrthorectifyDetailedStatus::SourceOutsideCoverage;
                    }
                }
                SensorResult::OutsideFootprint => {
                    detailed_status[index] = OrthorectifyDetailedStatus::RpcOutsideFootprint
                }
                SensorResult::NumericalFailure => {
                    detailed_status[index] = OrthorectifyDetailedStatus::RpcNumericalFailure
                }
            }
            reduction.push(
                source_x[index],
                source_y[index],
                detailed_status[index] as u8,
            )?;
        }
        let source_window = reduction.finish().window;
        let mut failures = OrthorectifyFailureCounts::default();
        let mut eligible_pixels = 0u64;
        for status in detailed_status {
            if *status == OrthorectifyDetailedStatus::Valid {
                eligible_pixels += 1;
            } else {
                failures.record(*status);
            }
        }
        Ok(OrthorectifyGeometryReceipt {
            tile,
            source_window,
            eligible_pixels,
            failures,
        })
    }

    /// Sample an exact ROI returned by [`Self::geometry_host`].
    ///
    /// A non-empty source must start at the exact reported ROI origin. Its
    /// positive-stride address range may be larger on the right/bottom, but it
    /// must cover the complete ROI. Source validity is row-major relative to
    /// this view, not the full image.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_host(
        &self,
        geometry: &OrthorectifyGeometry,
        source: Option<Raster<'_>>,
        source_origin: Option<(usize, usize)>,
        destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [OrthorectifyPixelStatus],
    ) -> Result<OrthorectifyReceipt> {
        self.sample_host_with_compute_receipt(
            geometry,
            source,
            source_origin,
            destination,
            source_validity,
            destination_validity,
            status,
        )
        .map(|(receipt, _)| receipt)
    }

    /// Sample an exact host ROI and return both the established
    /// orthorectification result and direct-layout compute accounting.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_host_with_compute_receipt(
        &self,
        geometry: &OrthorectifyGeometry,
        source: Option<Raster<'_>>,
        source_origin: Option<(usize, usize)>,
        destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [OrthorectifyPixelStatus],
    ) -> Result<(OrthorectifyReceipt, ComputeReceipt)> {
        self.validate_exact_source_arguments(
            geometry,
            source.as_ref(),
            source_origin,
            source_validity,
        )?;
        self.sample_host_impl(
            geometry,
            source,
            source_origin,
            destination,
            source_validity,
            destination_validity,
            status,
        )
    }

    /// Sample geometry retained in caller-owned host scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_host_view(
        &self,
        geometry: &OrthorectifyGeometryView<'_>,
        source: Option<Raster<'_>>,
        source_origin: Option<(usize, usize)>,
        destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [OrthorectifyPixelStatus],
    ) -> Result<OrthorectifyReceipt> {
        self.sample_host_view_with_compute_receipt(
            geometry,
            source,
            source_origin,
            destination,
            source_validity,
            destination_validity,
            status,
        )
        .map(|(receipt, _)| receipt)
    }

    /// Caller-scratch counterpart to
    /// [`Self::sample_host_with_compute_receipt`].
    #[allow(clippy::too_many_arguments)]
    pub fn sample_host_view_with_compute_receipt(
        &self,
        geometry: &OrthorectifyGeometryView<'_>,
        source: Option<Raster<'_>>,
        source_origin: Option<(usize, usize)>,
        destination: RasterMut<'_>,
        source_validity: Option<&[u8]>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [OrthorectifyPixelStatus],
    ) -> Result<(OrthorectifyReceipt, ComputeReceipt)> {
        self.validate_exact_source_arguments(
            geometry,
            source.as_ref(),
            source_origin,
            source_validity,
        )?;
        self.sample_host_impl(
            geometry,
            source,
            source_origin,
            destination,
            source_validity,
            destination_validity,
            status,
        )
    }
}
