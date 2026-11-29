// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl OrthorectifyCudaGeometryResult {
    /// Geometry receipt matching the host orthorectification surface.
    pub const fn receipt(&self) -> OrthorectifyGeometryReceipt {
        OrthorectifyGeometryReceipt {
            tile: self.tile,
            source_window: self.source_window,
            eligible_pixels: self.eligible_pixels,
            failures: self.failures,
        }
    }
}

impl OrthorectifyCudaTerrain {
    /// Describe a caller-owned device DEM allocation or bounded DEM ROI.
    ///
    /// # Safety
    /// `data` and optional `validity` must name device allocations in the
    /// prepared CUDA context, remain readable through geometry completion, and
    /// not be mutated concurrently. The byte extents and positive strides must
    /// describe the complete accessible ranges.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw(
        data: *const c_void,
        extent_bytes: usize,
        width: usize,
        height: usize,
        row_stride: usize,
        pixel_stride: usize,
        dtype: TerrainDataType,
        validity: *const u8,
        validity_extent_bytes: usize,
        origin: (usize, usize),
    ) -> Result<Self> {
        let value = Self {
            data,
            extent_bytes,
            width,
            height,
            row_stride,
            pixel_stride,
            dtype,
            validity,
            validity_extent_bytes,
            origin,
        };
        // Plan-specific shape and dtype checks occur at enqueue. Validate the
        // complete raw address range now so constructing a view cannot hide
        // pointer arithmetic overflow.
        let item = dtype.size();
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "CUDA terrain view dimensions must be nonzero".into(),
            ));
        }
        if row_stride < item
            || pixel_stride < item
            || row_stride % item != 0
            || pixel_stride % item != 0
        {
            return Err(Error::Buffer(
                "CUDA terrain strides must be positive and element-aligned".into(),
            ));
        }
        let required = (height - 1)
            .checked_mul(row_stride)
            .and_then(|bytes| bytes.checked_add((width - 1).checked_mul(pixel_stride)?))
            .and_then(|bytes| bytes.checked_add(item))
            .ok_or_else(|| Error::Buffer("CUDA terrain byte range overflows size_t".into()))?;
        validate_required_span(
            data.cast_mut(),
            extent_bytes,
            required,
            item,
            "CUDA terrain raster",
        )?;
        let validity_bytes = width
            .checked_mul(height)
            .ok_or_else(|| Error::Buffer("CUDA terrain validity size overflows size_t".into()))?
            .div_ceil(8);
        validate_optional_span(
            validity.cast_mut().cast(),
            validity_extent_bytes,
            validity_bytes,
            "CUDA terrain validity",
        )?;
        Ok(value)
    }

    pub const fn shape(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub const fn origin(&self) -> (usize, usize) {
        self.origin
    }
}

impl OrthorectifyCudaSampleIo {
    /// Describe caller-owned device raster, validity, and status allocations.
    ///
    /// A geometry result with no source window requires every source field to
    /// be null/zero. Otherwise the source is a positive-stride view rooted at
    /// the exact `source_origin` later passed to [`OrthorectifyCudaGeometry::sample`].
    ///
    /// # Safety
    /// Every non-null pointer must refer to a device allocation in the prepared
    /// CUDA context with the declared accessible extent. Inputs must remain
    /// readable and outputs writable until execution completion, with no
    /// concurrent access that violates CUDA stream ordering.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw(
        source: *const c_void,
        source_extent_bytes: usize,
        source_width: usize,
        source_height: usize,
        source_row_stride: usize,
        source_pixel_stride: usize,
        source_band_stride: usize,
        source_validity: *const u8,
        source_validity_extent_bytes: usize,
        destination: *mut c_void,
        destination_extent_bytes: usize,
        destination_width: usize,
        destination_height: usize,
        destination_row_stride: usize,
        destination_pixel_stride: usize,
        destination_band_stride: usize,
        destination_validity: *mut u8,
        destination_validity_extent_bytes: usize,
        status: *mut u8,
        status_extent_bytes: usize,
    ) -> Self {
        Self {
            source,
            source_extent_bytes,
            source_width,
            source_height,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            source_validity,
            source_validity_extent_bytes,
            destination,
            destination_extent_bytes,
            destination_width,
            destination_height,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            destination_validity,
            destination_validity_extent_bytes,
            status,
            status_extent_bytes,
        }
    }
}

impl OrthorectifyPlan {
    /// Prepare the CUDA pipeline with an explicit maximum active tile size.
    pub fn prepare_cuda(
        self: &Arc<Self>,
        context: usize,
        maximum_pixels: usize,
    ) -> Result<Rc<OrthorectifyPrepared>> {
        OrthorectifyPrepared::new(Arc::clone(self), context, maximum_pixels)
    }

    /// Explicitly opt into workspaces large enough for the complete destination.
    pub fn prepare_cuda_full_grid(
        self: &Arc<Self>,
        context: usize,
    ) -> Result<Rc<OrthorectifyPrepared>> {
        let options = self.options();
        let pixels = options
            .destination()
            .width()
            .checked_mul(options.destination().height())
            .ok_or_else(|| {
                Error::ResourceLimit("CUDA full-grid capacity overflows size_t".into())
            })?;
        self.prepare_cuda(context, pixels)
    }
}

struct Event {
    inner: cuda::CudaEvent,
    complete: bool,
}

/// CUDA objects bound to one explicit context and one active sequence.
///
/// This object is deliberately neither `Send` nor `Sync`; construction,
/// enqueue, and final release must occur with `context()` current.
pub struct OrthorectifyPrepared {
    plan: Arc<OrthorectifyPlan>,
    sampler: cuda::Prepared,
    destination_to_terrain: Option<CoordinateStage>,
    destination_to_wgs84: Option<CoordinateStage>,
    vertical: Option<VerticalStage>,
    context: usize,
    terrain_inverse: [f64; 6],
    rpc: [f64; ORTHO_RPC_VALUE_COUNT],
    correction: [f64; 6],
    footprint: Option<[f64; 4]>,
    maximum_pixels: usize,
    busy: Cell<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GeometryState {
    Pending,
    Ready,
    Sampling,
    Complete,
    Failed,
}

/// One asynchronous geometry phase retaining its prepared state and scratch.
struct GeometryInner {
    prepared: Rc<OrthorectifyPrepared>,
    stream_binding: Rc<cuda::StreamBinding>,
    tile: OrthorectifyTile,
    layout: OrthorectifyCudaScratchLayout,
    scratch: *mut c_void,
    public_status: *mut u8,
    public_status_extent_bytes: usize,
    stream: usize,
    event: Option<Event>,
    coordinate_executions: [Option<CoordinateExecution>; 2],
    result: Option<OrthorectifyCudaGeometryResult>,
    state: GeometryState,
}

/// Queryable asynchronous geometry handle.
///
/// This handle is deliberately neither `Send` nor `Sync`: query, wait, sample,
/// and release must run with its prepared CUDA context current.
pub struct OrthorectifyCudaGeometry {
    inner: Rc<std::cell::RefCell<GeometryInner>>,
}

/// Final sample execution. The geometry retains every device pointer until the
/// sampler event completes, and the prepared gate opens only at that point.
/// This handle is neither `Send` nor `Sync`; query, wait, and release require
/// the prepared CUDA context to be current.
pub struct OrthorectifyCudaExecution {
    sampler: Option<cuda::Execution>,
    result_event: Option<Event>,
    sample_result: Option<SampleStatusResult>,
    geometry: Option<Rc<std::cell::RefCell<GeometryInner>>>,
    result: Option<OrthorectifyReceipt>,
    compute_receipt: ComputeReceipt,
    complete: bool,
}

impl OrthorectifyPrepared {
    /// Prepare CUDA state for tiles containing at most `maximum_pixels` pixels.
    ///
    /// cugeo-proj device workspaces are allocated during this call for that
    /// explicit capacity. Enqueue allocates only bounded host handle state and
    /// CUDA completion events; it allocates no implicit device scratch.
    pub fn new(
        plan: Arc<OrthorectifyPlan>,
        context: usize,
        maximum_pixels: usize,
    ) -> Result<Rc<Self>> {
        if context == 0 {
            return Err(Error::InvalidArgument("CUDA context is null".into()));
        }
        if maximum_pixels == 0 {
            return Err(Error::InvalidArgument(
                "CUDA orthorectification capacity must be nonzero".into(),
            ));
        }
        cuda::require_context(context)?;
        let ortho_abi = unsafe { cugeo_raster_ortho_cuda_abi_version() };
        if ortho_abi != ORTHO_CUDA_ABI_VERSION {
            return Err(Error::Unsupported(format!(
                "orthorectification CUDA adapter ABI {ortho_abi} is incompatible with ABI {ORTHO_CUDA_ABI_VERSION}"
            )));
        }
        let coordinate_abi = unsafe { cugeo_proj_abi_version() };
        if coordinate_abi != CUGEO_PROJ_ABI_VERSION {
            return Err(Error::Unsupported(format!(
                "cugeo-proj ABI {coordinate_abi} is incompatible with ABI {CUGEO_PROJ_ABI_VERSION}"
            )));
        }

        let options = plan.options();
        let destination = options.destination();
        let destination_pixels = destination
            .width()
            .checked_mul(destination.height())
            .ok_or_else(|| {
                Error::ResourceLimit("CUDA geometry capacity overflows size_t".into())
            })?;
        if maximum_pixels > destination_pixels {
            return Err(Error::InvalidArgument(format!(
                "CUDA orthorectification capacity {maximum_pixels} exceeds the {destination_pixels}-pixel destination grid"
            )));
        }
        let destination_to_terrain = CoordinateStage::between(
            destination.crs(),
            plan.terrain_horizontal_crs(),
            context,
            maximum_pixels,
        )?;
        let vertical = plan
            .vertical_route()
            .map(|route| route.prepare_cuda(context, maximum_pixels))
            .transpose()?;
        let destination_to_wgs84 = if vertical.is_some() {
            None
        } else {
            CoordinateStage::between(destination.crs(), "EPSG:4326", context, maximum_pixels)?
        };

        let affine = AffinePlan::new(
            options.source_width(),
            options.source_height(),
            destination.width(),
            destination.height(),
            options.bands(),
            options.dtype(),
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            *options.image_options(),
        )?;
        let sampler = cuda::Prepared::new(Arc::new(affine), context)?;
        let terrain_inverse = inverse_transform(plan.terrain().grid().transform)?;
        let rpc_model = plan.sensor().rpc_model().ok_or_else(|| {
            Error::Unsupported(
                "CUDA orthorectification currently supports only owned RPC00B sensors".into(),
            )
        })?;
        let rpc = *rpc_model.geotiff_tag();
        let correction = *plan.sensor().rpc_correction().parameters();
        let footprint = rpc_model
            .explicit_footprint()
            .map(|bounds| [bounds.west(), bounds.south(), bounds.east(), bounds.north()]);
        Ok(Rc::new(Self {
            plan,
            sampler,
            destination_to_terrain,
            destination_to_wgs84,
            vertical,
            context,
            terrain_inverse,
            rpc,
            correction,
            footprint,
            maximum_pixels,
            busy: Cell::new(false),
        }))
    }

    pub const fn maximum_pixels(&self) -> usize {
        self.maximum_pixels
    }

    /// CUDA driver context that must be current for every operation and drop.
    pub const fn context(&self) -> usize {
        self.context
    }

    /// Conservative device-byte ceiling for owned cugeo-proj state.
    ///
    /// cugeo-proj ABI v1 does not expose its exact 2D allocation. This upper bound
    /// charges every non-identity 2D coordinate plan as though it used the
    /// largest composed-plan scratch: two fp64 arrays, one status byte, and one
    /// validity bit per prepared-capacity row. A vertical datum route adds its
    /// reported model grids, step tables, and workspace.
    pub fn coordinate_workspace_bytes_upper_bound(&self) -> Result<usize> {
        let stages = usize::from(self.destination_to_terrain.is_some())
            + usize::from(self.destination_to_wgs84.is_some());
        coordinate_workspace_bytes_upper_bound(self.maximum_pixels, stages)?
            .checked_add(
                self.vertical
                    .as_ref()
                    .map_or(0, VerticalStage::device_bytes),
            )
            .ok_or_else(|| {
                Error::ResourceLimit("cugeo-proj workspace byte bound overflows size_t".into())
            })
    }

    pub fn plan(&self) -> &Arc<OrthorectifyPlan> {
        &self.plan
    }

    pub fn scratch_layout(&self, tile: OrthorectifyTile) -> Result<OrthorectifyCudaScratchLayout> {
        validate_tile(self.plan.options(), tile)?;
        let pixels = tile_pixels(tile)?;
        validate_capacity(pixels, self.maximum_pixels)?;
        let mut reduction_bytes = 0;
        cuda::check(
            unsafe { cugeo_raster_ortho_cuda_bounds_scratch_bytes(pixels, &mut reduction_bytes) },
            "query orthorectification bounds scratch",
        )?;
        scratch_layout_from_parts(pixels, reduction_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    /// Enqueue the complete geometry sequence on the selected stream, including defaults.
    ///
    /// # Safety
    /// The terrain, scratch, and public-status device allocations must belong
    /// to `self`'s current CUDA context and remain accessible until the returned
    /// geometry is sampled to completion or released. `scratch` and
    /// `public_status` must be exclusively writable for that duration.
    pub unsafe fn enqueue_geometry(
        self: &Rc<Self>,
        terrain: OrthorectifyCudaTerrain,
        tile: OrthorectifyTile,
        scratch: *mut c_void,
        scratch_extent_bytes: usize,
        public_status: *mut u8,
        public_status_extent_bytes: usize,
        stream: usize,
    ) -> Result<OrthorectifyCudaGeometry> {
        validate_enqueue_gate(self.context, stream, &self.busy)?;
        cuda::require_context(self.context)?;
        let layout = self.scratch_layout(tile)?;
        validate_terrain(self.plan.terrain(), terrain)?;
        validate_required_span(
            scratch,
            scratch_extent_bytes,
            layout.bytes,
            layout.alignment,
            "CUDA orthorectification scratch",
        )?;
        validate_required_span(
            public_status.cast(),
            public_status_extent_bytes,
            layout.pixels,
            align_of::<u8>(),
            "CUDA orthorectification public status",
        )?;
        let x = offset_pointer::<f64>(scratch, layout.x_offset)?;
        let y = offset_pointer::<f64>(scratch, layout.y_offset)?;
        let heights = offset_pointer::<f64>(scratch, layout.heights_offset)?;
        let detailed_status = offset_pointer::<u8>(scratch, layout.detailed_status_offset)?;
        let reduction = offset_pointer::<c_void>(scratch, layout.reduction_offset)?;
        let device_result = offset_pointer::<BoundsResult>(scratch, layout.result_offset)?;
        let ordinate_bytes = layout
            .pixels
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| Error::ResourceLimit("CUDA ordinate bytes overflow size_t".into()))?;

        let binding = Rc::new(cuda::StreamBinding::new(self.context, stream)?);
        let submission = binding.submission()?;
        let stream = binding.raw();
        let mut event = Event::new(self.context)?;
        self.busy.set(true);
        let mut coordinate_executions = [None, None];
        let submitted = (|| {
            self.generate_grid(x, y, ordinate_bytes, tile, stream)?;
            if let Some(stage) = &self.destination_to_terrain {
                coordinate_executions[0] = Some(stage.enqueue(
                    x,
                    y,
                    ordinate_bytes,
                    detailed_status,
                    layout.pixels,
                    stream,
                    "destination-to-terrain",
                )?);
            } else {
                cuda::memset_async(
                    detailed_status.cast(),
                    0,
                    layout.pixels,
                    stream,
                    "initialize orthorectification coordinate status",
                )?;
            }
            self.sample_terrain(
                terrain,
                x,
                y,
                heights,
                detailed_status,
                ordinate_bytes,
                layout.pixels,
                stream,
            )?;

            if let Some(stage) = &self.vertical {
                let (handle, enqueued) =
                    stage.enqueue(x, y, heights, public_status, layout.pixels, stream);
                if !handle.is_null() {
                    coordinate_executions[1] =
                        Some(unsafe { CoordinateExecution::adopt_route(handle, self.context) });
                }
                enqueued?;
                if handle.is_null() {
                    return Err(Error::Internal(
                        "cugeo-proj returned a null vertical datum execution".into(),
                    ));
                }
            } else {
                self.generate_grid(x, y, ordinate_bytes, tile, stream)?;
                if let Some(stage) = &self.destination_to_wgs84 {
                    coordinate_executions[1] = Some(stage.enqueue(
                        x,
                        y,
                        ordinate_bytes,
                        public_status,
                        layout.pixels,
                        stream,
                        "destination-to-WGS84",
                    )?);
                } else {
                    cuda::memset_async(
                        public_status.cast(),
                        0,
                        layout.pixels,
                        stream,
                        "initialize orthorectification coordinate status",
                    )?;
                }
            }
            self.evaluate_rpc(
                x,
                y,
                heights,
                detailed_status,
                public_status,
                ordinate_bytes,
                layout.pixels,
                stream,
            )?;
            self.reduce_bounds(
                x,
                y,
                detailed_status,
                public_status,
                reduction,
                device_result,
                ordinate_bytes,
                layout,
                stream,
            )?;
            event.record(stream)
        })();
        if let Err(error) = submitted {
            if drain_failed_submission(&mut event, &mut coordinate_executions, stream).is_err() {
                std::process::abort();
            }
            self.busy.set(false);
            return Err(error);
        }

        let geometry = OrthorectifyCudaGeometry {
            inner: Rc::new(std::cell::RefCell::new(GeometryInner {
                prepared: Rc::clone(self),
                stream_binding: Rc::clone(&binding),
                tile,
                layout,
                scratch,
                public_status,
                public_status_extent_bytes,
                stream,
                event: Some(event),
                coordinate_executions,
                result: None,
                state: GeometryState::Pending,
            })),
        };
        submission.finish()?;
        Ok(geometry)
    }

    fn generate_grid(
        &self,
        x: *mut f64,
        y: *mut f64,
        ordinate_bytes: usize,
        tile: OrthorectifyTile,
        stream: usize,
    ) -> Result<()> {
        let params = GridParams {
            abi_size: size_of::<GridParams>() as u32,
            flags: 0,
            x,
            x_extent_bytes: ordinate_bytes,
            y,
            y_extent_bytes: ordinate_bytes,
            width: tile.width,
            height: tile.height,
            destination_x: tile.x,
            destination_y: tile.y,
            transform: *self.plan.options().destination().transform(),
        };
        cuda::check(
            unsafe { cugeo_raster_ortho_cuda_generate_grid(&params, stream) },
            "enqueue orthorectification destination grid",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_terrain(
        &self,
        terrain: OrthorectifyCudaTerrain,
        x: *mut f64,
        y: *mut f64,
        heights: *mut f64,
        detailed_status: *mut u8,
        ordinate_bytes: usize,
        count: usize,
        stream: usize,
    ) -> Result<()> {
        let options = self.plan.terrain().options();
        let params = DemParams {
            abi_size: size_of::<DemParams>() as u32,
            flags: 0,
            dem: terrain.data,
            dem_extent_bytes: terrain.extent_bytes,
            dem_width: terrain.width,
            dem_height: terrain.height,
            dem_row_stride: terrain.row_stride,
            dem_pixel_stride: terrain.pixel_stride,
            validity: terrain.validity,
            validity_extent_bytes: terrain.validity_extent_bytes,
            coordinate_x: x,
            coordinate_x_extent_bytes: ordinate_bytes,
            coordinate_y: y,
            coordinate_y_extent_bytes: ordinate_bytes,
            coordinate_status: detailed_status,
            coordinate_status_extent_bytes: count,
            height_out: heights,
            height_out_extent_bytes: ordinate_bytes,
            detail_status: detailed_status,
            detail_status_extent_bytes: count,
            count,
            dem_origin_x: terrain.origin.0,
            dem_origin_y: terrain.origin.1,
            coordinate_to_dem_pixel: self.terrain_inverse,
            has_nodata: u32::from(options.nodata.is_some()),
            reserved: 0,
            nodata: options.nodata.unwrap_or_default(),
            scale: options.scale,
            offset: options.offset,
        };
        let launch = match terrain.dtype {
            TerrainDataType::I16 => cugeo_raster_ortho_cuda_sample_dem_i16,
            TerrainDataType::I32 => cugeo_raster_ortho_cuda_sample_dem_i32,
            TerrainDataType::F32 => cugeo_raster_ortho_cuda_sample_dem_f32,
            TerrainDataType::F64 => cugeo_raster_ortho_cuda_sample_dem_f64,
        };
        cuda::check(
            unsafe { launch(&params, options.interpolation as u32, stream) },
            "enqueue orthorectification terrain sampling",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_rpc(
        &self,
        x: *mut f64,
        y: *mut f64,
        heights: *mut f64,
        detailed_status: *mut u8,
        public_status: *mut u8,
        ordinate_bytes: usize,
        count: usize,
        stream: usize,
    ) -> Result<()> {
        let footprint = self.footprint.unwrap_or([0.0; 4]);
        let params = RpcParams {
            abi_size: size_of::<RpcParams>() as u32,
            flags: u32::from(self.footprint.is_some()) * ORTHO_RPC_HAS_FOOTPRINT,
            longitude_sample: x,
            longitude_sample_extent_bytes: ordinate_bytes,
            latitude_line: y,
            latitude_line_extent_bytes: ordinate_bytes,
            height: heights,
            height_extent_bytes: ordinate_bytes,
            terrain_status: detailed_status,
            terrain_status_extent_bytes: count,
            horizontal_status: public_status,
            horizontal_status_extent_bytes: count,
            detail_status: detailed_status,
            detail_status_extent_bytes: count,
            public_status,
            public_status_extent_bytes: count,
            count,
            rpc: self.rpc,
            correction: self.correction,
            footprint_min_longitude: footprint[0],
            footprint_min_latitude: footprint[1],
            footprint_max_longitude: footprint[2],
            footprint_max_latitude: footprint[3],
        };
        cuda::check(
            unsafe { cugeo_raster_ortho_cuda_evaluate_rpc00b(&params, stream) },
            "enqueue orthorectification RPC00B evaluation",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn reduce_bounds(
        &self,
        x: *mut f64,
        y: *mut f64,
        detailed_status: *mut u8,
        public_status: *mut u8,
        reduction: *mut c_void,
        result: *mut BoundsResult,
        ordinate_bytes: usize,
        layout: OrthorectifyCudaScratchLayout,
        stream: usize,
    ) -> Result<()> {
        let options = self.plan.options();
        let params = BoundsParams {
            abi_size: size_of::<BoundsParams>() as u32,
            flags: 0,
            x,
            x_extent_bytes: ordinate_bytes,
            y,
            y_extent_bytes: ordinate_bytes,
            detail_status: detailed_status,
            detail_status_extent_bytes: layout.pixels,
            public_status,
            public_status_extent_bytes: layout.pixels,
            source_width: options.source_width(),
            source_height: options.source_height(),
            interpolation: options.image_sampling() as u32,
            reserved: 0,
            count: layout.pixels,
            scratch: reduction,
            scratch_bytes: layout.reduction_bytes,
            result,
            result_extent_bytes: layout.result_bytes,
        };
        cuda::check(
            unsafe { cugeo_raster_ortho_cuda_reduce_bounds(&params, stream) },
            "enqueue orthorectification source-bounds reduction",
        )
    }
}
