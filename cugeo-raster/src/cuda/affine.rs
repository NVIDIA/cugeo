// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[cfg(test)]
#[path = "source_pixel_map_tests.rs"]
mod source_pixel_map_tests;

#[repr(C)]
pub(crate) struct Params {
    source: *const c_void,
    destination: *mut c_void,
    source_validity: *const u8,
    destination_validity: *mut u8,
    status: *mut u8,
    source_width: usize,
    source_height: usize,
    destination_width: usize,
    destination_height: usize,
    bands: usize,
    source_row_stride: usize,
    source_pixel_stride: usize,
    source_band_stride: usize,
    destination_row_stride: usize,
    destination_pixel_stride: usize,
    destination_band_stride: usize,
    destination_x: usize,
    destination_y: usize,
    dtype: u32,
    interpolation: u32,
    has_source_nodata: u32,
    coordinate_status_mode: u32,
    source_compute_route: u32,
    source_nodata: f64,
    output_fill: f64,
    nodata_policy: u32,
    invalid_output_policy: u32,
    destination_to_source: [f64; 6],
    coordinate_x: *const f64,
    coordinate_y: *const f64,
    coordinate_status: *const u8,
    coordinate_to_source_pixel: [f64; 6],
    source_origin: [f64; 2],
    source_bounds: [f64; 4],
    source_region: u32,
}

pub(crate) struct CoordinateMap {
    pub(crate) x: *const f64,
    pub(crate) y: *const f64,
    pub(crate) status: *const u8,
    pub(crate) coordinate_to_source_pixel: [f64; 6],
}

/// A tightly materialized full-source pixel-corner coordinate map.
/// Unlike `CoordinateMap`, its status values are already public
/// pixel statuses and must survive sampling unchanged when nonzero.
/// X/Y each cover exactly the destination tile's fp64 byte extent;
/// status covers at least one byte per destination pixel.
#[cfg_attr(not(feature = "orthorect"), allow(dead_code))]
pub(crate) struct SourcePixelMap {
    /// Optional caller-retained completion event; zero requests an owned event.
    pub(crate) completion_event: usize,
    pub(crate) x: *const f64,
    pub(crate) x_extent: usize,
    pub(crate) y: *const f64,
    pub(crate) y_extent: usize,
    pub(crate) status: *const u8,
    pub(crate) status_extent: usize,
}

pub(super) const COORDINATE_STATUS_AS_FAILURE: u32 = 0;
pub(super) const COORDINATE_STATUS_PRESERVE: u32 = 1;
pub(crate) const MAXIMUM_EXACT_HALF_INTEGER: usize = 1usize << 52;

extern "C" {
    fn cugeo_raster_cuda_prepare_source_pixel_map(
        dtype: u32,
        interpolation: u32,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_cuda_enqueue_with_event(
        params: *const Params,
        stream: usize,
        event: *mut c_void,
        backend: *mut u32,
    ) -> c_int;
    pub(super) fn cugeo_raster_cuda_enqueue(
        params: *const Params,
        stream: usize,
        event: *mut *mut c_void,
        backend: *mut u32,
    ) -> c_int;
}

pub(crate) struct Prepared {
    pub(crate) plan: Arc<AffinePlan>,
    context: usize,
    region: Option<SourceRegion>,
}

/// Decoded storage and physical coverage in the full selected-image frame.
/// Bounds are half-open and may end inside the final reduced-grid pixel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceRegion {
    pub(crate) window: Option<crate::SourceWindow>,
    pub(crate) bounds: [f64; 4],
}

pub(crate) struct Execution {
    event: CudaEvent,
    _plan: Arc<AffinePlan>,
    receipt: ComputeReceipt,
}

impl Prepared {
    pub(crate) fn preload_source_pixel_map(&self, stream: usize) -> Result<()> {
        require_context(self.context)?;
        super::require_stream(self.context, stream)?;
        super::check_raw(
            unsafe {
                cugeo_raster_cuda_prepare_source_pixel_map(
                    self.plan.dtype as u32,
                    self.plan.sampling() as u32,
                    stream,
                )
            },
            "prepare shared source-pixel-map sampler kernels",
        )
    }

    fn needs_source_region(&self) -> bool {
        self.region.is_some_and(|region| {
            region.window.is_none_or(|window| {
                window.x != 0
                    || window.y != 0
                    || region.bounds != [0.0, 0.0, window.width as f64, window.height as f64]
            })
        })
    }
    pub(crate) fn new(plan: Arc<AffinePlan>, context: usize) -> Result<Self> {
        if context == 0 {
            return Err(Error::InvalidArgument("CUDA context is null".into()));
        }
        require_context(context)?;
        Ok(Self {
            plan,
            context,
            region: None,
        })
    }

    pub(crate) fn with_source_region(
        plan: Arc<AffinePlan>,
        context: usize,
        region: SourceRegion,
    ) -> Result<Self> {
        let mut prepared = Self::new(plan, context)?;
        let [left, top, right, bottom] = region.bounds;
        if region.bounds.iter().any(|value| !value.is_finite()) || left >= right || top >= bottom {
            return Err(Error::InvalidArgument(
                "invalid physical source coverage bounds".into(),
            ));
        }
        if let Some(window) = region.window {
            validate_source_roi(
                prepared.plan.source_width,
                prepared.plan.source_height,
                (window.x, window.y),
                window.width,
                window.height,
            )?;
        }
        prepared.region = Some(region);
        Ok(prepared)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue(
        &self,
        source_data: *const c_void,
        source_extent: usize,
        source_row_stride: usize,
        source_pixel_stride: usize,
        source_band_stride: usize,
        destination_data: *mut c_void,
        destination_extent: usize,
        destination_width: usize,
        destination_height: usize,
        destination_row_stride: usize,
        destination_pixel_stride: usize,
        destination_band_stride: usize,
        source_validity: *const u8,
        destination_validity: *mut u8,
        status: *mut u8,
        destination_origin: (usize, usize),
        stream: usize,
        coordinate_map: Option<CoordinateMap>,
    ) -> Result<Execution> {
        let total_started = Instant::now();

        require_context(self.context)?;
        let source_width = self
            .region
            .and_then(|region| region.window)
            .map_or(self.plan.source_width, |window| window.width);
        let source_height = self
            .region
            .and_then(|region| region.window)
            .map_or(self.plan.source_height, |window| window.height);
        if self.region.is_some_and(|region| region.window.is_none()) {
            return Err(Error::InvalidArgument(
                "empty source region requires all-outside enqueue".into(),
            ));
        }
        validate_layout(
            source_data as usize,
            source_extent,
            source_width,
            source_height,
            self.plan.bands,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            self.plan.dtype,
        )?;
        validate_mut_layout(
            destination_data as usize,
            destination_extent,
            destination_width,
            destination_height,
            self.plan.bands,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            self.plan.dtype,
        )?;
        let source_layout = Layout::classify(
            source_width,
            source_height,
            self.plan.bands,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            self.plan.dtype,
        )?;
        let destination_layout = Layout::classify(
            destination_width,
            destination_height,
            self.plan.bands,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            self.plan.dtype,
        )?;
        let route = cuda_source_route(source_layout);
        let logical_bytes = checked_logical_bytes(
            source_width,
            source_height,
            self.plan.bands,
            self.plan.dtype,
        )?;
        let output_bytes = checked_logical_bytes(
            destination_width,
            destination_height,
            self.plan.bands,
            self.plan.dtype,
        )?;
        if destination_origin
            .0
            .checked_add(destination_width)
            .is_none()
            || destination_origin
                .1
                .checked_add(destination_height)
                .is_none()
            || destination_origin.0 + destination_width > self.plan.destination_width
            || destination_origin.1 + destination_height > self.plan.destination_height
        {
            return Err(Error::InvalidArgument(
                "destination tile is outside the planned grid".into(),
            ));
        }
        if status.is_null() {
            return Err(Error::Buffer("CUDA status pointer is null".into()));
        }
        super::require_stream(self.context, stream)?;
        super::require_device_buffer(self.context, source_data as usize, source_extent)?;
        super::require_device_buffer(self.context, destination_data as usize, destination_extent)?;
        super::require_device_buffer(
            self.context,
            status as usize,
            destination_width * destination_height,
        )?;
        if !source_validity.is_null() {
            super::require_device_buffer(
                self.context,
                source_validity as usize,
                (self.plan.source_width * self.plan.source_height).div_ceil(8),
            )?;
        }
        if !destination_validity.is_null() {
            super::require_device_buffer(
                self.context,
                destination_validity as usize,
                (destination_width * destination_height).div_ceil(8),
            )?;
        }
        let (coordinate_x, coordinate_y, coordinate_status, coordinate_to_source_pixel) =
            coordinate_map.map_or((ptr::null(), ptr::null(), ptr::null(), [0.0; 6]), |map| {
                (map.x, map.y, map.status, map.coordinate_to_source_pixel)
            });
        let params = Params {
            source: source_data,
            destination: destination_data,
            source_validity,
            destination_validity,
            status,
            source_width,
            source_height,
            destination_width,
            destination_height,
            bands: self.plan.bands,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            destination_x: destination_origin.0,
            destination_y: destination_origin.1,
            dtype: self.plan.dtype as u32,
            interpolation: self.plan.sampling() as u32,
            has_source_nodata: u32::from(self.plan.options.source_nodata.is_some()),
            coordinate_status_mode: COORDINATE_STATUS_AS_FAILURE,
            source_compute_route: route as u32,
            source_nodata: self.plan.options.source_nodata.unwrap_or_default(),
            output_fill: self.plan.options.output_fill,
            nodata_policy: self.plan.options.nodata_policy as u32,
            invalid_output_policy: self.plan.options.invalid_output_policy as u32,
            destination_to_source: self.plan.destination_to_source,
            coordinate_x,
            coordinate_y,
            coordinate_status,
            coordinate_to_source_pixel,
            source_origin: self
                .region
                .and_then(|region| region.window)
                .map_or([0.0; 2], |window| [window.x as f64, window.y as f64]),
            source_bounds: self.region.map_or([0.0; 4], |region| region.bounds),
            source_region: u32::from(self.needs_source_region()),
        };
        let preparation_time_ns = elapsed_ns(total_started);
        let submission_started = Instant::now();
        let mut event = ptr::null_mut();
        let mut actual_backend = 0;
        check(
            unsafe { cugeo_raster_cuda_enqueue(&params, stream, &mut event, &mut actual_backend) },
            "enqueue affine warp",
        )?;
        let event = CudaEvent::new(event, self.context);
        let submission_time_ns = elapsed_ns(submission_started);
        let backend = match cuda_backend(actual_backend) {
            Ok(value) => value,
            Err(error) => {
                return Err(error);
            }
        };
        let actual_route = match actual_cuda_route(backend, route) {
            Ok(value) => value,
            Err(error) => {
                return Err(error);
            }
        };
        let copy_bytes = if actual_route == ComputeRoute::IdentityCopy {
            output_bytes
        } else {
            0
        };
        let mut receipt = compute_receipt(
            Some(source_layout),
            destination_layout,
            actual_route,
            backend,
            logical_bytes,
            output_bytes,
            copy_bytes,
            0,
            0,
            preparation_time_ns,
            Some(submission_time_ns),
            None,
            elapsed_ns(total_started),
        );
        receipt.device_to_device_transfer_bytes = copy_bytes;
        Ok(Execution {
            event,
            _plan: Arc::clone(&self.plan),
            receipt,
        })
    }

    /// Enqueue the ordinary affine sampler for a destination known to have no
    /// source footprint. The existing kernel writes fill/status/validity and
    /// never dereferences the null source because every mapped coordinate is
    /// outside the declared zero-sized source.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn enqueue_all_outside(
        &self,
        destination_data: *mut c_void,
        destination_extent: usize,
        destination_width: usize,
        destination_height: usize,
        destination_row_stride: usize,
        destination_pixel_stride: usize,
        destination_band_stride: usize,
        destination_validity: *mut u8,
        destination_validity_extent: usize,
        status: *mut u8,
        status_extent: usize,
        stream: usize,
    ) -> Result<Execution> {
        let total_started = Instant::now();
        require_stream(self.context, stream)?;
        if match self.region {
            Some(region) => region.window.is_some(),
            None => self
                .plan
                .source_window((0, 0), (destination_width, destination_height))?
                .is_some(),
        } {
            return Err(Error::InvalidArgument(
                "all-outside affine enqueue has a nonempty source footprint".into(),
            ));
        }
        validate_mut_layout(
            destination_data as usize,
            destination_extent,
            destination_width,
            destination_height,
            self.plan.bands,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            self.plan.dtype,
        )?;
        let count = destination_width
            .checked_mul(destination_height)
            .ok_or_else(|| {
                Error::ResourceLimit("destination pixel count overflows size_t".into())
            })?;
        validate_required_buffer(
            status.cast_const(),
            status_extent,
            count,
            std::mem::align_of::<u8>(),
            "CUDA output status",
        )?;
        validate_optional_buffer(
            destination_validity.cast_const(),
            destination_validity_extent,
            count.div_ceil(8),
            "CUDA destination validity",
        )?;

        let destination_layout = Layout::classify(
            destination_width,
            destination_height,
            self.plan.bands,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            self.plan.dtype,
        )?;
        let params = Params {
            source: ptr::null(),
            destination: destination_data,
            source_validity: ptr::null(),
            destination_validity,
            status,
            source_width: 0,
            source_height: 0,
            destination_width,
            destination_height,
            bands: self.plan.bands,
            source_row_stride: 0,
            source_pixel_stride: 0,
            source_band_stride: 0,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            destination_x: 0,
            destination_y: 0,
            dtype: self.plan.dtype as u32,
            interpolation: self.plan.sampling() as u32,
            has_source_nodata: u32::from(self.plan.options.source_nodata.is_some()),
            coordinate_status_mode: COORDINATE_STATUS_AS_FAILURE,
            source_compute_route: ComputeRoute::Generic as u32,
            source_nodata: self.plan.options.source_nodata.unwrap_or_default(),
            output_fill: self.plan.options.output_fill,
            nodata_policy: self.plan.options.nodata_policy as u32,
            invalid_output_policy: self.plan.options.invalid_output_policy as u32,
            destination_to_source: self.plan.destination_to_source,
            coordinate_x: ptr::null(),
            coordinate_y: ptr::null(),
            coordinate_status: ptr::null(),
            coordinate_to_source_pixel: [0.0; 6],
            source_origin: [0.0; 2],
            source_bounds: self.region.map_or([0.0; 4], |region| region.bounds),
            source_region: u32::from(self.region.is_some()),
        };
        let preparation_time_ns = elapsed_ns(total_started);
        let submission_started = Instant::now();
        let mut event = ptr::null_mut();
        let mut actual_backend = 0;
        check(
            cugeo_raster_cuda_enqueue(&params, stream, &mut event, &mut actual_backend),
            "enqueue affine all-outside fill",
        )?;
        require_submission_postcondition_or_abort(!event.is_null());
        let event = CudaEvent::new(event, self.context);
        let submission_time_ns = elapsed_ns(submission_started);
        let backend = cuda_backend(actual_backend)?;
        let route = actual_cuda_route(backend, ComputeRoute::Generic)?;
        let output_bytes = checked_logical_bytes(
            destination_width,
            destination_height,
            self.plan.bands,
            self.plan.dtype,
        )?;
        Ok(Execution {
            event,
            _plan: Arc::clone(&self.plan),
            receipt: compute_receipt(
                None,
                destination_layout,
                route,
                backend,
                0,
                output_bytes,
                0,
                0,
                0,
                preparation_time_ns,
                Some(submission_time_ns),
                None,
                elapsed_ns(total_started),
            ),
        })
    }

    /// Enqueue sampling from a bounded source ROI using full-source
    /// pixel-corner coordinates.
    ///
    /// A nonzero coordinate-map status bypasses the source and is copied to
    /// the output status. `source_origin` is subtracted in binary64 before the
    /// existing nearest/bilinear sampler is applied. `None` is accepted only
    /// for an empty source view; this is the geometry result for a tile with no
    /// status-zero coordinates.
    ///
    /// # Safety
    /// Every device allocation described here must remain accessible in the
    /// prepared CUDA context until the returned execution completes. The
    /// caller must retain the geometry/map owner, any provided completion event, and every raster owner for
    /// that duration. For an empty source view it must additionally guarantee
    /// that geometry established there are no status-zero map entries.
    /// A nonempty ROI must contain the complete physical-source sampling
    /// footprint, including the interpolation halo, for every status-zero
    /// coordinate inside the full source.
    /// Writable destination, validity and status samples are mutually disjoint
    /// and overlap no source or map inputs. Coordinate status and output status
    /// may share the exact same logical status span; partial overlap is forbidden.
    /// Read-only inputs may share storage.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "orthorect"), allow(dead_code))]
    pub(crate) unsafe fn enqueue_coordinate_map_roi(
        &self,
        source_data: *const c_void,
        source_extent: usize,
        source_width: usize,
        source_height: usize,
        source_row_stride: usize,
        source_pixel_stride: usize,
        source_band_stride: usize,
        destination_data: *mut c_void,
        destination_extent: usize,
        destination_width: usize,
        destination_height: usize,
        destination_row_stride: usize,
        destination_pixel_stride: usize,
        destination_band_stride: usize,
        source_validity: *const u8,
        source_validity_extent: usize,
        destination_validity: *mut u8,
        destination_validity_extent: usize,
        status: *mut u8,
        status_extent: usize,
        destination_origin: (usize, usize),
        source_origin: Option<(usize, usize)>,
        stream: usize,
        coordinate_map: SourcePixelMap,
    ) -> Result<Execution> {
        let total_started = Instant::now();
        require_stream(self.context, stream)?;
        validate_destination_tile(
            self.plan.destination_width,
            self.plan.destination_height,
            destination_origin,
            destination_width,
            destination_height,
        )?;
        validate_mut_layout(
            destination_data as usize,
            destination_extent,
            destination_width,
            destination_height,
            self.plan.bands,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            self.plan.dtype,
        )?;
        validate_address_extent(
            destination_data.cast_const(),
            destination_extent,
            "destination device",
        )?;

        let count = destination_width
            .checked_mul(destination_height)
            .ok_or_else(|| Error::ResourceLimit("destination tile size overflows size_t".into()))?;
        let coordinate_bytes = count
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| Error::ResourceLimit("coordinate map size overflows size_t".into()))?;
        if coordinate_map.x_extent != coordinate_bytes
            || coordinate_map.y_extent != coordinate_bytes
        {
            return Err(Error::Buffer(
                "source-pixel map planes must have the tile's exact byte extent".into(),
            ));
        }
        validate_required_buffer(
            coordinate_map.x,
            coordinate_map.x_extent,
            coordinate_bytes,
            std::mem::align_of::<f64>(),
            "CUDA coordinate x",
        )?;
        validate_required_buffer(
            coordinate_map.y,
            coordinate_map.y_extent,
            coordinate_bytes,
            std::mem::align_of::<f64>(),
            "CUDA coordinate y",
        )?;
        validate_required_buffer(
            coordinate_map.status,
            coordinate_map.status_extent,
            count,
            std::mem::align_of::<u8>(),
            "CUDA coordinate status",
        )?;
        validate_required_buffer(
            status.cast_const(),
            status_extent,
            count,
            std::mem::align_of::<u8>(),
            "CUDA output status",
        )?;
        validate_optional_buffer(
            destination_validity.cast_const(),
            destination_validity_extent,
            count.div_ceil(8),
            "CUDA destination validity",
        )?;

        let (coordinate_to_source_pixel, source_layout, route, logical_bytes) = if let Some(
            origin,
        ) = source_origin
        {
            validate_source_roi(
                self.plan.source_width,
                self.plan.source_height,
                origin,
                source_width,
                source_height,
            )?;
            validate_layout(
                source_data as usize,
                source_extent,
                source_width,
                source_height,
                self.plan.bands,
                source_row_stride,
                source_pixel_stride,
                source_band_stride,
                self.plan.dtype,
            )?;
            validate_address_extent(source_data, source_extent, "source device")?;
            let source_pixels = source_width
                .checked_mul(source_height)
                .ok_or_else(|| Error::ResourceLimit("source ROI size overflows size_t".into()))?;
            validate_optional_buffer(
                source_validity,
                source_validity_extent,
                source_pixels.div_ceil(8),
                "CUDA source validity",
            )?;
            let layout = Layout::classify(
                source_width,
                source_height,
                self.plan.bands,
                source_row_stride,
                source_pixel_stride,
                source_band_stride,
                self.plan.dtype,
            )?;
            (
                roi_coordinate_transform(origin)?,
                Some(layout),
                cuda_source_route(layout),
                checked_logical_bytes(
                    source_width,
                    source_height,
                    self.plan.bands,
                    self.plan.dtype,
                )?,
            )
        } else {
            if !source_data.is_null()
                || source_extent != 0
                || source_width != 0
                || source_height != 0
                || source_row_stride != 0
                || source_pixel_stride != 0
                || source_band_stride != 0
                || !source_validity.is_null()
                || source_validity_extent != 0
            {
                return Err(Error::InvalidArgument(
                    "an empty CUDA source ROI must use null pointers, zero extents, dimensions, and strides"
                        .into(),
                ));
            }
            (
                [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                None,
                ComputeRoute::Generic,
                0,
            )
        };
        let destination_layout = Layout::classify(
            destination_width,
            destination_height,
            self.plan.bands,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            self.plan.dtype,
        )?;
        let output_bytes = checked_logical_bytes(
            destination_width,
            destination_height,
            self.plan.bands,
            self.plan.dtype,
        )?;

        let params = Params {
            source: source_data,
            destination: destination_data,
            source_validity,
            destination_validity,
            status,
            source_width,
            source_height,
            destination_width,
            destination_height,
            bands: self.plan.bands,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            destination_x: destination_origin.0,
            destination_y: destination_origin.1,
            dtype: self.plan.dtype as u32,
            interpolation: self.plan.sampling() as u32,
            has_source_nodata: u32::from(self.plan.options.source_nodata.is_some()),
            coordinate_status_mode: COORDINATE_STATUS_PRESERVE,
            source_compute_route: route as u32,
            source_nodata: self.plan.options.source_nodata.unwrap_or_default(),
            output_fill: self.plan.options.output_fill,
            nodata_policy: self.plan.options.nodata_policy as u32,
            invalid_output_policy: self.plan.options.invalid_output_policy as u32,
            destination_to_source: [0.0; 6],
            coordinate_x: coordinate_map.x,
            coordinate_y: coordinate_map.y,
            coordinate_status: coordinate_map.status,
            coordinate_to_source_pixel,
            source_origin: [0.0; 2],
            source_bounds: [0.0; 4],
            source_region: 0,
        };
        let preparation_time_ns = elapsed_ns(total_started);
        let submission_started = Instant::now();
        let mut event = ptr::null_mut();
        let mut actual_backend = 0;
        let code = if coordinate_map.completion_event == 0 {
            cugeo_raster_cuda_enqueue(&params, stream, &mut event, &mut actual_backend)
        } else {
            event = coordinate_map.completion_event as *mut c_void;
            cugeo_raster_cuda_enqueue_with_event(&params, stream, event, &mut actual_backend)
        };
        check(code, "enqueue source-pixel-map sampling")?;
        require_submission_postcondition_or_abort(!event.is_null());
        let event = if coordinate_map.completion_event == 0 {
            CudaEvent::new(event, self.context)
        } else {
            CudaEvent::borrowed(event, self.context)
        };
        let submission_time_ns = elapsed_ns(submission_started);
        let backend = cuda_backend(actual_backend)?;
        let actual_route = actual_cuda_route(backend, route)?;
        Ok(Execution {
            event,
            _plan: Arc::clone(&self.plan),
            receipt: compute_receipt(
                source_layout,
                destination_layout,
                actual_route,
                backend,
                logical_bytes,
                output_bytes,
                0,
                0,
                0,
                preparation_time_ns,
                Some(submission_time_ns),
                None,
                elapsed_ns(total_started),
            ),
        })
    }
}

pub(super) fn validate_destination_tile(
    planned_width: usize,
    planned_height: usize,
    origin: (usize, usize),
    width: usize,
    height: usize,
) -> Result<()> {
    let end_x = origin
        .0
        .checked_add(width)
        .ok_or_else(|| Error::InvalidArgument("destination tile x extent overflows".into()))?;
    let end_y = origin
        .1
        .checked_add(height)
        .ok_or_else(|| Error::InvalidArgument("destination tile y extent overflows".into()))?;
    if width == 0 || height == 0 || end_x > planned_width || end_y > planned_height {
        return Err(Error::InvalidArgument(
            "destination tile is outside the planned grid".into(),
        ));
    }
    Ok(())
}

pub(super) fn validate_source_roi(
    planned_width: usize,
    planned_height: usize,
    origin: (usize, usize),
    width: usize,
    height: usize,
) -> Result<()> {
    let end_x = origin
        .0
        .checked_add(width)
        .ok_or_else(|| Error::InvalidArgument("source ROI x extent overflows".into()))?;
    let end_y = origin
        .1
        .checked_add(height)
        .ok_or_else(|| Error::InvalidArgument("source ROI y extent overflows".into()))?;
    if width == 0
        || height == 0
        || origin.0 >= MAXIMUM_EXACT_HALF_INTEGER
        || origin.1 >= MAXIMUM_EXACT_HALF_INTEGER
        || end_x > planned_width
        || end_y > planned_height
    {
        return Err(Error::InvalidArgument(
            "source ROI is outside the planned full source or cannot be represented exactly".into(),
        ));
    }
    Ok(())
}

pub(super) fn roi_coordinate_transform(origin: (usize, usize)) -> Result<[f64; 6]> {
    if origin.0 >= MAXIMUM_EXACT_HALF_INTEGER || origin.1 >= MAXIMUM_EXACT_HALF_INTEGER {
        return Err(Error::InvalidArgument(
            "source ROI origin cannot be represented exactly in pixel-center coordinates".into(),
        ));
    }
    Ok([-(origin.0 as f64), 1.0, 0.0, -(origin.1 as f64), 0.0, 1.0])
}

pub(super) fn validate_address_extent<T>(
    pointer: *const T,
    extent: usize,
    name: &str,
) -> Result<()> {
    if pointer.is_null() {
        return Err(Error::Buffer(format!("{name} pointer is null")));
    }
    (pointer as usize)
        .checked_add(extent)
        .ok_or_else(|| Error::Buffer(format!("{name} extent overflows address space")))?;
    Ok(())
}

pub(crate) fn validate_required_buffer<T>(
    pointer: *const T,
    extent: usize,
    required: usize,
    alignment: usize,
    name: &str,
) -> Result<()> {
    validate_address_extent(pointer, extent, name)?;
    if (pointer as usize) % alignment != 0 {
        return Err(Error::Buffer(format!("{name} pointer is misaligned")));
    }
    if extent < required {
        return Err(Error::Buffer(format!(
            "{name} needs {required} bytes but extent is {extent}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_optional_buffer<T>(
    pointer: *const T,
    extent: usize,
    required: usize,
    name: &str,
) -> Result<()> {
    if pointer.is_null() {
        if extent == 0 {
            return Ok(());
        }
        return Err(Error::Buffer(format!(
            "{name} pointer is null with a nonzero extent"
        )));
    }
    validate_required_buffer(pointer, extent, required, std::mem::align_of::<T>(), name)
}

#[cfg(test)]
pub(crate) fn ranges_overlap<T, U>(
    left: *const T,
    left_extent: usize,
    right: *const U,
    right_extent: usize,
) -> Result<bool> {
    if left.is_null() || right.is_null() || left_extent == 0 || right_extent == 0 {
        return Ok(false);
    }
    let left_start = left as usize;
    let left_end = left_start
        .checked_add(left_extent)
        .ok_or_else(|| Error::Buffer("device buffer extent overflows address space".into()))?;
    let right_start = right as usize;
    let right_end = right_start
        .checked_add(right_extent)
        .ok_or_else(|| Error::Buffer("device buffer extent overflows address space".into()))?;
    Ok(left_start < right_end && right_start < left_end)
}

impl Execution {
    pub(crate) const fn context(&self) -> usize {
        self.event.context()
    }

    pub(crate) const fn receipt(&self) -> &ComputeReceipt {
        &self.receipt
    }

    pub(crate) fn query(&mut self) -> Result<bool> {
        self.event.query("query affine warp")
    }

    pub(crate) fn wait(&mut self) -> Result<()> {
        self.event.wait("wait for affine warp")
    }

    /// Drain and destroy this execution while its stored context is current.
    /// The event pointer is cleared only after destruction succeeds, so a
    /// caller can retry a failed close without losing the exact owner.
    pub(crate) fn close_current(&mut self) -> Result<()> {
        self.event.close_current(
            "wait for affine warp",
            "destroy affine warp completion event",
        )
    }
}

pub(super) fn cuda_backend(value: u32) -> Result<ComputeBackend> {
    match value {
        2 => Ok(ComputeBackend::CudaGeneric),
        3 => Ok(ComputeBackend::CudaMemcpy2D),
        4 => Ok(ComputeBackend::CudaBipSpecialized),
        5 => Ok(ComputeBackend::CudaU16BipPixelDouble),
        6 => Ok(ComputeBackend::CudaU16BipQuarterFloat),
        7 => Ok(ComputeBackend::NppU16BipNearest),
        _ => Err(Error::Internal(format!(
            "CUDA sampler returned unknown compute backend {value}"
        ))),
    }
}

pub(super) fn actual_cuda_route(
    backend: ComputeBackend,
    planned: ComputeRoute,
) -> Result<ComputeRoute> {
    match backend {
        ComputeBackend::CudaMemcpy2D => Ok(ComputeRoute::IdentityCopy),
        ComputeBackend::CudaBipSpecialized if planned == ComputeRoute::Bip => Ok(planned),
        ComputeBackend::CudaU16BipPixelDouble | ComputeBackend::CudaU16BipQuarterFloat
            if planned == ComputeRoute::Bip =>
        {
            Ok(planned)
        }
        ComputeBackend::NppU16BipNearest if planned == ComputeRoute::Bip => Ok(planned),
        ComputeBackend::CudaGeneric if planned == ComputeRoute::Generic => Ok(planned),
        _ => Err(Error::Internal(format!(
            "CUDA sampler backend {} is inconsistent with route {}",
            backend.as_str(),
            planned.as_str()
        ))),
    }
}

/// CUDA routes name actual kernel address paths, not merely recognized input
/// layouts. BSQ and one-band inputs remain on the generic stride oracle until
/// an independently measured direct kernel is promoted.
pub(super) fn cuda_source_route(layout: Layout) -> ComputeRoute {
    match layout {
        Layout::TightlyPackedBip | Layout::PitchedBip => ComputeRoute::Bip,
        Layout::SingleBandPacked
        | Layout::TightlyPackedBil
        | Layout::PitchedBil
        | Layout::TightlyPackedBsq
        | Layout::PitchedBsq
        | Layout::GeneralStrided => ComputeRoute::Generic,
    }
}
