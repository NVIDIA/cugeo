// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub struct ReprojectPlan {
    source_grid: GeoGrid,
    destination_grid: GeoGrid,
    source_crs: crate::tiff::writer_session::GuardedString,
    destination_crs: crate::tiff::writer_session::GuardedString,
    coordinates: Arc<SelectedCoordinates>,
    sampler: AffinePlan,
    inverse_source: [f64; 6],
    rpc: Option<Arc<crate::RpcTransformer>>,
    creation: Option<crate::io::host_memory::HostAdmission>,
    _host_lease: Option<crate::MemoryAdmissionLease>,
}

/// Packed caller-owned storage for a reusable host coordinate/window phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReprojectHostScratchLayout {
    pub pixels: usize,
    pub destination_x_offset: usize,
    pub destination_y_offset: usize,
    pub source_x_offset: usize,
    pub source_y_offset: usize,
    pub coordinate_status_offset: usize,
    pub bytes: usize,
}

/// Coordinates prepared once for an exact source-window read and subsequent
/// sampling. The view borrows caller scratch and cannot outlive it.
pub struct ReprojectHostCoordinates<'a> {
    width: usize,
    height: usize,
    source_x: &'a [f64],
    source_y: &'a [f64],
    coordinate_status: &'a [u8],
    source_window: Option<SourceWindow>,
}

impl ReprojectHostCoordinates<'_> {
    pub const fn source_window(&self) -> Option<SourceWindow> {
        self.source_window
    }

    pub fn source_coordinates(&self) -> (&[f64], &[f64]) {
        (self.source_x, self.source_y)
    }

    pub fn coordinate_status(&self) -> &[u8] {
        self.coordinate_status
    }
}

impl crate::mapped_file::HostGeometry for ReprojectPlan {
    fn creation_memory(&self) -> Result<Option<crate::io::HostMemoryInfo>> {
        self.host_memory()
    }

    fn retained_host_bytes(&self) -> usize {
        self.retained_host_bytes()
            .unwrap_or_else(|_| std::process::abort())
    }

    fn sampler(&self) -> &AffinePlan {
        &self.sampler
    }

    fn host_scratch_bytes(&self, tile: crate::window::PixelWindow) -> Result<usize> {
        Ok(self.host_scratch_layout((tile.width, tile.height))?.bytes)
    }

    fn host_map<'a>(
        &self,
        tile: crate::window::PixelWindow,
        scratch: &'a mut [u8],
        _pixels: &mut crate::mapped_file::host_storage::AlignedBytes,
        budget: usize,
        memory: &mut crate::mapped_file::WorkingMemory,
    ) -> Result<crate::mapped_file::HostMap<'a>> {
        let map = self.coordinates_host_bounded(
            (tile.x, tile.y),
            (tile.width, tile.height),
            scratch,
            budget,
            memory,
        )?;
        let cause: fn(u8) -> PixelStatus = if self.rpc.is_some() {
            |s| match s {
                0 => PixelStatus::Valid,
                4 => PixelStatus::TerrainFailure,
                5 => PixelStatus::SensorFailure,
                _ => PixelStatus::CoordinateFailure,
            }
        } else {
            |s| {
                if s == 0 {
                    PixelStatus::Valid
                } else {
                    PixelStatus::CoordinateFailure
                }
            }
        };
        Ok(crate::mapped_file::HostMap {
            x: map.source_x,
            y: map.source_y,
            status: map.coordinate_status,
            cause,
            window: map.source_window.map(|w| crate::window::PixelWindow {
                x: w.x,
                y: w.y,
                width: w.width,
                height: w.height,
            }),
        })
    }
}

#[cfg(feature = "cuda")]
pub(crate) struct ReprojectPrepared {
    sampler: cuda::Prepared,
    file_creation: Option<crate::io::host_memory::HostAdmission>,
    file_memory: Option<crate::io::HostMemoryInfo>,
    file_facts: Option<coordinate_facts::Preparation>,
    _sampler_lease: Option<crate::MemoryAdmissionLease>,
    coordinates: Option<coordinates::CoordinateStage>,
    // Native stages retain selected plan allocations until their release.
    _coordinate_owner: Arc<SelectedCoordinates>,
    context: usize,
    maximum_pixels: usize,
    destination_grid: GeoGrid,
    inverse_source: [f64; 6],
    rpc: Option<Arc<crate::RpcTransformer>>,
    resource: Option<crate::MemoryResource>,
}

#[cfg(feature = "cuda")]
pub(crate) struct ReprojectExecution {
    sampler: cuda::Execution,
    receipt: ComputeReceipt,
    coordinate_execution: Option<coordinates::CoordinateExecution>,
    rpc_execution: Option<crate::RpcCudaExecution>,
    _prepared: Rc<ReprojectPrepared>,
}

#[cfg(feature = "cuda")]
struct ReprojectSubmissionGuard {
    context: usize,
    stream: usize,
    coordinate_execution: Option<coordinates::CoordinateExecution>,
    armed: bool,
}

#[cfg(feature = "cuda")]
impl ReprojectSubmissionGuard {
    fn take_coordinate_execution(&mut self) -> Option<coordinates::CoordinateExecution> {
        self.coordinate_execution.take()
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

#[cfg(feature = "cuda")]
impl Drop for ReprojectSubmissionGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if cuda::require_context(self.context).is_err()
            || cuda::check(
                unsafe { cuda::synchronize(self.stream as *mut c_void) },
                "drain partially submitted CUDA reprojection",
            )
            .is_err()
        {
            std::process::abort();
        }
        if let Some(execution) = self.coordinate_execution.as_mut() {
            if execution.finish(true).is_err() {
                std::process::abort();
            }
        }
    }
}

impl ReprojectPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source_grid: GeoGrid,
        source_crs: &str,
        destination_grid: GeoGrid,
        destination_crs: &str,
        bands: usize,
        dtype: DataType,
        options: WarpOptions,
        host_budget: Option<(usize, usize)>,
    ) -> Result<Self> {
        let build = |lease| {
            crate::proj_abi::check_abi()?;
            // GeoGrid fields are public for C/Rust descriptor interoperability, so
            // construction-time validation is not a consuming-boundary guarantee.
            validate_geo_grid(&source_grid, "source grid")?;
            validate_geo_grid(&destination_grid, "destination grid")?;
            crate::warp::checked_logical_bytes(
                source_grid.width,
                source_grid.height,
                bands,
                dtype,
            )?;
            crate::warp::checked_logical_bytes(
                destination_grid.width,
                destination_grid.height,
                bands,
                dtype,
            )?;
            let inverse_source = inverse_transform(source_grid.transform)?;
            let sampler = AffinePlan::new(
                source_grid.width,
                source_grid.height,
                destination_grid.width,
                destination_grid.height,
                bands,
                dtype,
                [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                options,
            )?;
            let coordinates = SelectedCoordinates::new(destination_crs, source_crs)?;
            Ok(Self {
                source_grid,
                destination_grid,
                source_crs: crate::tiff::writer_session::writer_text(source_crs)?,
                destination_crs: crate::tiff::writer_session::writer_text(destination_crs)?,
                coordinates,
                sampler,
                inverse_source,
                rpc: None,
                creation: None,
                _host_lease: lease,
            })
        };
        match host_budget {
            None => build(None),
            Some((budget, retained)) => {
                let controls = std::mem::size_of::<Self>() + 2 * std::mem::size_of::<usize>();
                let (mut plan, admission) = crate::io::host_memory::HostAdmission::prepare(
                    budget,
                    retained,
                    0,
                    controls,
                    |lease, _| build(lease),
                )?;
                plan.creation = Some(admission);
                Ok(plan)
            }
        }
    }

    /// Requested retained host storage and preparation peak; opaque provider
    /// resources are unknown. None denotes construction without admission.
    pub fn host_memory(&self) -> Result<Option<crate::io::HostMemoryInfo>> {
        self.creation
            .as_ref()
            .map(crate::io::host_memory::HostAdmission::info)
            .transpose()
    }

    pub(crate) fn retained_host_bytes(&self) -> Result<usize> {
        crate::io::host_memory::add(
            self.host_memory()?.map_or(0, |info| info.retained_bytes),
            self.coordinates.retained_working_bytes(),
        )
    }

    /// Retain RPC metadata, height resources and reference initialization for
    /// destination-center to WGS84 to source-pixel execution. The source CRS
    /// of the image does not redefine RPC ground coordinates.
    #[allow(clippy::too_many_arguments)]
    pub fn new_rpc(
        rpc: Arc<crate::RpcTransformer>,
        source_size: (usize, usize),
        destination_grid: GeoGrid,
        destination_crs: &str,
        bands: usize,
        dtype: DataType,
        options: WarpOptions,
        host_budget: Option<(usize, usize)>,
    ) -> Result<Self> {
        let mut plan = Self::new(
            GeoGrid::new(source_size.0, source_size.1, [0., 1., 0., 0., 0., 1.])?,
            "EPSG:4326",
            destination_grid,
            destination_crs,
            bands,
            dtype,
            options,
            host_budget,
        )?;
        plan.rpc = Some(rpc);
        Ok(plan)
    }

    pub fn explain_json(&self) -> String {
        let coordinate_modes = if cfg!(feature = "cuda") {
            "[\"materialized-host\",\"device-same-stream\"]"
        } else {
            "[\"materialized-host\"]"
        };
        format!(
            concat!(
                "{{\"schema_version\":2,\"coordinate_backend\":\"cugeo_proj\",",
                "\"coordinate_modes\":{},\"source_crs\":{},",
                "\"destination_crs\":{},\"source_shape\":[{},{}],",
                "\"destination_shape\":[{},{}],\"pixel_contract\":1,\"host_preparation\":{}}}"
            ),
            coordinate_modes,
            serde_json::to_string(self.source_crs.as_str()).expect("serialize CRS text"),
            serde_json::to_string(self.destination_crs.as_str()).expect("serialize CRS text"),
            self.source_grid.height,
            self.source_grid.width,
            self.destination_grid.height,
            self.destination_grid.width,
            serde_json::to_string(&self.host_memory().expect("read construction facts"))
                .expect("serialize construction facts"),
        )
    }

    /// Source grid shape as (width, height).
    pub const fn source_shape(&self) -> (usize, usize) {
        (self.source_grid.width, self.source_grid.height)
    }

    /// Destination grid shape as (width, height).
    pub const fn destination_shape(&self) -> (usize, usize) {
        (self.destination_grid.width, self.destination_grid.height)
    }

    /// Candidate raster schema consumed and produced by this plan.
    pub const fn raster_schema(&self) -> (DataType, usize) {
        (self.sampler.dtype, self.sampler.bands)
    }

    pub fn host_scratch_layout(
        &self,
        destination_size: (usize, usize),
    ) -> Result<ReprojectHostScratchLayout> {
        let (width, height) = destination_size;
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "reprojection host tile dimensions must be nonzero".into(),
            ));
        }
        let pixels = width.checked_mul(height).ok_or_else(|| {
            Error::ResourceLimit("reprojection coordinate pixels overflow".into())
        })?;
        let vector_bytes = pixels
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| Error::ResourceLimit("reprojection coordinate bytes overflow".into()))?;
        let destination_x_offset = 0;
        let destination_y_offset = vector_bytes;
        let source_x_offset = destination_y_offset
            .checked_add(vector_bytes)
            .ok_or_else(|| Error::ResourceLimit("reprojection scratch offsets overflow".into()))?;
        let source_y_offset = source_x_offset
            .checked_add(vector_bytes)
            .ok_or_else(|| Error::ResourceLimit("reprojection scratch offsets overflow".into()))?;
        let coordinate_status_offset = source_y_offset
            .checked_add(vector_bytes)
            .ok_or_else(|| Error::ResourceLimit("reprojection scratch offsets overflow".into()))?;
        let bytes = coordinate_status_offset
            .checked_add(pixels)
            .ok_or_else(|| Error::ResourceLimit("reprojection scratch bytes overflow".into()))?;
        Ok(ReprojectHostScratchLayout {
            pixels,
            destination_x_offset,
            destination_y_offset,
            source_x_offset,
            source_y_offset,
            coordinate_status_offset,
            bytes,
        })
    }

    pub fn coordinates_host_into<'a>(
        &self,
        destination_origin: (usize, usize),
        destination_size: (usize, usize),
        scratch: &'a mut [u8],
    ) -> Result<ReprojectHostCoordinates<'a>> {
        self.coordinates_host_bounded(
            destination_origin,
            destination_size,
            scratch,
            usize::MAX,
            &mut Default::default(),
        )
    }

    fn coordinates_host_bounded<'a>(
        &self,
        destination_origin: (usize, usize),
        destination_size: (usize, usize),
        scratch: &'a mut [u8],
        budget: usize,
        memory: &mut crate::mapped_file::WorkingMemory,
    ) -> Result<ReprojectHostCoordinates<'a>> {
        let layout = self.host_scratch_layout(destination_size)?;
        if destination_origin
            .0
            .checked_add(destination_size.0)
            .is_none_or(|end| end > self.destination_grid.width)
            || destination_origin
                .1
                .checked_add(destination_size.1)
                .is_none_or(|end| end > self.destination_grid.height)
        {
            return Err(Error::InvalidArgument(
                "reprojection host tile lies outside the destination grid".into(),
            ));
        }
        if scratch.len() < layout.bytes {
            return Err(Error::Buffer(format!(
                "reprojection host scratch needs {} bytes but extent is {}",
                layout.bytes,
                scratch.len()
            )));
        }
        if scratch.as_ptr() as usize % std::mem::align_of::<f64>() != 0 {
            return Err(Error::Buffer(
                "reprojection host scratch must be aligned for float64".into(),
            ));
        }
        let base = scratch.as_mut_ptr();
        let vector = |offset| unsafe {
            std::slice::from_raw_parts_mut(base.add(offset).cast::<f64>(), layout.pixels)
        };
        let destination_x = vector(layout.destination_x_offset);
        let destination_y = vector(layout.destination_y_offset);
        let source_x = vector(layout.source_x_offset);
        let source_y = vector(layout.source_y_offset);
        let coordinate_status = unsafe {
            std::slice::from_raw_parts_mut(base.add(layout.coordinate_status_offset), layout.pixels)
        };
        for row in 0..destination_size.1 {
            for column in 0..destination_size.0 {
                let index = row * destination_size.0 + column;
                let (x, y) = self.destination_grid.coordinate(
                    (destination_origin.0 + column) as f64 + 0.5,
                    (destination_origin.1 + row) as f64 + 0.5,
                );
                destination_x[index] = x;
                destination_y[index] = y;
                source_x[index] = f64::NAN;
                source_y[index] = f64::NAN;
                coordinate_status[index] = u8::MAX;
            }
        }
        self.transform_coordinates_bounded(
            destination_x,
            destination_y,
            source_x,
            source_y,
            coordinate_status,
            budget,
            memory,
        )?;
        let source_window = coordinate_source_window(
            source_x,
            source_y,
            coordinate_status,
            self.source_grid.width,
            self.source_grid.height,
            self.sampler.options.interpolation,
        )?;
        Ok(ReprojectHostCoordinates {
            width: destination_size.0,
            height: destination_size.1,
            source_x,
            source_y,
            coordinate_status,
            source_window,
        })
    }

    pub fn source_window_for(
        &self,
        coordinates: &ReprojectHostCoordinates<'_>,
        interpolation: crate::Interpolation,
    ) -> Result<Option<SourceWindow>> {
        coordinate_source_window(
            coordinates.source_x,
            coordinates.source_y,
            coordinates.coordinate_status,
            self.source_grid.width,
            self.source_grid.height,
            interpolation,
        )
    }
}
