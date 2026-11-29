// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl ReprojectPlan {
    pub fn cuda_scratch_bytes(&self, width: usize, height: usize) -> Result<usize> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "CUDA reproject tile dimensions must be nonzero".into(),
            ));
        }
        let count = width.checked_mul(height).ok_or_else(|| {
            Error::ResourceLimit("CUDA reproject tile size overflows size_t".into())
        })?;
        count
            .checked_mul(self.cuda_bytes_per_pixel())
            .ok_or_else(|| {
                Error::ResourceLimit("CUDA reproject scratch size overflows size_t".into())
            })
    }

    fn cuda_bytes_per_pixel(&self) -> usize {
        if self.rpc.is_some() {
            7 * 8 + 2
        } else {
            4 * 8 + 1
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_cuda(
        &self,
        context: usize,
        maximum_pixels: usize,
    ) -> Result<ReprojectPrepared> {
        self.prepare_cuda_resource(context, maximum_pixels, None, None)
    }

    #[cfg(feature = "cuda")]
    fn prepare_cuda_resource(
        &self,
        context: usize,
        maximum_pixels: usize,
        resource: Option<(&crate::MemoryResource, usize)>,
        host_budget: Option<(usize, usize)>,
    ) -> Result<ReprojectPrepared> {
        let destination_pixels = self
            .destination_grid
            .width
            .checked_mul(self.destination_grid.height)
            .ok_or_else(|| {
                Error::ResourceLimit("CUDA reproject grid size overflows size_t".into())
            })?;
        if maximum_pixels == 0 || maximum_pixels > destination_pixels {
            return Err(Error::InvalidArgument(format!(
                "CUDA reproject capacity must be between 1 and {destination_pixels} pixels"
            )));
        }
        let build = || {
            cuda::require_context(context)?;
            let sampler_lease = crate::tiff::writer_session::writer_workspace(
                std::mem::size_of::<AffinePlan>() + 2 * std::mem::size_of::<usize>(),
            )?;
            let sampler = cuda::Prepared::new(Arc::new(self.sampler.clone()), context)?;
            let coordinates =
                self.coordinates
                    .prepare_cuda_resource(context, maximum_pixels, resource)?;
            let file_facts = if let Some((capacity, _)) = host_budget {
                coordinates
                    .as_ref()
                    .map(|stage| stage.bounded_facts(capacity))
                    .transpose()?
            } else {
                None
            };
            Ok(ReprojectPrepared {
                file_creation: None,
                file_memory: None,
                file_facts,
                _sampler_lease: sampler_lease,
                sampler,
                coordinates,
                _coordinate_owner: Arc::clone(&self.coordinates),
                context,
                maximum_pixels,
                destination_grid: self.destination_grid,
                inverse_source: self.inverse_source,
                rpc: self.rpc.clone(),
                resource: resource.map(|(resource, _)| resource.clone()),
            })
        };
        match host_budget {
            None => build(),
            Some((capacity, retained)) => {
                let (mut value, creation) = crate::io::host_memory::HostAdmission::prepare(
                    capacity,
                    retained,
                    0,
                    0,
                    |_, _| {
                        let mut value = build()?;
                        if let Some(stage) = &mut value.coordinates {
                            stage.finish_preparation();
                        }
                        Ok(value)
                    },
                )?;
                value.file_memory = Some(creation.info()?);
                value.file_creation = Some(creation);
                Ok(value)
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl ReprojectPrepared {
    pub(crate) fn memory_json(&self) -> Result<String> {
        let Some(coordinates) = &self.coordinates else {
            return Ok("{\"workspace_bytes\":0,\"execution_close_wait_count\":3,\"coordinate_preparation\":null}".into());
        };
        let (bytes, preparation) = coordinates.memory()?;
        Ok(serde_json::json!({"workspace_bytes": bytes, "execution_close_wait_count": 5, "coordinate_preparation": preparation}).to_string())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue(
        self: &Rc<Self>,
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
        source_validity_bytes: usize,
        destination_validity: *mut u8,
        destination_validity_bytes: usize,
        status: *mut u8,
        status_bytes: usize,
        destination_origin: (usize, usize),
        scratch: *mut c_void,
        scratch_bytes: usize,
        stream: usize,
    ) -> Result<ReprojectExecution> {
        cuda::require_context(self.context)?;
        let plan = &self.sampler.plan;
        validate_layout(
            source_data as usize,
            source_extent,
            plan.source_width,
            plan.source_height,
            plan.bands,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            plan.dtype,
        )?;
        validate_layout(
            destination_data as usize,
            destination_extent,
            destination_width,
            destination_height,
            plan.bands,
            destination_row_stride,
            destination_pixel_stride,
            destination_band_stride,
            plan.dtype,
        )?;
        if destination_origin
            .0
            .checked_add(destination_width)
            .is_none()
            || destination_origin
                .1
                .checked_add(destination_height)
                .is_none()
            || destination_origin.0 + destination_width > plan.destination_width
            || destination_origin.1 + destination_height > plan.destination_height
        {
            return Err(Error::InvalidArgument(
                "destination tile is outside the reproject grid".into(),
            ));
        }
        let source_pixels = plan
            .source_width
            .checked_mul(plan.source_height)
            .ok_or_else(|| Error::ResourceLimit("source validity size overflows size_t".into()))?;
        let count = destination_width
            .checked_mul(destination_height)
            .ok_or_else(|| Error::ResourceLimit("destination tile size overflows size_t".into()))?;
        if count > self.maximum_pixels {
            return Err(Error::InvalidArgument(format!(
                "CUDA reproject tile has {count} pixels but prepared capacity is {}",
                self.maximum_pixels
            )));
        }
        validate_optional_buffer(
            source_validity.cast_mut().cast(),
            source_validity_bytes,
            source_pixels.div_ceil(8),
            "source validity",
        )?;
        validate_optional_buffer(
            destination_validity.cast(),
            destination_validity_bytes,
            count.div_ceil(8),
            "destination validity",
        )?;
        if status.is_null() || status_bytes < count {
            return Err(Error::Buffer(
                "CUDA status buffer is null or too small".into(),
            ));
        }
        let required = count
            .checked_mul(if self.rpc.is_some() {
                7 * 8 + 2
            } else {
                4 * 8 + 1
            })
            .ok_or_else(|| {
                Error::ResourceLimit("CUDA reproject scratch size overflows size_t".into())
            })?;
        if scratch.is_null() || scratch_bytes < required {
            return Err(Error::Buffer(format!(
                "CUDA reproject scratch is null or too small: need {required} bytes"
            )));
        }
        if (scratch as usize) % std::mem::align_of::<f64>() != 0 {
            return Err(Error::Buffer(
                "CUDA reproject scratch must be aligned for float64".into(),
            ));
        }
        for (pointer, bytes) in [(scratch.cast::<u8>(), required), (status, count)] {
            (pointer as usize).checked_add(bytes).ok_or_else(|| {
                Error::Buffer("CUDA reproject buffer address overflows size_t".into())
            })?;
        }
        cuda::require_stream(self.context, stream)?;
        cuda::require_device_buffer(self.context, scratch as usize, required)?;
        cuda::require_device_buffer(self.context, source_data as usize, source_extent)?;
        cuda::require_device_buffer(self.context, destination_data as usize, destination_extent)?;
        cuda::require_device_buffer(self.context, status as usize, count)?;
        if !source_validity.is_null() {
            cuda::require_device_buffer(
                self.context,
                source_validity as usize,
                source_validity_bytes,
            )?;
        }
        if !destination_validity.is_null() {
            cuda::require_device_buffer(
                self.context,
                destination_validity as usize,
                destination_validity_bytes,
            )?;
        }
        let mut geometry = self.enqueue_geometry(
            destination_origin,
            (destination_width, destination_height),
            scratch,
            scratch_bytes,
            stream,
            usize::MAX,
            &mut Default::default(),
        )?;
        let float_bytes = count * 8;
        let sampler = if geometry.rpc_execution.is_some() {
            unsafe {
                self.sampler.enqueue_coordinate_map_roi(
                    source_data,
                    source_extent,
                    plan.source_width,
                    plan.source_height,
                    source_row_stride,
                    source_pixel_stride,
                    source_band_stride,
                    destination_data,
                    destination_extent,
                    destination_width,
                    destination_height,
                    destination_row_stride,
                    destination_pixel_stride,
                    destination_band_stride,
                    source_validity,
                    source_validity_bytes,
                    destination_validity,
                    destination_validity_bytes,
                    status,
                    status_bytes,
                    destination_origin,
                    Some((0, 0)),
                    stream,
                    cuda::SourcePixelMap {
                        completion_event: 0,
                        x: geometry.x,
                        x_extent: float_bytes,
                        y: geometry.y,
                        y_extent: float_bytes,
                        status: geometry.status,
                        status_extent: count,
                    },
                )
            }
        } else {
            self.sampler.enqueue(
                source_data,
                source_extent,
                source_row_stride,
                source_pixel_stride,
                source_band_stride,
                destination_data,
                destination_extent,
                destination_width,
                destination_height,
                destination_row_stride,
                destination_pixel_stride,
                destination_band_stride,
                source_validity,
                destination_validity,
                status,
                destination_origin,
                stream,
                Some(CoordinateMap {
                    x: geometry.x,
                    y: geometry.y,
                    status: geometry.status,
                    coordinate_to_source_pixel: self.inverse_source,
                }),
            )
        };
        let sampler = sampler?;
        let mut receipt = sampler.receipt().clone();
        if let Some(rpc) = &geometry.rpc_execution {
            receipt.allocation_count += rpc.memory.allocations;
            receipt.allocated_bytes += rpc.memory.allocated_bytes;
            receipt.host_to_device_transfer_bytes += rpc.h2d_bytes;
            receipt.device_to_host_transfer_bytes += rpc.d2h_bytes;
        }
        let coordinate_execution = geometry.submission.take_coordinate_execution();
        geometry.submission.disarm();
        Ok(ReprojectExecution {
            sampler,
            receipt,
            coordinate_execution,
            rpc_execution: geometry.rpc_execution.take(),
            _prepared: self.clone(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_geometry(
        self: &Rc<Self>,
        destination_origin: (usize, usize),
        destination_size: (usize, usize),
        scratch: *mut c_void,
        scratch_bytes: usize,
        stream: usize,
        budget: usize,
        work: &mut crate::mapped_file::GeometryWork,
    ) -> Result<ReprojectGeometry> {
        cuda::require_stream(self.context, stream)?;
        let (destination_width, destination_height) = destination_size;
        let count = destination_width
            .checked_mul(destination_height)
            .ok_or_else(|| Error::ResourceLimit("geometry count overflow".into()))?;
        let required = count
            .checked_mul(if self.rpc.is_some() { 58 } else { 33 })
            .ok_or_else(|| Error::ResourceLimit("geometry storage overflow".into()))?;
        if count == 0
            || count > self.maximum_pixels
            || destination_origin
                .0
                .checked_add(destination_width)
                .is_none_or(|n| n > self.destination_grid.width)
            || destination_origin
                .1
                .checked_add(destination_height)
                .is_none_or(|n| n > self.destination_grid.height)
        {
            return Err(Error::InvalidArgument(
                "geometry tile is outside prepared capacity/grid".into(),
            ));
        }
        if scratch_bytes < required || (scratch as usize) % 8 != 0 {
            return Err(Error::Buffer(
                "geometry scratch is too short or unaligned".into(),
            ));
        }
        cuda::require_device_span(self.context, scratch as usize, required)?;
        let float_bytes = count
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| {
                Error::ResourceLimit("coordinate buffer size overflows size_t".into())
            })?;
        let base = scratch.cast::<u8>();
        let destination_x = base.cast::<f64>();
        let destination_y = unsafe { base.add(float_bytes).cast::<f64>() };
        let source_x = unsafe { base.add(float_bytes * 2).cast::<f64>() };
        let source_y = unsafe { base.add(float_bytes * 3).cast::<f64>() };
        let coordinate_status =
            unsafe { base.add(float_bytes * if self.rpc.is_some() { 7 } else { 4 }) };

        // Grid generation is the first operation that can submit work. From
        // this point every error and unwind must prove this exact stream idle
        // before the caller's scratch and raster borrows may end.
        let mut submission = ReprojectSubmissionGuard {
            context: self.context,
            stream,
            coordinate_execution: None,
            armed: true,
        };

        cuda::generate_grid_coordinates(
            destination_x,
            destination_y,
            destination_width,
            destination_height,
            destination_origin,
            self.destination_grid.transform,
            stream,
        )?;
        #[cfg(test)]
        if FAIL_AFTER_REPROJECT_GRID.swap(false, Ordering::AcqRel) {
            return Err(Error::Internal(
                "injected failure after CUDA reproject grid submission".into(),
            ));
        }

        let buffer = |values: *mut f64| ProjBuffer {
            abi_size: std::mem::size_of::<ProjBuffer>() as u32,
            reserved: 0,
            data: values.cast(),
            extent_bytes: float_bytes,
            offset_bytes: 0,
            stride_bytes: std::mem::size_of::<f64>(),
            count,
        };
        let io = TransformIo {
            abi_size: std::mem::size_of::<TransformIo>() as u32,
            reserved: 0,
            x: buffer(destination_x),
            y: buffer(destination_y),
            out_x: buffer(source_x),
            out_y: buffer(source_y),
            input_validity: ptr::null(),
            output_validity: ptr::null_mut(),
            status: StatusBuffer {
                abi_size: std::mem::size_of::<StatusBuffer>() as u32,
                reserved: 0,
                data: coordinate_status,
                extent_bytes: count,
                offset_bytes: 0,
                stride_bytes: 1,
                count,
            },
            failure_causes: ptr::null_mut(),
        };
        if let Some(coordinates) = &self.coordinates {
            submission.coordinate_execution =
                Some(coordinates.enqueue_io(&io, stream, "reprojection")?);
        }
        #[cfg(test)]
        if FAIL_AFTER_REPROJECT_COORDINATES.swap(false, Ordering::AcqRel) {
            return Err(Error::Internal(
                "injected failure after cugeo-proj coordinate submission".into(),
            ));
        }

        let (sample_x, sample_y, sample_status) = if self.coordinates.is_none() {
            (destination_x, destination_y, ptr::null_mut())
        } else {
            (source_x, source_y, coordinate_status)
        };
        let mut rpc_execution = None;
        if let Some(rpc) = &self.rpc {
            let z = unsafe { base.add(float_bytes * 4).cast::<f64>() };
            let rpc_x = unsafe { base.add(float_bytes * 5).cast::<f64>() };
            let rpc_y = unsafe { base.add(float_bytes * 6).cast::<f64>() };
            let rpc_status = unsafe { coordinate_status.add(count) };
            unsafe {
                rpc_warp_fields(z, rpc_status, ptr::null(), count, 0, stream)?;
                rpc_execution = Some(rpc.enqueue_cuda_resource(
                    count,
                    sample_x,
                    sample_y,
                    z,
                    rpc_x,
                    rpc_y,
                    rpc_status,
                    stream,
                    budget,
                    self.resource.as_ref(),
                    work,
                )?);
                rpc_warp_fields(z, rpc_status, sample_status, count, 1, stream)?;
                return Ok(ReprojectGeometry {
                    submission,
                    rpc_execution,
                    x: rpc_x,
                    y: rpc_y,
                    status: rpc_status,
                    count,
                    _prepared: self.clone(),
                });
            }
        }
        Ok(ReprojectGeometry {
            submission,
            rpc_execution,
            x: sample_x,
            y: sample_y,
            status: sample_status,
            count,
            _prepared: self.clone(),
        })
    }
}

#[cfg(feature = "cuda")]
pub(crate) struct ReprojectGeometry {
    submission: ReprojectSubmissionGuard,
    rpc_execution: Option<crate::RpcCudaExecution>,
    x: *const f64,
    y: *const f64,
    status: *const u8,
    count: usize,
    _prepared: Rc<ReprojectPrepared>,
}

#[cfg(feature = "cuda")]
impl ReprojectGeometry {
    pub(crate) fn source_pixel_map(&self) -> Result<cuda::SourcePixelMap> {
        Ok(cuda::SourcePixelMap {
            completion_event: 0,
            x: self.x,
            x_extent: self.count * 8,
            y: self.y,
            y_extent: self.count * 8,
            status: self.status,
            status_extent: self.count,
        })
    }
}

#[cfg(feature = "cuda")]
impl crate::mapped_file::DeviceGeometry for ReprojectPlan {
    fn prepare_device(
        &self,
        context: usize,
        pixels: usize,
        resource: Option<&crate::MemoryResource>,
        stream: usize,
        budget: usize,
    ) -> Result<Box<dyn crate::mapped_file::PreparedGeometry>> {
        let resource = resource.ok_or_else(|| {
            Error::Internal("ordinary file warp requires a device resource".into())
        })?;
        let retained = usize::try_from(resource.info()?.current_bytes)
            .map_err(|_| Error::ResourceLimit("file resource bytes overflow".into()))?;
        Ok(Box::new(Rc::new(self.prepare_cuda_resource(
            context,
            pixels,
            Some((resource, stream)),
            Some((budget, retained)),
        )?)))
    }

    fn device_scratch_bytes(&self, tile: crate::PixelWindow, _budget: usize) -> Result<usize> {
        self.cuda_scratch_bytes(tile.width, tile.height)
    }
    fn preparation_host_bytes(&self, _tile: crate::PixelWindow) -> Result<usize> {
        Ok(std::mem::size_of::<ReprojectPrepared>()
            + 2 * std::mem::size_of::<usize>()
            + std::mem::size_of::<Rc<ReprojectPrepared>>()
            + std::mem::size_of::<ReprojectGeometry>())
    }
}

#[cfg(feature = "cuda")]
impl crate::mapped_file::PreparedGeometry for Rc<ReprojectPrepared> {
    fn preparation_counters(&self) -> Result<(usize, usize)> {
        let Some(stage) = &self.coordinates else {
            return Ok(Default::default());
        };
        if let Some(facts) = self.file_facts {
            Ok((facts.facts.host_to_device_bytes, facts.facts.waits))
        } else {
            stage.preparation_counters()
        }
    }

    unsafe fn enqueue(
        &self,
        io: crate::mapped_file::DeviceGeometryIo,
        work: &mut crate::mapped_file::GeometryWork,
    ) -> Result<Box<dyn crate::mapped_file::DeviceMap>> {
        let crate::mapped_file::DeviceGeometryIo {
            tile,
            scratch,
            scratch_bytes: extent,
            stream,
            budget,
            ..
        } = io;
        let mut map = self.enqueue_geometry(
            (tile.x, tile.y),
            (tile.width, tile.height),
            scratch,
            extent,
            stream,
            budget,
            work,
        )?;
        if self.rpc.is_none() {
            extern "C" {
                fn cugeo_raster_cuda_pixel_coordinates_impl(
                    x: *mut f64,
                    y: *mut f64,
                    out_status: *mut u8,
                    status: *const u8,
                    count: usize,
                    affine: *const f64,
                    stream: usize,
                ) -> std::ffi::c_int;
            }
            let status = scratch.cast::<u8>().add(map.count * 32);
            cuda::check(
                cugeo_raster_cuda_pixel_coordinates_impl(
                    map.x.cast_mut(),
                    map.y.cast_mut(),
                    status,
                    map.status,
                    map.count,
                    self.inverse_source.as_ptr(),
                    stream,
                ),
                "convert coordinates to full-source pixels",
            )?;
            map.status = status;
        }
        Ok(Box::new(map))
    }
}

#[cfg(feature = "cuda")]
impl crate::mapped_file::DeviceMap for ReprojectGeometry {
    fn retained_host_bytes(&self) -> Result<usize> {
        Ok(self
            ._prepared
            .file_memory
            .map_or(0, |info| info.retained_bytes))
    }

    fn source_pixel_map(&self) -> Result<cuda::SourcePixelMap> {
        self.source_pixel_map()
    }
    fn composed_peak_bytes(&self) -> usize {
        let native = self
            ._prepared
            .file_memory
            .map_or(0, |info| info.known_peak_bytes);
        native.max(
            self.rpc_execution
                .as_ref()
                .map_or(0, |e| e.composed_peak_bytes),
        )
    }
    fn close(&mut self) -> Result<usize> {
        let mut waits = 0;
        if let Some(coordinates) = &mut self.submission.coordinate_execution {
            coordinates.finish(true)?;
            waits += 2;
        }
        if let Some(rpc) = &mut self.rpc_execution {
            waits += rpc.close_wait_count();
            rpc.close()?;
        }
        self.submission.disarm();
        Ok(waits)
    }
}

#[cfg(feature = "cuda")]
impl ReprojectExecution {
    pub(crate) fn context(&self) -> usize {
        self._prepared.context
    }

    pub(crate) const fn receipt(&self) -> &ComputeReceipt {
        &self.receipt
    }

    pub(crate) fn memory_json(&self) -> String {
        let (scratch, waits) = self.rpc_execution.as_ref().map_or((0, 0), |rpc| {
            (rpc.memory.peak, rpc.waits + rpc.close_wait_count())
        });
        serde_json::json!({"scratch_bytes":scratch,"wait_count":waits}).to_string()
    }

    pub(crate) fn query(&mut self) -> Result<bool> {
        if !self.sampler.query()? {
            return Ok(false);
        }
        match self.coordinate_execution.as_mut() {
            Some(execution) => execution.finish(false),
            None => Ok(true),
        }
    }

    pub(crate) fn wait(&mut self) -> Result<()> {
        self.sampler.wait()?;
        if let Some(execution) = self.coordinate_execution.as_mut() {
            execution.finish(true)?;
        }
        if let Some(execution) = self.rpc_execution.as_mut() {
            execution.wait()?;
        }
        Ok(())
    }

    pub(crate) fn close_current(&mut self) -> Result<()> {
        cuda::require_context(self.context())?;
        // The downstream sampler event proves all preceding grid and
        // coordinate work complete. Finalize the coordinate owner before
        // destroying that downstream event, retaining the prepared workspace
        // throughout the sequence.
        self.sampler.wait()?;
        if let Some(execution) = self.coordinate_execution.as_mut() {
            execution.finish(true)?;
        }
        if let Some(execution) = self.rpc_execution.as_mut() {
            execution.close()?;
        }
        self.sampler.close_current()
    }
}

#[cfg(feature = "cuda")]
unsafe fn rpc_warp_fields(
    z: *mut f64,
    status: *mut u8,
    coordinates: *const u8,
    count: usize,
    finish: u32,
    stream: usize,
) -> Result<()> {
    extern "C" {
        fn cugeo_raster_rpc_warp_fields_impl(
            z: *mut f64,
            status: *mut u8,
            coordinates: *const u8,
            count: usize,
            finish: u32,
            stream: usize,
        ) -> std::ffi::c_int;
    }
    cuda::check(
        cugeo_raster_rpc_warp_fields_impl(z, status, coordinates, count, finish, stream),
        "prepare RPC warp fields",
    )
}

#[cfg(feature = "cuda")]
impl Drop for ReprojectExecution {
    fn drop(&mut self) {
        let Ok(guard) = cuda::activate_context(self.context()) else {
            std::process::abort();
        };
        if self.close_current().is_err() || guard.restore().is_err() {
            std::process::abort();
        }
    }
}
