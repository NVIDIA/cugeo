// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl GeometryInner {
    fn close_current(&mut self) -> Result<()> {
        cuda::require_context(self.prepared.context)?;
        match self.state {
            GeometryState::Complete => return Ok(()),
            GeometryState::Ready => {}
            GeometryState::Pending | GeometryState::Sampling | GeometryState::Failed => {
                self.drain_dependencies_current()?;
            }
        }
        self.prepared.busy.set(false);
        self.state = GeometryState::Complete;
        Ok(())
    }

    fn drain_dependencies_current(&mut self) -> Result<()> {
        cuda::require_context(self.prepared.context)?;
        // Failed states may not have a recorded final event. Synchronizing the
        // retained execution stream is the authoritative bounded fallback.
        cuda::check(
            unsafe { cuda::synchronize(self.stream as *mut c_void) },
            "drain CUDA orthorectification geometry stream",
        )?;
        for execution in &mut self.coordinate_executions {
            if let Some(execution) = execution.as_mut() {
                execution.finish(true)?;
            }
            *execution = None;
        }
        if let Some(event) = self.event.as_mut() {
            event.close_current()?;
        }
        self.event.take();
        Ok(())
    }

    fn query(&mut self) -> Result<bool> {
        self.finish_geometry(false)
    }

    fn wait(&mut self) -> Result<()> {
        self.finish_geometry(true).map(|_| ())
    }

    fn result(&self) -> Result<&OrthorectifyCudaGeometryResult> {
        self.result.as_ref().ok_or_else(|| match self.state {
            GeometryState::Pending => {
                Error::InvalidArgument("orthorectification geometry result is not complete".into())
            }
            GeometryState::Failed => {
                Error::Cuda("orthorectification geometry execution failed".into())
            }
            _ => Error::Internal("completed orthorectification geometry has no result".into()),
        })
    }

    const fn tile(&self) -> OrthorectifyTile {
        self.tile
    }

    const fn scratch_layout(&self) -> OrthorectifyCudaScratchLayout {
        self.layout
    }

    fn finish_geometry(&mut self, wait: bool) -> Result<bool> {
        match self.state {
            GeometryState::Ready | GeometryState::Sampling | GeometryState::Complete => {
                return Ok(true)
            }
            GeometryState::Failed => {
                return Err(Error::Cuda(
                    "orthorectification geometry execution previously failed".into(),
                ))
            }
            GeometryState::Pending => {}
        }
        cuda::require_context(self.prepared.context)?;
        let event_result = {
            let event = self.event.as_mut().ok_or_else(|| {
                Error::Internal("pending CUDA geometry has no completion event".into())
            })?;
            if wait {
                event.wait().map(|()| true)
            } else {
                event.query()
            }
        };
        let complete = match event_result {
            Ok(complete) => complete,
            Err(error) => {
                self.fail_geometry();
                return Err(error);
            }
        };
        if !complete {
            return Ok(false);
        }

        for execution in &mut self.coordinate_executions {
            let Some(execution) = execution.as_mut() else {
                continue;
            };
            match execution.finish(false) {
                Ok(true) => {}
                Ok(false) => {
                    let error = Error::Internal(
                        "final geometry event completed before a same-stream cugeo-proj stage"
                            .into(),
                    );
                    self.fail_geometry();
                    return Err(error);
                }
                Err(error) => {
                    self.fail_geometry();
                    return Err(error);
                }
            }
        }
        self.coordinate_executions = [None, None];
        if let Some(event) = self.event.as_mut() {
            event.close_current()?;
        }
        self.event.take();

        let result = match self.read_result() {
            Ok(result) => result,
            Err(error) => {
                self.state = GeometryState::Failed;
                if cuda::check(
                    unsafe { cuda::synchronize(self.stream as *mut c_void) },
                    "drain failed geometry-result transfer",
                )
                .is_ok()
                {
                    self.prepared.busy.set(false);
                }
                return Err(error);
            }
        };
        self.result = Some(result);
        self.state = GeometryState::Ready;
        Ok(true)
    }

    fn read_result(&self) -> Result<OrthorectifyCudaGeometryResult> {
        let device = offset_const_pointer::<c_void>(self.scratch, self.layout.result_offset)?;
        let mut result = BoundsResult {
            abi_size: 0,
            flags: 0,
            valid_count: 0,
            min_x: f64::NAN,
            min_y: f64::NAN,
            max_x: f64::NAN,
            max_y: f64::NAN,
            invalid_count: 0,
            detailed_status_counts: [0; ORTHO_DETAIL_FAILURE_COUNT],
            reserved: 0,
        };
        cuda::check(
            unsafe {
                cudaMemcpyAsync(
                    ptr::from_mut(&mut result).cast(),
                    device,
                    self.layout.result_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.stream as *mut c_void,
                )
            },
            "read orthorectification geometry result",
        )?;
        cuda::check(
            unsafe { cuda::synchronize(self.stream as *mut c_void) },
            "complete orthorectification geometry result copy",
        )?;
        validate_bounds_result(
            result,
            self.layout.pixels,
            self.prepared.plan.options().source_width(),
            self.prepared.plan.options().source_height(),
            self.prepared.plan.options().image_sampling(),
            self.tile,
        )
    }

    fn fail_geometry(&mut self) -> bool {
        self.state = GeometryState::Failed;
        let Ok(guard) = cuda::activate_context(self.prepared.context) else {
            self.state = GeometryState::Failed;
            return false;
        };
        let drained = self.drain_dependencies_current();
        let restored = guard.restore();
        if restored.is_err() {
            std::process::abort();
        }
        if drained.is_ok() {
            self.prepared.busy.set(false);
            true
        } else {
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_sample(
        geometry: Rc<std::cell::RefCell<Self>>,
        io: OrthorectifyCudaSampleIo,
        source_origin: Option<(usize, usize)>,
        stream: usize,
    ) -> Result<OrthorectifyCudaExecution> {
        let mut value = geometry.try_borrow_mut().map_err(|_| {
            Error::InvalidArgument("orthorectification geometry is already borrowed".into())
        })?;
        if value.state != GeometryState::Ready {
            return Err(Error::InvalidArgument(
                "orthorectification geometry must complete before sampling".into(),
            ));
        }
        cuda::require_stream(value.prepared.context, stream)?;
        let result = *value.result()?;
        match result.source_window {
            Some(window) => {
                if source_origin != Some((window.x, window.y)) {
                    return Err(Error::InvalidArgument(
                        "CUDA source view must start at the exact geometry ROI origin".into(),
                    ));
                }
                if io.source_width < window.width || io.source_height < window.height {
                    return Err(Error::Buffer(
                        "CUDA source view does not cover the complete geometry ROI".into(),
                    ));
                }
            }
            None => {
                if source_origin.is_some() {
                    return Err(Error::InvalidArgument(
                        "empty CUDA geometry ROI requires no source origin".into(),
                    ));
                }
            }
        }
        if (io.destination_width, io.destination_height) != (value.tile.width, value.tile.height) {
            return Err(Error::InvalidArgument(
                "CUDA destination shape does not match the geometry tile".into(),
            ));
        }
        if io.status != value.public_status {
            return Err(Error::InvalidArgument(
                "CUDA sample status must be the geometry public-status allocation".into(),
            ));
        }
        if io.status_extent_bytes < value.layout.pixels
            || value.public_status_extent_bytes < value.layout.pixels
        {
            return Err(Error::Buffer(
                "CUDA sample status allocation is too small".into(),
            ));
        }

        let coordinate_bytes = value
            .layout
            .pixels
            .checked_mul(size_of::<f64>())
            .ok_or_else(|| Error::ResourceLimit("CUDA coordinate bytes overflow size_t".into()))?;
        let x = offset_const_pointer::<f64>(value.scratch, value.layout.x_offset)?;
        let y = offset_const_pointer::<f64>(value.scratch, value.layout.y_offset)?;
        let binding = Rc::new(cuda::StreamBinding::new(value.prepared.context, stream)?);
        let submission = binding.submission()?;
        let stream = binding.raw();
        value.stream = stream;
        value.stream_binding = Rc::clone(&binding);
        let mut result_event = Event::new(value.prepared.context)?;
        let sampler = unsafe {
            value.prepared.sampler.enqueue_coordinate_map_roi(
                io.source,
                io.source_extent_bytes,
                io.source_width,
                io.source_height,
                io.source_row_stride,
                io.source_pixel_stride,
                io.source_band_stride,
                io.destination,
                io.destination_extent_bytes,
                io.destination_width,
                io.destination_height,
                io.destination_row_stride,
                io.destination_pixel_stride,
                io.destination_band_stride,
                io.source_validity,
                io.source_validity_extent_bytes,
                io.destination_validity,
                io.destination_validity_extent_bytes,
                io.status,
                io.status_extent_bytes,
                (value.tile.x, value.tile.y),
                source_origin,
                stream,
                cuda::SourcePixelMap {
                    completion_event: 0,
                    x,
                    x_extent: coordinate_bytes,
                    y,
                    y_extent: coordinate_bytes,
                    status: value.public_status,
                    status_extent: value.layout.pixels,
                },
            )
        };
        let mut sampler = match sampler {
            Ok(sampler) => sampler,
            Err(error) => {
                // The sampler validates before launch, but its final event record
                // can still fail after work was queued. Drain this stream before
                // allowing caller-owned geometry or raster storage to be reused.
                if cuda::check(
                    unsafe { cuda::synchronize(stream as *mut c_void) },
                    "drain failed CUDA image-sampler submission",
                )
                .is_err()
                {
                    value.state = GeometryState::Failed;
                }
                return Err(error);
            }
        };
        let device_result =
            offset_pointer::<SampleStatusResult>(value.scratch, value.layout.result_offset)?;
        let reduction = offset_pointer::<c_void>(value.scratch, value.layout.reduction_offset)?;
        let params = SampleStatusParams {
            abi_size: size_of::<SampleStatusParams>() as u32,
            flags: 0,
            status: io.status,
            status_extent_bytes: io.status_extent_bytes,
            count: value.layout.pixels,
            scratch: reduction,
            scratch_bytes: value.layout.reduction_bytes,
            result: device_result,
            result_extent_bytes: value.layout.result_bytes,
        };
        let reduction_submission = cuda::check(
            unsafe { cugeo_raster_ortho_cuda_reduce_sample_status(&params, stream) },
            "enqueue final orthorectification status reduction",
        )
        .and_then(|()| result_event.record(stream));
        if let Err(error) = reduction_submission {
            let drained = sampler.wait().and_then(|()| {
                cuda::check(
                    unsafe { cuda::synchronize(stream as *mut c_void) },
                    "drain failed final orthorectification reduction",
                )
            });
            value.state = GeometryState::Failed;
            if drained.is_ok() {
                value.prepared.busy.set(false);
            } else {
                // This error return has no execution slot in which to retain
                // the submitted sampler. Fail-stop rather than end the raster
                // and geometry borrows without a completion proof.
                std::process::abort();
            }
            return Err(error);
        }
        value.state = GeometryState::Sampling;
        drop(value);
        let compute_receipt = sampler.receipt().clone();
        let execution = OrthorectifyCudaExecution {
            sampler: Some(sampler),
            result_event: Some(result_event),
            sample_result: None,
            geometry: Some(geometry),
            result: None,
            compute_receipt,
            complete: false,
        };
        submission.finish()?;
        Ok(execution)
    }
}

impl OrthorectifyCudaGeometry {
    pub(crate) fn source_pixel_map(&self) -> Result<cuda::SourcePixelMap> {
        let value = self
            .inner
            .try_borrow()
            .map_err(|_| Error::InvalidArgument("CUDA geometry is already borrowed".into()))?;
        value.result()?;
        let bytes = value
            .layout
            .pixels
            .checked_mul(8)
            .ok_or_else(|| Error::ResourceLimit("file map extent overflows".into()))?;
        Ok(cuda::SourcePixelMap {
            completion_event: 0,
            x: offset_const_pointer(value.scratch, value.layout.x_offset)?,
            x_extent: bytes,
            y: offset_const_pointer(value.scratch, value.layout.y_offset)?,
            y_extent: bytes,
            status: value.public_status,
            status_extent: value.layout.pixels,
        })
    }

    pub(crate) fn context(&self) -> Result<usize> {
        self.inner
            .try_borrow()
            .map_err(|_| Error::InvalidArgument("CUDA geometry is already borrowed".into()))
            .map(|inner| inner.prepared.context)
    }

    pub(crate) fn close_current(&mut self) -> Result<()> {
        // A live sampler owns another Rc and is responsible for the common
        // geometry state. Closing this public alias must only release its own
        // wrapper in that case.
        if Rc::strong_count(&self.inner) != 1 {
            return Ok(());
        }
        self.inner
            .try_borrow_mut()
            .map_err(|_| Error::InvalidArgument("CUDA geometry is already borrowed".into()))?
            .close_current()
    }

    /// Return `true` once geometry and its exact source-window result are ready.
    pub fn query(&self) -> Result<bool> {
        self.inner
            .try_borrow_mut()
            .map_err(|_| Error::InvalidArgument("CUDA geometry is already borrowed".into()))?
            .query()
    }

    /// Wait for only this geometry sequence and materialize its exact result.
    pub fn wait(&self) -> Result<()> {
        self.inner
            .try_borrow_mut()
            .map_err(|_| Error::InvalidArgument("CUDA geometry is already borrowed".into()))?
            .wait()
    }

    /// Copy the completed host result. Call `query` or `wait` first.
    pub fn result(&self) -> Result<OrthorectifyCudaGeometryResult> {
        self.inner
            .try_borrow()
            .map_err(|_| Error::InvalidArgument("CUDA geometry is already borrowed".into()))?
            .result()
            .copied()
    }

    /// Return the host-compatible geometry receipt after completion.
    pub fn receipt(&self) -> Result<OrthorectifyGeometryReceipt> {
        self.result().map(|result| result.receipt())
    }

    pub fn tile(&self) -> OrthorectifyTile {
        self.inner.borrow().tile()
    }

    pub fn scratch_layout(&self) -> OrthorectifyCudaScratchLayout {
        self.inner.borrow().scratch_layout()
    }

    /// Enqueue final ROI-local sampling on the selected stream, including defaults.
    ///
    /// Geometry must already be complete. The exact origin from `result()` is
    /// mandatory for a nonempty ROI; an empty result requires `None` and the
    /// null/zero source form documented by [`OrthorectifyCudaSampleIo::from_raw`].
    pub fn sample(
        &self,
        io: OrthorectifyCudaSampleIo,
        source_origin: Option<(usize, usize)>,
        stream: usize,
    ) -> Result<OrthorectifyCudaExecution> {
        GeometryInner::enqueue_sample(Rc::clone(&self.inner), io, source_origin, stream)
    }
}

impl Drop for GeometryInner {
    fn drop(&mut self) {
        if self.state == GeometryState::Complete {
            return;
        }
        let Ok(guard) = cuda::activate_context(self.prepared.context) else {
            std::process::abort();
        };
        if self.close_current().is_err() || guard.restore().is_err() {
            std::process::abort();
        }
    }
}
