// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl NvTiffPrepared {
    /// Bind native source metadata and `stream` to the context default pool.
    /// One execution per binding borrows a reusable slot through completion.
    /// Deflate bitstream corruption may return success with undefined pixels;
    /// this backend does not verify compressed tile integrity.
    ///
    /// # Safety
    /// `stream` must be a valid stream in the current CUDA context
    /// and must remain valid until this object is dropped.
    pub unsafe fn new(path: &str, stream: usize) -> Result<Self> {
        Self::new_inner(path, stream, None, None, None)
    }

    /// Bind a source to an explicit one-slot pool with exact requested-byte caps.
    /// Native state grows on first execution. CUDA may reserve backing memory
    /// at a coarser granularity; both views are reported independently.
    ///
    /// # Safety
    /// `stream` must be a valid stream in the current CUDA context
    /// and must remain valid until this object is dropped.
    pub unsafe fn new_bounded(
        path: &str,
        stream: usize,
        device_capacity: usize,
        pinned_capacity: usize,
        allocation_record_capacity: usize,
    ) -> Result<Self> {
        if device_capacity == 0 || pinned_capacity == 0 || allocation_record_capacity == 0 {
            return Err(Error::InvalidArgument(
                "bounded nvTIFF capacities and allocation-record count must be nonzero".into(),
            ));
        }
        Self::new_inner(
            path,
            stream,
            Some((device_capacity, pinned_capacity, allocation_record_capacity)),
            None,
            None,
        )
    }

    /// Benchmark-only preparation from an already parsed native dataset.
    ///
    /// Reuses native metadata; SDK slot preparation belongs to enqueue.
    #[cfg(all(test, feature = "nvimagecodec"))]
    pub(crate) unsafe fn new_bounded_from_dataset(
        path: &str,
        stream: usize,
        device_capacity: usize,
        pinned_capacity: usize,
        allocation_record_capacity: usize,
        native_dataset: Arc<Dataset>,
    ) -> Result<Self> {
        if device_capacity == 0 || pinned_capacity == 0 || allocation_record_capacity == 0 {
            return Err(Error::InvalidArgument(
                "bounded nvTIFF capacities and allocation-record count must be nonzero".into(),
            ));
        }
        if native_dataset.path() != Path::new(path) {
            return Err(Error::InvalidArgument(
                "preparsed nvTIFF dataset path does not match codec path".into(),
            ));
        }
        Self::new_inner(
            path,
            stream,
            Some((device_capacity, pinned_capacity, allocation_record_capacity)),
            None,
            Some(native_dataset),
        )
    }

    /// Prepare nvTIFF with retained generic device and pinned-host resources.
    /// Their context and device must match the caller's current CUDA context
    /// and device. SDK work and allocator callbacks use a decoder-owned
    /// stream. Decode submission orders decode work after prior
    /// caller work and before subsequent caller work.
    ///
    /// # Safety
    /// The stream must remain valid until prepared close and completion of
    /// every execution; the CUDA context must outlive all native owners.
    /// Resource callbacks must satisfy their creation contract and may be
    /// invoked by nvTIFF until all retained owners close.
    /// Each returned decode retains both resource owners independently and may
    /// outlive this prepared owner.
    /// The pair resolves an existing pool or creates one shared slot. Configure
    /// a larger pool before binding its resources when concurrent slots are needed.
    pub unsafe fn new_resources(
        path: &str,
        stream: usize,
        device_resource: MemoryResource,
        pinned_resource: MemoryResource,
    ) -> Result<Self> {
        Self::new_inner(
            path,
            stream,
            None,
            Some((device_resource, pinned_resource)),
            None,
        )
    }

    unsafe fn new_inner(
        path: &str,
        stream: usize,
        capacities: Option<(usize, usize, usize)>,
        external_resources: Option<(MemoryResource, MemoryResource)>,
        native_dataset: Option<Arc<Dataset>>,
    ) -> Result<Self> {
        let native_dataset = match native_dataset {
            Some(dataset) => dataset,
            None => Arc::new(Dataset::open(path)?),
        };
        validate_qualified_nvtiff_dataset(native_dataset.info())?;
        let source = NvTiffSourceView::image(native_dataset, 0)?;
        Self::new_source(source, stream, capacities, external_resources)
    }

    /// Binds the retained selected image or one resolved external byte-mask source.
    /// `mask_band` is zero-based in `image_index`; omission selects image pixels.
    /// Native source facts select storage and physical IFD. Resource owners, source
    /// and sidecars stay retained through decoder destruction and failure draining.
    /// Preparation acquires no decoder slot; actual decode borrows the shared pool.
    /// Invalid selection, unqualified profile and resource failures remain distinct.
    ///
    /// # Safety
    /// The current CUDA context and caller stream outlive every execution. Supplied
    /// resource callbacks satisfy their creation contract through all retained owners.
    pub unsafe fn from_dataset(
        dataset: Arc<Dataset>,
        image_index: usize,
        mask_band: Option<usize>,
        stream: usize,
        resources: Option<(MemoryResource, MemoryResource)>,
    ) -> Result<Self> {
        dataset.image_info(image_index)?;
        let source = match mask_band {
            None => NvTiffSourceView::image(dataset, image_index)?,
            Some(band) => {
                let facts = *dataset
                    .as_raster_source()
                    .mask_sources(image_index)?
                    .get(band)
                    .ok_or_else(|| {
                        Error::InvalidArgument("mask source band is unavailable".into())
                    })?;
                NvTiffSourceView::mask(dataset, facts)?
            }
        };
        let prepared = Self::new_source(source, stream, None, resources)?;
        crate::cuda::require_stream(prepared.context, stream)?;
        Ok(prepared)
    }

    pub(crate) fn source_info(&self) -> Result<&ImageInfo> {
        self.source.info()
    }

    pub(crate) unsafe fn new_source(
        source: NvTiffSourceView,
        stream: usize,
        capacities: Option<(usize, usize, usize)>,
        external_resources: Option<(MemoryResource, MemoryResource)>,
    ) -> Result<Self> {
        validate_qualified_nvtiff_source(&source)?;
        // Keep the native parser/read plan authoritative. An unsupported file
        // must be rejected without requiring a CUDA context, inspecting caller
        // resources, or entering the foreign nvTIFF API.
        let scalar_record_bytes = scalar_record_bytes()?;
        let resource_key = external_resources.as_ref().map(resource_key);
        let pool = match (capacities, external_resources) {
            (_, Some(resources)) => NvTiffPool::resources(resources)?,
            (Some(capacities), None) => NvTiffPool::bounded(capacities)?,
            (None, None) => NvTiffPool::default_pool()?,
        };
        let context = pool.0.identity.context();
        pool.require_accepting()?;
        Ok(Self {
            context,
            stream,
            source,
            pool: Some(pool),
            resource_key,
            scalar_record_bytes,
            in_flight: Arc::new(crate::cuda::OneInFlight::new()),
        })
    }
}

impl NvTiffSlot {
    unsafe fn create(
        binding: &NvTiffPrepared,
        policy: &SlotPolicy,
        stream: usize,
        raw_status: &mut c_int,
    ) -> Result<Self> {
        let source = binding.source.clone();
        let context = binding.context;
        let path = source.storage()?.nvtiff_file_path()?;
        let capacities = policy.capacities;
        let external_resources = policy.resources.clone();
        let base = source.info()?;
        let native_sample_formats = native_sample_formats(base)?;
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; 512];
        let status = if let Some((device_resource, pinned_resource)) = &external_resources {
            cugeo_raster_nvtiff_prepare_resources_impl(
                path.as_ptr().cast(),
                stream,
                source.ifd_offset()?,
                base.width(),
                base.height(),
                base.bands(),
                base.bits_per_sample().as_ptr(),
                native_sample_formats.as_ptr(),
                u32::from(base.raw_planar_configuration()),
                u32::from(base.raw_compression()),
                u32::from(base.raw_photometric()),
                device_resource.native_handle(),
                pinned_resource.native_handle(),
                &mut handle,
                error.as_mut_ptr(),
                error.len(),
                raw_status,
            )
        } else {
            let (device_capacity, pinned_capacity, record_capacity) =
                capacities.unwrap_or((0, 0, 0));
            cugeo_raster_nvtiff_prepare_bounded_impl(
                path.as_ptr().cast(),
                stream,
                source.ifd_offset()?,
                base.width(),
                base.height(),
                base.bands(),
                base.bits_per_sample().as_ptr(),
                native_sample_formats.as_ptr(),
                u32::from(base.raw_planar_configuration()),
                u32::from(base.raw_compression()),
                u32::from(base.raw_photometric()),
                device_capacity,
                pinned_capacity,
                record_capacity,
                &mut handle,
                error.as_mut_ptr(),
                error.len(),
                raw_status,
            )
        };
        check_nvtiff_status(status, &error, "prepare nvTIFF decoder")?;
        crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        let allocator_at_prepare = if capacities.is_some() || external_resources.is_some() {
            let stats = match prepared_allocator_stats(handle) {
                Ok(stats) => stats,
                Err(error) => {
                    cugeo_raster_nvtiff_prepared_release_impl(handle);
                    return Err(error);
                }
            };
            if stats.bounded != 1 || stats.context != context as u64 || stats.stream <= 2 {
                cugeo_raster_nvtiff_prepared_release_impl(handle);
                return Err(Error::Internal(
                    "bounded nvTIFF allocator identity does not match preparation".into(),
                ));
            }
            Some(stats)
        } else {
            None
        };
        Ok(Self {
            handle,
            context,
            stream,
            source,
            allocator_at_prepare,
            external_resources,
        })
    }
}

impl NvTiffPrepared {
    pub(crate) fn supports_batch(&self) -> bool {
        self.pool.as_ref().is_some_and(|pool| {
            pool.0
                .policies
                .iter()
                .all(|policy| policy.capacities.is_some() || policy.resources.is_some())
        })
    }

    pub(crate) fn decoder_slots(&self) -> usize {
        self.pool.as_ref().map_or(0, |pool| pool.0.policies.len())
    }

    /// Borrow a reusable slot, reopen/validate the source and enqueue decode.
    ///
    /// # Safety
    /// The destination must be valid on the preparation CUDA context and
    /// remain alive until the returned execution is released. The caller's
    /// stream must remain valid until completion and prepared close. A decode
    /// retains generic memory-resource owners, when configured.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue(
        &self,
        source_window: Option<[usize; 4]>,
        destination: *mut c_void,
        destination_extent: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        dtype: u32,
        stream: usize,
    ) -> Result<NvTiffDecode> {
        validate_scalar_request(
            self.source.info()?,
            source_window,
            destination,
            destination_extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
        )?;
        let admitted_record_bytes = self.scalar_record_bytes;
        let lease = self
            .pool
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("nvTIFF binding is closed".into()))?
            .acquire(self, None, destination_extent, stream, &mut 0)?;
        let slot = lease.slot.as_ref().unwrap();
        let [source_x, source_y, source_width, source_height] =
            source_window.unwrap_or([0, 0, 0, 0]);
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; 512];
        with_resource_failures(slot.external_resources.as_ref(), || {
            let status = cugeo_raster_nvtiff_prepared_decode_impl(
                slot.handle,
                source_x,
                source_y,
                source_width,
                source_height,
                destination,
                destination_extent,
                width,
                height,
                bands,
                row_stride,
                pixel_stride,
                band_stride,
                dtype,
                admitted_record_bytes,
                &mut handle,
                error.as_mut_ptr(),
                error.len(),
            );
            if status != 0
                && !matches!(
                    status,
                    NVTIFF_ALLOCATOR_GENERATION_EXHAUSTED | NVTIFF_ALLOCATOR_GENERATION_MISMATCH
                )
                && slot.allocator_at_prepare.is_some()
                && prepared_allocator_stats(slot.handle).is_ok_and(|stats| {
                    stats.device.epoch_failures != 0 || stats.pinned.epoch_failures != 0
                })
            {
                return Err(Error::ResourceLimit(
                    CStr::from_ptr(error.as_ptr())
                        .to_string_lossy()
                        .into_owned(),
                ));
            }
            check_nvtiff_status(status, &error, "prepared nvTIFF decode")
        })?;
        crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        Ok(NvTiffDecode {
            handle,
            creator_pid: std::process::id(),
            context: self.context,
            source_window,
            setup_reused: lease.reused,
            external_resources: slot.external_resources.clone(),
            _source: slot.source.clone(),
            pool_lease: Some(lease),
        })
    }

    /// Fallibly release this prepared decoder under its captured CUDA context.
    /// Activation or cleanup failure leaves the handle intact for retry;
    /// failure to restore the caller's prior context terminates the process.
    pub fn close(&mut self) -> Result<()> {
        if self.pool.is_none() {
            return Ok(());
        }
        let pool = self.pool.as_ref().unwrap();
        pool.require_process()?;
        let guard = crate::cuda::activate_context(self.context)?;
        pool.require_current()?;
        self.pool = None;
        guard.restore()
    }

    /// Submit one true nvTIFF multi-region decode over the native base IFD.
    ///
    /// Every request must qualify together and exactly one upstream
    /// support probe and decode call are made. The returned execution owns all
    /// destination borrows and native metadata until fallible completion.
    ///
    /// # Safety
    /// Every CUDA view must describe an exclusively writable allocation in the
    /// preparation context. Allocations must remain alive until execution
    /// close; the caller stream until completion and prepared close.
    pub(crate) unsafe fn enqueue_batch<'a>(
        &self,
        requests: Vec<NvTiffBatchRequest<'a>>,
    ) -> Result<NvTiffBatchExecution<'a>> {
        self.enqueue_batch_reserved(requests, 0, 0, None)
            .map_err(|failure| failure.source)
    }

    unsafe fn enqueue_batch_reserved<'a>(
        &self,
        mut requests: Vec<NvTiffBatchRequest<'a>>,
        plan_construction_time_ns: u64,
        backend_prepare_time_ns: u64,
        claim: Option<DeviceReadPoolSlotLease>,
    ) -> std::result::Result<NvTiffBatchExecution<'a>, NvTiffSubmissionError> {
        let started = Instant::now();
        if !self.supports_batch() {
            return Err(Error::InvalidArgument(
                "nvTIFF batch requires a bounded allocator pool".into(),
            )
            .into());
        }
        if self.source.is_mask() || self.source.image_index() != 0 {
            return Err(
                Error::Unsupported("nvTIFF batch requires the root base image".into()).into(),
            );
        }
        self.pool
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("nvTIFF binding is closed".into()))?
            .require_current()?;
        let base = self.source.dataset.info().image(0).ok_or_else(|| {
            Error::Unsupported("nvTIFF batch requires a native TIFF base image".into())
        })?;
        validate_batch_base(base)?;
        if requests.is_empty() {
            return Err(Error::InvalidArgument(
                "nvTIFF batch request array must be non-empty".into(),
            )
            .into());
        }
        let request_count = u32::try_from(requests.len()).map_err(|_| {
            Error::InvalidArgument("nvTIFF batch request count exceeds uint32_t".into())
        })?;

        let mut request_ids = HashSet::new();
        request_ids.try_reserve(requests.len()).map_err(|_| {
            Error::ResourceLimit("nvTIFF batch request-id table is too large".into())
        })?;
        let mut native_requests = Vec::new();
        native_requests
            .try_reserve_exact(requests.len())
            .map_err(|_| {
                Error::ResourceLimit("nvTIFF batch descriptor array is too large".into())
            })?;
        let mut results = Vec::new();
        results
            .try_reserve_exact(requests.len())
            .map_err(|_| Error::ResourceLimit("nvTIFF batch result array is too large".into()))?;
        let mut decoded_output_bytes = 0_usize;
        let mut addressed_output_bytes = 0_usize;
        let mut caller_output_capacity_bytes = 0_usize;

        for (index, request) in requests.iter_mut().enumerate() {
            if !request_ids.insert(request.request_id) {
                return Err(Error::InvalidArgument(format!(
                    "nvTIFF batch request {index} duplicates request id {}",
                    request.request_id
                ))
                .into());
            }
            let native = validate_batch_request(base, request, index)?;
            let required = required_extent_bytes(
                native.width,
                native.height,
                native.bands,
                native.row_stride,
                native.pixel_stride,
                native.band_stride,
                request.destination.dtype(),
            )?;
            let start = native.destination as usize;
            let _ = start.checked_add(required).ok_or_else(|| {
                Error::Buffer(format!(
                    "nvTIFF batch request {index} destination range overflows"
                ))
            })?;
            addressed_output_bytes =
                addressed_output_bytes
                    .checked_add(required)
                    .ok_or_else(|| {
                        Error::ResourceLimit(
                            "nvTIFF batch addressed output byte sum overflows".into(),
                        )
                    })?;
            caller_output_capacity_bytes = caller_output_capacity_bytes
                .checked_add(native.destination_extent)
                .ok_or_else(|| {
                    Error::ResourceLimit("nvTIFF batch caller output capacity sum overflows".into())
                })?;
            crate::layout_cuda::validate_device_span(
                native.destination.cast(),
                native.destination_extent,
                self.context,
                &format!("nvTIFF batch destination {index}"),
            )?;
            let output_bytes = native
                .width
                .checked_mul(native.height)
                .and_then(|value| value.checked_mul(native.bands))
                .and_then(|value| value.checked_mul(request.destination.dtype().size()))
                .ok_or_else(|| {
                    Error::ResourceLimit(format!(
                        "nvTIFF batch request {index} logical output bytes overflow"
                    ))
                })?;
            decoded_output_bytes =
                decoded_output_bytes
                    .checked_add(output_bytes)
                    .ok_or_else(|| {
                        Error::ResourceLimit("nvTIFF batch output byte sum overflows".into())
                    })?;
            results.push(NvTiffBatchResult {
                request_id: request.request_id,
                request_index: index,
                window: request.window,
                status: NvTiffBatchRequestStatus::Submitted,
                output_bytes,
                raw_backend_status: None,
            });
            native_requests.push(native);
        }

        let pool = self
            .pool
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("nvTIFF binding is closed".into()))?;
        let mut raw_status = 0;
        let lease = pool
            .acquire(
                self,
                claim,
                caller_output_capacity_bytes,
                self.stream,
                &mut raw_status,
            )
            .map_err(|source| NvTiffSubmissionError {
                source,
                raw_status: (raw_status != 0).then_some(raw_status),
            })?;
        let slot = lease.slot.as_ref().unwrap();
        let allocator_at_prepare = slot.allocator_at_prepare.ok_or_else(|| {
            Error::InvalidArgument("nvTIFF batch slot has no bounded allocator snapshot".into())
        })?;
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; 512];
        let status = cugeo_raster_nvtiff_prepared_decode_batch_impl(
            slot.handle,
            native_requests.as_ptr(),
            request_count,
            &mut handle,
            &mut raw_status,
            error.as_mut_ptr(),
            error.len(),
        );
        let allocator_rejected = status != 0
            && prepared_allocator_stats(slot.handle).is_ok_and(|stats| {
                stats.device.epoch_failures != 0 || stats.pinned.epoch_failures != 0
            });
        batch_submission_result(status, raw_status, allocator_rejected, &error)?;
        crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        // Establish the native lifetime owner immediately. From here onward,
        // every diagnostic failure must close this decode before the borrowed
        // request destinations can leave scope; no public failure variant can
        // return the live execution to the caller.
        let external_resources = slot.external_resources.clone();
        let mut decode = NvTiffDecode {
            handle,
            creator_pid: std::process::id(),
            context: self.context,
            source_window: None,
            setup_reused: lease.reused,
            external_resources: external_resources.clone(),
            _source: slot.source.clone(),
            pool_lease: Some(lease),
        };
        let allocator_at_submission = match decode_allocator_stats(decode.handle) {
            Ok(stats) => stats,
            Err(error) => {
                if decode.close().is_err() {
                    std::process::abort();
                }
                return Err(error.into());
            }
        };
        if allocator_at_submission.generation == 0
            || allocator_at_submission.active_generation != allocator_at_submission.generation
            || allocator_at_submission.completion_snapshot != 0
        {
            if decode.close().is_err() {
                std::process::abort();
            }
            return Err(Error::Internal(
                "nvTIFF allocator submission generation is not active".into(),
            )
            .into());
        }
        let submission_ns = started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        Ok(NvTiffBatchExecution {
            decode,
            requests,
            native_dataset: Arc::clone(&self.source.dataset),
            external_resources,
            external_resource_snapshot: ExternalResourceSnapshot::default(),
            submitted_at: started,
            receipt: NvTiffBatchReceipt {
                native_image_index: 0,
                native_ifd_offset: base.ifd_offset(),
                native_metadata_authoritative: true,
                storage: "nvtiff-file-io",
                container_parser: "native-tiff-metadata+nvtiff-validation",
                codec_backend: "nvtiff-multi-region",
                output_residency: Residency::CudaDevice,
                output_layout_detail: "pitched-bip",
                conversion_bytes: 0,
                fallback: None,
                context: self.context,
                stream: self.stream,
                support_probe_calls: 1,
                decode_calls: 1,
                subbatch_count: 1,
                decoded_output_bytes,
                addressed_output_bytes,
                caller_output_capacity_bytes,
                caller_output_allocation_calls: 0,
                plan_construction_time_ns,
                backend_prepare_time_ns,
                support_probe_time_ns: None,
                device_execution_time_ns: None,
                enqueue_to_wait_time_ns: None,
                h2d_bytes: None,
                d2h_bytes: None,
                d2d_bytes: None,
                storage_read_bytes: None,
                host_submission_time_ns: submission_ns,
                device_complete: false,
                allocator: NvTiffAllocatorReceipt::from_snapshots(
                    allocator_at_prepare,
                    allocator_at_submission,
                ),
                results,
            },
        })
    }
}
