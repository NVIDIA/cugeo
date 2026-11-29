// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(dead_code)]
impl NvImageCodecPrepared {
    /// Prepare the crate-private exact-native nvImageCodec TIFF batch path.
    /// Only one batch may be in flight from this owner at a time.
    ///
    /// # Safety
    /// `stream` must be valid in the current CUDA context and remain valid until
    /// this object is dropped. Default tokens use an ordered managed stream.
    pub(crate) unsafe fn new(path: &str, stream: usize) -> Result<Self> {
        Self::new_inner(path, stream, None)
    }

    /// Benchmark-only preparation from an already parsed native TIFF owner.
    /// Production callers continue to use [`Self::new`].
    #[cfg(test)]
    pub(crate) unsafe fn new_from_dataset(
        path: &str,
        stream: usize,
        native_dataset: Arc<Dataset>,
    ) -> Result<Self> {
        Self::new_inner(path, stream, Some(native_dataset))
    }

    unsafe fn new_inner(
        path: &str,
        stream: usize,
        native_dataset: Option<Arc<Dataset>>,
    ) -> Result<Self> {
        let plan_started = Instant::now();
        let native_dataset = match native_dataset {
            Some(native_dataset) => native_dataset,
            None => Arc::new(Dataset::open(path)?),
        };
        let context = current_context()?;
        let binding = Arc::new(crate::cuda::StreamBinding::new(context, stream)?);
        let submission = binding.submission()?;
        let stream = binding.raw();
        if native_dataset.path() != Path::new(path) {
            return Err(Error::InvalidArgument(
                "preparsed nvImageCodec dataset path does not match codec path".into(),
            ));
        }
        let base = native_dataset.info().image(0).ok_or_else(|| {
            Error::Unsupported("nvImageCodec batch requires a native TIFF base image".into())
        })?;
        validate_batch_base(base)?;
        let plan_construction_time_ns =
            plan_started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        let backend_started = Instant::now();
        let path = CString::new(path)
            .map_err(|_| Error::InvalidArgument("dataset path contains NUL".into()))?;
        let extension_path = CString::new(concat!(
            env!("CUGEO_RASTER_NVIMAGECODEC_ROOT"),
            "/extensions"
        ))
        .expect("installed nvImageCodec extension path is static ASCII");
        let mut handle = std::ptr::null_mut();
        let mut raw_identity = NativeModuleIdentity {
            runtime_version: 0,
            extension_version: 0,
            extension_api_version: 0,
            canonical_path: [0; 4096],
            sha256: [0; 32],
        };
        let mut error = [0 as c_char; 512];
        let status = cugeo_raster_nvimagecodec_prepare_impl(
            path.as_ptr(),
            extension_path.as_ptr(),
            stream,
            base.width(),
            base.height(),
            base.bands(),
            &mut handle,
            &mut raw_identity,
            error.as_mut_ptr(),
            error.len(),
        );
        check_status(status, &error, "prepare nvImageCodec batch decoder")?;
        crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        let canonical_path = CStr::from_ptr(raw_identity.canonical_path.as_ptr())
            .to_str()
            .map_err(|_| {
                cugeo_raster_nvimagecodec_prepared_release_impl(handle);
                Error::Internal(
                    "nvImageCodec exact extension canonical path is not valid UTF-8".into(),
                )
            })?
            .to_owned();
        if canonical_path.is_empty()
            || raw_identity.runtime_version == 0
            || raw_identity.extension_version == 0
            || raw_identity.extension_api_version == 0
        {
            cugeo_raster_nvimagecodec_prepared_release_impl(handle);
            return Err(Error::Internal(
                "nvImageCodec preparation omitted exact extension identity".into(),
            ));
        }
        let module_identity = NvImageCodecModuleIdentity {
            runtime_version: raw_identity.runtime_version,
            extension_version: raw_identity.extension_version,
            extension_api_version: raw_identity.extension_api_version,
            canonical_path,
            sha256: hex_digest(&raw_identity.sha256),
        };
        let backend_prepare_time_ns = backend_started
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;
        let prepared = Self {
            stream_binding: Arc::clone(&binding),
            handle,
            context,
            stream,
            native_dataset,
            module_identity,
            plan_construction_time_ns,
            backend_prepare_time_ns,
        };
        submission.finish()?;
        Ok(prepared)
    }

    /// Submit the entire request array through one support probe and one
    /// decode call. Qualification is all-or-nothing and there is no fallback,
    /// split, or conversion path.
    ///
    /// # Safety
    /// Every destination must be exclusively writable device memory in the
    /// preparation context. Destinations and the stream must remain valid
    /// until the returned execution is successfully closed or dropped.
    pub(crate) unsafe fn enqueue_batch<'a>(
        &'a self,
        mut requests: Vec<NvImageCodecBatchRequest<'a>>,
    ) -> std::result::Result<NvImageCodecBatchDecode<'a>, NvImageCodecBatchSubmissionError> {
        let started = Instant::now();
        crate::cuda::require_context(self.context)?;
        let base = self.native_dataset.info().image(0).ok_or_else(|| {
            Error::Unsupported("nvImageCodec batch requires a native TIFF base image".into())
        })?;
        validate_batch_base(base)?;
        if requests.is_empty() {
            return Err(Error::InvalidArgument(
                "nvImageCodec batch request array must be non-empty".into(),
            )
            .into());
        }
        if requests.len() > c_int::MAX as usize {
            return Err(Error::InvalidArgument(
                "nvImageCodec batch request count exceeds int32_t".into(),
            )
            .into());
        }
        let request_count = u32::try_from(requests.len()).map_err(|_| {
            Error::InvalidArgument("nvImageCodec batch request count exceeds uint32_t".into())
        })?;

        let mut request_ids = HashSet::new();
        request_ids.try_reserve(requests.len()).map_err(|_| {
            Error::ResourceLimit("nvImageCodec batch request-id table is too large".into())
        })?;
        let mut native_requests = Vec::new();
        native_requests
            .try_reserve_exact(requests.len())
            .map_err(|_| {
                Error::ResourceLimit("nvImageCodec batch descriptor array is too large".into())
            })?;
        let mut results = Vec::new();
        results.try_reserve_exact(requests.len()).map_err(|_| {
            Error::ResourceLimit("nvImageCodec batch result array is too large".into())
        })?;
        let mut logical_output_bytes = 0_usize;
        let mut addressed_output_bytes = 0_usize;
        let mut caller_output_capacity_bytes = 0_usize;

        for (index, request) in requests.iter_mut().enumerate() {
            if !request_ids.insert(request.request_id) {
                return Err(Error::InvalidArgument(format!(
                    "nvImageCodec batch request {index} duplicates request id {}",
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
                DataType::U16,
            )?;
            let start = native.destination as usize;
            let _ = start.checked_add(required).ok_or_else(|| {
                Error::Buffer(format!(
                    "nvImageCodec batch request {index} destination range overflows"
                ))
            })?;
            addressed_output_bytes =
                addressed_output_bytes
                    .checked_add(required)
                    .ok_or_else(|| {
                        Error::ResourceLimit(
                            "nvImageCodec batch addressed output byte sum overflows".into(),
                        )
                    })?;
            caller_output_capacity_bytes = caller_output_capacity_bytes
                .checked_add(native.destination_extent)
                .ok_or_else(|| {
                    Error::ResourceLimit(
                        "nvImageCodec batch caller output capacity sum overflows".into(),
                    )
                })?;
            crate::layout_cuda::validate_device_span(
                native.destination.cast(),
                native.destination_extent,
                self.context,
                &format!("nvImageCodec batch destination {index}"),
            )?;
            let output_bytes = native
                .width
                .checked_mul(native.height)
                .and_then(|value| value.checked_mul(6))
                .ok_or_else(|| {
                    Error::ResourceLimit(format!(
                        "nvImageCodec batch request {index} logical output bytes overflow"
                    ))
                })?;
            logical_output_bytes =
                logical_output_bytes
                    .checked_add(output_bytes)
                    .ok_or_else(|| {
                        Error::ResourceLimit("nvImageCodec batch output byte sum overflows".into())
                    })?;
            results.push(NvImageCodecBatchResult {
                request_id: request.request_id,
                request_index: u64::try_from(index).map_err(|_| {
                    Error::InvalidArgument(
                        "nvImageCodec batch request index exceeds uint64_t".into(),
                    )
                })?,
                window: request.window,
                status: NvImageCodecBatchRequestStatus::Submitted,
                support_status: 0,
                processing_status: None,
                output_bytes: u64::try_from(output_bytes).map_err(|_| {
                    Error::ResourceLimit(format!(
                        "nvImageCodec batch request {index} logical output bytes exceed uint64_t"
                    ))
                })?,
            });
            native_requests.push(native);
        }

        let mut handle = std::ptr::null_mut();
        let mut support_statuses = Vec::new();
        support_statuses
            .try_reserve_exact(requests.len())
            .map_err(|_| {
                Error::ResourceLimit("nvImageCodec support-status array is too large".into())
            })?;
        support_statuses.resize(requests.len(), 0_u32);
        let mut support_statuses_observed = 0;
        let mut error = [0 as c_char; 512];
        let submission = self.stream_binding.submission()?;
        let status = cugeo_raster_nvimagecodec_prepared_decode_batch_impl(
            self.handle,
            native_requests.as_ptr(),
            request_count,
            &mut handle,
            support_statuses.as_mut_ptr(),
            &mut support_statuses_observed,
            error.as_mut_ptr(),
            error.len(),
        );
        if status == 0 {
            crate::cuda::require_submission_postcondition_or_abort(support_statuses_observed != 0);
            crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        }
        if support_statuses_observed != 0 {
            apply_support_statuses(&mut results, &support_statuses, status != 0)?;
        }
        if let Err(source) = check_status(status, &error, "submit nvImageCodec batch") {
            return Err(NvImageCodecBatchSubmissionError {
                source,
                results: if support_statuses_observed != 0 {
                    results
                } else {
                    Vec::new()
                },
            });
        }
        let mut execution = NvImageCodecBatchDecode {
            handle,
            context: self.context,
            stream: self.stream,
            requests,
            prepared: self,
            receipt: NvImageCodecBatchReceipt {
                native_image_index: 0,
                native_ifd_offset: base.ifd_offset(),
                native_metadata_authoritative: true,
                storage: "nvimagecodec-file-io",
                container_parser: "native-tiff-metadata+nvimagecodec-validation",
                backend: "nvimagecodec-nvtiff-multi-roi",
                output_residency: Residency::CudaDevice,
                output_layout_detail: "pitched-bip",
                has_fallback: false,
                context: self.context as u64,
                stream: self.stream as u64,
                request_count: u64::from(request_count),
                support_probe_calls: 1,
                decode_calls: 1,
                subbatch_count: 1,
                logical_output_bytes: logical_output_bytes as u64,
                addressed_output_bytes: addressed_output_bytes as u64,
                caller_output_capacity_bytes: caller_output_capacity_bytes as u64,
                cugeo_raster_output_allocation_calls: 0,
                conversion_bytes: 0,
                plan_construction_time_ns: self.plan_construction_time_ns,
                backend_prepare_time_ns: self.backend_prepare_time_ns,
                host_submission_time_ns: 0,
                host_submission_boundary: concat!(
                    "host-entry-through-preflight-support-decode-future-host-completion-",
                    "event-record-and-execution-construction"
                ),
                support_probe_time_known: false,
                support_probe_time_ns: 0,
                device_execution_time_known: false,
                device_execution_time_ns: 0,
                enqueue_to_wait_time_known: false,
                enqueue_to_wait_time_ns: 0,
                h2d_known: false,
                h2d_bytes: 0,
                d2h_known: false,
                d2h_bytes: 0,
                d2d_known: false,
                d2d_bytes: 0,
                storage_read_bytes_known: false,
                storage_read_bytes: 0,
                device_complete: false,
                processing_status_observation: NvImageCodecProcessingStatusObservation::Pending,
                explicit_extension_module: "libnvtiff_ext.so.0.9.0",
                nvimagecodec_runtime_version: self.module_identity.runtime_version,
                extension_id: "nvtiff_extension",
                extension_version: self.module_identity.extension_version,
                extension_api_version: self.module_identity.extension_api_version,
                extension_canonical_path: self.module_identity.canonical_path.clone(),
                extension_sha256: self.module_identity.sha256.clone(),
                automatic_extension_discovery: false,
                allocator: "nvimagecodec-default",
                bounded_allocator_reused: false,
                bounded_allocator_reuse_reason: "codec-internal-stream-not-exposed",
                foreign_device_bytes_known: false,
                foreign_device_bytes: 0,
                foreign_pinned_bytes_known: false,
                foreign_pinned_bytes: 0,
                allocator_bypass_count_known: false,
                allocator_bypass_count: 0,
                results,
            },
            processing_statuses_observed: false,
            submission_completed_at: started,
        };
        execution.receipt.host_submission_time_ns =
            started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        execution.submission_completed_at = Instant::now();
        submission.finish()?;
        Ok(execution)
    }
}
