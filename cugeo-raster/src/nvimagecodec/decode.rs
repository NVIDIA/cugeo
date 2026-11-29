// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl NvImageCodecDecode {
    pub(crate) const fn context(&self) -> usize {
        self.context
    }

    /// # Safety
    /// `destination` must describe writable device memory that remains alive
    /// through completion. `stream` must be valid in the current CUDA context.
    /// Enqueue waits for nvImageCodec's future-side host scheduling to finish;
    /// [`Self::query`] and [`Self::wait`] observe completion of the device work
    /// subsequently recorded on that stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue(
        path: &str,
        extension_path: Option<&str>,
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
    ) -> Result<Self> {
        let sample_type = DataType::from_u32(dtype)?;
        crate::raster::validate_mut_layout(
            destination as usize,
            destination_extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            sample_type,
        )?;
        let element = sample_type.size();
        if !crate::raster::is_pitched_bip(
            width,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            element,
        ) {
            return Err(Error::Unsupported(
                "nvImageCodec destination requires pitched BIP storage".into(),
            ));
        }
        let context = current_context()?;
        let path = CString::new(path)
            .map_err(|_| Error::InvalidArgument("dataset path contains NUL".into()))?;
        let extension_path = extension_path
            .map(CString::new)
            .transpose()
            .map_err(|_| Error::InvalidArgument("extension path contains NUL".into()))?;
        let binding = Arc::new(crate::cuda::StreamBinding::new(context, stream)?);
        let submission = binding.submission()?;
        let stream = binding.raw();
        let mut handle = std::ptr::null_mut();
        let mut processing_status = 0;
        let mut error = [0 as c_char; 512];
        let [source_x, source_y, source_width, source_height] =
            source_window.unwrap_or([0, 0, 0, 0]);
        let status = cugeo_raster_nvimagecodec_decode_impl(
            path.as_ptr(),
            extension_path
                .as_ref()
                .map_or(std::ptr::null(), |value| value.as_ptr()),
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
            stream,
            &mut handle,
            &mut processing_status,
            error.as_mut_ptr(),
            error.len(),
        );
        if status != 0 {
            let detail = CStr::from_ptr(error.as_ptr())
                .to_string_lossy()
                .into_owned();
            return Err(Error::Io(if detail.is_empty() {
                format!(
                    "nvImageCodec decode status {status}, processing status {processing_status}"
                )
            } else {
                detail
            }));
        }
        crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        let execution = Self {
            handle,
            context,
            selected: None,
            _stream_binding: Arc::clone(&binding),
            processing_status,
            source_window,
            device_complete: false,
            container: "unknown",
            metadata_authority: "none",
            codec: "nvimagecodec-selected",
            backend: "nvimagecodec",
            layout: "interleaved-native",
        };
        submission.finish()?;
        Ok(execution)
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// `destination` must describe writable device memory that remains alive
    /// through completion. `stream` must be valid in the current CUDA context.
    pub unsafe fn enqueue_with_installed_extensions(
        path: &str,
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
    ) -> Result<Self> {
        Self::enqueue(
            path,
            Some(concat!(
                env!("CUGEO_RASTER_NVIMAGECODEC_ROOT"),
                "/extensions"
            )),
            None,
            destination,
            destination_extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
            stream,
        )
    }

    pub fn query(&mut self) -> Result<bool> {
        crate::cuda::require_context(self.context)?;
        let mut complete = 0;
        let status =
            unsafe { cugeo_raster_nvimagecodec_decode_query_impl(self.handle, &mut complete) };
        if status == 0 {
            if complete != 0 {
                self.refresh_processing_status()?;
                if let Some((Some(gather), _)) = &mut self.selected {
                    if !gather.query()? {
                        return Ok(false);
                    }
                }
                self.device_complete = true;
            }
            Ok(complete != 0)
        } else {
            Err(Error::Cuda(format!(
                "query nvImageCodec decode failed with CUDA status {status}"
            )))
        }
    }

    pub fn wait(&mut self) -> Result<()> {
        crate::cuda::require_context(self.context)?;
        let status = unsafe { cugeo_raster_nvimagecodec_decode_wait_impl(self.handle) };
        if status == 0 {
            self.refresh_processing_status()?;
            if let Some((Some(gather), _)) = &mut self.selected {
                gather.wait()?;
            }
            self.device_complete = true;
            Ok(())
        } else {
            Err(Error::Cuda(format!(
                "wait for nvImageCodec decode failed with CUDA status {status}"
            )))
        }
    }

    /// Fallibly drains host scheduling and device completion, then destroys
    /// every scalar codec owner. Native state is consumed only after every
    /// cleanup operation succeeds, permitting exact-handle retry.
    pub(crate) fn close_current(&mut self) -> Result<()> {
        if self.handle.is_null() {
            return Ok(());
        }
        crate::cuda::require_context(self.context)?;
        if let Some((Some(gather), _)) = &mut self.selected {
            gather.release()?;
        }
        let status = unsafe { cugeo_raster_nvimagecodec_decode_close_impl(self.handle) };
        if status != 0 {
            return Err(if status >= 2000 {
                Error::Io(format!(
                    "close nvImageCodec decode failed with codec status {}",
                    status - 2000
                ))
            } else {
                Error::Cuda(format!(
                    "close nvImageCodec decode failed with CUDA status {status}"
                ))
            });
        }
        self.handle = std::ptr::null_mut();
        self.selected.take();
        Ok(())
    }

    pub(crate) fn gather_output(
        &mut self,
        plan: &crate::layout_cuda::CudaLayoutCopyPrepared,
        input: crate::RasterView<'static>,
        output: crate::RasterViewMut<'static>,
        scratch: crate::layout_cuda::CudaBipAllocation,
    ) -> Result<()> {
        let retained = self.selected.insert((None, scratch));
        let submission = self._stream_binding.submission()?;
        let gather = plan.enqueue(input, output, self._stream_binding.raw())?;
        retained.0 = Some(gather);
        submission.finish()
    }

    pub fn explain_json(&self) -> String {
        let source_window = self.source_window.map_or_else(
            || "null".into(),
            |[x, y, width, height]| format!("[{x},{y},{width},{height}]"),
        );
        let conversion = match &self.selected {
            Some((Some(gather), scratch)) => format!(
                "\"conversion\":\"device-layout-copy\",\"intermediate_bytes\":{},\"band_map_upload_bytes\":{}",
                scratch.plan().requested_bytes(), gather.receipt().host_to_device_transfer_bytes(),
            ),
            _ => "\"conversion\":\"none\"".into(),
        };
        format!(
            concat!(
                "{{\"schema_version\":1,\"storage\":\"file\",\"container_parser\":\"nvimagecodec\",",
                "\"container\":\"{}\",\"metadata_authority\":\"{}\",",
                "\"codec\":\"{}\",\"backend\":\"{}\",\"codec_selection\":\"gpu-only\",",
                "\"output_residency\":\"device\",\"layout\":\"{}\",",
                "{},\"fallback\":false,\"source_window\":{},",
                "\"processing_status\":{},\"host_submission_complete\":true,",
                "\"device_complete\":{}}}"
            ),
            self.container,
            self.metadata_authority,
            self.codec,
            self.backend,
            self.layout,
            conversion,
            source_window,
            self.processing_status,
            self.device_complete,
        )
    }

    pub(crate) fn set_source_diagnostics(
        &mut self,
        container: &'static str,
        metadata_authority: &'static str,
        codec: &'static str,
        backend: &'static str,
        layout: &'static str,
    ) {
        self.container = container;
        self.metadata_authority = metadata_authority;
        self.codec = codec;
        self.backend = backend;
        self.layout = layout;
    }

    fn refresh_processing_status(&mut self) -> Result<()> {
        let mut status_count = 1;
        let status = unsafe {
            cugeo_raster_nvimagecodec_decode_processing_status_impl(
                self.handle,
                &mut self.processing_status,
                &mut status_count,
            )
        };
        if status != 0 || status_count != 1 || self.processing_status != 1 {
            return Err(Error::Io(format!(
                "nvImageCodec completion returned API status {status}, status count {status_count}, processing status 0x{:x}",
                self.processing_status
            )));
        }
        Ok(())
    }
}

impl Drop for NvImageCodecDecode {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let Ok(guard) = crate::cuda::activate_context(self.context) else {
                std::process::abort();
            };
            if self.close_current().is_err() || guard.restore().is_err() {
                std::process::abort();
            }
        }
    }
}
