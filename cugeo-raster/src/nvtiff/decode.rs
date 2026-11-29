// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl NvTiffDecode {
    pub(crate) fn context(&self) -> Result<usize> {
        crate::process_affinity::require_creator_process(self.creator_pid, "nvTIFF execution")?;
        Ok(self.context)
    }

    /// Enqueue direct nvTIFF decode into caller-owned device memory.
    /// Corrupt Deflate tiles may return success with undefined pixels.
    /// Use the verified nvCOMP `DeflateTiffReader` for tile integrity checks.
    ///
    /// # Safety
    /// `destination` and `stream` must be valid in the current CUDA context,
    /// and the allocation must remain alive until this execution is released.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue(
        path: &str,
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
        let prepared = NvTiffPrepared::new(path, stream)?;
        let decode = prepared.enqueue(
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
            stream,
        )?;
        Ok(decode)
    }

    pub fn query(&mut self) -> Result<bool> {
        crate::process_affinity::require_creator_process(self.creator_pid, "nvTIFF execution")?;
        crate::cuda::require_context(self.context)?;
        let mut complete = 0;
        let status = unsafe { cugeo_raster_nvtiff_decode_query_impl(self.handle, &mut complete) };
        if status == 0 {
            if complete != 0 {
                self.pool_lease = None;
            }
            Ok(complete != 0)
        } else if status == NVTIFF_ALLOCATOR_GENERATION_MISMATCH {
            Err(Error::Internal(
                "query observed a stale nvTIFF allocator generation".into(),
            ))
        } else {
            Err(Error::Cuda(format!(
                "query nvTIFF decode failed with CUDA status {status}"
            )))
        }
    }

    pub fn wait(&mut self) -> Result<()> {
        crate::process_affinity::require_creator_process(self.creator_pid, "nvTIFF execution")?;
        crate::cuda::require_context(self.context)?;
        #[cfg(test)]
        if FAIL_NEXT_BATCH_WAIT.swap(false, Ordering::AcqRel) {
            return Err(Error::Cuda("injected nvTIFF batch wait failure".into()));
        }
        let status = unsafe { cugeo_raster_nvtiff_decode_wait_impl(self.handle) };
        if status == 0 {
            self.pool_lease = None;
            Ok(())
        } else if status == NVTIFF_ALLOCATOR_GENERATION_MISMATCH {
            Err(Error::Internal(
                "wait observed a stale nvTIFF allocator generation".into(),
            ))
        } else {
            Err(Error::Cuda(format!(
                "wait for nvTIFF decode failed with CUDA status {status}"
            )))
        }
    }

    /// Fallibly waits, destroys the completion event, and consumes the native
    /// handle only after cleanup succeeds. A failure leaves the handle intact
    /// so a caller can restore the owning context and retry.
    pub(crate) fn close(&mut self) -> Result<()> {
        if self.handle.is_null() {
            return Ok(());
        }
        crate::process_affinity::require_creator_process(self.creator_pid, "nvTIFF execution")?;
        crate::cuda::require_context(self.context)?;
        #[cfg(test)]
        if FAIL_NEXT_BATCH_CLOSE.swap(false, Ordering::AcqRel) {
            return Err(Error::Cuda("injected nvTIFF batch close failure".into()));
        }
        let status = unsafe { cugeo_raster_nvtiff_decode_close_impl(self.handle) };
        if status != 0 {
            if status == NVTIFF_ALLOCATOR_GENERATION_MISMATCH {
                return Err(Error::Internal(
                    "close observed a stale nvTIFF allocator generation".into(),
                ));
            }
            return Err(Error::Cuda(format!(
                "close nvTIFF decode failed with CUDA status {status}"
            )));
        }
        self.handle = std::ptr::null_mut();
        self.pool_lease = None;
        self.external_resources = None;
        Ok(())
    }

    pub fn explain_json(&self) -> String {
        let source_window = self.source_window.map_or_else(
            || "null".into(),
            |[x, y, width, height]| format!("[{x},{y},{width},{height}]"),
        );
        let allocator = if self.external_resources.is_some() {
            "generic-memory-resources"
        } else {
            "nvtiff-default"
        };
        let info = self._source.info().expect("retained TIFF source metadata");
        format!(
            concat!(
                "{{\"schema_version\":1,\"storage\":\"file\",\"container_parser\":\"native-tiff-preflight+nvtiff-validation\",",
                "\"codec_selection\":\"gpu-only-direct\",\"output_residency\":\"device\",",
                "\"layout\":\"interleaved-native\",\"source_window\":{},",
                "\"native_image_index\":{},\"native_ifd_offset\":{},",
                "\"native_mask_storage\":{},\"source_resolution_shape\":[{},{}],",
                "\"setup_reused\":{},\"allocator\":\"{}\",",
                "\"host_submission_complete\":true,\"device_complete\":false}}"
            ),
            source_window, self._source.image_index(), info.ifd_offset(),
            self._source.is_mask(), info.height(), info.width(),
            self.setup_reused, allocator,
        )
    }
}
