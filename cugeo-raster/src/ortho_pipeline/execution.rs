// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cuda")]
impl OrthorectifyPreparedFileExecutor {
    pub fn prepare_receipt(&self) -> &OrthorectifyDevicePrepareReceipt {
        &self.prepare_receipt
    }

    pub fn file_plan(&self) -> &Arc<OrthorectifyFilePlan> {
        &self.file
    }

    /// Execute the bounded file schedule and return basic tile diagnostics.
    ///
    /// Use [`Self::execute_detailed`] when exact decoded-image strides and the
    /// sampler's [`ComputeReceipt`] are required. Both methods execute the same
    /// path; conversion retains construction facts and the shared owner's peak.
    pub fn execute(
        &mut self,
        output: OrthorectifyCudaFileOutput<'_>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
        cancellation: Option<&OrthorectifyCancellation>,
        arena: &mut OrthorectifyCudaFileArena<'_>,
    ) -> OrthorectifyDeviceFileResult<OrthorectifyDeviceFileReceipt> {
        let mut tiles = Vec::new();
        match self.execute_inner(
            output,
            destination_validity,
            status,
            cancellation,
            arena,
            false,
            &mut tiles,
        ) {
            Ok(receipt) => Ok(OrthorectifyDeviceFileReceipt::with_tiles(receipt, tiles)),
            Err(failure) => Err(OrthorectifyDeviceFileError {
                error: failure.error,
                receipt: Box::new(OrthorectifyDeviceFileReceipt::with_tiles(
                    *failure.receipt,
                    tiles,
                )),
            }),
        }
    }

    /// Execute the bounded file schedule into a caller-owned device raster and
    /// return versioned layout and sampler-composition details.
    ///
    /// The method returns only after every submitted operation has completed;
    /// status and optional validity are copied to the caller's host buffers at
    /// each tile boundary. Cancellation is observed between tiles.
    pub fn execute_detailed(
        &mut self,
        output: OrthorectifyCudaFileOutput<'_>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
        cancellation: Option<&OrthorectifyCancellation>,
        arena: &mut OrthorectifyCudaFileArena<'_>,
    ) -> OrthorectifyDeviceFileResultV2<OrthorectifyDeviceFileReceiptV2> {
        self.execute_inner(
            output,
            destination_validity,
            status,
            cancellation,
            arena,
            true,
            &mut Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_inner(
        &mut self,
        output: OrthorectifyCudaFileOutput<'_>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
        cancellation: Option<&OrthorectifyCancellation>,
        arena: &mut OrthorectifyCudaFileArena<'_>,
        detailed: bool,
        basic_tiles: &mut Vec<OrthorectifyDeviceFileTileReceipt>,
    ) -> OrthorectifyDeviceFileResultV2<OrthorectifyDeviceFileReceiptV2> {
        let mut receipt = self.empty_receipt_v2();
        let fail = |error, mut receipt: OrthorectifyDeviceFileReceiptV2| {
            receipt.completion = OrthorectifyFileCompletion::Failed;
            OrthorectifyDeviceFileErrorV2 {
                error,
                receipt: Box::new(receipt),
            }
        };
        if let Err(error) = crate::cuda::require_context(self.ortho.context()) {
            return Err(fail(error, receipt));
        }
        if let Err(error) = validate_cuda_output(
            &self.file.ortho,
            &output,
            destination_validity.as_deref(),
            status,
        ) {
            return Err(fail(error, receipt));
        }
        match self.file.memory_info() {
            Ok(memory) => {
                receipt.controller_creation = Some(memory);
                let retained = match self
                    .file
                    .source_retained_bytes()
                    .and_then(|source| crate::io::host_memory::add(memory.retained_bytes, source))
                    .and_then(|bytes| {
                        crate::io::host_memory::add(
                            bytes,
                            self.prepare_receipt.coordinate_workspace_bytes_upper_bound,
                        )
                    })
                    .and_then(|bytes| {
                        crate::io::host_memory::add(bytes, self.host_buffers.retained_bytes())
                    }) {
                    Ok(retained) => retained,
                    Err(error) => return Err(fail(error, receipt)),
                };
                receipt.peak_live_bytes = receipt
                    .peak_live_bytes
                    .max(memory.known_peak_bytes)
                    .max(retained);
                if retained > self.file.options.budget_bytes {
                    return Err(fail(
                        Error::ResourceLimit("retained file preparation exceeds capacity".into()),
                        receipt,
                    ));
                }
            }
            Err(error) => return Err(fail(error, receipt)),
        }
        if cancellation.is_some_and(OrthorectifyCancellation::is_cancelled) {
            receipt.completion = OrthorectifyFileCompletion::Cancelled;
            return Ok(receipt);
        }
        let sampler = match file_sampler(&self.file.ortho) {
            Ok(value) => value,
            Err(error) => return Err(fail(error, receipt)),
        };
        let diagnostics = match crate::io::host_memory::add(
            self.prepare_receipt.coordinate_workspace_bytes_upper_bound,
            self.host_buffers.retained_bytes(),
        )
        .and_then(|live| {
            FileDiagnostics::new(
                &self.file.controller,
                live,
                std::mem::size_of::<DeviceFileGeometry<'_>>()
                    + std::mem::size_of::<RefCell<DeviceFileState>>(),
            )
        }) {
            Ok(diagnostics) => diagnostics,
            Err(error) => return Err(fail(error, receipt)),
        };
        let geometry = DeviceFileGeometry {
            file: self.file.clone(),
            ortho: self.ortho.clone(),
            decoder: self.image_decoder.clone(),
            sampler,
            state: Rc::new(RefCell::new(DeviceFileState {
                diagnostics,
                buffers: std::mem::take(&mut self.host_buffers),
                geometry: None,
                dem_read: None,
                pending: None,
                sample_result: None,
                timings: OrthorectifyTileTimings::default(),
                tiles: if detailed {
                    DeviceTileRecords::Detailed(WriterVec::empty())
                } else {
                    DeviceTileRecords::Basic(WriterVec::empty())
                },
                probes: WriterVec::empty(),
                sampler_totals: [0; 3],
            })),
            arena: DeviceArena {
                geometry: DeviceBuffer {
                    pointer: arena.scratch,
                    bytes: arena.scratch_extent_bytes,
                },
                status: DeviceBuffer {
                    pointer: arena.status.cast(),
                    bytes: arena.status_extent_bytes,
                },
                validity: DeviceBuffer {
                    pointer: arena.validity.cast(),
                    bytes: arena.validity_extent_bytes,
                },
                image: DeviceBuffer {
                    pointer: arena.image,
                    bytes: arena.image_extent_bytes,
                },
                image_strides: arena.image_strides,
            },
            terrain: DeviceBuffer {
                pointer: arena.terrain,
                bytes: arena.terrain_extent_bytes,
            },
            cancellation,
            coordinate_bytes: self.prepare_receipt.coordinate_workspace_bytes_upper_bound,
        };
        let mut shared_memory = None;
        let result = (|| unsafe {
            let output = crate::memory::RasterViewMut::from_raw(
                output.data.cast(),
                output.extent_bytes,
                output.width,
                output.height,
                output.bands,
                output.row_stride,
                output.pixel_stride,
                output.band_stride,
                output.dtype,
                crate::memory::Residency::CudaDevice,
            )?;
            let mut execution = match self.file.controller.enqueue_cuda_with_status(
                &geometry,
                output,
                crate::mapped_file::device::StatusOutput::Host {
                    status,
                    validity: destination_validity,
                },
                None,
                self.stream,
            ) {
                Ok(execution) => execution,
                Err(failure) => {
                    shared_memory = Some((
                        failure.receipt.controller_creation,
                        failure.receipt.known_peak_bytes,
                    ));
                    return Err(failure.error);
                }
            };
            let result = execution.close();
            shared_memory = Some((
                execution.receipt().controller_creation,
                execution.receipt().known_peak_bytes,
            ));
            result?;
            Ok::<_, Error>(())
        })();
        if let Some((creation, peak)) = shared_memory {
            receipt.controller_creation = creation.or(receipt.controller_creation);
            receipt.peak_live_bytes = receipt.peak_live_bytes.max(peak);
        }
        let mut state = geometry.state.borrow_mut();
        self.host_buffers = std::mem::take(&mut state.buffers);
        let diagnostic = state.diagnostics.info();
        receipt.incomplete_dem_read = state.dem_read.take().map(|record| record.value);
        if let Ok(info) = diagnostic.as_ref() {
            receipt.diagnostics = Some(*info);
            receipt.peak_live_bytes = receipt.peak_live_bytes.max(info.known_peak_bytes);
        }
        let tiles = std::mem::replace(
            &mut state.tiles,
            DeviceTileRecords::Basic(WriterVec::empty()),
        );
        match tiles {
            DeviceTileRecords::Basic(tiles) => *basic_tiles = tiles.into_parts().0,
            DeviceTileRecords::Detailed(tiles) => receipt.tiles = tiles.into_parts().0,
        }
        receipt.planning_probes = std::mem::replace(&mut state.probes, WriterVec::empty())
            .into_parts()
            .0;
        receipt.completed_pixels = receipt
            .tiles
            .iter()
            .map(|t| (t.tile.width * t.tile.height) as u64)
            .chain(
                basic_tiles
                    .iter()
                    .map(|t| (t.tile.width * t.tile.height) as u64),
            )
            .sum();
        receipt.peak_live_bytes = receipt.peak_live_bytes.max(
            receipt
                .tiles
                .iter()
                .map(|t| t.bytes.peak_live_bytes)
                .chain(basic_tiles.iter().map(|t| t.bytes.peak_live_bytes))
                .max()
                .unwrap_or(0),
        );
        receipt.host_to_device_bytes = receipt
            .tiles
            .iter()
            .map(|t| t.host_to_device_bytes)
            .chain(basic_tiles.iter().map(|t| t.host_to_device_bytes))
            .sum();
        receipt.device_to_host_bytes = receipt
            .tiles
            .iter()
            .map(|t| t.device_to_host_bytes)
            .chain(basic_tiles.iter().map(|t| t.device_to_host_bytes))
            .sum();
        [
            receipt.sampler_layout_conversion_bytes,
            receipt.sampler_copy_bytes,
            receipt.sampler_device_to_device_transfer_bytes,
        ] = state.sampler_totals;
        receipt.completion = if cancellation.is_some_and(OrthorectifyCancellation::is_cancelled) {
            OrthorectifyFileCompletion::Cancelled
        } else {
            OrthorectifyFileCompletion::Complete
        };
        if let Err(error) = diagnostic {
            return Err(fail(error, receipt));
        }
        match result {
            Ok(_) => Ok(receipt),
            Err(error) => Err(fail(error, receipt)),
        }
    }

    fn empty_receipt_v2(&self) -> OrthorectifyDeviceFileReceiptV2 {
        OrthorectifyDeviceFileReceiptV2 {
            incomplete_dem_read: None,
            completion: OrthorectifyFileCompletion::Complete,
            budget_bytes: self.file.options.budget_bytes,
            preferred_tile: self.file.options.preferred_tile,
            minimum_tile: self.file.options.minimum_tile,
            prepare: self.prepare_receipt.clone(),
            tiles: Vec::new(),
            planning_probes: Vec::new(),
            completed_pixels: 0,
            controller_creation: None,
            source_creation: Some(self.file.source_creation),
            diagnostics: None,
            peak_live_bytes: self
                .file
                .source_creation
                .iter()
                .map(|m| m.known_peak_bytes)
                .max()
                .unwrap_or(0)
                .max(self.prepare_receipt.coordinate_workspace_bytes_upper_bound),
            host_to_device_bytes: 0,
            device_to_host_bytes: 0,
            sampler_layout_conversion_bytes: 0,
            sampler_copy_bytes: 0,
            sampler_device_to_device_transfer_bytes: 0,
            fallback: None,
        }
    }
}
