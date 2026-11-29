// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cuda")]
enum OrthorectifyPreparedImageDecoder {
    NativeTiff,
    #[cfg(feature = "nvtiff")]
    NvTiff(crate::nvtiff::NvTiffPrepared),
}

/// Reusable CUDA geometry state plus the explicitly selected image decoder.
/// The current context and CUDA stream must remain valid through drop.
#[cfg(feature = "cuda")]
pub struct OrthorectifyPreparedFileExecutor {
    file: Arc<OrthorectifyFilePlan>,
    ortho: std::rc::Rc<crate::ortho_cuda::OrthorectifyPrepared>,
    image_decoder: std::rc::Rc<RefCell<OrthorectifyPreparedImageDecoder>>,
    stream: usize,
    host_buffers: OrthorectifyHostBuffers,
    prepare_receipt: OrthorectifyDevicePrepareReceipt,
}

/// Immutable ownership of native file metadata, handles, backend policy, and
/// the semantic orthorectification plan.
///
/// This convenience composes the reusable source, terrain-window, geometry,
/// and sampling APIs; callers needing different storage or residency should
/// orchestrate those primitives directly.
pub struct OrthorectifyFilePlan {
    ortho: Arc<OrthorectifyPlan>,
    image: Arc<RasterSource>,
    controller: crate::mapped_file::FileController,
    dem: RasterSource,
    options: OrthorectifyFileOptions,
    image_open: FileOpenReceipt,
    dem_open: FileOpenReceipt,
    _creation_lease: Option<crate::MemoryAdmissionLease>,
    source_creation: [crate::io::HostMemoryInfo; 2],
}

impl OrthorectifyFilePlan {
    /// Open both files with the native parser and cache disabled. Disabling the
    /// encoded-chunk cache keeps every retained byte inside the declared pool
    /// and budget model. The native host policy retains imagery in its
    /// U8/U16/F32 ABI type and terrain in its I16/I32/F32/F64 scalar type;
    /// terrain scale/offset is deferred to [`TerrainView`] sampling.
    pub fn open(
        ortho: Arc<OrthorectifyPlan>,
        image_path: impl AsRef<Path>,
        dem_path: impl AsRef<Path>,
        options: OrthorectifyFileOptions,
    ) -> Result<Self> {
        options.validate()?;
        let destination = ortho.options().destination();
        if options.minimum_tile.width > destination.width()
            || options.minimum_tile.height > destination.height()
        {
            return Err(Error::InvalidArgument(
                "minimum file-pipeline tile must fit the destination grid".into(),
            ));
        }
        if options.image_index != 0 || options.dem_image_index != 0 {
            return Err(Error::Unsupported(
                "file orthorectification currently requires base IFD 0; explicit overview routing is not implemented"
                    .into(),
            ));
        }

        let image_path = image_path.as_ref();
        let started = Instant::now();
        let image = RasterSource::open_with_memory_budget(image_path, options.budget_bytes, 0)?;
        let image_elapsed = elapsed_ns(started);
        let image_memory = image
            .source_memory_info()?
            .ok_or_else(|| Error::Internal("bounded image facts missing".into()))?;
        let dem_path = dem_path.as_ref();
        let started = Instant::now();
        let dem = RasterSource::open_with_memory_budget_and_validate(
            dem_path,
            options.budget_bytes,
            image_memory.retained_bytes,
            |dem| validate_sources(&ortho, &image, dem, &options),
        )?;
        let dem_elapsed = elapsed_ns(started);
        let image_memory = image
            .source_memory_info()?
            .ok_or_else(|| Error::Internal("bounded image facts missing".into()))?;
        let dem_memory = dem
            .source_memory_info()?
            .ok_or_else(|| Error::Internal("bounded DEM facts missing".into()))?;
        let image = Arc::new(image);
        let controller = crate::mapped_file::FileController::native(
            image.clone(),
            options.image_index,
            (
                ortho.options().source_width(),
                ortho.options().source_height(),
            ),
            (ortho.options().dtype(), ortho.options().bands()),
            crate::FileWarpOptions {
                memory_budget_bytes: options.budget_bytes,
                preferred_tile: options.preferred_tile,
                minimum_tile: options.minimum_tile,
                trace: false,
                retained_auxiliary_bytes: dem_memory.retained_bytes,
                retained_creation_bytes: dem_memory.retained_bytes,
            },
        )?;
        let _scope = controller.construction_scope()?;
        use crate::io::host_memory::retain;
        use crate::tiff::writer_session::{writer_path, writer_workspace};
        let mut creation_lease = writer_workspace(
            std::mem::size_of::<Self>()
                - std::mem::size_of::<crate::mapped_file::FileController>()
                - std::mem::size_of::<RasterSource>(),
        )?;
        let mut open_receipt = |path: &Path, elapsed_ns| -> Result<FileOpenReceipt> {
            let (path, lease) = writer_path(path)?;
            retain(&mut creation_lease, lease)?;
            retain(
                &mut creation_lease,
                writer_workspace(std::mem::size_of::<PathBuf>())?,
            )?;
            Ok(FileOpenReceipt {
                path: Arc::new(path),
                parser: "native-tiff",
                elapsed_ns,
            })
        };
        let image_open = open_receipt(image_path, image_elapsed)?;
        let dem_open = open_receipt(dem_path, dem_elapsed)?;
        drop(_scope);
        Ok(Self {
            ortho,
            image,
            controller,
            dem,
            options,
            image_open,
            dem_open,
            _creation_lease: creation_lease,
            source_creation: [image_memory, dem_memory],
        })
    }

    pub fn options(&self) -> &OrthorectifyFileOptions {
        &self.options
    }

    /// Shared file-controller construction and retained host requests under
    /// the file cap. Opaque foreign storage is not an exact process-memory bound.
    pub fn memory_info(&self) -> Result<crate::io::HostMemoryInfo> {
        self.controller.creation_memory()
    }

    /// Native source construction facts in image, DEM order. The DEM peak
    /// includes the retained image; both sources stay live during execution.
    pub fn source_memory_info(&self) -> Result<[crate::io::HostMemoryInfo; 2]> {
        Ok(self.source_creation)
    }

    fn source_retained_bytes(&self) -> Result<usize> {
        let [image, dem] = self.source_memory_info()?;
        crate::io::host_memory::add(image.retained_bytes, dem.retained_bytes)
    }

    pub fn orthorectify_plan(&self) -> &Arc<OrthorectifyPlan> {
        &self.ortho
    }

    pub fn image_source(&self) -> &RasterSource {
        &self.image
    }

    pub fn dem_source(&self) -> &RasterSource {
        &self.dem
    }

    /// Capability report for the prepared device file convenience.
    pub fn cuda_unsupported_reason(&self) -> Option<String> {
        let backend = self.options.backends;
        if backend.geometry != OrthorectifyComputeBackend::Cuda
            || backend.sampler != OrthorectifyComputeBackend::Cuda
        {
            return Some(
                "prepared device file execution requires CUDA geometry and sampling".into(),
            );
        }
        if backend.dem_decoder != FileDecoderBackend::NativeTiff {
            return Some(
                "prepared device file execution currently decodes DEM windows natively on host before explicit H2D"
                    .into(),
            );
        }
        if backend.image_decoder == FileDecoderBackend::NvImageCodec {
            return Some(
                "nvImageCodec has no reusable prepared decoder and is not qualified for the device file executor"
                    .into(),
            );
        }
        if self.options.allocator != OrthorectifyAllocatorPolicy::CallerOwnedDevice {
            return Some(match self.options.allocator {
                OrthorectifyAllocatorPolicy::RmmDevice => {
                    "RMM device arena ownership is not compiled; use an explicit caller-owned device arena"
                }
                OrthorectifyAllocatorPolicy::RustGlobal => {
                    "the Rust global allocator cannot provide device storage; use a caller-owned device arena"
                }
                OrthorectifyAllocatorPolicy::CallerOwnedDevice => unreachable!(),
            }
            .into());
        }
        if !cfg!(feature = "cuda") {
            return Some("prepared device file execution requires the cuda feature".into());
        }
        let image = match source_image(&self.image, self.options.image_index, "image") {
            Ok(value) => value,
            Err(error) => return Some(error.to_string()),
        };
        match backend.image_decoder {
            FileDecoderBackend::NativeTiff => {
                if let Err(error) = validate_native_read(image, "image") {
                    return Some(error.to_string());
                }
                if image.sample_type != Some(NativeSampleType::U16) || image.bands != 1 {
                    return Some(
                        "native staged CUDA file execution is qualified only for UInt16 C1 imagery"
                            .into(),
                    );
                }
            }
            FileDecoderBackend::NvTiff => {
                if !cfg!(feature = "nvtiff") {
                    return Some(
                        "prepared nvTIFF file execution requires the nvtiff feature".into(),
                    );
                }
                if image.sample_type != Some(NativeSampleType::U16)
                    || image.bands != 3
                    || image.planar_configuration != 1
                {
                    return Some(
                        "prepared nvTIFF file execution is qualified only for contiguous UInt16 C3 imagery"
                            .into(),
                    );
                }
            }
            FileDecoderBackend::NvImageCodec => unreachable!(),
        }
        let dem = match source_image(&self.dem, self.options.dem_image_index, "DEM") {
            Ok(value) => value,
            Err(error) => return Some(error.to_string()),
        };
        if let Err(error) = validate_native_read(dem, "DEM") {
            return Some(error.to_string());
        }
        None
    }

    pub fn supports_cuda_execution(&self) -> bool {
        self.cuda_unsupported_reason().is_none()
    }

    /// Prepare one context-bound CUDA file executor and explicit image decoder.
    #[cfg(feature = "cuda")]
    pub fn prepare_cuda_file(
        self: &Arc<Self>,
        context: usize,
        stream: usize,
        maximum_pixels: usize,
    ) -> Result<OrthorectifyPreparedFileExecutor> {
        if let Some(reason) = self.cuda_unsupported_reason() {
            return Err(Error::Unsupported(reason));
        }
        crate::cuda::require_stream(context, stream)?;
        let started = Instant::now();
        let ortho = self.ortho.prepare_cuda(context, maximum_pixels)?;
        let coordinate_workspace_bytes_upper_bound =
            ortho.coordinate_workspace_bytes_upper_bound()?;
        if crate::io::host_memory::add(
            crate::io::host_memory::add(
                self.memory_info()?.retained_bytes,
                self.source_retained_bytes()?,
            )?,
            coordinate_workspace_bytes_upper_bound,
        )? > self.options.budget_bytes
        {
            return Err(Error::ResourceLimit(format!(
                "retained controller and CUDA coordinate workspace upper bound {coordinate_workspace_bytes_upper_bound} exceed file-pipeline budget {}",
                self.options.budget_bytes
            )));
        }
        let image_decoder = match self.options.backends.image_decoder {
            FileDecoderBackend::NativeTiff => OrthorectifyPreparedImageDecoder::NativeTiff,
            FileDecoderBackend::NvTiff => {
                #[cfg(not(feature = "nvtiff"))]
                return Err(Error::Unsupported(
                    "prepared nvTIFF file execution requires the nvtiff feature".into(),
                ));
                #[cfg(feature = "nvtiff")]
                {
                    let image_path = self.image.path().to_str().ok_or_else(|| {
                        Error::Unsupported("nvTIFF requires a UTF-8 image path".into())
                    })?;
                    OrthorectifyPreparedImageDecoder::NvTiff(unsafe {
                        crate::nvtiff::NvTiffPrepared::new(image_path, stream)?
                    })
                }
            }
            FileDecoderBackend::NvImageCodec => unreachable!(),
        };
        let prepare_receipt = OrthorectifyDevicePrepareReceipt {
            context,
            stream,
            maximum_pixels,
            coordinate_workspace_bytes_upper_bound,
            image_decoder: match self.options.backends.image_decoder {
                FileDecoderBackend::NativeTiff => "native-tiff-host-staged",
                FileDecoderBackend::NvTiff => "prepared-nvtiff",
                FileDecoderBackend::NvImageCodec => unreachable!(),
            },
            decoder_internal_bytes: match self.options.backends.image_decoder {
                FileDecoderBackend::NativeTiff => Some(0),
                FileDecoderBackend::NvTiff => None,
                FileDecoderBackend::NvImageCodec => unreachable!(),
            },
            allocator: self.options.allocator,
            elapsed_ns: elapsed_ns(started),
        };
        Ok(OrthorectifyPreparedFileExecutor {
            file: Arc::clone(self),
            ortho,
            image_decoder: std::rc::Rc::new(RefCell::new(image_decoder)),
            stream,
            host_buffers: OrthorectifyHostBuffers::new(),
            prepare_receipt,
        })
    }

    /// Convenience execution with one library-owned pool.
    pub fn execute_host(
        &self,
        destination: RasterMut<'_>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
        cancellation: Option<&OrthorectifyCancellation>,
    ) -> OrthorectifyFileResult<OrthorectifyFileReceipt> {
        let mut buffers = OrthorectifyHostBuffers::new();
        if self.options.buffers == OrthorectifyBufferPolicy::CallerReusable {
            let mut receipt = self.empty_receipt();
            receipt.completion = OrthorectifyFileCompletion::Failed;
            return Err(OrthorectifyFileError {
                error: Error::InvalidArgument(
                    "caller-reusable buffer policy requires execute_host_with_buffers".into(),
                ),
                receipt: Box::new(receipt),
            });
        }
        self.execute_host_with_buffers(
            destination,
            destination_validity,
            status,
            cancellation,
            &mut buffers,
        )
    }

    /// Execute with a caller-retained safe buffer pool. Independent calls may
    /// run concurrently when they use distinct pools and destinations; native
    /// positional reads do not share a mutable file cursor.
    pub fn execute_host_with_buffers(
        &self,
        destination: RasterMut<'_>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [PixelStatus],
        cancellation: Option<&OrthorectifyCancellation>,
        buffers: &mut OrthorectifyHostBuffers,
    ) -> OrthorectifyFileResult<OrthorectifyFileReceipt> {
        let mut receipt = self.empty_receipt();
        let fail = |error, mut receipt: OrthorectifyFileReceipt| {
            receipt.completion = OrthorectifyFileCompletion::Failed;
            OrthorectifyFileError {
                error,
                receipt: Box::new(receipt),
            }
        };
        if let Err(error) = self.validate_host_policy() {
            return Err(fail(error, receipt));
        }
        if let Err(error) = validate_output(
            &self.ortho,
            &destination,
            destination_validity.as_deref(),
            status,
        ) {
            return Err(fail(error, receipt));
        }
        match self.memory_info() {
            Ok(memory) => {
                receipt.controller_creation = Some(memory);
                receipt.peak_live_bytes = receipt.peak_live_bytes.max(memory.known_peak_bytes);
                let retained = self
                    .source_retained_bytes()
                    .and_then(|source| crate::io::host_memory::add(source, memory.retained_bytes))
                    .and_then(|n| crate::io::host_memory::add(n, buffers.retained_bytes()));
                match retained {
                    Ok(retained) => {
                        receipt.peak_live_bytes = receipt.peak_live_bytes.max(retained);
                        if retained > self.options.budget_bytes {
                            return Err(fail(
                                Error::ResourceLimit("retained file owners exceed capacity".into()),
                                receipt,
                            ));
                        }
                    }
                    Err(error) => return Err(fail(error, receipt)),
                }
            }
            Err(error) => return Err(fail(error, receipt)),
        }
        if cancellation.is_some_and(OrthorectifyCancellation::is_cancelled) {
            receipt.completion = OrthorectifyFileCompletion::Cancelled;
            return Ok(receipt);
        }
        let mut arena = std::mem::take(&mut buffers.controller);
        let live = match crate::io::host_memory::add(arena.bytes(), buffers.retained_bytes()) {
            Ok(live) => live,
            Err(error) => {
                buffers.controller = arena;
                return Err(fail(error, receipt));
            }
        };
        let adapter =
            match HostFileGeometry::new(self, cancellation, live, buffers.retained_bytes()) {
                Ok(adapter) => adapter,
                Err(error) => {
                    buffers.controller = arena;
                    return Err(fail(error, receipt));
                }
            };
        let raw_status = unsafe {
            std::slice::from_raw_parts_mut(status.as_mut_ptr().cast::<u8>(), status.len())
        };
        let growths_before = arena.growths();
        let releases_before = arena.releases;
        let result = self.controller.execute_host_with_arena(
            &adapter,
            crate::mapped_file::host::HostOutput {
                destination,
                validity: destination_validity,
                status: raw_status,
                retained_bytes: None,
            },
            &mut arena,
        );
        let state = adapter.state.into_inner();
        let diagnostic = state.diagnostics.info();
        receipt.incomplete_dem_read = state.dem_read.map(|record| record.value);
        let shared = match &result {
            Ok(shared) => shared,
            Err(failure) => failure.receipt.as_ref(),
        };
        receipt.controller_creation = shared.controller_creation.or(receipt.controller_creation);
        receipt.peak_live_bytes = receipt.peak_live_bytes.max(shared.known_peak_bytes);
        if let Ok(info) = diagnostic.as_ref() {
            receipt.peak_live_bytes = receipt.peak_live_bytes.max(info.known_peak_bytes);
            receipt.diagnostics = Some(*info);
        }
        receipt.tiles = state.tiles.into_parts().0;
        receipt.planning_probes = state.probes.into_parts().0;
        receipt.completion = if cancellation.is_some_and(OrthorectifyCancellation::is_cancelled) {
            OrthorectifyFileCompletion::Cancelled
        } else {
            OrthorectifyFileCompletion::Complete
        };
        receipt.completed_pixels = receipt
            .tiles
            .iter()
            .map(|t| (t.tile.width * t.tile.height) as u64)
            .sum();
        receipt.peak_live_bytes = receipt.peak_live_bytes.max(
            receipt
                .tiles
                .iter()
                .map(|t| t.bytes.peak_live_bytes)
                .max()
                .unwrap_or(0),
        );
        buffers.allocation_growths = buffers
            .allocation_growths
            .saturating_add((arena.growths() - growths_before) as u64);
        buffers.capacity_releases = buffers
            .capacity_releases
            .saturating_add((arena.releases - releases_before) as u64);
        buffers.controller = arena;
        update_allocation_totals(&mut receipt, buffers);
        if let Err(error) = diagnostic {
            return Err(fail(error, receipt));
        }
        match result {
            Ok(_) => Ok(receipt),
            Err(failure) => Err(fail(failure.error, receipt)),
        }
    }

    fn validate_host_policy(&self) -> Result<()> {
        if let Some(reason) = self.options.backends.host_unsupported_reason() {
            return Err(Error::Unsupported(reason.into()));
        }
        if self.options.allocator != OrthorectifyAllocatorPolicy::RustGlobal {
            return Err(Error::Unsupported(
                "host file execution requires the Rust-global host allocator policy".into(),
            ));
        }
        Ok(())
    }

    fn empty_receipt(&self) -> OrthorectifyFileReceipt {
        OrthorectifyFileReceipt {
            incomplete_dem_read: None,
            completion: OrthorectifyFileCompletion::Complete,
            budget_bytes: self.options.budget_bytes,
            preferred_tile: self.options.preferred_tile,
            minimum_tile: self.options.minimum_tile,
            backends: self.options.backends,
            allocator: self.options.allocator,
            buffers: self.options.buffers,
            image_open: self.image_open.clone(),
            dem_open: self.dem_open.clone(),
            tiles: Vec::new(),
            planning_probes: Vec::new(),
            completed_pixels: 0,
            controller_creation: None,
            source_creation: Some(self.source_creation),
            diagnostics: None,
            peak_live_bytes: self
                .source_creation
                .iter()
                .map(|m| m.known_peak_bytes)
                .max()
                .unwrap_or(0),
            allocation_growths: 0,
            capacity_releases: 0,
            host_to_device_bytes: 0,
            device_to_host_bytes: 0,
            fallback: None,
        }
    }
}
