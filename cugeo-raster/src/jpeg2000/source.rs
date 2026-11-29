// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl Jpeg2000Source {
    pub(crate) fn require_process(&self) -> Result<()> {
        crate::process_affinity::require_creator_process(self.creator_pid, "JPEG2000 source")
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let configured = std::env::var_os("CUGEO_RASTER_NVIMAGECODEC_EXTENSIONS")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("NVIMGCODEC_ROOT").map(PathBuf::from))
            .map(|path| {
                if path.file_name().is_some_and(|name| name == "extensions") {
                    path
                } else {
                    path.join("extensions")
                }
            });
        let installed = option_env!("CUGEO_RASTER_NVIMAGECODEC_ROOT")
            .map(|root| PathBuf::from(root).join("extensions"));
        let extension_path = configured.or_else(|| installed.filter(|path| path.is_dir()));
        Self::open_impl(path.as_ref(), extension_path)
    }

    pub fn open_with_extension_path(
        path: impl AsRef<Path>,
        extension_path: impl AsRef<Path>,
    ) -> Result<Self> {
        Self::open_impl(path.as_ref(), Some(extension_path.as_ref().to_owned()))
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn open_metadata(path: &Path) -> Result<Self> {
        Self::open_impl(path, None)
    }

    fn open_impl(path: &Path, extension_path: Option<PathBuf>) -> Result<Self> {
        let file = File::open(path)
            .map_err(|error| Error::Io(format!("open {}: {error}", path.display())))?;
        let length = file
            .metadata()
            .map_err(|error| Error::Io(format!("inspect {}: {error}", path.display())))?
            .len();
        let native = inspect_native(&FileReader {
            file: &file,
            length,
        })?;
        let dtype = dtype_for_precision(native.codestream.precision)?;
        let mask_discovery = discover_mask_validity(path, &native);
        let (owned_path, path_lease) = crate::tiff::writer_session::writer_path(path)?;
        let (codec, codec_lease) = writer_text("jpeg2000")?.into_parts();
        let extension_lease = extension_path
            .as_ref()
            .map(|path| crate::tiff::writer_session::writer_workspace(path.capacity()))
            .transpose()?
            .flatten();
        Ok(Self {
            path: owned_path,
            file,
            file_length: length,
            info: Jpeg2000Info {
                width: native.codestream.width,
                height: native.codestream.height,
                components: native.codestream.components,
                precision: native.codestream.precision,
                dtype,
                codec,
                container: native.container,
                x_origin: native.codestream.x_origin,
                y_origin: native.codestream.y_origin,
                x_limit: native.codestream.x_limit,
                y_limit: native.codestream.y_limit,
                resolution_levels: native.codestream.resolution_levels,
                tile_width: native.codestream.tile_width,
                tile_height: native.codestream.tile_height,
                tile_x_origin: native.codestream.tile_x_origin,
                tile_y_origin: native.codestream.tile_y_origin,
                tiles_x: native.codestream.tiles_x,
                tiles_y: native.codestream.tiles_y,
            },
            metadata_authority: native.metadata_authority,
            native_identity: native,
            associated_metadata: None,
            native_grid_only: false,
            mask_discovery,
            #[cfg(feature = "nvjpeg2k")]
            retained_snapshot: Mutex::new(None),
            creator_pid: std::process::id(),
            extension_path,
            _allocation_leases: [path_lease, codec_lease, extension_lease],
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn compressed_bytes(&self) -> Result<usize> {
        self.require_process()?;
        usize::try_from(self.file_length)
            .map_err(|_| Error::ResourceLimit("JPEG2000 compressed extent exceeds size_t".into()))
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn file_warp_snapshot(&self) -> Result<Arc<Vec<u8>>> {
        self.require_process()?;
        if let Some(snapshot) = self
            .retained_snapshot
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 snapshot mutex poisoned".into()))?
            .as_ref()
            .cloned()
        {
            return Ok(snapshot);
        }
        // A failed file-warp admission must not publish a newly allocated cache.
        Ok(Arc::new(self.retained_snapshot(self.compressed_bytes()?)?))
    }

    pub const fn info(&self) -> &Jpeg2000Info {
        &self.info
    }

    /// Return ordinary metadata block (height, width), independently of
    /// physical codec tile dimensions. This host query decodes no pixels.
    pub fn block_shape(&self) -> (usize, usize) {
        let info = &self.info;
        let (width, height) = (info.width, info.height);
        let (tile_width, tile_height) = (info.tile_width, info.tile_height);
        if width <= 1024 && height <= 1024 && tile_width < 32 && tile_height < 32 {
            (height, width)
        } else if width < tile_width && height < tile_height {
            (height.min(2048), width.min(2048))
        } else if width == tile_width
            && height == tile_height
            && (width > 1024 || height > 1024)
            && !(tile_height == 1 && tile_width < 20 * 1024 * 1024)
        {
            (tile_height.min(1024), tile_width.min(1024))
        } else {
            (tile_height, tile_width)
        }
    }

    pub(crate) fn file_identity(&self) -> Result<(u64, u64)> {
        use std::os::unix::fs::MetadataExt;
        let metadata = self
            .file
            .metadata()
            .map_err(|error| Error::Io(format!("inspect {}: {error}", self.path.display())))?;
        Ok((metadata.dev(), metadata.ino()))
    }

    pub fn georeference(&self) -> Option<&Georeference> {
        self.native_identity.georeference.as_deref()
    }

    pub const fn metadata_authority(&self) -> Jpeg2000MetadataAuthority {
        self.metadata_authority
    }

    pub fn metadata(&self) -> &crate::io::MetadataCatalog {
        self.associated_metadata
            .as_deref()
            .unwrap_or(&self.native_identity.metadata)
    }

    pub(crate) fn associate_metadata(
        &mut self,
        metadata: crate::io::catalog::GuardedCatalog,
    ) -> Result<()> {
        self.associated_metadata = Some(metadata.into_owned()?);
        Ok(())
    }

    pub(crate) fn has_band_color_metadata(&self) -> bool {
        self.native_identity
            .color_interpretations
            .iter()
            .any(|value| *value != ColorInterpretation::Undefined)
    }

    pub(crate) fn color_interpretation(&self, band: usize) -> ColorInterpretation {
        self.native_identity.color_interpretations[band]
    }

    pub fn write_metadata(&self) -> Option<&Jpeg2000WriteMetadata> {
        self.native_identity.write_metadata.as_deref()
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn retained_snapshot(&self, max_compressed_bytes: usize) -> Result<Vec<u8>> {
        if max_compressed_bytes == 0 {
            return Err(Error::InvalidArgument(
                "JPEG2000 maximum compressed-byte capacity must be nonzero".into(),
            ));
        }
        let length = usize::try_from(self.file_length)
            .map_err(|_| Error::Unsupported("JPEG2000 source length exceeds size_t".into()))?;
        if length == 0 {
            return Err(Error::Io("JPEG2000 compressed source is empty".into()));
        }
        if length > max_compressed_bytes {
            return Err(Error::Buffer(format!(
                "JPEG2000 compressed source has {length} bytes but preparation permits {max_compressed_bytes}"
            )));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| Error::ResourceLimit("JPEG2000 snapshot allocation failed".into()))?;
        bytes.resize(length, 0);
        FileExt::read_exact_at(&self.file, &mut bytes, 0).map_err(|error| {
            Error::Io(format!(
                "read JPEG2000 snapshot {}: {error}",
                self.path.display()
            ))
        })?;
        let authoritative = inspect_native(&SliceReader(&bytes))?;
        if !same_native_identity(&authoritative, &self.native_identity) {
            return Err(Error::Io(
                "JPEG2000 source changed before the preparation snapshot completed".into(),
            ));
        }
        Ok(bytes)
    }

    /// Return one immutable compressed snapshot shared for this source's
    /// lifetime. The source-scoped cache prevents repeated batch calls from
    /// rereading and reallocating the same file, while prepared/execution
    /// owners retain their own `Arc` through asynchronous completion.
    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn shared_retained_snapshot(
        &self,
        max_compressed_bytes: usize,
    ) -> Result<(Arc<Vec<u8>>, bool)> {
        if self.compressed_length_exceeds(max_compressed_bytes) {
            return Err(Error::Buffer(format!(
                "JPEG2000 compressed source has {} bytes but preparation permits {max_compressed_bytes}",
                self.file_length
            )));
        }
        let mut retained = self.retained_snapshot.lock().map_err(|_| {
            Error::Internal("JPEG2000 retained-snapshot cache mutex is poisoned".into())
        })?;
        if let Some(snapshot) = retained.as_ref() {
            return Ok((Arc::clone(snapshot), false));
        }
        let snapshot = Arc::new(self.retained_snapshot(max_compressed_bytes)?);
        *retained = Some(Arc::clone(&snapshot));
        Ok((snapshot, true))
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn compressed_length_exceeds(&self, max_compressed_bytes: usize) -> bool {
        usize::try_from(self.file_length)
            .ok()
            .is_none_or(|length| length > max_compressed_bytes)
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn owns_snapshot(&self, identity: *const std::ffi::c_void) -> Result<bool> {
        let retained = self.retained_snapshot.lock().map_err(|_| {
            Error::Internal("JPEG2000 retained-snapshot cache mutex is poisoned".into())
        })?;
        Ok(retained
            .as_ref()
            .is_some_and(|snapshot| Arc::as_ptr(snapshot).cast::<std::ffi::c_void>() == identity))
    }

    /// Return the optional retained compressed snapshot's identity and known
    /// Vec body/capacity bytes. Both are zero when that cache is absent. The
    /// identity is borrowed until source close, not persisted or dereferenced.
    /// This query reads no file, prepares no codec and initializes no CUDA.
    /// Source metadata, reader, allocator and Arc controls are excluded.
    pub fn retained_snapshot_record_cost(&self) -> Result<(usize, usize)> {
        self.require_process()?;
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            Ok((0, 0))
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let retained = self.retained_snapshot.lock().map_err(|_| {
                Error::Internal("JPEG2000 retained-snapshot cache mutex is poisoned".into())
            })?;
            let Some(snapshot) = retained.as_ref() else {
                return Ok((0, 0));
            };
            let bytes = snapshot
                .capacity()
                .checked_add(std::mem::size_of::<Vec<u8>>())
                .ok_or_else(|| {
                    Error::ResourceLimit("JPEG2000 source record bytes overflow size_t".into())
                })?;
            Ok((Arc::as_ptr(snapshot) as usize, bytes))
        }
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn snapshot_record_cost(&self) -> Result<(usize, usize)> {
        let cost = self.retained_snapshot_record_cost()?;
        if cost.0 == 0 {
            Err(Error::InvalidArgument(
                "JPEG2000 source has no retained snapshot".into(),
            ))
        } else {
            Ok(cost)
        }
    }

    /// Enqueues one full-image or rectangular JPEG2000 decode into a
    /// caller-owned BIP or BSQ CUDA allocation with optional one-based indexes.
    ///
    /// # Safety
    /// The destination device allocation and explicit stream must remain live
    /// through execution close. The CUDA context owning both must be current.
    #[cfg(feature = "nvimagecodec")]
    pub unsafe fn enqueue_device_read(
        &self,
        window: Option<Window>,
        destination: &mut RasterViewMut<'_>,
        stream: usize,
        indexes: Option<&[u32]>,
    ) -> Result<NvImageCodecDecode> {
        use crate::band_selection::BandSelection;
        use crate::layout_cuda::{CudaBipAllocationPlan, CudaLayoutCopyPrepared};
        use crate::RasterView;

        self.require_process()?;
        let window = window.unwrap_or(Window::new(0, 0, self.info.width, self.info.height)?);
        validate_window(window, self.info.width, self.info.height)?;
        let bands = BandSelection::new(
            self.info.components,
            indexes,
            window.width(),
            window.height(),
            self.info.dtype,
            usize::MAX,
        )?;
        if destination.residency() != Residency::CudaDevice {
            return Err(Error::InvalidArgument(
                "JPEG2000 destination must reside in CUDA device memory".into(),
            ));
        }
        if destination.width() != window.width()
            || destination.height() != window.height()
            || destination.bands() != bands.output_bands()
            || destination.dtype() != self.info.dtype
        {
            return Err(Error::InvalidArgument(format!(
                "JPEG2000 destination shape/dtype must be {}x{}x{} {:?}",
                window.width(),
                window.height(),
                bands.output_bands(),
                self.info.dtype
            )));
        }
        let direct = bands.map().is_none()
            && matches!(
                destination.layout(),
                Layout::TightlyPackedBip | Layout::PitchedBip | Layout::SingleBandPacked
            );
        if !direct
            && !matches!(
                destination.layout(),
                Layout::TightlyPackedBip
                    | Layout::PitchedBip
                    | Layout::SingleBandPacked
                    | Layout::TightlyPackedBsq
                    | Layout::PitchedBsq
            )
        {
            return Err(Error::Unsupported(
                "JPEG2000 destination must use packed or pitched BIP or BSQ".into(),
            ));
        }
        let path = self.path.to_str().ok_or_else(|| {
            Error::InvalidArgument("JPEG2000 path is not valid UTF-8 for nvImageCodec".into())
        })?;
        let extension_path = self
            .extension_path
            .as_deref()
            .map(|path| {
                path.to_str().ok_or_else(|| {
                    Error::InvalidArgument("nvImageCodec extension path is not valid UTF-8".into())
                })
            })
            .transpose()?;
        let codec = NvImageCodecInfo::inspect(path, extension_path)?;
        validate_codec_info(&self.native_identity.codestream, &codec)?;
        let region = (window.as_array() != [0, 0, self.info.width, self.info.height])
            .then_some(window.as_array());
        let layout = destination.layout();
        let (width, height, dtype) = (window.width(), window.height(), destination.dtype());
        let enqueue = |data: *mut u8, extent, bands, row, pixel, band| {
            NvImageCodecDecode::enqueue(
                path,
                extension_path,
                region,
                data.cast::<c_void>(),
                extent,
                width,
                height,
                bands,
                row,
                pixel,
                band,
                dtype as u32,
                stream,
            )
        };
        let mut execution = if direct {
            enqueue(
                destination.as_mut_ptr(),
                destination.extent_bytes(),
                destination.bands(),
                destination.row_stride_bytes(),
                destination.pixel_stride_bytes(),
                destination.band_stride_bytes(),
            )?
        } else {
            let context = crate::cuda::current_context()?;
            let components = self.info.components;
            let plan =
                CudaLayoutCopyPrepared::new(context, width, height, components, dtype, indexes)?;
            let bytes = bands.source_payload_bytes();
            let scratch = CudaBipAllocationPlan::new(
                context,
                width,
                height,
                components,
                dtype,
                dtype.size(),
                bytes,
            )?
            .allocate()?;
            let row = scratch.plan().row_pitch_bytes();
            let pixel = components * dtype.size();
            let data = scratch.as_ptr().cast_mut();
            let input = RasterView::from_raw(
                data,
                bytes,
                width,
                height,
                components,
                row,
                pixel,
                dtype.size(),
                dtype,
                Residency::CudaDevice,
            )?;
            let destination = RasterViewMut::from_raw(
                destination.as_mut_ptr(),
                destination.extent_bytes(),
                width,
                height,
                bands.output_bands(),
                destination.row_stride_bytes(),
                destination.pixel_stride_bytes(),
                destination.band_stride_bytes(),
                dtype,
                Residency::CudaDevice,
            )?;
            let mut execution = enqueue(data, bytes, components, row, pixel, dtype.size())?;
            execution.gather_output(&plan, input, destination, scratch)?;
            execution
        };
        execution.set_source_diagnostics(
            self.info.container.name(),
            self.metadata_authority.name(),
            "jpeg2000",
            "nvimagecodec/nvjpeg2000",
            if direct {
                "pitched-bip"
            } else {
                layout.as_str()
            },
        );
        Ok(execution)
    }
}

impl Drop for Jpeg2000Source {
    fn drop(&mut self) {
        crate::process_affinity::abort_if_inherited(self.creator_pid);
    }
}
