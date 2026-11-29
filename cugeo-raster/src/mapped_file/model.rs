// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Requested storage cap and complete-wave sizes. Admitted source metadata is
/// retained in the cap; external metadata and opaque allocator/driver/codec
/// overhead remain separate from requested working payload.
#[derive(Clone, Copy, Debug)]
pub struct FileWarpOptions {
    pub memory_budget_bytes: usize,
    pub preferred_tile: crate::TileShape,
    pub minimum_tile: crate::TileShape,
    pub trace: bool,
    /// Known retained payload beyond declared output backings, such as owner
    /// control reservations and auxiliary device results absent from raster IO.
    pub retained_auxiliary_bytes: usize,
    /// Known payload already live while constructing the controller, excluding
    /// source metadata and the registered plan charged by their native owners.
    pub retained_creation_bytes: usize,
}

impl Default for FileWarpOptions {
    fn default() -> Self {
        Self {
            memory_budget_bytes: crate::io::ReadPolicy::default().memory_budget_bytes(),
            preferred_tile: crate::TileShape {
                width: 256,
                height: 256,
            },
            minimum_tile: crate::TileShape {
                width: 1,
                height: 1,
            },
            trace: false,
            retained_auxiliary_bytes: 0,
            retained_creation_bytes: 0,
        }
    }
}

impl FileWarpOptions {
    /// Requested host storage for the bounded pending-wave queue on a nonempty
    /// destination grid. Excludes controller, output and wave working payload.
    pub fn wave_queue_bytes(width: usize, height: usize) -> Result<usize> {
        queue::Waves::required_bytes(RasterExtent::new(width, height)?)
    }

    fn validate(self) -> Result<()> {
        if self.memory_budget_bytes == 0
            || self.preferred_tile.width == 0
            || self.preferred_tile.height == 0
            || self.minimum_tile.width == 0
            || self.minimum_tile.height == 0
            || self.minimum_tile.width > self.preferred_tile.width
            || self.minimum_tile.height > self.preferred_tile.height
        {
            return Err(Error::InvalidArgument(
                "file warp requires a positive cap and ordered nonempty tile sizes".into(),
            ));
        }
        Ok(())
    }
}

pub(crate) struct HostMap<'a> {
    pub(crate) x: &'a [f64],
    pub(crate) y: &'a [f64],
    pub(crate) status: &'a [u8],
    pub(crate) cause: fn(u8) -> PixelStatus,
    pub(crate) window: Option<PixelWindow>,
}

#[derive(Clone, Default)]
pub(crate) struct WorkingMemory {
    pub(crate) peak: usize,
    pub(crate) allocations: usize,
    pub(crate) allocated_bytes: usize,
    pub(crate) temporary_bytes: usize,
}

impl WorkingMemory {
    pub(crate) fn record(&mut self, peak: usize, count: usize, bytes: usize) -> Result<()> {
        self.peak = self.peak.max(peak);
        self.allocations = self
            .allocations
            .checked_add(count)
            .ok_or_else(|| Error::ResourceLimit("working allocation count overflows".into()))?;
        self.allocated_bytes = self
            .allocated_bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::ResourceLimit("working allocation bytes overflow".into()))?;
        Ok(())
    }
}

#[cfg_attr(not(feature = "orthorect"), allow(dead_code))]
pub(crate) struct HostWaveMemory {
    pub(crate) diagnostics_before: usize,
    pub(crate) scratch: usize,
    pub(crate) pixels: usize,
    pub(crate) staging: usize,
    pub(crate) status: usize,
    pub(crate) validity: usize,
    pub(crate) output: usize,
    pub(crate) growths: usize,
    pub(crate) releases: usize,
}

#[cfg_attr(not(feature = "orthorect"), allow(dead_code))]
impl HostWaveMemory {
    fn requests(&self) -> [(&'static str, usize, usize); 6] {
        [
            ("geometry_scratch", self.scratch, 8),
            ("reusable_dem_or_image", self.pixels, 8),
            ("native_tiff_staging", self.staging, 1),
            ("tile_status", self.status, 1),
            ("tile_validity", self.validity, 1),
            ("caller_output_tile", self.output, 1),
        ]
    }
    pub(crate) fn breakdown(
        &self,
        leases: &mut Option<crate::MemoryAdmissionLease>,
    ) -> Result<crate::ByteBreakdown> {
        crate::ByteBreakdown::named_retained(&self.requests(), leases)
    }
}

pub(crate) trait HostGeometry {
    fn sampler(&self) -> &AffinePlan;
    fn cancelled(&self) -> bool {
        false
    }
    fn creation_memory(&self) -> Result<Option<crate::io::HostMemoryInfo>> {
        Ok(None)
    }
    fn packed_native(&self) -> bool {
        false
    }
    fn retained_host_bytes(&self) -> usize {
        0
    }
    fn active_output_budget(&self) -> bool {
        false
    }
    fn diagnostic_memory(&self) -> Result<Option<crate::io::HostMemoryInfo>> {
        Ok(None)
    }
    fn diagnostic_refused(&self) -> bool {
        false
    }
    fn host_before_sample(
        &self,
        _wave: &FileWarpWave,
        _memory: &HostWaveMemory,
        _live: usize,
    ) -> Result<()> {
        Ok(())
    }
    fn host_completed(
        &self,
        _wave: &FileWarpWave,
        _status: &[PixelStatus],
        _compute: &ComputeReceipt,
        _memory: &HostWaveMemory,
    ) -> Result<()> {
        Ok(())
    }
    fn rejected(
        &self,
        _tile: PixelWindow,
        _window: Option<PixelWindow>,
        _before: usize,
        _required: usize,
        _live: usize,
    ) -> Result<()> {
        Ok(())
    }

    fn host_scratch_bytes(&self, tile: PixelWindow) -> Result<usize>;
    fn host_map<'a>(
        &self,
        tile: PixelWindow,
        scratch: &'a mut [u8],
        pixels: &mut host_storage::AlignedBytes,
        budget: usize,
        memory: &mut WorkingMemory,
    ) -> Result<HostMap<'a>>;
}

#[cfg(feature = "cuda")]
pub(crate) trait DeviceGeometry: HostGeometry {
    fn device_before_sample(
        &self,
        _wave: &FileWarpWave,
        _memory: Option<&DeviceWaveMemory>,
        _live: usize,
    ) -> Result<()> {
        Ok(())
    }
    fn prepare_device(
        &self,
        context: usize,
        pixels: usize,
        resource: Option<&crate::MemoryResource>,
        stream: usize,
        budget: usize,
    ) -> Result<Box<dyn PreparedGeometry>>;
    fn device_scratch_bytes(&self, tile: PixelWindow, budget: usize) -> Result<usize>;
    fn retry_device_storage(&self) -> bool {
        false
    }
    fn device_arena(&self) -> Option<DeviceArena> {
        None
    }
    fn device_reduction_bytes(&self, tile: PixelWindow) -> Result<usize> {
        crate::cuda::source_window::scratch_bytes(tile.width * tile.height)
    }
    fn preparation_device_bytes(&self) -> usize {
        0
    }
    fn preparation_host_bytes(&self, _tile: PixelWindow) -> Result<usize> {
        Ok(0)
    }
    fn coordinate_storage(&self) -> (usize, usize) {
        (0, 0)
    }
    fn native_image(&self) -> bool {
        true
    }
    fn take_native_staging(&self) -> host_storage::AlignedBytes {
        host_storage::AlignedBytes::default()
    }
    fn restore_native_staging(&self, _storage: host_storage::AlignedBytes) {}

    unsafe fn decode_image(
        &self,
        _window: PixelWindow,
        _scratch: crate::decode_sampling::DecodeSamplingScratch,
        _pointer: *mut std::ffi::c_void,
        _extent: usize,
        _stream: usize,
    ) -> Result<Box<dyn ImageDecode>> {
        Err(Error::Internal(
            "device image decoder is unavailable".into(),
        ))
    }
    fn device_completed(
        &self,
        _wave: &FileWarpWave,
        _status: &[u8],
        _compute: &ComputeReceipt,
        _memory: Option<&DeviceWaveMemory>,
    ) -> Result<()> {
        Ok(())
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub(crate) struct DeviceBuffer {
    pub(crate) pointer: *mut std::ffi::c_void,
    pub(crate) bytes: usize,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub(crate) struct DeviceArena {
    pub(crate) geometry: DeviceBuffer,
    pub(crate) status: DeviceBuffer,
    pub(crate) validity: DeviceBuffer,
    pub(crate) image: DeviceBuffer,
    pub(crate) image_strides: Option<[usize; 3]>,
}

#[cfg(feature = "cuda")]
pub(crate) trait ImageDecode {
    fn known_peak_bytes(&self) -> usize {
        0
    }
    fn copied_bytes(&self) -> usize {
        0
    }
    fn uploaded_bytes(&self) -> usize {
        0
    }
    fn query(&mut self) -> Result<bool>;
    fn close(&mut self) -> Result<()>;
}

#[cfg(feature = "cuda")]
#[derive(Default)]
pub(crate) struct GeometryWork {
    pub(crate) host_memory: WorkingMemory,
    pub(crate) device_memory: WorkingMemory,
    pub(crate) host_to_device_bytes: usize,
    pub(crate) device_to_host_bytes: usize,
    pub(crate) waits: usize,
}

#[cfg(feature = "cuda")]
pub(crate) struct DeviceGeometryIo {
    pub(crate) tile: PixelWindow,
    pub(crate) scratch: *mut std::ffi::c_void,
    pub(crate) scratch_bytes: usize,
    pub(crate) status: *mut u8,
    pub(crate) status_bytes: usize,
    pub(crate) stream: usize,
    pub(crate) budget: usize,
}

#[cfg(feature = "cuda")]
pub(crate) trait PreparedGeometry {
    fn preparation_counters(&self) -> Result<(usize, usize)>;
    unsafe fn enqueue(
        &self,
        io: DeviceGeometryIo,
        work: &mut GeometryWork,
    ) -> Result<Box<dyn DeviceMap>>;
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Default)]
pub(crate) struct GeometryStorage {
    pub(crate) host_geometry: usize,
    pub(crate) host_pixels: usize,
    pub(crate) terrain_staging: usize,
    pub(crate) device_terrain: usize,
    pub(crate) final_result: usize,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub(crate) struct DeviceWaveMemory {
    pub(crate) diagnostics_before: usize,
    pub(crate) geometry: GeometryStorage,
    pub(crate) image_host: usize,
    pub(crate) image_staging: usize,
    pub(crate) image_device: usize,
    pub(crate) scratch: usize,
    pub(crate) status: usize,
    pub(crate) validity: usize,
    pub(crate) output: usize,
    pub(crate) coordinate: usize,
}
#[cfg(feature = "cuda")]
impl DeviceWaveMemory {
    fn requests(&self) -> [(&'static str, usize, usize); 12] {
        [
            (
                "host_terrain_window_and_status",
                self.geometry.host_geometry,
                8,
            ),
            (
                "host_native_dem",
                self.geometry.host_pixels.max(self.image_host),
                8,
            ),
            (
                "host_tile_status_and_validity",
                self.status + self.validity,
                1,
            ),
            ("host_final_status_result", self.geometry.final_result, 8),
            (
                "native_tiff_dem_row_staging",
                self.geometry.terrain_staging.max(self.image_staging),
                1,
            ),
            (
                "cugeo_proj_device_workspace_upper_bound",
                self.coordinate,
                8,
            ),
            ("device_dem_roi", self.geometry.device_terrain, 8),
            ("device_geometry_scratch", self.scratch, 8),
            ("device_image_roi", self.image_device, 2),
            ("device_tile_status", self.status, 1),
            ("device_tile_validity", self.validity, 1),
            ("caller_device_output_tile", self.output, 2),
        ]
    }
    pub(crate) fn peak_bytes(&self) -> Result<usize> {
        crate::ByteBreakdown::named_peak(&self.requests())
    }
    pub(crate) fn breakdown(
        &self,
        leases: &mut Option<crate::MemoryAdmissionLease>,
    ) -> Result<crate::ByteBreakdown> {
        crate::ByteBreakdown::named_retained(&self.requests(), leases)
    }
}

#[cfg(feature = "cuda")]
pub(crate) trait DeviceMap {
    fn retained_host_bytes(&self) -> Result<usize> {
        Ok(0)
    }

    fn source_pixel_map(&self) -> Result<crate::cuda::SourcePixelMap>;
    fn composed_peak_bytes(&self) -> usize;
    fn geometry_result(&mut self, _work: &mut GeometryWork) -> Result<()> {
        Ok(())
    }
    fn storage(&self) -> Option<GeometryStorage> {
        None
    }
    fn source_window(&self) -> Result<Option<Option<PixelWindow>>> {
        Ok(None)
    }
    unsafe fn sample(
        &self,
        _io: crate::decode_sampling::DecodeSamplingIo,
        _source_origin: Option<(usize, usize)>,
        _stream: usize,
    ) -> Result<Option<Box<dyn FileSample>>> {
        Ok(None)
    }

    fn close(&mut self) -> Result<usize>;
}

#[cfg(feature = "cuda")]
pub(crate) trait FileSample {
    fn query(&mut self) -> Result<bool>;
    fn close(&mut self) -> Result<()>;
    fn compute(&self) -> ComputeReceipt;
}

/// One completed wave in full destination/source pixel-corner frames.
#[derive(Clone, Debug)]
pub struct FileWarpWave {
    pub destination: PixelWindow,
    pub source: Option<PixelWindow>,
    pub decoded_bytes: usize,
    pub decode_working_bytes: usize,
    pub known_peak_bytes: usize,
}

/// Requested storage and actual submitted work. Unknown foreign allocations
/// remain None. Wave trace storage is present only when requested.
#[derive(Clone, Debug)]
pub struct FileWarpReceipt {
    /// Whether submitted pixel/status writes have completed. Full-request
    /// completion also requires completed_pixels == requested_pixels.
    pub complete: bool,
    /// Cancellation stopped new atomic waves; submitted work is drained.
    pub cancelled: bool,
    pub requested_pixels: usize,
    pub submitted_pixels: usize,
    /// Pixels in safely completed atomic waves; excludes a failing wave.
    pub completed_pixels: usize,
    pub wave_count: usize,
    pub split_count: usize,
    pub resource_retry_count: usize,
    pub last_rejected_destination: Option<PixelWindow>,
    pub last_rejected_source: Option<PixelWindow>,
    pub known_peak_bytes: usize,
    pub working_peak_bytes: usize,
    pub retained_output_bytes: Option<usize>,
    pub retained_auxiliary_bytes: usize,
    pub source_codec: &'static str,
    /// Packed requested ROI payload; vendor-internal decoded work is unknown.
    pub decoded_bytes: usize,
    /// Peak known decoder records and device/pinned callback requests.
    pub codec_known_peak_bytes: usize,
    pub codec_device_copy_bytes: usize,
    /// Vendor-internal H2D transfers; None when the codec does not expose them.
    pub codec_host_to_device_bytes: Option<usize>,
    pub source_metadata: Option<crate::io::HostMemoryInfo>,
    pub controller_creation: Option<crate::io::HostMemoryInfo>,
    pub geometry_creation: Option<crate::io::HostMemoryInfo>,
    pub grid_creation: Option<crate::io::HostMemoryInfo>,
    pub host_to_device_bytes: usize,
    pub device_to_host_bytes: usize,
    pub host_wait_count: usize,
    pub foreign_host_bytes: Option<usize>,
    pub foreign_device_bytes: Option<usize>,
    pub foreign_pinned_bytes: Option<usize>,
    pub retained_coordinate_bytes: usize,
    pub external_coordinate_span_bytes: usize,
    pub waves: Option<Vec<FileWarpWave>>,
    pub compute: Option<ComputeReceipt>,
}

impl FileWarpReceipt {
    fn new(trace: bool, retained_output_bytes: Option<usize>, source: &FileSource) -> Self {
        let jpeg2000 = matches!(source, FileSource::Jpeg2000(_));
        Self {
            complete: false,
            cancelled: false,
            requested_pixels: 0,
            submitted_pixels: 0,
            completed_pixels: 0,
            wave_count: 0,
            split_count: 0,
            resource_retry_count: 0,
            last_rejected_destination: None,
            last_rejected_source: None,
            known_peak_bytes: 0,
            working_peak_bytes: 0,
            retained_output_bytes,
            retained_auxiliary_bytes: 0,
            source_codec: if jpeg2000 { "jpeg2000" } else { "tiff" },
            source_metadata: None,
            controller_creation: None,
            geometry_creation: None,
            grid_creation: None,
            decoded_bytes: 0,
            codec_known_peak_bytes: 0,
            codec_device_copy_bytes: 0,
            codec_host_to_device_bytes: if jpeg2000 { None } else { Some(0) },
            host_to_device_bytes: 0,
            device_to_host_bytes: 0,
            host_wait_count: 0,
            foreign_host_bytes: Some(0),
            foreign_device_bytes: Some(0),
            foreign_pinned_bytes: Some(0),
            retained_coordinate_bytes: 0,
            external_coordinate_span_bytes: 0,
            waves: trace.then(Vec::new),
            compute: None,
        }
    }

    fn trace_bytes(&self) -> usize {
        self.waves.as_ref().map_or(0, |waves| {
            waves.capacity() * std::mem::size_of::<FileWarpWave>()
        })
    }

    fn reserve_trace(&mut self, budget: usize, retained: usize) -> Result<(usize, usize)> {
        if let Some(waves) = &mut self.waves {
            if waves.len() < waves.capacity() {
                return Ok((0, 0));
            }
            let old = waves.capacity() * std::mem::size_of::<FileWarpWave>();
            let new = (waves.len() + 1)
                .checked_mul(std::mem::size_of::<FileWarpWave>())
                .ok_or_else(|| Error::ResourceLimit("file trace extent overflows".into()))?;
            if retained
                .checked_add(old)
                .and_then(|n| n.checked_add(new))
                .is_none_or(|n| n > budget)
            {
                return Err(Error::ResourceLimit(
                    "file trace growth exceeds remaining capacity".into(),
                ));
            }
            waves
                .try_reserve_exact(1)
                .map_err(|_| Error::ResourceLimit("file trace allocation".into()))?;
            let allocated = waves.capacity() * std::mem::size_of::<FileWarpWave>();
            self.known_peak_bytes = self.known_peak_bytes.max(retained + old + allocated);
            return Ok((1, allocated));
        }
        Ok((0, 0))
    }

    fn append(&mut self, wave: FileWarpWave) -> Result<()> {
        if let Some(waves) = &mut self.waves {
            if waves.len() == waves.capacity() {
                return Err(Error::Internal(
                    "file trace commit has no reserved slot".into(),
                ));
            }
            waves.push(wave);
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct FileWarpError {
    pub error: Error,
    pub receipt: Box<FileWarpReceipt>,
}

impl std::fmt::Display for FileWarpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)
    }
}
impl std::error::Error for FileWarpError {}

/// Native file composition retaining the geometry plan and selected dataset.
/// Indexes are one-based and preserve order/repetition. Geometry and sampling
/// share the full selected-image frame; source windows include all contributors.
pub struct FileWarp {
    geometry: Arc<ReprojectPlan>,
    controller: FileController,
}

#[derive(Clone)]
pub(crate) enum FileSource {
    Dataset(Arc<crate::io::Dataset>),
    #[cfg(feature = "orthorect")]
    Native(Arc<crate::RasterSource>),
    Jpeg2000(Arc<Jpeg2000FileSource>),
}

pub(crate) struct FileController {
    source: FileSource,
    image_index: usize,
    indexes: Box<[u32]>,
    options: FileWarpOptions,
    creation: Option<crate::io::host_memory::HostAdmission>,
    _host_leases: crate::tiff::writer_session::WriterVec<crate::MemoryAdmissionLease>,
}

impl FileWarp {
    pub fn new(
        geometry: Arc<ReprojectPlan>,
        source: FileWarpSource<'_>,
        image_index: usize,
        indexes: Option<&[u32]>,
        options: FileWarpOptions,
    ) -> Result<Self> {
        let controller = FileController::new(
            source,
            image_index,
            indexes,
            geometry.source_shape(),
            geometry.raster_schema(),
            geometry.retained_host_bytes()?,
            options,
        )?;
        Ok(Self {
            geometry,
            controller,
        })
    }
}

impl FileController {
    #[cfg(feature = "orthorect")]
    pub(crate) fn construction_scope(&self) -> Result<crate::io::host_memory::HostScope> {
        self.creation
            .as_ref()
            .ok_or_else(|| Error::Internal("missing controller admission".into()))?
            .enter()
    }
    fn retained_source_bytes(&self) -> Result<usize> {
        crate::io::host_memory::add(
            self.options.retained_auxiliary_bytes,
            self.source.memory()?.map_or(0, |info| info.retained_bytes),
        )
    }

    #[cfg(feature = "orthorect")]
    pub(crate) fn prepare_diagnostics<T>(
        &self,
        live: usize,
        fixed: usize,
        build: impl FnMut(Option<crate::MemoryAdmissionLease>, &crate::MemoryAdmission) -> Result<T>,
    ) -> Result<(T, crate::io::host_memory::HostAdmission)> {
        use crate::io::host_memory::{add, HostAdmission};
        HostAdmission::prepare(
            self.options.memory_budget_bytes,
            add(
                live,
                add(self.retained_host_bytes()?, self.retained_source_bytes()?)?,
            )?,
            0,
            fixed,
            build,
        )
    }

    pub(crate) fn creation_memory(&self) -> Result<crate::io::HostMemoryInfo> {
        self.creation
            .as_ref()
            .ok_or_else(|| Error::Internal("file controller has no construction admission".into()))?
            .info()
    }

    fn retained_host_bytes(&self) -> Result<usize> {
        self.creation_memory().map(|memory| memory.retained_bytes)
    }

    pub(crate) fn new(
        source: FileWarpSource<'_>,
        image_index: usize,
        indexes: Option<&[u32]>,
        source_size: (usize, usize),
        schema: (crate::DataType, usize),
        geometry_bytes: usize,
        options: FileWarpOptions,
    ) -> Result<Self> {
        let source = match source {
            FileWarpSource::Tiff(source) => FileSource::Dataset(source),
            FileWarpSource::Jpeg2000(source) => {
                FileSource::Jpeg2000(Arc::new(Jpeg2000FileSource::prepare(
                    source,
                    options.memory_budget_bytes,
                    crate::io::host_memory::add(options.retained_creation_bytes, geometry_bytes)?,
                )?))
            }
        };
        Self::from_source(
            source,
            image_index,
            indexes,
            source_size,
            schema,
            geometry_bytes,
            options,
        )
    }

    #[cfg(feature = "orthorect")]
    pub(crate) fn native(
        source: Arc<crate::RasterSource>,
        image_index: usize,
        source_size: (usize, usize),
        schema: (crate::DataType, usize),
        options: FileWarpOptions,
    ) -> Result<Self> {
        Self::from_source(
            FileSource::Native(source),
            image_index,
            None,
            source_size,
            schema,
            0,
            options,
        )
    }

    fn from_source(
        source: FileSource,
        image_index: usize,
        indexes: Option<&[u32]>,
        source_size: (usize, usize),
        schema: (crate::DataType, usize),
        geometry_bytes: usize,
        options: FileWarpOptions,
    ) -> Result<Self> {
        options.validate()?;
        let (width, height, source_bands, source_dtype) = source.schema(image_index)?;
        let (dtype, bands) = schema;
        if source_size != (width, height) || source_dtype != dtype {
            return Err(Error::InvalidArgument(
                "file source shape/type differs from geometry".into(),
            ));
        }
        use crate::io::host_memory::{add, HostAdmission};
        use crate::tiff::writer_session::{writer_vec, writer_workspace};
        let metadata = source.memory()?.map_or(0, |info| info.retained_bytes);
        let retained = add(
            add(options.retained_creation_bytes, metadata)?,
            geometry_bytes,
        )?;
        let fixed = add(
            std::mem::size_of::<Self>(),
            crate::band_selection::checked_map_span(bands)?,
        )?;
        let (mut controller, admission) = HostAdmission::prepare(
            options.memory_budget_bytes,
            retained,
            0,
            fixed,
            |fixed, admission| {
                let mut leases = writer_vec(0)?;
                if let Some(fixed) = fixed {
                    leases.push(fixed)?;
                }
                let _selection_control =
                    writer_workspace(std::mem::size_of::<crate::band_selection::BandSelection>())?;
                let info = admission.info()?;
                let available = info
                    .capacity_bytes
                    .checked_sub(info.current_bytes)
                    .ok_or_else(|| {
                        Error::Internal("file construction admission exceeds capacity".into())
                    })?;
                let selected = crate::band_selection::BandSelection::new(
                    source_bands,
                    indexes,
                    width,
                    height,
                    dtype,
                    available,
                )?;
                // This private construction gate cannot change while selection
                // validates and allocates its bounded immutable map.
                let map_lease = writer_workspace(if selected.is_identity() {
                    0
                } else {
                    selected.map_span_bytes()
                })?;
                if selected.output_bands() != bands {
                    return Err(Error::InvalidArgument(
                        "file band selection differs from geometry".into(),
                    ));
                }
                if !matches!(source, FileSource::Jpeg2000(_)) {
                    for mask in source.tiff()?.scoped_mask_sources(image_index)? {
                        if !matches!(
                            mask.kind,
                            crate::io::MaskSourceKind::AllValid | crate::io::MaskSourceKind::Nodata
                        ) {
                            return Err(Error::Unsupported(
                                "missing capability: per-band/alpha masks in file warp".into(),
                            ));
                        }
                    }
                }
                let mut owned = Vec::new();
                owned
                    .try_reserve_exact(bands)
                    .map_err(|_| Error::ResourceLimit("file band selection allocation".into()))?;
                for i in 0..bands {
                    owned.push(selected.source_index(i).expect("validated selection") + 1);
                }
                drop(selected);
                drop(map_lease);
                Ok(Self {
                    source: source.clone(),
                    image_index,
                    indexes: owned.into_boxed_slice(),
                    options,
                    creation: None,
                    _host_leases: leases,
                })
            },
        )?;
        controller.creation = Some(admission);
        Ok(controller)
    }
}
