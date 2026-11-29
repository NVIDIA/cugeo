// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::decode_sampling::DecodeSamplingScratch;
use crate::mapped_file::{
    DeviceArena, DeviceBuffer, DeviceGeometry, DeviceMap, GeometryWork, PreparedGeometry,
};
use std::ffi::c_void;
use std::rc::Rc;

struct DeviceFileGeometry<'a> {
    file: Arc<OrthorectifyFilePlan>,
    ortho: Rc<crate::ortho_cuda::OrthorectifyPrepared>,
    decoder: Rc<RefCell<OrthorectifyPreparedImageDecoder>>,
    sampler: crate::AffinePlan,
    state: Rc<RefCell<DeviceFileState>>,
    arena: DeviceArena,
    terrain: DeviceBuffer,
    cancellation: Option<&'a OrthorectifyCancellation>,
    coordinate_bytes: usize,
}

struct DeviceFileState {
    diagnostics: FileDiagnostics,
    buffers: OrthorectifyHostBuffers,
    geometry: Option<crate::ortho::OrthorectifyGeometryReceipt>,
    dem_read: Option<DiagnosticRecord<FileWindowReceipt>>,
    pending: Option<DiagnosticRecord<(Option<FileWindowReceipt>, ByteBreakdown)>>,
    sample_result: Option<(OrthorectifyReceipt, ComputeReceipt)>,
    timings: OrthorectifyTileTimings,
    tiles: DeviceTileRecords,
    probes: WriterVec<OrthorectifyPlanningProbeReceipt>,
    sampler_totals: [usize; 3],
}

enum DeviceTileRecords {
    Basic(WriterVec<OrthorectifyDeviceFileTileReceipt>),
    Detailed(WriterVec<OrthorectifyDeviceFileTileReceiptV2>),
}
impl DeviceTileRecords {
    fn reserve(&mut self) -> Result<()> {
        match self {
            Self::Basic(v) => v.reserve_for(1),
            Self::Detailed(v) => v.reserve_for(1),
        }
    }
    fn push(&mut self, tile: OrthorectifyDeviceFileTileReceiptV2) -> Result<()> {
        match self {
            Self::Basic(v) => v.push(tile.into()),
            Self::Detailed(v) => v.push(tile),
        }
    }
}

struct PreparedFileGeometry {
    file: Arc<OrthorectifyFilePlan>,
    ortho: Rc<crate::ortho_cuda::OrthorectifyPrepared>,
    state: Rc<RefCell<DeviceFileState>>,
    terrain: DeviceBuffer,
}

struct FileGeometryMap {
    geometry: crate::ortho_cuda::OrthorectifyCudaGeometry,
    state: Rc<RefCell<DeviceFileState>>,
    peak: usize,
    storage: crate::mapped_file::GeometryStorage,
}

impl HostGeometry for DeviceFileGeometry<'_> {
    fn diagnostic_memory(&self) -> Result<Option<crate::io::HostMemoryInfo>> {
        self.state.borrow().diagnostics.info().map(Some)
    }
    fn diagnostic_refused(&self) -> bool {
        self.state.borrow().diagnostics.refused.get()
    }
    fn sampler(&self) -> &crate::AffinePlan {
        &self.sampler
    }
    fn cancelled(&self) -> bool {
        self.cancellation
            .is_some_and(OrthorectifyCancellation::is_cancelled)
    }
    fn active_output_budget(&self) -> bool {
        true
    }
    fn packed_native(&self) -> bool {
        true
    }
    fn retained_host_bytes(&self) -> usize {
        self.state.borrow().buffers.retained_bytes()
    }
    fn host_scratch_bytes(&self, _tile: PixelWindow) -> Result<usize> {
        Err(Error::Unsupported(
            "device file geometry requires CUDA execution".into(),
        ))
    }
    fn host_map<'a>(
        &self,
        _tile: PixelWindow,
        _scratch: &'a mut [u8],
        _pixels: &mut AlignedBytes,
        _budget: usize,
        _memory: &mut WorkingMemory,
    ) -> Result<HostMap<'a>> {
        Err(Error::Unsupported(
            "device file geometry requires CUDA execution".into(),
        ))
    }
    fn rejected(
        &self,
        tile: PixelWindow,
        window: Option<PixelWindow>,
        before: usize,
        required: usize,
        live: usize,
    ) -> Result<()> {
        let mut state = self.state.borrow_mut();
        state.buffers.release_all();
        if state.dem_read.is_some() {
            let DeviceFileState {
                diagnostics,
                probes,
                ..
            } = &mut *state;
            let record = diagnostics.record(live, |leases| {
                probes.reserve_for(1)?;
                Ok((
                    ByteBreakdown::named_retained(
                        &[("file_wave_known_storage", before, 1)],
                        leases,
                    )?,
                    ByteBreakdown::named_retained(
                        &[("file_wave_known_storage", required, 1)],
                        leases,
                    )?,
                ))
            })?;
            let (admitted_bytes_before_image, required_bytes) = state.diagnostics.keep(record)?;
            let dem = state.dem_read.take().unwrap();
            let dem_read = state.diagnostics.keep(dem)?;
            let timings = state.timings;
            state.probes.push(OrthorectifyPlanningProbeReceipt {
                tile: ortho_tile(tile),
                dem_read,
                image_window: window,
                admitted_bytes_before_image,
                required_bytes,
                timings,
            })?;
        }
        Ok(())
    }
}

impl DeviceGeometry for DeviceFileGeometry<'_> {
    fn device_before_sample(
        &self,
        wave: &crate::FileWarpWave,
        memory: Option<&crate::mapped_file::DeviceWaveMemory>,
        live: usize,
    ) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let DeviceFileState {
            diagnostics, tiles, ..
        } = &mut *state;
        let pending = diagnostics.record(live, |leases| {
            tiles.reserve()?;
            let image = wave
                .source
                .map(|window| {
                    if self.native_image() {
                        let mut read = file_window_receipt(
                            &self.file.image,
                            self.file.options.image_index,
                            window,
                            wave.decoded_bytes,
                            &[
                                byte_order_conversion(&self.file.image, self.sampler.dtype.into()),
                                "; explicit host-to-device staging before CUDA sampling",
                            ],
                            0,
                            leases,
                        )?;
                        read.host_to_device_bytes = wave.decoded_bytes;
                        Ok(read)
                    } else {
                        #[cfg(feature = "nvtiff")]
                        {
                            let [row, pixel, band] = self.arena.image_strides.unwrap_or([
                                window.width * self.sampler.bands * self.sampler.dtype.size(),
                                self.sampler.bands * self.sampler.dtype.size(),
                                self.sampler.dtype.size(),
                            ]);
                            device_file_window_receipt(
                                &self.file.image,
                                self.file.options.image_index,
                                window,
                                wave.decoded_bytes,
                                Layout::classify(
                                    window.width,
                                    window.height,
                                    self.sampler.bands,
                                    row,
                                    pixel,
                                    band,
                                    self.sampler.dtype,
                                )?,
                                0,
                                leases,
                            )
                        }
                        #[cfg(not(feature = "nvtiff"))]
                        Err(Error::Unsupported(
                            "nvTIFF file diagnostics unavailable".into(),
                        ))
                    }
                })
                .transpose()?;
            Ok((
                image,
                memory
                    .ok_or_else(|| Error::Internal("device memory facts missing".into()))?
                    .breakdown(leases)?,
            ))
        })?;
        state.pending = Some(pending);
        Ok(())
    }
    fn prepare_device(
        &self,
        context: usize,
        pixels: usize,
        _resource: Option<&crate::MemoryResource>,
        _stream: usize,
        _budget: usize,
    ) -> Result<Box<dyn PreparedGeometry>> {
        crate::cuda::require_context(context)?;
        if pixels > self.ortho.maximum_pixels() {
            return Err(Error::ResourceLimit(
                "file wave exceeds prepared geometry capacity".into(),
            ));
        }
        Ok(Box::new(PreparedFileGeometry {
            file: self.file.clone(),
            ortho: self.ortho.clone(),
            state: self.state.clone(),
            terrain: self.terrain,
        }))
    }
    fn device_scratch_bytes(&self, tile: PixelWindow, _budget: usize) -> Result<usize> {
        Ok(self.ortho.scratch_layout(ortho_tile(tile))?.bytes)
    }
    fn device_arena(&self) -> Option<DeviceArena> {
        Some(self.arena)
    }
    fn device_reduction_bytes(&self, _tile: PixelWindow) -> Result<usize> {
        Ok(0)
    }
    fn preparation_device_bytes(&self) -> usize {
        self.coordinate_bytes
    }
    fn take_native_staging(&self) -> AlignedBytes {
        std::mem::take(&mut self.state.borrow_mut().buffers.pixels)
    }
    fn restore_native_staging(&self, storage: AlignedBytes) {
        self.state.borrow_mut().buffers.pixels = storage;
    }
    fn native_image(&self) -> bool {
        matches!(
            *self.decoder.borrow(),
            OrthorectifyPreparedImageDecoder::NativeTiff
        )
    }
    unsafe fn decode_image(
        &self,
        window: PixelWindow,
        scratch: DecodeSamplingScratch,
        pointer: *mut c_void,
        extent: usize,
        stream: usize,
    ) -> Result<Box<dyn crate::mapped_file::ImageDecode>> {
        match &mut *self.decoder.borrow_mut() {
            #[cfg(feature = "nvtiff")]
            OrthorectifyPreparedImageDecoder::NvTiff(decoder) => Ok(Box::new(decoder.enqueue(
                Some([window.x, window.y, window.width, window.height]),
                pointer,
                extent,
                window.width,
                window.height,
                scratch.bands,
                scratch.row_stride_bytes,
                scratch.pixel_stride_bytes,
                scratch.band_stride_bytes,
                scratch.dtype as u32,
                stream,
            )?)),
            _ => Err(Error::Internal(
                "file image decoder selection differs from native admission".into(),
            )),
        }
    }
    fn device_completed(
        &self,
        wave: &crate::FileWarpWave,
        status: &[u8],
        _compute: &ComputeReceipt,
        memory: Option<&crate::mapped_file::DeviceWaveMemory>,
    ) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let geometry = state
            .geometry
            .take()
            .ok_or_else(|| Error::Internal("device file geometry receipt is missing".into()))?;
        let (result, compute) = state
            .sample_result
            .take()
            .ok_or_else(|| Error::Internal("file sample receipt is missing".into()))?;
        let strides = wave.source.map(|window| {
            self.arena.image_strides.unwrap_or([
                window.width * self.sampler.bands * self.sampler.dtype.size(),
                self.sampler.bands * self.sampler.dtype.size(),
                self.sampler.dtype.size(),
            ])
        });
        let native = self.native_image();
        let pending = state
            .pending
            .take()
            .ok_or_else(|| Error::Internal("device diagnostics were not admitted".into()))?;
        let (image_read, bytes) = state.diagnostics.keep(pending)?;
        let mut timings = state.timings;
        timings.sampling_ns = compute.total_time_ns;
        let dem = state.dem_read.take();
        let dem_read = dem.map(|dem| state.diagnostics.keep(dem)).transpose()?;
        let h2d = dem_read.as_ref().map_or(0, |r| r.host_to_device_bytes)
            + image_read.as_ref().map_or(0, |r| r.host_to_device_bytes);
        let result_bytes = self.ortho.scratch_layout(geometry.tile)?.result_bytes;
        let memory = memory
            .ok_or_else(|| Error::Internal("device file wave memory receipt is missing".into()))?;
        state.sampler_totals[0] += compute.layout_conversion_bytes;
        state.sampler_totals[1] += compute.copy_bytes;
        state.sampler_totals[2] += compute.device_to_device_transfer_bytes;
        state.tiles.push(OrthorectifyDeviceFileTileReceiptV2{diagnostic_retained_bytes:memory.diagnostics_before,tile:geometry.tile,dem_read,image_read,decoded_image_strides:strides,
            geometry:"cuda-terrain-cugeo-proj-rpc-exact-roi",sampler:"cuda-owned-exact-roi",bytes,
            host_to_device_bytes:h2d,device_to_host_bytes:result_bytes+compute.device_to_host_transfer_bytes+status.len()+memory.validity,
            synchronization:if native {"geometry-result-stream-sync; native-image-read-and-h2d; final-sample-and-auxiliary-stream-sync"}
                else {"geometry-result-stream-sync; final-sample-and-auxiliary-stream-sync"},fallback:None,
            sampler_compute:compute.clone(),result,timings})?;
        Ok(())
    }
}

impl PreparedGeometry for PreparedFileGeometry {
    fn preparation_counters(&self) -> Result<(usize, usize)> {
        Ok((0, 0))
    }
    unsafe fn enqueue(
        &self,
        io: crate::mapped_file::DeviceGeometryIo,
        work: &mut GeometryWork,
    ) -> Result<Box<dyn DeviceMap>> {
        let crate::mapped_file::DeviceGeometryIo {
            tile,
            scratch,
            scratch_bytes: extent,
            status,
            status_bytes,
            stream,
            budget,
        } = io;
        let mut state = self.state.borrow_mut();
        state.geometry = None;
        state.dem_read = None;
        state.pending = None;
        state.diagnostics.refused.set(false);
        state.timings = OrthorectifyTileTimings::default();
        let tile = ortho_tile(tile);
        let layout = self.file.ortho.geometry_host_scratch_layout(tile)?;
        let geometry_bytes = AlignedBytes::allocation_bytes_for(layout.bytes)?;
        if geometry_bytes > budget {
            return Err(Error::ResourceLimit(
                "file terrain projection scratch exceeds capacity".into(),
            ));
        }
        if state.buffers.retained_bytes() > budget {
            state.buffers.release_all();
        }
        if state.buffers.geometry.ensure(layout.bytes)? {
            state.buffers.allocation_growths += 1;
        }
        let started = Instant::now();
        let window = crate::ortho::terrain_window_host_from_scratch(
            &self.file.ortho,
            tile,
            layout,
            state.buffers.geometry.as_mut_bytes(),
        )?;
        state.timings.terrain_window_ns = elapsed_ns(started);
        let sample_type = validate_dem_dtype(
            source_image(&self.file.dem, self.file.options.dem_image_index, "DEM")?,
            self.file.ortho.terrain().options().dtype,
        )?;
        let dem_bytes = window
            .map(|w| decoded_bytes(w.width, w.height, 1, sample_type.size()))
            .transpose()?
            .unwrap_or(sample_type.size());
        let staging = window
            .map(|w| {
                self.file
                    .dem
                    .native_window_temporary_bytes(self.file.options.dem_image_index, w)
            })
            .transpose()?
            .unwrap_or(0);
        let host_dem = AlignedBytes::allocation_bytes_for(dem_bytes)?;
        let base = extent
            .checked_add(tile.width * tile.height)
            .and_then(|n| n.checked_add(dem_bytes))
            .and_then(|n| n.checked_add(geometry_bytes + host_dem + staging))
            .ok_or_else(|| Error::ResourceLimit("file terrain map extent overflows".into()))?;
        if dem_bytes > self.terrain.bytes {
            return Err(Error::Buffer(
                "file terrain window exceeds caller arena".into(),
            ));
        }
        if base > budget {
            return Err(Error::ResourceLimit(
                "file terrain window exceeds wave capacity".into(),
            ));
        }
        if state.buffers.pixels.ensure(dem_bytes)? {
            state.buffers.allocation_growths += 1;
        }
        let retained = state.buffers.retained_bytes();
        if retained + dem_bytes + extent + tile.width * tile.height + staging > budget {
            return Err(Error::ResourceLimit(
                "retained file terrain pool exceeds capacity".into(),
            ));
        }
        work.host_memory
            .record(retained + staging, usize::from(staging != 0), staging)?;
        let terrain_window = window.unwrap_or(PixelWindow {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        });
        if let Some(window) = window {
            let diagnostic = state.diagnostics.info()?.retained_bytes;
            let live = self
                .file
                .options
                .budget_bytes
                .checked_sub(budget)
                .and_then(|n| n.checked_sub(diagnostic))
                .and_then(|n| n.checked_add(state.buffers.retained_bytes()))
                .and_then(|n| n.checked_add(extent + status_bytes + dem_bytes))
                .and_then(|n| n.checked_add(staging))
                .and_then(|n| {
                    n.checked_add(
                        crate::ortho_cuda::OrthorectifyCudaExecution::result_transfer_bytes(),
                    )
                })
                .ok_or_else(|| {
                    Error::ResourceLimit("device file metadata extent overflows".into())
                })?;
            let record = state.diagnostics.record(live, |leases| {
                file_window_receipt(
                    &self.file.dem,
                    self.file.options.dem_image_index,
                    window,
                    dem_bytes,
                    &cuda_terrain_conversion(&self.file.dem, sample_type),
                    0,
                    leases,
                )
            })?;
            state.dem_read = Some(record);
            let started = Instant::now();
            read_native_packed(
                &self.file.dem,
                self.file.options.dem_image_index,
                window,
                sample_type,
                1,
                &mut state.buffers.pixels.as_mut_bytes()[..dem_bytes],
            )?;
            state.dem_read.as_mut().unwrap().value.elapsed_ns = elapsed_ns(started);
        } else {
            state.buffers.pixels.as_mut_bytes()[..dem_bytes].fill(0);
        }
        crate::cuda::require_device_span(
            self.ortho.context(),
            self.terrain.pointer as usize,
            dem_bytes,
        )?;
        crate::cuda::cuda_copy_async(
            self.terrain.pointer,
            state.buffers.pixels.as_bytes().as_ptr().cast(),
            dem_bytes,
            1,
            stream,
            "stage file terrain window",
        )?;
        work.host_to_device_bytes += dem_bytes;
        if let Some(read) = &mut state.dem_read {
            read.value.host_to_device_bytes = dem_bytes;
        }
        let terrain = crate::ortho_cuda::OrthorectifyCudaTerrain::from_raw(
            self.terrain.pointer,
            self.terrain.bytes,
            terrain_window.width,
            terrain_window.height,
            terrain_window.width * sample_type.size(),
            sample_type.size(),
            self.file.ortho.terrain().options().dtype,
            std::ptr::null(),
            0,
            (terrain_window.x, terrain_window.y),
        )?;
        let started = Instant::now();
        let geometry = self.ortho.enqueue_geometry(
            terrain,
            tile,
            scratch,
            extent,
            status,
            status_bytes,
            stream,
        )?;
        geometry.wait()?;
        state.geometry = Some(geometry.receipt()?);
        state.timings.geometry_ns = elapsed_ns(started);
        work.device_to_host_bytes += geometry.scratch_layout().result_bytes;
        work.waits += 1;
        Ok(Box::new(FileGeometryMap {
            geometry,
            state: self.state.clone(),
            peak: retained + dem_bytes + extent + status_bytes,
            storage: crate::mapped_file::GeometryStorage {
                host_geometry: state.buffers.geometry.capacity_bytes(),
                host_pixels: state.buffers.pixels.capacity_bytes(),
                terrain_staging: staging,
                device_terrain: dem_bytes,
                final_result: crate::ortho_cuda::OrthorectifyCudaExecution::result_transfer_bytes(),
            },
        }))
    }
}

impl DeviceMap for FileGeometryMap {
    fn source_pixel_map(&self) -> Result<crate::cuda::SourcePixelMap> {
        self.geometry.source_pixel_map()
    }
    fn composed_peak_bytes(&self) -> usize {
        self.peak
    }
    fn storage(&self) -> Option<crate::mapped_file::GeometryStorage> {
        Some(self.storage)
    }
    fn source_window(&self) -> Result<Option<Option<PixelWindow>>> {
        Ok(Some(self.geometry.result()?.source_window))
    }
    fn close(&mut self) -> Result<usize> {
        self.geometry.close_current()?;
        Ok(0)
    }
    unsafe fn sample(
        &self,
        io: crate::decode_sampling::DecodeSamplingIo,
        origin: Option<(usize, usize)>,
        stream: usize,
    ) -> Result<Option<Box<dyn crate::mapped_file::FileSample>>> {
        let tile = self.geometry.tile();
        let result = self.geometry.result()?;
        let (width, height) = result.source_window.map_or((0, 0), |w| (w.width, w.height));
        let sample_io = crate::ortho_cuda::OrthorectifyCudaSampleIo::from_raw(
            io.decode_scratch,
            io.decode_scratch_extent,
            width,
            height,
            io.decode_scratch_row_stride,
            io.decode_scratch_pixel_stride,
            io.decode_scratch_band_stride,
            std::ptr::null(),
            0,
            io.destination,
            io.destination_extent,
            tile.width,
            tile.height,
            io.destination_row_stride,
            io.destination_pixel_stride,
            io.destination_band_stride,
            io.destination_validity,
            io.destination_validity_extent,
            io.status,
            io.status_extent,
        );
        Ok(Some(Box::new(FileSampleExecution {
            inner: self.geometry.sample(sample_io, origin, stream)?,
            state: self.state.clone(),
        })))
    }
}

struct FileSampleExecution {
    inner: crate::ortho_cuda::OrthorectifyCudaExecution,
    state: Rc<RefCell<DeviceFileState>>,
}
impl crate::mapped_file::FileSample for FileSampleExecution {
    fn query(&mut self) -> Result<bool> {
        self.inner.query()
    }
    fn close(&mut self) -> Result<()> {
        self.inner.close()?;
        self.state.borrow_mut().sample_result =
            Some((self.inner.result()?, self.inner.compute_receipt().clone()));
        Ok(())
    }
    fn compute(&self) -> ComputeReceipt {
        self.inner.compute_receipt().clone()
    }
}

#[cfg(feature = "nvtiff")]
impl crate::mapped_file::ImageDecode for crate::nvtiff::NvTiffDecode {
    fn query(&mut self) -> Result<bool> {
        self.query()
    }
    fn close(&mut self) -> Result<()> {
        self.close()
    }
}
