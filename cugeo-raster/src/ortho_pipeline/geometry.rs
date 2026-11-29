// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::mapped_file::{HostGeometry, HostMap, WorkingMemory};
use std::cell::RefCell;

struct HostFileGeometry<'a> {
    file: &'a OrthorectifyFilePlan,
    sampler: crate::AffinePlan,
    cancellation: Option<&'a OrthorectifyCancellation>,
    retained_host: usize,
    state: RefCell<HostFileState>,
}

struct HostFileState {
    diagnostics: FileDiagnostics,
    geometry: Option<crate::ortho::OrthorectifyGeometryReceipt>,
    dem_read: Option<DiagnosticRecord<FileWindowReceipt>>,
    pending: Option<DiagnosticRecord<(Option<FileWindowReceipt>, ByteBreakdown)>>,
    timings: OrthorectifyTileTimings,
    tiles: WriterVec<OrthorectifyFileTileReceipt>,
    probes: WriterVec<OrthorectifyPlanningProbeReceipt>,
}

fn ortho_tile(tile: PixelWindow) -> OrthorectifyTile {
    OrthorectifyTile {
        x: tile.x,
        y: tile.y,
        width: tile.width,
        height: tile.height,
    }
}

fn file_sampler(plan: &OrthorectifyPlan) -> Result<crate::AffinePlan> {
    let options = plan.options();
    crate::AffinePlan::new(
        options.source_width(),
        options.source_height(),
        options.destination().width(),
        options.destination().height(),
        options.bands(),
        options.dtype(),
        [0., 1., 0., 0., 0., 1.],
        *options.image_options(),
    )
}

impl<'a> HostFileGeometry<'a> {
    fn new(
        file: &'a OrthorectifyFilePlan,
        cancellation: Option<&'a OrthorectifyCancellation>,
        live: usize,
        retained_host: usize,
    ) -> Result<Self> {
        Ok(Self {
            file,
            sampler: file_sampler(&file.ortho)?,
            cancellation,
            retained_host,
            state: RefCell::new(HostFileState {
                diagnostics: FileDiagnostics::new(
                    &file.controller,
                    live,
                    std::mem::size_of::<Self>(),
                )?,
                geometry: None,
                dem_read: None,
                pending: None,
                timings: OrthorectifyTileTimings::default(),
                tiles: WriterVec::empty(),
                probes: WriterVec::empty(),
            }),
        })
    }
}

impl HostGeometry for HostFileGeometry<'_> {
    fn diagnostic_memory(&self) -> Result<Option<crate::io::HostMemoryInfo>> {
        self.state.borrow().diagnostics.info().map(Some)
    }
    fn retained_host_bytes(&self) -> usize {
        self.retained_host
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
    fn packed_native(&self) -> bool {
        true
    }

    fn active_output_budget(&self) -> bool {
        true
    }
    fn host_scratch_bytes(&self, tile: PixelWindow) -> Result<usize> {
        Ok(self
            .file
            .ortho
            .geometry_host_scratch_layout(ortho_tile(tile))?
            .bytes)
    }
    fn host_map<'a>(
        &self,
        tile: PixelWindow,
        scratch: &'a mut [u8],
        pixels: &mut AlignedBytes,
        budget: usize,
        memory: &mut WorkingMemory,
    ) -> Result<HostMap<'a>> {
        let mut state = self.state.borrow_mut();
        state.geometry = None;
        state.dem_read = None;
        state.pending = None;
        state.diagnostics.refused.set(false);
        state.timings = OrthorectifyTileTimings::default();
        let plan = &self.file.ortho;
        let tile = ortho_tile(tile);
        let layout = plan.geometry_host_scratch_layout(tile)?;
        let started = Instant::now();
        let window = crate::ortho::terrain_window_host_from_scratch(plan, tile, layout, scratch)?;
        state.timings.terrain_window_ns = elapsed_ns(started);
        if let Some(window) = window {
            let sample_type = validate_dem_dtype(
                source_image(&self.file.dem, self.file.options.dem_image_index, "DEM")?,
                plan.terrain().options().dtype,
            )?;
            let bytes = decoded_bytes(window.width, window.height, 1, sample_type.size())?;
            let staging = self
                .file
                .dem
                .native_window_temporary_bytes(self.file.options.dem_image_index, window)?;
            if bytes
                .checked_add(7)
                .map(|n| n & !7)
                .and_then(|n| n.checked_add(staging))
                .is_none_or(|n| n > budget)
            {
                return Err(Error::ResourceLimit(
                    "orthorectification terrain window exceeds file wave capacity".into(),
                ));
            }
            if pixels.capacity_bytes().saturating_add(staging) > budget {
                pixels.release();
            }
            pixels.ensure(bytes)?;
            let retained = pixels.capacity_bytes();
            if retained.checked_add(staging).is_none_or(|n| n > budget) {
                return Err(Error::ResourceLimit(
                    "retained terrain pool exceeds file wave capacity".into(),
                ));
            }
            memory.record(retained + staging, usize::from(staging != 0), staging)?;
            memory.temporary_bytes = staging;
            let diagnostic = state.diagnostics.info()?.retained_bytes;
            let other = self
                .file
                .options
                .budget_bytes
                .checked_sub(budget)
                .and_then(|n| n.checked_sub(diagnostic))
                .and_then(|n| n.checked_add(pixels.capacity_bytes()))
                .and_then(|n| n.checked_add(staging))
                .ok_or_else(|| Error::ResourceLimit("file metadata overlap overflows".into()))?;
            let dem_read = state.diagnostics.record(other, |leases| {
                file_window_receipt(
                    &self.file.dem,
                    self.file.options.dem_image_index,
                    window,
                    bytes,
                    &terrain_conversion(&self.file.dem, sample_type),
                    0,
                    leases,
                )
            })?;
            state.dem_read = Some(dem_read);
            let started = Instant::now();
            read_native_packed(
                &self.file.dem,
                self.file.options.dem_image_index,
                window,
                sample_type,
                1,
                &mut pixels.as_mut_bytes()[..bytes],
            )?;
            state.dem_read.as_mut().unwrap().value.elapsed_ns = elapsed_ns(started);
            let started = Instant::now();
            let terrain = terrain_view(plan, window, &pixels.as_bytes()[..bytes])?;
            let geometry = plan.geometry_host_into(terrain, tile, scratch)?;
            let receipt = geometry.receipt().clone();
            drop(geometry);
            state.geometry = Some(receipt);
            state.timings.geometry_ns = elapsed_ns(started);
        } else {
            let mut failures = OrthorectifyFailureCounts::default();
            for i in 0..layout.pixels {
                let coordinate_failure = scratch[layout.coordinate_status_offset + i] != 0;
                scratch[layout.detailed_status_offset + i] = if coordinate_failure { 1 } else { 2 };
                if coordinate_failure {
                    failures.terrain_coordinate += 1;
                } else {
                    failures.terrain_coverage += 1;
                }
            }
            state.geometry = Some(crate::ortho::OrthorectifyGeometryReceipt {
                tile,
                source_window: None,
                eligible_pixels: 0,
                failures,
            });
        }
        let window = state.geometry.as_ref().unwrap().source_window;
        let base = scratch.as_ptr();
        Ok(HostMap {
            x: unsafe {
                std::slice::from_raw_parts(base.add(layout.source_x_offset).cast(), layout.pixels)
            },
            y: unsafe {
                std::slice::from_raw_parts(base.add(layout.source_y_offset).cast(), layout.pixels)
            },
            status: &scratch
                [layout.detailed_status_offset..layout.detailed_status_offset + layout.pixels],
            cause: |s| match s {
                0 => PixelStatus::Valid,
                8 => PixelStatus::CoordinateFailure,
                9 | 10 => PixelStatus::SensorFailure,
                11 => PixelStatus::OutsideSource,
                _ => PixelStatus::TerrainFailure,
            },
            window,
        })
    }
    fn host_before_sample(
        &self,
        wave: &crate::FileWarpWave,
        memory: &crate::mapped_file::HostWaveMemory,
        live: usize,
    ) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let HostFileState {
            diagnostics, tiles, ..
        } = &mut *state;
        let pending = diagnostics.record(live, |leases| {
            tiles.reserve_for(1)?;
            let image = wave
                .source
                .map(|window| {
                    file_window_receipt(
                        &self.file.image,
                        self.file.options.image_index,
                        window,
                        wave.decoded_bytes,
                        &[byte_order_conversion(
                            &self.file.image,
                            NativeSampleType::from(self.sampler.dtype),
                        )],
                        0,
                        leases,
                    )
                })
                .transpose()?;
            Ok((image, memory.breakdown(leases)?))
        })?;
        state.pending = Some(pending);
        Ok(())
    }
    fn host_completed(
        &self,
        wave: &crate::FileWarpWave,
        status: &[PixelStatus],
        compute: &ComputeReceipt,
        memory: &crate::mapped_file::HostWaveMemory,
    ) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let geometry = state
            .geometry
            .take()
            .ok_or_else(|| Error::Internal("file geometry receipt missing".into()))?;
        let mut failures = geometry.failures;
        failures.source_nodata += status
            .iter()
            .filter(|s| **s == PixelStatus::SourceNodata)
            .count() as u64;
        let result = OrthorectifyReceipt {
            tile: geometry.tile,
            source_window: wave.source,
            source_origin: wave.source.map(|w| (w.x, w.y)),
            valid_pixels: status.iter().filter(|s| **s == PixelStatus::Valid).count() as u64,
            failures,
        };
        let pending = state
            .pending
            .take()
            .ok_or_else(|| Error::Internal("file tile diagnostics were not admitted".into()))?;
        let (image_read, bytes) = state.diagnostics.keep(pending)?;
        let dem = state.dem_read.take();
        let dem_read = dem.map(|dem| state.diagnostics.keep(dem)).transpose()?;
        let mut timings = state.timings;
        timings.sampling_ns = compute.execution_time_ns.unwrap_or(0);
        let tile = OrthorectifyFileTileReceipt {
            diagnostic_retained_bytes: memory.diagnostics_before,
            tile: geometry.tile,
            dem_read,
            image_read,
            geometry: "host-terrain-cugeo-proj-rpc-exact-roi",
            sampler: "host-owned-exact-roi",
            bytes,
            allocation: TileAllocationReceipt {
                source: "rust-global-reusable",
                growths: memory.growths as u64,
                capacity_releases: memory.releases as u64,
                retained_bytes_after_tile: memory.scratch
                    + memory.pixels
                    + memory.status
                    + memory.validity,
            },
            synchronization: "host-synchronous-stage-boundaries",
            fallback: None,
            result,
            timings,
        };
        state.tiles.push(tile)?;
        Ok(())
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
        if state.dem_read.is_some() {
            let HostFileState {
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
            let (admitted_bytes_before_image, bytes) = state.diagnostics.keep(record)?;
            let dem = state.dem_read.take().unwrap();
            let dem_read = state.diagnostics.keep(dem)?;
            let timings = state.timings;
            state.probes.push(OrthorectifyPlanningProbeReceipt {
                tile: ortho_tile(tile),
                dem_read,
                image_window: window,
                admitted_bytes_before_image,
                required_bytes: bytes,
                timings,
            })?;
        }
        Ok(())
    }
}
