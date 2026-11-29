// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::queue;
use super::{
    Error, FileController, FileWarp, FileWarpError, FileWarpReceipt, FileWarpWave, HostGeometry,
    NativeWindow, PixelStatus, RasterExtent, RasterMut, Result, WorkingMemory,
};

#[derive(Default)]
pub(crate) struct Arena {
    scratch: Box<[u64]>,
    pixels: super::host_storage::AlignedBytes,
    status: Box<[PixelStatus]>,
    validity: Box<[u8]>,
    memory: WorkingMemory,
    pub(crate) releases: usize,
    growths_total: usize,
}

fn filled<T: Clone>(count: usize, value: T) -> Result<Box<[T]>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::ResourceLimit("file wave host allocation".into()))?;
    values.resize(count, value);
    Ok(values.into_boxed_slice())
}

impl Arena {
    pub(crate) fn bytes(&self) -> usize {
        self.scratch.len() * 8
            + self.status.len()
            + self.validity.len()
            + self.pixels.capacity_bytes()
    }

    pub(crate) fn growths(&self) -> usize {
        self.growths_total + self.pixels.growths
    }

    fn ensure(
        &mut self,
        scratch: usize,
        count: usize,
        validity: usize,
        available: usize,
    ) -> Result<()> {
        let words = scratch
            .checked_add(7)
            .map(|n| n / 8)
            .ok_or_else(|| Error::ResourceLimit("file wave scratch alignment overflows".into()))?;
        let required = words
            .checked_mul(8)
            .and_then(|n| n.checked_add(count))
            .and_then(|n| n.checked_add(validity))
            .ok_or_else(|| Error::ResourceLimit("file wave host storage overflows".into()))?;
        if required > available {
            return Err(Error::ResourceLimit(
                "file wave host storage exceeds capacity".into(),
            ));
        }
        let grown = self.scratch.len().max(words) * 8
            + self.status.len().max(count)
            + self.validity.len().max(validity)
            + self.pixels.capacity_bytes();
        if grown > available {
            self.release();
        }
        if self.scratch.len() < words {
            self.scratch = Box::default();
            self.scratch = filled(words, 0u64)?;
            self.growths_total += 1;
            self.memory.record(0, 1, words * 8)?;
        }
        if self.status.len() < count {
            self.status = Box::default();
            self.status = filled(count, PixelStatus::Valid)?;
            self.growths_total += 1;
            self.memory.record(0, 1, count)?;
        }
        if self.validity.len() < validity {
            self.validity = Box::default();
            self.validity = filled(validity, 0u8)?;
            self.growths_total += 1;
            self.memory.record(0, 1, validity)?;
        }
        Ok(())
    }

    pub(crate) fn release(&mut self) {
        self.releases += 1;
        self.scratch = Box::default();
        self.pixels.release();
        self.status = Box::default();
        self.validity = Box::default();
    }
}

impl FileWarp {
    /// Complete a host file warp into positive-stride caller storage. Optional
    /// validity is LSB-first and status has one public byte per output pixel.
    /// Known complete retained output/ancillary backings are charged to the
    /// cap; None reports an unknown external backing and charges addressed spans.
    /// Errors retain completed work; no rollback is promised.
    pub fn execute_host(
        &self,
        destination: RasterMut<'_>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [u8],
        retained_output_bytes: Option<usize>,
    ) -> std::result::Result<FileWarpReceipt, FileWarpError> {
        self.controller.execute_host(
            self.geometry.as_ref(),
            destination,
            destination_validity,
            status,
            retained_output_bytes,
        )
    }
}

pub(crate) struct HostOutput<'a> {
    pub(crate) destination: RasterMut<'a>,
    pub(crate) validity: Option<&'a mut [u8]>,
    pub(crate) status: &'a mut [u8],
    pub(crate) retained_bytes: Option<usize>,
}

impl FileController {
    pub(crate) fn execute_host<G: HostGeometry>(
        &self,
        geometry: &G,
        destination: RasterMut<'_>,
        destination_validity: Option<&mut [u8]>,
        status: &mut [u8],
        retained_output_bytes: Option<usize>,
    ) -> std::result::Result<FileWarpReceipt, FileWarpError> {
        self.execute_host_with_arena(
            geometry,
            HostOutput {
                destination,
                validity: destination_validity,
                status,
                retained_bytes: retained_output_bytes,
            },
            &mut Arena::default(),
        )
    }

    pub(crate) fn execute_host_with_arena<G: HostGeometry>(
        &self,
        geometry: &G,
        output: HostOutput<'_>,
        arena: &mut Arena,
    ) -> std::result::Result<FileWarpReceipt, FileWarpError> {
        let HostOutput {
            mut destination,
            mut validity,
            status,
            retained_bytes,
        } = output;
        arena.memory = WorkingMemory::default();
        let mut receipt = FileWarpReceipt::new(self.options.trace, retained_bytes, &self.source);
        receipt.retained_auxiliary_bytes = self.options.retained_auxiliary_bytes;
        let result = self.drive_host(
            geometry,
            &mut destination,
            &mut validity,
            status,
            &mut receipt,
            arena,
        );
        match result {
            Ok(()) => {
                receipt.complete = true;
                Ok(receipt)
            }
            Err(error) => Err(FileWarpError {
                error,
                receipt: Box::new(receipt),
            }),
        }
    }

    fn drive_host<G: HostGeometry>(
        &self,
        geometry: &G,
        destination: &mut RasterMut<'_>,
        destination_validity: &mut Option<&mut [u8]>,
        status: &mut [u8],
        receipt: &mut FileWarpReceipt,
        arena: &mut Arena,
    ) -> Result<()> {
        receipt.source_metadata = self.source.memory()?;
        let creation = self.creation_memory()?;
        receipt.known_peak_bytes = receipt.known_peak_bytes.max(creation.known_peak_bytes);
        receipt.controller_creation = Some(creation);
        receipt.geometry_creation = geometry.creation_memory()?;
        if let Some(facts) = receipt.geometry_creation {
            receipt.known_peak_bytes = receipt.known_peak_bytes.max(facts.known_peak_bytes);
        }
        let started = std::time::Instant::now();
        let mut preparation_ns = 0u64;
        let mut sampling_ns = 0u64;
        let plan = geometry.sampler();
        let count = plan
            .destination_width
            .checked_mul(plan.destination_height)
            .ok_or_else(|| Error::ResourceLimit("file output count overflows".into()))?;
        receipt.requested_pixels = count;
        if (
            destination.width,
            destination.height,
            destination.bands,
            destination.dtype,
        ) != (
            plan.destination_width,
            plan.destination_height,
            plan.bands,
            plan.dtype,
        ) || status.len() < count
            || destination_validity
                .as_ref()
                .is_some_and(|bits| bits.len() < count.div_ceil(8))
        {
            return Err(Error::Buffer(
                "file warp output differs from the planned grid/schema".into(),
            ));
        }
        let addressed = crate::memory::required_extent_bytes(
            destination.width,
            destination.height,
            destination.bands,
            destination.row_stride,
            destination.pixel_stride,
            destination.band_stride,
            destination.dtype,
        )?;
        let minimum_output = addressed
            .checked_add(count)
            .and_then(|n| n.checked_add(destination_validity.as_ref().map_or(0, |b| b.len())))
            .ok_or_else(|| Error::ResourceLimit("file retained output overflows".into()))?;
        if receipt
            .retained_output_bytes
            .is_some_and(|n| n < minimum_output)
        {
            return Err(Error::Buffer(
                "retained output capacity is below addressed output/auxiliary spans".into(),
            ));
        }
        let output_bytes = receipt
            .retained_output_bytes
            .unwrap_or(minimum_output)
            .checked_add(receipt.retained_auxiliary_bytes)
            .and_then(|n| {
                n.checked_add(
                    receipt
                        .source_metadata
                        .map_or(0, |info| info.retained_bytes),
                )
            })
            .ok_or_else(|| Error::ResourceLimit("file retained control bytes overflow".into()))?;
        let controller_bytes = self.retained_host_bytes()?;
        let fixed = if geometry.active_output_budget() {
            controller_bytes.checked_add(self.retained_source_bytes()?)
        } else {
            output_bytes.checked_add(controller_bytes)
        }
        .ok_or_else(|| Error::ResourceLimit("file controller retained bytes overflow".into()))?;
        let extent = RasterExtent::new(destination.width, destination.height)?;
        let diagnostic = geometry.diagnostic_memory()?;
        if let Some(info) = diagnostic {
            receipt.known_peak_bytes = receipt.known_peak_bytes.max(info.known_peak_bytes);
        }
        let initial = crate::io::host_memory::add(
            crate::io::host_memory::add(fixed, geometry.retained_host_bytes())?,
            diagnostic.map_or(0, |m| m.retained_bytes),
        )?;
        let queue_retained =
            crate::io::host_memory::add(initial, queue::Waves::required_bytes(extent)?)?;
        if arena.bytes()
            > self
                .options
                .memory_budget_bytes
                .saturating_sub(queue_retained)
        {
            arena.release();
        }
        let mut waves = queue::Waves::new(
            extent,
            self.options,
            crate::io::host_memory::add(initial, arena.bytes())?,
        )?;
        let fixed = crate::io::host_memory::add(fixed, waves.bytes())?;
        receipt.known_peak_bytes = receipt.known_peak_bytes.max(crate::io::host_memory::add(
            crate::io::host_memory::add(
                crate::io::host_memory::add(fixed, geometry.retained_host_bytes())?,
                diagnostic.map_or(0, |m| m.retained_bytes),
            )?,
            arena.bytes(),
        )?);
        let mut work = WorkingMemory::default();
        while let Some(tile) = waves.next() {
            let diagnostic_before = geometry
                .diagnostic_memory()?
                .map_or(0, |m| m.retained_bytes);
            if geometry.cancelled() {
                receipt.cancelled = true;
                return Ok(());
            }
            let tile_output_bytes = if geometry.active_output_budget() {
                crate::memory::required_extent_bytes(
                    tile.width,
                    tile.height,
                    destination.bands,
                    destination.row_stride,
                    destination.pixel_stride,
                    destination.band_stride,
                    destination.dtype,
                )?
            } else {
                0
            };
            let geometry_before = geometry.retained_host_bytes();
            let fixed = fixed
                .checked_add(diagnostic_before)
                .and_then(|n| n.checked_add(tile_output_bytes))
                .and_then(|n| n.checked_add(geometry_before))
                .ok_or_else(|| {
                    Error::ResourceLimit("active file output extent overflows".into())
                })?;
            let reservation =
                crate::io::host_memory::add(fixed, arena.bytes()).and_then(|retained| {
                    receipt.reserve_trace(self.options.memory_budget_bytes, retained)
                });
            let (allocations, bytes) = match reservation {
                Err(Error::ResourceLimit(_)) => {
                    arena.release();
                    receipt.reserve_trace(self.options.memory_budget_bytes, fixed)?
                }
                other => other?,
            };
            work.record(0, allocations, bytes)?;
            let pixels = tile.width * tile.height;
            let auxiliary = if destination_validity.is_some() || geometry.active_output_budget() {
                pixels.div_ceil(8)
            } else {
                0
            };
            let retained = fixed
                .checked_add(receipt.trace_bytes())
                .ok_or_else(|| Error::ResourceLimit("file trace accounting overflows".into()))?;
            let available = self
                .options
                .memory_budget_bytes
                .checked_sub(retained)
                .ok_or_else(|| {
                    Error::ResourceLimit("retained output/controller exceed file cap".into())
                })?;
            let mut sampling_started = false;
            let mut mapped_window = None;
            let mut required = 0;
            let mut before_image = 0;
            let growths_before = arena.growths();
            let releases_before = arena.releases;
            let attempt = (|| {
                let preparation_started = std::time::Instant::now();
                let scratch_bytes = geometry.host_scratch_bytes(tile)?;
                arena.ensure(scratch_bytes, pixels, auxiliary, available)?;
                let arena_bytes =
                    arena.scratch.len() * 8 + arena.status.len() + arena.validity.len();
                let scratch = unsafe {
                    std::slice::from_raw_parts_mut(
                        arena.scratch.as_mut_ptr().cast::<u8>(),
                        scratch_bytes,
                    )
                };
                let mut geometry_memory = WorkingMemory::default();
                let map = geometry.host_map(
                    tile,
                    scratch,
                    &mut arena.pixels,
                    available - arena_bytes,
                    &mut geometry_memory,
                );
                work.record(
                    0,
                    geometry_memory.allocations,
                    geometry_memory.allocated_bytes,
                )?;
                before_image = retained
                    .checked_add(arena_bytes)
                    .and_then(|n| n.checked_add(geometry_memory.peak.min(available - arena_bytes)))
                    .ok_or_else(|| {
                        Error::ResourceLimit("coordinate working peak overflows".into())
                    })?;
                receipt.known_peak_bytes = receipt.known_peak_bytes.max(before_image);
                let diagnostic_after = geometry.diagnostic_memory()?;
                if let Some(info) = diagnostic_after {
                    receipt.known_peak_bytes = receipt.known_peak_bytes.max(info.known_peak_bytes);
                }
                let map = map?;
                mapped_window = map.window;
                let growth = geometry
                    .retained_host_bytes()
                    .saturating_sub(geometry_before);
                let retained = retained
                    .checked_sub(diagnostic_before)
                    .and_then(|n| n.checked_add(diagnostic_after.map_or(0, |m| m.retained_bytes)))
                    .and_then(|n| n.checked_add(growth))
                    .ok_or_else(|| {
                        Error::ResourceLimit("file diagnostic extent overflows".into())
                    })?;
                let available = self
                    .options
                    .memory_budget_bytes
                    .checked_sub(retained)
                    .ok_or_else(|| {
                        Error::ResourceLimit(
                            "coordinate retained storage exceeds file capacity".into(),
                        )
                    })?;
                let mut packed_working = 0;
                let decoded = if geometry.packed_native() {
                    if let Some(window) = map.window {
                        let bytes = window.width * window.height * plan.bands * plan.dtype.size();
                        packed_working = self
                            .source
                            .tiff()?
                            .native_window_temporary_bytes(self.image_index, window)?;
                        let allocation =
                            super::host_storage::AlignedBytes::allocation_bytes_for(bytes)?;
                        required = retained
                            + arena_bytes
                            + allocation.max(arena.pixels.capacity_bytes())
                            + packed_working.max(geometry_memory.temporary_bytes);
                        if required > self.options.memory_budget_bytes {
                            return Err(Error::ResourceLimit(
                                "native file decode peak exceeds cap".into(),
                            ));
                        }
                        if arena.pixels.ensure(bytes)? {
                            work.record(0, 1, arena.pixels.capacity_bytes())?;
                        }
                        super::read_native_packed(
                            self.source.tiff()?,
                            self.image_index,
                            window,
                            plan.dtype.into(),
                            plan.bands,
                            arena.pixels.as_mut_bytes(),
                        )?;
                    }
                    None
                } else {
                    map.window
                        .map(|window| {
                            NativeWindow::read_selected(
                                self.source.tiff()?,
                                self.image_index,
                                window,
                                &self.indexes,
                                available - arena_bytes,
                            )
                        })
                        .transpose()?
                };
                let pixels_bytes = arena.pixels.capacity_bytes();
                let native_bytes = decoded
                    .as_ref()
                    .map_or(0, |n| n.allocation_bytes() + n.working_bytes);
                if let Some(decoded) = &decoded {
                    work.record(0, decoded.allocation_count, decoded.allocated_bytes)?;
                }
                let peak = retained
                    .checked_add(arena_bytes)
                    .and_then(|n| {
                        n.checked_add(if geometry.packed_native() {
                            pixels_bytes + packed_working.max(geometry_memory.temporary_bytes)
                        } else {
                            pixels_bytes + packed_working + native_bytes
                        })
                    })
                    .map(|peak| peak.max(before_image))
                    .ok_or_else(|| Error::ResourceLimit("file wave peak overflows".into()))?;
                required = peak;
                if peak > self.options.memory_budget_bytes {
                    return Err(Error::ResourceLimit(
                        "native file decode peak exceeds cap".into(),
                    ));
                }
                let source = if geometry.packed_native() {
                    map.window
                        .map(|window| unsafe {
                            crate::Raster::from_raw(
                                arena.pixels.as_bytes().as_ptr(),
                                arena.pixels.as_bytes().len(),
                                window.width,
                                window.height,
                                plan.bands,
                                window.width * plan.bands * plan.dtype.size(),
                                plan.bands * plan.dtype.size(),
                                plan.dtype.size(),
                                plan.dtype,
                            )
                        })
                        .transpose()?
                } else {
                    decoded.as_ref().map(|n| n.raster(plan.dtype)).transpose()?
                };
                let offset = tile.y * destination.row_stride + tile.x * destination.pixel_stride;
                let mut output = unsafe {
                    RasterMut::from_raw(
                        destination.data.add(offset),
                        addressed - offset,
                        tile.width,
                        tile.height,
                        destination.bands,
                        destination.row_stride,
                        destination.pixel_stride,
                        destination.band_stride,
                        destination.dtype,
                    )?
                };
                let details = FileWarpWave {
                    destination: tile,
                    source: map.window,
                    decoded_bytes: map
                        .window
                        .map_or(0, |w| w.width * w.height * plan.bands * plan.dtype.size()),
                    decode_working_bytes: decoded
                        .as_ref()
                        .map_or(packed_working, |n| n.working_bytes),
                    known_peak_bytes: peak,
                };
                let wave_memory = super::HostWaveMemory {
                    scratch: arena.scratch.len() * 8,
                    pixels: arena.pixels.capacity_bytes(),
                    staging: details
                        .decode_working_bytes
                        .max(geometry_memory.temporary_bytes),
                    status: arena.status.len(),
                    validity: arena.validity.len(),
                    output: tile_output_bytes,
                    growths: arena.growths() - growths_before,
                    releases: arena.releases - releases_before,
                    diagnostics_before: diagnostic_before,
                };
                let live = retained
                    .checked_add(arena.bytes())
                    .and_then(|n| {
                        n.checked_add(decoded.as_ref().map_or(0, NativeWindow::allocation_bytes))
                    })
                    .and_then(|n| n.checked_sub(diagnostic_after.map_or(0, |m| m.retained_bytes)))
                    .ok_or_else(|| {
                        Error::ResourceLimit("file diagnostic live extent overflows".into())
                    })?;
                let prepared = geometry.host_before_sample(&details, &wave_memory, live);
                if let Some(info) = geometry.diagnostic_memory()? {
                    receipt.known_peak_bytes = receipt.known_peak_bytes.max(info.known_peak_bytes);
                }
                prepared?;
                preparation_ns += crate::diagnostics::elapsed_ns(preparation_started);
                sampling_started = true;
                let sampling_started_at = std::time::Instant::now();
                crate::warp::source_map::sample_host(
                    plan,
                    map.x,
                    map.y,
                    |i| (map.cause)(map.status[i]),
                    source.as_ref(),
                    map.window.map(|w| (w.x, w.y)),
                    &mut output,
                    None,
                    (auxiliary != 0).then_some(&mut arena.validity[..auxiliary]),
                    &mut arena.status[..pixels],
                )?;
                sampling_ns += crate::diagnostics::elapsed_ns(sampling_started_at);
                for row in 0..tile.height {
                    for column in 0..tile.width {
                        let local = row * tile.width + column;
                        let global = (tile.y + row) * destination.width + tile.x + column;
                        status[global] = arena.status[local] as u8;
                        if let Some(bits) = destination_validity.as_deref_mut() {
                            crate::warp::set_bit(
                                bits,
                                global,
                                arena.status[local] == PixelStatus::Valid,
                            );
                        }
                    }
                }
                receipt.completed_pixels += pixels;
                receipt.submitted_pixels += pixels;
                receipt.wave_count += 1;
                receipt.known_peak_bytes = receipt.known_peak_bytes.max(peak);
                receipt.working_peak_bytes = receipt.working_peak_bytes.max(peak.saturating_sub(
                    if geometry.active_output_budget() {
                        tile_output_bytes
                    } else {
                        output_bytes
                    },
                ));
                let bytes = source
                    .as_ref()
                    .map_or(0, |n| n.width * n.height * n.bands * n.dtype.size());
                receipt.decoded_bytes =
                    receipt.decoded_bytes.checked_add(bytes).ok_or_else(|| {
                        Error::ResourceLimit("decoded file byte counter overflows".into())
                    })?;
                receipt.compute = Some(crate::warp::compute_receipt(
                    source.as_ref().map(crate::warp::exact_layout).transpose()?,
                    crate::warp::exact_mut_layout(destination)?,
                    crate::warp::ComputeRoute::Generic,
                    crate::warp::ComputeBackend::HostGeneric,
                    plan.source_width * plan.source_height * plan.bands * plan.dtype.size(),
                    count * plan.bands * plan.dtype.size(),
                    0,
                    work.allocations + arena.memory.allocations,
                    work.allocated_bytes + arena.memory.allocated_bytes,
                    preparation_ns,
                    None,
                    Some(sampling_ns),
                    crate::diagnostics::elapsed_ns(started),
                ));
                let wave = FileWarpWave {
                    destination: tile,
                    source: map.window,
                    decoded_bytes: bytes,
                    decode_working_bytes: decoded
                        .as_ref()
                        .map_or(packed_working, |n| n.working_bytes),
                    known_peak_bytes: peak,
                };
                let memory = super::HostWaveMemory {
                    scratch: arena.scratch.len() * 8,
                    pixels: arena.pixels.capacity_bytes(),
                    staging: wave
                        .decode_working_bytes
                        .max(geometry_memory.temporary_bytes),
                    status: arena.status.len(),
                    validity: arena.validity.len(),
                    output: tile_output_bytes,
                    growths: arena.growths() - growths_before,
                    releases: arena.releases - releases_before,
                    diagnostics_before: diagnostic_before,
                };
                geometry.host_completed(
                    &wave,
                    &arena.status[..pixels],
                    receipt.compute.as_ref().unwrap(),
                    &memory,
                )?;
                receipt.append(wave)?;
                Ok(())
            })();
            match attempt {
                Err(Error::ResourceLimit(_))
                    if !sampling_started && !geometry.diagnostic_refused() =>
                {
                    let live = fixed
                        .checked_add(receipt.trace_bytes())
                        .and_then(|n| n.checked_add(arena.bytes()))
                        .and_then(|n| n.checked_sub(diagnostic_before))
                        .ok_or_else(|| {
                            Error::ResourceLimit("file probe extent overflows".into())
                        })?;
                    let result =
                        geometry.rejected(tile, mapped_window, before_image, required, live);
                    if let Some(info) = geometry.diagnostic_memory()? {
                        receipt.known_peak_bytes =
                            receipt.known_peak_bytes.max(info.known_peak_bytes);
                    }
                    result?;
                    waves.split(tile)?;
                    receipt.split_count += 1;
                }
                other => other?,
            }
        }
        if !geometry.active_output_budget() {
            receipt.working_peak_bytes = receipt.known_peak_bytes.saturating_sub(output_bytes);
        }
        Ok(())
    }
}
