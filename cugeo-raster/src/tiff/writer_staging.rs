// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::io::Window;
use crate::{
    Error, MemoryAdmission, MemoryAdmissionLease, MemoryAdmissionResult, NativeRaster,
    NativeSampleType, RasterWriteProfile, Result,
};
use std::fs::File;
use std::mem::{align_of, size_of};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt};

/// Temporary native-endian BIP samples with one reusable, aligned host buffer.
/// No metadata, encoded blocks, tile padding or publication state is stored.
/// The session owns profile admission, fill conversion and terminal failures.
///
/// The resident charge covers this record and the actual buffer capacity;
/// allocator overhead, kernel page cache and admission's own records are excluded.
/// The caller separately admits retained source backings and encoder workspace.
/// Dropping this owner closes its unlinked file before releasing admission.
pub(crate) struct WriterStaging {
    file: File,
    buffer: Vec<u64>,
    width: usize,
    height: usize,
    bands: usize,
    sample_type: NativeSampleType,
    logical_bytes: usize,
    complete: bool,
    _lease: MemoryAdmissionLease,
}

/// Filesystem-reported sample storage, separate from resident host admission.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StagingDiskUsage {
    pub logical_bytes: u64,
    /// Allocated filesystem blocks, including allocation granularity. This is
    /// not a reservation or a measurement of physical device consumption.
    pub allocated_bytes: u64,
}

pub(crate) fn staging_disk_usage(file: &File) -> Result<StagingDiskUsage> {
    let metadata = file.metadata().map_err(staging_io)?;
    let allocated_bytes = metadata.blocks().checked_mul(512).ok_or_else(|| {
        Error::ResourceLimit("resource limit: staging allocated-byte counter overflows".into())
    })?;
    Ok(StagingDiskUsage {
        logical_bytes: metadata.len(),
        allocated_bytes,
    })
}

impl WriterStaging {
    /// Takes an empty, regular, already-unlinked read/write file without append
    /// mode and initializes every sample from `fill_sample` in bounded writes.
    /// The caller creates it beside the destination with the shared temporary-file
    /// helper and unlinks it before transfer. No other handle may mutate its
    /// contents or open-file flags.
    ///
    /// `fill_sample` is exactly one native-endian sample, converted by the
    /// session's nodata authority (including zero when nodata is absent).
    /// No nodata normalization or mask comparison occurs here.
    /// `buffer_bytes` is rounded down to an eight-byte allocation boundary.
    /// Returns ResourceLimit for allocation/admission exhaustion, InvalidArgument for
    /// malformed storage arguments, and Io for actual filesystem failures.
    pub(crate) fn new(
        file: File,
        profile: &RasterWriteProfile,
        fill_sample: &[u8],
        buffer_bytes: usize,
        admission: &MemoryAdmission,
    ) -> Result<Self> {
        let sample_type = profile.sample_type();
        if fill_sample.len() != sample_type.size() {
            return Err(Error::InvalidArgument(
                "staging fill must be one native sample".into(),
            ));
        }
        let logical_bytes = profile
            .width()
            .checked_mul(profile.height())
            .and_then(|n| n.checked_mul(profile.bands().len()))
            .and_then(|n| n.checked_mul(sample_type.size()))
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| {
                Error::ResourceLimit("resource limit: staging byte extent overflows".into())
            })?;
        let words = buffer_bytes / size_of::<u64>();
        if words == 0 {
            return Err(Error::ResourceLimit(
                "resource limit: staging needs at least eight buffer bytes".into(),
            ));
        }
        let requested = words
            .checked_mul(size_of::<u64>())
            .and_then(|n| n.checked_add(size_of::<Self>()))
            .ok_or_else(|| {
                Error::ResourceLimit("resource limit: staging resident charge overflows".into())
            })?;
        let lease = match admission.try_admit(requested, align_of::<u64>())? {
            MemoryAdmissionResult::Acquired(lease) => lease,
            MemoryAdmissionResult::WouldBlock => {
                return Err(Error::ResourceLimit(
                    "resource limit: staging host admission exhausted".into(),
                ))
            }
        };
        let metadata = file.metadata().map_err(staging_io)?;
        if !metadata.is_file() || metadata.nlink() != 0 || metadata.len() != 0 {
            return Err(Error::InvalidArgument(
                "staging requires an empty unlinked regular file".into(),
            ));
        }
        unsafe extern "C" {
            fn fcntl(fd: i32, command: i32, ...) -> i32;
        }
        // Linux F_GETFL and O_APPEND: pwrite appends despite its offset when
        // O_APPEND is set, so exclusive positioned storage must reject it.
        let flags = unsafe { fcntl(file.as_raw_fd(), 3) };
        if flags < 0 {
            return Err(staging_io(std::io::Error::last_os_error()));
        }
        if flags & 0x400 != 0 {
            return Err(Error::InvalidArgument(
                "staging file must not use append mode".into(),
            ));
        }
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(words)
            .map_err(|_| Error::ResourceLimit("resource limit: allocate staging buffer".into()))?;
        if buffer.capacity() > words {
            return Err(Error::ResourceLimit(
                "resource limit: staging allocator exceeded admitted capacity".into(),
            ));
        }
        buffer.resize(words, 0_u64);
        let mut staging = Self {
            file,
            buffer,
            width: profile.width(),
            height: profile.height(),
            bands: profile.bands().len(),
            sample_type,
            logical_bytes,
            complete: false,
            _lease: lease,
        };
        for sample in
            staging_buffer_bytes_mut(&mut staging.buffer).chunks_exact_mut(fill_sample.len())
        {
            sample.copy_from_slice(fill_sample);
        }
        let bytes = staging_buffer_bytes(&staging.buffer);
        let mut offset = 0;
        while offset < logical_bytes {
            let count = bytes.len().min(logical_bytes - offset);
            staging
                .file
                .write_all_at(&bytes[..count], offset as u64)
                .map_err(staging_io)?;
            offset += count;
        }
        staging.complete = true;
        Ok(staging)
    }

    /// Synchronously replaces all samples, retaining no input pointer on return.
    /// The validated NativeRaster supplies positive aligned strides and forward
    /// bounds. Samples are cast to the staging dtype. Shape mismatches leave
    /// storage unchanged. An I/O failure makes retrieval fail
    /// until a complete replacement; the session must treat it as terminal.
    pub(crate) fn copy_full(&mut self, source: &NativeRaster<'_>) -> Result<()> {
        if source.width() != self.width
            || source.height() != self.height
            || source.bands() != self.bands
        {
            return Err(Error::InvalidArgument(
                "staging source schema differs from creation schema".into(),
            ));
        }
        self.complete = false;
        let element = self.sample_type.size();
        let bytes = staging_buffer_bytes_mut(&mut self.buffer);
        let mut offset = 0;
        while offset < self.logical_bytes {
            let count = bytes.len().min(self.logical_bytes - offset);
            for (index, target) in bytes[..count].chunks_exact_mut(element).enumerate() {
                let sample = offset / element + index;
                let band = sample % self.bands;
                let pixel = sample / self.bands;
                let column = pixel % self.width;
                let row = pixel / self.width;
                let source_offset = row * source.row_stride()
                    + column * source.pixel_stride()
                    + band * source.band_stride();
                // SAFETY: NativeRaster validates the full positive-stride range;
                // row, column and band are bounded by its identical schema.
                unsafe {
                    source.sample_type().convert_write_sample(
                        source.as_ptr().add(source_offset),
                        self.sample_type,
                        target.as_mut_ptr(),
                    );
                }
            }
            self.file
                .write_all_at(&bytes[..count], offset as u64)
                .map_err(staging_io)?;
            offset += count;
        }
        self.complete = true;
        Ok(())
    }

    /// Replaces one nonempty in-bounds rectangle with equally shaped samples.
    /// NativeRaster supplies checked positive strides; every sample is copied
    /// bit for bit and no source pointer is retained. Schema/bounds errors leave
    /// storage unchanged. Uses only the admitted reusable buffer, including
    /// when a source row exceeds its capacity. An I/O failure invalidates the
    /// image; partial replacements cannot recover it. The session owns terminal
    /// failure handling and admission of the source's retained backing.
    pub(crate) fn copy_window(&mut self, window: Window, source: &NativeRaster<'_>) -> Result<()> {
        if window.x() + window.width() > self.width
            || window.y() + window.height() > self.height
            || source.width() != window.width()
            || source.height() != window.height()
            || source.bands() != self.bands
            || source.sample_type() != self.sample_type
        {
            return Err(Error::InvalidArgument(
                "staging window or source schema differs from destination".into(),
            ));
        }
        if !self.complete {
            return Err(Error::Io("staging has no complete sample image".into()));
        }
        let element = self.sample_type.size();
        let row_bytes = window.width() * self.bands * element;
        let buffer = staging_buffer_bytes_mut(&mut self.buffer);
        self.complete = false;
        for row in 0..window.height() {
            let start = ((window.y() + row) * self.width + window.x()) * self.bands * element;
            let mut copied = 0;
            while copied < row_bytes {
                let count = buffer.len().min(row_bytes - copied);
                for (index, target) in buffer[..count].chunks_exact_mut(element).enumerate() {
                    let sample = copied / element + index;
                    let source_offset = row * source.row_stride()
                        + (sample / self.bands) * source.pixel_stride()
                        + (sample % self.bands) * source.band_stride();
                    // SAFETY: NativeRaster validates every positive-stride
                    // sample; the checked schema bounds these coordinates.
                    let value = unsafe {
                        std::slice::from_raw_parts(source.as_ptr().add(source_offset), element)
                    };
                    target.copy_from_slice(value);
                }
                self.file
                    .write_all_at(&buffer[..count], (start + copied) as u64)
                    .map_err(staging_io)?;
                copied += count;
            }
        }
        self.complete = true;
        Ok(())
    }

    /// Retrieves an in-bounds, nonempty rectangle in native-endian tight BIP.
    /// The view borrows the reusable buffer through the next mutable operation.
    /// Its full byte count must fit that buffer; oversized requests return a
    /// ResourceLimit error. No edge padding or byte swapping occurs.
    /// Every requested byte must be read, otherwise returns Io and no view.
    #[cfg(test)]
    pub(crate) fn read_block(&mut self, window: Window) -> Result<NativeRaster<'_>> {
        if window.x() + window.width() > self.width || window.y() + window.height() > self.height {
            return Err(Error::InvalidArgument(
                "staging block exceeds raster bounds".into(),
            ));
        }
        let pixel_bytes = self.bands * self.sample_type.size();
        let row_bytes = window.width() * pixel_bytes;
        let count = row_bytes.checked_mul(window.height()).ok_or_else(|| {
            Error::ResourceLimit("resource limit: staging block byte extent overflows".into())
        })?;
        if count > self.buffer.len() * size_of::<u64>() {
            return Err(Error::ResourceLimit(
                "resource limit: staging block exceeds reusable buffer".into(),
            ));
        }
        if !self.complete {
            return Err(Error::Io("staging has no complete sample image".into()));
        }
        let bytes = staging_buffer_bytes_mut(&mut self.buffer);
        for (row, target) in bytes[..count].chunks_exact_mut(row_bytes).enumerate() {
            let offset = ((window.y() + row) * self.width + window.x()) * pixel_bytes;
            self.file
                .read_exact_at(target, offset as u64)
                .map_err(staging_io)?;
        }
        // SAFETY: the u64 buffer is sample-aligned, count bytes were read, and
        // the tight BIP view borrows this owner for its entire returned lifetime.
        unsafe {
            NativeRaster::from_raw(
                bytes.as_ptr(),
                count,
                window.width(),
                window.height(),
                self.bands,
                row_bytes,
                pixel_bytes,
                self.sample_type.size(),
                self.sample_type,
            )
        }
    }

    /// Copies a sampled row into caller-owned tight native-endian BIP storage.
    /// A positive step selects all bands of each requested pixel. Arguments are
    /// checked before writing; I/O errors may leave part of the destination
    /// changed. Dense sampled spans reuse the admitted buffer, while gaps wider
    /// than that buffer use direct pixel reads without reading unused gaps.
    pub(crate) fn copy_sampled_row(
        &mut self,
        source_y: usize,
        source_x: usize,
        x_step: usize,
        pixels: usize,
        destination: &mut [u8],
    ) -> Result<()> {
        if pixels == 0 || x_step == 0 || source_y >= self.height {
            return Err(Error::InvalidArgument("invalid staging sampled row".into()));
        }
        (pixels - 1)
            .checked_mul(x_step)
            .and_then(|n| source_x.checked_add(n))
            .filter(|x| *x < self.width)
            .ok_or_else(|| Error::InvalidArgument("staging sampled row exceeds width".into()))?;
        let pixel_bytes = self.bands * self.sample_type.size();
        let bytes = pixels.checked_mul(pixel_bytes).ok_or_else(|| {
            Error::ResourceLimit("staging sampled row byte count overflows".into())
        })?;
        if destination.len() != bytes {
            return Err(Error::Buffer(
                "staging sampled row destination extent differs".into(),
            ));
        }
        if !self.complete {
            return Err(Error::Io("staging has no complete sample image".into()));
        }
        let start = (source_y * self.width + source_x) * pixel_bytes;
        if x_step == 1 || pixels == 1 {
            return self
                .file
                .read_exact_at(destination, start as u64)
                .map_err(staging_io);
        }
        let gap = x_step * pixel_bytes;
        let buffer = staging_buffer_bytes_mut(&mut self.buffer);
        if gap >= buffer.len() || pixel_bytes > buffer.len() {
            for (index, target) in destination.chunks_exact_mut(pixel_bytes).enumerate() {
                self.file
                    .read_exact_at(target, (start + index * gap) as u64)
                    .map_err(staging_io)?;
            }
        } else {
            let batch_pixels = 1 + (buffer.len() - pixel_bytes) / gap;
            let mut copied = 0;
            while copied < pixels {
                let count = batch_pixels.min(pixels - copied);
                let span = (count - 1) * gap + pixel_bytes;
                self.file
                    .read_exact_at(&mut buffer[..span], (start + copied * gap) as u64)
                    .map_err(staging_io)?;
                for index in 0..count {
                    let target = (copied + index) * pixel_bytes;
                    destination[target..target + pixel_bytes]
                        .copy_from_slice(&buffer[index * gap..index * gap + pixel_bytes]);
                }
                copied += count;
            }
        }
        Ok(())
    }

    /// Current filesystem length and allocation; missing metadata is an error.
    pub(crate) fn disk_usage(&self) -> Result<StagingDiskUsage> {
        staging_disk_usage(&self.file)
    }

    /// Constant resident high water charged for this owner and its buffer.
    #[cfg(test)]
    pub(crate) fn resident_bytes(&self) -> usize {
        self._lease.bytes()
    }
}

fn staging_io(error: std::io::Error) -> Error {
    Error::Io(format!("native sample staging: {error}"))
}

fn staging_buffer_bytes(buffer: &[u64]) -> &[u8] {
    // SAFETY: all u64 bit patterns are initialized and the byte span has the
    // same extent and shared lifetime as the source allocation.
    unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast(), std::mem::size_of_val(buffer)) }
}

fn staging_buffer_bytes_mut(buffer: &mut [u64]) -> &mut [u8] {
    // SAFETY: every byte pattern is valid for u64, and the mutable byte span
    // has the same extent and exclusive lifetime as the source allocation.
    unsafe {
        std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast(), std::mem::size_of_val(buffer))
    }
}

#[cfg(test)]
mod tests {
    include!("../../tests/writer_staging/native.rs");
}
