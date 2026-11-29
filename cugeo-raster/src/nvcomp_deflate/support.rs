// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn resource_for<'a>(
    options: &'a DeflateTiffReaderOptions,
    buffer: &ScratchBuffer,
) -> Option<&'a MemoryResource> {
    match buffer.residency {
        Residency::PinnedHost => options.pinned_resource.as_ref(),
        _ => options.device_resource.as_ref(),
    }
}

fn synchronize(stream: usize, what: &str) -> Result<()> {
    let status = unsafe { crate::cuda::synchronize(stream as *mut c_void) };
    if status != 0 {
        return Err(Error::Cuda(format!("{what} failed with {status}")));
    }
    Ok(())
}

/// Reject a caller resource that the reader cannot allocate from on its
/// stream, including one whose alignment guarantee is weaker than the
/// reader's staging and scratch layouts need.
fn validate_resources(options: &DeflateTiffReaderOptions, context: usize) -> Result<()> {
    for (resource, residency, alignment, what) in [
        (
            &options.device_resource,
            Residency::CudaDevice,
            DEVICE_SCRATCH_ALIGNMENT,
            "nvCOMP Deflate device",
        ),
        (
            &options.pinned_resource,
            Residency::PinnedHost,
            PINNED_STAGING_ALIGNMENT,
            "nvCOMP Deflate pinned",
        ),
    ] {
        if let Some(resource) = resource {
            resource.require_binding(what, residency, context, alignment)?;
        }
    }
    Ok(())
}

/// Load nvCOMP on first use and report why it is unavailable.
pub fn nvcomp_available() -> Result<()> {
    let mut message = [0_u8; 512];
    if unsafe { cugeo_raster_nvcomp_deflate_load_impl(message.as_mut_ptr(), message.len()) } == 0 {
        return Ok(());
    }
    let length = message
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(message.len());
    Err(Error::Unsupported(format!(
        "nvCOMP Deflate reads need libnvcomp.so.6 at runtime; {}",
        String::from_utf8_lossy(&message[..length])
    )))
}

struct RegionLayout {
    end: usize,
}

impl RegionLayout {
    const fn new(start: usize) -> Self {
        Self { end: start }
    }

    fn array<T>(&mut self, count: usize) -> Result<usize> {
        let start = align_up(self.end, 64, SIZE_OVERFLOW)?;
        let bytes = count.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            Error::ResourceLimit("nvCOMP Deflate descriptor size overflows".into())
        })?;
        self.end = checked_add(start, bytes)?;
        Ok(start)
    }
}

unsafe fn write_at<T: Copy>(base: *mut u8, offset: usize, index: usize, value: T) {
    unsafe {
        base.add(offset).cast::<T>().add(index).write(value);
    }
}

fn offset_ptr(base: *mut u8, offset: usize) -> *const c_void {
    base.wrapping_add(offset).cast_const().cast()
}

fn checked_add(left: usize, right: usize) -> Result<usize> {
    left.checked_add(right)
        .ok_or_else(|| Error::ResourceLimit(SIZE_OVERFLOW.into()))
}

/// Return `(host_code, expected_adler)` for one staged zlib stream.
fn inspect_zlib(stream: &[u8]) -> (u32, u32) {
    if stream.len() < ZLIB_HEADER_BYTES + ZLIB_TRAILER_BYTES + 1 {
        return (CODE_STREAM_TOO_SHORT, 0);
    }
    let cmf = stream[0];
    let flags = stream[1];
    let valid = cmf & 0x0f == 8
        && cmf >> 4 <= 7
        && ((u16::from(cmf) << 8) | u16::from(flags)) % 31 == 0
        && flags & 0x20 == 0;
    if !valid {
        return (CODE_ZLIB_HEADER_INVALID, 0);
    }
    let trailer: [u8; 4] = stream[stream.len() - 4..].try_into().expect("four bytes");
    (CODE_OK, u32::from_be_bytes(trailer))
}

fn read_tiles(
    plan: &Plan,
    slots: &[usize],
    host: *mut u8,
    threads: usize,
) -> Result<Vec<(u32, u32)>> {
    let total: usize = plan.tiles.iter().map(|tile| tile.byte_count).sum();
    let share = total.div_ceil(threads).max(1);
    let mut groups = Vec::with_capacity(threads);
    let mut start = 0;
    let mut bytes = 0;
    for (index, tile) in plan.tiles.iter().enumerate() {
        bytes += tile.byte_count;
        if bytes >= share {
            groups.push(start..index + 1);
            start = index + 1;
            bytes = 0;
        }
    }
    if start < plan.tiles.len() {
        groups.push(start..plan.tiles.len());
    }
    let host = SendPointer(host);
    let sources = &plan.sources;
    let mut codes = vec![(CODE_OK, 0_u32); plan.tiles.len()];
    let read_group = |range: std::ops::Range<usize>, codes: &mut [(u32, u32)]| -> Result<()> {
        let host = &host;
        for (local, index) in range.enumerate() {
            let tile = &plan.tiles[index];
            // Slots are disjoint by construction in the staging layout.
            let staged = unsafe {
                std::slice::from_raw_parts_mut(host.0.add(slots[index]), tile.byte_count)
            };
            sources[tile.source]
                .read_exact_at(tile.offset, staged, &mut 0)
                .map_err(|error| Error::Io(format!("read compressed TIFF tile: {error}")))?;
            codes[local] = inspect_zlib(staged);
        }
        Ok(())
    };
    if groups.len() <= 1 {
        read_group(0..plan.tiles.len(), &mut codes)?;
        return Ok(codes);
    }
    let mut remaining = codes.as_mut_slice();
    let mut chunks = Vec::with_capacity(groups.len());
    for range in &groups {
        let (head, tail) = remaining.split_at_mut(range.len());
        chunks.push((range.clone(), head));
        remaining = tail;
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|(range, codes)| scope.spawn(|| read_group(range, codes)))
            .collect();
        handles.into_iter().try_for_each(|handle| {
            handle
                .join()
                .map_err(|_| Error::Internal("tile reader thread panicked".into()))?
        })
    })?;
    Ok(codes)
}
